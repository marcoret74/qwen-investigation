// ============================================================================
// SEMANTIC GEOMETRY v1.2 - Fase 1: "El Vidente" con validacion honesta
// ============================================================================
// Correcciones respecto de v1.1 (auditoria DeepSeek + parches Qwen):
//  [1] buildFromCooccurrence cuenta frecuencias REALES y desempata de forma
//      determinista (id ascendente). Cero duplicados.
//  [2] Prefetch de N lineas configurables (1..64) por subcubo, no una sola.
//      El prefetch se emite para los vecinos del token actual (prediccion
//      causal del siguiente token), con pipeline natural en el bucle.
//  [3] Benchmark con train/test separados: la tabla se construye SOLO con el
//      split de entrenamiento; la secuencia de acceso es el split de prueba
//      (no se genera desde la tabla -> no es circular). Se reporta la tasa
//      de acierto del Vidente. Anti-DCE con sink volatile impreso.
//      Warm-up, repeticiones y orden de configuraciones alternado.
//  [4] Lookup table con ventana configurable y documentada su limitacion
//      (Morton preserva localidad, no distancia euclidiana).
//  [5] Se elimina el typo de cout.
// ============================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

// ============================================================================
// CONFIGURACION Y TIPOS
// ============================================================================

constexpr size_t MAX_SUBCUBOS   = 1024;
constexpr size_t MAX_NEIGHBORS  = 8;
constexpr size_t SUBCUBE_SIZE   = 1024; // floats por subcubo (4 KB)
constexpr size_t SUBCUBE_BYTES  = SUBCUBE_SIZE * sizeof(float);
constexpr size_t CACHE_LINE     = 64;
constexpr size_t LINES_PER_SUB  = SUBCUBE_BYTES / CACHE_LINE; // 64
constexpr size_t OUTPUT_DIM     = 896;  // d_model de Qwen2.5-0.5B

struct alignas(64) SubcuboData {
    std::array<float, SUBCUBE_SIZE> data;
};

// ============================================================================
// MORTON CODE: MAPEO CUBO <-> VON NEUMANN (20 bits por eje -> 60 bits)
// ============================================================================

struct SpaceConfig {
    double min_val = -1.0;
    double max_val = 1.0;
    uint32_t bits_per_axis = 20;

    uint32_t levels() const { return 1u << bits_per_axis; }
    double resolution() const { return (max_val - min_val) / levels(); }
};

struct Coordinate3D {
    double x, y, z;
};

class SemanticCubeMapper {
private:
    SpaceConfig config;

    uint32_t discretize(double val) const {
        double normalized = (val - config.min_val) / (config.max_val - config.min_val);
        normalized = std::clamp(normalized, 0.0, 1.0);
        return static_cast<uint32_t>(normalized * (config.levels() - 1));
    }

    double reconstruct(uint32_t discrete) const {
        double normalized = static_cast<double>(discrete) / (config.levels() - 1);
        return config.min_val + normalized * (config.max_val - config.min_val);
    }

    static uint64_t splitBy3_20bit(uint32_t a) {
        uint64_t x = a & 0x000fffff;
        x = (x ^ (x << 32)) & 0x001f00000000ffffULL;
        x = (x ^ (x << 16)) & 0x001f0000ff0000ffULL;
        x = (x ^ (x << 8))  & 0x100f00f00f00f00fULL;
        x = (x ^ (x << 4))  & 0x10c30c30c30c30c3ULL;
        x = (x ^ (x << 2))  & 0x1249249249249249ULL;
        return x;
    }

    static uint32_t compactBy3_20bit(uint64_t x) {
        x = x & 0x1249249249249249ULL;
        x = (x ^ (x >> 2))  & 0x10c30c30c30c30c3ULL;
        x = (x ^ (x >> 4))  & 0x100f00f00f00f00fULL;
        x = (x ^ (x >> 8))  & 0x001f0000ff0000ffULL;
        x = (x ^ (x >> 16)) & 0x001f00000000ffffULL;
        x = (x ^ (x >> 32)) & 0x000fffffULL;
        return static_cast<uint32_t>(x);
    }

public:
    explicit SemanticCubeMapper(SpaceConfig cfg = {}) : config(cfg) {}

    uint64_t coordinateToIndex(const Coordinate3D& coord) const {
        uint32_t dx = discretize(coord.x);
        uint32_t dy = discretize(coord.y);
        uint32_t dz = discretize(coord.z);
        return (splitBy3_20bit(dz) << 2) |
               (splitBy3_20bit(dy) << 1) |
               splitBy3_20bit(dx);
    }

    Coordinate3D indexToCoordinate(uint64_t index) const {
        uint32_t dx = compactBy3_20bit(index);
        uint32_t dy = compactBy3_20bit(index >> 1);
        uint32_t dz = compactBy3_20bit(index >> 2);
        return {reconstruct(dx), reconstruct(dy), reconstruct(dz)};
    }

    double maxError() const { return config.resolution() / 2.0; }
};

// ============================================================================
// "EL VIDIENTE": TABLA PLANA DE ADYACENCIA (conteo real + determinista)
// ============================================================================

struct alignas(64) VidenteTable {
    uint32_t neighbors[MAX_SUBCUBOS][MAX_NEIGHBORS];
    uint8_t  num_neighbors[MAX_SUBCUBOS];

    void buildFromCooccurrence(const std::vector<std::pair<uint32_t, uint32_t>>& cooccurrences,
                               size_t num_subcubos) {
        num_subcubos = std::min(num_subcubos, MAX_SUBCUBOS);
        std::fill(std::begin(num_neighbors), std::end(num_neighbors), uint8_t{0});

        // Matriz plana de conteos (4 MB para 1024 subcubos) -> determinista,
        // sin hash maps ni orden de insercion dependiente de la plataforma.
        std::vector<uint32_t> counts(num_subcubos * num_subcubos, 0);
        for (const auto& [a, b] : cooccurrences) {
            if (a < num_subcubos && b < num_subcubos && a != b) {
                counts[a * num_subcubos + b]++;
                counts[b * num_subcubos + a]++;
            }
        }

        std::vector<std::pair<uint32_t, uint32_t>> cand;
        cand.reserve(num_subcubos);
        for (size_t i = 0; i < num_subcubos; ++i) {
            cand.clear();
            for (size_t j = 0; j < num_subcubos; ++j) {
                uint32_t c = counts[i * num_subcubos + j];
                if (c > 0) cand.emplace_back(static_cast<uint32_t>(j), c);
            }
            // Frecuencia descendente; empate -> id ascendente (determinista).
            std::sort(cand.begin(), cand.end(),
                [](const auto& x, const auto& y) {
                    if (x.second != y.second) return x.second > y.second;
                    return x.first < y.first;
                });

            size_t top_n = std::min<size_t>(MAX_NEIGHBORS, cand.size());
            num_neighbors[i] = static_cast<uint8_t>(top_n);
            for (size_t j = 0; j < top_n; ++j) {
                neighbors[i][j] = cand[j].first;
            }
        }
    }

    // Prediccion causal: dado el subcubo activo del token t, devuelve los
    // candidatos del token t+1.
    bool predicts(uint32_t current, uint32_t next) const {
        uint8_t n = num_neighbors[current];
        for (uint8_t i = 0; i < n; ++i) {
            if (neighbors[current][i] == next) return true;
        }
        return false;
    }
};

// Prefetch de `lines` lineas de cache (1..64) por cada vecino predicho.
inline void prefetch_next_subcubes(const VidenteTable& table,
                                   uint32_t current_active,
                                   const float* arena_base,
                                   size_t lines = LINES_PER_SUB) {
    uint8_t count = table.num_neighbors[current_active];
    lines = std::min(lines, LINES_PER_SUB);
    for (uint8_t i = 0; i < count; ++i) {
        uint32_t next_subcube = table.neighbors[current_active][i];
        const char* base = reinterpret_cast<const char*>(
            arena_base + (static_cast<size_t>(next_subcube) * SUBCUBE_SIZE));
        for (size_t line = 0; line < lines; ++line) {
            __builtin_prefetch(base + line * CACHE_LINE, 0, 3);
        }
    }
}

// Control: prefetch de subcubos aleatorios (prediccion sin informacion).
inline void prefetch_random_subcubes(size_t num_subcubos,
                                     const float* arena_base,
                                     uint32_t& rng_state,
                                     size_t lines) {
    // xorshift32 rapido y determinista
    auto next_rand = [&]() -> uint32_t {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 17;
        rng_state ^= rng_state << 5;
        return rng_state;
    };
    size_t lines_clamped = std::min(lines, LINES_PER_SUB);
    for (size_t i = 0; i < MAX_NEIGHBORS; ++i) {
        uint32_t sub = next_rand() % static_cast<uint32_t>(num_subcubos);
        const char* base = reinterpret_cast<const char*>(
            arena_base + (static_cast<size_t>(sub) * SUBCUBE_SIZE));
        for (size_t line = 0; line < lines_clamped; ++line) {
            __builtin_prefetch(base + line * CACHE_LINE, 0, 3);
        }
    }
}

// ============================================================================
// CUBO COMO MEMORIA: Búsqueda por Morton + Ventana Local
// ============================================================================

struct PrecomputedResult {
    uint64_t morton_index;
    std::array<double, 3> input_region;
    std::array<float, OUTPUT_DIM> output;
};

class SemanticLookupTable {
private:
    std::vector<PrecomputedResult> sparse_results;

    static double distance3D(const std::array<double, 3>& a,
                             const std::array<double, 3>& b) {
        double dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    }

public:
    void reserve(size_t n) { sparse_results.reserve(n); }

    void add_result(uint64_t morton, std::array<double, 3> region,
                    std::array<float, OUTPUT_DIM> output) {
        sparse_results.push_back({morton, region, output});
    }

    void build_and_sort() {
        std::sort(sparse_results.begin(), sparse_results.end(),
            [](const auto& a, const auto& b) {
                return a.morton_index < b.morton_index;
            });
        sparse_results.shrink_to_fit();
    }

    // NOTA: la ventana en orden Morton NO garantiza que el vecino euclidiano
    // mas cercano este dentro de +-window; es una aproximacion. Para Fase 2
    // conviene indexar por celda/supercubo Morton y sus celdas adyacentes.
    std::optional<std::array<float, OUTPUT_DIM>> lookup(
        const std::array<double, 3>& input_coord,
        uint64_t target_morton,
        float tolerance = 0.01,
        size_t window = 200
    ) const {
        auto it = std::lower_bound(sparse_results.begin(), sparse_results.end(),
                                    target_morton,
            [](const PrecomputedResult& a, uint64_t b) {
                return a.morton_index < b;
            });

        auto dist_begin = std::distance(sparse_results.begin(), it);
        auto start_it = std::prev(it, std::min<size_t>(window, static_cast<size_t>(dist_begin)));
        auto dist_end = std::distance(it, sparse_results.end());
        auto end_it = std::next(it, std::min<size_t>(window, static_cast<size_t>(dist_end)));

        for (auto check_it = start_it; check_it != end_it; ++check_it) {
            if (distance3D(check_it->input_region, input_coord) < tolerance) {
                return check_it->output;
            }
        }
        return std::nullopt;
    }

    size_t size() const { return sparse_results.size(); }
};

// ============================================================================
// GENERACION DE DATOS SINTETICOS CON ESTRUCTURA (para train/test honesto)
// ============================================================================
// Modelo: SUB id -> cluster = id / CLUSTER_SIZE. Con prob. P_IN_CLUSTER el
// siguiente token cae en otro miembro del mismo cluster; si no, uniforme en
// todos los subcubos. Esto emula co-ocurrencia real y permite medir acierto.

constexpr size_t CLUSTER_SIZE = 8;
constexpr double P_IN_CLUSTER = 0.80;

std::vector<uint32_t> generate_sequence(size_t n, size_t num_subcubos,
                                        uint32_t seed, double p_in_cluster) {
    std::vector<uint32_t> seq;
    seq.reserve(n);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_int_distribution<uint32_t> any(0, static_cast<uint32_t>(num_subcubos - 1));

    uint32_t cur = 0;
    for (size_t i = 0; i < n; ++i) {
        seq.push_back(cur);
        if (u01(gen) < p_in_cluster) {
            uint32_t cluster_start = (cur / CLUSTER_SIZE) * CLUSTER_SIZE;
            uint32_t offset = static_cast<uint32_t>(gen() % (CLUSTER_SIZE - 1));
            // otro miembro distinto del actual dentro del cluster
            uint32_t local = cur - cluster_start;
            if (offset >= local) offset++;
            cur = cluster_start + (offset % CLUSTER_SIZE);
        } else {
            cur = any(gen);
        }
    }
    return seq;
}

// ============================================================================
// BENCHMARK ROBUSTO (anti-DCE, warm-up, repeticiones, mediana)
// ============================================================================

struct BenchStats {
    long long median_us;
    long long min_us;
    long long max_us;
    float checksum;
};

// mode: 0 = sin prefetch, 1 = prefetch Vidente, 2 = prefetch aleatorio
BenchStats run_benchmark_robust(const std::vector<SubcuboData>& subcubos,
                                const VidenteTable& vidente,
                                const std::vector<uint32_t>& access_pattern,
                                bool use_prefetching,
                                const std::string& label,
                                size_t prefetch_lines = LINES_PER_SUB,
                                bool random_control = false,
                                int num_runs = 5,
                                bool verbose = true) {
    const float* arena_base = subcubos[0].data.data();

    // Warm-up: toca realmente los datos (no solo instrucciones prefetch).
    {
        volatile float warm = 0.0f;
        size_t warm_n = std::min<size_t>(100, access_pattern.size());
        for (size_t i = 0; i < warm_n; ++i) {
            uint32_t a = access_pattern[i];
            for (size_t j = 0; j < SUBCUBE_SIZE; j += 64) {
                warm += subcubos[a].data[j];
            }
        }
        (void)warm;
    }

    std::vector<long long> times;
    times.reserve(num_runs);
    float last_checksum = 0.0f;

    for (int run = 0; run < num_runs; ++run) {
        uint32_t rng_state = 0x9E3779B9u ^ static_cast<uint32_t>(run * 2654435761u);

        auto start = std::chrono::high_resolution_clock::now();

        float dummy_sum = 0.0f;
        for (uint32_t active_id : access_pattern) {
            if (use_prefetching) {
                if (random_control) {
                    prefetch_random_subcubes(subcubos.size(), arena_base,
                                             rng_state, prefetch_lines);
                } else {
                    prefetch_next_subcubes(vidente, active_id, arena_base,
                                           prefetch_lines);
                }
            }

            dummy_sum += std::accumulate(subcubos[active_id].data.begin(),
                                         subcubos[active_id].data.end(), 0.0f);

            uint8_t count = vidente.num_neighbors[active_id];
            for (uint8_t i = 0; i < count; ++i) {
                uint32_t neighbor_id = vidente.neighbors[active_id][i];
                dummy_sum += std::accumulate(subcubos[neighbor_id].data.begin(),
                                             subcubos[neighbor_id].data.end(), 0.0f);
            }
        }

        auto end = std::chrono::high_resolution_clock::now();
        // Anti-DCE: forzamos que el resultado del trabajo sea observable.
        volatile float sink = dummy_sum;
        last_checksum = sink;
        times.push_back(std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
    }

    std::sort(times.begin(), times.end());
    BenchStats st;
    st.median_us = times[times.size() / 2];
    st.min_us = times.front();
    st.max_us = times.back();
    st.checksum = last_checksum;

    if (verbose) {
        std::cout << "[" << label << "]\n";
        std::cout << "  Tiempo mediana: " << st.median_us << " us"
                  << "  (min/max: " << st.min_us << " / " << st.max_us << " us)\n";
        std::cout << "  Runs: " << times.size()
                  << "  checksum: " << std::fixed << std::setprecision(3) << st.checksum << "\n\n";
        std::cout.unsetf(std::ios::fixed);
    }
    return st;
}

// ============================================================================
// MAIN
// ============================================================================

int main(int argc, char** argv) {
    size_t force_subcubos = 0;
    if (argc > 1) force_subcubos = static_cast<size_t>(std::stoul(argv[1]));

    std::cout << "╔════════════════════════════════════════════════════════════╗\n";
    std::cout << "║  SEMANTIC GEOMETRY v1.2 - Benchmark Honesto (Fase 1)       ║\n";
    std::cout << "╚════════════════════════════════════════════════════════════╝\n\n";

    // 1. Mapper
    SpaceConfig config;
    SemanticCubeMapper mapper(config);
    std::cout << "[1] Configuracion del Cubo Semantico:\n";
    std::cout << "  Rango: [" << config.min_val << ", " << config.max_val << "]\n";
    std::cout << "  Bits por eje: " << config.bits_per_axis
              << "  Niveles: " << config.levels() << "\n";
    std::cout << "  Resolucion: " << config.resolution()
              << "  Error maximo: +-" << mapper.maxError() << "\n\n";

    // 2. Arena de subcubos
    const size_t NUM_SUBCUBOS = force_subcubos ? force_subcubos : MAX_SUBCUBOS;
    constexpr size_t N_TOTAL = 200000;
    constexpr size_t N_TRAIN = 160000; // 80% train, 20% test (secuencia, no aleatorio)

    std::cout << "[2] Creando " << NUM_SUBCUBOS << " subcubos contiguos ("
              << (NUM_SUBCUBOS * SUBCUBE_BYTES) / (1024 * 1024) << " MB)...\n";
    std::vector<SubcuboData> subcubos(NUM_SUBCUBOS);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& sub : subcubos) {
        std::generate(sub.data.begin(), sub.data.end(), [&]() { return dist(gen); });
    }

    // 3. Secuencia sintetica con estructura + split train/test
    std::cout << "[3] Generando secuencia (" << N_TOTAL << " tokens, "
              << CLUSTER_SIZE << " por cluster, p_in_cluster=" << P_IN_CLUSTER << ")...\n";
    auto sequence = generate_sequence(N_TOTAL, NUM_SUBCUBOS, 20261218, P_IN_CLUSTER);

    std::vector<std::pair<uint32_t, uint32_t>> cooccurrences;
    cooccurrences.reserve(N_TRAIN);
    for (size_t i = 0; i + 1 < N_TRAIN; ++i) {
        cooccurrences.emplace_back(sequence[i], sequence[i + 1]);
    }

    VidenteTable vidente{};
    vidente.buildFromCooccurrence(cooccurrences, NUM_SUBCUBOS);
    std::cout << "  Pares de entrenamiento: " << cooccurrences.size() << "\n";

    // 4. Evaluacion de acierto del Vidente en el split de PRUEBA
    size_t test_total = 0, test_hits = 0;
    for (size_t i = N_TRAIN; i + 1 < N_TOTAL; ++i) {
        test_total++;
        if (vidente.predicts(sequence[i], sequence[i + 1])) test_hits++;
    }
    double hit_rate = test_total ? static_cast<double>(test_hits) / test_total : 0.0;
    std::cout << "  Acierto Vidente (test, no visto en train): "
              << test_hits << "/" << test_total
              << " = " << std::fixed << std::setprecision(2) << (hit_rate * 100.0) << "%\n\n";
    std::cout.unsetf(std::ios::fixed);

    // Patron de acceso = secuencia de prueba (causal, no generada desde la tabla)
    constexpr size_t N_ACCESS = 5000;
    std::vector<uint32_t> test_pattern(sequence.begin() + N_TRAIN,
                                       sequence.begin() + N_TRAIN + N_ACCESS);
    std::cout << "[4] Patron de acceso: " << test_pattern.size()
              << " tokens del split de prueba.\n\n";

    // 5. Benchmarks: orden alternado, anti-DCE, control aleatorio
    std::cout << "[5] Benchmarks (mediana de 5 runs, warm-up, checksum verificado):\n";
    std::cout << "─────────────────────────────────────────────────────────\n";

    auto b_no1   = run_benchmark_robust(subcubos, vidente, test_pattern, false,
                                        "SIN prefetching (run 1)");
    auto b_pf8   = run_benchmark_robust(subcubos, vidente, test_pattern, true,
                                        "CON Vidente, 8 lineas (run 1)", 8);
    auto b_pf64  = run_benchmark_robust(subcubos, vidente, test_pattern, true,
                                        "CON Vidente, 64 lineas = subcubo completo (run 1)", LINES_PER_SUB);
    auto b_rand  = run_benchmark_robust(subcubos, vidente, test_pattern, true,
                                        "CONTROL prefetch aleatorio, 64 lineas (run 1)", LINES_PER_SUB, true);
    auto b_pf64b = run_benchmark_robust(subcubos, vidente, test_pattern, true,
                                        "CON Vidente, 64 lineas (run 2)", LINES_PER_SUB);
    auto b_no2   = run_benchmark_robust(subcubos, vidente, test_pattern, false,
                                        "SIN prefetching (run 2)");

    std::cout << "─────────────────────────────────────────────────────────\n";
    std::cout << "Resumen (mediana us):\n";
    std::cout << "  SIN prefetch (run1/run2):        " << b_no1.median_us << " / " << b_no2.median_us << "\n";
    std::cout << "  Vidente  8 lineas:               " << b_pf8.median_us << "\n";
    std::cout << "  Vidente 64 lineas (run1/run2):   " << b_pf64.median_us << " / " << b_pf64b.median_us << "\n";
    std::cout << "  Aleatorio 64 lineas (control):   " << b_rand.median_us << "\n";
    long long base_avg = (b_no1.median_us + b_no2.median_us) / 2;
    if (base_avg > 0) {
        auto pct = [&](long long v) {
            return 100.0 * static_cast<double>(base_avg - v) / base_avg;
        };
        std::cout << "  Mejora Vidente 64 vs baseline:   "
                  << std::fixed << std::setprecision(1) << pct(b_pf64b.median_us) << "%\n";
        std::cout << "  Mejora control aleatorio:        "
                  << pct(b_rand.median_us) << "%\n\n";
        std::cout.unsetf(std::ios::fixed);
    }

    // 6. Prueba de mapeo Morton
    std::cout << "[6] Prueba de mapeo Cubo <-> Von Neumann:\n";
    Coordinate3D punto{-0.345678901234567, 0.876543210987654, -0.123456789012345};
    uint64_t indice = mapper.coordinateToIndex(punto);
    Coordinate3D recuperado = mapper.indexToCoordinate(indice);
    std::cout << std::fixed << std::setprecision(15);
    std::cout << "  Original:   (" << punto.x << ", " << punto.y << ", " << punto.z << ")\n";
    std::cout << "  Indice:     " << indice << "\n";
    std::cout << "  Recuperado: (" << recuperado.x << ", " << recuperado.y << ", " << recuperado.z << ")\n";
    std::cout << "  Error max:  " << std::abs(recuperado.x - punto.x) << ", "
              << std::abs(recuperado.y - punto.y) << ", "
              << std::abs(recuperado.z - punto.z) << "\n\n";

    // 7. Prueba Lookup Table
    std::cout << "[7] Prueba de SemanticLookupTable:\n";
    SemanticLookupTable lookup;
    lookup.reserve(1000);
    for (int i = 0; i < 1000; ++i) {
        Coordinate3D c{dist(gen), dist(gen), dist(gen)};
        std::array<float, OUTPUT_DIM> out;
        std::generate(out.begin(), out.end(), [&]() { return dist(gen); });
        lookup.add_result(mapper.coordinateToIndex(c), {c.x, c.y, c.z}, out);
    }
    lookup.build_and_sort();
    std::cout << "  Resultados precomputados: " << lookup.size() << "\n";
    auto hit = lookup.lookup({punto.x, punto.y, punto.z}, indice, 0.05);
    std::cout << "  Lookup tolerancia 0.05: " << (hit ? "HIT" : "MISS (esperado, punto no precomputado)") << "\n\n";

    std::cout << "╔════════════════════════════════════════════════════════════╗\n";
    std::cout << "║  FIN DEL BENCHMARK                                         ║\n";
    std::cout << "╚════════════════════════════════════════════════════════════╝\n";
    std::cout << "\nPara medir cache misses reales: ./scripts/run_with_perf.sh\n";
    return 0;
}
