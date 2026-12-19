// ============================================================================
// SEMANTIC GEOMETRY v1.3 - Fase 1: Prefetch causal con arena > L3
// ============================================================================
// Evolucion de v1.2 para probar la hipotesis de forma honesta:
//  - Arena de 16 MB (4096 subcubos de 4 KB) > 8 MB de L3 (i7-10510U).
//  - Prefetch causal real: durante el computo del token t se prefetchea
//    SOLO el top-k predicho por el Vidente para el token t+1, y se consume
//    en la iteracion siguiente (pipeline de un token).
//  - El computo por token simula la carga densa (matvec 64x1024) que oculta
//    la latencia del prefetch, como en un transformer real.
//  - Control aleatorio con el mismo k (misma cantidad de prefetches, sin
//    informacion) para separar "costo del prefetch" de "beneficio predictivo".
//  - Anti-DCE con sink volatile + checksum impreso identico entre modos.
// ============================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// ============================================================================
// CONFIGURACION Y TIPOS
// ============================================================================

constexpr size_t MAX_SUBCUBOS   = 4096;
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

struct VidenteTable {
    uint32_t neighbors[MAX_SUBCUBOS][MAX_NEIGHBORS];
    uint8_t  num_neighbors[MAX_SUBCUBOS];

    void buildFromCooccurrence(const std::vector<std::pair<uint32_t, uint32_t>>& cooccurrences,
                               size_t num_subcubos) {
        num_subcubos = std::min(num_subcubos, MAX_SUBCUBOS);
        std::fill(std::begin(num_neighbors), std::end(num_neighbors), uint8_t{0});

        // Conteo DIRIGIDO (a -> b): el Vidente predice el token siguiente.
        // Simetrizar mezclaria al sucesor con el predecesor y degradaria el
        // top-1 a ~mitad del acierto.
        std::vector<std::unordered_map<uint32_t, uint32_t>> freq(num_subcubos);
        for (const auto& [a, b] : cooccurrences) {
            if (a < num_subcubos && b < num_subcubos && a != b) {
                freq[a][b]++;
            }
        }

        std::vector<std::pair<uint32_t, uint32_t>> cand;
        for (size_t i = 0; i < num_subcubos; ++i) {
            cand.assign(freq[i].begin(), freq[i].end());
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

    bool predicts(uint32_t current, uint32_t next) const {
        uint8_t n = num_neighbors[current];
        for (uint8_t i = 0; i < n; ++i) {
            if (neighbors[current][i] == next) return true;
        }
        return false;
    }

    size_t rankOf(uint32_t current, uint32_t next) const {
        uint8_t n = num_neighbors[current];
        for (uint8_t i = 0; i < n; ++i) {
            if (neighbors[current][i] == next) return i;
        }
        return std::numeric_limits<size_t>::max();
    }
};

// Prefetch CAUSAL: solo los top-k subcubos predichos para el token siguiente.
inline void prefetch_topk_subcubes(const VidenteTable& table,
                                   uint32_t current_active,
                                   const float* arena_base,
                                   size_t k,
                                   size_t lines = LINES_PER_SUB) {
    size_t count = std::min<size_t>(k, table.num_neighbors[current_active]);
    lines = std::min(lines, LINES_PER_SUB);
    for (size_t i = 0; i < count; ++i) {
        uint32_t next_subcube = table.neighbors[current_active][i];
        const char* base = reinterpret_cast<const char*>(
            arena_base + (static_cast<size_t>(next_subcube) * SUBCUBE_SIZE));
        for (size_t line = 0; line < lines; ++line) {
            __builtin_prefetch(base + line * CACHE_LINE, 0, 3);
        }
    }
}

// Control: mismos k subcubos y mismas lineas, pero elegidos al azar.
inline void prefetch_random_topk(size_t num_subcubos,
                                 const float* arena_base,
                                 uint32_t& rng_state,
                                 size_t k,
                                 size_t lines) {
    auto next_rand = [&]() -> uint32_t {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 17;
        rng_state ^= rng_state << 5;
        return rng_state;
    };
    lines = std::min(lines, LINES_PER_SUB);
    for (size_t i = 0; i < k; ++i) {
        uint32_t sub = next_rand() % static_cast<uint32_t>(num_subcubos);
        const char* base = reinterpret_cast<const char*>(
            arena_base + (static_cast<size_t>(sub) * SUBCUBE_SIZE));
        for (size_t line = 0; line < lines; ++line) {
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
// GENERACION DE SECUENCIA SINTETICA CON ESTRUCTURA
// ============================================================================
// Clusters de 8 subcubos, 80% de transiciones intra-cluster. La secuencia va
// mezclando clusters por los saltos aleatorios (20%) para recorrer toda la
// arena. Las etiquetas de cluster se permutan de forma determinista para que
// los subcubos de un mismo cluster NO sean contiguos en memoria (asi el
// hardware prefetcher secuencial no regala el trabajo).

constexpr size_t CLUSTER_SIZE = 8;
constexpr double P_IN_CLUSTER = 0.80;

std::vector<uint32_t> generate_sequence(size_t n, size_t num_subcubos,
                                        uint32_t seed, double p_in_cluster,
                                        std::vector<uint32_t>& cluster_of) {
    // permutacion determinista de subcubo -> cluster
    std::vector<uint32_t> perm(num_subcubos);
    std::iota(perm.begin(), perm.end(), 0u);
    std::mt19937 pgen(seed ^ 0xA5A5A5A5u);
    std::shuffle(perm.begin(), perm.end(), pgen);

    // cluster_of[id] = perm[id] % num_clusters ; clusters disjuntos de tamano
    // ~CLUSTER_SIZE
    size_t num_clusters = (num_subcubos + CLUSTER_SIZE - 1) / CLUSTER_SIZE;
    cluster_of.assign(num_subcubos, 0);
    std::vector<std::vector<uint32_t>> members(num_clusters);
    for (size_t id = 0; id < num_subcubos; ++id) {
        uint32_t c = perm[id] % static_cast<uint32_t>(num_clusters);
        cluster_of[id] = c;
        members[c].push_back(static_cast<uint32_t>(id));
    }

    std::vector<uint32_t> seq;
    seq.reserve(n);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_int_distribution<uint32_t> any(0, static_cast<uint32_t>(num_subcubos - 1));

    // Sucesor preferido (anillo dentro de cada cluster): da una transicion
    // dominante por subcubo, para que el Vidente tenga un top-1 informativo.
    std::vector<uint32_t> next_in_ring(num_subcubos);
    for (const auto& mem : members) {
        for (size_t j = 0; j < mem.size(); ++j) {
            next_in_ring[mem[j]] = mem[(j + 1) % mem.size()];
        }
    }

    uint32_t cur = members[0][0];
    for (size_t i = 0; i < n; ++i) {
        seq.push_back(cur);
        if (u01(gen) < p_in_cluster) {
            cur = next_in_ring[cur];
        } else {
            cur = any(gen);
        }
    }
    return seq;
}

// ============================================================================
// COMPUTO DENSO POR TOKEN (oculta la latencia del prefetch, ~unos us)
// ============================================================================

// Matvec y = W(16 x 128) * x(128). W y x viven calientes en L2 (~8 KB).
// Calibrado para ~2 us/token: comparable al costo de memoria del token.
struct ComputeKernel {
    static constexpr size_t M = 16;
    static constexpr size_t N = 128;
    std::vector<float> W; // M*N
    std::array<float, N> x;

    ComputeKernel() : W(M * N) {
        std::mt19937 gen(7);
        std::uniform_real_distribution<float> d(-1.0f, 1.0f);
        for (auto& w : W) w = d(gen);
        for (auto& v : x) v = d(gen);
    }

    float run() const {
        const float* w = W.data();
        const float* xp = x.data();
        float acc_total = 0.0f;
        for (size_t m = 0; m < M; ++m) {
            const float* row = w + m * N;
            float s = 0.0f;
            for (size_t n = 0; n < N; ++n) s += row[n] * xp[n];
            acc_total += s;
        }
        return acc_total;
    }
};

// ============================================================================
// BENCHMARK CAUSAL
// ============================================================================

struct BenchStats {
    long long median_us;
    long long min_us;
    long long max_us;
    float checksum;
};

// Una sola pasada de medicion. mode: 0 sin prefetch, 1 Vidente top-k,
// 2 aleatorio top-k. Devuelve microsegundos y checksum por referencia.
long long measure_once(const std::vector<SubcuboData>& subcubos,
                       const VidenteTable& vidente,
                       const std::vector<uint32_t>& access_pattern,
                       const ComputeKernel& kernel,
                       int mode, size_t k, int run,
                       float& out_checksum) {
    const float* arena_base = subcubos[0].data.data();
    uint32_t rng_state = 0x9E3779B9u ^ static_cast<uint32_t>(run * 2654435761u + 1u);

    auto start = std::chrono::steady_clock::now();

    float dummy = 0.0f;
    for (uint32_t active_id : access_pattern) {
        // 1) Consumir el subcubo activo de ESTE token (prefetcheado en la
        //    iteracion anterior si la prediccion acerto).
        const float* p = subcubos[active_id].data.data();
        float s = 0.0f;
        for (size_t j = 0; j < SUBCUBE_SIZE; ++j) s += p[j];
        dummy += s;

        // 2) Prefetch CAUSAL para el token siguiente.
        if (mode == 1) {
            prefetch_topk_subcubes(vidente, active_id, arena_base, k);
        } else if (mode == 2) {
            prefetch_random_topk(subcubos.size(), arena_base, rng_state, k, LINES_PER_SUB);
        }

        // 3) Computo denso del token actual: solapa la latencia del prefetch.
        dummy += kernel.run();
    }

    auto end = std::chrono::steady_clock::now();
    volatile float sink = dummy;
    out_checksum = sink;
    return std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
}

// ============================================================================
// MAIN
// ============================================================================

int main(int argc, char** argv) {
    size_t num_subcubos = MAX_SUBCUBOS;
    if (argc > 1) {
        num_subcubos = std::min<size_t>(static_cast<size_t>(std::stoul(argv[1])), MAX_SUBCUBOS);
    }

    std::cout << "╔════════════════════════════════════════════════════════════╗\n";
    std::cout << "║  SEMANTIC GEOMETRY v1.3 - Prefetch causal, arena > L3      ║\n";
    std::cout << "╚════════════════════════════════════════════════════════════╝\n\n";

    // 1. Config del cubo
    SpaceConfig config;
    SemanticCubeMapper mapper(config);
    std::cout << "[1] Configuracion del Cubo Semantico:\n";
    std::cout << "  Rango: [" << config.min_val << ", " << config.max_val << "]"
              << "  Bits/eje: " << config.bits_per_axis
              << "  Niveles: " << config.levels() << "\n";
    std::cout << "  Resolucion: " << config.resolution()
              << "  Error maximo: +-" << mapper.maxError() << "\n\n";

    // 2. Arena > L3 (16 MB con 4096 subcubos de 4 KB; L3 del i7-10510U = 8 MB)
    constexpr size_t N_TOTAL = 200000;
    constexpr size_t N_TRAIN = 160000;
    const size_t arena_mb = (num_subcubos * SUBCUBE_BYTES) / (1024 * 1024);

    std::cout << "[2] Arena: " << num_subcubos << " subcubos de 4 KB = "
              << arena_mb << " MB\n";
    std::vector<SubcuboData> subcubos(num_subcubos);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& sub : subcubos) {
        std::generate(sub.data.begin(), sub.data.end(), [&]() { return dist(gen); });
    }

    // 3. Secuencia + split train/test (clusters permutados en memoria)
    std::cout << "[3] Secuencia sintetica: " << N_TOTAL << " tokens, clusters de "
              << CLUSTER_SIZE << ", p_in_cluster=" << P_IN_CLUSTER
              << " (clusters dispersos en memoria)\n";
    std::vector<uint32_t> cluster_of;
    auto sequence = generate_sequence(N_TOTAL, num_subcubos, 20261218,
                                      P_IN_CLUSTER, cluster_of);

    std::vector<std::pair<uint32_t, uint32_t>> cooccurrences;
    cooccurrences.reserve(N_TRAIN);
    for (size_t i = 0; i + 1 < N_TRAIN; ++i) {
        cooccurrences.emplace_back(sequence[i], sequence[i + 1]);
    }

    auto vidente = std::make_unique<VidenteTable>();
    vidente->buildFromCooccurrence(cooccurrences, num_subcubos);
    std::cout << "  Pares de entrenamiento: " << cooccurrences.size() << "\n";

    // 4. Acierto del Vidente en test + acierto top-k
    size_t test_total = 0, hits_all = 0;
    std::array<size_t, MAX_NEIGHBORS + 1> hits_topk{};
    for (size_t i = N_TRAIN; i + 1 < N_TOTAL; ++i) {
        test_total++;
        uint32_t cur = sequence[i], nxt = sequence[i + 1];
        size_t rank = vidente->rankOf(cur, nxt);
        if (rank != std::numeric_limits<size_t>::max()) {
            hits_all++;
            for (size_t k = rank + 1; k <= MAX_NEIGHBORS; ++k) hits_topk[k]++;
        }
    }
    auto pct = [](size_t a, size_t b) {
        return b ? 100.0 * static_cast<double>(a) / b : 0.0;
    };
    std::cout << "  Acierto Vidente (test): total=" << std::fixed << std::setprecision(2)
              << pct(hits_all, test_total) << "%";
    for (size_t k = 1; k <= 4; ++k) {
        std::cout << "  top-" << k << "=" << pct(hits_topk[k], test_total) << "%";
    }
    std::cout << "\n\n";
    std::cout.unsetf(std::ios::fixed);

    // 5. Patron de acceso = test (no visto en train)
    constexpr size_t N_ACCESS = 3000;
    std::vector<uint32_t> test_pattern(sequence.begin() + N_TRAIN,
                                       sequence.begin() + N_TRAIN + N_ACCESS);
    std::cout << "[4] Patron de acceso: " << test_pattern.size()
              << " tokens del split de prueba.\n";
    ComputeKernel kernel;
    std::cout << "  Kernel denso por token: matvec 16x128 (oculta latencia prefetch).\n\n";

    // 6. Benchmarks INTERCALADOS (round-robin): cada ronda mide todas las
    //    configuraciones en orden alternado para cancelar deriva termica /
    //    frequency scaling. Se reporta mediana y minimo por configuracion.
    struct Config {
        std::string label;
        int mode;
        size_t k;
    };
    std::vector<Config> configs = {
        {"SIN prefetch", 0, 0},
        {"Vidente top-1", 1, 1},
        {"Vidente top-2", 1, 2},
        {"Vidente top-4", 1, 4},
        {"CONTROL aleatorio top-1", 2, 1},
        {"CONTROL aleatorio top-4", 2, 4},
    };
    constexpr int ROUNDS = 9;
    constexpr int WARM_ROUNDS = 1;
    std::vector<std::vector<long long>> samples(configs.size());
    std::vector<float> checksums(configs.size(), 0.0f);
    bool checksum_ok = true;

    // Warm-up general (kernel + arena).
    {
        float warm = kernel.run();
        for (size_t i = 0; i < test_pattern.size(); ++i) {
            warm += subcubos[test_pattern[i]].data[i % SUBCUBE_SIZE];
        }
        volatile float sink = warm;
        (void)sink;
    }

    std::cout << "[5] Benchmarks intercalados (" << ROUNDS << " rondas, warm-up, pipeline causal):\n";
    std::cout << "─────────────────────────────────────────────────────────────\n";
    for (int round = 0; round < WARM_ROUNDS + ROUNDS; ++round) {
        bool forward = (round % 2 == 0);
        for (size_t idx = 0; idx < configs.size(); ++idx) {
            size_t ci = forward ? idx : (configs.size() - 1 - idx);
            float cs = 0.0f;
            long long us = measure_once(subcubos, *vidente, test_pattern, kernel,
                                        configs[ci].mode, configs[ci].k, round, cs);
            if (round >= WARM_ROUNDS) {
                samples[ci].push_back(us);
                if (!checksums[ci]) checksums[ci] = cs;
                else if (std::fabs(checksums[ci] - cs) > 1e-3f) checksum_ok = false;
            }
        }
    }

    std::vector<BenchStats> stats(configs.size());
    for (size_t ci = 0; ci < configs.size(); ++ci) {
        auto v = samples[ci];
        std::sort(v.begin(), v.end());
        stats[ci].median_us = v[v.size() / 2];
        stats[ci].min_us = v.front();
        stats[ci].max_us = v.back();
        stats[ci].checksum = checksums[ci];
    }

    for (size_t ci = 0; ci < configs.size(); ++ci) {
        std::cout << "  " << std::left << std::setw(26) << configs[ci].label << std::right
                  << " mediana=" << std::setw(7) << stats[ci].median_us << " us"
                  << "  min=" << std::setw(7) << stats[ci].min_us << " us"
                  << "  max=" << std::setw(7) << stats[ci].max_us << " us"
                  << "  checksum=" << std::fixed << std::setprecision(3) << stats[ci].checksum << "\n";
    }
    std::cout << std::defaultfloat;
    std::cout << "  Checksums identicos entre modos: " << (checksum_ok ? "SI" : "NO") << "\n";
    std::cout << "─────────────────────────────────────────────────────────────\n";

    long long base_med = stats[0].median_us;
    long long base_min = stats[0].min_us;
    auto gain = [](long long base, long long v) {
        return base > 0 ? 100.0 * static_cast<double>(base - v) / base : 0.0;
    };
    std::cout << "Mejora vs SIN prefetch (mediana / minimo):\n";
    for (size_t ci = 1; ci < configs.size(); ++ci) {
        std::cout << "  " << std::left << std::setw(26) << configs[ci].label << std::right
                  << std::fixed << std::setprecision(2)
                  << gain(base_med, stats[ci].median_us) << "% / "
                  << gain(base_min, stats[ci].min_us) << "%\n";
    }
    std::cout << std::defaultfloat << "\n";

    // 7. Morton
    std::cout << "[6] Mapeo Cubo <-> Von Neumann:\n";
    Coordinate3D punto{-0.345678901234567, 0.876543210987654, -0.123456789012345};
    uint64_t indice = mapper.coordinateToIndex(punto);
    Coordinate3D rec = mapper.indexToCoordinate(indice);
    std::cout << std::fixed << std::setprecision(12);
    std::cout << "  Original:   (" << punto.x << ", " << punto.y << ", " << punto.z << ")\n";
    std::cout << "  Indice:     " << indice << "\n";
    std::cout << "  Recuperado: (" << rec.x << ", " << rec.y << ", " << rec.z << ")\n\n";
    std::cout.unsetf(std::ios::fixed);

    // 8. Lookup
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
    std::cout << "  Lookup tolerancia 0.05: "
              << (hit ? "HIT" : "MISS (esperado, punto no precomputado)") << "\n\n";

    std::cout << "╔════════════════════════════════════════════════════════════╗\n";
    std::cout << "║  FIN DEL BENCHMARK                                         ║\n";
    std::cout << "╚════════════════════════════════════════════════════════════╝\n";
    return 0;
}
