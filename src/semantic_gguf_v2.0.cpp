// ============================================================================
// SEMANTIC GEOMETRY v2.0 - Pesos GGUF reales (Qwen2.5-1.5B Q4_K_M, 1.12 GB)
// ============================================================================
// Objetivo: llevar el test de prefetch del modelo sintetico a la memoria real
// de un GGUF (mmap, 1.12 GB >> L3 8 MB). Se tratan los bytes del archivo como
// una arena de bloques de 4 KB ("subcubos") SIN reinterpretar floats (los
// pesos cuantizados no son floats): se leen como uint8_t / uint64_t.
//
// Dos experimentos:
//  A) Lectura secuencial del archivo completo (equivale a un token denso que
//     recorre todos los pesos): baseline vs prefetch software adelantado.
//     Mide GB/s reales -> techo de tokens/s por bus de memoria.
//  B) Acceso disperso causal sobre bloques de 4 KB del archivo (tipo Fovea):
//     secuencia con transicion dominante (80% anillo intra-cluster, 20% salto
//     aleatorio) mapeada a direcciones reales del GGUF. Prefetch Vidente top-1
//     con 1/4/8/16/64 lineas vs baseline vs control aleatorio.
// ============================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

constexpr size_t BLOCK_SIZE = 4096; // "subcubo" = 1 bloque de 4 KB
constexpr size_t CACHE_LINE = 64;
constexpr size_t LINES_PER_BLOCK = BLOCK_SIZE / CACHE_LINE; // 64
constexpr size_t MAX_NEIGHBORS = 8;

struct RingModel {
    std::vector<uint32_t> next_in_ring;

    void init(uint32_t num_blocks, uint32_t seed) {
        constexpr size_t CLUSTER = 8;
        std::vector<uint32_t> perm(num_blocks);
        std::iota(perm.begin(), perm.end(), 0u);
        std::mt19937 pgen(seed ^ 0xA5A5A5A5u);
        std::shuffle(perm.begin(), perm.end(), pgen);
        size_t num_clusters = (num_blocks + CLUSTER - 1) / CLUSTER;
        std::vector<std::vector<uint32_t>> members(num_clusters);
        for (size_t id = 0; id < num_blocks; ++id) {
            members[perm[id] % num_clusters].push_back(static_cast<uint32_t>(id));
        }
        next_in_ring.assign(num_blocks, 0);
        for (const auto& mem : members) {
            for (size_t j = 0; j < mem.size(); ++j) {
                next_in_ring[mem[j]] = mem[(j + 1) % mem.size()];
            }
        }
    }
};

std::vector<uint32_t> generate_sequence(size_t n, RingModel& ring,
                                        uint32_t seed, double p_ring) {
    uint32_t nb = static_cast<uint32_t>(ring.next_in_ring.size());
    std::vector<uint32_t> seq;
    seq.reserve(n);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_int_distribution<uint32_t> any(0, nb - 1);
    uint32_t cur = 0;
    for (size_t i = 0; i < n; ++i) {
        seq.push_back(cur);
        cur = (u01(gen) < p_ring) ? ring.next_in_ring[cur] : any(gen);
    }
    return seq;
}

// Vidente minimo: dado cur, aprende el sucesor mas frecuente (top-1) y top-k.
struct Vidente1 {
    std::vector<uint32_t> top1;
    std::vector<uint32_t> topk; // [block * MAX_NEIGHBORS + j]

    void build(const std::vector<std::pair<uint32_t, uint32_t>>& co, uint32_t nb) {
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> nexts(nb);
        for (const auto& [a, b] : co) {
            if (a >= nb || b >= nb || a == b) continue;
            auto& v = nexts[a];
            bool found = false;
            for (auto& p : v) {
                if (p.first == b) { p.second++; found = true; break; }
            }
            if (!found) v.emplace_back(b, 1);
        }
        top1.assign(nb, 0);
        topk.assign(static_cast<size_t>(nb) * MAX_NEIGHBORS, 0);
        for (uint32_t i = 0; i < nb; ++i) {
            auto& v = nexts[i];
            std::sort(v.begin(), v.end(), [](const auto& x, const auto& y) {
                if (x.second != y.second) return x.second > y.second;
                return x.first < y.first;
            });
            size_t top = std::min<size_t>(MAX_NEIGHBORS, v.size());
            if (top > 0) top1[i] = v[0].first;
            for (size_t j = 0; j < top; ++j) {
                topk[static_cast<size_t>(i) * MAX_NEIGHBORS + j] = v[j].first;
            }
        }
    }

    uint32_t predict(uint32_t cur) const { return top1[cur]; }
};

// Kernel ligero para ocultar latencia del prefetch (~0.17 us/token).
struct LightKernel {
    static constexpr size_t M = 4, N = 64;
    std::vector<float> W;
    std::array<float, N> x;
    LightKernel() : W(M * N) {
        std::mt19937 g(7);
        std::uniform_real_distribution<float> d(-1.0f, 1.0f);
        for (auto& w : W) w = d(g);
        for (auto& v : x) v = d(g);
    }
    float run() const {
        float total = 0.0f;
        for (size_t m = 0; m < M; ++m) {
            const float* row = W.data() + m * N;
            float s = 0.0f;
            for (size_t n = 0; n < N; ++n) s += row[n] * x[n];
            total += s;
        }
        return total;
    }
};

inline uint64_t sum_block(const uint8_t* base) {
    uint64_t s = 0;
    const uint64_t* p = reinterpret_cast<const uint64_t*>(base);
    for (size_t i = 0; i < BLOCK_SIZE / sizeof(uint64_t); ++i) s += p[i];
    return s;
}

inline void prefetch_block_lines(const uint8_t* base, size_t lines) {
    lines = std::min(lines, LINES_PER_BLOCK);
    for (size_t l = 0; l < lines; ++l) {
        __builtin_prefetch(base + l * CACHE_LINE, 0, 3);
    }
}

struct Result { long long med_us, min_us, max_us; };

int main(int argc, char** argv) {
    std::string path = "/home/marco/source/repos/qwen-quant-lab/models/qwen15-Q4_K_M.gguf";
    if (argc > 1) path = argv[1];

    std::cout << "╔════════════════════════════════════════════════════════════╗\n";
    std::cout << "║  SEMANTIC GEOMETRY v2.0 - GGUF real (Qwen2.5-1.5B Q4_K_M)  ║\n";
    std::cout << "╚════════════════════════════════════════════════════════════╝\n\n";

    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) { std::cerr << "No se pudo abrir: " << path << "\n"; return 1; }
    struct stat st{};
    if (fstat(fd, &st) != 0) { std::cerr << "fstat fallo\n"; close(fd); return 1; }
    size_t file_size = static_cast<size_t>(st.st_size);
    void* map = mmap(nullptr, file_size, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) { std::cerr << "mmap fallo\n"; close(fd); return 1; }
    madvise(map, file_size, MADV_SEQUENTIAL);
    const uint8_t* data = static_cast<const uint8_t*>(map);
    size_t num_blocks = file_size / BLOCK_SIZE;

    std::cout << "[0] Archivo: " << path << "\n";
    std::cout << "    Tamano: " << std::fixed << std::setprecision(2)
              << file_size / (1024.0 * 1024.0 * 1024.0) << " GiB ("
              << file_size << " bytes), " << num_blocks << " bloques de 4 KB\n\n";
    std::cout.unsetf(std::ios::fixed);

    // ------------------------------------------------------------------
    // A) Lectura secuencial del archivo completo
    // ------------------------------------------------------------------
    std::cout << "[1] A) Lectura SECUENCIAL del GGUF completo (token denso):\n";
    std::cout << "    configs intercalados, 3 rondas\n";
    struct SeqCfg { std::string label; size_t ahead_blocks; size_t lines; };
    std::vector<SeqCfg> seq_cfgs = {
        {"sin prefetch software", 0, 0},
        {"prefetch +1 bloque, 8 lineas", 1, 8},
        {"prefetch +1 bloque, 64 lineas", 1, 64},
        {"prefetch +4 bloques, 8 lineas", 4, 8},
    };
    // Warm-up: primera pasada completa para traer el archivo a page cache
    // (si no, la primera config mide I/O de disco en vez de RAM).
    {
        uint64_t warm = 0;
        for (size_t b = 0; b < num_blocks; ++b) warm += sum_block(data + b * BLOCK_SIZE);
        volatile uint64_t sink = warm; (void)sink;
    }

    constexpr int SEQ_ROUNDS = 3;
    std::vector<std::vector<double>> seq_gbps(seq_cfgs.size());
    std::vector<uint64_t> seq_chk(seq_cfgs.size(), 0);
    for (int round = 0; round < SEQ_ROUNDS; ++round) {
        for (size_t ci = 0; ci < seq_cfgs.size(); ++ci) {
            const auto& cfg = seq_cfgs[ci];
            uint64_t chk = 0;
            auto t0 = std::chrono::steady_clock::now();
            for (size_t b = 0; b < num_blocks; ++b) {
                if (cfg.ahead_blocks > 0 && b + cfg.ahead_blocks < num_blocks) {
                    prefetch_block_lines(data + (b + cfg.ahead_blocks) * BLOCK_SIZE, cfg.lines);
                }
                chk += sum_block(data + b * BLOCK_SIZE);
            }
            auto t1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count();
            seq_gbps[ci].push_back(file_size / sec / 1e9);
            if (!seq_chk[ci]) seq_chk[ci] = chk;
        }
    }
    bool ok_seq = true;
    for (size_t ci = 0; ci < seq_cfgs.size(); ++ci) {
        for (auto v : seq_chk) if (v != seq_chk[ci]) ok_seq = false;
        std::sort(seq_gbps[ci].begin(), seq_gbps[ci].end());
        double med = seq_gbps[ci][seq_gbps[ci].size() / 2];
        std::cout << "    " << std::left << std::setw(32) << seq_cfgs[ci].label << std::right
                  << " mediana=" << std::fixed << std::setprecision(2) << std::setw(6) << med << " GB/s"
                  << "  (min=" << seq_gbps[ci].front() << " max=" << seq_gbps[ci].back() << ")\n";
        std::cout.unsetf(std::ios::fixed);
    }
    std::cout << "    Checksums identicos entre modos: " << (ok_seq ? "SI" : "NO") << "\n\n";

    // Equivalente a tokens/s si cada token leyera todo el archivo (cota superior)
    double best_gbps = 0.0;
    for (auto& v : seq_gbps) best_gbps = std::max(best_gbps, v[v.size() / 2]);
    std::cout << "    Cota de tokens/s leyendo el archivo completo por token: "
              << std::fixed << std::setprecision(1)
              << best_gbps * 1e9 / file_size << " tok/s (proxy)\n\n";
    std::cout.unsetf(std::ios::fixed);

    // ------------------------------------------------------------------
    // B) Acceso disperso causal sobre bloques reales del GGUF
    // ------------------------------------------------------------------
    std::cout << "[2] B) Acceso DISPERSO causal (bloques reales de 4 KB del GGUF):\n";
    const size_t N_TRAIN = 2000000; // ~7 visitas por bloque (272k bloques)
    const size_t N_TEST = 5000;
    const size_t N_ACCESS = 3000;

    RingModel ring;
    ring.init(static_cast<uint32_t>(num_blocks), 20261218);
    auto seq = generate_sequence(N_TRAIN + N_TEST, ring, 20261218, 0.80);

    std::vector<std::pair<uint32_t, uint32_t>> co;
    co.reserve(N_TRAIN);
    for (size_t i = 0; i + 1 < N_TRAIN; ++i) co.emplace_back(seq[i], seq[i + 1]);

    Vidente1 vidente;
    vidente.build(co, static_cast<uint32_t>(num_blocks));
    co.clear(); co.shrink_to_fit();

    size_t hits = 0, tot = 0;
    for (size_t i = N_TRAIN; i + 1 < N_TRAIN + N_TEST; ++i) {
        tot++;
        if (vidente.predict(seq[i]) == seq[i + 1]) hits++;
    }
    std::cout << "    Acierto Vidente top-1 (test): " << std::fixed << std::setprecision(2)
              << 100.0 * static_cast<double>(hits) / tot << "%\n";
    std::cout.unsetf(std::ios::fixed);

    std::vector<uint32_t> pattern(seq.begin() + N_TRAIN, seq.begin() + N_TRAIN + N_ACCESS);
    LightKernel kernel;

    struct PfCfg { std::string label; int mode; size_t lines; };
    std::vector<PfCfg> cfgs = {
        {"SIN prefetch",            0, 0},
        {"Vidente top-1, 1 linea",  1, 1},
        {"Vidente top-1, 4 lineas", 1, 4},
        {"Vidente top-1, 8 lineas", 1, 8},
        {"Vidente top-1, 16 lineas",1, 16},
        {"Vidente top-1, 64 lineas",1, 64},
        {"CONTROL aleatorio, 8 lineas", 2, 8},
    };
    constexpr int ROUNDS = 7;
    std::vector<std::vector<long long>> samples(cfgs.size());
    std::vector<uint64_t> chk(cfgs.size(), 0);
    bool ok = true;

    // Warm-up
    {
        uint64_t warm = 0;
        for (size_t i = 0; i < 200; ++i) {
            warm += sum_block(data + seq[i] * BLOCK_SIZE);
            warm += static_cast<uint64_t>(kernel.run() * 1e3f) & 1u;
        }
        volatile uint64_t sink = warm; (void)sink;
    }

    for (int round = 0; round < ROUNDS + 1; ++round) {
        bool fwd = (round % 2 == 0);
        for (size_t idx = 0; idx < cfgs.size(); ++idx) {
            size_t ci = fwd ? idx : cfgs.size() - 1 - idx;
            const auto& cfg = cfgs[ci];
            uint32_t rng = 0x9E3779B9u ^ static_cast<uint32_t>(round * 2654435761u + 1u);
            auto next_rand = [&]() -> uint32_t {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng;
            };
            uint64_t checksum = 0;
            auto t0 = std::chrono::steady_clock::now();
            for (uint32_t active : pattern) {
                checksum += sum_block(data + static_cast<size_t>(active) * BLOCK_SIZE);
                uint32_t pred = 0;
                if (cfg.mode == 1) pred = vidente.predict(active);
                else if (cfg.mode == 2) pred = next_rand() % static_cast<uint32_t>(num_blocks);
                if (cfg.mode != 0) {
                    prefetch_block_lines(data + static_cast<size_t>(pred) * BLOCK_SIZE, cfg.lines);
                }
                volatile float ks = kernel.run();
                checksum += static_cast<uint64_t>(ks > 1e30f ? 1 : 0);
            }
            auto t1 = std::chrono::steady_clock::now();
            long long us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
            volatile uint64_t sink = checksum; (void)sink;
            if (round >= 1) {
                samples[ci].push_back(us);
                if (!chk[ci]) chk[ci] = checksum;
                else if (chk[ci] != checksum) ok = false;
            }
        }
    }

    std::cout << "    " << N_ACCESS << " tokens, " << ROUNDS
              << " rondas intercaladas, checksum identico: " << (ok ? "SI" : "NO") << "\n";
    std::vector<Result> res(cfgs.size());
    for (size_t ci = 0; ci < cfgs.size(); ++ci) {
        auto v = samples[ci];
        std::sort(v.begin(), v.end());
        res[ci] = {v[v.size() / 2], v.front(), v.back()};
    }
    long long base = res[0].med_us;
    double base_gbps = (static_cast<double>(N_ACCESS) * BLOCK_SIZE / 1e9) /
                       (base / 1e6);
    for (size_t ci = 0; ci < cfgs.size(); ++ci) {
        double gain = base > 0 ? 100.0 * static_cast<double>(base - res[ci].med_us) / base : 0.0;
        std::cout << "    " << std::left << std::setw(30) << cfgs[ci].label << std::right
                  << " med=" << std::setw(6) << res[ci].med_us << " us"
                  << "  min=" << std::setw(6) << res[ci].min_us
                  << "  vs base=" << std::fixed << std::setprecision(2)
                  << std::setw(7) << gain << "%\n";
        std::cout.unsetf(std::ios::fixed);
    }
    std::cout << "    Baseline: " << std::fixed << std::setprecision(2)
              << base_gbps << " GB/s efectivos en bloques dispersos\n\n";
    std::cout.unsetf(std::ios::fixed);

    std::cout << "Nota: el archivo esta en page cache / RAM; 1.1 GB >> L3 8 MB.\n";
    std::cout << "Cada bloque de 4 KB se lee como uint64 (sin reinterpretar floats).\n";

    munmap(map, file_size);
    close(fd);
    return 0;
}
