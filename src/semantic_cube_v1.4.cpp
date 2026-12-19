// ============================================================================
// SEMANTIC GEOMETRY v1.4 - Fase 1: Mapa de regimenes del prefetch causal
// ============================================================================
// Pregunta: ¿en que regimen (tamano de working set, carga de computo por
// token, distancia temporal de prefetch) paga el prefetch causal del Vidente?
//
// Barrido:
//  - Arena: 16 MB (4096 subcubos), 64 MB (16384), 256 MB (65536), todas > L3.
//  - Carga densa por token: ninguna (memory-bound puro), ligera, pesada (~2us).
//  - Prefetch: Vidente depth=1/2 top-1, 8 vs 64 lineas, control aleatorio.
//  - Medicion intercalada round-robin para cancelar deriva termica.
//  - Anti-DCE: sink volatile + checksum identico entre modos (se verifica).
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
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

constexpr size_t MAX_SUBCUBOS  = 65536; // 65536 * 4 KB = 256 MB
constexpr size_t MAX_NEIGHBORS = 8;
constexpr size_t SUBCUBE_SIZE  = 1024;  // floats
constexpr size_t SUBCUBE_BYTES = SUBCUBE_SIZE * sizeof(float); // 4 KB
constexpr size_t CACHE_LINE    = 64;
constexpr size_t LINES_PER_SUB = SUBCUBE_BYTES / CACHE_LINE;   // 64

struct alignas(64) SubcuboData {
    std::array<float, SUBCUBE_SIZE> data;
};

struct VidenteTable {
    uint32_t neighbors[MAX_SUBCUBOS][MAX_NEIGHBORS];
    uint8_t  num_neighbors[MAX_SUBCUBOS];

    void build(const std::vector<std::pair<uint32_t, uint32_t>>& co, size_t n) {
        n = std::min(n, MAX_SUBCUBOS);
        std::fill(std::begin(num_neighbors), std::end(num_neighbors), uint8_t{0});
        std::vector<std::unordered_map<uint32_t, uint32_t>> freq(n);
        for (const auto& [a, b] : co) {
            if (a < n && b < n && a != b) freq[a][b]++;
        }
        std::vector<std::pair<uint32_t, uint32_t>> cand;
        for (size_t i = 0; i < n; ++i) {
            cand.assign(freq[i].begin(), freq[i].end());
            std::sort(cand.begin(), cand.end(), [](const auto& x, const auto& y) {
                if (x.second != y.second) return x.second > y.second;
                return x.first < y.first;
            });
            size_t top = std::min<size_t>(MAX_NEIGHBORS, cand.size());
            num_neighbors[i] = static_cast<uint8_t>(top);
            for (size_t j = 0; j < top; ++j) neighbors[i][j] = cand[j].first;
        }
    }

    uint32_t predictChain(uint32_t cur, int depth) const {
        uint32_t p = cur;
        for (int d = 0; d < depth; ++d) {
            if (num_neighbors[p] == 0) break;
            p = neighbors[p][0];
        }
        return p;
    }

    bool predicts(uint32_t cur, uint32_t nxt) const {
        uint8_t c = num_neighbors[cur];
        for (uint8_t i = 0; i < c; ++i) if (neighbors[cur][i] == nxt) return true;
        return false;
    }
};

constexpr size_t CLUSTER_SIZE = 8;
constexpr double P_IN_CLUSTER = 0.80;

std::vector<uint32_t> generate_sequence(size_t n_tokens, size_t num_subcubos,
                                        uint32_t seed) {
    std::vector<uint32_t> perm(num_subcubos);
    std::iota(perm.begin(), perm.end(), 0u);
    std::mt19937 pgen(seed ^ 0xA5A5A5A5u);
    std::shuffle(perm.begin(), perm.end(), pgen);

    size_t num_clusters = (num_subcubos + CLUSTER_SIZE - 1) / CLUSTER_SIZE;
    std::vector<std::vector<uint32_t>> members(num_clusters);
    for (size_t id = 0; id < num_subcubos; ++id) {
        members[perm[id] % num_clusters].push_back(static_cast<uint32_t>(id));
    }
    std::vector<uint32_t> next_in_ring(num_subcubos);
    for (const auto& mem : members) {
        for (size_t j = 0; j < mem.size(); ++j) {
            next_in_ring[mem[j]] = mem[(j + 1) % mem.size()];
        }
    }

    std::vector<uint32_t> seq;
    seq.reserve(n_tokens);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_int_distribution<uint32_t> any(0, static_cast<uint32_t>(num_subcubos - 1));
    uint32_t cur = members[0][0];
    for (size_t i = 0; i < n_tokens; ++i) {
        seq.push_back(cur);
        cur = (u01(gen) < P_IN_CLUSTER) ? next_in_ring[cur] : any(gen);
    }
    return seq;
}

// Kernel denso configurable (matvec MxN). iters=0 => sin computo.
struct ComputeKernel {
    size_t M, N;
    std::vector<float> W;
    std::array<float, 256> x;

    ComputeKernel(size_t m, size_t n) : M(m), N(n), W(m * n) {
        std::mt19937 gen(7);
        std::uniform_real_distribution<float> d(-1.0f, 1.0f);
        for (auto& w : W) w = d(gen);
        for (auto& v : x) v = d(gen);
    }

    float run() const {
        if (M == 0) return 0.0f;
        const float* w = W.data();
        const float* xp = x.data();
        float total = 0.0f;
        for (size_t m = 0; m < M; ++m) {
            const float* row = w + m * N;
            float s = 0.0f;
            for (size_t n = 0; n < N; ++n) s += row[n] * xp[n];
            total += s;
        }
        return total;
    }
};

inline void prefetch_subcube(const float* arena_base, uint32_t id, size_t lines) {
    const char* base = reinterpret_cast<const char*>(
        arena_base + static_cast<size_t>(id) * SUBCUBE_SIZE);
    lines = std::min(lines, LINES_PER_SUB);
    for (size_t l = 0; l < lines; ++l) {
        __builtin_prefetch(base + l * CACHE_LINE, 0, 3);
    }
}

struct Params {
    int mode;       // 0 none, 1 vidente chain, 2 random
    int depth;      // profundidad de cadena para vidente (1 o 2)
    size_t lines;   // lineas a prefetchear
    size_t consume_lines;
};

long long measure_once(const std::vector<SubcuboData>& subcubos,
                       const VidenteTable& vidente,
                       const std::vector<uint32_t>& pattern,
                       const ComputeKernel& kernel,
                       const Params& p, int run, float& checksum_out) {
    const float* arena_base = subcubos[0].data.data();
    uint32_t rng = 0x9E3779B9u ^ static_cast<uint32_t>(run * 2654435761u + 1u);
    auto next_rand = [&]() -> uint32_t {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng;
    };
    const size_t consume_floats = std::min(p.consume_lines, LINES_PER_SUB) * (CACHE_LINE / sizeof(float));

    auto t0 = std::chrono::steady_clock::now();
    float dummy = 0.0f;
    for (uint32_t active : pattern) {
        const float* ptr = subcubos[active].data.data();
        float s = 0.0f;
        for (size_t j = 0; j < consume_floats; ++j) s += ptr[j];
        dummy += s;

        if (p.mode == 1) {
            uint32_t pred = vidente.predictChain(active, p.depth);
            prefetch_subcube(arena_base, pred, p.lines);
        } else if (p.mode == 2) {
            uint32_t pred = next_rand() % static_cast<uint32_t>(subcubos.size());
            prefetch_subcube(arena_base, pred, p.lines);
        }

        if (kernel.M > 0) dummy += kernel.run();
    }
    auto t1 = std::chrono::steady_clock::now();
    volatile float sink = dummy;
    checksum_out = sink;
    return std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
}

struct Stats { long long med, mn, mx; };

int main() {
    std::cout << "╔════════════════════════════════════════════════════════════╗\n";
    std::cout << "║  SEMANTIC GEOMETRY v1.4 - Mapa de regimenes del prefetch   ║\n";
    std::cout << "╚════════════════════════════════════════════════════════════╝\n\n";

    const std::vector<size_t> arenas = {4096, 16384, 65536}; // 16, 64, 256 MB
    struct KernelDef { std::string name; size_t M, N; };
    const std::vector<KernelDef> kdefs = {
        {"sin computo (memory-bound)", 0, 0},
        {"ligero (matvec 4x64)", 4, 64},
        {"pesado (matvec 16x128)", 16, 128},
    };

    // Calibrar kernels
    std::cout << "[0] Calibracion de kernels (us/token, aprox):\n";
    for (const auto& kd : kdefs) {
        ComputeKernel k(kd.M, kd.N);
        volatile float sink = 0.0f;
        auto t0 = std::chrono::steady_clock::now();
        float acc = 0.0f;
        const int iters = 200000;
        for (int i = 0; i < iters; ++i) acc += k.run();
        auto t1 = std::chrono::steady_clock::now();
        sink = acc; (void)sink;
        double us = std::chrono::duration_cast<std::chrono::duration<double, std::micro>>(t1 - t0).count() / iters;
        std::cout << "  " << kd.name << ": " << std::fixed << std::setprecision(3) << us << " us\n";
    }
    std::cout << std::defaultfloat << "\n";

    constexpr size_t N_ACCESS = 2000;
    constexpr int ROUNDS = 7;

    for (size_t arena : arenas) {
        size_t arena_mb = arena * SUBCUBE_BYTES / (1024 * 1024);
        size_t n_train = std::max<size_t>(160000, arena * 20); // ~20 visitas/subcubo
        size_t n_test = 5000;
        size_t n_total = n_train + n_test;

        std::cout << "══════════════════════════════════════════════════════════════\n";
        std::cout << "ARENA: " << arena << " subcubos = " << arena_mb << " MB"
                  << "  (train=" << n_train << " tokens)\n";

        std::vector<SubcuboData> subcubos(arena);
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto& sub : subcubos) {
            std::generate(sub.data.begin(), sub.data.end(), [&]() { return dist(gen); });
        }

        auto seq = generate_sequence(n_total, arena, 20261218 + static_cast<uint32_t>(arena));
        std::vector<std::pair<uint32_t, uint32_t>> co;
        co.reserve(n_train);
        for (size_t i = 0; i + 1 < n_train; ++i) co.emplace_back(seq[i], seq[i + 1]);

        auto vidente = std::make_unique<VidenteTable>();
        vidente->build(co, arena);
        co.clear(); co.shrink_to_fit();

        size_t hits = 0, tot = 0;
        for (size_t i = n_train; i + 1 < n_total; ++i) {
            tot++;
            if (vidente->predicts(seq[i], seq[i + 1])) hits++;
        }
        std::cout << "  Acierto Vidente topk (test): "
                  << std::fixed << std::setprecision(2)
                  << 100.0 * static_cast<double>(hits) / tot << "%\n";
        std::cout.unsetf(std::ios::fixed);

        std::vector<uint32_t> pattern(seq.begin() + n_train,
                                      seq.begin() + n_train + N_ACCESS);

        for (const auto& kd : kdefs) {
            ComputeKernel kernel(kd.M, kd.N);
            std::vector<std::pair<std::string, Params>> cfgs = {
                {"SIN prefetch",            {0, 1, 64, 64}},
                {"Vidente d1 64L",          {1, 1, 64, 64}},
                {"Vidente d1 8L",           {1, 1, 8,  64}},
                {"Vidente d2 64L",          {1, 2, 64, 64}},
                {"CONTROL aleatorio 64L",   {2, 1, 64, 64}},
            };
            std::vector<std::vector<long long>> samples(cfgs.size());
            std::vector<float> chk(cfgs.size(), 0.0f);
            bool ok = true;

            // warm-up general
            {
                float warm = kernel.run();
                for (size_t i = 0; i < pattern.size(); ++i) warm += subcubos[pattern[i]].data[i % SUBCUBE_SIZE];
                volatile float sink = warm; (void)sink;
            }

            for (int round = 0; round < ROUNDS + 1; ++round) {
                bool fwd = (round % 2 == 0);
                for (size_t idx = 0; idx < cfgs.size(); ++idx) {
                    size_t ci = fwd ? idx : cfgs.size() - 1 - idx;
                    float cs = 0.0f;
                    long long us = measure_once(subcubos, *vidente, pattern, kernel,
                                                cfgs[ci].second, round, cs);
                    if (round >= 1) {
                        samples[ci].push_back(us);
                        if (!chk[ci]) chk[ci] = cs;
                        else if (std::fabs(chk[ci] - cs) > 1e-3f) ok = false;
                    }
                }
            }

            std::cout << "  -- Carga: " << kd.name << "  (checksum identico: "
                      << (ok ? "SI" : "NO") << ")\n";
            std::vector<Stats> st(cfgs.size());
            for (size_t ci = 0; ci < cfgs.size(); ++ci) {
                auto v = samples[ci];
                std::sort(v.begin(), v.end());
                st[ci] = {v[v.size() / 2], v.front(), v.back()};
            }
            long long base = st[0].med;
            for (size_t ci = 0; ci < cfgs.size(); ++ci) {
                double gain = base > 0 ? 100.0 * static_cast<double>(base - st[ci].med) / base : 0.0;
                std::cout << "     " << std::left << std::setw(24) << cfgs[ci].first << std::right
                          << " med=" << std::setw(7) << st[ci].med << " us"
                          << "  min=" << std::setw(7) << st[ci].mn << " us"
                          << "  vs base=" << std::fixed << std::setprecision(2)
                          << std::setw(7) << gain << "%\n";
                std::cout.unsetf(std::ios::fixed);
            }
        }
        std::cout << "\n";
    }

    std::cout << "╔════════════════════════════════════════════════════════════╗\n";
    std::cout << "║  FIN DEL MAPA DE REGIMENES                                 ║\n";
    std::cout << "╚════════════════════════════════════════════════════════════╝\n";
    return 0;
}
