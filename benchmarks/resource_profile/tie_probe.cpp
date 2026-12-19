#include "qwgeo/application/load_model.hpp"
#include "qwgeo/ports/dequantizer.hpp"
#include <cmath>
#include <iostream>
#include <vector>
#include <algorithm>
int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "uso: tie_probe model.gguf\n"; return 1; }
    auto m = qwgeo::application::load_model(argv[1]);
    if (!m) { std::cerr << "load error: " << m.error() << "\n"; return 1; }
    auto dq = qwgeo::ports::create_dequantizer();
    const std::size_t H = m->hidden_dim;
    const std::size_t vocab = m->token_embd.num_elements() / H;
    std::vector<float> a(H), b(H);
    double sum_cos = 0.0, min_cos = 1e9, max_cos = -1e9;
    double sum_rel = 0.0, max_rel = 0.0, max_abs = 0.0;
    std::size_t n = 0;
    const std::size_t step = std::max<std::size_t>(1, vocab / 2048);
    double na = 0, nb = 0;
    for (std::size_t t = 0; t < vocab; t += step) {
        m->token_embd.dequantize_range_into(t * H, H, std::span<float>(a.data(), H), *dq);
        m->output.dequantize_range_into(t * H, H, std::span<float>(b.data(), H), *dq);
        double dot = 0.0, aa = 0.0, bb = 0.0, dd = 0.0;
        for (std::size_t j = 0; j < H; ++j) {
            double x = a[j], y = b[j];
            dot += x * y; aa += x * x; bb += y * y; dd += (x - y) * (x - y);
        }
        double cos = (aa > 0 && bb > 0) ? dot / std::sqrt(aa * bb) : 0.0;
        double rel = (aa > 0) ? std::sqrt(dd / aa) : 0.0;
        sum_cos += cos; min_cos = std::min(min_cos, cos); max_cos = std::max(max_cos, cos);
        sum_rel += rel; max_rel = std::max(max_rel, rel);
        na += aa; nb += bb;
        for (std::size_t j = 0; j < H; ++j) max_abs = std::max(max_abs, std::abs(double(a[j]) - double(b[j])));
        n++;
    }
    std::cout << "rows_samples=" << n << " step=" << step << " H=" << H << "\n";
    std::cout << "cos mean=" << sum_cos / n << " min=" << min_cos << " max=" << max_cos << "\n";
    std::cout << "relL2 mean=" << sum_rel / n << " max=" << max_rel << " maxAbsDiff=" << max_abs << "\n";
    std::cout << "norm_ratio token_embd/output=" << std::sqrt(na / nb) << "\n";
    return 0;
}
