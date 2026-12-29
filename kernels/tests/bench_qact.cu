// kernels/tests/bench_qact.cu — T1.7: throughput quantize aktivasi Q8_1 & dequant Q8_0.
// DoD: >= 30 GB/s (dihitung dari byte masuk + byte keluar per elemen).
#include "pascal_sm61.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    PascalContext* ctx = nullptr;
    if (pascal_ctx_create(&ctx) != PASCAL_OK) {
        std::printf("ctx gagal\n");
        return 1;
    }
    const size_t n_elems = (64ull << 20) / 4;  // 16 M elemen = 64 MiB fp32
    const size_t q8_1_bytes = n_elems / 32 * PASCAL_Q8_1_BLOCK_BYTES;
    const size_t q8_0_bytes = n_elems / 32 * PASCAL_Q8_0_BLOCK_BYTES;

    uint64_t d_x = 0, d_q1 = 0, d_q0 = 0, d_y = 0;
    if (pascal_malloc(ctx, n_elems * 4, &d_x) != PASCAL_OK || pascal_malloc(ctx, q8_1_bytes, &d_q1) != PASCAL_OK ||
        pascal_malloc(ctx, q8_0_bytes, &d_q0) != PASCAL_OK || pascal_malloc(ctx, n_elems * 4, &d_y) != PASCAL_OK) {
        std::printf("alloc gagal: %s\n", pascal_last_error(ctx));
        return 1;
    }
    std::vector<float> h(n_elems);
    for (size_t i = 0; i < n_elems; ++i) h[i] = std::sin((double)i * 0.001) * 2.f;
    pascal_copy_h2d_sync(ctx, d_x, h.data(), n_elems * 4);

    const int iters = 20;
    auto run = [&](const char* name, auto&& fn, double bytes_per_elem) {
        for (int i = 0; i < 3; ++i) {
            if (fn() != PASCAL_OK) { std::printf("%-22s ERROR: %s\n", name, pascal_last_error(ctx)); return; }
        }
        pascal_device_sync(ctx);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) fn();
        pascal_device_sync(ctx);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double gb = (double)n_elems * bytes_per_elem * iters / 1e9;
        std::printf("%-22s %7.2f ms  %7.2f GB/s\n", name, sec / iters * 1e3, gb / sec);
    };

    run("quantize_act_q8_1", [&] { return pascal_quantize_act_q8_1(ctx, d_x, d_q1, 1, (int32_t)n_elems); },
        4.0 + 40.0 / 32.0);
    // isi q8_0 dari q8_1 (layout sama-sama 32 blok; cukup untuk benchmark baca)
    run("dequant_q8_0_f32", [&] { return pascal_dequant_q8_0_f32(ctx, d_q0, d_y, (int64_t)n_elems, 0); },
        (double)PASCAL_Q8_0_BLOCK_BYTES / 32.0 + 4.0);

    pascal_free(ctx, d_x); pascal_free(ctx, d_q1); pascal_free(ctx, d_q0); pascal_free(ctx, d_y);
    pascal_ctx_destroy(ctx);
    return 0;
}
