// kernels/src/dequant_wide.cu — T1.3: Wide-dequant Q8_0 -> FP32 + cublasSgemm (jalur prefill).
//
// Kenapa FP32 dan bukan FP16: GP104 (sm_61) punya throughput FP16 1:64 dibanding FP32,
// sedangkan tensor core tidak ada. SGEMM FP32 dengan bobot terdequant terbukti ~2x lebih
// cepat daripada cuBLAS beroperasi FP16 pada kartu ini (lihat atomic-engine/prefill_q8_gemm).
#include "pascal_sm61.h"
#include "pascal_internal.h"
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdint>

struct __align__(2) block_q8_0 {
    __half d;
    int8_t qs[32];
};

__global__ void dequant_q8_0_kernel(const block_q8_0* __restrict__ w, float* __restrict__ out,
                                    long long n_blocks) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;
    const block_q8_0 b = w[i];
    const float d = __half2float(b.d);
    float* dst = out + i * 32;
#pragma unroll
    for (int k = 0; k < 32; ++k) dst[k] = d * (float)b.qs[k];
}

extern "C" PascalStatus pascal_dequant_q8_0_f32(PascalContext* c, uint64_t w_q8_0, uint64_t out_f32,
                                                int64_t n_elems, int stream_id) {
    if (!c || !w_q8_0 || !out_f32 || n_elems <= 0 || (n_elems % 32)) return PASCAL_ERR_INVALID;
    long long nb = n_elems / 32;
    int threads = 256;
    long long blocks = (nb + threads - 1) / threads;
    dequant_q8_0_kernel<<<(unsigned)blocks, threads, 0, pstream(c, stream_id)>>>(
        (const block_q8_0*)w_q8_0, (float*)out_f32, nb);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

// Butuh handle cuBLAS milik konteks; disediakan lewat fungsi internal di context.cu.
extern "C" void* pascal_internal_cublas(PascalContext* c);

// y[m,n] = x[m,k] * W[n,k]^T  (semua row-major)
extern "C" PascalStatus pascal_linear_prefill_f32(PascalContext* c, uint64_t w_q8_0, uint64_t x_f32,
                                                  uint64_t y_f32, uint64_t scratch_f32,
                                                  uint64_t scratch_bytes, int32_t m, int32_t n_out,
                                                  int32_t k_dim, int stream_id) {
    if (!c || !w_q8_0 || !x_f32 || !y_f32 || !scratch_f32 || m <= 0 || n_out <= 0 || k_dim <= 0 ||
        (k_dim % 32))
        return PASCAL_ERR_INVALID;
    const uint64_t row_bytes = (uint64_t)k_dim * 4;
    const int32_t tile_rows = (int32_t)(scratch_bytes / row_bytes);
    if (tile_rows <= 0) return PASCAL_ERR_INVALID;

    cublasHandle_t h = (cublasHandle_t)pascal_internal_cublas(c);
    if (!h) return PASCAL_ERR_INVALID;

    const float alpha = 1.f, beta = 0.f;
    for (int32_t r0 = 0; r0 < n_out; r0 += tile_rows) {
        const int32_t rows = (n_out - r0) < tile_rows ? (n_out - r0) : tile_rows;
        PascalStatus st = pascal_dequant_q8_0_f32(c, w_q8_0 + (uint64_t)r0 * (k_dim / 32) * 34,
                                                  scratch_f32, (int64_t)rows * k_dim, stream_id);
        if (st != PASCAL_OK) return st;
        // Column-major: C(n,m) = W(k,n)^T * x(k,m)
        cublasStatus_t bs = cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, m, k_dim, &alpha,
                                        (const float*)scratch_f32, k_dim, (const float*)x_f32, k_dim,
                                        &beta, (float*)y_f32 + r0, n_out);
        if (bs != CUBLAS_STATUS_SUCCESS) return PASCAL_ERR_CUDA;
    }
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}
