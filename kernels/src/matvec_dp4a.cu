// kernels/src/matvec_dp4a.cu — T1.2: Q8_0 weight x Q8_1 activation via __dp4a.
// Dipakai untuk decode M<=4 (bandwidth-bound): bobot dibaca SEKALI untuk semua baris.
#include "pascal_sm61.h"
#include "pascal_internal.h"
#include <cuda_fp16.h>
#include <cstdint>

struct __align__(2) block_q8_0 {
    __half d;
    int8_t qs[32];
};
struct __align__(4) block_q8_1 {
    float d;
    float s;
    int8_t qs[32];
};

// Satu blok CUDA = satu baris output. Setiap thread menangani blok-k secara bergiliran
// untuk semua baris aktivasi (M <= 4) sekaligus -> satu pembacaan bobot untuk M baris.
template <int MAXM>
__global__ void matvec_q8_0_dp4a_kernel(const block_q8_0* __restrict__ w,
                                       const block_q8_1* __restrict__ x,
                                       float* __restrict__ y,
                                       int n_out, int k_blocks, int m_rows) {
    const int row = blockIdx.x;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const int nthreads = blockDim.x;

    float acc[MAXM];
#pragma unroll
    for (int m = 0; m < MAXM; ++m) acc[m] = 0.f;

    for (int b = lane; b < k_blocks; b += nthreads) {
        const block_q8_0 wb = w[(size_t)row * k_blocks + b];   // 34 B, koalesen per-blok
        const int* wq = reinterpret_cast<const int*>(wb.qs);
        const float wd = __half2float(wb.d);
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m >= m_rows) break;
            const block_q8_1 xb = x[(size_t)m * k_blocks + b];
            const int* xq = reinterpret_cast<const int*>(xb.qs);
            int sum = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) sum = __dp4a(wq[i], xq[i], sum);   // 8 x 4 byte = 32 elemen
            acc[m] += (float)sum * wd * xb.d;
        }
    }

    // Reduksi antar-thread (warp shuffle + shared).
    __shared__ float red[MAXM][256];
#pragma unroll
    for (int m = 0; m < MAXM; ++m) red[m][lane] = acc[m];
    __syncthreads();
    for (int stride = nthreads / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
#pragma unroll
            for (int m = 0; m < MAXM; ++m) red[m][lane] += red[m][lane + stride];
        }
        __syncthreads();
    }
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < MAXM; ++m) if (m < m_rows) y[(size_t)m * n_out + row] = red[m][0];
    }
}

__global__ void quantize_q8_1_kernel(const float* __restrict__ x, block_q8_1* __restrict__ y,
                                     int n_tokens, int k_blocks) {
    const int t = blockIdx.y;
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tokens || b >= k_blocks) return;
    const float* src = x + ((size_t)t * k_blocks + b) * 32;
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(src[i]));
    const float d = amax / 127.f;
    const float inv = d != 0.f ? 1.f / d : 0.f;
    block_q8_1 o;
    o.d = d;
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        int q = (int)lrintf(src[i] * inv);
        q = max(-127, min(127, q));
        o.qs[i] = (int8_t)q;
        sum += q;
    }
    o.s = d * (float)sum;
    y[(size_t)t * k_blocks + b] = o;
}

extern "C" PascalStatus pascal_quantize_act_q8_1(PascalContext* c, uint64_t x_f32, uint64_t x_q8_1,
                                                 int32_t n_tokens, int32_t k_dim) {
    if (!c || !x_f32 || !x_q8_1 || n_tokens <= 0 || k_dim <= 0 || (k_dim % 32)) return PASCAL_ERR_INVALID;
    int kb = k_dim / 32;
    dim3 grid((kb + 63) / 64, n_tokens);
    quantize_q8_1_kernel<<<grid, 64, 0, pstream(c, 0)>>>((const float*)x_f32, (block_q8_1*)x_q8_1, n_tokens, kb);
    cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

extern "C" PascalStatus pascal_linear_q8_0_dp4a(PascalContext* c, uint64_t w_q8_0, uint64_t x_q8_1,
                                                uint64_t y_f32, int32_t m_rows, int32_t n_out,
                                                int32_t k_dim, int stream_id) {
    if (!c || !w_q8_0 || !x_q8_1 || !y_f32 || m_rows <= 0 || m_rows > 4 || n_out <= 0 || k_dim <= 0 || (k_dim % 32))
        return PASCAL_ERR_INVALID;
    int kb = k_dim / 32;
    int threads = kb >= 256 ? 256 : (kb >= 128 ? 128 : 64);
    auto* w = (const block_q8_0*)w_q8_0;
    auto* x = (const block_q8_1*)x_q8_1;
    auto* y = (float*)y_f32;
    if (m_rows <= 2)
        matvec_q8_0_dp4a_kernel<2><<<n_out, threads, 0, pstream(c, stream_id)>>>(w, x, y, n_out, kb, m_rows);
    else
        matvec_q8_0_dp4a_kernel<4><<<n_out, threads, 0, pstream(c, stream_id)>>>(w, x, y, n_out, kb, m_rows);
    cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}
