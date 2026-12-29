// kernels/src/router.cu — T1.4: router MoE (softmax/sigmoid + top-k deterministik).
//
// Determinisme adalah syarat keras: expert yang sama harus dipilih untuk vektor yang sama
// di setiap pemanggilan, apa pun urutan thread. Karena itu seleksi top-k dikerjakan serial
// oleh thread 0 dengan aturan "menang jika LEBIH BESAR" (bukan >=), sehingga pada nilai
// kembar expert berindeks kecil selalu menang.
#include "pascal_sm61.h"
#include "pascal_internal.h"
#include <cstdint>

#define ROUTER_THREADS 128

/* GEMV f32 satu baris (m=1), satu warp per baris, float4 coalesced. */
__global__ void gemv_f32_kernel(const float* __restrict__ w, const float* __restrict__ x,
                                       float* __restrict__ y, int n_out, int k) {
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp >= n_out) return;
    const int lane = threadIdx.x & 31;
    const float* row = w + (size_t)warp * k;
    float acc = 0.f;
    if ((k & 3) == 0 && (((size_t)row) & 15) == 0 && (((size_t)x) & 15) == 0) {
        const int k4 = k >> 2;
        const float4* r4 = (const float4*)row;
        const float4* x4 = (const float4*)x;
        for (int i = lane; i < k4; i += 32) {
            float4 a = __ldg(&r4[i]);
            float4 b = __ldg(&x4[i]);
            acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    } else {
        for (int i = lane; i < k; i += 32) acc += row[i] * x[i];
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[warp] = acc;
}

extern "C" PascalStatus pascal_gemv_f32(PascalContext* c, uint64_t w_f32_va, uint64_t x_f32_va,
                                                uint64_t y_f32_va, int32_t n_out, int32_t k_dim,
                                                int stream_id) {
    if (!c || !w_f32_va || !x_f32_va || !y_f32_va || n_out <= 0 || k_dim <= 0)
        return PASCAL_ERR_INVALID;
    const int WARPS = 8;
    const int blocks = (n_out + WARPS - 1) / WARPS;
    gemv_f32_kernel<<<blocks, WARPS * 32, 0, pstream(c, stream_id)>>>(
        (const float*)w_f32_va, (const float*)x_f32_va, (float*)y_f32_va, n_out, k_dim);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

__global__ void router_topk_kernel(const float* __restrict__ logits, int* __restrict__ out_idx,
                                   float* __restrict__ out_w, int n_experts, int k, int mode,
                                   int normalize, const float* __restrict__ bias) {
    extern __shared__ float smem[];
    float* p = smem;              // n_experts
    float* used = smem + n_experts;  // n_experts
    float* sel = smem + 2 * n_experts;  // mode 2 saja: skor seleksi (sigmoid+bias)

    const int t = blockIdx.x;
    const float* lg = logits + (size_t)t * n_experts;
    __shared__ float sel_v[ROUTER_THREADS];
    __shared__ int sel_i[ROUTER_THREADS];

    if (mode == 0) {
        // Samakan dengan CPU: NaN pada logits diperlakukan -inf agar tidak
        // meracuni max/sum softmax (semua expert lain tetap utuh).
        float lmax = -INFINITY;
        for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
            float x = lg[e] + (bias ? bias[e] : 0.f);
            if (x != x) x = -INFINITY;
            lmax = fmaxf(lmax, x);
        }
        __shared__ float redmax[ROUTER_THREADS];
        redmax[threadIdx.x] = lmax;
        __syncthreads();
        for (int st = blockDim.x / 2; st > 0; st >>= 1) {
            if (threadIdx.x < st) redmax[threadIdx.x] = fmaxf(redmax[threadIdx.x], redmax[threadIdx.x + st]);
            __syncthreads();
        }
        const float mx = redmax[0];
        __syncthreads();
        float lsum = 0.f;
        for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
            float x = lg[e] + (bias ? bias[e] : 0.f);
            if (x != x) x = -INFINITY;
            float v = expf(x - mx);
            p[e] = v;
            lsum += v;
        }
        redmax[threadIdx.x] = lsum;
        __syncthreads();
        for (int st = blockDim.x / 2; st > 0; st >>= 1) {
            if (threadIdx.x < st) redmax[threadIdx.x] += redmax[threadIdx.x + st];
            __syncthreads();
        }
        const float inv = 1.f / redmax[0];
        __syncthreads();
        for (int e = threadIdx.x; e < n_experts; e += blockDim.x) p[e] *= inv;
    } else {
        // mode 1: sigmoid polos. mode 2: sigmoid + exp_probs_b untuk SELEKSI
        // saja (llama.cpp build_moe_ffn: selection_probs = probs + exp_probs_b,
        // bobot expert tetap probs tak berbias, lalu dinormalisasi bila diminta).
        for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
            float v = 1.f / (1.f + expf(-lg[e]));
            p[e] = v;
            if (mode == 2) sel[e] = v + (bias ? bias[e] : 0.f);
        }
    }
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) used[e] = 0.f;
    __syncthreads();

    // Top-k paralel: tiap thread memilih kandidat terbaiknya, lalu reduksi
    // pohon dengan tie-break indeks lebih kecil (deterministik, sama dengan
    // pemindaian serial '>' pada implementasi lama).
    const int tid = threadIdx.x;
    for (int j = 0; j < k; ++j) {
        float lv = -INFINITY;
        int li = -1;
        for (int e = tid; e < n_experts; e += blockDim.x) {
            float sc = (mode == 2) ? sel[e] : p[e];
            if (used[e] == 0.f && sc > lv) { lv = sc; li = e; }
        }
        sel_v[tid] = lv;
        sel_i[tid] = li;
        __syncthreads();
        for (int st = blockDim.x / 2; st > 0; st >>= 1) {
            if (tid < st) {
                float ov = sel_v[tid + st];
                int oi = sel_i[tid + st];
                if (ov > sel_v[tid] ||
                    (ov == sel_v[tid] && oi >= 0 && (sel_i[tid] < 0 || oi < sel_i[tid]))) {
                    sel_v[tid] = ov;
                    sel_i[tid] = oi;
                }
            }
            __syncthreads();
        }
        int best = sel_i[0];
        if (tid == 0) {
            out_idx[(size_t)t * k + j] = best;
            // Bobot selalu probabilitas tak berbias (mode 2: p, bukan sel).
            out_w[(size_t)t * k + j] = (best >= 0) ? p[best] : 0.f;
            if (best >= 0) used[best] = 1.f;
        }
        __syncthreads();
    }
    if (tid == 0 && normalize) {
        float wsum = 0.f;
        for (int j = 0; j < k; ++j) wsum += out_w[(size_t)t * k + j];
        if (wsum > 0.f) {
            const float s = 1.f / wsum;
            for (int j = 0; j < k; ++j) out_w[(size_t)t * k + j] *= s;
        }
    }
}

extern "C" PascalStatus pascal_router_topk(PascalContext* c, uint64_t logits_f32, uint64_t out_idx,
                                           uint64_t out_w, int32_t n_tokens, int32_t n_experts, int32_t k,
                                           int32_t mode, int32_t normalize, uint64_t bias_va, int stream_id) {
    if (!c || !logits_f32 || !out_idx || !out_w) return PASCAL_ERR_INVALID;
    if (n_tokens <= 0 || n_experts <= 0 || k <= 0 || k > n_experts || mode < 0 || mode > 2)
        return PASCAL_ERR_INVALID;
    const size_t smem = (size_t)n_experts * (mode == 2 ? 3 : 2) * sizeof(float);
    router_topk_kernel<<<n_tokens, ROUTER_THREADS, smem, pstream(c, stream_id)>>>(
        (const float*)logits_f32, (int*)out_idx, (float*)out_w, n_experts, k, mode, normalize,
        bias_va ? (const float*)bias_va : nullptr);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

__global__ void softmax_experts_kernel(float* __restrict__ x, int n_experts) {
    extern __shared__ float red[];
    const int t = blockIdx.x;
    float* row = x + (size_t)t * n_experts;
    float lmax = -INFINITY;
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) lmax = fmaxf(lmax, row[e]);
    red[threadIdx.x] = lmax;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + st]);
        __syncthreads();
    }
    const float mx = red[0];
    __syncthreads();
    float lsum = 0.f;
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
        float v = expf(row[e] - mx);
        row[e] = v;
        lsum += v;
    }
    red[threadIdx.x] = lsum;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    const float inv = 1.f / red[0];
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) row[e] *= inv;
}

extern "C" PascalStatus pascal_router_softmax_experts(PascalContext* c, uint64_t inout_f32, int32_t n_tokens,
                                                      int32_t n_experts, int stream_id) {
    if (!c || !inout_f32 || n_tokens <= 0 || n_experts <= 0) return PASCAL_ERR_INVALID;
    softmax_experts_kernel<<<n_tokens, ROUTER_THREADS, ROUTER_THREADS * sizeof(float), pstream(c, stream_id)>>>(
        (float*)inout_f32, n_experts);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

// Bobot dibaca SEKALI utk s/d 8 baris aktivasi (router F32 batch: m=4
// sebelumnya membaca ulang bobot 4x). Layout x [m][k] contigu, y [m][y_stride].
template <int MAXM>
__global__ void gemv_f32_b_m_kernel(const float* __restrict__ w, const float* __restrict__ x,
                                    float* __restrict__ y, int n_out, int k, int m_rows, int y_stride) {
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp >= n_out) return;
    const int lane = threadIdx.x & 31;
    const float* row = w + (size_t)warp * k;
    float acc[MAXM];
#pragma unroll
    for (int m = 0; m < MAXM; ++m) acc[m] = 0.f;
    const bool vec4 = (k & 3) == 0 && (((size_t)row) & 15) == 0 && (((size_t)x) & 15) == 0;
    if (vec4) {
        const int k4 = k >> 2;
        const float4* r4 = (const float4*)row;
        for (int i = lane; i < k4; i += 32) {
            float4 a = __ldg(&r4[i]);
            for (int m = 0; m < MAXM; ++m) {
                if (m >= m_rows) break;
                const float4* x4 = (const float4*)(x + (size_t)m * k);
                float4 bb = __ldg(&x4[i]);
                acc[m] += a.x * bb.x + a.y * bb.y + a.z * bb.z + a.w * bb.w;
            }
        }
    } else {
        for (int i = lane; i < k; i += 32) {
            const float wv = row[i];
            for (int m = 0; m < MAXM; ++m) {
                if (m >= m_rows) break;
                acc[m] += wv * x[(size_t)m * k + i];
            }
        }
    }
    for (int m = 0; m < MAXM; ++m) {
        if (m >= m_rows) break;
        float v = acc[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) y[(size_t)m * y_stride + warp] = v;
    }
}

extern "C" PascalStatus pascal_gemv_f32_b(PascalContext* c, uint64_t w_f32_va, uint64_t x_f32_va,
                                          uint64_t y_f32_va, int32_t n_out, int32_t k_dim,
                                          int32_t y_stride, int32_t batch_m, int32_t stream_id) {
    if (!c || !w_f32_va || !x_f32_va || !y_f32_va || n_out <= 0 || k_dim <= 0 || batch_m <= 0 || y_stride < n_out)
        return PASCAL_ERR_INVALID;
    const int warps_per_block = ROUTER_THREADS / 32;
    dim3 grid((unsigned)((n_out + warps_per_block - 1) / warps_per_block));
    const float* xp = (const float*)x_f32_va;
    float* yp = (float*)y_f32_va;
    cudaStream_t st = pstream(c, stream_id);
    for (int off = 0; off < batch_m; off += 8) {
        const int cm = (batch_m - off) < 8 ? (batch_m - off) : 8;
        const float* xc = xp + (size_t)off * k_dim;
        float* yc = yp + (size_t)off * y_stride;
        if (cm == 1)
            gemv_f32_b_m_kernel<1><<<grid, ROUTER_THREADS, 0, st>>>((const float*)w_f32_va, xc, yc, n_out, k_dim, 1, y_stride);
        else if (cm <= 2)
            gemv_f32_b_m_kernel<2><<<grid, ROUTER_THREADS, 0, st>>>((const float*)w_f32_va, xc, yc, n_out, k_dim, cm, y_stride);
        else if (cm <= 4)
            gemv_f32_b_m_kernel<4><<<grid, ROUTER_THREADS, 0, st>>>((const float*)w_f32_va, xc, yc, n_out, k_dim, cm, y_stride);
        else
            gemv_f32_b_m_kernel<8><<<grid, ROUTER_THREADS, 0, st>>>((const float*)w_f32_va, xc, yc, n_out, k_dim, cm, y_stride);
    }
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}
