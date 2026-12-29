// kernels/src/decode_ops.cu — operasi pendukung decode GPU (M=1) & MoE.
#include "pascal_sm61.h"
#include "pascal_internal.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdint>

extern "C" void* pascal_internal_cublas(PascalContext* c);

/* silu(a) * b  (a, b, y panjang n elemen, layout sama) */
__global__ void silu_mul_kernel(float* __restrict__ y, const float* __restrict__ a,
                                const float* __restrict__ b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = a[i];
    float s = v / (1.f + expf(-v));
    y[i] = s * b[i];
}

extern "C" PascalStatus pascal_silu_mul(PascalContext* c, uint64_t a_va, uint64_t b_va,
                                        uint64_t y_va, int32_t n, int stream_id) {
    if (!c || !a_va || !b_va || !y_va || n <= 0) return PASCAL_ERR_INVALID;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    silu_mul_kernel<<<blocks, threads, 0, pstream(c, stream_id)>>>(
        (float*)y_va, (const float*)a_va, (const float*)b_va, n);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

/* gelu_erf(a) * b — aktivasi FFN spark2_5 (LLM_FFN_GELU_ERF di llama.cpp). */
__global__ void gelu_erf_mul_kernel(float* __restrict__ y, const float* __restrict__ a,
                                    const float* __restrict__ b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = a[i];
    float g = 0.5f * v * (1.f + erff(v * 0.7071067811865475f));
    y[i] = g * b[i];
}

extern "C" PascalStatus pascal_gelu_erf_mul(PascalContext* c, uint64_t a_va, uint64_t b_va,
                                            uint64_t y_va, int32_t n, int stream_id) {
    if (!c || !a_va || !b_va || !y_va || n <= 0) return PASCAL_ERR_INVALID;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    gelu_erf_mul_kernel<<<blocks, threads, 0, pstream(c, stream_id)>>>(
        (float*)y_va, (const float*)a_va, (const float*)b_va, n);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

/* gelu_tanh(a) * b — pendekatan tanh ggml_gelu (LLM_FFN_GELU llama.cpp, Gemma4). */
__global__ void gelu_tanh_mul_kernel(float* __restrict__ y, const float* __restrict__ a,
                                     const float* __restrict__ b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = a[i];
    float inner = 0.7978845608028654f * v * (1.0f + 0.044715f * v * v);
    float g = 0.5f * v * (1.0f + tanhf(inner));
    y[i] = g * b[i];
}

/* swiglu_oai(a,b): min(a,7)*sigmoid(1.702*min(a,7)) * (clamp(b,-7,7)+1)
 * — aktivasi LLM_FFN_SWIGLU_OAI_MOE llama.cpp (gpt-oss). */
__global__ void swiglu_oai_mul_kernel(float* __restrict__ y, const float* __restrict__ a,
                                      const float* __restrict__ b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = fminf(a[i], 7.0f);
    float yv = fmaxf(fminf(b[i], 7.0f), -7.0f);
    float g = x / (1.0f + expf(-1.702f * x));
    y[i] = g * (yv + 1.0f);
}

extern "C" PascalStatus pascal_swiglu_oai_mul(PascalContext* c, uint64_t a_va, uint64_t b_va,
                                              uint64_t y_va, int32_t n, int stream_id) {
    if (!c || !a_va || !b_va || !y_va || n <= 0) return PASCAL_ERR_INVALID;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    swiglu_oai_mul_kernel<<<blocks, threads, 0, pstream(c, stream_id)>>>(
        (float*)y_va, (const float*)a_va, (const float*)b_va, n);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

extern "C" PascalStatus pascal_gelu_tanh_mul(PascalContext* c, uint64_t a_va, uint64_t b_va,
                                             uint64_t y_va, int32_t n, int stream_id) {
    if (!c || !a_va || !b_va || !y_va || n <= 0) return PASCAL_ERR_INVALID;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    gelu_tanh_mul_kernel<<<blocks, threads, 0, pstream(c, stream_id)>>>(
        (float*)y_va, (const float*)a_va, (const float*)b_va, n);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

/* ShortConv kausal LFM: y[t][c] = c[t][c] * sum_k w[k][c] * bx[t-(K-1)+k][c],
   bx = b*x dari output in_proj [tokens][3h] (b|c|x), state [K-1][h] ringbuffer
   kronologis per slot diperbarui di tempat. Satu thread per kanal. */
__global__ void shortconv_kernel(const float* __restrict__ inproj, const float* __restrict__ conv_w,
                                 float* __restrict__ state, float* __restrict__ y,
                                 int n_tokens, int h, int K) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= h) return;
    const int d = K - 1;
    float hist[16];
    for (int k = 0; k < d; ++k) hist[k] = state[k * h + c];
    for (int t = 0; t < n_tokens; ++t) {
        const float* row = inproj + (size_t)t * 3 * h;
        const float bx = row[c] * row[2 * h + c];
        float acc = conv_w[c * K + (K - 1)] * bx;
        for (int k = 0; k < d; ++k) acc += conv_w[c * K + k] * hist[k];
        y[(size_t)t * h + c] = row[h + c] * acc;
        for (int k = 0; k + 1 < d; ++k) hist[k] = hist[k + 1];
        if (d > 0) hist[d - 1] = bx;
    }
    for (int k = 0; k < d; ++k) state[k * h + c] = hist[k];
}

extern "C" PascalStatus pascal_shortconv(PascalContext* c, uint64_t inproj_va, uint64_t convw_va,
                                         uint64_t state_va, uint64_t y_va, int32_t n_tokens,
                                         int32_t h, int32_t K, int32_t stream_id) {
    if (!c || !inproj_va || !convw_va || !state_va || !y_va || n_tokens <= 0 || h <= 0 ||
        K < 2 || K > 16) return PASCAL_ERR_INVALID;
    int threads = 128;
    int blocks = (h + threads - 1) / threads;
    shortconv_kernel<<<blocks, threads, 0, pstream(c, stream_id)>>>(
        (const float*)inproj_va, (const float*)convw_va, (float*)state_va, (float*)y_va,
        n_tokens, h, K);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

/* out[j] = scale * sum_{s=0..k-1} w[s] * partial[s*dim + j] */
__global__ void moe_combine_kernel(float* __restrict__ out, const float* __restrict__ partial,
                                   const float* __restrict__ w, int k, int dim, float scale) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dim) return;
    float acc = 0.f;
    for (int s = 0; s < k; ++s) acc += w[s] * partial[(size_t)s * dim + j];
    out[j] = acc * scale;
}

extern "C" PascalStatus pascal_moe_combine(PascalContext* c, uint64_t out_va, uint64_t partial_va,
                                           uint64_t weights_va, int32_t k, int32_t dim, float scale,
                                           int stream_id) {
    if (!c || !out_va || !partial_va || !weights_va || k <= 0 || dim <= 0) return PASCAL_ERR_INVALID;
    int threads = 256;
    int blocks = (dim + threads - 1) / threads;
    moe_combine_kernel<<<blocks, threads, 0, pstream(c, stream_id)>>>(
        (float*)out_va, (const float*)partial_va, (const float*)weights_va, k, dim, scale);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

/* y[m,n] = x[m,k] * W[n,k]^T   (W, x, y f32 row-major) via cublasSgemm. */
extern "C" PascalStatus pascal_linear_f32(PascalContext* c, uint64_t w_f32_va, uint64_t x_f32_va,
                                          uint64_t y_f32_va, int32_t m, int32_t n_out, int32_t k_dim,
                                          int stream_id) {
    if (!c || !w_f32_va || !x_f32_va || !y_f32_va || m <= 0 || n_out <= 0 || k_dim <= 0)
        return PASCAL_ERR_INVALID;
    cublasHandle_t h = (cublasHandle_t)pascal_internal_cublas(c);
    if (!h) return PASCAL_ERR_INTERNAL;
    cudaStream_t st = pstream(c, stream_id);
    cublasStatus_t cs = cublasSetStream(h, st);
    if (cs != CUBLAS_STATUS_SUCCESS) return PASCAL_ERR_CUDA;
    const float alpha = 1.f, beta = 0.f;
    // Row-major Y(m x n) = X(m x k) * W(n x k)^T
    // col-major: Y^T(n x m) = W(n x k) * X^T(k x m)
    // W row-major n x k == col-major k x n (transa=T -> n x k); X col-major k x m (transb=N)
    cs = cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, n_out, m, k_dim, &alpha,
                     (const float*)w_f32_va, k_dim, (const float*)x_f32_va, k_dim, &beta,
                     (float*)y_f32_va, n_out);
    if (st != pstream(c, 0)) cublasSetStream(h, pstream(c, 0));
    return cs == CUBLAS_STATUS_SUCCESS ? PASCAL_OK : PASCAL_ERR_CUDA;
}

__global__ void qgate_split_kernel(const float* __restrict__ src, float* __restrict__ q,
                                   float* __restrict__ gate, int n_heads, int hd) {
    const int h = blockIdx.x;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        const size_t s = ((size_t)h * 2) * hd + d;
        q[(size_t)h * hd + d] = src[s];
        gate[(size_t)h * hd + d] = src[s + hd];
    }
}

extern "C" PascalStatus pascal_qgate_split(PascalContext* c, uint64_t src_va, uint64_t q_va,
                                            uint64_t gate_va, int32_t n_heads, int32_t head_dim,
                                            int32_t stream_id) {
    if (!c || !src_va || !q_va || !gate_va || n_heads <= 0 || head_dim <= 0)
        return PASCAL_ERR_INVALID;
    qgate_split_kernel<<<n_heads, 256, 0, pstream(c, stream_id)>>>(
        (const float*)src_va, (float*)q_va, (float*)gate_va, n_heads, head_dim);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

__global__ void qgate_split_b_kernel(const float* __restrict__ src, float* __restrict__ q,
                                     float* __restrict__ gate, int n_heads, int hd) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const float* srow = src + (size_t)t * n_heads * 2 * hd;
    float* qrow = q + (size_t)t * n_heads * hd;
    float* grow = gate + (size_t)t * n_heads * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        const size_t s = ((size_t)h * 2) * hd + d;
        qrow[(size_t)h * hd + d] = srow[s];
        grow[(size_t)h * hd + d] = srow[s + hd];
    }
}

extern "C" PascalStatus pascal_qgate_split_b(PascalContext* c, uint64_t src_va, uint64_t q_va,
                                             uint64_t gate_va, int32_t n_heads, int32_t head_dim,
                                             int32_t batch_m, int32_t stream_id) {
    if (!c || !src_va || !q_va || !gate_va || n_heads <= 0 || head_dim <= 0 ||
        batch_m <= 0 || batch_m > 16)
        return PASCAL_ERR_INVALID;
    dim3 grid((unsigned)n_heads, (unsigned)batch_m);
    qgate_split_b_kernel<<<grid, 256, 0, pstream(c, stream_id)>>>(
        (const float*)src_va, (float*)q_va, (float*)gate_va, n_heads, head_dim);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

__global__ void sigmoid_mul_inplace_kernel(float* __restrict__ a, const float* __restrict__ g, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = g[i];
    float s = x >= 0.f ? 1.f / (1.f + expf(-x)) : expf(x) / (1.f + expf(x));
    a[i] *= s;
}

extern "C" PascalStatus pascal_sigmoid_mul_inplace(PascalContext* c, uint64_t a_va, uint64_t g_va,
                                                   int32_t n, int32_t stream_id) {
    if (!c || !a_va || !g_va || n <= 0) return PASCAL_ERR_INVALID;
    int threads = 256, blocks = (n + threads - 1) / threads;
    sigmoid_mul_inplace_kernel<<<blocks, threads, 0, pstream(c, stream_id)>>>(
        (float*)a_va, (const float*)g_va, n);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

/* ---------------- Hyper-connection (qwen4exp) ---------------- */
__device__ __forceinline__ float sigmoid_stable_hc(float x) {
    return x >= 0.f ? 1.f / (1.f + expf(-x)) : expf(x) / (1.f + expf(x));
}

/* RMSNorm per stream: satu blok per (token, stream); bobot baris = stream. */
__global__ void hc_norm_kernel(const float* __restrict__ xhc, const float* __restrict__ norm_w,
                               float* __restrict__ out, int hc, int dim, float eps) {
    const int row = blockIdx.x;              // token*hc + stream
    const int s = row % hc;
    const float* x = xhc + (size_t)row * dim;
    const float* w = norm_w + (size_t)s * dim;
    __shared__ float red[256];
    float ss = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) { float v = x[i]; ss += v * v; }
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / (float)dim + eps);
    float* o = out + (size_t)row * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) o[i] = x[i] * inv * w[i];
}

extern "C" PascalStatus pascal_hc_norm(PascalContext* c, uint64_t xhc_va, uint64_t norm_va,
                                       uint64_t out_va, int32_t n_tokens, int32_t hc,
                                       int32_t dim, float eps, int32_t stream_id) {
    if (!c || !xhc_va || !norm_va || !out_va || n_tokens <= 0 || hc <= 0 || dim <= 0)
        return PASCAL_ERR_INVALID;
    hc_norm_kernel<<<(unsigned)(n_tokens * hc), 256, 0, pstream(c, stream_id)>>>(
        (const float*)xhc_va, (const float*)norm_va, (float*)out_va, hc, dim, eps);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

/* lo[i] = silu(li[i]/hc) untuk i<lr; inj[j] = li[lr+j]/hc. inj_va boleh 0 bila lr saja. */
__global__ void hc_lo_inj_kernel(const float* __restrict__ li, float* __restrict__ lo,
                                 float* __restrict__ inj, int lr, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float inv_hc = 1.0f / (float)hc;
    if (i < lr) {
        float v = li[i] * inv_hc;
        lo[i] = v * sigmoid_stable_hc(v);
    } else if (inj && i < lr + hc) {
        inj[i - lr] = li[i] * inv_hc;
    }
}

extern "C" PascalStatus pascal_hc_lo_inj(PascalContext* c, uint64_t li_va, uint64_t lo_va,
                                         uint64_t inj_va, int32_t lr, int32_t hc,
                                         int32_t stream_id) {
    if (!c || !li_va || !lo_va || lr <= 0 || hc <= 0) return PASCAL_ERR_INVALID;
    int n = lr + hc, threads = 256;
    int blocks = (n + threads - 1) / threads;
    hc_lo_inj_kernel<<<blocks, threads, 0, pstream(c, stream_id)>>>(
        (const float*)li_va, (float*)lo_va, inj_va ? (float*)inj_va : nullptr, lr, hc);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

/* out[d] = (1/hc) * sum_s xn[s*dim+d] * sigmoid(gate[s*dim+d])  (satu token) */
__global__ void hc_gate_mean_kernel(const float* __restrict__ xn, const float* __restrict__ gate,
                                    float* __restrict__ out, int hc, int dim) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    float acc = 0.f;
    for (int s = 0; s < hc; ++s) {
        size_t at = (size_t)s * dim + d;
        acc += xn[at] * sigmoid_stable_hc(gate[at]);
    }
    out[d] = acc / (float)hc;
}

extern "C" PascalStatus pascal_hc_gate_mean(PascalContext* c, uint64_t xn_va, uint64_t gate_va,
                                            uint64_t out_va, int32_t hc, int32_t dim,
                                            int32_t stream_id) {
    if (!c || !xn_va || !gate_va || !out_va || hc <= 0 || dim <= 0) return PASCAL_ERR_INVALID;
    int threads = 256, blocks = (dim + threads - 1) / threads;
    hc_gate_mean_kernel<<<blocks, threads, 0, pstream(c, stream_id)>>>(
        (const float*)xn_va, (const float*)gate_va, (float*)out_va, hc, dim);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

/* xhc[s*dim+d] += 2*sigmoid(inj[s]) * y[d]  (satu token) */
__global__ void hc_combine_kernel(float* __restrict__ xhc, const float* __restrict__ y,
                                  const float* __restrict__ inj, int hc, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hc * dim) return;
    int s = i / dim, d = i - s * dim;
    xhc[i] += 2.0f * sigmoid_stable_hc(inj[s]) * y[d];
}

extern "C" PascalStatus pascal_hc_combine(PascalContext* c, uint64_t xhc_va, uint64_t y_va,
                                          uint64_t inj_va, int32_t hc, int32_t dim,
                                          int32_t stream_id) {
    if (!c || !xhc_va || !y_va || !inj_va || hc <= 0 || dim <= 0) return PASCAL_ERR_INVALID;
    int n = hc * dim, threads = 256, blocks = (n + threads - 1) / threads;
    hc_combine_kernel<<<blocks, threads, 0, pstream(c, stream_id)>>>(
        (float*)xhc_va, (const float*)y_va, (const float*)inj_va, hc, dim);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

/* ---- Batched HC (multi-token, layout [n_tokens][...]) ---- */
__global__ void hc_lo_inj_b_kernel(const float* __restrict__ li, float* __restrict__ lo,
                                   float* __restrict__ inj, int lr, int hc) {
    const int stride = lr + hc;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int t = idx / stride;
    int i = idx - t * stride;
    const float inv_hc = 1.0f / (float)hc;
    if (i < lr) {
        float v = li[idx] * inv_hc;
        lo[t * lr + i] = v * sigmoid_stable_hc(v);
    } else if (inj) {
        inj[t * hc + (i - lr)] = li[idx] * inv_hc;
    }
}

extern "C" PascalStatus pascal_hc_lo_inj_b(PascalContext* c, uint64_t li_va, uint64_t lo_va,
                                           uint64_t inj_va, int32_t lr, int32_t hc,
                                           int32_t n_tokens, int32_t stream_id) {
    if (!c || !li_va || !lo_va || lr <= 0 || hc <= 0 || n_tokens <= 0) return PASCAL_ERR_INVALID;
    int n = n_tokens * (lr + hc), threads = 256;
    int blocks = (n + threads - 1) / threads;
    hc_lo_inj_b_kernel<<<blocks, threads, 0, pstream(c, stream_id)>>>(
        (const float*)li_va, (float*)lo_va, inj_va ? (float*)inj_va : nullptr, lr, hc);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

__global__ void hc_gate_mean_b_kernel(const float* __restrict__ xn, const float* __restrict__ gate,
                                      float* __restrict__ out, int hc, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int t = idx / dim;
    int d = idx - t * dim;
    const float* xn_t = xn + (size_t)t * hc * dim + d;
    const float* g_t = gate + (size_t)t * hc * dim + d;
    float acc = 0.f;
    for (int s = 0; s < hc; ++s) acc += xn_t[(size_t)s * dim] * sigmoid_stable_hc(g_t[(size_t)s * dim]);
    out[idx] = acc / (float)hc;
}

extern "C" PascalStatus pascal_hc_gate_mean_b(PascalContext* c, uint64_t xn_va, uint64_t gate_va,
                                              uint64_t out_va, int32_t hc, int32_t dim,
                                              int32_t n_tokens, int32_t stream_id) {
    if (!c || !xn_va || !gate_va || !out_va || hc <= 0 || dim <= 0 || n_tokens <= 0) return PASCAL_ERR_INVALID;
    int n = n_tokens * dim, threads = 256, blocks = (n + threads - 1) / threads;
    hc_gate_mean_b_kernel<<<blocks, threads, 0, pstream(c, stream_id)>>>(
        (const float*)xn_va, (const float*)gate_va, (float*)out_va, hc, dim);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

__global__ void hc_combine_b_kernel(float* __restrict__ xhc, const float* __restrict__ y,
                                    const float* __restrict__ inj, int hc, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = hc * dim;
    int t = idx / stride;
    int r = idx - t * stride;
    int s = r / dim;
    int d = r - s * dim;
    xhc[idx] += 2.0f * sigmoid_stable_hc(inj[t * hc + s]) * y[t * dim + d];
}

extern "C" PascalStatus pascal_hc_combine_b(PascalContext* c, uint64_t xhc_va, uint64_t y_va,
                                            uint64_t inj_va, int32_t hc, int32_t dim,
                                            int32_t n_tokens, int32_t stream_id) {
    if (!c || !xhc_va || !y_va || !inj_va || hc <= 0 || dim <= 0 || n_tokens <= 0) return PASCAL_ERR_INVALID;
    int n = n_tokens * hc * dim, threads = 256, blocks = (n + threads - 1) / threads;
    hc_combine_b_kernel<<<blocks, threads, 0, pstream(c, stream_id)>>>(
        (float*)xhc_va, (const float*)y_va, (const float*)inj_va, hc, dim);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

/* ---- Fused HC: norm+quantize dan lo_inj+quantize (hemat 2 launch/mixer) ---- */
__device__ __forceinline__ void warp_quantize32(const float* sh32, unsigned char* dst) {
    const int lane = threadIdx.x & 31;
    float amax = fabsf(sh32[lane]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float d = amax / 127.f;
    const float inv = d != 0.f ? 1.f / d : 0.f;
    int q = (int)lrintf(sh32[lane] * inv);
    q = max(-127, min(127, q));
    int sum = q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if (lane == 0) {
        reinterpret_cast<float*>(dst)[0] = d;
        reinterpret_cast<float*>(dst)[1] = d * (float)sum;
    }
    dst[8 + lane] = (unsigned char)(int8_t)q;
}

__global__ void hc_norm_q_kernel(const float* __restrict__ xhc, const float* __restrict__ norm_w,
                                 float* __restrict__ xn_out, unsigned char* __restrict__ xq_out,
                                 int hc, int dim, float eps) {
    extern __shared__ float sh[];
    float* data = sh;
    float* red = sh + dim;
    const int row = blockIdx.x;
    const int s = row % hc;
    const float* x = xhc + (size_t)row * dim;
    const float* w = norm_w + (size_t)s * dim;
    float ss = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) { float v = x[i]; ss += v * v; }
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / (float)dim + eps);
    float* o = xn_out + (size_t)row * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = x[i] * inv * w[i];
        data[i] = v;
        o[i] = v;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int nblk = dim >> 5;
    unsigned char* xq_row = xq_out + (size_t)row * nblk * 40;
    for (int b = warp; b < nblk; b += (blockDim.x >> 5)) {
        warp_quantize32(data + b * 32, xq_row + b * 40);
    }
}

extern "C" PascalStatus pascal_hc_norm_q(PascalContext* c, uint64_t xhc_va, uint64_t norm_va,
                                         uint64_t xn_va, uint64_t xq_va, int32_t n_tokens,
                                         int32_t hc, int32_t dim, float eps, int32_t stream_id) {
    if (!c || !xhc_va || !norm_va || !xn_va || !xq_va || n_tokens <= 0 || hc <= 0 || dim <= 0 || (dim & 31) || dim > 8192)
        return PASCAL_ERR_INVALID;
    int smem = (dim + 256) * (int)sizeof(float);
    hc_norm_q_kernel<<<(unsigned)(n_tokens * hc), 256, smem, pstream(c, stream_id)>>>(
        (const float*)xhc_va, (const float*)(const float*)norm_va, (float*)xn_va, (unsigned char*)xq_va, hc, dim, eps);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

__global__ void hc_lo_inj_q_kernel(const float* __restrict__ li, float* __restrict__ lo_out,
                                   unsigned char* __restrict__ xq_out, float* __restrict__ inj_out,
                                   int lr, int hc) {
    extern __shared__ float sh[];
    const int t = blockIdx.x;
    const float inv_hc = 1.0f / (float)hc;
    const float* row = li + (size_t)t * (lr + hc);
    for (int i = threadIdx.x; i < lr; i += blockDim.x) {
        float v = row[i] * inv_hc;
        float lo = v * sigmoid_stable_hc(v);
        sh[i] = lo;
        if (lo_out) lo_out[t * lr + i] = lo;
    }
    for (int i = threadIdx.x; i < hc; i += blockDim.x) {
        if (inj_out) inj_out[t * hc + i] = row[lr + i] * inv_hc;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int nblk = lr >> 5;
    unsigned char* xq_row = xq_out + (size_t)t * nblk * 40;
    for (int b = warp; b < nblk; b += (blockDim.x >> 5)) {
        warp_quantize32(sh + b * 32, xq_row + b * 40);
    }
}

extern "C" PascalStatus pascal_hc_lo_inj_q(PascalContext* c, uint64_t li_va, uint64_t lo_va,
                                           uint64_t xq_va, uint64_t inj_va, int32_t lr,
                                           int32_t hc, int32_t n_tokens, int32_t stream_id) {
    if (!c || !li_va || !xq_va || lr <= 0 || (lr & 31) || hc <= 0 || n_tokens <= 0 || lr > 4096)
        return PASCAL_ERR_INVALID;
    int smem = lr * (int)sizeof(float);
    hc_lo_inj_q_kernel<<<(unsigned)n_tokens, 256, smem, pstream(c, stream_id)>>>(
        (const float*)li_va, lo_va ? (float*)lo_va : nullptr, (unsigned char*)xq_va,
        inj_va ? (float*)inj_va : nullptr, lr, hc);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

/* ---- Batched FFN helpers (Gate-5) ---- */
/* Salin baris-baris utuh: dst[dst_idx[i]] = src[src_idx[i]] (indeks i32 di device). */
__global__ void rows_copy_kernel(const unsigned char* __restrict__ src, int src_stride,
                                 unsigned char* __restrict__ dst, int dst_stride,
                                 const int* __restrict__ src_idx, const int* __restrict__ dst_idx,
                                 int n_rows, int row_bytes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_rows * row_bytes;
    if (idx >= total) return;
    int r = idx / row_bytes;
    int c = idx - r * row_bytes;
    dst[(size_t)dst_idx[r] * dst_stride + c] = src[(size_t)src_idx[r] * src_stride + c];
}

extern "C" PascalStatus pascal_rows_copy(PascalContext* c, uint64_t src_va, int32_t src_stride,
                                         uint64_t dst_va, int32_t dst_stride,
                                         uint64_t src_idx_va, uint64_t dst_idx_va,
                                         int32_t n_rows, int32_t row_bytes, int32_t stream_id) {
    if (!c || !src_va || !dst_va || !src_idx_va || !dst_idx_va || n_rows <= 0 || row_bytes <= 0)
        return PASCAL_ERR_INVALID;
    int n = n_rows * row_bytes, threads = 256;
    int blocks = (n + threads - 1) / threads;
    rows_copy_kernel<<<blocks, threads, 0, pstream(c, stream_id)>>>(
        (const unsigned char*)src_va, src_stride, (unsigned char*)dst_va, dst_stride,
        (const int*)src_idx_va, (const int*)dst_idx_va, n_rows, row_bytes);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

/* out[t][j] = scale * sum_{s<k} w[t*k+s] * partial[(t*k+s)*dim + j] */
__global__ void moe_combine_b_kernel(float* __restrict__ out, const float* __restrict__ partial,
                                     const float* __restrict__ w, int k, int dim, float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int t = idx / dim;
    int j = idx - t * dim;
    float acc = 0.f;
    const float* wt = w + (size_t)t * k;
    const float* pt = partial + (size_t)t * k * dim + j;
    for (int s = 0; s < k; ++s) acc += wt[s] * pt[(size_t)s * dim];
    out[idx] = acc * scale;
}

extern "C" PascalStatus pascal_moe_combine_b(PascalContext* c, uint64_t out_va, uint64_t partial_va,
                                             uint64_t weights_va, int32_t n_tokens, int32_t k,
                                             int32_t dim, float scale, int32_t stream_id) {
    if (!c || !out_va || !partial_va || !weights_va || n_tokens <= 0 || k <= 0 || dim <= 0)
        return PASCAL_ERR_INVALID;
    int n = n_tokens * dim, threads = 256, blocks = (n + threads - 1) / threads;
    moe_combine_b_kernel<<<blocks, threads, 0, pstream(c, stream_id)>>>(
        (float*)out_va, (const float*)partial_va, (const float*)weights_va, k, dim, scale);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}
