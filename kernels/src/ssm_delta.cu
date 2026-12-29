// kernels/src/ssm_delta.cu — decode M=1 untuk blok recurrent Gated DeltaNet
// (Qwen3.6-35B-A3B / Qwen35Moe hybrid). Semua state di VRAM; layout mengikuti
// referensi CPU `crates/pascal-moe/src/layer.rs::blok_recurrent` supaya parity
// numerik bisa dibandingkan langsung.
#include "pascal_sm61.h"
#include "pascal_internal.h"
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ float sigmoid_stable(float x) {
    if (x >= 0.f) return 1.f / (1.f + expf(-x));
    float e = expf(x);
    return e / (1.f + e);
}

__device__ __forceinline__ float silu_dev(float x) {
    return x * sigmoid_stable(x);
}

// 1) Conv1d kausal per kanal + SiLU, state [conv_ch][kprev] di-update in-place.
__global__ void ssm_conv_kernel(float* __restrict__ qkv, const float* __restrict__ w,
                                float* __restrict__ state, int channels, int kk) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int kprev = kk - 1;
    const float x = qkv[c];
    const float* wc = w + (size_t)c * kk;
    float acc = 0.f;
    if (kprev > 0) {
        float* st = state + (size_t)c * kprev;
        for (int i = 0; i < kprev; ++i) acc += st[i] * wc[i];
        acc += x * wc[kk - 1];
        for (int i = 0; i + 1 < kprev; ++i) st[i] = st[i + 1];
        st[kprev - 1] = x;
    } else {
        acc = x * wc[0];
    }
    qkv[c] = silu_dev(acc);
}

// 2) L2 normalization per head untuk Q (offset 0) dan K (offset key_dim).
__global__ void ssm_l2_kernel(float* __restrict__ qkv, int key_dim, int n_k_heads,
                              int state_dim, float eps) {
    const int hid = blockIdx.x;
    const bool is_k = hid >= n_k_heads;
    const int h = is_k ? hid - n_k_heads : hid;
    float* base = qkv + (is_k ? key_dim : 0) + (size_t)h * state_dim;
    const int tid = threadIdx.x;
    float ss = 0.f;
    for (int i = tid; i < state_dim; i += blockDim.x) {
        float v = base[i];
        ss += v * v;
    }
    __shared__ float red[128];
    red[tid] = ss;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (tid < st) red[tid] += red[tid + st];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] + eps);
    for (int i = tid; i < state_dim; i += blockDim.x) base[i] *= inv;
}

// 3) Gated DeltaNet per value-head. Satu blok = satu v-head (32 blok untuk
// n_v_heads=32), 128 thread = 4 warp. Tiap warp menangani baris state j
// (value dim) secara bergantian; lane menangani kolom i (key dim) sehingga
// akses state koheren (32 float per warp/lane-tile).
__global__ void ssm_delta_kernel(float* __restrict__ qkv,
                                 const float* __restrict__ z_gate,
                                 const float* __restrict__ beta_raw,
                                 const float* __restrict__ alpha_raw,
                                 const float* __restrict__ a_vec,
                                 const float* __restrict__ dt_bias,
                                 const float* __restrict__ norm_w,
                                 float* __restrict__ rec_state,
                                 float* __restrict__ out,
                                 int key_dim, int n_k_heads, int n_v_heads,
                                 int state_dim, float eps, int gate_sigmoid) {
    const int vh = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int S = state_dim;
    __shared__ float sout[128];
    __shared__ float s_red[128];
    __shared__ float s_decay;
    __shared__ float s_beta;

    if (tid == 0) {
        float av = alpha_raw[vh] + dt_bias[vh];
        float sp = av > 20.f ? av : (av < -20.f ? expf(av) : log1pf(expf(av)));
        s_decay = expf(sp * a_vec[vh]);
        s_beta = sigmoid_stable(beta_raw[vh]);
    }
    __syncthreads();
    const float decay = s_decay;
    const float b = s_beta;

    const int kh = vh % n_k_heads;
    const float* qd = qkv + (size_t)kh * S;
    const float* kd = qkv + key_dim + (size_t)kh * S;
    const float* vd = qkv + 2 * key_dim + (size_t)vh * S;
    float qv[4], kv[4];
    int idx[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        int i = lane + t * 32;
        idx[t] = i;
        qv[t] = (i < S) ? qd[i] : 0.f;
        kv[t] = (i < S) ? kd[i] : 0.f;
    }
    float* st = rec_state + (size_t)vh * S * S;
    for (int j = warp; j < S; j += nwarps) {
        float sv[4];
        float dot = 0.f;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            int i = idx[t];
            if (i < S) {
                float x = st[(size_t)j * S + i] * decay;
                sv[t] = x;
                dot += x * kv[t];
            } else {
                sv[t] = 0.f;
            }
        }
        dot += __shfl_xor_sync(0xffffffffu, dot, 16);
        dot += __shfl_xor_sync(0xffffffffu, dot, 8);
        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        float delta = (vd[j] - dot) * b;
        float o = 0.f;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            int i = idx[t];
            if (i < S) {
                float nv = sv[t] + delta * kv[t];
                st[(size_t)j * S + i] = nv;
                o += nv * qv[t];
            }
        }
        o += __shfl_xor_sync(0xffffffffu, o, 16);
        o += __shfl_xor_sync(0xffffffffu, o, 8);
        o += __shfl_xor_sync(0xffffffffu, o, 4);
        o += __shfl_xor_sync(0xffffffffu, o, 2);
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        if (lane == 0) sout[j] = o * rsqrtf((float)S);
    }
    __syncthreads();

    // RMSNorm per v-head (panjang S), lalu gerbang SiLU(z_gate).
    float ss = 0.f;
    for (int i = tid; i < S; i += blockDim.x) ss += sout[i] * sout[i];
    s_red[tid] = ss;
    __syncthreads();
    for (int stp = blockDim.x / 2; stp > 0; stp >>= 1) {
        if (tid < stp) s_red[tid] += s_red[tid + stp];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_red[0] / (float)S + eps);
    for (int i = tid; i < S; i += blockDim.x) {
        float zg = z_gate[(size_t)vh * S + i];
        float gate = gate_sigmoid ? sigmoid_stable(zg) : silu_dev(zg);
        out[(size_t)vh * S + i] = sout[i] * inv_rms * norm_w[i] * gate;
    }
}

// ---- Versi batched: satu launch per kernel untuk semua baris batch ----
// grid.y = indeks baris batch b; state sesi dari array pointer device
// yang diindeks slot_ids[b]. Semantik per baris identik kernel M=1 di atas.

__global__ void ssm_conv_b_kernel(float* __restrict__ qkv, const float* __restrict__ w,
                                  const unsigned long long* __restrict__ conv_ptrs,
                                  const PascalSsmBatchParams p, int channels, int kk) {
    const int b = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* qkvr = qkv + (size_t)b * p.qkv_row_stride;
    float* state = (float*)(uintptr_t)conv_ptrs[p.slot_ids[b]];
    const int kprev = kk - 1;
    const float x = qkvr[c];
    const float* wc = w + (size_t)c * kk;
    float acc = 0.f;
    if (kprev > 0) {
        float* st = state + (size_t)c * kprev;
        for (int i = 0; i < kprev; ++i) acc += st[i] * wc[i];
        acc += x * wc[kk - 1];
        for (int i = 0; i + 1 < kprev; ++i) st[i] = st[i + 1];
        st[kprev - 1] = x;
    } else {
        acc = x * wc[0];
    }
    qkvr[c] = silu_dev(acc);
}

__global__ void ssm_l2_b_kernel(float* __restrict__ qkv, int key_dim, int n_k_heads,
                                int state_dim, float eps, const PascalSsmBatchParams p) {
    const int hid = blockIdx.x;
    const int b = blockIdx.y;
    const bool is_k = hid >= n_k_heads;
    const int h = is_k ? hid - n_k_heads : hid;
    float* base = qkv + (size_t)b * p.qkv_row_stride + (is_k ? key_dim : 0) + (size_t)h * state_dim;
    const int tid = threadIdx.x;
    float ss = 0.f;
    for (int i = tid; i < state_dim; i += blockDim.x) {
        float v = base[i];
        ss += v * v;
    }
    __shared__ float red[128];
    red[tid] = ss;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (tid < st) red[tid] += red[tid + st];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] + eps);
    for (int i = tid; i < state_dim; i += blockDim.x) base[i] *= inv;
}

__global__ void ssm_delta_b_kernel(float* __restrict__ qkv,
                                   const float* __restrict__ z_gate,
                                   const float* __restrict__ beta_raw,
                                   const float* __restrict__ alpha_raw,
                                   const float* __restrict__ a_vec,
                                   const float* __restrict__ dt_bias,
                                   const float* __restrict__ norm_w,
                                   const unsigned long long* __restrict__ rec_ptrs,
                                   float* __restrict__ out,
                                   const PascalSsmBatchParams p) {
    const int vh = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int S = p.state_dim;
    const int key_dim = p.key_dim;
    const int n_k_heads = p.n_k_heads;
    __shared__ float sout[128];
    __shared__ float s_red[128];
    __shared__ float s_decay;
    __shared__ float s_beta;
    const float* beta_r = beta_raw + (size_t)b * p.beta_row_stride;
    const float* alpha_r = alpha_raw + (size_t)b * p.beta_row_stride + p.alpha_off;
    if (tid == 0) {
        float av = alpha_r[vh] + dt_bias[vh];
        float sp = av > 20.f ? av : (av < -20.f ? expf(av) : log1pf(expf(av)));
        s_decay = expf(sp * a_vec[vh]);
        s_beta = sigmoid_stable(beta_r[vh]);
    }
    __syncthreads();
    const float decay = s_decay;
    const float bt = s_beta;

    const float* qkv_r = qkv + (size_t)b * p.qkv_row_stride;
    const float* z_r = z_gate + (size_t)b * p.z_row_stride;
    float* out_r = out + (size_t)b * p.out_row_stride;
    float* rec_state = (float*)(uintptr_t)rec_ptrs[p.slot_ids[b]];
    const int kh = vh % n_k_heads;
    const float* qd = qkv_r + (size_t)kh * S;
    const float* kd = qkv_r + key_dim + (size_t)kh * S;
    const float* vd = qkv_r + 2 * key_dim + (size_t)vh * S;
    float qv[4], kv[4];
    int idx[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        int i = lane + t * 32;
        idx[t] = i;
        qv[t] = (i < S) ? qd[i] : 0.f;
        kv[t] = (i < S) ? kd[i] : 0.f;
    }
    float* st = rec_state + (size_t)vh * S * S;
    for (int j = warp; j < S; j += nwarps) {
        float sv[4];
        float dot = 0.f;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            int i = idx[t];
            if (i < S) {
                float x = st[(size_t)j * S + i] * decay;
                sv[t] = x;
                dot += x * kv[t];
            } else {
                sv[t] = 0.f;
            }
        }
        dot += __shfl_xor_sync(0xffffffffu, dot, 16);
        dot += __shfl_xor_sync(0xffffffffu, dot, 8);
        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        float delta = (vd[j] - dot) * bt;
        float o = 0.f;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            int i = idx[t];
            if (i < S) {
                float nv = sv[t] + delta * kv[t];
                st[(size_t)j * S + i] = nv;
                o += nv * qv[t];
            }
        }
        o += __shfl_xor_sync(0xffffffffu, o, 16);
        o += __shfl_xor_sync(0xffffffffu, o, 8);
        o += __shfl_xor_sync(0xffffffffu, o, 4);
        o += __shfl_xor_sync(0xffffffffu, o, 2);
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        if (lane == 0) sout[j] = o * rsqrtf((float)S);
    }
    __syncthreads();
    float ss = 0.f;
    for (int i = tid; i < S; i += blockDim.x) ss += sout[i] * sout[i];
    s_red[tid] = ss;
    __syncthreads();
    for (int stp = blockDim.x / 2; stp > 0; stp >>= 1) {
        if (tid < stp) s_red[tid] += s_red[tid + stp];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_red[0] / (float)S + p.eps);
    for (int i = tid; i < S; i += blockDim.x) {
        float zg = z_r[(size_t)vh * S + i];
        float gate = p.gate_sigmoid ? sigmoid_stable(zg) : silu_dev(zg);
        out_r[(size_t)vh * S + i] = sout[i] * inv_rms * norm_w[i] * gate;
    }
}

extern "C" PascalStatus pascal_ssm_decode_b(PascalContext* c, const PascalSsmBatchParams* p) {
    if (!c || !p) return PASCAL_ERR_INVALID;
    if (!p->qkv_va || !p->z_va || !p->beta_va || !p->alpha_va || !p->conv_w_va ||
        !p->conv_ptrs_va || !p->a_va || !p->dt_bias_va || !p->norm_va || !p->rec_ptrs_va ||
        !p->out_va)
        return PASCAL_ERR_INVALID;
    if (p->batch_m <= 0 || p->batch_m > 16 || p->conv_channels <= 0 || p->key_dim <= 0 ||
        p->n_k_heads <= 0 || p->n_v_heads <= 0 || p->state_dim <= 0 || p->state_dim > 128 ||
        p->conv_k <= 0 || p->conv_k > 16 ||
        p->key_dim != p->n_k_heads * p->state_dim || p->key_dim % p->state_dim)
        return PASCAL_ERR_INVALID;
    cudaStream_t st = pstream(c, p->stream_id);
    {
        dim3 grid((p->conv_channels + 255) / 256, (unsigned)p->batch_m);
        ssm_conv_b_kernel<<<grid, 256, 0, st>>>((float*)p->qkv_va, (const float*)p->conv_w_va,
            (const unsigned long long*)p->conv_ptrs_va, *p, p->conv_channels, p->conv_k);
        if (cudaGetLastError() != cudaSuccess) return PASCAL_ERR_CUDA;
    }
    {
        dim3 grid((unsigned)(2 * p->n_k_heads), (unsigned)p->batch_m);
        ssm_l2_b_kernel<<<grid, 128, 0, st>>>((float*)p->qkv_va, p->key_dim, p->n_k_heads,
            p->state_dim, p->eps, *p);
        if (cudaGetLastError() != cudaSuccess) return PASCAL_ERR_CUDA;
    }
    {
        dim3 grid((unsigned)p->n_v_heads, (unsigned)p->batch_m);
        ssm_delta_b_kernel<<<grid, 128, 0, st>>>((float*)p->qkv_va,
            (const float*)p->z_va, (const float*)p->beta_va, (const float*)p->alpha_va,
            (const float*)p->a_va, (const float*)p->dt_bias_va, (const float*)p->norm_va,
            (const unsigned long long*)p->rec_ptrs_va, (float*)p->out_va, *p);
        if (cudaGetLastError() != cudaSuccess) return PASCAL_ERR_CUDA;
    }
    return PASCAL_OK;
}

extern "C" PascalStatus pascal_ssm_decode(PascalContext* c, const PascalSsmParams* p) {
    if (!c || !p) return PASCAL_ERR_INVALID;
    if (!p->qkv_va || !p->z_gate_va || !p->beta_va || !p->alpha_va || !p->conv_w_va ||
        !p->conv_state_va || !p->a_va || !p->dt_bias_va || !p->norm_va || !p->rec_state_va ||
        !p->out_va)
        return PASCAL_ERR_INVALID;
    if (p->conv_channels <= 0 || p->key_dim <= 0 || p->n_k_heads <= 0 || p->n_v_heads <= 0 ||
        p->state_dim <= 0 || p->state_dim > 128 || p->conv_k <= 0 || p->conv_k > 16 ||
        p->key_dim != p->n_k_heads * p->state_dim || p->key_dim % p->state_dim)
        return PASCAL_ERR_INVALID;
    cudaStream_t st = pstream(c, p->stream_id);
    {
        int threads = 256;
        int blocks = (p->conv_channels + threads - 1) / threads;
        ssm_conv_kernel<<<blocks, threads, 0, st>>>((float*)p->qkv_va, (const float*)p->conv_w_va,
            (float*)p->conv_state_va, p->conv_channels, p->conv_k);
        if (cudaGetLastError() != cudaSuccess) return PASCAL_ERR_CUDA;
    }
    {
        int blocks = 2 * p->n_k_heads;
        ssm_l2_kernel<<<blocks, 128, 0, st>>>((float*)p->qkv_va, p->key_dim, p->n_k_heads,
            p->state_dim, p->eps);
        if (cudaGetLastError() != cudaSuccess) return PASCAL_ERR_CUDA;
    }
    {
        ssm_delta_kernel<<<p->n_v_heads, 128, 0, st>>>((float*)p->qkv_va,
            (const float*)p->z_gate_va, (const float*)p->beta_va, (const float*)p->alpha_va,
            (const float*)p->a_va, (const float*)p->dt_bias_va, (const float*)p->norm_va,
            (float*)p->rec_state_va, (float*)p->out_va, p->key_dim, p->n_k_heads, p->n_v_heads,
            p->state_dim, p->eps, p->gate_sigmoid);
        if (cudaGetLastError() != cudaSuccess) return PASCAL_ERR_CUDA;
    }
    return PASCAL_OK;
}
