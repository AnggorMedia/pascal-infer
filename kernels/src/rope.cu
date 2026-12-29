// kernels/src/rope.cu — T1.5: RoPE NeoX & GPT-J, partial rotary, in-place.
//
// inv_freq dibangun host (fp64 -> f32) supaya fase sudut tidak menumpuk galat seperti bila
// dipakai __powf di dalam kernel: pos hingga 4096 mengalikan galat relatif frekuensi.
//
// PENTING: sudut dihitung float (pos * inv_freq) karena itu yang dilakukan transformers/GGML,
// tetapi sin/cos WAJIB presisi ganda. `--use_fast_math` memetakan sincosf -> __sincosf yang
// range-reduction-nya buruk untuk |x| besar: terukur galat 2.8e-4 (pos 0..32) dan 7.4e-3
// (pos 500). DP sincos menambah ~3 ms untuk prefill 2000 token — dapat diabaikan, dan nanti
// bisa diganti tabel cache cos/sin (gaya llama.cpp) bila profiling menunjukkan biaya berarti.
#include "pascal_sm61.h"
#include "pascal_internal.h"
#include <cstdint>

__global__ void rope_kernel(float* __restrict__ x, const float* __restrict__ inv_freq, int n_heads,
                            int head_dim, int rope_dim, int style, int pos_offset) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int half = rope_dim >> 1;
    float* base = x + ((size_t)t * n_heads + h) * head_dim;
    const float pos = (float)(t + pos_offset);

    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float ang = pos * inv_freq[i];
        double s, c;
        sincos((double)ang, &s, &c);
        const int i0 = (style == 0) ? i : (2 * i);
        const int i1 = (style == 0) ? (i + half) : (2 * i + 1);
        const double a = base[i0], b = base[i1];
        base[i0] = (float)(a * c - b * s);
        base[i1] = (float)(b * c + a * s);
    }
}

extern "C" PascalStatus pascal_rope_f32(PascalContext* ctx, uint64_t x_f32, uint64_t inv_freq_f32,
                                        const PascalRopeParams* p, int32_t n_tokens, int stream_id) {
    if (!ctx || !x_f32 || !inv_freq_f32 || !p || n_tokens <= 0) return PASCAL_ERR_INVALID;
    if (p->n_heads <= 0 || p->head_dim <= 0 || p->rope_dim <= 0 || p->rope_dim > p->head_dim ||
        (p->rope_dim & 1) || (p->style != 0 && p->style != 1))
        return PASCAL_ERR_INVALID;
    const int half = p->rope_dim >> 1;
    dim3 grid(n_tokens, p->n_heads);
    rope_kernel<<<grid, half < 128 ? half : 128, 0, pstream(ctx, stream_id)>>>(
        (float*)x_f32, (const float*)inv_freq_f32, p->n_heads, p->head_dim, p->rope_dim, p->style,
        p->pos_offset);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

__global__ void rope_b_kernel(float* __restrict__ x, const float* __restrict__ inv_freq,
                              const PascalRopeBatchParams p) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int half = p.rope_dim >> 1;
    float* base = x + ((size_t)t * p.n_heads + h) * p.head_dim;
    const float pos = (float)p.poss[t];
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float ang = pos * inv_freq[i];
        double s, c;
        sincos((double)ang, &s, &c);
        const int i0 = (p.style == 0) ? i : (2 * i);
        const int i1 = (p.style == 0) ? (i + half) : (2 * i + 1);
        const double a = base[i0], b = base[i1];
        base[i0] = (float)(a * c - b * s);
        base[i1] = (float)(b * c + a * s);
    }
}

extern "C" PascalStatus pascal_rope_f32_b(PascalContext* ctx, uint64_t x_f32_va,
                                          uint64_t inv_freq_f32_va,
                                          const PascalRopeBatchParams* p) {
    if (!ctx || !x_f32_va || !inv_freq_f32_va || !p) return PASCAL_ERR_INVALID;
    if (p->batch_m <= 0 || p->batch_m > 16 || p->n_heads <= 0 || p->head_dim <= 0 ||
        p->rope_dim <= 0 || p->rope_dim > p->head_dim || (p->rope_dim & 1) ||
        (p->style != 0 && p->style != 1))
        return PASCAL_ERR_INVALID;
    const int half = p->rope_dim >> 1;
    dim3 grid((unsigned)p->batch_m, (unsigned)p->n_heads);
    rope_b_kernel<<<grid, half < 128 ? half : 128, 0, pstream(ctx, p->stream_id)>>>(
        (float*)x_f32_va, (const float*)inv_freq_f32_va, *p);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}
