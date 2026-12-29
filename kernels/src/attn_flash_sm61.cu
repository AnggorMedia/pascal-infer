// kernels/src/attn_flash_sm61.cu — T1.6: attention decode dengan KV terkuantisasi
// (Q8_0 / Q4_0), halaman 32 token, tabel PascalDevRef di device.
//
// Batasan sm_61 yang dihormati: tanpa tensor core, shared memory <= 48 KiB,
// satu blok CUDA per head, akses KV terkuantisasi langsung (tanpa dequant penuh).
#include "pascal_sm61.h"
#include "pascal_internal.h"
#include <cuda_fp16.h>
#include <cstdint>

#define MAX_KV 4096
#define TILE_KV 1024
#define MAX_THREADS 128

struct __align__(2) block_q8_0 { __half d; int8_t qs[32]; };
struct __align__(2) block_q4_0 { __half d; uint8_t qs[16]; };
struct DevRef { uint64_t va; uint32_t bytes; uint32_t flags; };

__device__ __forceinline__ float kv_at(const DevRef* page, int page_tokens, int n_kv_heads, int nblocks,
                                       int p, int h, int i, int q8_0) {
    const DevRef r = page[p / page_tokens];
    const int t = p % page_tokens;
    const int blk = i >> 5, j = i & 31;
    const int idx = (t * n_kv_heads + h) * nblocks + blk;
    if (q8_0) {
        const block_q8_0* b = (const block_q8_0*)(r.va + (uint64_t)idx * 34);
        return __half2float(b->d) * (float)b->qs[j];
    }
    const block_q4_0* b = (const block_q4_0*)(r.va + (uint64_t)idx * 18);
    const int nib = (j < 16) ? (b->qs[j] & 0xF) : (b->qs[j - 16] >> 4);
    return __half2float(b->d) * (float)(nib - 8);
}

__device__ __forceinline__ int load_i32_u8pair(const int8_t* p) {
    const uint16_t lo = *reinterpret_cast<const uint16_t*>(p);
    const uint16_t hi = *reinterpret_cast<const uint16_t*>(p + 2);
    return (int)((uint32_t)lo | ((uint32_t)hi << 16));
}

__device__ __forceinline__ int warp_reduce_max4(int v, unsigned mask) {
    v = max(v, __shfl_xor_sync(mask, v, 1));
    v = max(v, __shfl_xor_sync(mask, v, 2));
    return v;
}

__global__ void attn_decode_kernel(const float* __restrict__ q, const DevRef* __restrict__ k_pages,
                                   const DevRef* __restrict__ v_pages, float* __restrict__ out,
                                   int n_kv_heads, int n_heads, int head_dim, int kv_len,
                                   int page_tokens, int block_bytes, int q8_0, float scale,
                                   const PascalAttnBatchParams bp, int use_ptrs) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int group = n_heads / n_kv_heads;
    const int kvh = h / group;
    const int nblocks = head_dim >> 5;
    const int slot = bp.slot_ids[b];
    const DevRef* kp = use_ptrs ? (const DevRef*)(uintptr_t)((const unsigned long long*)bp.k_ptrs_va)[slot] : k_pages;
    const DevRef* vp = use_ptrs ? (const DevRef*)(uintptr_t)((const unsigned long long*)bp.v_ptrs_va)[slot] : v_pages;
    const int kv_len_eff = use_ptrs ? bp.kv_lens[b] : kv_len;
    const int start_pos = bp.window > 0 ? max(0, kv_len_eff - bp.window) : 0;
    float* out_base = out + (size_t)b * n_heads * head_dim;
    const float* qh = q + ((size_t)b * n_heads + h) * head_dim;

    __shared__ float s[TILE_KV];
    __shared__ float red[MAX_THREADS];
    __shared__ int8_t q8s[256];
    __shared__ float qsc[8];
    __shared__ float vpart[4 * 128];

    const bool fast = (head_dim == 128 && q8_0 && blockDim.x == 128);
    const int warp = tid >> 5, lane = tid & 31;
    const int b4 = tid & 3;
    const int pstart4 = tid >> 2;

    if (fast) {
        // Kuantisasi q per 32 blok (Q8_0) sekali, lalu dp4a per token.
        const int nw = blockDim.x >> 5;
        for (int blk = tid >> 5; blk < nblocks; blk += nw) {
            const float* qb = qh + blk * 32;
            float amax = 0.f;
#pragma unroll
            for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(qb[j]));
            const float d = amax / 127.f;
            const int inv0 = 0;
            (void)inv0;
            const float inv = d != 0.f ? 1.f / d : 0.f;
            int qi = __float2int_rn(qb[lane] * inv);
            qi = max(-127, min(127, qi));
            q8s[blk * 32 + lane] = (int8_t)qi;
            if (lane == 0) qsc[blk] = d;
        }
        __syncthreads();
    }

    // Akumulator online-softmax: m = max berjalan, l = jumlah bobot.
    // Jalur cepat menumpuk V di register a0..a3; jalur generik menumpuk
    // di out global (di-rescale per tile). Tile 1024 token menggantikan
    // batas keras lama MAX_KV=4096 (skor single-pass di shared memory).
    float m = -INFINITY;
    float l = 0.f;
    if (bp.sink_va != 0) {
        // Sink sebagai logit ekstra penyebut softmax: inisialisasi
        // m=sink_h, l=1 (=exp(sink-m)) lalu rescale tile berjalan normal.
        // l hanya boleh ditambahkan SATU kali (thread 0) — reduksi akhir
        // menjumlahkan l parsial semua thread.
        m = ((const float*)bp.sink_va)[h];
        if (tid == 0) l = 1.0f;
    }
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    if (!fast) {
        for (int d = tid; d < head_dim; d += blockDim.x) out_base[(size_t)h * head_dim + d] = 0.f;
    }

    for (int cs = start_pos; cs < kv_len_eff; cs += TILE_KV) {
        const int ce = min(cs + TILE_KV, kv_len_eff);
        const int clen = ce - cs;

        // Skor tile -> s[0..clen]
        if (fast) {
            const int* qp = (const int*)(q8s + b4 * 32);
            for (int pi = pstart4; pi < clen; pi += 32) {
                const int p = cs + pi;
                const DevRef r = kp[p / page_tokens];
                const int t = p % page_tokens;
                const uint64_t base = r.va + (uint64_t)(((uint64_t)t * n_kv_heads + kvh) * nblocks + b4) * 34;
                const block_q8_0* kb = (const block_q8_0*)base;
                const int8_t* ks = kb->qs;
                int sum = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sum = __dp4a(qp[j], load_i32_u8pair(ks + 4 * j), sum);
                }
                float v = (float)sum * qsc[b4] * __half2float(kb->d) * scale;
                const unsigned mask = __activemask();
                v += __shfl_xor_sync(mask, v, 1);
                v += __shfl_xor_sync(mask, v, 2);
                if (b4 == 0) s[pi] = v;
            }
        } else {
            for (int pi = tid; pi < clen; pi += blockDim.x) {
                const int p = cs + pi;
                float acc = 0.f;
                for (int i = 0; i < head_dim; ++i)
                    acc += qh[i] * kv_at(kp, page_tokens, n_kv_heads, nblocks, p, kvh, i, q8_0);
                s[pi] = acc * scale;
            }
        }
        __syncthreads();

        // max tile
        float lmax = -INFINITY;
        for (int pi = tid; pi < clen; pi += blockDim.x) lmax = fmaxf(lmax, s[pi]);
        red[tid] = lmax;
        __syncthreads();
        for (int st = blockDim.x / 2; st > 0; st >>= 1) {
            if (tid < st) red[tid] = fmaxf(red[tid], red[tid + st]);
            __syncthreads();
        }
        const float m_chunk = red[0];
        __syncthreads();
        const float new_m = fmaxf(m, m_chunk);
        const float rescale = __expf(m - new_m);
        if (fast) {
            a0 *= rescale; a1 *= rescale; a2 *= rescale; a3 *= rescale;
        } else {
            for (int d = tid; d < head_dim; d += blockDim.x)
                out_base[(size_t)h * head_dim + d] *= rescale;
        }
        l *= rescale;

        // exp tile + jumlah parsial thread
        for (int pi = tid; pi < clen; pi += blockDim.x) {
            float e = __expf(s[pi] - new_m);
            s[pi] = e;
            l += e;
        }
        __syncthreads();

        // Akumulasi V tile
        if (fast) {
            const int blk = lane >> 3;
            const int jb = (lane & 7) * 4;
            for (int pi = warp; pi < clen; pi += 4) {
                const int p = cs + pi;
                const DevRef r = vp[p / page_tokens];
                const int t = p % page_tokens;
                const uint64_t base = r.va + (uint64_t)(((uint64_t)t * n_kv_heads + kvh) * nblocks + blk) * 34;
                const block_q8_0* vb = (const block_q8_0*)base;
                const int8_t* vs = vb->qs + jb;
                const uint32_t w0 = *reinterpret_cast<const uint16_t*>(vs);
                const uint32_t w1 = *reinterpret_cast<const uint16_t*>(vs + 2);
                const uint32_t w = w0 | (w1 << 16);
                const float sc = s[pi] * __half2float(vb->d);
                a0 += sc * (float)(int8_t)(w & 0xffu);
                a1 += sc * (float)(int8_t)((w >> 8) & 0xffu);
                a2 += sc * (float)(int8_t)((w >> 16) & 0xffu);
                a3 += sc * (float)(int8_t)(w >> 24);
            }
        } else {
            for (int d = tid; d < head_dim; d += blockDim.x) {
                float acc = 0.f;
                for (int pi = 0; pi < clen; ++pi)
                    acc += s[pi] * kv_at(vp, page_tokens, n_kv_heads, nblocks, cs + pi, kvh, d, q8_0);
                out_base[(size_t)h * head_dim + d] += acc;
            }
        }
        m = new_m;
        __syncthreads();
    }

    // jumlah total -> normalisasi
    red[tid] = l;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (tid < st) red[tid] += red[tid + st];
        __syncthreads();
    }
    const float inv = 1.f / red[0];
    if (fast) {
        const int d0 = lane * 4;
        vpart[warp * 128 + d0] = a0;
        vpart[warp * 128 + d0 + 1] = a1;
        vpart[warp * 128 + d0 + 2] = a2;
        vpart[warp * 128 + d0 + 3] = a3;
        __syncthreads();
        out_base[(size_t)h * 128 + tid] = (vpart[tid] + vpart[128 + tid] + vpart[256 + tid] + vpart[384 + tid]) * inv;
    } else {
        for (int d = tid; d < head_dim; d += blockDim.x) out_base[(size_t)h * head_dim + d] *= inv;
    }
    (void)block_bytes;
}

extern "C" PascalStatus pascal_attn_decode_f32(PascalContext* c, uint64_t q_f32, const PascalKvView* v,
                                               uint64_t out_f32, float scale, int stream_id) {
    if (!c || !q_f32 || !v || !out_f32) return PASCAL_ERR_INVALID;
    if (v->kv_len <= 0 || v->window < 0 || v->n_kv_heads <= 0 || v->n_heads <= 0 ||
        v->n_heads % v->n_kv_heads || (v->head_dim % 32))
        return PASCAL_ERR_INVALID;
    {
        PascalAttnBatchParams bp = {};
        bp.batch_m = 1;
        bp.slot_ids[0] = 0;
        bp.kv_lens[0] = v->kv_len;
        bp.window = v->window;
        bp.sink_va = v->sink_va;
        attn_decode_kernel<<<v->n_heads, MAX_THREADS, 0, pstream(c, stream_id)>>>(
            (const float*)q_f32, (const DevRef*)v->k_page_table_va, (const DevRef*)v->v_page_table_va,
            (float*)out_f32, v->n_kv_heads, v->n_heads, v->head_dim, v->kv_len, v->page_tokens, 0,
            v->q8_0, scale, bp, 0);
    }
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

__global__ void kv_quantize_kernel(const float* __restrict__ src, const DevRef* __restrict__ pages,
                                   int n_kv_heads, int head_dim, int page_tokens, int q8_0,
                                   int tok_start) {
    const int token = tok_start + blockIdx.x;
    const int h = blockIdx.y;
    const int b = threadIdx.x;
    const int nblocks = head_dim >> 5;
    if (b >= nblocks) return;

    const float* s = src + ((size_t)blockIdx.x * n_kv_heads + h) * head_dim + b * 32;
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(s[i]));

    const int idx = ((token % page_tokens) * n_kv_heads + h) * nblocks + b;
    const DevRef r = pages[token / page_tokens];
    const uint64_t addr = r.va + (uint64_t)idx * (q8_0 ? 34 : 18);

    if (q8_0) {
        block_q8_0* dst = (block_q8_0*)addr;
        const float d = amax / 127.f;
        const float inv = d != 0.f ? 1.f / d : 0.f;
        dst->d = __float2half(d);
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            int q = (int)lrintf(s[i] * inv);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            dst->qs[i] = (int8_t)q;
        }
    } else {
        block_q4_0* dst = (block_q4_0*)addr;
        const float d = amax / 8.f;  // ggml: d = max / -8, rentang [-8,7]
        const float inv = d != 0.f ? 1.f / d : 0.f;
        dst->d = __float2half(d);
        int8_t q[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            int x = (int)lrintf(s[i] * inv);
            q[i] = (int8_t)(x < -8 ? -8 : (x > 7 ? 7 : x));
        }
#pragma unroll
        for (int i = 0; i < 16; ++i)
            dst->qs[i] = (uint8_t)((q[i] + 8) | ((q[i + 16] + 8) << 4));
    }
}

__global__ void kv_dequant_kernel(const DevRef* __restrict__ pages, float* __restrict__ dst,
                                  int n_kv_heads, int head_dim, int page_tokens, int q8_0) {
    const int token = blockIdx.x;
    const int h = blockIdx.y;
    const int nblocks = head_dim >> 5;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float v = kv_at(pages, page_tokens, n_kv_heads, nblocks, token, h, i, q8_0);
        dst[((size_t)token * n_kv_heads + h) * head_dim + i] = v;
    }
}

extern "C" PascalStatus pascal_kv_dequant(PascalContext* c, uint64_t page_table, uint64_t dst_f32,
                                          int32_t n_tokens, int32_t n_kv_heads, int32_t head_dim,
                                          int32_t page_tokens, int32_t q8_0, int stream_id) {
    if (!c || !page_table || !dst_f32 || n_tokens <= 0 || n_kv_heads <= 0 || (head_dim % 32) ||
        page_tokens <= 0)
        return PASCAL_ERR_INVALID;
    dim3 grid(n_tokens, n_kv_heads);
    kv_dequant_kernel<<<grid, 128, 0, pstream(c, stream_id)>>>((const DevRef*)page_table, (float*)dst_f32, n_kv_heads,
                                                 head_dim, page_tokens, q8_0);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

extern "C" PascalStatus pascal_kv_quantize_at(PascalContext* c, uint64_t src_f32, uint64_t page_table,
                                               int32_t n_tokens, int32_t tok_start, int32_t n_kv_heads,
                                               int32_t head_dim, int32_t page_tokens, int32_t q8_0,
                                               int stream_id) {
    if (!c || !src_f32 || !page_table || n_tokens <= 0 || tok_start < 0 || n_kv_heads <= 0 ||
        (head_dim % 32) || page_tokens <= 0)
        return PASCAL_ERR_INVALID;
    dim3 grid(n_tokens, n_kv_heads);
    kv_quantize_kernel<<<grid, head_dim / 32, 0, pstream(c, stream_id)>>>(
        (const float*)src_f32, (const DevRef*)page_table, n_kv_heads, head_dim, page_tokens, q8_0,
        tok_start);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

extern "C" PascalStatus pascal_kv_quantize(PascalContext* c, uint64_t src_f32, uint64_t page_table,
                                           int32_t n_tokens, int32_t n_kv_heads, int32_t head_dim,
                                           int32_t page_tokens, int32_t q8_0, int stream_id) {
    return pascal_kv_quantize_at(c, src_f32, page_table, n_tokens, 0, n_kv_heads, head_dim,
                                 page_tokens, q8_0, stream_id);
}

extern "C" PascalStatus pascal_attn_decode_b(PascalContext* c, uint64_t q_f32, uint64_t out_f32,
                                             const PascalAttnBatchParams* p) {
    if (!c || !q_f32 || !out_f32 || !p) return PASCAL_ERR_INVALID;
    if (p->batch_m <= 0 || p->batch_m > 16 || p->n_kv_heads <= 0 || p->n_heads <= 0 ||
        p->n_heads % p->n_kv_heads || (p->head_dim % 32) || !p->k_ptrs_va || !p->v_ptrs_va)
        return PASCAL_ERR_INVALID;
    for (int i = 0; i < p->batch_m; ++i) {
        if (p->kv_lens[i] <= 0 || p->window < 0) return PASCAL_ERR_INVALID;
    }
    dim3 grid((unsigned)p->n_heads, (unsigned)p->batch_m);
    attn_decode_kernel<<<grid, MAX_THREADS, 0, pstream(c, p->stream_id)>>>(
        (const float*)q_f32, nullptr, nullptr, (float*)out_f32, p->n_kv_heads, p->n_heads,
        p->head_dim, 0, p->page_tokens, 0, p->q8_0, p->scale, *p, 1);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

__global__ void kv_quantize_b_kernel(const float* __restrict__ src,
                                     const unsigned long long* __restrict__ table_ptrs,
                                     const PascalKvQBatchParams p) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int blk = threadIdx.x;
    const int n_kv_heads = p.n_kv_heads;
    const int head_dim = p.head_dim;
    const int nblocks = head_dim >> 5;
    if (blk >= nblocks) return;
    const int token = p.poss[b];
    const DevRef* pages = (const DevRef*)(uintptr_t)table_ptrs[p.slot_ids[b]];
    const float* s = src + (((size_t)b * n_kv_heads + h) * head_dim) + blk * 32;
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(s[i]));
    const int idx = ((token % p.page_tokens) * n_kv_heads + h) * nblocks + blk;
    const DevRef r = pages[token / p.page_tokens];
    const uint64_t addr = r.va + (uint64_t)idx * (p.q8_0 ? 34 : 18);
    if (p.q8_0) {
        block_q8_0* dst = (block_q8_0*)addr;
        const float d = amax / 127.f;
        const float inv = d != 0.f ? 1.f / d : 0.f;
        dst->d = __float2half(d);
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            int q = (int)lrintf(s[i] * inv);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            dst->qs[i] = (int8_t)q;
        }
    } else {
        block_q4_0* dst = (block_q4_0*)addr;
        const float d = amax / 8.f;
        const float inv = d != 0.f ? 1.f / d : 0.f;
        dst->d = __float2half(d);
        int8_t q[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            int x = (int)lrintf(s[i] * inv);
            q[i] = (int8_t)(x < -8 ? -8 : (x > 7 ? 7 : x));
        }
#pragma unroll
        for (int i = 0; i < 16; ++i)
            dst->qs[i] = (uint8_t)((q[i] + 8) | ((q[i + 16] + 8) << 4));
    }
}

extern "C" PascalStatus pascal_kv_quantize_b(PascalContext* c, uint64_t src_f32,
                                             const PascalKvQBatchParams* p) {
    if (!c || !src_f32 || !p) return PASCAL_ERR_INVALID;
    if (p->batch_m <= 0 || p->batch_m > 16 || p->n_kv_heads <= 0 || (p->head_dim % 32) ||
        p->page_tokens <= 0 || !p->table_ptrs_va)
        return PASCAL_ERR_INVALID;
    dim3 grid((unsigned)p->batch_m, (unsigned)p->n_kv_heads);
    kv_quantize_b_kernel<<<grid, p->head_dim / 32, 0, pstream(c, p->stream_id)>>>(
        (const float*)src_f32, (const unsigned long long*)p->table_ptrs_va, *p);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}


// QSA sparse attention decode: query satu token terhadap daftar token terpilih
// (sel_ids, ascending) pada KV paged Q8_0/Q4_0. Generik untuk head_dim 256.
__global__ void qsa_attn_decode_kernel(const float* __restrict__ q, const DevRef* __restrict__ k_pages,
                                       const DevRef* __restrict__ v_pages, const int32_t* __restrict__ sel_ids,
                                       int n_ids, float* __restrict__ out, int n_kv_heads, int n_heads,
                                       int head_dim, int page_tokens, int q8_0, float scale) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int group = n_heads / n_kv_heads;
    const int kvh = h / group;
    const int nblocks = head_dim >> 5;
    const float* qh = q + (size_t)h * head_dim;
    __shared__ float s[MAX_KV];
    __shared__ float red[MAX_THREADS];

    for (int p = tid; p < n_ids; p += blockDim.x) {
        const int tok = sel_ids[p];
        float acc = 0.f;
        for (int i = 0; i < head_dim; ++i)
            acc += qh[i] * kv_at(k_pages, page_tokens, n_kv_heads, nblocks, tok, kvh, i, q8_0);
        s[p] = acc * scale;
    }
    __syncthreads();
    float lmax = -INFINITY;
    for (int p = tid; p < n_ids; p += blockDim.x) lmax = fmaxf(lmax, s[p]);
    red[tid] = lmax;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (tid < st) red[tid] = fmaxf(red[tid], red[tid + st]);
        __syncthreads();
    }
    const float mx = red[0];
    __syncthreads();
    float lsum = 0.f;
    for (int p = tid; p < n_ids; p += blockDim.x) {
        const float e = __expf(s[p] - mx);
        s[p] = e;
        lsum += e;
    }
    red[tid] = lsum;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (tid < st) red[tid] += red[tid + st];
        __syncthreads();
    }
    const float inv = 1.f / red[0];
    __syncthreads();
    for (int p = tid; p < n_ids; p += blockDim.x) s[p] *= inv;
    __syncthreads();
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.f;
        for (int p = 0; p < n_ids; ++p) {
            const int tok = sel_ids[p];
            acc += s[p] * kv_at(v_pages, page_tokens, n_kv_heads, nblocks, tok, kvh, d, q8_0);
        }
        out[(size_t)h * head_dim + d] = acc;
    }
}

extern "C" PascalStatus pascal_qsa_attn_decode_f32(PascalContext* c, uint64_t q_f32,
                                                   uint64_t k_table, uint64_t v_table,
                                                   uint64_t sel_ids_va, int32_t n_ids, uint64_t out_f32,
                                                   int32_t n_kv_heads, int32_t n_heads, int32_t head_dim,
                                                   int32_t page_tokens, int32_t q8_0, float scale,
                                                   int32_t stream_id) {
    if (!c || !q_f32 || !k_table || !v_table || !sel_ids_va || !out_f32 || n_ids <= 0 ||
        n_ids > MAX_KV || n_kv_heads <= 0 || n_heads <= 0 || (n_heads % n_kv_heads) ||
        (head_dim % 32) || page_tokens <= 0)
        return PASCAL_ERR_INVALID;
    qsa_attn_decode_kernel<<<n_heads, MAX_THREADS, 0, pstream(c, stream_id)>>>(
        (const float*)q_f32, (const DevRef*)k_table, (const DevRef*)v_table,
        (const int32_t*)sel_ids_va, n_ids, (float*)out_f32, n_kv_heads, n_heads, head_dim,
        page_tokens, q8_0, scale);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}
