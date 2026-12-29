// matvec_quant.cu — Linear quantized weights (banyak tipe GGML) x aktivasi FP32.
//
// Desain: satu warp menghitung satu baris output; lane g (0..31) menangani
// 8 elemen kontigu dari tiap super-blok 256 elemen. Bobot didekuantisasi di
// register (sekali per 8 elemen) lalu didot-kan ke M baris aktivasi f32.
// Cocok untuk decode (M <= 8) dan bandwidth-bound; jalur prefill tetap
// memakai wide-dequant + cublasSgemm.
#include "pascal_sm61.h"
#include "pascal_internal.h"
#include "pascal_iq_tables.cuh"
#include <cuda_fp16.h>
#include <cstdint>

enum {
    QT_F32 = 0,
    QT_F16 = 1,
    QT_Q4_0 = 2,
    QT_Q8_0 = 8,
    QT_Q2K = 10,
    QT_Q3K = 11,
    QT_Q4K = 12,
    QT_Q5K = 13,
    QT_Q6K = 14,
    QT_IQ3S = 21,
    QT_IQ2S = 22,
    QT_IQ4XS = 23,
    QT_IQ2XXS = 16,
    QT_IQ2XS = 17,
    QT_IQ3XXS = 18,
    QT_IQ1M = 29,
    QT_BF16 = 30,
    QT_Q5_0 = 6,
    QT_MXFP4 = 39,
};

static __device__ __forceinline__ float f16_dev(const unsigned char* p) {
    unsigned short bits = (unsigned short)p[0] | ((unsigned short)p[1] << 8);
    return __half2float(__ushort_as_half(bits));
}

static __device__ __forceinline__ uint4 ld16g(const void* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }
static __device__ __forceinline__ unsigned long long ld64g(const void* p) { return __ldg(reinterpret_cast<const unsigned long long*>(p)); }
static __device__ __forceinline__ unsigned int ld32g(const void* p) { return __ldg(reinterpret_cast<const unsigned int*>(p)); }
static __device__ __forceinline__ uint2 ld8g(const void* p) { return __ldg(reinterpret_cast<const uint2*>(p)); }

static __device__ __forceinline__ unsigned long long load8_dev(const unsigned char* p) {
    unsigned long long a = (unsigned long long)p;
    if ((a & 7ULL) == 0) return ld64g(p);
    if ((a & 3ULL) == 0) {
        const unsigned int* q = reinterpret_cast<const unsigned int*>(p);
        return (unsigned long long)ld32g(q) | ((unsigned long long)ld32g(q + 1) << 32);
    }
    // offset 2 (mod 4): p-2, p+2 4-byte aligned; p+6 2-byte aligned
    unsigned int w0 = ld32g(p - 2);
    unsigned int w1 = ld32g(p + 2);
    unsigned short w2 = __ldg(reinterpret_cast<const unsigned short*>(p + 6));
    return (unsigned long long)(w0 >> 16) | ((unsigned long long)w1 << 16) |
           ((unsigned long long)w2 << 48);
}

static __device__ __forceinline__ int get_scale_min_k4_dev(int j, const unsigned char* q, int* sc, int* mn) {
    if (j < 4) {
        *sc = q[j] & 63;
        *mn = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
    return 0;
}

static __host__ __device__ __forceinline__ int quant_block_bytes(int qt) {
    switch (qt) {
        case QT_F32: return 1024;
        case QT_F16: return 512;
        case QT_Q4_0: return 144;   // 8 x 18
        case QT_Q5_0: return 176;   // 8 x 22
        case QT_MXFP4: return 136;  // 8 x 17
        case QT_Q8_0: return 272;   // 8 x 34
        case QT_Q2K: return 84;
        case QT_Q3K: return 110;
        case QT_Q4K: return 144;
        case QT_Q5K: return 176;
        case QT_Q6K: return 210;
        case QT_IQ3S: return 110;
        case QT_IQ2S: return 82;
        case QT_IQ4XS: return 136;
        case QT_IQ2XXS: return 66;
        case QT_IQ2XS: return 74;
        case QT_IQ3XXS: return 98;
        case QT_IQ1M: return 56;
        case QT_BF16: return 512;
        default: return 0;
    }
}

static __host__ __device__ __forceinline__ int quant_is_valid(int qt) {
    return quant_block_bytes(qt) > 0;
}

// Dekuantisasi 8 elemen kontigu (group g, 0..31) dari satu super-blok 256 elemen.
template <int QT>
static __device__ __forceinline__ void deq_group(const unsigned char* blk, int g, float* out) {
    if (QT == QT_F32) {
        const float* f = reinterpret_cast<const float*>(blk);
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = f[g * 8 + j];
    } else if (QT == QT_F16) {
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = f16_dev(blk + (g * 8 + j) * 2);
    } else if (QT == QT_BF16) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned short b = (unsigned short)blk[(g * 8 + j) * 2] |
                               ((unsigned short)blk[(g * 8 + j) * 2 + 1] << 8);
            out[j] = __uint_as_float((unsigned int)b << 16);
        }
    } else if (QT == QT_Q4_0) {
        int b = g >> 2, q = g & 3;
        const unsigned char* p = blk + b * 18;
        float d = f16_dev(p);
        int start = (q & 1) * 8;
        bool hi = (q >= 2);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned char byte = p[2 + start + j];
            int v = hi ? (int)(byte >> 4) : (int)(byte & 0x0F);
            out[j] = d * (float)(v - 8);
        }
    } else if (QT == QT_Q5_0) {
        int b = g >> 2, q = g & 3;
        const unsigned char* p = blk + b * 22;
        float d = f16_dev(p);
        unsigned int qh = (unsigned int)p[2] | ((unsigned int)p[3] << 8) | ((unsigned int)p[4] << 16) | ((unsigned int)p[5] << 24);
        int start = (q & 1) * 8;
        bool hi = (q >= 2);
        int ebase = (hi ? 16 : 0) + start;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned char byte = p[6 + start + j];
            int v = hi ? (int)(byte >> 4) : (int)(byte & 0x0F);
            int bit = (int)((qh >> (ebase + j)) & 1u);
            out[j] = d * (float)(v + bit * 16 - 16);
        }
    } else if (QT == QT_MXFP4) {
        int b = g >> 2, q = g & 3;
        const unsigned char* p = blk + b * 17;
        unsigned int e = p[0];
        float d = (e == 0) ? 0.f : __uint_as_float(e << 23) * 0.5f;
        int start = (q & 1) * 8;
        bool hi = (q >= 2);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned char byte = p[1 + start + j];
            int nib = hi ? (int)(byte >> 4) : (int)(byte & 0x0F);
            int m = nib & 7;
            int v = m <= 4 ? m : (m == 5 ? 6 : (m == 6 ? 8 : 12));
            if (nib & 8) v = -v;
            out[j] = d * (float)v;
        }
    } else if (QT == QT_Q8_0) {
        int b = g >> 2, q = g & 3;
        const unsigned char* p = blk + b * 34;
        float d = f16_dev(p);
        const signed char* qs = reinterpret_cast<const signed char*>(p + 2 + q * 8);
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = d * (float)qs[j];
    } else if (QT == QT_Q4K) {
        int c = g >> 3;            // 4 chunk x 64 elemen
        int q = g & 7;
        bool hi = (q >= 4);
        int sub = hi ? (q - 4) : q;
        float d = f16_dev(blk);
        float dmin = f16_dev(blk + 2);
        const unsigned char* scales = blk + 4;
        const unsigned char* qs = blk + 16 + c * 32;
        int sc, mn;
        get_scale_min_k4_dev(2 * c + (hi ? 1 : 0), scales, &sc, &mn);
        float dl = d * (float)sc;
        float ml = dmin * (float)mn;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned char byte = qs[sub * 8 + j];
            int v = hi ? (int)(byte >> 4) : (int)(byte & 0x0F);
            out[j] = dl * (float)v - ml;
        }
    } else if (QT == QT_Q5K) {
        int c = g >> 3;
        int q = g & 7;
        bool hi = (q >= 4);
        int sub = hi ? (q - 4) : q;
        float d = f16_dev(blk);
        float dmin = f16_dev(blk + 2);
        const unsigned char* scales = blk + 4;
        const unsigned char* qh = blk + 16;
        const unsigned char* qs = blk + 48 + c * 32;
        int sc, mn;
        get_scale_min_k4_dev(2 * c + (hi ? 1 : 0), scales, &sc, &mn);
        float dl = d * (float)sc;
        float ml = dmin * (float)mn;
        unsigned char bit = (unsigned char)(1u << (2 * c + (hi ? 1 : 0)));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int l = sub * 8 + j;
            unsigned char byte = qs[l];
            int v = hi ? (int)(byte >> 4) : (int)(byte & 0x0F);
            if (qh[l] & bit) v += 16;
            out[j] = dl * (float)v - ml;
        }
    } else if (QT == QT_Q6K) {
        int half = g >> 4;
        int w = g & 15;
        int r = w >> 2;            // 0..3: q1..q4
        int lstart = (w & 3) * 8;
        const unsigned char* ql = blk + half * 64 + (r & 1) * 32 + lstart;
        const unsigned char* qh = blk + 128 + half * 32 + lstart;
        const signed char* sc = reinterpret_cast<const signed char*>(blk + 192 + half * 8);
        float d = f16_dev(blk + 208);
        int is = lstart >> 4;
        float dl = d * (float)sc[is + 2 * r];
        // vektor 8 byte; alamat selalu minimal 2-byte aligned (offset kelipatan 8)
        unsigned long long ql8 = load8_dev(ql);
        unsigned long long qh8 = load8_dev(qh);
        if (r >= 2) ql8 = (ql8 >> 4) & 0x0F0F0F0F0F0F0F0FULL;
        else ql8 &= 0x0F0F0F0F0F0F0F0FULL;
        unsigned long long hi = (qh8 >> (2 * r)) & 0x0303030303030303ULL;
        unsigned long long q6 = ql8 | (hi << 4);
        // ubah tiap byte (q-32) menjadi representasi int8 dua-komplemen
        unsigned long long t = (q6 & 0x2020202020202020ULL) >> 5;
        unsigned long long hib = 0xE0E0E0E0E0E0E0E0ULL ^ (t * 0xE0ULL);
        unsigned long long sv = hib | (q6 & 0x1F1F1F1F1F1F1F1FULL);
        signed long long ss = (signed long long)sv;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = (int)((ss >> (8 * j)));
            out[j] = dl * (float)(signed char)q;
        }
    } else if (QT == QT_Q2K) {
        int half = g >> 4;
        int local = (g & 15) * 8;
        int jblk = local >> 5;     // 0..3
        int s = local & 31;
        int l = s >> 4;            // 0..1
        int mstart = s & 15;       // 0 atau 8
        const unsigned char* scales = blk;
        const unsigned char* q = blk + 16 + half * 32;
        int is = half * 8 + jblk * 2 + l;
        unsigned char sc = scales[is];
        float d = f16_dev(blk + 80);
        float dmin = f16_dev(blk + 82);
        float dl = d * (float)(sc & 0x0F);
        float ml = dmin * (float)(sc >> 4);
        int shift = 2 * jblk;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned char byte = q[l * 16 + mstart + j];
            out[j] = dl * (float)((byte >> shift) & 3) - ml;
        }
    } else if (QT == QT_Q3K) {
        int half = g >> 4;
        int local = (g & 15) * 8;
        int jblk = local >> 5;
        int s = local & 31;
        int part = s >> 4;         // 0..1
        int mstart = s & 15;       // 0 atau 8
        const unsigned char* hm = blk;
        const unsigned char* q = blk + 32 + half * 32;
        const unsigned char* raw = blk + 96;
        float d_all = f16_dev(blk + 108);
        // unpack 16 sub-skala 6-bit dari 12 byte
        unsigned int aux[4];
        for (int j = 0; j < 3; ++j) {
            int o = j * 4;
            aux[j] = (unsigned int)raw[o] | ((unsigned int)raw[o + 1] << 8) |
                     ((unsigned int)raw[o + 2] << 16) | ((unsigned int)raw[o + 3] << 24);
        }
        const unsigned int KMASK1 = 0x03030303u, KMASK2 = 0x0F0F0F0Fu;
        unsigned int tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
        aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
        aux[0] = (aux[0] & KMASK2) | (((tmp >> 0) & KMASK1) << 4);
        aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
        int sb[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned int a = aux[j];
            sb[j * 4 + 0] = (int)(signed char)(a & 0xFF);
            sb[j * 4 + 1] = (int)(signed char)((a >> 8) & 0xFF);
            sb[j * 4 + 2] = (int)(signed char)((a >> 16) & 0xFF);
            sb[j * 4 + 3] = (int)(signed char)((a >> 24) & 0xFF);
        }
        int is = half * 8 + jblk * 2 + part;
        float dl = d_all * (float)(sb[is] - 32);
        int mbit = 1 << (half * 4 + jblk);
        int shift = 2 * jblk;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int l = mstart + j;
            unsigned char qb = q[part * 16 + l];
            int qv = (int)((qb >> shift) & 3);
            int hv = (int)(hm[part * 16 + l] & mbit) ? 0 : 4;
            out[j] = dl * (float)(qv - hv);
        }
    } else if (QT == QT_IQ2S) {
        int ib = g >> 2;
        int l = g & 3;
        float d = f16_dev(blk);
        const unsigned char* qs = blk + 2;
        const unsigned char* qh = blk + 66;
        const unsigned char* scales = blk + 74;
        const unsigned char* signs = blk + 34;
        unsigned char sc = scales[ib];
        int nib = (l >> 1) == 0 ? (sc & 0x0F) : (sc >> 4);
        float dl = d * (0.5f + (float)nib) * 0.25f;
        int idx = (int)qs[4 * ib + l] |
                  (int)((((unsigned int)qh[ib] << (8 - 2 * l)) & 0x300u));
        unsigned long long grid = PASCAL_IQ2S_GRID[idx];
        unsigned char sg = signs[4 * ib + l];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int gb = (int)((grid >> (8 * j)) & 0xFFull);
            float t = (sg & (1 << j)) ? -1.0f : 1.0f;
            out[j] = dl * (float)gb * t;
        }
    } else if (QT == QT_IQ3S) {
        int p = g >> 3;            // pair 0..3
        int qg = g & 7;
        int half = qg >> 2;
        int l = qg & 3;
        float d = f16_dev(blk);
        const unsigned char* qs = blk + 2;
        const unsigned char* qh = blk + 66;
        const unsigned char* signs = blk + 74;
        const unsigned char* scales = blk + 106;
        unsigned char sc = scales[p];
        float db = (half == 0) ? d * (1.0f + 2.0f * (float)(sc & 0x0F))
                               : d * (1.0f + 2.0f * (float)(sc >> 4));
        unsigned char qhb = qh[p * 2 + half];
        int off_qs = p * 16 + half * 8;
        int idx1 = (int)qs[off_qs + 2 * l] |
                   (int)((((unsigned int)qhb << (8 - 2 * l)) & 0x100u));
        int idx2 = (int)qs[off_qs + 2 * l + 1] |
                   (int)((((unsigned int)qhb << (7 - 2 * l)) & 0x100u));
        unsigned int g1 = PASCAL_IQ3S_GRID[idx1];
        unsigned int g2 = PASCAL_IQ3S_GRID[idx2];
        unsigned char sg = signs[p * 8 + half * 4 + l];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float t0 = (sg & (1 << j)) ? -1.0f : 1.0f;
            float t1 = (sg & (1 << (j + 4))) ? -1.0f : 1.0f;
            out[j] = db * (float)((g1 >> (8 * j)) & 0xFFu) * t0;
            out[j + 4] = db * (float)((g2 >> (8 * j)) & 0xFFu) * t1;
        }
    } else if (QT == QT_IQ4XS) {
        int ib = g >> 2;
        int q = g & 3;
        bool hi = (q >= 2);
        int sub = hi ? (q - 2) : q;
        float d = f16_dev(blk);
        unsigned int scales_h = (unsigned int)blk[2] | ((unsigned int)blk[3] << 8);
        const unsigned char* scales_l = blk + 4;
        const unsigned char* qs = blk + 8 + ib * 16 + sub * 8;
        unsigned int ls = (unsigned int)((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                          (((scales_h >> (2 * ib)) & 3u) << 4);
        float dl = d * (float)((int)ls - 32);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned char byte = qs[j];
            int v = hi ? (int)(byte >> 4) : (int)(byte & 0x0F);
            out[j] = dl * (float)((int)PASCAL_KVALUES_IQ4NL[v]);
        }
    } else if (QT == QT_IQ2XXS) {
        int ib = g >> 2;
        int l = g & 3;
        float d = f16_dev(blk);
        unsigned long long aux = load8_dev(blk + 2 + ib * 8);
        unsigned int aux_lo = (unsigned int)aux, aux_hi = (unsigned int)(aux >> 32);
        float dl = d * (0.5f + (float)((aux_hi >> 28) & 15u)) * 0.25f;
        int idx = (int)((aux_lo >> (8 * l)) & 0xFFu);
        unsigned char sg = PASCAL_KSIGNS_IQ2XS[(aux_hi >> (7 * l)) & 127u];
        unsigned long long grid = PASCAL_IQ2XXS_GRID[idx];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int gb = (int)((grid >> (8 * j)) & 0xFFull);
            float t = (sg & (1 << j)) ? -1.0f : 1.0f;
            out[j] = dl * (float)gb * t;
        }
    } else if (QT == QT_IQ2XS) {
        int ib = g >> 2;
        int l = g & 3;
        float d = f16_dev(blk);
        unsigned char sc = blk[66 + ib];
        float dl = d * (0.5f + (float)(((l >> 1) == 0) ? (sc & 15u) : (sc >> 4))) * 0.25f;
        unsigned int v = (unsigned int)blk[2 + 8 * ib + 2 * l] |
                         ((unsigned int)blk[2 + 8 * ib + 2 * l + 1] << 8);
        unsigned char sg = PASCAL_KSIGNS_IQ2XS[v >> 9];
        unsigned long long grid = PASCAL_IQ2XS_GRID[v & 511u];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int gb = (int)((grid >> (8 * j)) & 0xFFull);
            float t = (sg & (1 << j)) ? -1.0f : 1.0f;
            out[j] = dl * (float)gb * t;
        }
    } else if (QT == QT_IQ3XXS) {
        int ib = g >> 2;
        int l = g & 3;
        float d = f16_dev(blk);
        const unsigned char* sas = blk + 66 + 4 * ib;
        unsigned int aux = (unsigned int)sas[0] | ((unsigned int)sas[1] << 8) |
                           ((unsigned int)sas[2] << 16) | ((unsigned int)sas[3] << 24);
        float db = d * (0.5f + (float)((aux >> 28) & 15u)) * 0.5f;
        unsigned char sg = PASCAL_KSIGNS_IQ2XS[(aux >> (7 * l)) & 127u];
        unsigned int g1 = PASCAL_IQ3XXS_GRID[blk[2 + 8 * ib + 2 * l]];
        unsigned int g2 = PASCAL_IQ3XXS_GRID[blk[2 + 8 * ib + 2 * l + 1]];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float t0 = (sg & (1 << j)) ? -1.0f : 1.0f;
            float t1 = (sg & (1 << (j + 4))) ? -1.0f : 1.0f;
            out[j] = db * (float)((g1 >> (8 * j)) & 0xFFu) * t0;
            out[j + 4] = db * (float)((g2 >> (8 * j)) & 0xFFu) * t1;
        }
    } else if (QT == QT_IQ1M) {
        int ib = g >> 2;
        int l = g & 3;
        const unsigned char* scb = blk + 48;
        unsigned int s0 = (unsigned int)scb[0] | ((unsigned int)scb[1] << 8);
        unsigned int s1 = (unsigned int)scb[2] | ((unsigned int)scb[3] << 8);
        unsigned int s2 = (unsigned int)scb[4] | ((unsigned int)scb[5] << 8);
        unsigned int s3 = (unsigned int)scb[6] | ((unsigned int)scb[7] << 8);
        unsigned short dbits = (unsigned short)((s0 >> 12) | ((s1 >> 8) & 0xF0u) |
                                                ((s2 >> 4) & 0xF00u) | (s3 & 0xF000u));
        float d = __half2float(__ushort_as_half(dbits));
        unsigned int sf = (ib == 0 || ib == 1) ? s0 : (ib == 2 || ib == 3) ? s1 :
                          (ib == 4 || ib == 5) ? s2 : s3;
        float dl = d * (2.0f * (float)((sf >> (6 * (ib & 1) + ((l < 2) ? 0 : 3))) & 7u) + 1.0f);
        const unsigned char* qs = blk + 4 * ib;
        const unsigned char* qh = blk + 32 + 2 * ib;
        int idx;
        bool neg;
        if (l == 0) { idx = (int)qs[0] | (((int)qh[0] << 8) & 0x700); neg = (qh[0] & 8) != 0; }
        else if (l == 1) { idx = (int)qs[1] | (((int)qh[0] << 4) & 0x700); neg = (qh[0] & 0x80) != 0; }
        else if (l == 2) { idx = (int)qs[2] | (((int)qh[1] << 8) & 0x700); neg = (qh[1] & 8) != 0; }
        else { idx = (int)qs[3] | (((int)qh[1] << 4) & 0x700); neg = (qh[1] & 0x80) != 0; }
        float delta = neg ? -0.125f : 0.125f;
        unsigned long long grid = PASCAL_IQ1S_GRID[idx];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int gv = (int)(signed char)((grid >> (8 * j)) & 0xFFull);
            out[j] = dl * ((float)gv + delta);
        }
    }
}

static __host__ __device__ __forceinline__ size_t row_bytes_quant(int qt, int k_dim) {
    // Q4_0/Q8_0 tersusun dari blok 32 elemen independen: stride baris
    // valid juga untuk k%256!=0 (tail dihitung kernel generik).
    if (qt == QT_Q4_0 || qt == QT_Q5_0 || qt == QT_MXFP4 || qt == QT_Q8_0)
        return (size_t)(k_dim / 32) * (size_t)(quant_block_bytes(qt) / 8);
    return (size_t)(k_dim / 256) * (size_t)quant_block_bytes(qt);
}

template <int QT, int MAXM>
__global__ void matvec_quant_kernel(const unsigned long long* __restrict__ w_table,
                                    unsigned long long w_single,
                                    const unsigned long long* __restrict__ x_table,
                                    unsigned long long x_single, float* __restrict__ y,
                                    int m_rows, int n_out, int k_dim) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int row = blockIdx.x * warps + warp;
    if (row >= n_out) return;
    const int slice = blockIdx.y;

    const unsigned long long wbase = w_table ? w_table[slice] : w_single;
    const unsigned long long xbase = x_table ? x_table[slice] : x_single;
    const unsigned char* wr =
        reinterpret_cast<const unsigned char*>(wbase) + (size_t)row * row_bytes_quant(QT, k_dim);
    const int nblk = k_dim >> 8;
    const int g = lane;

    float acc[MAXM];
#pragma unroll
    for (int m = 0; m < MAXM; ++m) acc[m] = 0.f;

    for (int b = 0; b < nblk; ++b) {
        const unsigned char* blk = wr + (size_t)b * quant_block_bytes(QT);
        float wv[8];
        deq_group<QT>(blk, g, wv);
        const int xoff = b * 256 + g * 8;
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m >= m_rows) break;
            const size_t mi = (size_t)m;
            const float* xp = reinterpret_cast<const float*>(xbase) + mi * (size_t)k_dim + xoff;
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += wv[j] * xp[j];
            acc[m] += s;
        }
    }

#pragma unroll
    for (int m = 0; m < MAXM; ++m) {
        if (m >= m_rows) break;
        float v = acc[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) {
            const size_t yi = ((size_t)slice * m_rows + m) * (size_t)n_out + row;
            y[yi] = v;
        }
    }
}

template <int QT>
static void launch_quant_kernel(const uint64_t* w_table, uint64_t w_single,
                                const uint64_t* x_table, uint64_t x_single, float* y,
                                int m_rows, int n_out, int k_dim, int n_slices, cudaStream_t stream) {
    const int warps = 4;
    const int threads = warps * 32;
    dim3 grid((n_out + warps - 1) / warps, n_slices);
    if (m_rows <= 1)
        matvec_quant_kernel<QT, 1><<<grid, threads, 0, stream>>>(
            (const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table,
            x_single, y, m_rows, n_out, k_dim);
    else if (m_rows <= 4)
        matvec_quant_kernel<QT, 4><<<grid, threads, 0, stream>>>(
            (const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table,
            x_single, y, m_rows, n_out, k_dim);
    else
        matvec_quant_kernel<QT, 8><<<grid, threads, 0, stream>>>(
            (const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table,
            x_single, y, m_rows, n_out, k_dim);
}

extern "C" PascalStatus pascal_linear_quant_f32(
    PascalContext* c, uint64_t w_va, uint64_t x_va, uint64_t y_f32, int32_t qtype,
    int32_t n_slices, int32_t m_rows, int32_t n_out, int32_t k_dim, int32_t w_is_table,
    int32_t x_is_table, int32_t stream_id) {
    if (!c || !w_va || !x_va || !y_f32 || n_slices <= 0 || n_slices > 256 || m_rows <= 0 ||
        m_rows > 8 || n_out <= 0 || k_dim <= 0 || (k_dim % 256) != 0 || !quant_is_valid(qtype))
        return PASCAL_ERR_INVALID;
    const uint64_t* wt = w_is_table ? (const uint64_t*)w_va : nullptr;
    const uint64_t* xt = x_is_table ? (const uint64_t*)x_va : nullptr;
    float* y = (float*)y_f32;
    cudaStream_t stream = pstream(c, stream_id);
    switch (qtype) {
        case QT_F32: launch_quant_kernel<QT_F32>(wt, w_va, xt, x_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_F16: launch_quant_kernel<QT_F16>(wt, w_va, xt, x_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_BF16: launch_quant_kernel<QT_BF16>(wt, w_va, xt, x_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_Q4_0: launch_quant_kernel<QT_Q4_0>(wt, w_va, xt, x_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_Q8_0: launch_quant_kernel<QT_Q8_0>(wt, w_va, xt, x_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_Q2K: launch_quant_kernel<QT_Q2K>(wt, w_va, xt, x_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_Q3K: launch_quant_kernel<QT_Q3K>(wt, w_va, xt, x_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_Q4K: launch_quant_kernel<QT_Q4K>(wt, w_va, xt, x_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_Q5K: launch_quant_kernel<QT_Q5K>(wt, w_va, xt, x_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_Q6K: launch_quant_kernel<QT_Q6K>(wt, w_va, xt, x_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_IQ3S: launch_quant_kernel<QT_IQ3S>(wt, w_va, xt, x_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_IQ2S: launch_quant_kernel<QT_IQ2S>(wt, w_va, xt, x_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_IQ4XS: launch_quant_kernel<QT_IQ4XS>(wt, w_va, xt, x_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_IQ2XXS: launch_quant_kernel<QT_IQ2XXS>(wt, w_va, xt, x_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_IQ2XS: launch_quant_kernel<QT_IQ2XS>(wt, w_va, xt, x_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_IQ3XXS: launch_quant_kernel<QT_IQ3XXS>(wt, w_va, xt, x_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_IQ1M: launch_quant_kernel<QT_IQ1M>(wt, w_va, xt, x_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        default: return PASCAL_ERR_UNSUPPORTED;
    }
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}

// ============================================================================
// Jalur dp4a: bobot terkuantisasi -> int8 per grup + skala, aktivasi Q8_1.
// y = W * x ; baris output dihitung satu warp, lane g menangani 8 elemen.
// ============================================================================

static __device__ __forceinline__ unsigned int load4_dev(const unsigned char* p) {
    unsigned long long a = (unsigned long long)p;
    if ((a & 3ULL) == 0) return ld32g(p);
    // selalu 2-byte aligned (offset byte GGUF kelipatan 2)
    unsigned short lo = __ldg(reinterpret_cast<const unsigned short*>(p));
    unsigned short hi = __ldg(reinterpret_cast<const unsigned short*>(p + 2));
    return (unsigned int)lo | ((unsigned int)hi << 16);
}

struct DqGroup {
    int lo;
    int hi;
    float scale;
    float offset;
};

static __device__ __forceinline__ unsigned int apply_sign4(unsigned int v, unsigned int s4) {
    unsigned int m = ((s4 & 1u) ? 0x000000FFu : 0u) | ((s4 & 2u) ? 0x0000FF00u : 0u) |
                     ((s4 & 4u) ? 0x00FF0000u : 0u) | ((s4 & 8u) ? 0xFF000000u : 0u);
    return (v ^ m) + (m & 0x01010101u);
}

static __device__ __forceinline__ unsigned int pack_kv4(unsigned int nibbles) {
    unsigned int b0 = (unsigned char)PASCAL_KVALUES_IQ4NL[nibbles & 15u];
    unsigned int b1 = (unsigned char)PASCAL_KVALUES_IQ4NL[(nibbles >> 8) & 15u];
    unsigned int b2 = (unsigned char)PASCAL_KVALUES_IQ4NL[(nibbles >> 16) & 15u];
    unsigned int b3 = (unsigned char)PASCAL_KVALUES_IQ4NL[(nibbles >> 24) & 15u];
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

static __device__ __forceinline__ int q6_conv4(unsigned int ql4, unsigned int qh4, int r) {
    unsigned int a = (ql4 >> ((r >= 2) ? 4 : 0)) & 0x0F0F0F0Fu;
    unsigned int hi = (qh4 >> (2 * r)) & 0x03030303u;
    unsigned int q6 = a | (hi << 4);
    unsigned int t = (q6 & 0x20202020u) >> 5;
    unsigned int hib = 0xE0E0E0E0u ^ (t * 0xE0u);
    return (int)(hib | (q6 & 0x1F1F1F1Fu));
}

template <int QT>
static __device__ __forceinline__ DqGroup decode_q8_group(const unsigned char* blk, int g) {
    DqGroup o;
    o.offset = 0.f;
    if (QT == QT_Q6K) {
        int half = g >> 4;
        int w = g & 15;
        int r = w >> 2;
        int lstart = (w & 3) * 8;
        const unsigned char* ql = blk + half * 64 + (r & 1) * 32 + lstart;
        const unsigned char* qh = blk + 128 + half * 32 + lstart;
        const signed char* sc = reinterpret_cast<const signed char*>(blk + 192 + half * 8);
        float d = f16_dev(blk + 208);
        o.scale = d * (float)sc[(lstart >> 4) + 2 * r];
        unsigned long long ql8 = load8_dev(ql);
        unsigned long long qh8 = load8_dev(qh);
        if (r >= 2) ql8 = (ql8 >> 4) & 0x0F0F0F0F0F0F0F0FULL;
        else ql8 &= 0x0F0F0F0F0F0F0F0FULL;
        unsigned long long q6 = ql8 | (((qh8 >> (2 * r)) & 0x0303030303030303ULL) << 4);
        unsigned long long t = (q6 & 0x2020202020202020ULL) >> 5;
        unsigned long long sv = (0xE0E0E0E0E0E0E0E0ULL ^ (t * 0xE0ULL)) | (q6 & 0x1F1F1F1F1F1F1F1FULL);
        o.lo = (int)(unsigned int)sv;
        o.hi = (int)(unsigned int)(sv >> 32);
    } else if (QT == QT_Q8_0) {
        int sub = g >> 2, q = g & 3;
        const unsigned char* p = blk + sub * 34;
        o.scale = f16_dev(p);
        const unsigned char* qs = p + 2 + q * 8;
        o.lo = (int)load4_dev(qs);
        o.hi = (int)load4_dev(qs + 4);
    } else if (QT == QT_Q4_0) {
        int sub = g >> 2, q = g & 3;
        const unsigned char* p = blk + sub * 18;
        o.scale = f16_dev(p);
        const unsigned char* qs = p + 2 + (q & 1) * 8;
        unsigned int shift = (q >= 2) ? 4 : 0;
        unsigned int n0 = (load4_dev(qs) >> shift) & 0x0F0F0F0Fu;
        unsigned int n1 = (load4_dev(qs + 4) >> shift) & 0x0F0F0F0Fu;
        unsigned int b30 = (n0 & 0x08080808u) >> 3;
        unsigned int b31 = (n1 & 0x08080808u) >> 3;
        o.lo = (int)((0xF8F8F8F8u ^ (b30 * 0xF8u)) | (n0 & 0x07070707u));
        o.hi = (int)((0xF8F8F8F8u ^ (b31 * 0xF8u)) | (n1 & 0x07070707u));
    } else if (QT == QT_Q5_0) {
        int sub = g >> 2, q = g & 3;
        const unsigned char* p = blk + sub * 22;
        o.scale = f16_dev(p);
        unsigned int qh = load4_dev(p + 2);
        const unsigned char* qs = p + 6 + (q & 1) * 8;
        unsigned int shift = (q >= 2) ? 4 : 0;
        unsigned int n0 = (load4_dev(qs) >> shift) & 0x0F0F0F0Fu;
        unsigned int n1 = (load4_dev(qs + 4) >> shift) & 0x0F0F0F0Fu;
        const int ebase = (q >= 2 ? 16 : 0) + (q & 1) * 8;
        int lo = 0, hi = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int v0 = (int)((n0 >> (8 * i)) & 0x0F) + (int)((qh >> (ebase + i)) & 1u) * 16 - 16;
            int v1 = (int)((n1 >> (8 * i)) & 0x0F) + (int)((qh >> (ebase + 4 + i)) & 1u) * 16 - 16;
            lo |= (v0 & 0xFF) << (8 * i);
            hi |= (v1 & 0xFF) << (8 * i);
        }
        o.lo = lo;
        o.hi = hi;
    } else if (QT == QT_MXFP4) {
        // Blok 17B: byte e (E8M0) + 16B nibble split-half (ggml).
        // Nilai tabel E2M1 ter-doubled [0,1,2,3,4,6,8,12,0,-1,...,-12]
        // × 2^(e-127) × 0.5 — diskala 0.5 ke o.scale, nilai int8 ke dp4a.
        int sub = g >> 2, q = g & 3;
        const unsigned char* p = blk + sub * 17;
        unsigned int e = p[0];
        o.scale = (e == 0) ? 0.f : __uint_as_float(e << 23) * 0.5f;
        const unsigned char* qs = p + 1 + (q & 1) * 8;
        unsigned int shift = (q >= 2) ? 4 : 0;
        // Blok 17B ganjil: load4 rawan misaligned, rakit manual per byte.
        unsigned int w0 = (unsigned int)qs[0] | ((unsigned int)qs[1] << 8) | ((unsigned int)qs[2] << 16) | ((unsigned int)qs[3] << 24);
        unsigned int w1 = (unsigned int)qs[4] | ((unsigned int)qs[5] << 8) | ((unsigned int)qs[6] << 16) | ((unsigned int)qs[7] << 24);
        unsigned int n0 = (w0 >> shift) & 0x0F0F0F0Fu;
        unsigned int n1 = (w1 >> shift) & 0x0F0F0F0Fu;
        int lo = 0, hi = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int a0 = (int)((n0 >> (8 * i)) & 0x0F);
            int a1 = (int)((n1 >> (8 * i)) & 0x0F);
            int m0 = a0 & 7, m1 = a1 & 7;
            int v0 = m0 <= 4 ? m0 : (m0 == 5 ? 6 : (m0 == 6 ? 8 : 12));
            int v1 = m1 <= 4 ? m1 : (m1 == 5 ? 6 : (m1 == 6 ? 8 : 12));
            if (a0 & 8) v0 = -v0;
            if (a1 & 8) v1 = -v1;
            lo |= (v0 & 0xFF) << (8 * i);
            hi |= (v1 & 0xFF) << (8 * i);
        }
        o.lo = lo;
        o.hi = hi;
    } else if (QT == QT_Q4K) {
        // Jalur cepat: header 16B selalu 16B-aligned (blok 144B), qs 8B-aligned.
        int c = g >> 3, q = g & 7;
        int hif = q >> 2;
        const uint4 h = ld16g(blk);
        float d = __half2float(__ushort_as_half((unsigned short)(h.x & 0xFFFFu)));
        float dmin = __half2float(__ushort_as_half((unsigned short)(h.x >> 16)));
        int j = 2 * c + hif;
        unsigned int sh = (unsigned int)(j & 3) * 8u;
        unsigned int A = (h.y >> sh) & 0xFFu;
        unsigned int B = (h.z >> sh) & 0xFFu;
        unsigned int Z = (h.w >> sh) & 0xFFu;
        int sc = (j < 4) ? (int)(A & 63u) : (int)((Z & 0x0Fu) | ((A >> 6) << 4));
        int mn = (j < 4) ? (int)(B & 63u) : (int)((Z >> 4) | ((B >> 6) << 4));
        const unsigned char* qs = blk + 16 + c * 32 + (q & 3) * 8;
        unsigned long long w8 = ld64g(qs);
        unsigned int shift = hif ? 4u : 0u;
        unsigned int n0 = (unsigned int)w8;
        unsigned int n1 = (unsigned int)(w8 >> 32);
        o.lo = (int)((n0 >> shift) & 0x0F0F0F0Fu);
        o.hi = (int)((n1 >> shift) & 0x0F0F0F0Fu);
        o.scale = d * (float)sc;
        o.offset = dmin * (float)mn;
    } else if (QT == QT_Q5K) {
        int c = g >> 3, q = g & 7;
        int hif = q >> 2;
        const uint4 h = ld16g(blk);
        float d = __half2float(__ushort_as_half((unsigned short)(h.x & 0xFFFFu)));
        float dmin = __half2float(__ushort_as_half((unsigned short)(h.x >> 16)));
        int j = 2 * c + hif;
        unsigned int sh = (unsigned int)(j & 3) * 8u;
        unsigned int A = (h.y >> sh) & 0xFFu;
        unsigned int B = (h.z >> sh) & 0xFFu;
        unsigned int Z = (h.w >> sh) & 0xFFu;
        int sc = (j < 4) ? (int)(A & 63u) : (int)((Z & 0x0Fu) | ((A >> 6) << 4));
        int mn = (j < 4) ? (int)(B & 63u) : (int)((Z >> 4) | ((B >> 6) << 4));
        unsigned int shift = hif ? 4u : 0u;
        const unsigned char* qs = blk + 48 + c * 32 + (q & 3) * 8;
        unsigned long long w8 = ld64g(qs);
        const unsigned char* qhp = blk + 16 + (q & 3) * 8;
        unsigned long long qh8 = ld64g(qhp);
        int k = 2 * c + hif;
        unsigned long long setv = ((qh8 >> k) & 0x0101010101010101ULL) * 16ULL;
        unsigned int n0 = (unsigned int)w8;
        unsigned int n1 = (unsigned int)(w8 >> 32);
        o.lo = (int)(((n0 >> shift) & 0x0F0F0F0Fu) + (unsigned int)setv);
        o.hi = (int)(((n1 >> shift) & 0x0F0F0F0Fu) + (unsigned int)(setv >> 32));
        o.scale = d * (float)sc;
        o.offset = dmin * (float)mn;
    } else if (QT == QT_Q2K) {
        int half = g >> 4;
        int local = (g & 15) * 8;
        int jblk = local >> 5;
        int s = local & 31;
        int l = s >> 4;
        int mstart = s & 15;
        unsigned char sc = blk[half * 8 + jblk * 2 + l];
        float d = f16_dev(blk + 80), dmin = f16_dev(blk + 82);
        o.scale = d * (float)(sc & 0x0F);
        o.offset = dmin * (float)(sc >> 4);
        int shift = 2 * jblk;
        const unsigned char* q = blk + 16 + half * 32 + l * 16 + mstart;
        o.lo = (int)((load4_dev(q) >> shift) & 0x03030303u);
        o.hi = (int)((load4_dev(q + 4) >> shift) & 0x03030303u);
    } else if (QT == QT_Q3K) {
        int half = g >> 4;
        int local = (g & 15) * 8;
        int jblk = local >> 5;
        int s = local & 31;
        int part = s >> 4;
        int mstart = s & 15;
        float d_all = f16_dev(blk + 108);
        const unsigned char* raw = blk + 96;
        unsigned int a0 = load4_dev(raw);
        unsigned int a1 = load4_dev(raw + 4);
        unsigned int tmp = load4_dev(raw + 8);
        const unsigned int KMASK1 = 0x03030303u, KMASK2 = 0x0F0F0F0Fu;
        unsigned int b0 = (a0 & KMASK2) | (((tmp >> 0) & KMASK1) << 4);
        unsigned int b1 = (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
        unsigned int b2 = ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
        unsigned int b3 = ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
        int is = half * 8 + jblk * 2 + part;
        unsigned int wsel = (is < 4) ? b0 : (is < 8) ? b1 : (is < 12) ? b2 : b3;
        int sc = (int)(signed char)((wsel >> ((is & 3) * 8)) & 0xFF);
        o.scale = d_all * (float)(sc - 32);
        const unsigned char* q = blk + 32 + half * 32 + part * 16 + mstart;
        const unsigned char* hm = blk + part * 16 + mstart;
        int shift = 2 * jblk;
        int k = half * 4 + jblk;
        unsigned int raw0 = load4_dev(q), raw1 = load4_dev(q + 4);
        unsigned int hm0 = load4_dev(hm), hm1 = load4_dev(hm + 4);
        unsigned int qb0 = (raw0 >> shift) & 0x03030303u;
        unsigned int qb1 = (raw1 >> shift) & 0x03030303u;
        unsigned int set0 = (hm0 >> k) & 0x01010101u;
        unsigned int set1 = (hm1 >> k) & 0x01010101u;
        o.lo = (int)(qb0 + (0x01010101u ^ set0) * 0xFCu);
        o.hi = (int)(qb1 + (0x01010101u ^ set1) * 0xFCu);
    } else if (QT == QT_IQ2S) {
        int ib = g >> 2, l = g & 3;
        float d = f16_dev(blk);
        unsigned char sc = blk[74 + ib];
        int nib = (l >> 1) == 0 ? (sc & 0x0F) : (sc >> 4);
        o.scale = d * (0.5f + (float)nib) * 0.25f;
        int idx = (int)blk[2 + 4 * ib + l] |
                  (int)((((unsigned int)blk[66 + ib] << (8 - 2 * l)) & 0x300u));
        unsigned long long gv = PASCAL_IQ2S_GRID[idx];
        unsigned int glo = (unsigned int)gv;
        unsigned int ghi = (unsigned int)(gv >> 32);
        unsigned int sg = blk[34 + 4 * ib + l];
        o.lo = (int)apply_sign4(glo, sg & 0xFu);
        o.hi = (int)apply_sign4(ghi, (sg >> 4) & 0xFu);
    } else if (QT == QT_IQ3S) {
        int p = g >> 3, qg = g & 7;
        int half = qg >> 2, l = qg & 3;
        float d = f16_dev(blk);
        unsigned char sc = blk[106 + p];
        o.scale = (half == 0) ? d * (1.0f + 2.0f * (float)(sc & 0x0F))
                              : d * (1.0f + 2.0f * (float)(sc >> 4));
        unsigned int qhb = blk[66 + p * 2 + half];
        const unsigned char* qs = blk + 2 + p * 16 + half * 8;
        int idx1 = (int)qs[2 * l] | (int)(((qhb << (8 - 2 * l)) & 0x100u));
        int idx2 = (int)qs[2 * l + 1] | (int)(((qhb << (7 - 2 * l)) & 0x100u));
        unsigned int g1 = PASCAL_IQ3S_GRID[idx1];
        unsigned int g2 = PASCAL_IQ3S_GRID[idx2];
        unsigned int sg = blk[74 + p * 8 + half * 4 + l];
        o.lo = (int)apply_sign4(g1, sg & 0xFu);
        o.hi = (int)apply_sign4(g2, (sg >> 4) & 0xFu);
    } else if (QT == QT_IQ4XS) {
        int ib = g >> 2, q = g & 3;
        bool hi = (q >= 2);
        int sub = (q & 1) * 8;
        float d = f16_dev(blk);
        unsigned int sh = (unsigned int)blk[2] | ((unsigned int)blk[3] << 8);
        unsigned char sl = blk[4 + ib / 2];
        unsigned int ls = (unsigned int)((sl >> (4 * (ib % 2))) & 0x0F) |
                          (((sh >> (2 * ib)) & 3u) << 4);
        o.scale = d * (float)((int)ls - 32);
        const unsigned char* qs = blk + 8 + ib * 16 + sub;
        unsigned int shift = hi ? 4 : 0;
        unsigned int n0 = (load4_dev(qs) >> shift) & 0x0F0F0F0Fu;
        unsigned int n1 = (load4_dev(qs + 4) >> shift) & 0x0F0F0F0Fu;
        o.lo = (int)pack_kv4(n0);
        o.hi = (int)pack_kv4(n1);
    } else if (QT == QT_IQ2XXS) {
        int ib = g >> 2, l = g & 3;
        float d = f16_dev(blk);
        unsigned long long aux = load8_dev(blk + 2 + ib * 8);
        unsigned int aux_lo = (unsigned int)aux, aux_hi = (unsigned int)(aux >> 32);
        o.scale = d * (0.5f + (float)((aux_hi >> 28) & 15u)) * 0.25f;
        int idx = (int)((aux_lo >> (8 * l)) & 0xFFu);
        unsigned char sg = PASCAL_KSIGNS_IQ2XS[(aux_hi >> (7 * l)) & 127u];
        unsigned long long grid = PASCAL_IQ2XXS_GRID[idx];
        o.lo = (int)apply_sign4((unsigned int)grid, sg & 0xFu);
        o.hi = (int)apply_sign4((unsigned int)(grid >> 32), (sg >> 4) & 0xFu);
    } else if (QT == QT_IQ2XS) {
        int ib = g >> 2, l = g & 3;
        float d = f16_dev(blk);
        unsigned char sc = blk[66 + ib];
        o.scale = d * (0.5f + (float)(((l >> 1) == 0) ? (sc & 15u) : (sc >> 4))) * 0.25f;
        unsigned int v = (unsigned int)blk[2 + 8 * ib + 2 * l] |
                         ((unsigned int)blk[2 + 8 * ib + 2 * l + 1] << 8);
        unsigned char sg = PASCAL_KSIGNS_IQ2XS[v >> 9];
        unsigned long long grid = PASCAL_IQ2XS_GRID[v & 511u];
        o.lo = (int)apply_sign4((unsigned int)grid, sg & 0xFu);
        o.hi = (int)apply_sign4((unsigned int)(grid >> 32), (sg >> 4) & 0xFu);
    } else if (QT == QT_IQ3XXS) {
        int ib = g >> 2, l = g & 3;
        float d = f16_dev(blk);
        unsigned int aux = load4_dev(blk + 66 + 4 * ib);
        o.scale = d * (0.5f + (float)((aux >> 28) & 15u)) * 0.5f;
        unsigned char sg = PASCAL_KSIGNS_IQ2XS[(aux >> (7 * l)) & 127u];
        unsigned int g1 = PASCAL_IQ3XXS_GRID[blk[2 + 8 * ib + 2 * l]];
        unsigned int g2 = PASCAL_IQ3XXS_GRID[blk[2 + 8 * ib + 2 * l + 1]];
        o.lo = (int)apply_sign4(g1, sg & 0xFu);
        o.hi = (int)apply_sign4(g2, (sg >> 4) & 0xFu);
    } else if (QT == QT_IQ1M) {
        int ib = g >> 2, l = g & 3;
        const unsigned char* scb = blk + 48;
        unsigned int s0 = (unsigned int)scb[0] | ((unsigned int)scb[1] << 8);
        unsigned int s1 = (unsigned int)scb[2] | ((unsigned int)scb[3] << 8);
        unsigned int s2 = (unsigned int)scb[4] | ((unsigned int)scb[5] << 8);
        unsigned int s3 = (unsigned int)scb[6] | ((unsigned int)scb[7] << 8);
        unsigned short dbits = (unsigned short)((s0 >> 12) | ((s1 >> 8) & 0xF0u) |
                                                ((s2 >> 4) & 0xF00u) | (s3 & 0xF000u));
        float d = __half2float(__ushort_as_half(dbits));
        unsigned int sf = (ib == 0 || ib == 1) ? s0 : (ib == 2 || ib == 3) ? s1 :
                          (ib == 4 || ib == 5) ? s2 : s3;
        float dl = d * (2.0f * (float)((sf >> (6 * (ib & 1) + ((l < 2) ? 0 : 3))) & 7u) + 1.0f);
        const unsigned char* qs = blk + 4 * ib;
        const unsigned char* qh = blk + 32 + 2 * ib;
        int idx;
        bool neg;
        if (l == 0) { idx = (int)qs[0] | (((int)qh[0] << 8) & 0x700); neg = (qh[0] & 8) != 0; }
        else if (l == 1) { idx = (int)qs[1] | (((int)qh[0] << 4) & 0x700); neg = (qh[0] & 0x80) != 0; }
        else if (l == 2) { idx = (int)qs[2] | (((int)qh[1] << 8) & 0x700); neg = (qh[1] & 8) != 0; }
        else { idx = (int)qs[3] | (((int)qh[1] << 4) & 0x700); neg = (qh[1] & 0x80) != 0; }
        // nilai = (8*grid + ds) * (dl/8), ds = ±1 mewakili delta ±0.125
        int ds = neg ? -1 : 1;
        unsigned long long grid = PASCAL_IQ1S_GRID[idx];
        unsigned int lo = 0, hi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int gv = (int)(signed char)((grid >> (8 * j)) & 0xFFull);
            lo |= (unsigned int)((gv * 8 + ds) & 0xFF) << (8 * j);
            int gv2 = (int)(signed char)((grid >> (8 * (j + 4))) & 0xFFull);
            hi |= (unsigned int)((gv2 * 8 + ds) & 0xFF) << (8 * j);
        }
        o.lo = (int)lo;
        o.hi = (int)hi;
        o.scale = dl * 0.125f;
    }
    return o;
}

// ============================================================================
// Jalur decode terpipa (m_rows = 1) untuk QT_Q4K/QT_Q5K/QT_Q6K — tipe bobot
// attn (wq/wk/wv = Q4K, wo = Q6K). Tiga perbaikan latency-bound:
//   1. Konsolidasi load: head skala (d/dmin/scales) dibaca 2x load8, w8 8B
//      (alih-alih 5-6 muatan byte terpisah per blok).
//   2. Sharing nibble Q4K/Q5K (dan qh Q6K): pasangan lane (g, g^4) membaca
//      byte yang sama — hanya lane lo yang me-load, lane hi menerima lewat
//      __shfl_xor (setengah transaksi w).
//   3. Prefetch 2-tahap: load mentah blok b+1 diissu sebelum dp4a blok b
//      (menyembunyikan ~600ns latency memori).
// ============================================================================

static __device__ __forceinline__ float f16_of(unsigned long long v, int byteoff) {
    unsigned short bits = (unsigned short)((v >> (8 * byteoff)) & 0xFFFFu);
    return __half2float(__ushort_as_half(bits));
}

// skala K4 (sc, mn) dari head0 = load8(blk) (d,dmin,s0..3), head1 = load8(blk+8) (s4..s11)
static __device__ __forceinline__ void k4_scales(unsigned long long head0, unsigned long long head1,
                                                 int j, float d, float dmin,
                                                 float* dl, float* ml) {
    if (j < 4) {
        unsigned int qj = (unsigned int)((head0 >> (32 + 8 * j)) & 0xFFu);      // s[j]
        unsigned int qj4 = (unsigned int)((head1 >> (8 * j)) & 0xFFu);          // s[j+4]
        *dl = d * (float)(int)(qj & 63u);
        *ml = dmin * (float)(int)(qj4 & 63u);
    } else {
        unsigned int qa = (unsigned int)((head0 >> (32 + 8 * (j - 4))) & 0xFFu); // s[j-4]
        unsigned int qb = (unsigned int)((head1 >> (8 * (j - 4))) & 0xFFu);      // s[j]
        unsigned int qc = (unsigned int)((head1 >> (8 * j)) & 0xFFu);            // s[j+4]
        *dl = d * (float)(int)((qc & 0x0Fu) | ((qa >> 6) << 4));
        *ml = dmin * (float)(int)((qc >> 4) | ((qb >> 6) << 4));
    }
}

struct PipeRaw {
    unsigned long long a, b;   // stream 1 (head / ql)
    unsigned long long c, d;   // stream 2 (w8 / qh)
};

template <int QT>
static __device__ __forceinline__ void pipe_load(const unsigned char* blk, int g, PipeRaw* r) {
    if (QT == QT_Q3K) {
        // Q3K: a0..tmp & skala dibaca sekali per lane dlm 2 load8 (blasan 9 muatan 4B)
        const int half = g >> 4;
        const int local = (g & 15) * 8;
        const int part = (local & 31) >> 4;
        const int mstart = local & 15;
        r->a = load8_dev(blk + 32 + half * 32 + part * 16 + mstart);  // q raw0, raw1
        r->b = load8_dev(blk + part * 16 + mstart);                   // hm0, hm1
        r->c = load8_dev(blk + 96);                                   // a0, a1
        r->d = load8_dev(blk + 102);                                  // tmp (byte 2..5), d (byte 6..7)
    } else if (QT == QT_Q4K || QT == QT_Q5K) {
        const int c = g >> 3, q = g & 7, sub = (q & 3) * 8;
        const bool lo = (q < 4);              // pasangan (q, q^4) baca byte sama
        r->a = load8_dev(blk);                // d, dmin, s0..s3
        r->b = load8_dev(blk + 8);            // s4..s11
        if (QT == QT_Q4K) {
            r->c = lo ? load8_dev(blk + 16 + c * 32 + sub) : 0;  // qs 8B (dibagi)
            r->d = 0;
        } else {
            r->c = lo ? load8_dev(blk + 48 + c * 32 + sub) : 0;  // qs 8B (dibagi)
            r->d = lo ? load8_dev(blk + 16 + sub) : 0;           // qh 8B (dibagi)
        }
    } else { // QT_Q6K
        const int half = g >> 4, w = g & 15, r2 = w >> 2, lstart = (w & 3) * 8;
        const unsigned char* ql = blk + half * 64 + (r2 & 1) * 32 + lstart;
        const unsigned char* qh = blk + 128 + half * 32 + lstart;
        r->a = load8_dev(ql);                 // ql 8B (tidak bisa dibagi: r2 beda byte)
        r->b = 0;
        const bool lo = ((w >> 2) & 1) == 0;  // pasangan (w, w^4) baca qh sama; yang me-load hanya bit2=0
        r->c = lo ? load8_dev(qh) : 0;        // qh 8B (dibagi)
        r->d = 0;
    }
}

template <int QT>
static __device__ __forceinline__ DqGroup pipe_decode(const PipeRaw& r, int g) {
    DqGroup o;
    o.offset = 0.f;
    if (QT == QT_Q3K) {
        const int half = g >> 4;
        const int local = (g & 15) * 8;
        const int jblk = local >> 5;
        const int s = local & 31;
        const int part = s >> 4;
        const float d_all = f16_of(r.d, 6);
        const unsigned int a0 = (unsigned int)(r.c & 0xFFFFFFFFu);
        const unsigned int a1 = (unsigned int)(r.c >> 32);
        const unsigned int tmp = (unsigned int)(r.d >> 16);
        const unsigned int KMASK1 = 0x03030303u, KMASK2 = 0x0F0F0F0Fu;
        const unsigned int b0 = (a0 & KMASK2) | (((tmp >> 0) & KMASK1) << 4);
        const unsigned int b1 = (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
        const unsigned int b2 = ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
        const unsigned int b3 = ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
        const int is = half * 8 + jblk * 2 + part;
        const unsigned int wsel = (is < 4) ? b0 : (is < 8) ? b1 : (is < 12) ? b2 : b3;
        const int sc = (int)(signed char)((wsel >> ((is & 3) * 8)) & 0xFF);
        o.scale = d_all * (float)(sc - 32);
        const unsigned int raw0 = (unsigned int)(r.a & 0xFFFFFFFFu);
        const unsigned int raw1 = (unsigned int)(r.a >> 32);
        const int shift = 2 * jblk;
        const int k = half * 4 + jblk;
        const unsigned int hm0 = (unsigned int)(r.b & 0xFFFFFFFFu);
        const unsigned int hm1 = (unsigned int)(r.b >> 32);
        const unsigned int qb0 = (raw0 >> shift) & 0x03030303u;
        const unsigned int qb1 = (raw1 >> shift) & 0x03030303u;
        const unsigned int set0 = (hm0 >> k) & 0x01010101u;
        const unsigned int set1 = (hm1 >> k) & 0x01010101u;
        o.lo = (int)(qb0 + (0x01010101u ^ set0) * 0xFCu);
        o.hi = (int)(qb1 + (0x01010101u ^ set1) * 0xFCu);
    } else if (QT == QT_Q4K || QT == QT_Q5K) {
        const int c = g >> 3, q = g & 7;
        const bool hi = (q >= 4), lo = (q < 4);
        const int shift = hi ? 4 : 0;
        const int k = 2 * c + (hi ? 1 : 0);
        const float d = f16_of(r.a, 0), dmin = f16_of(r.a, 2);
        k4_scales(r.a, r.b, k, d, dmin, &o.scale, &o.offset);
        // w8 & qh dari lane partner bila lane hi. Shuffle WAJIB tanpa syarat:
        // di dalam ternary ia terpredikasi sebagian lane -> UB dgn mask penuh.
        unsigned long long w8 = __shfl_xor_sync(0xffffffffu, r.c, 4);
        if (lo) w8 = r.c;
        unsigned long long qh8 = 0;
        if (QT == QT_Q5K) {
            qh8 = __shfl_xor_sync(0xffffffffu, r.d, 4);
            if (lo) qh8 = r.d;
        }
        unsigned int n0 = (unsigned int)(w8 & 0xFFFFFFFFu);
        unsigned int n1 = (unsigned int)(w8 >> 32);
        if (QT == QT_Q4K) {
            o.lo = (int)((n0 >> shift) & 0x0F0F0F0Fu);
            o.hi = (int)((n1 >> shift) & 0x0F0F0F0Fu);
        } else {
            unsigned int qh0 = (unsigned int)(qh8 & 0xFFFFFFFFu);
            unsigned int qh1 = (unsigned int)(qh8 >> 32);
            unsigned int set0 = ((qh0 >> k) & 0x01010101u) * 16u;
            unsigned int set1 = ((qh1 >> k) & 0x01010101u) * 16u;
            o.lo = (int)(((n0 >> shift) & 0x0F0F0F0Fu) + set0);
            o.hi = (int)(((n1 >> shift) & 0x0F0F0F0Fu) + set1);
        }
    } else { // QT_Q6K
        const int half = g >> 4, w = g & 15, r2 = w >> 2;
        const bool lo = ((w >> 2) & 1) == 0;
        unsigned long long qh8 = __shfl_xor_sync(0xffffffffu, r.c, 4);
        if (lo) qh8 = r.c;
        unsigned int ql0 = (unsigned int)(r.a & 0xFFFFFFFFu);
        unsigned int ql1 = (unsigned int)(r.a >> 32);
        unsigned int qh0 = (unsigned int)(qh8 & 0xFFFFFFFFu);
        unsigned int qh1 = (unsigned int)(qh8 >> 32);
        o.lo = q6_conv4(ql0, qh0, r2);
        o.hi = q6_conv4(ql1, qh1, r2);
        // skala diisi pemanggil (butuh sc byte di blk+192, tak ikut prefetch)
        o.scale = 0.f;
    }
    return o;
}

template <int QT, int RPP>
__global__ void matvec_q8_pipe_kernel(const unsigned long long* __restrict__ w_table,
                                      unsigned long long w_single,
                                      const unsigned long long* __restrict__ x_table,
                                      unsigned long long x_single, float* __restrict__ y,
                                      int m_rows, int n_out, int k_dim) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int row0 = (blockIdx.x * warps + warp) * RPP;
    if (row0 >= n_out) return;
    const int slice = blockIdx.y;
    const unsigned long long wbase = w_table ? w_table[slice] : w_single;
    const unsigned long long xbase = x_table ? x_table[slice] : x_single;
    const int nblk = k_dim >> 8;
    const int kb32 = k_dim >> 5;
    const int g = lane;
    const int bb = quant_block_bytes(QT);

    int rows[RPP];
    bool valid[RPP];
    const unsigned char* wrp[RPP];
#pragma unroll
    for (int rr = 0; rr < RPP; ++rr) {
        rows[rr] = row0 + rr;
        valid[rr] = rows[rr] < n_out;
        wrp[rr] = valid[rr] ? reinterpret_cast<const unsigned char*>(wbase) +
                                  (size_t)rows[rr] * row_bytes_quant(QT, k_dim)
                            : nullptr;
    }

    float acc[RPP];
#pragma unroll
    for (int rr = 0; rr < RPP; ++rr) acc[rr] = 0.f;

    // ---- prolog: prefetch blok 0 ----
    PipeRaw cur[RPP];
#pragma unroll
    for (int rr = 0; rr < RPP; ++rr) if (valid[rr]) pipe_load<QT>(wrp[rr], g, &cur[rr]);

    for (int b = 0; b < nblk; ++b) {
        // ---- prefetch blok b+1 (sebelum komputasi blok b) ----
        PipeRaw nxt[RPP];
        if (b + 1 < nblk) {
#pragma unroll
            for (int rr = 0; rr < RPP; ++rr)
                if (valid[rr]) pipe_load<QT>(wrp[rr] + (size_t)(b + 1) * bb, g, &nxt[rr]);
        }
        // ---- x (Q8_1) untuk blok b (sama utk semua rr) ----
        const int xb32 = b * 8 + (g >> 2);
        const int qoff = 8 + (g & 3) * 8;
        const unsigned char* xrow = reinterpret_cast<const unsigned char*>(xbase);
        const unsigned char* xblk = xrow + (size_t)xb32 * 40;
        float xd = *reinterpret_cast<const float*>(xblk);
        uint2 xq = *reinterpret_cast<const uint2*>(xblk + qoff);
        int sx = __dp4a((int)xq.x, 0x01010101, 0);
        sx = __dp4a((int)xq.y, 0x01010101, sx);
        const float xs = (float)sx;

#pragma unroll
        for (int rr = 0; rr < RPP; ++rr) {
            DqGroup o;
            if (QT == QT_Q6K) {
                if (valid[rr]) {
                    // skala = d(blk+208) * sc byte (blk+192+half*8+is+2r), dibawa via cur.b
                    const unsigned char* blk = wrp[rr] + (size_t)b * bb;
                    const int half = g >> 4, w = g & 15, r2 = w >> 2;
                    const int is = ((w & 3) * 8) >> 4;
                    const signed char* sc = reinterpret_cast<const signed char*>(blk + 192 + half * 8);
                    cur[rr].b = (unsigned long long)__float_as_uint(f16_dev(blk + 208));
                    o = pipe_decode<QT>(cur[rr], g);
                    o.scale = __uint_as_float((unsigned int)cur[rr].b) * (float)sc[is + 2 * r2];
                } else {
                    o = pipe_decode<QT>(cur[rr], g);
                }
            } else {
                o = pipe_decode<QT>(cur[rr], g);
            }
            if (!valid[rr]) continue;
            int d = __dp4a(o.lo, (int)xq.x, 0);
            d = __dp4a(o.hi, (int)xq.y, d);
            float c = o.scale * xd * (float)d;
            if (QT == QT_Q4K || QT == QT_Q5K || QT == QT_Q2K) c -= o.offset * xd * xs;
            acc[rr] += c;
        }
        if (b + 1 < nblk) {
#pragma unroll
            for (int rr = 0; rr < RPP; ++rr) cur[rr] = nxt[rr];
        }
    }

#pragma unroll
    for (int rr = 0; rr < RPP; ++rr) {
        if (!valid[rr]) continue;
        float v = acc[rr];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) y[(size_t)slice * (size_t)n_out + rows[rr]] = v;
    }
}


// ---- Q3K decode cepat: skala 6-bit & sub4 tanpa rekonstruksi 4 kanal ----
static __device__ __forceinline__ void load8_any4(const unsigned char* p, unsigned int& lo, unsigned int& hi) {
    if ((((unsigned long long)p) & 2ULL) == 0ULL) {
        lo = __ldg(reinterpret_cast<const unsigned int*>(p));
        hi = __ldg(reinterpret_cast<const unsigned int*>(p + 4));
    } else {
        const unsigned int* q = reinterpret_cast<const unsigned int*>(p - 2);
        unsigned int w0 = __ldg(q), w1 = __ldg(q + 1), w2 = __ldg(q + 2);
        lo = (w0 >> 16) | (w1 << 16);
        hi = (w1 >> 16) | (w2 << 16);
    }
}

static __device__ __forceinline__ float f16_at_dev(const unsigned char* p) {
    unsigned short bits = __ldg(reinterpret_cast<const unsigned short*>(p));
    return __half2float(__ushort_as_half(bits));
}

template <int QT, int MAXM, int RPP>
__global__ void matvec_quant_q8_kernel(const unsigned long long* __restrict__ w_table,
                                       unsigned long long w_single,
                                       const unsigned long long* __restrict__ x_table,
                                       unsigned long long x_single, float* __restrict__ y,
                                       int m_rows, int n_out, int k_dim) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int row0 = (blockIdx.x * warps + warp) * RPP;
    if (row0 >= n_out) return;
    const int slice = blockIdx.y;
    const unsigned long long wbase = w_table ? w_table[slice] : w_single;
    const unsigned long long xbase = x_table ? x_table[slice] : x_single;
    const int nblk = k_dim >> 8;
    const int kb32 = k_dim >> 5;
    const int g = lane;

    int rows[RPP];
    bool valid[RPP];
    const unsigned char* wrp[RPP];
#pragma unroll
    for (int rr = 0; rr < RPP; ++rr) {
        rows[rr] = row0 + rr;
        valid[rr] = rows[rr] < n_out;
        int use = valid[rr] ? rows[rr] : (n_out - 1);
        wrp[rr] = reinterpret_cast<const unsigned char*>(wbase) +
                  (size_t)use * row_bytes_quant(QT, k_dim);
    }

    float acc[MAXM][RPP];
#pragma unroll
    for (int m = 0; m < MAXM; ++m)
#pragma unroll
        for (int rr = 0; rr < RPP; ++rr) acc[m][rr] = 0.f;

    for (int b = 0; b < nblk; ++b) {
        DqGroup wg[RPP];
#pragma unroll
        for (int rr = 0; rr < RPP; ++rr) {
            wg[rr] = decode_q8_group<QT>(wrp[rr] + (size_t)b * quant_block_bytes(QT), g);
        }
        const int xb32 = b * 8 + (g >> 2);
        const int qoff = 8 + (g & 3) * 8;
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m >= m_rows) break;
            const size_t mi = (size_t)m;
            const unsigned char* xrow =
                reinterpret_cast<const unsigned char*>(xbase) + mi * (size_t)kb32 * 40;
            const unsigned char* xblk = xrow + (size_t)xb32 * 40;
            float xd = __ldg(reinterpret_cast<const float*>(xblk));
            uint2 xq = ld8g(xblk + qoff);
            int sx = 0;
            float xdsx = 0.f;
            if (QT == QT_Q4K || QT == QT_Q5K || QT == QT_Q2K) {
                sx = __dp4a((int)xq.x, 0x01010101, 0);
                sx = __dp4a((int)xq.y, 0x01010101, sx);
                xdsx = xd * (float)sx;
            }
#pragma unroll
            for (int rr = 0; rr < RPP; ++rr) {
                int d = __dp4a(wg[rr].lo, (int)xq.x, 0);
                d = __dp4a(wg[rr].hi, (int)xq.y, d);
                float c = wg[rr].scale * xd * (float)d;
                if (QT == QT_Q4K || QT == QT_Q5K || QT == QT_Q2K) {
                    c -= wg[rr].offset * xdsx;
                }
                acc[m][rr] += c;
            }
        }
    }

    // Tail superblok parsial (<256 elemen; entry hanya mengizinkan
    // k%256!=0 untuk QT_Q4_0/QT_Q8_0): blok-32 terakhir dengan mask
    // per-lane (sub < tail_blk), lane lain tidak menyentuh memori bobot.
    if (QT == QT_Q4_0 || QT == QT_Q5_0 || QT == QT_MXFP4 || QT == QT_Q8_0) {
        const int tail_blk = (k_dim >> 5) & 7;
        if (tail_blk > 0 && (g >> 2) < tail_blk) {
            DqGroup wg[RPP];
#pragma unroll
            for (int rr = 0; rr < RPP; ++rr) {
                wg[rr] = decode_q8_group<QT>(wrp[rr] + (size_t)nblk * quant_block_bytes(QT), g);
            }
            const int xb32 = nblk * 8 + (g >> 2);
            const int qoff = 8 + (g & 3) * 8;
#pragma unroll
            for (int m = 0; m < MAXM; ++m) {
                if (m >= m_rows) break;
                const size_t mi = (size_t)m;
                const unsigned char* xrow =
                    reinterpret_cast<const unsigned char*>(xbase) + mi * (size_t)kb32 * 40;
                const unsigned char* xblk = xrow + (size_t)xb32 * 40;
                float xd = __ldg(reinterpret_cast<const float*>(xblk));
                uint2 xq = ld8g(xblk + qoff);
#pragma unroll
                for (int rr = 0; rr < RPP; ++rr) {
                    int d = __dp4a(wg[rr].lo, (int)xq.x, 0);
                    d = __dp4a(wg[rr].hi, (int)xq.y, d);
                    acc[m][rr] += wg[rr].scale * xd * (float)d;
                }
            }
        }
    }

#pragma unroll
    for (int rr = 0; rr < RPP; ++rr) {
        if (!valid[rr]) continue;
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m >= m_rows) break;
            float v = acc[m][rr];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) {
                const size_t yi = ((size_t)slice * m_rows + m) * (size_t)n_out + rows[rr];
                y[yi] = v;
            }
        }
    }
}


template <int RPP>
__global__ void matvec_q8_q3k_kernel(const unsigned long long* __restrict__ w_table,
                                     unsigned long long w_single,
                                     const unsigned long long* __restrict__ x_table,
                                     unsigned long long x_single, float* __restrict__ y,
                                     int n_out, int k_dim) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int row0 = (blockIdx.x * warps + warp) * RPP;
    if (row0 >= n_out) return;
    const int slice = blockIdx.y;
    const unsigned long long wbase = w_table ? w_table[slice] : w_single;
    const unsigned long long xbase = x_table ? x_table[slice] : x_single;
    const int nblk = k_dim >> 8;
    const int row_bytes = nblk * 110;
    const int xb32_base = lane >> 2;
    const unsigned char* xrow = reinterpret_cast<const unsigned char*>(xbase);

    const int q_off = 32 + (lane & 3) * 8 + (lane >> 4) * 32;
    const int hm_off = (lane & 3) * 8;
    const int qshift = 2 * ((lane & 15) >> 2);
    const int kbit = lane >> 2;
    const int is = lane >> 1;
    const int sc_bshift = (is & 3) * 8;
    const int sc_asel = (is >> 2) & 1;
    const int sc_nshift = (is >> 3) * 4;
    const int sc_tshift = (is >> 2) * 2;

    int rows[RPP];
    bool valid[RPP];
    const unsigned char* wrp[RPP];
#pragma unroll
    for (int rr = 0; rr < RPP; ++rr) {
        rows[rr] = row0 + rr;
        valid[rr] = rows[rr] < n_out;
        int use = valid[rr] ? rows[rr] : (n_out - 1);
        wrp[rr] = reinterpret_cast<const unsigned char*>(wbase) + (size_t)use * (size_t)row_bytes;
    }

    float acc[RPP];
#pragma unroll
    for (int rr = 0; rr < RPP; ++rr) acc[rr] = 0.f;

    for (int b = 0; b < nblk; ++b) {
        const unsigned char* xblk = xrow + (size_t)(b * 8 + xb32_base) * 40;
        const float xd = __ldg(reinterpret_cast<const float*>(xblk));
        const uint2 xq = ld8g(xblk + 8 + (lane & 3) * 8);
        const int xlo = (int)xq.x, xhi = (int)xq.y;
#pragma unroll
        for (int rr = 0; rr < RPP; ++rr) {
            const unsigned char* blk = wrp[rr] + (size_t)b * 110;
            unsigned int qlo, qhi, hmlo, hmhi, alo, ahi, tmp;
            if ((((unsigned long long)blk) & 2ULL) == 0ULL) {
                qlo = __ldg(reinterpret_cast<const unsigned int*>(blk + q_off));
                qhi = __ldg(reinterpret_cast<const unsigned int*>(blk + q_off + 4));
                hmlo = __ldg(reinterpret_cast<const unsigned int*>(blk + hm_off));
                hmhi = __ldg(reinterpret_cast<const unsigned int*>(blk + hm_off + 4));
                alo = __ldg(reinterpret_cast<const unsigned int*>(blk + 96));
                ahi = __ldg(reinterpret_cast<const unsigned int*>(blk + 100));
                tmp = __ldg(reinterpret_cast<const unsigned int*>(blk + 104));
            } else {
                const unsigned int* qp = reinterpret_cast<const unsigned int*>(blk + q_off - 2);
                unsigned int w0 = __ldg(qp), w1 = __ldg(qp + 1), w2 = __ldg(qp + 2);
                qlo = (w0 >> 16) | (w1 << 16); qhi = (w1 >> 16) | (w2 << 16);
                const unsigned int* hp = reinterpret_cast<const unsigned int*>(blk + hm_off - 2);
                w0 = __ldg(hp); w1 = __ldg(hp + 1); w2 = __ldg(hp + 2);
                hmlo = (w0 >> 16) | (w1 << 16); hmhi = (w1 >> 16) | (w2 << 16);
                const unsigned int* ap = reinterpret_cast<const unsigned int*>(blk + 94);
                w0 = __ldg(ap); w1 = __ldg(ap + 1); w2 = __ldg(ap + 2);
                alo = (w0 >> 16) | (w1 << 16); ahi = (w1 >> 16) | (w2 << 16);
                unsigned int tw = __ldg(reinterpret_cast<const unsigned int*>(blk + 102));
                unsigned int th = __ldg(reinterpret_cast<const unsigned short*>(blk + 106));
                tmp = (tw >> 16) | (th << 16);
            }
            const float dall = f16_at_dev(blk + 108);
            const unsigned int aw = sc_asel ? ahi : alo;
            const unsigned int sbyte = (aw >> sc_bshift) & 0xFFu;
            const unsigned int low4 = (sbyte >> sc_nshift) & 0x0Fu;
            const unsigned int tbyte = (tmp >> sc_bshift) & 0xFFu;
            const unsigned int sc6 = low4 | (((tbyte >> sc_tshift) & 3u) << 4);
            const float scale = dall * (float)((int)sc6 - 32);
            const unsigned int qb0 = (qlo >> qshift) & 0x03030303u;
            const unsigned int qb1 = (qhi >> qshift) & 0x03030303u;
            const unsigned int neg0 = ((~hmlo) >> kbit) & 0x01010101u;
            const unsigned int neg1 = ((~hmhi) >> kbit) & 0x01010101u;
            int d = __dp4a((int)__vsubss4(qb0, neg0 << 2), xlo, 0);
            d = __dp4a((int)__vsubss4(qb1, neg1 << 2), xhi, d);
            acc[rr] += scale * xd * (float)d;
        }
    }

#pragma unroll
    for (int rr = 0; rr < RPP; ++rr) {
        if (!valid[rr]) continue;
        float v = acc[rr];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) y[(size_t)slice * (size_t)n_out + rows[rr]] = v;
    }
}



// ============================================================================
// Jalur "lane-strided" utk IQ3_S (pola mmvq_slots_iq3_kernel atomic-engine):
// satu warp = R baris output; tiap lane memproses satu "call" = chunk 32
// elemen penuh (8 lookup grid + 8 dp4a). Aktivasi Q8_1 di-STAGE ke shared
// memory per blok (koalesen; tanpa ini x-load divergen 32 sektor/instruksi).
// Blok IQ3_S = 110 B/256 elemen; blok aktivasi Q8_1 kita = 40 B
// (d f32 +0, s f32 +4, qs[32] i8 +8).
// Env: PASCAL_LANE_IQ3S=1 (default off saat eksperimen),
//      PASCAL_LANE_STAGE=1 -> tabel grid juga di shared memory (2 KiB/blok).
// ============================================================================
static __device__ __forceinline__ unsigned int ls_sign_ones(unsigned int nibble) {
    return (nibble * 0x00204081u) & 0x01010101u;
}
static __device__ __forceinline__ int ls_signed_grid(unsigned int g, unsigned int ones) {
    return (int)((g ^ (ones * 0xFFu)) + ones);
}

template <int MAXM, bool STAGE_GRID>
__global__ void matvec_iq3s_lane_kernel(const unsigned long long* __restrict__ w_table,
                                        unsigned long long w_single,
                                        const unsigned long long* __restrict__ x_table,
                                        unsigned long long x_single, float* __restrict__ y,
                                        int m_rows, int n_out, int k_dim, int nc_shift) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int nblk = k_dim >> 8;
    const int ncalls = nblk << 3;
    const int kb32 = k_dim >> 5;
    const int xrow_bytes = kb32 * 40;
    const int xbytes = xrow_bytes * m_rows;
    const int slice = blockIdx.y;
    const unsigned long long wbase = w_table ? w_table[slice] : w_single;
    const unsigned long long xbase = x_table ? x_table[slice] : x_single;
    const unsigned char* xgp = reinterpret_cast<const unsigned char*>(xbase);

    // ---- staging x (Q8_1) koalesen ke shared ----
    {
        const uint32_t* sxs = reinterpret_cast<const uint32_t*>(xgp);
        uint32_t* sxw = reinterpret_cast<uint32_t*>(smem);
        const int nwords = xbytes >> 2;
        for (int i = threadIdx.x; i < nwords; i += blockDim.x) sxw[i] = sxs[i];
    }
    const uint32_t* grid = PASCAL_IQ3S_GRID;
    if (STAGE_GRID) {
        uint32_t* sg = reinterpret_cast<uint32_t*>(smem + ((xbytes + 15) & ~15));
        for (int i = threadIdx.x; i < 512; i += blockDim.x) sg[i] = PASCAL_IQ3S_GRID[i];
        grid = sg;
    }
    __syncthreads();

    const bool grp = (nc_shift >= 0);
    const int R = grp ? (32 >> nc_shift) : 1;
    const int rowbase = (blockIdx.x * warps + warp) * R;
    const int r_sub = grp ? (lane >> nc_shift) : 0;
    const int row_raw = rowbase + r_sub;
    const bool row_valid = row_raw < n_out;
    const int row = row_valid ? row_raw : (n_out - 1);
    const unsigned char* wrow =
        reinterpret_cast<const unsigned char*>(wbase) + (size_t)row * (size_t)nblk * 110;
    const unsigned char* xs = smem;

    float acc[MAXM];
#pragma unroll
    for (int m = 0; m < MAXM; ++m) acc[m] = 0.f;

    const int k0 = grp ? (lane & ((1 << nc_shift) - 1)) : lane;
    const int kend = grp ? (k0 + 1) : ncalls;
    const int kstep = grp ? 1 : 32;
    for (int k = k0; k < kend; k += kstep) {
        const int b = k >> 3;
        const int c = k & 7;
        const unsigned char* blk = wrow + (size_t)b * 110;
        const unsigned char* qp = blk + 2 + 8 * c;
        const unsigned short qa0 = __ldg(reinterpret_cast<const unsigned short*>(qp));
        const unsigned short qa1 = __ldg(reinterpret_cast<const unsigned short*>(qp + 2));
        const unsigned short qa2 = __ldg(reinterpret_cast<const unsigned short*>(qp + 4));
        const unsigned short qa3 = __ldg(reinterpret_cast<const unsigned short*>(qp + 6));
        const unsigned int qw0 = (unsigned int)qa0 | ((unsigned int)qa1 << 16);
        const unsigned int qw1 = (unsigned int)qa2 | ((unsigned int)qa3 << 16);
        const int qh = blk[66 + c];
        const unsigned char* sp = blk + 74 + 4 * c;
        const unsigned short sa0 = __ldg(reinterpret_cast<const unsigned short*>(sp));
        const unsigned short sa1 = __ldg(reinterpret_cast<const unsigned short*>(sp + 2));
        const unsigned int sgb = (unsigned int)sa0 | ((unsigned int)sa1 << 16);
        const unsigned char scb = blk[106 + (c >> 1)];
        const int scv = (c & 1) ? (scb >> 4) : (scb & 0x0F);
        const float d = f16_dev(blk);
        const float scale = d * (1.0f + 2.0f * (float)scv);

        // x chunk di shared: indeks kb32 = b*8 + c (= k!)
        const int xchunk_off = (b * 8 + c) * 40;
        float fd[MAXM];
        const unsigned char* xbm[MAXM];
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m >= m_rows) break;
            xbm[m] = xs + m * xrow_bytes + xchunk_off;
            fd[m] = *reinterpret_cast<const float*>(xbm[m]);
        }
        int sumi[MAXM];
#pragma unroll
        for (int m = 0; m < MAXM; ++m) sumi[m] = 0;

#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int l0 = 2 * l;
            const unsigned int qw = (l < 2) ? qw0 : qw1;
            const unsigned int sh = (l & 1) ? 16u : 0u;
            const unsigned int qb0 = (qw >> sh) & 0xFFu;
            const unsigned int qb1 = (qw >> (sh + 8)) & 0xFFu;
            const int idx1 = (int)qb0 | ((qh << (8 - l0)) & 0x100);
            const int idx2 = (int)qb1 | ((qh << (7 - l0)) & 0x100);
            const unsigned int sv = (sgb >> (8 * l)) & 0xFFu;
            const int gl = ls_signed_grid(grid[idx1], ls_sign_ones(sv & 0x0Fu));
            const int gh = ls_signed_grid(grid[idx2], ls_sign_ones((sv >> 4) & 0x0Fu));
#pragma unroll
            for (int m = 0; m < MAXM; ++m) {
                if (m >= m_rows) break;
                const uint2 xq = *reinterpret_cast<const uint2*>(xbm[m] + 8 + 8 * l);
                int dd = __dp4a(gl, (int)xq.x, 0);
                dd = __dp4a(gh, (int)xq.y, dd);
                sumi[m] += dd;
            }
        }
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m >= m_rows) break;
            acc[m] = __fadd_rn(acc[m], __fmul_rn(__fmul_rn(scale, fd[m]), (float)sumi[m]));
        }
    }

    if (grp) {
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m >= m_rows) break;
            float v = acc[m];
            for (int off = 1 << (nc_shift - 1); off > 0; off >>= 1)
                v += __shfl_xor_sync(0xffffffffu, v, off);
            acc[m] = v;
        }
        if (row_valid && (lane & ((1 << nc_shift) - 1)) == 0) {
#pragma unroll
            for (int m = 0; m < MAXM; ++m)
                if (m < m_rows) y[((size_t)slice * m_rows + m) * n_out + row_raw] = acc[m];
        }
    } else {
        if (!row_valid) return;
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m >= m_rows) break;
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) y[((size_t)slice * m_rows + m) * n_out + row_raw] = v;
        }
    }
}

template <int MAXM>
static void launch_iq3s_lane_impl(const uint64_t* w_table, uint64_t w_single,
                                  const uint64_t* x_table, uint64_t x_single, float* y,
                                  int m_rows, int n_out, int k_dim, int n_slices, int warps,
                                  bool stage_grid, cudaStream_t stream) {
    const int ncalls = (k_dim >> 8) << 3;
    const bool pow2_small = ncalls < 32 && (ncalls & (ncalls - 1)) == 0;
    const int nc_shift = pow2_small ? (31 - __builtin_clz(ncalls)) : -1;
    const int R = pow2_small ? (32 / ncalls) : 1;
    dim3 grid((unsigned)((n_out + warps * R - 1) / (warps * R)), (unsigned)n_slices);
    const int threads = warps * 32;
    const int xbytes = (k_dim >> 5) * 40 * m_rows;
    const int smem = ((xbytes + 15) & ~15) + (stage_grid ? 2048 : 0);
    if (stage_grid)
        matvec_iq3s_lane_kernel<MAXM, true><<<grid, threads, smem, stream>>>(
            (const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table,
            x_single, y, m_rows, n_out, k_dim, nc_shift);
    else
        matvec_iq3s_lane_kernel<MAXM, false><<<grid, threads, smem, stream>>>(
            (const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table,
            x_single, y, m_rows, n_out, k_dim, nc_shift);
}


// ============================================================================
// Jalur lane-strided utk tipe IQ lain (IQ2S/IQ2XS/IQ2XXS/IQ3XXS/IQ4XS):
// kerangka sama dgn IQ3S (chunk 32 elemen per lane, x di-stage shared,
// opsional grid di shared). Decode chunk dipilih kompilasi via QT.
// ============================================================================
static __host__ __device__ int iq_lane_grid_bytes(int qt) {
    switch (qt) {
        case QT_IQ2S: return 8192;
        case QT_IQ2XS: return 4096;
        case QT_IQ2XXS: return 2048;
        case QT_IQ3XXS: return 1024;
        default: return 0;
    }
}

template <int QT, int MAXM, bool STAGE_GRID>
__global__ void matvec_iq_lane_kernel(const unsigned long long* __restrict__ w_table,
                                      unsigned long long w_single,
                                      const unsigned long long* __restrict__ x_table,
                                      unsigned long long x_single, float* __restrict__ y,
                                      int m_rows, int n_out, int k_dim, int nc_shift) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int nblk = k_dim >> 8;
    const int ncalls = nblk << 3;
    const int kb32 = k_dim >> 5;
    const int xrow_bytes = kb32 * 40;
    const int xbytes = xrow_bytes * m_rows;
    const int slice = blockIdx.y;
    const unsigned long long wbase = w_table ? w_table[slice] : w_single;
    const unsigned long long xbase = x_table ? x_table[slice] : x_single;
    const unsigned char* xgp = reinterpret_cast<const unsigned char*>(xbase);
    {
        const uint32_t* sxs = reinterpret_cast<const uint32_t*>(xgp);
        uint32_t* sxw = reinterpret_cast<uint32_t*>(smem);
        const int nwords = xbytes >> 2;
        for (int i = threadIdx.x; i < nwords; i += blockDim.x) sxw[i] = sxs[i];
    }
    unsigned char* sgb = smem + ((xbytes + 15) & ~15);
    if (STAGE_GRID) {
        if (QT == QT_IQ2S) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(PASCAL_IQ2S_GRID);
            uint32_t* dst = reinterpret_cast<uint32_t*>(sgb);
            for (int i = threadIdx.x; i < 2048; i += blockDim.x) dst[i] = src[i];
        } else if (QT == QT_IQ2XS) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(PASCAL_IQ2XS_GRID);
            uint32_t* dst = reinterpret_cast<uint32_t*>(sgb);
            for (int i = threadIdx.x; i < 1024; i += blockDim.x) dst[i] = src[i];
        } else if (QT == QT_IQ2XXS) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(PASCAL_IQ2XXS_GRID);
            uint32_t* dst = reinterpret_cast<uint32_t*>(sgb);
            for (int i = threadIdx.x; i < 512; i += blockDim.x) dst[i] = src[i];
        } else if (QT == QT_IQ3XXS) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(PASCAL_IQ3XXS_GRID);
            uint32_t* dst = reinterpret_cast<uint32_t*>(sgb);
            for (int i = threadIdx.x; i < 256; i += blockDim.x) dst[i] = src[i];
        }
    }
    __syncthreads();
    const bool grp = (nc_shift >= 0);
    const int R = grp ? (32 >> nc_shift) : 1;
    const int rowbase = (blockIdx.x * warps + warp) * R;
    const int r_sub = grp ? (lane >> nc_shift) : 0;
    const int row_raw = rowbase + r_sub;
    const bool row_valid = row_raw < n_out;
    const int row = row_valid ? row_raw : (n_out - 1);
    const unsigned char* wrow =
        reinterpret_cast<const unsigned char*>(wbase) +
        (size_t)row * (size_t)nblk * (size_t)quant_block_bytes(QT);
    const unsigned char* xs = smem;

    float acc[MAXM];
#pragma unroll
    for (int m = 0; m < MAXM; ++m) acc[m] = 0.f;

    const int k0 = grp ? (lane & ((1 << nc_shift) - 1)) : lane;
    const int kend = grp ? (k0 + 1) : ncalls;
    const int kstep = grp ? 1 : 32;
    const int qb = quant_block_bytes(QT);
    for (int k = k0; k < kend; k += kstep) {
        const int b = k >> 3;
        const int c = k & 7;
        const unsigned char* blk = wrow + (size_t)b * (size_t)qb;
        int lo[4], hi[4];
        float sA, sB;
        if (QT == QT_IQ2S) {
            const float d = f16_dev(blk);
            const unsigned int qh = blk[66 + c];
            const unsigned char sc = blk[74 + c];
            sA = d * (0.5f + (float)(sc & 0x0F)) * 0.25f;
            sB = d * (0.5f + (float)(sc >> 4)) * 0.25f;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int idx = (int)blk[2 + 4 * c + l] | (int)((qh << (8 - 2 * l)) & 0x300u);
                const unsigned long long gv = STAGE_GRID
                    ? reinterpret_cast<const unsigned long long*>(sgb)[idx]
                    : PASCAL_IQ2S_GRID[idx];
                const unsigned int sg = blk[34 + 4 * c + l];
                lo[l] = (int)apply_sign4((unsigned int)gv, sg & 0xFu);
                hi[l] = (int)apply_sign4((unsigned int)(gv >> 32), (sg >> 4) & 0xFu);
            }
        } else if (QT == QT_IQ2XS) {
            const float d = f16_dev(blk);
            const unsigned char sc = blk[66 + c];
            sA = d * (0.5f + (float)(sc & 15u)) * 0.25f;
            sB = d * (0.5f + (float)(sc >> 4)) * 0.25f;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const unsigned short v = *(const unsigned short*)(blk + 2 + 8 * c + 2 * l);
                const unsigned char sg = PASCAL_KSIGNS_IQ2XS[v >> 9];
                const unsigned long long gv = STAGE_GRID
                    ? reinterpret_cast<const unsigned long long*>(sgb)[v & 511u]
                    : PASCAL_IQ2XS_GRID[v & 511u];
                lo[l] = (int)apply_sign4((unsigned int)gv, sg & 0xFu);
                hi[l] = (int)apply_sign4((unsigned int)(gv >> 32), (sg >> 4) & 0xFu);
            }
        } else if (QT == QT_IQ2XXS) {
            const float d = f16_dev(blk);
            const unsigned int a0 = load4_dev(blk + 2 + 8 * c);
            const unsigned int a1 = load4_dev(blk + 2 + 8 * c + 4);
            const float s = d * (0.5f + (float)((a1 >> 28) & 15u)) * 0.25f;
            sA = s;
            sB = s;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int idx = (int)((a0 >> (8 * l)) & 0xFFu);
                const unsigned char sg = PASCAL_KSIGNS_IQ2XS[(a1 >> (7 * l)) & 127u];
                const unsigned long long gv = STAGE_GRID
                    ? reinterpret_cast<const unsigned long long*>(sgb)[idx]
                    : PASCAL_IQ2XXS_GRID[idx];
                lo[l] = (int)apply_sign4((unsigned int)gv, sg & 0xFu);
                hi[l] = (int)apply_sign4((unsigned int)(gv >> 32), (sg >> 4) & 0xFu);
            }
        } else if (QT == QT_IQ3XXS) {
            const float d = f16_dev(blk);
            const unsigned int aux = load4_dev(blk + 66 + 4 * c);
            const float s = d * (0.5f + (float)((aux >> 28) & 15u)) * 0.5f;
            sA = s;
            sB = s;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const unsigned char sg = PASCAL_KSIGNS_IQ2XS[(aux >> (7 * l)) & 127u];
                const unsigned int q2 = (unsigned int)*(const unsigned short*)(blk + 2 + 8 * c + 2 * l);
                const int i1 = (int)(q2 & 0xFFu);
                const int i2 = (int)((q2 >> 8) & 0xFFu);
                const unsigned int g1 = STAGE_GRID
                    ? reinterpret_cast<const unsigned int*>(sgb)[i1]
                    : PASCAL_IQ3XXS_GRID[i1];
                const unsigned int g2 = STAGE_GRID
                    ? reinterpret_cast<const unsigned int*>(sgb)[i2]
                    : PASCAL_IQ3XXS_GRID[i2];
                lo[l] = (int)apply_sign4(g1, sg & 0xFu);
                hi[l] = (int)apply_sign4(g2, (sg >> 4) & 0xFu);
            }
        } else { // QT_IQ4XS
            const float d = f16_dev(blk);
            const unsigned int sh = (unsigned int)blk[2] | ((unsigned int)blk[3] << 8);
            const unsigned char sl = blk[4 + c / 2];
            const unsigned int ls = ((unsigned int)(sl >> (4 * (c % 2))) & 0x0Fu) |
                                    (((sh >> (2 * c)) & 3u) << 4);
            const float s = d * (float)((int)ls - 32);
            sA = s;
            sB = s;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const unsigned char* qs = blk + 8 + 16 * c + (l & 1) * 8;
                const unsigned int shf = (l >= 2) ? 4u : 0u;
                const unsigned int n0 = (load4_dev(qs) >> shf) & 0x0F0F0F0Fu;
                const unsigned int n1 = (load4_dev(qs + 4) >> shf) & 0x0F0F0F0Fu;
                lo[l] = (int)pack_kv4(n0);
                hi[l] = (int)pack_kv4(n1);
            }
        }

        const int xchunk_off = (b * 8 + c) * 40;
        float fd[MAXM];
        const unsigned char* xbm[MAXM];
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m >= m_rows) break;
            xbm[m] = xs + m * xrow_bytes + xchunk_off;
            fd[m] = *reinterpret_cast<const float*>(xbm[m]);
        }
        int sumA[MAXM], sumB[MAXM];
#pragma unroll
        for (int m = 0; m < MAXM; ++m) { sumA[m] = 0; sumB[m] = 0; }
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            int lp = lo[l];
            int hp = hi[l];
#pragma unroll
            for (int m = 0; m < MAXM; ++m) {
                if (m >= m_rows) break;
                const uint2 xq = *reinterpret_cast<const uint2*>(xbm[m] + 8 + 8 * l);
                int dd = __dp4a(lp, (int)xq.x, 0);
                dd = __dp4a(hp, (int)xq.y, dd);
                if (l < 2) sumA[m] += dd; else sumB[m] += dd;
            }
        }
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m >= m_rows) break;
            float sa = __fmul_rn(sA, (float)sumA[m]);
            float sb = __fmul_rn(sB, (float)sumB[m]);
            float v = __fmul_rn(fd[m], __fadd_rn(sa, sb));
            acc[m] = __fadd_rn(acc[m], v);
        }
    }

    if (grp) {
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m >= m_rows) break;
            float v = acc[m];
            for (int off = 1 << (nc_shift - 1); off > 0; off >>= 1)
                v += __shfl_xor_sync(0xffffffffu, v, off);
            acc[m] = v;
        }
        if (row_valid && (lane & ((1 << nc_shift) - 1)) == 0) {
#pragma unroll
            for (int m = 0; m < MAXM; ++m)
                if (m < m_rows) y[((size_t)slice * m_rows + m) * n_out + row_raw] = acc[m];
        }
    } else {
        if (!row_valid) return;
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m >= m_rows) break;
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) y[((size_t)slice * m_rows + m) * n_out + row_raw] = v;
        }
    }
}

template <int QT, int MAXM>
static void launch_iq_lane_impl(const uint64_t* w_table, uint64_t w_single,
                                const uint64_t* x_table, uint64_t x_single, float* y,
                                int m_rows, int n_out, int k_dim, int n_slices, int warps,
                                bool stage_grid, cudaStream_t stream) {
    const int ncalls = (k_dim >> 8) << 3;
    const bool pow2_small = ncalls < 32 && (ncalls & (ncalls - 1)) == 0;
    const int nc_shift = pow2_small ? (31 - __builtin_clz(ncalls)) : -1;
    const int R = pow2_small ? (32 / ncalls) : 1;
    dim3 grid((unsigned)((n_out + warps * R - 1) / (warps * R)), (unsigned)n_slices);
    const int threads = warps * 32;
    const int xbytes = (k_dim >> 5) * 40 * m_rows;
    const int smem = ((xbytes + 15) & ~15) + (stage_grid ? iq_lane_grid_bytes(QT) : 0);
    if (stage_grid)
        matvec_iq_lane_kernel<QT, MAXM, true><<<grid, threads, smem, stream>>>(
            (const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table,
            x_single, y, m_rows, n_out, k_dim, nc_shift);
    else
        matvec_iq_lane_kernel<QT, MAXM, false><<<grid, threads, smem, stream>>>(
            (const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table,
            x_single, y, m_rows, n_out, k_dim, nc_shift);
}


// ============================================================================
// Jalur lane-strided utk Q8_0 (blok 34 B/32 elemen: half d + int8 qs[32]):
// tiap lane satu blok penuh (8 dp4a/chunk), aktivasi Q8_1 di shared.
// Env PASCAL_LANE_Q80=1 (fallback -> kernel generik).
// ============================================================================
template <int MAXM>
__global__ void matvec_q80_lane_kernel(const unsigned long long* __restrict__ w_table,
                                       unsigned long long w_single,
                                       const unsigned long long* __restrict__ x_table,
                                       unsigned long long x_single, float* __restrict__ y,
                                       int m_rows, int n_out, int k_dim, int nc_shift) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int kb32 = k_dim >> 5;
    const int ncalls = kb32;
    const int xrow_bytes = kb32 * 40;
    const int xbytes = xrow_bytes * m_rows;
    const int slice = blockIdx.y;
    const unsigned long long wbase = w_table ? w_table[slice] : w_single;
    const unsigned long long xbase = x_table ? x_table[slice] : x_single;
    const unsigned char* xgp = reinterpret_cast<const unsigned char*>(xbase);
    {
        const uint32_t* sxs = reinterpret_cast<const uint32_t*>(xgp);
        uint32_t* sxw = reinterpret_cast<uint32_t*>(smem);
        const int nwords = xbytes >> 2;
        for (int i = threadIdx.x; i < nwords; i += blockDim.x) sxw[i] = sxs[i];
    }
    __syncthreads();
    const bool grp = (nc_shift >= 0);
    const int R = grp ? (32 >> nc_shift) : 1;
    const int rowbase = (blockIdx.x * warps + warp) * R;
    const int r_sub = grp ? (lane >> nc_shift) : 0;
    const int row_raw = rowbase + r_sub;
    const bool row_valid = row_raw < n_out;
    const int row = row_valid ? row_raw : (n_out - 1);
    const unsigned char* wrow =
        reinterpret_cast<const unsigned char*>(wbase) + (size_t)row * (size_t)kb32 * 34;
    const unsigned char* xs = smem;
    float acc[MAXM];
#pragma unroll
    for (int m = 0; m < MAXM; ++m) acc[m] = 0.f;
    const int k0 = grp ? (lane & ((1 << nc_shift) - 1)) : lane;
    const int kend = grp ? (k0 + 1) : ncalls;
    const int kstep = grp ? 1 : 32;
    for (int k = k0; k < kend; k += kstep) {
        const unsigned char* blk = wrow + (size_t)k * 34;
        const float d = f16_dev(blk);
        const unsigned char* qs = blk + 2;
        int wq[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) wq[j] = (int)load4_dev(qs + 4 * j);
        const int xchunk_off = k * 40;
        float fd[MAXM];
        const unsigned char* xbm[MAXM];
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m >= m_rows) break;
            xbm[m] = xs + m * xrow_bytes + xchunk_off;
            fd[m] = *reinterpret_cast<const float*>(xbm[m]);
        }
        int sumi[MAXM];
#pragma unroll
        for (int m = 0; m < MAXM; ++m) sumi[m] = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
#pragma unroll
            for (int m = 0; m < MAXM; ++m) {
                if (m >= m_rows) break;
                const uint2 xq = *reinterpret_cast<const uint2*>(xbm[m] + 8 + 8 * l);
                int dd = __dp4a(wq[2 * l], (int)xq.x, 0);
                dd = __dp4a(wq[2 * l + 1], (int)xq.y, dd);
                sumi[m] += dd;
            }
        }
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m >= m_rows) break;
            acc[m] = __fadd_rn(acc[m], __fmul_rn(__fmul_rn(d, fd[m]), (float)sumi[m]));
        }
    }
    if (grp) {
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m >= m_rows) break;
            float v = acc[m];
            for (int off = 1 << (nc_shift - 1); off > 0; off >>= 1)
                v += __shfl_xor_sync(0xffffffffu, v, off);
            acc[m] = v;
        }
        if (row_valid && (lane & ((1 << nc_shift) - 1)) == 0) {
#pragma unroll
            for (int m = 0; m < MAXM; ++m)
                if (m < m_rows) y[((size_t)slice * m_rows + m) * n_out + row_raw] = acc[m];
        }
    } else {
        if (!row_valid) return;
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m >= m_rows) break;
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) y[((size_t)slice * m_rows + m) * n_out + row_raw] = v;
        }
    }
}

template <int MAXM>
static void launch_q80_lane_impl(const uint64_t* w_table, uint64_t w_single,
                                 const uint64_t* x_table, uint64_t x_single, float* y,
                                 int m_rows, int n_out, int k_dim, int n_slices, int warps,
                                 cudaStream_t stream) {
    const int ncalls = k_dim >> 5;
    const bool pow2_small = ncalls < 32 && (ncalls & (ncalls - 1)) == 0;
    const int nc_shift = pow2_small ? (31 - __builtin_clz(ncalls)) : -1;
    const int R = pow2_small ? (32 / ncalls) : 1;
    dim3 grid((unsigned)((n_out + warps * R - 1) / (warps * R)), (unsigned)n_slices);
    const int threads = warps * 32;
    const int xbytes = (k_dim >> 5) * 40 * m_rows;
    const int smem = (xbytes + 15) & ~15;
    matvec_q80_lane_kernel<MAXM><<<grid, threads, smem, stream>>>(
        (const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table,
        x_single, y, m_rows, n_out, k_dim, nc_shift);
}


// ============================================================================
// Jalur lane-strided utk K-quant (Q4K/Q5K/Q6K): chunk 32 elemen = satu x Q8_1
// block; Q4K/Q5K pakai koreksi offset (dot & sum-x per chunk), Q6K punya dua
// skala per chunk (16+16 elemen). Env PASCAL_LANE_KQ.
// ============================================================================
template <int QT, int MAXM>
__global__ void matvec_kq_lane_kernel(const unsigned long long* __restrict__ w_table,
                                      unsigned long long w_single,
                                      const unsigned long long* __restrict__ x_table,
                                      unsigned long long x_single, float* __restrict__ y,
                                      int m_rows, int n_out, int k_dim, int nc_shift) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int nblk = k_dim >> 8;
    const int ncalls = nblk << 3;
    const int kb32 = k_dim >> 5;
    const int xrow_bytes = kb32 * 40;
    const int xbytes = xrow_bytes * m_rows;
    const int slice = blockIdx.y;
    const unsigned long long wbase = w_table ? w_table[slice] : w_single;
    const unsigned long long xbase = x_table ? x_table[slice] : x_single;
    const unsigned char* xgp = reinterpret_cast<const unsigned char*>(xbase);
    {
        const uint32_t* sxs = reinterpret_cast<const uint32_t*>(xgp);
        uint32_t* sxw = reinterpret_cast<uint32_t*>(smem);
        const int nwords = xbytes >> 2;
        for (int i = threadIdx.x; i < nwords; i += blockDim.x) sxw[i] = sxs[i];
    }
    __syncthreads();
    const bool grp = (nc_shift >= 0);
    const int R = grp ? (32 >> nc_shift) : 1;
    const int rowbase = (blockIdx.x * warps + warp) * R;
    const int r_sub = grp ? (lane >> nc_shift) : 0;
    const int row_raw = rowbase + r_sub;
    const bool row_valid = row_raw < n_out;
    const int row = row_valid ? row_raw : (n_out - 1);
    const int qb = quant_block_bytes(QT);
    const unsigned char* wrow =
        reinterpret_cast<const unsigned char*>(wbase) + (size_t)row * (size_t)nblk * (size_t)qb;
    const unsigned char* xs = smem;
    float acc[MAXM];
#pragma unroll
    for (int m = 0; m < MAXM; ++m) acc[m] = 0.f;
    const int k0 = grp ? (lane & ((1 << nc_shift) - 1)) : lane;
    const int kend = grp ? (k0 + 1) : ncalls;
    const int kstep = grp ? 1 : 32;
    const bool has_off = (QT == QT_Q4K || QT == QT_Q5K);
    for (int k = k0; k < kend; k += kstep) {
        const int b = k >> 3;
        const int c = k & 7;
        const unsigned char* blk = wrow + (size_t)b * (size_t)qb;
        int lo[4], hi[4];
        float sA, sB, offW = 0.f;
        if (QT == QT_Q4K) {
            const uint4 h = ld16g(blk);
            const float d = __half2float(__ushort_as_half((unsigned short)(h.x & 0xFFFFu)));
            const float dmin = __half2float(__ushort_as_half((unsigned short)(h.x >> 16)));
            const unsigned int sh = (unsigned int)(c & 3) * 8u;
            const unsigned int A = (h.y >> sh) & 0xFFu;
            const unsigned int B = (h.z >> sh) & 0xFFu;
            const unsigned int Z = (h.w >> sh) & 0xFFu;
            const int sc = (c < 4) ? (int)(A & 63u) : (int)((Z & 0x0Fu) | ((A >> 6) << 4));
            const int mn = (c < 4) ? (int)(B & 63u) : (int)((Z >> 4) | ((B >> 6) << 4));
            sA = d * (float)sc; sB = sA;
            offW = dmin * (float)mn;
            const unsigned char* qs = blk + 16 + ((c >> 1) << 5);
            const uint4 w0 = ld16g(qs);
            const uint4 w1 = ld16g(qs + 16);
            const unsigned int shb = (c & 1) ? 4u : 0u;
            lo[0] = (int)((w0.x >> shb) & 0x0F0F0F0Fu);
            hi[0] = (int)((w0.y >> shb) & 0x0F0F0F0Fu);
            lo[1] = (int)((w0.z >> shb) & 0x0F0F0F0Fu);
            hi[1] = (int)((w0.w >> shb) & 0x0F0F0F0Fu);
            lo[2] = (int)((w1.x >> shb) & 0x0F0F0F0Fu);
            hi[2] = (int)((w1.y >> shb) & 0x0F0F0F0Fu);
            lo[3] = (int)((w1.z >> shb) & 0x0F0F0F0Fu);
            hi[3] = (int)((w1.w >> shb) & 0x0F0F0F0Fu);
        } else if (QT == QT_Q5K) {
            const uint4 h = ld16g(blk);
            const float d = __half2float(__ushort_as_half((unsigned short)(h.x & 0xFFFFu)));
            const float dmin = __half2float(__ushort_as_half((unsigned short)(h.x >> 16)));
            const unsigned int sh = (unsigned int)(c & 3) * 8u;
            const unsigned int A = (h.y >> sh) & 0xFFu;
            const unsigned int B = (h.z >> sh) & 0xFFu;
            const unsigned int Z = (h.w >> sh) & 0xFFu;
            const int sc = (c < 4) ? (int)(A & 63u) : (int)((Z & 0x0Fu) | ((A >> 6) << 4));
            const int mn = (c < 4) ? (int)(B & 63u) : (int)((Z >> 4) | ((B >> 6) << 4));
            sA = d * (float)sc; sB = sA;
            offW = dmin * (float)mn;
            const uint4 q0 = ld16g(blk + 16);
            const uint4 q1 = ld16g(blk + 32);
            const unsigned char* qs = blk + 48 + ((c >> 1) << 5);
            const uint4 w0 = ld16g(qs);
            const uint4 w1 = ld16g(qs + 16);
            const unsigned int shb = (c & 1) ? 4u : 0u;
            const unsigned int kb = (unsigned int)c;
#define PASCAL_KQ5_WORD(QH, W) ((int)((((W) >> shb) & 0x0F0F0F0Fu) + ((((QH) >> kb) & 0x01010101u) << 4)))
            lo[0] = PASCAL_KQ5_WORD(q0.x, w0.x);
            hi[0] = PASCAL_KQ5_WORD(q0.y, w0.y);
            lo[1] = PASCAL_KQ5_WORD(q0.z, w0.z);
            hi[1] = PASCAL_KQ5_WORD(q0.w, w0.w);
            lo[2] = PASCAL_KQ5_WORD(q1.x, w1.x);
            hi[2] = PASCAL_KQ5_WORD(q1.y, w1.y);
            lo[3] = PASCAL_KQ5_WORD(q1.z, w1.z);
            hi[3] = PASCAL_KQ5_WORD(q1.w, w1.w);
#undef PASCAL_KQ5_WORD
        } else { // QT_Q6K
            const int half = c >> 2;
            const int r = c & 3;
            const unsigned char* qlb = blk + half * 64 + (r & 1) * 32;
            const unsigned char* qhb = blk + 128 + half * 32;
            const float d = f16_dev(blk + 208);
            const signed char* scp = reinterpret_cast<const signed char*>(blk + 192 + half * 8);
            sA = d * (float)scp[2 * r];
            sB = d * (float)scp[2 * r + 1];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                unsigned long long ql8 = load8_dev(qlb + q * 8);
                unsigned long long qh8 = load8_dev(qhb + q * 8);
                if (r >= 2) ql8 = (ql8 >> 4) & 0x0F0F0F0F0F0F0F0FULL;
                else ql8 &= 0x0F0F0F0F0F0F0F0FULL;
                unsigned long long q6 = ql8 | (((qh8 >> (2 * r)) & 0x0303030303030303ULL) << 4);
                unsigned long long t = (q6 & 0x2020202020202020ULL) >> 5;
                unsigned long long sv = (0xE0E0E0E0E0E0E0E0ULL ^ (t * 0xE0ULL)) |
                                        (q6 & 0x1F1F1F1F1F1F1F1FULL);
                lo[q] = (int)(unsigned int)sv;
                hi[q] = (int)(unsigned int)(sv >> 32);
            }
        }
        const int xchunk_off = k * 40;
        float fd[MAXM];
        const unsigned char* xbm[MAXM];
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m >= m_rows) break;
            xbm[m] = xs + m * xrow_bytes + xchunk_off;
            fd[m] = *reinterpret_cast<const float*>(xbm[m]);
        }
        int sumA[MAXM], sumB[MAXM], sx[MAXM];
#pragma unroll
        for (int m = 0; m < MAXM; ++m) { sumA[m] = 0; sumB[m] = 0; sx[m] = 0; }
#pragma unroll
        for (int l = 0; l < 4; ++l) {
#pragma unroll
            for (int m = 0; m < MAXM; ++m) {
                if (m >= m_rows) break;
                const uint2 xq = *reinterpret_cast<const uint2*>(xbm[m] + 8 + 8 * l);
                int dd = __dp4a(lo[l], (int)xq.x, 0);
                dd = __dp4a(hi[l], (int)xq.y, dd);
                if (l < 2) sumA[m] += dd; else sumB[m] += dd;
                if (has_off) {
                    sx[m] = __dp4a((int)xq.x, 0x01010101, sx[m]);
                    sx[m] = __dp4a((int)xq.y, 0x01010101, sx[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m >= m_rows) break;
            // Aritmetika eksplisit non-fused: kontraksi FMA nvcc terukur
            // berbeda antar-instansiasi MAXM utk data nyata (m=1 vs m=2
            // selisih ~1e-7) -> merusak paritas batch-vs-single bit-exact.
            float sa = __fmul_rn(sA, (float)sumA[m]);
            float sb = __fmul_rn(sB, (float)sumB[m]);
            float v = __fmul_rn(fd[m], __fadd_rn(sa, sb));
            if (has_off)
                v = __fsub_rn(v, __fmul_rn(__fmul_rn(fd[m], offW), (float)sx[m]));
            acc[m] = __fadd_rn(acc[m], v);
        }
    }
    if (grp) {
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m >= m_rows) break;
            float v = acc[m];
            for (int off = 1 << (nc_shift - 1); off > 0; off >>= 1)
                v += __shfl_xor_sync(0xffffffffu, v, off);
            acc[m] = v;
        }
        if (row_valid && (lane & ((1 << nc_shift) - 1)) == 0) {
#pragma unroll
            for (int m = 0; m < MAXM; ++m)
                if (m < m_rows) y[((size_t)slice * m_rows + m) * n_out + row_raw] = acc[m];
        }
    } else {
        if (!row_valid) return;
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m >= m_rows) break;
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) y[((size_t)slice * m_rows + m) * n_out + row_raw] = v;
        }
    }
}

template <int QT, int MAXM>
static void launch_kq_lane_impl(const uint64_t* w_table, uint64_t w_single,
                                const uint64_t* x_table, uint64_t x_single, float* y,
                                int m_rows, int n_out, int k_dim, int n_slices, int warps,
                                cudaStream_t stream) {
    const int ncalls = (k_dim >> 8) << 3;
    const bool pow2_small = ncalls < 32 && (ncalls & (ncalls - 1)) == 0;
    const int nc_shift = pow2_small ? (31 - __builtin_clz(ncalls)) : -1;
    const int R = pow2_small ? (32 / ncalls) : 1;
    dim3 grid((unsigned)((n_out + warps * R - 1) / (warps * R)), (unsigned)n_slices);
    const int threads = warps * 32;
    const int xbytes = (k_dim >> 5) * 40 * m_rows;
    const int smem = (xbytes + 15) & ~15;
    matvec_kq_lane_kernel<QT, MAXM><<<grid, threads, smem, stream>>>(
        (const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table,
        x_single, y, m_rows, n_out, k_dim, nc_shift);
}

template <int QT>
static void launch_quant_q8_kernel(const uint64_t* w_table, uint64_t w_single,
                                   const uint64_t* x_table, uint64_t x_single, float* y,
                                   int m_rows, int n_out, int k_dim, int n_slices, cudaStream_t stream) {
    const int warps = getenv("PASCAL_WARPS") ? atoi(getenv("PASCAL_WARPS")) : 8;
    const int threads = warps * 32;
    if (QT == QT_IQ3S) {
        // Default ON utk IQ3_S (lane+shared-x; PASCAL_LANE_IQ3S=0 utk fallback).
        const char* lane_env = getenv("PASCAL_LANE_IQ3S");
        const int lane_on = !lane_env || atoi(lane_env) != 0;
        const int smem_x = ((k_dim >> 5) * 40 * m_rows + 15) & ~15;
        if (lane_on && m_rows >= 1 && m_rows <= 8 && k_dim >= 256 && smem_x + 2048 <= 48 * 1024) {
            const char* st = getenv("PASCAL_LANE_STAGE");
            const int ncalls_d = (k_dim >> 8) << 3;
            const bool stage_grid = st ? (atoi(st) != 0) : (ncalls_d >= 32);
            if (m_rows == 1)
                launch_iq3s_lane_impl<1>(w_table, w_single, x_table, x_single, y, m_rows, n_out,
                                         k_dim, n_slices, warps, stage_grid, stream);
            else if (m_rows == 2)
                launch_iq3s_lane_impl<2>(w_table, w_single, x_table, x_single, y, m_rows, n_out,
                                         k_dim, n_slices, warps, stage_grid, stream);
            else if (m_rows <= 4)
                launch_iq3s_lane_impl<4>(w_table, w_single, x_table, x_single, y, m_rows, n_out,
                                         k_dim, n_slices, warps, stage_grid, stream);
            else
                launch_iq3s_lane_impl<8>(w_table, w_single, x_table, x_single, y, m_rows, n_out,
                                         k_dim, n_slices, warps, stage_grid, stream);
            return;
        }
    }
    if (QT == QT_IQ2S || QT == QT_IQ2XS || QT == QT_IQ2XXS || QT == QT_IQ3XXS || QT == QT_IQ4XS) {
        const char* le = getenv("PASCAL_LANE_IQ");
        const int lane_on = !le || atoi(le) != 0;
        const int gb = iq_lane_grid_bytes(QT);
        const int smem_x = ((k_dim >> 5) * 40 * m_rows + 15) & ~15;
        if (lane_on && m_rows >= 1 && m_rows <= 8 && k_dim >= 256 &&
            smem_x + gb <= 44 * 1024) {
            const char* st = getenv("PASCAL_LANE_STAGE");
            const int ncalls_d = (k_dim >> 8) << 3;
            const bool stage_grid = st ? (atoi(st) != 0)
                                       : (gb > 0 && gb <= 2048 && ncalls_d >= 32);
            if (m_rows == 1)
                launch_iq_lane_impl<QT, 1>(w_table, w_single, x_table, x_single, y, m_rows, n_out,
                                           k_dim, n_slices, warps, stage_grid, stream);
            else if (m_rows == 2)
                launch_iq_lane_impl<QT, 2>(w_table, w_single, x_table, x_single, y, m_rows, n_out,
                                           k_dim, n_slices, warps, stage_grid, stream);
            else if (m_rows <= 4)
                launch_iq_lane_impl<QT, 4>(w_table, w_single, x_table, x_single, y, m_rows, n_out,
                                           k_dim, n_slices, warps, stage_grid, stream);
            else
                launch_iq_lane_impl<QT, 8>(w_table, w_single, x_table, x_single, y, m_rows, n_out,
                                           k_dim, n_slices, warps, stage_grid, stream);
            return;
        }
    }
    if (QT == QT_Q8_0) {
        // Default ON utk Q8_0 (PASCAL_LANE_Q80=0 fallback ke kernel generik).
        const char* le = getenv("PASCAL_LANE_Q80");
        const int lane_on = !le || atoi(le) != 0;
        const int smem_x = ((k_dim >> 5) * 40 * m_rows + 15) & ~15;
        if (lane_on && m_rows >= 1 && m_rows <= 8 && k_dim >= 64 && (k_dim % 256) == 0 && smem_x <= 44 * 1024) {
            if (m_rows == 1)
                launch_q80_lane_impl<1>(w_table, w_single, x_table, x_single, y, m_rows, n_out,
                                        k_dim, n_slices, warps, stream);
            else if (m_rows == 2)
                launch_q80_lane_impl<2>(w_table, w_single, x_table, x_single, y, m_rows, n_out,
                                        k_dim, n_slices, warps, stream);
            else if (m_rows <= 4)
                launch_q80_lane_impl<4>(w_table, w_single, x_table, x_single, y, m_rows, n_out,
                                        k_dim, n_slices, warps, stream);
            else
                launch_q80_lane_impl<8>(w_table, w_single, x_table, x_single, y, m_rows, n_out,
                                        k_dim, n_slices, warps, stream);
            return;
        }
    }
    if (QT == QT_Q4K || QT == QT_Q5K || QT == QT_Q6K) {
        // Default ON utk Q4K/Q5K/Q6K (PASCAL_LANE_KQ=0 fallback generik).
        const char* le = getenv("PASCAL_LANE_KQ");
        const int lane_on = !le || atoi(le) != 0;
        int qmask = 7;
        if (const char* msk = getenv("PASCAL_KQ_MASK")) qmask = atoi(msk);
        const int qbit = (QT == QT_Q4K) ? 1 : (QT == QT_Q5K) ? 2 : 4;
        const int smem_x = ((k_dim >> 5) * 40 * m_rows + 15) & ~15;
        if (lane_on && (qmask & qbit) && m_rows >= 1 && m_rows <= 8 && k_dim >= 256 && smem_x <= 44 * 1024) {
            if (m_rows == 1)
                launch_kq_lane_impl<QT, 1>(w_table, w_single, x_table, x_single, y, m_rows, n_out,
                                           k_dim, n_slices, warps, stream);
            else if (m_rows == 2)
                launch_kq_lane_impl<QT, 2>(w_table, w_single, x_table, x_single, y, m_rows, n_out,
                                           k_dim, n_slices, warps, stream);
            else if (m_rows <= 4)
                launch_kq_lane_impl<QT, 4>(w_table, w_single, x_table, x_single, y, m_rows, n_out,
                                           k_dim, n_slices, warps, stream);
            else
                launch_kq_lane_impl<QT, 8>(w_table, w_single, x_table, x_single, y, m_rows, n_out,
                                           k_dim, n_slices, warps, stream);
            return;
        }
    }
    static const int generic_only = getenv("PASCAL_GENERIC") != nullptr;
    static const int pipe3 = getenv("PASCAL_PIPE3") != nullptr;
    static const int pipe4 = getenv("PASCAL_PIPE4") != nullptr;
    static const int pipe_single = getenv("PASCAL_PIPE_S") != nullptr;
    const int single_call = w_table == nullptr;
    const int pipe_ok_qt = (QT == QT_Q2K || QT == QT_Q3K || QT == QT_Q6K);   // K4K pipe masih salah skala
    const int want_pipe = (QT == QT_Q3K && single_call ? (pipe_single || pipe4) : (QT == QT_Q3K ? pipe3 || pipe4 :
                          (QT == QT_Q4K || QT == QT_Q5K || QT == QT_Q6K) && (single_call ? pipe4 : pipe4)));
    if (m_rows <= 1 && n_out >= 256 && !generic_only) {
        // decode path: RPP baris per warp -> rantai load independen (latency-bound)
        // Q3K/Q6K pakai RPP=2 (tekanan reg tinggi dgn RPP=4 -> occupancy turun).
        constexpr int rpp = 2;
        const dim3 grid((n_out + warps * rpp - 1) / (warps * rpp), n_slices);
        if (want_pipe && pipe_ok_qt) {
            if (QT == QT_Q3K || QT == QT_Q6K)
                matvec_q8_pipe_kernel<QT, 2><<<grid, threads, 0, stream>>>(
                    (const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table,
                    x_single, y, m_rows, n_out, k_dim);
            else
                matvec_q8_pipe_kernel<QT, 4><<<grid, threads, 0, stream>>>(
                    (const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table,
                    x_single, y, m_rows, n_out, k_dim);
        } else if (QT == QT_Q3K) {
            static const int q3r = [] { const char* e = getenv("PASCAL_Q3KR"); return e ? atoi(e) : 2; }();
            const int rr = (q3r == 1 || q3r == 4 || q3r == 8) ? q3r : 2;
            const dim3 g3((n_out + warps * rr - 1) / (warps * rr), n_slices);
            if (rr == 1)
                matvec_q8_q3k_kernel<1><<<g3, threads, 0, stream>>>((const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table, x_single, y, n_out, k_dim);
            else if (rr == 4)
                matvec_q8_q3k_kernel<4><<<g3, threads, 0, stream>>>((const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table, x_single, y, n_out, k_dim);
            else if (rr == 8)
                matvec_q8_q3k_kernel<8><<<g3, threads, 0, stream>>>((const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table, x_single, y, n_out, k_dim);
            else
                matvec_q8_q3k_kernel<2><<<g3, threads, 0, stream>>>((const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table, x_single, y, n_out, k_dim);
        } else {
            static const int rpp1 = [] { const char* e = getenv("PASCAL_RPP1"); return e ? atoi(e) : 2; }();
            if (rpp1 == 1) {
                const dim3 g1((n_out + warps - 1) / warps, n_slices);
                matvec_quant_q8_kernel<QT, 1, 1><<<g1, threads, 0, stream>>>(
                    (const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table,
                    x_single, y, m_rows, n_out, k_dim);
            } else if (rpp1 == 4) {
                const dim3 g4((n_out + warps * 4 - 1) / (warps * 4), n_slices);
                matvec_quant_q8_kernel<QT, 1, 4><<<g4, threads, 0, stream>>>(
                    (const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table,
                    x_single, y, m_rows, n_out, k_dim);
            } else {
                matvec_quant_q8_kernel<QT, 1, 2><<<grid, threads, 0, stream>>>(
                    (const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table,
                    x_single, y, m_rows, n_out, k_dim);
            }
        }
        return;
    }
    dim3 grid((n_out + warps - 1) / warps, n_slices);
    if (m_rows <= 1)
        matvec_quant_q8_kernel<QT, 1, 1><<<grid, threads, 0, stream>>>(
            (const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table,
            x_single, y, m_rows, n_out, k_dim);
    else if (m_rows <= 4) {
        static const int rpp_m = [] { const char* e = getenv("PASCAL_RPP_M"); return e ? atoi(e) : 2; }();
        if (rpp_m == 4) {
            const dim3 g4((n_out + warps * 4 - 1) / (warps * 4), n_slices);
            matvec_quant_q8_kernel<QT, 4, 4><<<g4, threads, 0, stream>>>(
                (const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table,
                x_single, y, m_rows, n_out, k_dim);
        } else if (rpp_m == 2) {
            const dim3 g2((n_out + warps * 2 - 1) / (warps * 2), n_slices);
            matvec_quant_q8_kernel<QT, 4, 2><<<g2, threads, 0, stream>>>(
                (const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table,
                x_single, y, m_rows, n_out, k_dim);
        } else {
            matvec_quant_q8_kernel<QT, 4, 1><<<grid, threads, 0, stream>>>(
                (const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table,
                x_single, y, m_rows, n_out, k_dim);
        }
    } else {
        static const int rpp_m8 = [] { const char* e = getenv("PASCAL_RPP_M"); return e ? atoi(e) : 2; }();
        if (rpp_m8 == 2) {
            const dim3 g2((n_out + warps * 2 - 1) / (warps * 2), n_slices);
            matvec_quant_q8_kernel<QT, 8, 2><<<g2, threads, 0, stream>>>(
                (const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table,
                x_single, y, m_rows, n_out, k_dim);
        } else {
            matvec_quant_q8_kernel<QT, 8, 1><<<grid, threads, 0, stream>>>(
                (const unsigned long long*)w_table, w_single, (const unsigned long long*)x_table,
                x_single, y, m_rows, n_out, k_dim);
        }
    }
}

extern "C" PascalStatus pascal_linear_quant_q8_1(
    PascalContext* c, uint64_t w_va, uint64_t x_q8_1_va, uint64_t y_f32, int32_t qtype,
    int32_t n_slices, int32_t m_rows, int32_t n_out, int32_t k_dim, int32_t w_is_table,
    int32_t x_is_table, int32_t stream_id) {
    const bool tail_ok = (qtype == QT_Q4_0 || qtype == QT_Q5_0 || qtype == QT_MXFP4 || qtype == QT_Q8_0);
    if (!c || !w_va || !x_q8_1_va || !y_f32 || n_slices <= 0 || n_slices > 256 || m_rows <= 0 ||
        m_rows > 8 || n_out <= 0 || k_dim <= 0 ||
        (tail_ok ? (k_dim % 32) != 0 : (k_dim % 256) != 0) || !quant_is_valid(qtype))
        return PASCAL_ERR_INVALID;
    const uint64_t* wt = w_is_table ? (const uint64_t*)w_va : nullptr;
    const uint64_t* xt = x_is_table ? (const uint64_t*)x_q8_1_va : nullptr;
    float* y = (float*)y_f32;
    cudaStream_t stream = pstream(c, stream_id);
    switch (qtype) {
        case QT_Q4_0: launch_quant_q8_kernel<QT_Q4_0>(wt, w_va, xt, x_q8_1_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_Q5_0: launch_quant_q8_kernel<QT_Q5_0>(wt, w_va, xt, x_q8_1_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_MXFP4: launch_quant_q8_kernel<QT_MXFP4>(wt, w_va, xt, x_q8_1_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_Q8_0: launch_quant_q8_kernel<QT_Q8_0>(wt, w_va, xt, x_q8_1_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_Q2K: launch_quant_q8_kernel<QT_Q2K>(wt, w_va, xt, x_q8_1_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_Q3K: launch_quant_q8_kernel<QT_Q3K>(wt, w_va, xt, x_q8_1_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_Q4K: launch_quant_q8_kernel<QT_Q4K>(wt, w_va, xt, x_q8_1_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_Q5K: launch_quant_q8_kernel<QT_Q5K>(wt, w_va, xt, x_q8_1_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_Q6K: launch_quant_q8_kernel<QT_Q6K>(wt, w_va, xt, x_q8_1_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_IQ3S: launch_quant_q8_kernel<QT_IQ3S>(wt, w_va, xt, x_q8_1_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_IQ2S: launch_quant_q8_kernel<QT_IQ2S>(wt, w_va, xt, x_q8_1_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_IQ4XS: launch_quant_q8_kernel<QT_IQ4XS>(wt, w_va, xt, x_q8_1_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_IQ2XXS: launch_quant_q8_kernel<QT_IQ2XXS>(wt, w_va, xt, x_q8_1_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_IQ2XS: launch_quant_q8_kernel<QT_IQ2XS>(wt, w_va, xt, x_q8_1_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_IQ3XXS: launch_quant_q8_kernel<QT_IQ3XXS>(wt, w_va, xt, x_q8_1_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        case QT_IQ1M: launch_quant_q8_kernel<QT_IQ1M>(wt, w_va, xt, x_q8_1_va, y, m_rows, n_out, k_dim, n_slices, stream); break;
        default: return PASCAL_ERR_UNSUPPORTED;
    }
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}
