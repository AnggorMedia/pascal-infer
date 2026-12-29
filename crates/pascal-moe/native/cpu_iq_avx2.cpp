// cpu_iq_avx2.cpp - AVX2 CPU tail untuk expert IQ2_S/IQ3_S/IQ4_XS.
// Diadaptasi dari atomic-engine (MIT License): cpu_iq_avx2_8row.inc / strata-quant-common.h
// (codebook IQ2_S/IQ3_S dan kvalues_iq4nl dari ggml/llama.cpp MIT).
// Kompilasi: -O3 -march=skylake -mfma -mf16c -fopenmp.
#include <immintrin.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <omp.h>

#define QK_K 256
typedef uint16_t ggml_half;
typedef struct { uint8_t hmask[QK_K/8]; uint8_t qs[QK_K/4]; uint8_t scales[12]; ggml_half d; } block_q3_K;
typedef struct { float d; int8_t qs[QK_K]; int16_t bsums[QK_K/16]; } block_q8_K;
struct IqBlock { int dummy; };

#include "iq_tables.inc"

#ifndef STRATA_RESTRICT
#define STRATA_RESTRICT __restrict__
#endif
extern void quantize_q8_K_avx2(const float* STRATA_RESTRICT x, void* STRATA_RESTRICT vy, int64_t k);
inline int block_bytes(int qt) { return qt == 22 ? 82 : qt == 21 ? 110 : qt == 23 ? 136 : qt == 16 ? 66 : qt == 17 ? 74 : qt == 18 ? 98 : 0; }

namespace iqavx {
inline float h2f(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}
inline uint16_t u16_le(const uint8_t* p) noexcept { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint32_t u32_le(const uint8_t* p) noexcept { uint32_t v; std::memcpy(&v, p, 4); return v; }

inline __m256i sgn_vec(uint32_t m) noexcept {
    const __m256i bits = _mm256_shuffle_epi8(
        _mm256_set1_epi32(static_cast<int>(m)),
        _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                         2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    const __m256i sel = _mm256_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
                                         1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
                                         1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
                                         1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80));
    const __m256i nz = _mm256_cmpeq_epi8(_mm256_and_si256(bits, sel), sel);
    return _mm256_or_si256(nz, _mm256_set1_epi8(1));
}
inline __m256i sc16(int a, int b) noexcept {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16(static_cast<short>(a))),
                                   _mm_set1_epi16(static_cast<short>(b)), 1);
}
inline __m256i sc32(int s) noexcept { return _mm256_set1_epi16(static_cast<short>(s)); }
inline float hsum8(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
inline __m256i iq_acc(__m256i acc, __m256i prod16, __m256i scale16) noexcept {
    return _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, scale16));
}
constexpr int kPrefetchAhead = 2048;
inline void prefetch_ahead(const uint8_t* p) noexcept {
    _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(p + 64), _MM_HINT_T0);
}

template <int TY> struct Fmt32;

template <> struct Fmt32<22> {  // IQ2_S (82 B), gather 4 indeks 10-bit per 64-bit
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half,
                              __m256i& g, __m256i& sgn, __m256i& sc) noexcept {
        const uint8_t* qs = b + 2 + 8 * j + 4 * half;
        const uint32_t h = b[66 + 2 * j + half];
        const __m128i idx = _mm_or_si128(
            _mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(u32_le(qs)))),
            _mm_and_si128(_mm_sllv_epi32(_mm_set1_epi32(static_cast<int>(h)),
                                          _mm_setr_epi32(8, 6, 4, 2)),
                          _mm_set1_epi32(0x300)));
        g = _mm256_i32gather_epi64(reinterpret_cast<const long long*>(iq2s_grid), idx, 8);
        sgn = sgn_vec(u32_le(b + 2 + 32 + 8 * j + 4 * half));
        const uint8_t sb = b[74 + 2 * j + half];
        sc = sc16(2 * (sb & 15) + 1, 2 * (sb >> 4) + 1);
    }
};

template <> struct Fmt32<21> {  // IQ3_S (110 B), gather 8 indeks 9-bit (adaptasi atomic-engine iq_avx2.cpp)
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, int half,
                              __m256i& g, __m256i& sgn, __m256i& sc) noexcept {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        const uint32_t h = b[66 + 2 * j + half];
        const __m256i lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q)));
        const __m256i hb = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(static_cast<int>(h)),
                                                              _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1)),
                                            _mm256_set1_epi32(0x100));
        g = _mm256_i32gather_epi32(reinterpret_cast<const int*>(iq3s_grid), _mm256_or_si256(lo, hb), 4);
        sgn = sgn_vec(u32_le(b + 74 + 8 * j + 4 * half));
        const uint8_t s = b[106 + j];
        sc = sc32(half ? 2 * (s >> 4) + 1 : 2 * (s & 15) + 1);
    }
};

template <> struct Fmt32<23> {  // IQ4_XS (136 B)
    static constexpr int bytes = 136;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, int half,
                              __m256i& g, __m256i& sgn, __m256i& sc) noexcept {
        const int H = 2 * j + half;
        const __m128i values = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl));
        const __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 8 + 16 * H));
        const __m128i m4 = _mm_set1_epi8(0x0f);
        const __m256i q4 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_shuffle_epi8(values, _mm_and_si128(bits, m4))),
            _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(bits, 4), m4)), 1);
        g = _mm256_sign_epi8(q4, q4);
        sgn = _mm256_sign_epi8(_mm256_set1_epi8(1), q4);
        const int ls = ((b[4 + (H >> 1)] >> (4 * (H & 1))) & 0xf)
                     | (((u16_le(b + 2) >> (2 * H)) & 3) << 4);
        sc = _mm256_set1_epi16(static_cast<short>(ls - 32));
    }
};

template <> struct Fmt32<16> {  // IQ2_XXS (66 B), gather 4 indeks 8-bit per 64-bit
    static constexpr int bytes = 66;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half,
                              __m256i& g, __m256i& sgn, __m256i& sc) noexcept {
        const int ib = 2 * j + half;
        const uint64_t aux = [&] { uint64_t v; std::memcpy(&v, b + 2 + 8 * ib, 8); return v; }();
        const uint32_t aux_lo = (uint32_t)aux, aux_hi = (uint32_t)(aux >> 32);
        const __m128i idx = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)aux_lo));
        g = _mm256_i32gather_epi64(reinterpret_cast<const long long*>(iq2xxs_grid), idx, 8);
        uint32_t m = 0;
        for (int l = 0; l < 4; ++l)
            m |= (uint32_t)ksigns_iq2xs[(aux_hi >> (7 * l)) & 127] << (8 * l);
        sgn = sgn_vec(m);
        sc = sc32(2 * (int)((aux_hi >> 28) & 15) + 1);
    }
};

template <> struct Fmt32<17> {  // IQ2_XS (74 B), gather 4 indeks 9-bit per 64-bit
    static constexpr int bytes = 74;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half,
                              __m256i& g, __m256i& sgn, __m256i& sc) noexcept {
        const int ib = 2 * j + half;
        const uint8_t* qs = b + 2 + 8 * ib;
        uint32_t v[4];
        for (int l = 0; l < 4; ++l) v[l] = u16_le(qs + 2 * l);
        const __m128i idx = _mm_set_epi32((int)(v[3] & 511), (int)(v[2] & 511), (int)(v[1] & 511), (int)(v[0] & 511));
        g = _mm256_i32gather_epi64(reinterpret_cast<const long long*>(iq2xs_grid), idx, 8);
        uint32_t m = 0;
        for (int l = 0; l < 4; ++l)
            m |= (uint32_t)ksigns_iq2xs[v[l] >> 9] << (8 * l);
        sgn = sgn_vec(m);
        const uint8_t sb = b[66 + ib];
        sc = sc16(2 * (sb & 15) + 1, 2 * (sb >> 4) + 1);
    }
};

template <> struct Fmt32<18> {  // IQ3_XXS (98 B), gather 8 indeks 8-bit per 32-bit
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    static inline void decode(const uint8_t* b, int j, int half,
                              __m256i& g, __m256i& sgn, __m256i& sc) noexcept {
        const int ib = 2 * j + half;
        const uint8_t* qs = b + 2 + 8 * ib;
        const uint32_t aux = u32_le(b + 66 + 4 * ib);
        const __m256i idx = _mm256_set_epi32(
            qs[7], qs[6], qs[5], qs[4], qs[3], qs[2], qs[1], qs[0]);
        g = _mm256_i32gather_epi32(reinterpret_cast<const int*>(iq3xxs_grid), idx, 4);
        uint32_t m = 0;
        for (int l = 0; l < 4; ++l)
            m |= (uint32_t)ksigns_iq2xs[(aux >> (7 * l)) & 127] << (8 * l);
        sgn = sgn_vec(m);
        sc = sc32(2 * (int)((aux >> 28) & 15) + 1);
    }
};

template <int TY>
inline float row_dot_one(const uint8_t* row, int nblocks, const block_q8_K* y) noexcept {
    __m256 accf = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + static_cast<size_t>(i) * Fmt32<TY>::bytes;
        prefetch_ahead(blk + kPrefetchAhead);
        __m256i acci = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            for (int half = 0; half < 2; ++half) {
                __m256i g, sgn, sc;
                Fmt32<TY>::decode(blk, j, half, g, sgn, sc);
                const int off = 64 * j + 32 * half;
                const __m256i yv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[i].qs + off));
                const __m256i ys = _mm256_sign_epi8(yv, sgn);
                acci = iq_acc(acci, _mm256_maddubs_epi16(g, ys), sc);
            }
        }
        const float dx = h2f(u16_le(blk)) * Fmt32<TY>::K;
        accf = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[i].d),
                               _mm256_cvtepi32_ps(acci), accf);
    }
    return hsum8(accf);
}

inline float row_dot_type(int qt, const uint8_t* row, int nblocks, const block_q8_K* y) {
    switch (qt) {
        case 21: return row_dot_one<21>(row, nblocks, y);
        case 22: return row_dot_one<22>(row, nblocks, y);
        case 23: return row_dot_one<23>(row, nblocks, y);
        case 16: return row_dot_one<16>(row, nblocks, y);
        case 17: return row_dot_one<17>(row, nblocks, y);
        case 18: return row_dot_one<18>(row, nblocks, y);
        default: return 0.f;
    }
}
} // namespace iqavx

extern "C" void pascal_cpu_iq_matvec(int qt, int n_rows, int k, const uint8_t* w,
                                     const void* xq, float* y) {
    using namespace iqavx;
    const int nb = k / QK_K;
    const size_t row_bytes = (size_t)nb * block_bytes(qt);
    const block_q8_K* x = static_cast<const block_q8_K*>(xq);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n_rows; ++r) {
        y[r] = row_dot_type(qt, w + (size_t)r * row_bytes, nb, x);
    }
}

extern "C" void pascal_cpu_iq_ffn_tail(
    int qgate, int qup, int qdown,
    int n_experts, int h, int n_ff,
    const uint8_t* const* gate_p, const uint8_t* const* up_p, const uint8_t* const* down_p,
    const float* x, const float* weights, float* out)
{
    using namespace iqavx;
    const int nb_h = h / QK_K;
    const int nb_ff = n_ff / QK_K;
    const size_t rowb_gate = (size_t)nb_h * block_bytes(qgate);
    const size_t rowb_up   = (size_t)nb_h * block_bytes(qup);
    const size_t rowb_down = (size_t)nb_ff * block_bytes(qdown);
    void* xq = aligned_alloc(64, (size_t)nb_h * sizeof(block_q8_K));
    void* gxq = aligned_alloc(64, (size_t)n_experts * nb_ff * sizeof(block_q8_K));
    float* gated = (float*)aligned_alloc(64, (size_t)n_experts * n_ff * sizeof(float));
    float* down = (float*)aligned_alloc(64, (size_t)n_experts * h * sizeof(float));
    if (!xq || !gxq || !gated || !down) { free(xq); free(gxq); free(gated); free(down); return; }
    quantize_q8_K_avx2(x, xq, h);
    const block_q8_K* xqp = static_cast<const block_q8_K*>(xq);
    #pragma omp parallel
    {
        #pragma omp for schedule(static)
        for (int i = 0; i < n_experts * n_ff; ++i) {
            const int e = i / n_ff, r = i % n_ff;
            float g = row_dot_type(qgate, gate_p[e] + (size_t)r * rowb_gate, nb_h, xqp);
            float u = row_dot_type(qup,   up_p[e]   + (size_t)r * rowb_up,   nb_h, xqp);
            gated[i] = (g / (1.0f + expf(-g))) * u;
        }
        #pragma omp for schedule(static)
        for (int i = 0; i < n_experts * nb_ff; ++i) {
            quantize_q8_K_avx2(gated + (size_t)(i / nb_ff) * n_ff + (size_t)(i % nb_ff) * QK_K,
                               (char*)gxq + (size_t)i * sizeof(block_q8_K), QK_K);
        }
        #pragma omp for schedule(static)
        for (int i = 0; i < n_experts * h; ++i) {
            const int e = i / h, j = i % h;
            down[i] = row_dot_type(qdown, down_p[e] + (size_t)j * rowb_down, nb_ff,
                                   reinterpret_cast<const block_q8_K*>(
                                       (const char*)gxq + (size_t)e * nb_ff * sizeof(block_q8_K)));
        }
        #pragma omp for schedule(static)
        for (int j = 0; j < h; ++j) {
            float acc = out[j];
            for (int e = 0; e < n_experts; ++e) acc += weights[e] * down[(size_t)e * h + j];
            out[j] = acc;
        }
    }
    free(xq); free(gxq); free(gated); free(down);
}
