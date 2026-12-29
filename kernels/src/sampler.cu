// kernels/src/sampler.cu — T1.8: sampler deterministik (temp / top-k / top-p / min-p).
//
// Keputusan desain: sampling dijalankan di HOST. Alasannya bukan kemalasan:
//  * top-p butuh kumulatif terurut; di device ini berarti sort 151k elemen per token atau
//    histogram+atomic yang urutan penjumlahannya tidak deterministik -> token bisa berbeda
//    untuk seed yang sama. Kontrak kita "seed sama => token sama" harus keras.
//  * biayanya 600 KB salinan per token (~0,2 ms pada PCIe 3.0 x16) sementara budget 50 ms/token
//    pada target 20 t/s. Sinkronisasi per token toh sudah dilakukan untuk streaming token.
// Bila kelak sampling device diperlukan, syaratnya: penjumlahan berurutan deterministik.
#include "pascal_sm61.h"
#include "pascal_internal.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

struct Cand {
    float p;
    int idx;
};

extern "C" PascalStatus pascal_sample_host(PascalContext* c, uint64_t logits_dev,
                                           const PascalSampleParams* sp, int32_t n_vocab,
                                           int32_t* out_token) {
    if (!c || !logits_dev || !sp || !out_token || n_vocab <= 0) return PASCAL_ERR_INVALID;

    // 1. salin logits ke host
    std::vector<float> lg((size_t)n_vocab);
    if (pascal_copy_d2h_sync(c, lg.data(), logits_dev, (size_t)n_vocab * sizeof(float)) != PASCAL_OK)
        return PASCAL_ERR_CUDA;

    // 2. greedy
    if (sp->temperature <= 0.f) {
        int best = 0;
        for (int i = 1; i < n_vocab; ++i)
            if (lg[i] > lg[best]) best = i;  // '>' -> indeks kecil menang saat sama
        *out_token = best;
        return PASCAL_OK;
    }

    // 3. softmax dengan temperature
    const float invT = 1.f / sp->temperature;
    float mx = lg[0];
    for (int i = 1; i < n_vocab; ++i) mx = std::max(mx, lg[i]);
    std::vector<Cand> cand((size_t)n_vocab);
    double sum = 0;
    for (int i = 0; i < n_vocab; ++i) {
        double v = std::exp((double)((lg[i] - mx) * invT));
        cand[(size_t)i].p = (float)v;
        cand[(size_t)i].idx = i;
        sum += v;
    }
    if (!(sum > 0)) {  // jaga-jaga (NaN pada logits)
        *out_token = 0;
        return PASCAL_ERR_INVALID;
    }
    for (auto& x : cand) x.p = (float)(x.p / sum);

    // 4. top-k: total order (p desc, idx asc) supaya hasil tidak bergantung implementasi sort
    auto cmp = [](const Cand& a, const Cand& b) {
        if (a.p != b.p) return a.p > b.p;
        return a.idx < b.idx;
    };
    if (sp->top_k > 0 && sp->top_k < n_vocab) {
        std::nth_element(cand.begin(), cand.begin() + sp->top_k, cand.end(), cmp);
        cand.resize((size_t)sp->top_k);
    }
    std::sort(cand.begin(), cand.end(), cmp);

    // 5. min-p (relatif terhadap prob terbesar setelah top-k)
    if (sp->min_p > 0.f && !cand.empty()) {
        const float thr = sp->min_p * cand[0].p;
        size_t keep = 0;
        while (keep < cand.size() && cand[keep].p >= thr) ++keep;
        if (keep > 0) cand.resize(keep);
    }

    // 6. top-p (nucleus) atas kandidat tersisa
    if (sp->top_p > 0.f && sp->top_p < 1.f) {
        double cum = 0, tot = 0;
        for (auto& x : cand) tot += x.p;
        size_t keep = cand.size();
        for (size_t i = 0; i < cand.size(); ++i) {
            cum += cand[i].p;
            if (cum / (tot > 0 ? tot : 1.0) >= sp->top_p) { keep = i + 1; break; }
        }
        if (keep > 0) cand.resize(keep);
    }

    // 7. renormalisasi + undian
    double tot = 0;
    for (auto& x : cand) tot += x.p;
    const uint64_t st = splitmix64((uint64_t)sp->seed * 0x9E3779B97F4A7C15ULL +
                                   sp->step * 0xD1B54A32D192ED03ULL);
    const uint64_t rng = splitmix64(st);
    const double u = (double)(rng >> 40) * (1.0 / 16777216.0);  // 24 bit
    double acc = 0;
    int chosen = cand.empty() ? 0 : cand[0].idx;
    for (auto& x : cand) {
        acc += x.p / tot;
        chosen = x.idx;
        if (u < acc) break;
    }
    *out_token = chosen;
    return PASCAL_OK;
}

__global__ void argmax_kernel(const float* __restrict__ x, int* __restrict__ out, int n) {
    __shared__ float bv[256];
    __shared__ int bi[256];
    float lv = -INFINITY;
    int li = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = x[i];
        if (v > lv) { lv = v; li = i; }  // '>' -> indeks kecil menang
    }
    bv[threadIdx.x] = lv;
    bi[threadIdx.x] = li;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) {
            float ov = bv[threadIdx.x + st];
            int oi = bi[threadIdx.x + st];
            if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) {
                bv[threadIdx.x] = ov;
                bi[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = bi[0];
}

extern "C" PascalStatus pascal_argmax_f32(PascalContext* c, uint64_t logits, uint64_t out_i32,
                                          int32_t n_vocab, int stream_id) {
    if (!c || !logits || !out_i32 || n_vocab <= 0) return PASCAL_ERR_INVALID;
    argmax_kernel<<<1, 256, 0, pstream(c, stream_id)>>>((const float*)logits, (int*)out_i32, n_vocab);
    return cudaGetLastError() == cudaSuccess ? PASCAL_OK : PASCAL_ERR_CUDA;
}
