// kernels/tests/parity_main.cpp — T1.10: harness parity kernel vs referensi CPU.
// Build: lihat kernels/CMakeLists.txt (target `parity`).
#include "pascal_sm61.h"
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <string>
#include <cstring>
#include <random>
#include <vector>

struct block_q8_0 { __half d; int8_t qs[32]; };
struct block_q4_0 { __half d; uint8_t qs[16]; };
struct block_q8_1 { float d; float s; int8_t qs[32]; };
static_assert(sizeof(block_q8_0) == PASCAL_Q8_0_BLOCK_BYTES, "q8_0 34B");
static_assert(sizeof(block_q8_1) == PASCAL_Q8_1_BLOCK_BYTES, "q8_1 40B");

static int g_fail = 0;
static void report(const char* name, bool ok, double err, const char* unit) {
    std::printf("%-28s %-4s  err=%.3e %s\n", name, ok ? "PASS" : "FAIL", err, unit);
    if (!ok) ++g_fail;
}

static void quantize_q8_0_ref(const float* w, block_q8_0* out, int n) {
    for (int b = 0; b < n / 32; ++b) {
        const float* src = w + b * 32;
        float amax = 0.f;
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(src[i]));
        float d = amax / 127.f;
        float inv = d != 0.f ? 1.f / d : 0.f;
        out[b].d = __float2half(d);
        for (int i = 0; i < 32; ++i) {
            int q = (int)lrintf(src[i] * inv);
            out[b].qs[i] = (int8_t)(q < -127 ? -127 : (q > 127 ? 127 : q));
        }
    }
}

static void test_matvec(PascalContext* ctx, int k) {
    const int n_out = 512, kb = k / 32;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> w((size_t)n_out * k), x((size_t)4 * k);
    for (auto& v : w) v = nd(rng);
    for (auto& v : x) v = nd(rng) * 0.7f;

    std::vector<block_q8_0> wq((size_t)n_out * kb);
    for (int r = 0; r < n_out; ++r) quantize_q8_0_ref(&w[(size_t)r * k], &wq[(size_t)r * kb], k);

    uint64_t d_w = 0, d_x = 0, d_y = 0;
    if (pascal_malloc(ctx, wq.size() * sizeof(block_q8_0), &d_w) != PASCAL_OK ||
        pascal_malloc(ctx, (size_t)4 * k * sizeof(block_q8_1), &d_x) != PASCAL_OK ||
        pascal_malloc(ctx, (size_t)4 * n_out * sizeof(float), &d_y) != PASCAL_OK) {
        std::printf("alloc gagal: %s\n", pascal_last_error(ctx));
        report("matvec_alloc", false, 0, "");
        return;
    }
    pascal_copy_h2d_sync(ctx, d_w, wq.data(), wq.size() * sizeof(block_q8_0));

    for (int m = 1; m <= 4; ++m) {
        pascal_copy_h2d_sync(ctx, d_x, x.data(), (size_t)m * k * sizeof(float));
        if (pascal_quantize_act_q8_1(ctx, d_x, d_x, m, k) != PASCAL_OK) {
            std::printf("quantize gagal: %s\n", pascal_last_error(ctx));
            report("quantize", false, 0, "");
            return;
        }
        if (pascal_linear_q8_0_dp4a(ctx, d_w, d_x, d_y, m, n_out, k, 0) != PASCAL_OK) {
            std::printf("matvec gagal: %s\n", pascal_last_error(ctx));
            report("matvec", false, 0, "");
            return;
        }
        pascal_stream_sync(ctx, 0);
        std::vector<float> y((size_t)m * n_out);
        pascal_copy_d2h_sync(ctx, y.data(), d_y, y.size() * sizeof(float));

        // referensi: dequant penuh (bobot + aktivasi) lalu dot fp32
        double max_rel = 0, norm_diff = 0, norm_ref = 0;
        for (int r = 0; r < n_out; ++r) {
            for (int mm = 0; mm < m; ++mm) {
                double acc = 0;
                for (int b = 0; b < kb; ++b) {
                    const block_q8_0& wb = wq[(size_t)r * kb + b];
                    float wd = __half2float(wb.d);
                    const float* xb = &x[(size_t)mm * k + b * 32];
                    float amax = 0.f;
                    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(xb[i]));
                    float xd = amax / 127.f, inv = xd != 0.f ? 1.f / xd : 0.f;
                    for (int i = 0; i < 32; ++i) {
                        int q = (int)lrintf(xb[i] * inv);
                        q = q < -127 ? -127 : (q > 127 ? 127 : q);
                        acc += (double)(wb.qs[i] * wd) * (q * xd);
                    }
                }
                double got = y[(size_t)mm * n_out + r];
                double diff = fabs(got - acc);
                norm_diff += diff * diff;
                norm_ref += acc * acc;
                double rel = fabs(acc) > 1e-6 ? diff / fabs(acc) : diff;
                if (rel > max_rel) max_rel = rel;
            }
        }
        double cos = 1.0 - norm_diff / (norm_ref + 1e-12);
        char name[64];
        std::snprintf(name, sizeof(name), "matvec_dp4a M=%d K=%d", m, k);
        report(name, cos > 0.9999, cos, "cosine");
        pascal_copy_h2d_sync(ctx, d_x, x.data(), (size_t)m * k * sizeof(float));  // pulihkan f32
    }
    pascal_free(ctx, d_w);
    pascal_free(ctx, d_y);
}

static void test_rmsnorm(PascalContext* ctx) {
    const int rows = 4, dim = 1024;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t)rows * dim), w(dim), ref((size_t)rows * dim);
    for (auto& v : x) v = nd(rng);
    for (auto& v : w) v = 0.5f + 0.5f * fabsf(nd(rng));
    const float eps = 1e-6f;
    for (int r = 0; r < rows; ++r) {
        double ss = 0;
        for (int i = 0; i < dim; ++i) ss += (double)x[(size_t)r * dim + i] * x[(size_t)r * dim + i];
        float scale = 1.f / sqrtf((float)(ss / dim) + eps);
        for (int i = 0; i < dim; ++i) ref[(size_t)r * dim + i] = x[(size_t)r * dim + i] * scale * w[i];
    }
    uint64_t dx = 0, dw = 0, dy = 0;
    pascal_malloc(ctx, x.size() * 4, &dx);
    pascal_malloc(ctx, w.size() * 4, &dw);
    pascal_malloc(ctx, x.size() * 4, &dy);
    pascal_copy_h2d_sync(ctx, dx, x.data(), x.size() * 4);
    pascal_copy_h2d_sync(ctx, dw, w.data(), w.size() * 4);
    PascalStatus st = pascal_rmsnorm(ctx, dx, dw, dy, rows, dim, eps, 0);
    pascal_stream_sync(ctx, 0);
    std::vector<float> got(x.size());
    pascal_copy_d2h_sync(ctx, got.data(), dy, x.size() * 4);
    double maxrel = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        double rel = fabs(got[i] - ref[i]) / (fabs(ref[i]) + 1e-6);
        maxrel = fmax(maxrel, rel);
    }
    report("rmsnorm", st == PASCAL_OK && maxrel < 1e-4, maxrel, "max_rel");
    pascal_free(ctx, dx); pascal_free(ctx, dw); pascal_free(ctx, dy);
}


// ---------- T1.3: prefill (wide-dequant + cublasSgemm) ----------
static void test_prefill(PascalContext* ctx) {
    const int n_out = 256, k = 1024, m = 32, kb = k / 32;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> w((size_t)n_out * k), x((size_t)m * k);
    for (auto& v : w) v = nd(rng);
    for (auto& v : x) v = nd(rng) * 0.5f;

    std::vector<block_q8_0> wq((size_t)n_out * kb);
    for (int r = 0; r < n_out; ++r) quantize_q8_0_ref(&w[(size_t)r * k], &wq[(size_t)r * kb], k);

    const uint64_t scratch_bytes = 64ull << 20;
    uint64_t d_w = 0, d_x = 0, d_y = 0, d_s = 0;
    pascal_malloc(ctx, wq.size() * sizeof(block_q8_0), &d_w);
    pascal_malloc(ctx, x.size() * 4, &d_x);
    pascal_malloc(ctx, (size_t)m * n_out * 4, &d_y);
    pascal_malloc(ctx, scratch_bytes, &d_s);
    pascal_copy_h2d_sync(ctx, d_w, wq.data(), wq.size() * sizeof(block_q8_0));
    pascal_copy_h2d_sync(ctx, d_x, x.data(), x.size() * 4);

    PascalStatus st = pascal_linear_prefill_f32(ctx, d_w, d_x, d_y, d_s, scratch_bytes, m, n_out, k, 0);
    pascal_stream_sync(ctx, 0);
    std::vector<float> y((size_t)m * n_out);
    pascal_copy_d2h_sync(ctx, y.data(), d_y, y.size() * 4);

    // Referensi fp64. max_rel diukur hanya untuk elemen yang tidak mengalami kanibalisasi
    // (|ref| > 1% rms): selisih FP32 pada elemen mendekati nol tidak bermakna.
    std::vector<double> ref((size_t)m * n_out);
    double num = 0, den = 0;
    for (int r = 0; r < n_out; ++r) {
        for (int mm = 0; mm < m; ++mm) {
            double acc = 0;
            for (int b = 0; b < kb; ++b) {
                const block_q8_0& wb = wq[(size_t)r * kb + b];
                float wd = __half2float(wb.d);
                for (int i = 0; i < 32; ++i)
                    acc += (double)(wb.qs[i] * wd) * x[(size_t)mm * k + b * 32 + i];
            }
            ref[(size_t)mm * n_out + r] = acc;
            double got = y[(size_t)mm * n_out + r];
            num += (got - acc) * (got - acc);
            den += acc * acc;
        }
    }
    const double rms = sqrt(den / (double)(m * n_out));
    double maxrel = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (fabs(ref[i]) < 0.01 * rms) continue;
        double rel = fabs(y[i] - ref[i]) / fabs(ref[i]);
        if (rel > maxrel) maxrel = rel;
    }
    report("prefill_sgemm M=32", st == PASCAL_OK && num / (den + 1e-12) < 1e-6, num / (den + 1e-12), "cos_err");
    report("prefill_maxrel", st == PASCAL_OK && maxrel < 2e-4, maxrel, "max_rel");
    pascal_free(ctx, d_w); pascal_free(ctx, d_x); pascal_free(ctx, d_y); pascal_free(ctx, d_s);
}

// ---------- T1.6: paged attention KV Q8_0 / Q4_0 ----------
struct KvHost {
    std::vector<block_q8_0> q8;
    std::vector<block_q4_0> q4;
};

static void cpu_quant_block(const float* s, bool q8, block_q8_0* o8, block_q4_0* o4) {
    float amax = 0.f;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(s[i]));
    if (q8) {
        float d = amax / 127.f, inv = d != 0.f ? 1.f / d : 0.f;
        o8->d = __float2half(d);
        for (int i = 0; i < 32; ++i) {
            int q = (int)lrintf(s[i] * inv);
            o8->qs[i] = (int8_t)(q < -127 ? -127 : (q > 127 ? 127 : q));
        }
    } else {
        float d = amax / 8.f, inv = d != 0.f ? 1.f / d : 0.f;  // sama dengan kernel (ggml: max / -8)
        o4->d = __float2half(d);
        int8_t q[32];
        for (int i = 0; i < 32; ++i) {
            int x = (int)lrintf(s[i] * inv);
            q[i] = (int8_t)(x < -8 ? -8 : (x > 7 ? 7 : x));
        }
        for (int i = 0; i < 16; ++i) o4->qs[i] = (uint8_t)((q[i] + 8) | ((q[i + 16] + 8) << 4));
    }
}

static void test_attn(PascalContext* ctx, bool q8) {
    const int n_heads = 4, n_kv_heads = 2, head_dim = 128, page_tokens = 32;
    const int kv_len = q8 ? 5000 : 100;  // Q8: lewati batas tile lama 4096
    const int n_pages = (kv_len + page_tokens - 1) / page_tokens;
    const int nblocks = head_dim / 32;
    const int block_bytes = q8 ? 34 : 18;
    const size_t page_bytes = (size_t)page_tokens * n_kv_heads * nblocks * block_bytes;

    std::mt19937 rng(q8 ? 11 : 12);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> kh((size_t)kv_len * n_kv_heads * head_dim), vh(kh.size()), q((size_t)n_heads * head_dim);
    for (auto& v : kh) v = nd(rng);
    for (auto& v : vh) v = nd(rng);
    for (auto& v : q) v = nd(rng);

    // referensi: kuantisasi CPU identik + attention fp64
    std::vector<float> kdq(kh.size()), vdq(vh.size());
    for (int t = 0; t < kv_len; ++t)
        for (int h = 0; h < n_kv_heads; ++h)
            for (int b = 0; b < nblocks; ++b) {
                size_t off = ((size_t)t * n_kv_heads + h) * head_dim + b * 32;
                block_q8_0 o8{}; block_q4_0 o4{};
                cpu_quant_block(&kh[off], q8, &o8, &o4);
                block_q8_0 o8v{}; block_q4_0 o4v{};
                cpu_quant_block(&vh[off], q8, &o8v, &o4v);
                for (int i = 0; i < 32; ++i) {
                    if (q8) {
                        kdq[off + i] = __half2float(o8.d) * o8.qs[i];
                        vdq[off + i] = __half2float(o8v.d) * o8v.qs[i];
                    } else {
                        int nk = (i < 16) ? (o4.qs[i] & 0xF) : (o4.qs[i - 16] >> 4);
                        int nv = (i < 16) ? (o4v.qs[i] & 0xF) : (o4v.qs[i - 16] >> 4);
                        kdq[off + i] = __half2float(o4.d) * (nk - 8);
                        vdq[off + i] = __half2float(o4v.d) * (nv - 8);
                    }
                }
            }

    // Referensi Q8 memakai q terkuantisasi identik kernel jalur cepat
    // (per blok-32: d=amax/127, qi=round(q/d) clamp ±127, dequant qi*d
    // float) — membandingkan kernel berkuaantisasi-q melawan referensi
    // FP32 mengukur error inheren algoritma, bukan bug kernel.
    std::vector<float> qdq = q;
    if (q8) {
        for (int h = 0; h < n_heads; ++h)
            for (int b = 0; b < nblocks; ++b) {
                size_t off = (size_t)h * head_dim + b * 32;
                float amax = 0.f;
                for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(q[off + i]));
                float d = amax / 127.f, inv = d != 0.f ? 1.f / d : 0.f;
                for (int i = 0; i < 32; ++i) {
                    int qi = (int)lrintf(q[off + i] * inv);
                    qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
                    qdq[off + i] = (float)qi * d;
                }
            }
    }

    uint64_t dk = 0, dv = 0, dkt = 0, dvt = 0, dq = 0, dout = 0;
    pascal_malloc(ctx, (size_t)n_pages * page_bytes, &dk);
    pascal_malloc(ctx, (size_t)n_pages * page_bytes, &dv);
    pascal_malloc(ctx, n_pages * sizeof(PascalDevRef), &dkt);
    pascal_malloc(ctx, n_pages * sizeof(PascalDevRef), &dvt);
    pascal_malloc(ctx, q.size() * 4, &dq);
    pascal_malloc(ctx, q.size() * 4, &dout);

    std::vector<PascalDevRef> tab(n_pages);
    for (int i = 0; i < n_pages; ++i) {
        tab[i] = PascalDevRef{dk + (uint64_t)i * page_bytes, (uint32_t)page_bytes, 0};
    }
    pascal_copy_h2d_sync(ctx, dkt, tab.data(), tab.size() * sizeof(PascalDevRef));
    for (int i = 0; i < n_pages; ++i) {
        tab[i] = PascalDevRef{dv + (uint64_t)i * page_bytes, (uint32_t)page_bytes, 0};
    }
    pascal_copy_h2d_sync(ctx, dvt, tab.data(), tab.size() * sizeof(PascalDevRef));

    uint64_t dkh = 0, dvh = 0;
    pascal_malloc(ctx, kh.size() * 4, &dkh);
    pascal_malloc(ctx, vh.size() * 4, &dvh);
    pascal_copy_h2d_sync(ctx, dkh, kh.data(), kh.size() * 4);
    pascal_copy_h2d_sync(ctx, dvh, vh.data(), vh.size() * 4);
    pascal_kv_quantize(ctx, dkh, dkt, kv_len, n_kv_heads, head_dim, page_tokens, q8 ? 1 : 0, 0);
    pascal_kv_quantize(ctx, dvh, dvt, kv_len, n_kv_heads, head_dim, page_tokens, q8 ? 1 : 0, 0);
    pascal_copy_h2d_sync(ctx, dq, q.data(), q.size() * 4);

    PascalKvView view{};
    view.k_page_table_va = dkt; view.v_page_table_va = dvt;
    view.n_pages = n_pages; view.page_tokens = page_tokens;
    view.n_kv_heads = n_kv_heads; view.n_heads = n_heads; view.head_dim = head_dim;
    view.kv_len = kv_len; view.q8_0 = q8 ? 1 : 0;
    const float scale = 1.f / sqrtf((float)head_dim);
    PascalStatus st = pascal_attn_decode_f32(ctx, dq, &view, dout, scale, 0);
    pascal_stream_sync(ctx, 0);
    std::vector<float> out((size_t)n_heads * head_dim);
    pascal_copy_d2h_sync(ctx, out.data(), dout, out.size() * 4);

    std::vector<double> ref((size_t)n_heads * head_dim, 0.0);
    const int group = n_heads / n_kv_heads;
    for (int h = 0; h < n_heads; ++h) {
        const int kvh = h / group;
        std::vector<double> sc(kv_len);
        double mx = -1e30;
        for (int p = 0; p < kv_len; ++p) {
            double a = 0;
            for (int i = 0; i < head_dim; ++i)
                a += (double)qdq[(size_t)h * head_dim + i] * kdq[((size_t)p * n_kv_heads + kvh) * head_dim + i];
            sc[p] = a * scale;
            if (sc[p] > mx) mx = sc[p];
        }
        double sum = 0;
        for (int p = 0; p < kv_len; ++p) { sc[p] = exp(sc[p] - mx); sum += sc[p]; }
        for (int p = 0; p < kv_len; ++p) sc[p] /= sum;
        for (int d = 0; d < head_dim; ++d) {
            double a = 0;
            for (int p = 0; p < kv_len; ++p)
                a += sc[p] * vdq[((size_t)p * n_kv_heads + kvh) * head_dim + d];
            ref[(size_t)h * head_dim + d] = a;
        }
    }
    double num = 0, den = 0, maxrel = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double diff = out[i] - ref[i];
        num += diff * diff; den += ref[i] * ref[i];
    }
    const double rms = sqrt(den / (double)ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        if (fabs(ref[i]) < 0.01 * rms) continue;
        double rel = fabs(out[i] - ref[i]) / fabs(ref[i]);
        if (rel > maxrel) maxrel = rel;
    }
    report(q8 ? "attn_paged Q8_0 GQA" : "attn_paged Q4_0 GQA", st == PASCAL_OK && num / (den + 1e-12) < 1e-5,
           num / (den + 1e-12), "cos_err");
    report(q8 ? "attn Q8_0 maxrel" : "attn Q4_0 maxrel", maxrel < (q8 ? 1e-3 : 5e-3), maxrel, "max_rel");

    pascal_free(ctx, dk); pascal_free(ctx, dv); pascal_free(ctx, dkt); pascal_free(ctx, dvt);
    pascal_free(ctx, dq); pascal_free(ctx, dout); pascal_free(ctx, dkh); pascal_free(ctx, dvh);
}


// ---------- T1.4: router top-k ----------
static void test_router(PascalContext* ctx, int mode) {
    const int n_tokens = 8, n_experts = 60, k = 6;
    std::mt19937 rng(mode ? 21 : 20);
    std::normal_distribution<float> nd(0.f, 2.f);
    std::vector<float> lg((size_t)n_tokens * n_experts);
    for (auto& v : lg) v = nd(rng);
    // baris terakhir sengaja dibuat banyak nilai kembar untuk menguji tie-break
    for (int e = 0; e < n_experts; ++e) lg[(size_t)(n_tokens - 1) * n_experts + e] = (e % 7 == 0) ? 5.f : 0.f;

    uint64_t d_lg = 0, d_idx = 0, d_w = 0;
    pascal_malloc(ctx, lg.size() * 4, &d_lg);
    pascal_malloc(ctx, (size_t)n_tokens * k * 4, &d_idx);
    pascal_malloc(ctx, (size_t)n_tokens * k * 4, &d_w);
    pascal_copy_h2d_sync(ctx, d_lg, lg.data(), lg.size() * 4);

    PascalStatus st = pascal_router_topk(ctx, d_lg, d_idx, d_w, n_tokens, n_experts, k, mode, 1, 0, 0);
    pascal_stream_sync(ctx, 0);
    std::vector<int> idx((size_t)n_tokens * k);
    std::vector<float> w((size_t)n_tokens * k);
    pascal_copy_d2h_sync(ctx, idx.data(), d_idx, idx.size() * 4);
    pascal_copy_d2h_sync(ctx, w.data(), d_w, w.size() * 4);

    // referensi CPU: semantik sama persis (fp64 untuk skor, tie-break indeks kecil)
    std::vector<double> p((size_t)n_experts);
    int bad = 0;
    double wrel = 0;
    for (int t = 0; t < n_tokens; ++t) {
        const float* row = &lg[(size_t)t * n_experts];
        if (mode == 0) {
            double mx = -1e30, sum = 0;
            for (int e = 0; e < n_experts; ++e) mx = std::max(mx, (double)row[e]);
            for (int e = 0; e < n_experts; ++e) { p[e] = exp((double)row[e] - mx); sum += p[e]; }
            for (int e = 0; e < n_experts; ++e) p[e] /= sum;
        } else {
            for (int e = 0; e < n_experts; ++e) p[e] = 1.0 / (1.0 + exp(-(double)row[e]));
        }
        std::vector<char> used(n_experts, 0);
        std::vector<int> ri(k);
        std::vector<double> rw(k);
        double wsum = 0;
        for (int j = 0; j < k; ++j) {
            int best = -1; double bv = -1e30;
            for (int e = 0; e < n_experts; ++e) if (!used[e] && p[e] > bv) { bv = p[e]; best = e; }
            ri[j] = best; rw[j] = bv; used[best] = 1; wsum += bv;
        }
        for (int j = 0; j < k; ++j) {
            rw[j] /= wsum;
            if (idx[(size_t)t * k + j] != ri[j]) ++bad;
            double got = w[(size_t)t * k + j];
            wrel = std::max(wrel, fabs(got - rw[j]) / (std::max(fabs(rw[j]), 1e-9)));
        }
    }
    char name[64];
    std::snprintf(name, sizeof(name), "router_topk %s", mode ? "sigmoid" : "softmax");
    report(name, st == PASCAL_OK && bad == 0 && wrel < 1e-5, (double)bad * 1e3 + wrel, "badidx*1e3+wrel");

    // determinisme: panggilan kedua harus memberi indeks identik
    std::vector<int> idx2((size_t)n_tokens * k);
    pascal_router_topk(ctx, d_lg, d_idx, d_w, n_tokens, n_experts, k, mode, 1, 0, 0);
    pascal_stream_sync(ctx, 0);
    pascal_copy_d2h_sync(ctx, idx2.data(), d_idx, idx2.size() * 4);
    report(mode ? "router determinisme(sig)" : "router determinisme(sm)",
           idx2 == idx, 0.0, "mismatch");
    pascal_free(ctx, d_lg); pascal_free(ctx, d_idx); pascal_free(ctx, d_w);
}

// ---------- T1.5: RoPE ----------
static void test_rope(PascalContext* ctx, int style, int rope_dim, int pos_offset) {
    const int n_tokens = 33, n_heads = 4, head_dim = 128;
    const int half = rope_dim / 2;
    const float base = 10000.f;
    std::mt19937 rng(rope_dim + style * 100 + pos_offset);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t)n_tokens * n_heads * head_dim);
    for (auto& v : x) v = nd(rng);
    std::vector<float> invf(half);
    for (int i = 0; i < half; ++i) {
        double f = 1.0 / std::pow((double)base, (double)(2 * i) / (double)rope_dim);
        invf[i] = (float)f;
    }

    uint64_t d_x = 0, d_f = 0;
    pascal_malloc(ctx, x.size() * 4, &d_x);
    pascal_malloc(ctx, half * 4, &d_f);
    pascal_copy_h2d_sync(ctx, d_x, x.data(), x.size() * 4);
    pascal_copy_h2d_sync(ctx, d_f, invf.data(), half * 4);

    PascalRopeParams p{};
    p.n_heads = n_heads; p.head_dim = head_dim; p.rope_dim = rope_dim;
    p.style = style; p.pos_offset = pos_offset;
    PascalStatus st = pascal_rope_f32(ctx, d_x, d_f, &p, n_tokens, 0);
    pascal_stream_sync(ctx, 0);
    std::vector<float> got(x.size());
    pascal_copy_d2h_sync(ctx, got.data(), d_x, got.size() * 4);

    double maxrel = 0, maxabs = 0;
    for (int t = 0; t < n_tokens; ++t) {
        for (int h = 0; h < n_heads; ++h) {
            const float* src = &x[((size_t)t * n_heads + h) * head_dim];
            float* dst = &got[((size_t)t * n_heads + h) * head_dim];
            for (int i = 0; i < half; ++i) {
                float ang = (float)(t + pos_offset) * invf[i];
                double s = std::sin((double)ang), c = std::cos((double)ang);
                int i0 = (style == 0) ? i : (2 * i);
                int i1 = (style == 0) ? (i + half) : (2 * i + 1);
                double e0 = (double)src[i0] * c - (double)src[i1] * s;
                double e1 = (double)src[i1] * c + (double)src[i0] * s;
                const double d0 = (double)dst[i0] - e0;
                const double d1 = (double)dst[i1] - e1;
                maxabs = std::max(maxabs, std::fabs(d0));
                maxabs = std::max(maxabs, std::fabs(d1));
                if (std::fabs(e0) > 1e-3) maxrel = std::max(maxrel, std::fabs(d0) / std::fabs(e0));
                if (std::fabs(e1) > 1e-3) maxrel = std::max(maxrel, std::fabs(d1) / std::fabs(e1));
            }
            for (int d = rope_dim; d < head_dim; ++d)  // partial: sisa tak tersentuh
                maxabs = std::max(maxabs, std::fabs((double)dst[d] - (double)src[d]));
        }
    }
    char name[64];
    std::snprintf(name, sizeof(name), "rope %s rope=%d off=%d", style ? "gptj" : "neox", rope_dim, pos_offset);
    report(name, st == PASCAL_OK && maxrel < 1e-6 && maxabs < 1e-6, maxrel, "max_rel");
    pascal_free(ctx, d_x); pascal_free(ctx, d_f);
}

static bool g_all = false;

static void test_sampler(PascalContext* ctx) {
    const int n_vocab = 4096;
    std::mt19937 rng(77);
    std::normal_distribution<float> nd(0.f, 3.f);
    std::vector<float> lg((size_t)n_vocab);
    for (auto& v : lg) v = nd(rng);
    // paksa satu puncak jelas untuk uji greedy
    lg[1234] = 20.f;
    uint64_t d_lg = 0;
    pascal_malloc(ctx, lg.size() * 4, &d_lg);
    pascal_copy_h2d_sync(ctx, d_lg, lg.data(), lg.size() * 4);

    auto run_seq = [&](uint32_t seed, unsigned steps, std::vector<int>& out) {
        out.clear();
        for (unsigned s = 0; s < steps; ++s) {
            PascalSampleParams p{};
            p.temperature = 0.8f; p.top_k = 40; p.top_p = 0.9f; p.min_p = 0.02f;
            p.seed = seed; p.step = s;
            int tok = -1;
            if (pascal_sample_host(ctx, d_lg, &p, n_vocab, &tok) != PASCAL_OK) { tok = -1; }
            out.push_back(tok);
        }
    };
    std::vector<int> a, b, c;
    run_seq(12345u, 1000, a);
    run_seq(12345u, 1000, b);
    run_seq(999u, 1000, c);  // catatan: buffer ini berpuncak di 1234 -> semua undian jatuh ke 1234
    bool in_range = true;
    for (int t : a) if (t < 0 || t >= n_vocab) in_range = false;
    report("sampler seed sama 1000 lk", a == b && in_range, 0.0, "mismatch");
    // uji distribusi pada buffer TANPA puncak buatan (kalau ada puncak, semua undian identik)
    std::vector<float> plain((size_t)n_vocab);
    for (auto& v : plain) v = nd(rng);
    uint64_t d_plain = 0;
    pascal_malloc(ctx, plain.size() * 4, &d_plain);
    pascal_copy_h2d_sync(ctx, d_plain, plain.data(), plain.size() * 4);
    auto run_plain = [&](uint32_t seed, unsigned steps) {
        std::vector<int> out;
        for (unsigned s = 0; s < steps; ++s) {
            PascalSampleParams p{};
            p.temperature = 1.0f; p.top_k = 0; p.top_p = 1.f; p.min_p = 0.f;
            p.seed = seed; p.step = s;
            int tok = -1;
            pascal_sample_host(ctx, d_plain, &p, n_vocab, &tok);
            out.push_back(tok);
        }
        return out;
    };
    const auto p1 = run_plain(12345u, 1000);
    const auto p2 = run_plain(12345u, 1000);
    const auto p3 = run_plain(999u, 1000);
    const auto p4 = run_plain(999u, 1000);
    report("sampler deterministik(seed)", p1 == p2 && p3 == p4, 0.0, "mismatch");
    report("sampler seed beda", p1 != p3, 0.0, "identik(tidak diharapkan)");
    pascal_free(ctx, d_plain);

    // greedy == argmax host == argmax device
    PascalSampleParams g{};
    g.temperature = 0.f; g.top_k = 0; g.top_p = 1.f; g.min_p = 0.f; g.seed = 0; g.step = 0;
    int tok_g = -1;
    pascal_sample_host(ctx, d_lg, &g, n_vocab, &tok_g);
    uint64_t d_out = 0;
    pascal_malloc(ctx, 4, &d_out);
    pascal_argmax_f32(ctx, d_lg, d_out, n_vocab, 0);
    pascal_stream_sync(ctx, 0);
    int tok_dev = -1;
    pascal_copy_d2h_sync(ctx, &tok_dev, d_out, 4);
    report("greedy=argmax=1234", tok_g == 1234 && tok_dev == 1234, (double)tok_g, "token");

    // top-k=1 harus selalu memilih token dengan prob tertinggi
    PascalSampleParams k1{};
    k1.temperature = 1.0f; k1.top_k = 1; k1.top_p = 1.f; k1.min_p = 0.f; k1.seed = 5; k1.step = 0;
    int tok_k1 = -1;
    pascal_sample_host(ctx, d_lg, &k1, n_vocab, &tok_k1);
    report("top_k=1 -> argmax", tok_k1 == 1234, (double)tok_k1, "token");
    pascal_free(ctx, d_lg); pascal_free(ctx, d_out);
}

static void test_kv_roundtrip(PascalContext* ctx) {
    const int n_tokens = 96, n_kv_heads = 2, head_dim = 128, page_tokens = 32;
    const int n_pages = (n_tokens + page_tokens - 1) / page_tokens;
    const int nblocks = head_dim / 32;
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> kv((size_t)n_tokens * n_kv_heads * head_dim);
    for (auto& v : kv) v = nd(rng);

    for (int q8 = 0; q8 < 2; ++q8) {
        const size_t page_bytes = (size_t)page_tokens * n_kv_heads * nblocks * (q8 ? 34 : 18);
        uint64_t d_pages = 0, d_tab = 0, d_src = 0, d_out = 0;
        pascal_malloc(ctx, (size_t)n_pages * page_bytes, &d_pages);
        pascal_malloc(ctx, n_pages * sizeof(PascalDevRef), &d_tab);
        pascal_malloc(ctx, kv.size() * 4, &d_src);
        pascal_malloc(ctx, kv.size() * 4, &d_out);
        std::vector<PascalDevRef> tab(n_pages);
        for (int i = 0; i < n_pages; ++i)
            tab[i] = PascalDevRef{d_pages + (uint64_t)i * page_bytes, (uint32_t)page_bytes, 0};
        pascal_copy_h2d_sync(ctx, d_tab, tab.data(), tab.size() * sizeof(PascalDevRef));
        pascal_copy_h2d_sync(ctx, d_src, kv.data(), kv.size() * 4);
        pascal_kv_quantize(ctx, d_src, d_tab, n_tokens, n_kv_heads, head_dim, page_tokens, q8, 0);
        pascal_kv_dequant(ctx, d_tab, d_out, n_tokens, n_kv_heads, head_dim, page_tokens, q8, 0);
        pascal_stream_sync(ctx, 0);
        std::vector<float> back(kv.size());
        pascal_copy_d2h_sync(ctx, back.data(), d_out, back.size() * 4);
        double num = 0, den = 0;
        for (size_t i = 0; i < kv.size(); ++i) {
            double e = (double)back[i] - kv[i];
            num += e * e;
            den += (double)kv[i] * kv[i];
        }
        const double rel = std::sqrt(num / den);
        // Q4_0 rel_rms ~9% adalah batas teoretis 4-bit (step d = amax/8, ~0.1 sigma), bukan bug
    report(q8 ? "kv roundtrip Q8_0" : "kv roundtrip Q4_0", rel < (q8 ? 1e-2 : 1.1e-1), rel, "rel_rms");
        pascal_free(ctx, d_pages); pascal_free(ctx, d_tab); pascal_free(ctx, d_src); pascal_free(ctx, d_out);
    }
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--all") g_all = true;
    PascalContext* ctx = nullptr;
    if (pascal_ctx_create(&ctx) != PASCAL_OK) { std::printf("ctx gagal: %s\n", pascal_last_error(ctx)); return 1; }
    PascalDeviceCaps caps;
    pascal_query_device_caps(ctx, &caps);
    std::printf("device sm_%d%d vmm=%d granule=%llu vram_free=%llu MiB\n", caps.sm_major, caps.sm_minor,
                caps.vmm_supported, (unsigned long long)caps.granularity_bytes,
                (unsigned long long)(caps.vram_free_bytes >> 20));
    if (caps.sm_major != 6 || caps.sm_minor != 1) { std::printf("WARN: bukan sm_61\n"); }

    const int ks_quick[] = {2048};
    const int ks_all[] = {2048, 3072, 4096, 6144, 8192, 9216};
    if (g_all) { for (int k : ks_all) test_matvec(ctx, k); }
    else { for (int k : ks_quick) test_matvec(ctx, k); }
    test_rmsnorm(ctx);
    test_prefill(ctx);
    test_attn(ctx, true);
    test_attn(ctx, false);
    test_router(ctx, 0);
    test_router(ctx, 1);
    test_rope(ctx, 0, 128, 0);
    test_rope(ctx, 0, 64, 500);
    test_rope(ctx, 1, 128, 0);
    test_sampler(ctx);
    test_kv_roundtrip(ctx);

    pascal_ctx_destroy(ctx);
    std::printf("%s (%d gagal)\n", g_fail ? "RESULT: FAIL" : "RESULT: PASS", g_fail);
    return g_fail ? 1 : 0;
}
