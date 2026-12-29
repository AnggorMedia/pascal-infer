#ifndef PASCAL_SM61_H
#define PASCAL_SM61_H
/* ============================================================================
 * pascal_sm61.h — C-ABI tunggal antara Rust (pascal-inferd) dan library
 * kernel CUDA sm_61. Lihat docs/02-SM61-KERNEL-AND-FFI-SPEC.md.
 *
 * Aturan:
 *  - Semua alokasi VRAM dikelola Rust (pascal-mem). Kernel library TIDAK
 *    memanggil cudaMalloc besar di jalur request.
 *  - Alamat selalu device VA (uint64_t) supaya mode VMM dan mode fallback slab
 *    identik bagi kernel.
 *  - Tidak ada tipe C++ di header ini.
 * ========================================================================== */
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    PASCAL_OK = 0,
    PASCAL_ERR_INVALID = 1,
    PASCAL_ERR_CUDA = 2,
    PASCAL_ERR_OOM = 3,
    PASCAL_ERR_UNSUPPORTED = 4,
    PASCAL_ERR_INTERNAL = 5,
} PascalStatus;

/* ---------------- 1. Konteks & kapabilitas ---------------- */

typedef struct PascalContext PascalContext;

typedef struct {
    int32_t  vmm_supported;
    uint64_t granularity_bytes;      /* 2 MiB di P4000 */
    uint64_t vram_free_bytes;
    uint64_t vram_total_bytes;
    int32_t  sm_major, sm_minor;     /* harus 6, 1 */
    int32_t  max_shared_mem_optin;   /* 49152 di sm_61 */
    int32_t  concurrent_kernels;
} PascalDeviceCaps;

typedef struct {
    uint64_t va;      /* device virtual address yang dipakai kernel */
    uint32_t bytes;   /* ukuran region; 0 = abaikan */
    uint32_t flags;   /* bit0 SHARED_ALIAS, bit1 PINNED_SCRATCH */
} PascalDevRef;

#define PASCAL_DEVR_ALIASED 1u
#define PASCAL_DEVR_SCRATCH 2u

PascalStatus pascal_ctx_create(PascalContext** out);
PascalStatus pascal_ctx_destroy(PascalContext* ctx);
PascalStatus pascal_query_device_caps(PascalContext* ctx, PascalDeviceCaps* out_caps);
const char*  pascal_last_error(PascalContext* ctx);
const char*  pascal_version_string(void);

/* ---------------- 2. VMM arena (dipakai pascal-mem) ---------------- */

PascalStatus pascal_vmm_reserve_va(PascalContext* ctx, uint64_t bytes, uint64_t* out_va);
PascalStatus pascal_vmm_create_and_map(PascalContext* ctx, uint64_t va, uint64_t bytes, uint64_t* out_handle);
PascalStatus pascal_vmm_map_existing(PascalContext* ctx, uint64_t va, uint64_t bytes, uint64_t handle);
PascalStatus pascal_vmm_unmap(PascalContext* ctx, uint64_t va, uint64_t bytes);
PascalStatus pascal_vmm_release(PascalContext* ctx, uint64_t handle);
PascalStatus pascal_vmm_free_va(PascalContext* ctx, uint64_t va, uint64_t bytes);
PascalStatus pascal_vmm_set_access(PascalContext* ctx, uint64_t va, uint64_t bytes);

/* Alokasi biasa (fallback slab / scratch kecil). */
PascalStatus pascal_malloc(PascalContext* ctx, uint64_t bytes, uint64_t* out_va);
PascalStatus pascal_free(PascalContext* ctx, uint64_t va);

/* Pinned host memory (portable). Wajib untuk H2D/D2H async berkecepatan penuh. */
PascalStatus pascal_host_alloc(PascalContext* ctx, uint64_t bytes, void** out_ptr);
PascalStatus pascal_host_free(PascalContext* ctx, void* ptr);

/* ---------------- 3. Memcpy async ---------------- */
/* stream_id: 0 = compute, 1 = H2D, 2 = D2H */
PascalStatus pascal_memcpy_h2d_async(PascalContext* ctx, int stream_id, uint64_t dst_va,
                                     const void* src_h, uint64_t bytes);
PascalStatus pascal_memcpy_d2h_async(PascalContext* ctx, int stream_id, void* dst_h,
                                     uint64_t src_va, uint64_t bytes);
PascalStatus pascal_stream_sync(PascalContext* ctx, int stream_id);
PascalStatus pascal_stream_sync_all(PascalContext* ctx);
/* Sinkronisasi seluruh device (dipakai bench; kernel saat ini berjalan di legacy default stream). */
PascalStatus pascal_device_sync(PascalContext* ctx);

/* ---------------- 4. Kuantisasi aktivasi (Q8_1) ---------------- */
/* Layout: 32 elemen per blok, {float d; float s; int8 qs[32];} = 40 byte. */
#define PASCAL_Q8_1_BLOCK_ELEMS 32
#define PASCAL_Q8_1_BLOCK_BYTES 40
#define PASCAL_Q8_0_BLOCK_ELEMS 32
#define PASCAL_Q8_0_BLOCK_BYTES 34

PascalStatus pascal_quantize_act_q8_1(PascalContext* ctx, uint64_t x_f32_va, uint64_t x_q8_1_va,
                                      int32_t n_tokens, int32_t k_dim);

/* ---------------- 5. Linear Q8_0 x Q8_1 via __dp4a (decode M<=4) ---------------- */
/* y[m,k_out] = sum_k W[k_out,k] * x[m,k]  (W Q8_0, x Q8_1) */
PascalStatus pascal_linear_q8_0_dp4a(PascalContext* ctx, uint64_t w_q8_0_va, uint64_t x_q8_1_va,
                                     uint64_t y_f32_va, int32_t m_rows, int32_t n_out, int32_t k_dim,
                                     int stream_id);

/* ---------------- 5b. Prefill: wide-dequant -> FP32 scratch -> cublasSgemm ---------------- */
/* y[m,n_out] = x[m,k] * W[n_out,k]^T ; W Q8_0, x FP32. `scratch_f32_va` dipakai untuk
 * menampung W terdequant sebagian (tile), sehingga besarannya menentukan tile. */
PascalStatus pascal_dequant_q8_0_f32(PascalContext* ctx, uint64_t w_q8_0_va, uint64_t out_f32_va,
                                     int64_t n_elems, int stream_id);

PascalStatus pascal_linear_prefill_f32(PascalContext* ctx, uint64_t w_q8_0_va, uint64_t x_f32_va,
                                       uint64_t y_f32_va, uint64_t scratch_f32_va,
                                       uint64_t scratch_bytes, int32_t m, int32_t n_out,
                                       int32_t k_dim, int stream_id);

/* ---------------- 5c. Linear terkuantisasi (banyak tipe GGML) x aktivasi FP32 ---------------- */
/* y[slice,m,row] = sum_k W_slice[row,k] * X[m,k]  (W tipe qtype sesuai enum GGML; X FP32).
 * n_slices > 1 dipakai untuk expert MoE terpilih; w_va/x_va boleh berupa device VA
 * array uint64_t[n_slices] (w_is_table/x_is_table = 1) atau pointer tunggal. */
PascalStatus pascal_linear_quant_f32(PascalContext* ctx, uint64_t w_va, uint64_t x_va,
                                     uint64_t y_f32_va, int32_t qtype, int32_t n_slices,
                                     int32_t m_rows, int32_t n_out, int32_t k_dim,
                                     int32_t w_is_table, int32_t x_is_table, int32_t stream_id);

/* ---------------- 5d. Linear terkuantisasi x aktivasi Q8_1 (jalur __dp4a) ---------------- */
/* y[slice,m,row] = sum_k W[row,k] * X[m,k]; X dalam format Q8_1 (blok 32 elemen, 40 B). */
PascalStatus pascal_linear_quant_q8_1(PascalContext* ctx, uint64_t w_va, uint64_t x_q8_1_va,
                                      uint64_t y_f32_va, int32_t qtype, int32_t n_slices,
                                      int32_t m_rows, int32_t n_out, int32_t k_dim,
                                      int32_t w_is_table, int32_t x_is_table, int32_t stream_id);

/* ---------------- 6. Attention paged decode (KV Q8_0 / Q4_0) ---------------- */
typedef struct {
    uint64_t k_page_table_va;  /* array PascalDevRef[n_pages] di device */
    uint64_t v_page_table_va;
    int32_t  n_pages;
    int32_t  page_tokens;      /* 32 */
    int32_t  n_kv_heads;
    int32_t  n_heads;          /* boleh > n_kv_heads (GQA) */
    int32_t  head_dim;         /* 128 */
    int32_t  kv_len;           /* token valid */
    int32_t  q8_0;             /* 1=Q8_0 (34 B/blok), 0=Q4_0 (18 B/blok) */
    int32_t  window;           /* jendela SWA; 0 = atensi penuh */
    uint64_t sink_va;          /* f32[n_heads] logit sink per head; 0 = tanpa sink */
} PascalKvView;

/* q: [n_heads, head_dim] f32; out: [n_heads, head_dim] f32. */
PascalStatus pascal_attn_decode_f32(PascalContext* ctx, uint64_t q_f32_va, const PascalKvView* view,
                                    uint64_t out_f32_va, float scale, int stream_id);

/* Kuantisasi K/V f32 [kv_len, n_kv_heads, head_dim] -> halaman terkuantisasi. */
PascalStatus pascal_kv_quantize(PascalContext* ctx, uint64_t src_f32_va, uint64_t page_table_va,
                                int32_t n_tokens, int32_t n_kv_heads, int32_t head_dim,
                                int32_t page_tokens, int32_t q8_0, int stream_id);
/* Seperti pascal_kv_quantize tetapi menulis mulai posisi token `tok_start` pada halaman. */
PascalStatus pascal_kv_quantize_at(PascalContext* ctx, uint64_t src_f32_va, uint64_t page_table_va,
                                   int32_t n_tokens, int32_t tok_start, int32_t n_kv_heads,
                                   int32_t head_dim, int32_t page_tokens, int32_t q8_0, int stream_id);

/* Operasi decode/MoE tambahan (decode_ops.cu) */
PascalStatus pascal_silu_mul(PascalContext* ctx, uint64_t a_va, uint64_t b_va, uint64_t y_va,
                             int32_t n, int stream_id);
PascalStatus pascal_gelu_erf_mul(PascalContext* ctx, uint64_t a_va, uint64_t b_va, uint64_t y_va,
                                 int32_t n, int stream_id);
PascalStatus pascal_gelu_tanh_mul(PascalContext* ctx, uint64_t a_va, uint64_t b_va, uint64_t y_va,
                                  int32_t n, int stream_id);
PascalStatus pascal_swiglu_oai_mul(PascalContext* ctx, uint64_t a_va, uint64_t b_va, uint64_t y_va,
                                   int32_t n, int stream_id);
PascalStatus pascal_shortconv(PascalContext* ctx, uint64_t inproj_va, uint64_t convw_va,
                              uint64_t state_va, uint64_t y_va, int32_t n_tokens,
                              int32_t h, int32_t K, int32_t stream_id);
PascalStatus pascal_moe_combine(PascalContext* ctx, uint64_t out_va, uint64_t partial_va,
                                uint64_t weights_va, int32_t k, int32_t dim, float scale,
                                int stream_id);
PascalStatus pascal_linear_f32(PascalContext* ctx, uint64_t w_f32_va, uint64_t x_f32_va,
                               uint64_t y_f32_va, int32_t m, int32_t n_out, int32_t k_dim,
                               int stream_id);

/* ---------------- 6b. Router MoE (top-k) ---------------- */
/* logits: [n_tokens, n_experts] f32. out_idx: [n_tokens, k] i32, out_w: [n_tokens, k] f32.
 * mode 0 = softmax atas seluruh expert (Mixtral/Qwen), bias_va = gate_inp_b ditambahkan ke logit.
 * mode 1 = sigmoid per expert. mode 2 = sigmoid + bias_va sebagai exp_probs_b:
 * bias ditambahkan ke probabilitas HANYA untuk seleksi top-k, bobot tetap sigmoid murni.
 * normalize=1 -> bobot top-k dinormalisasi ulang agar berjumlah 1.
 * Tie-break: expert dengan indeks LEBIH KECIL menang (deterministik).
 * Gate shared-expert DeepSeek = panggil dengan n_experts=1, k=1, mode=1. */
PascalStatus pascal_gemv_f32(PascalContext* ctx, uint64_t w_f32_va, uint64_t x_f32_va,
                                    uint64_t y_f32_va, int32_t n_out, int32_t k_dim, int stream_id);
PascalStatus pascal_router_topk(PascalContext* ctx, uint64_t logits_f32, uint64_t out_idx,
                                           uint64_t out_w, int32_t n_tokens, int32_t n_experts, int32_t k,
                                           int32_t mode, int32_t normalize, uint64_t bias_va, int stream_id);
PascalStatus pascal_router_softmax_experts(PascalContext* ctx, uint64_t inout_f32_va, int32_t n_tokens,
                                           int32_t n_experts, int stream_id);

/* ---------------- 6c. RoPE ---------------- */
typedef struct {
    int32_t n_heads;
    int32_t head_dim;
    int32_t rope_dim;   /* <= head_dim (partial rotary) */
    int32_t style;      /* 0 = NeoX (pasangan i, i+rope_dim/2), 1 = GPT-J (pasangan 2i, 2i+1) */
    int32_t pos_offset; /* posisi token pertama (mis. len KV saat decode) */
} PascalRopeParams;

/* inv_freq: [rope_dim/2] f32 = 1/base^(2i/rope_dim) (boleh diskalakan untuk YaRN/linear).
 * x: [n_tokens, n_heads, head_dim] f32, dirotasi in-place pada `rope_dim` dim pertama. */
PascalStatus pascal_rope_f32(PascalContext* ctx, uint64_t x_f32_va, uint64_t inv_freq_f32_va,
                             const PascalRopeParams* p, int32_t n_tokens, int stream_id);

/* ---------------- 6d. KV dequant (debug/verifikasi + jalur ekspor) ---------------- */
PascalStatus pascal_kv_dequant(PascalContext* ctx, uint64_t page_table_va, uint64_t dst_f32_va,
                               int32_t n_tokens, int32_t n_kv_heads, int32_t head_dim,
                               int32_t page_tokens, int32_t q8_0, int stream_id);

/* ---------------- 6e. Sampler ---------------- */
typedef struct {
    float temperature;  /* <= 0 -> greedy (argmax, tie -> indeks terkecil) */
    int32_t top_k;      /* <= 0 atau >= vocab -> nonaktif */
    float top_p;        /* >= 1 -> nonaktif */
    float min_p;        /* <= 0 -> nonaktif (relatif terhadap prob maksimum) */
    uint32_t seed;
    uint64_t step;      /* nomor langkah; (seed, step) -> RNG deterministik */
} PascalSampleParams;

/* Sampling dilakukan di host: vocab 151k x 4 B = 600 KB per token (~0,2 ms lewat PCIe),
 * dan determinisme jauh lebih mudah dijamin dibanding atomic/sort di device. */
PascalStatus pascal_sample_host(PascalContext* ctx, uint64_t logits_f32_va,
                                const PascalSampleParams* p, int32_t n_vocab, int32_t* out_token);

/* Argmax di device (dipakai bila temperature <= 0 dan untuk cek cepat). */
PascalStatus pascal_argmax_f32(PascalContext* ctx, uint64_t logits_f32_va, uint64_t out_i32_va,
                               int32_t n_vocab, int stream_id);

/* ---------------- 7. Utilitas kernel ---------------- */
PascalStatus pascal_rmsnorm(PascalContext* ctx, uint64_t x_va, uint64_t w_va, uint64_t y_va,
                            int32_t n_rows, int32_t n_dim, float eps, int stream_id);

PascalStatus pascal_add_inplace(PascalContext* ctx, uint64_t a_va, uint64_t b_va, int32_t n, int stream_id);
PascalStatus pascal_scale_inplace(PascalContext* ctx, uint64_t a_va, float scale, int32_t n, int stream_id);
PascalStatus pascal_mul_vec_inplace(PascalContext* ctx, uint64_t a_va, uint64_t w_va, int32_t n, int stream_id);

/* Skalar -> device (dipakai sampler/suhu). */
PascalStatus pascal_copy_h2d_sync(PascalContext* ctx, uint64_t dst_va, const void* src_h, uint64_t bytes);
PascalStatus pascal_copy_d2h_sync(PascalContext* ctx, void* dst_h, uint64_t src_va, uint64_t bytes);

/* ---------------- VMM tambahan (T3.2 pascal-mem) ---------------- */
/* Sisa VRAM fisik saat ini (cuMemGetInfo) — dipakai pagar anti-OOM sebelum cuMemCreate. */
PascalStatus pascal_mem_get_info(PascalContext* ctx, uint64_t* out_free, uint64_t* out_total);
/* Tulis satu byte berulang ke device (cuMemsetD8) — untuk uji tulis-baca chunk. */
PascalStatus pascal_memset_d8(PascalContext* ctx, uint64_t va, uint32_t value, uint64_t bytes);


/* ---------------- 6f. Recurrent SSM (Gated DeltaNet) decode ---------------- */
typedef struct {
    uint64_t qkv_va;          /* [conv_channels] f32, in: proyeksi mentah; di-overwrite conv+SiLU */
    uint64_t z_gate_va;       /* [inner_size] f32 (attn_gate) */
    uint64_t beta_va;         /* [n_v_heads] f32 raw (sigmoid di kernel) */
    uint64_t alpha_va;        /* [n_v_heads] f32 raw */
    uint64_t conv_w_va;       /* [conv_channels * conv_k] f32 */
    uint64_t conv_state_va;   /* [conv_channels * (conv_k-1)] f32, mutable */
    uint64_t a_va;            /* [n_v_heads] f32 */
    uint64_t dt_bias_va;      /* [n_v_heads] f32 */
    uint64_t norm_va;         /* [state_dim] f32 */
    uint64_t rec_state_va;    /* [n_v_heads * state_dim * state_dim] f32, mutable */
    uint64_t out_va;          /* [inner_size] f32; siap untuk ssm_out linear */
    int32_t conv_channels;
    int32_t key_dim;
    int32_t n_k_heads;
    int32_t n_v_heads;
    int32_t state_dim;
    int32_t conv_k;
    float eps;
    int32_t gate_sigmoid;  /* 1: gerbang norm akhir = sigmoid(z) (qwen4exp); 0: silu(z) */
    int32_t stream_id;
} PascalSsmParams;

PascalStatus pascal_ssm_decode(PascalContext* ctx, const PascalSsmParams* p);

/* Split q_full per head: [n_heads][2*head_dim] -> q[n_heads*hd], gate[n_heads*hd]. */
PascalStatus pascal_qgate_split(PascalContext* ctx, uint64_t src_va, uint64_t q_va,
                                uint64_t gate_va, int32_t n_heads, int32_t head_dim,
                                int32_t stream_id);
/* a[i] *= sigmoid(g[i]) */
PascalStatus pascal_sigmoid_mul_inplace(PascalContext* ctx, uint64_t a_va, uint64_t g_va,
                                        int32_t n, int32_t stream_id);

/* ---------------- 6g. Hyper-connection (qwen4exp) ----------------
 * Stream residual xhc berlayout [n_tokens][hc][dim]. Mixer satu blok:
 *   xn      = pascal_hc_norm: RMSNorm per stream dengan bobot per stream
 *   li      = down(xn) -> [lr (+hc)]
 *   lo,inj  = pascal_hc_lo_inj: lo = silu(li[0..lr]/hc), inj = li[lr..]/hc
 *   gate    = up(lo) -> [hc*dim]
 *   out     = pascal_hc_gate_mean: mean_s xn_s * sigmoid(gate_s)
 *   combine = pascal_hc_combine: xhc_s += 2*sigmoid(inj_s) * out_block
 */
PascalStatus pascal_hc_norm(PascalContext* ctx, uint64_t xhc_va, uint64_t norm_va,
                            uint64_t out_va, int32_t n_tokens, int32_t hc, int32_t dim,
                            float eps, int32_t stream_id);
PascalStatus pascal_hc_lo_inj(PascalContext* ctx, uint64_t li_va, uint64_t lo_va,
                              uint64_t inj_va, int32_t lr, int32_t hc, int32_t stream_id);
PascalStatus pascal_hc_gate_mean(PascalContext* ctx, uint64_t xn_va, uint64_t gate_va,
                                 uint64_t out_va, int32_t hc, int32_t dim, int32_t stream_id);
PascalStatus pascal_hc_combine(PascalContext* ctx, uint64_t xhc_va, uint64_t y_va,
                               uint64_t inj_va, int32_t hc, int32_t dim, int32_t stream_id);
/* Versi batched (layout [n_tokens][...]) untuk continuous batching. */
PascalStatus pascal_hc_lo_inj_b(PascalContext* ctx, uint64_t li_va, uint64_t lo_va,
                                uint64_t inj_va, int32_t lr, int32_t hc, int32_t n_tokens, int32_t stream_id);
PascalStatus pascal_hc_gate_mean_b(PascalContext* ctx, uint64_t xn_va, uint64_t gate_va,
                                   uint64_t out_va, int32_t hc, int32_t dim, int32_t n_tokens, int32_t stream_id);
PascalStatus pascal_hc_combine_b(PascalContext* ctx, uint64_t xhc_va, uint64_t y_va,
                                 uint64_t inj_va, int32_t hc, int32_t dim, int32_t n_tokens, int32_t stream_id);
/* Fusi: norm per-stream langsung + kuantisasi Q8_1 (xn f32 dan xq keduanya ditulis). */
PascalStatus pascal_hc_norm_q(PascalContext* ctx, uint64_t xhc_va, uint64_t norm_va,
                              uint64_t xn_va, uint64_t xq_va, int32_t n_tokens, int32_t hc,
                              int32_t dim, float eps, int32_t stream_id);
/* Fusi: lo=silu(li/hc) (+f32) + inj + kuantisasi Q8_1 dari lo. lo_va boleh 0. */
PascalStatus pascal_rows_copy(PascalContext* ctx, uint64_t src_va, int32_t src_stride,
                                uint64_t dst_va, int32_t dst_stride,
                                uint64_t src_idx_va, uint64_t dst_idx_va,
                                int32_t n_rows, int32_t row_bytes, int32_t stream_id);
PascalStatus pascal_moe_combine_b(PascalContext* ctx, uint64_t out_va, uint64_t partial_va,
                                  uint64_t weights_va, int32_t n_tokens, int32_t k,
                                  int32_t dim, float scale, int32_t stream_id);
PascalStatus pascal_hc_lo_inj_q(PascalContext* ctx, uint64_t li_va, uint64_t lo_va,
                                uint64_t xq_va, uint64_t inj_va, int32_t lr, int32_t hc,
                                int32_t n_tokens, int32_t stream_id);

/* ---------------- 6h. Batched decode (Gate-5) ----------------
 * Semua varian "_b" memproses batch_m baris sesi dalam SATU launch per
 * kernel (grid.y / grid.z = baris batch). batch_m <= 16 (slot_ids dst.[16]).
 * Pointer state per sesi dibaca dari array VA device yang diindeks slot
 * sesi (slot_ids[b]) — dibangun sekali di engine saat muat model. */
typedef struct {
    uint64_t qkv_va;          /* baris 0; baris b di qkv_va + b*qkv_row_stride (elemen f32) */
    int32_t  qkv_row_stride;  /* elemen: fused_qkv ? conv+inner : conv_channels */
    uint64_t z_va;            /* baris 0 (sudah termasuk offset conv bila fused) */
    int32_t  z_row_stride;    /* elemen: fused_qkv ? conv+inner : inner */
    uint64_t beta_va;         /* baris 0 */
    int32_t  beta_row_stride; /* elemen: fused_ba ? 2*n_v_heads : n_v_heads */
    uint64_t alpha_va;        /* baris 0 (fused_ba: == beta_va, alpha di offset alpha_off) */
    int32_t  alpha_off;       /* elemen dari awal baris beta/alpha: fused_ba ? n_v_heads : 0 */
    uint64_t conv_w_va;
    uint64_t conv_ptrs_va;    /* uint64_t[n_slots]: VA state conv per sesi (layer ini) */
    uint64_t a_va;
    uint64_t dt_bias_va;
    uint64_t norm_va;
    uint64_t rec_ptrs_va;     /* uint64_t[n_slots]: VA state recurrent per sesi (layer ini) */
    uint64_t out_va;          /* baris 0 */
    int32_t  out_row_stride;  /* elemen: inner */
    int32_t  conv_channels;
    int32_t  key_dim;
    int32_t  n_k_heads;
    int32_t  n_v_heads;
    int32_t  state_dim;
    int32_t  conv_k;
    float    eps;
    int32_t  gate_sigmoid;
    int32_t  batch_m;
    int32_t  slot_ids[16];
    int32_t  stream_id;
} PascalSsmBatchParams;

/* Semantik identik pascal_ssm_decode per baris; state tiap sesi diperbarui
 * di VA-nya sendiri. z/beta/alpha dibaca per baris batch. */
PascalStatus pascal_ssm_decode_b(PascalContext* ctx, const PascalSsmBatchParams* p);

typedef struct {
    uint64_t k_ptrs_va;       /* uint64_t[n_slots]: VA tabel halaman K per sesi */
    uint64_t v_ptrs_va;       /* uint64_t[n_slots]: VA tabel halaman V per sesi */
    int32_t  n_heads;
    int32_t  n_kv_heads;
    int32_t  head_dim;
    int32_t  page_tokens;
    int32_t  q8_0;
    float    scale;
    int32_t  batch_m;
    int32_t  slot_ids[16];
    int32_t  kv_lens[16];     /* kv_len per baris batch */
    int32_t  stream_id;
    int32_t  window;          /* jendela SWA; 0 = atensi penuh */
    uint64_t sink_va;          /* f32[n_heads] logit sink per head; 0 = tanpa sink */
} PascalAttnBatchParams;

/* q/out layout [batch_m][n_heads][head_dim] f32 contiguous. */
PascalStatus pascal_attn_decode_b(PascalContext* ctx, uint64_t q_f32_va, uint64_t out_f32_va,
                                  const PascalAttnBatchParams* p);

typedef struct {
    uint64_t table_ptrs_va;   /* uint64_t[n_slots]: VA tabel halaman per sesi */
    int32_t  n_kv_heads;
    int32_t  head_dim;
    int32_t  page_tokens;
    int32_t  q8_0;
    int32_t  batch_m;
    int32_t  slot_ids[16];
    int32_t  poss[16];        /* tok_start per baris batch */
    int32_t  stream_id;
} PascalKvQBatchParams;

/* src layout [batch_m][n_kv_heads][head_dim]; satu token per baris. */
PascalStatus pascal_kv_quantize_b(PascalContext* ctx, uint64_t src_f32_va,
                                  const PascalKvQBatchParams* p);

typedef struct {
    int32_t n_heads;
    int32_t head_dim;
    int32_t rope_dim;
    int32_t style;
    int32_t batch_m;
    int32_t poss[16];
    int32_t stream_id;
} PascalRopeBatchParams;

/* x layout [batch_m][n_heads][head_dim], in-place, posisi per baris. */
PascalStatus pascal_rope_f32_b(PascalContext* ctx, uint64_t x_f32_va, uint64_t inv_freq_f32_va,
                               const PascalRopeBatchParams* p);

/* Seperti pascal_qgate_split tetapi untuk batch_m baris contiguous:
 * src:[batch][n_heads][2*hd], q/gate:[batch][n_heads*hd]. */
PascalStatus pascal_qgate_split_b(PascalContext* ctx, uint64_t src_va, uint64_t q_va,
                                  uint64_t gate_va, int32_t n_heads, int32_t head_dim,
                                  int32_t batch_m, int32_t stream_id);

/* y[b, o] = sum_k W[o,k] * X[b,k]; W:[n_out,k] f32, X:[batch_m,k], y:[batch_m,n_out]. */
PascalStatus pascal_gemv_f32_b(PascalContext* ctx, uint64_t w_f32_va, uint64_t x_f32_va,
                               uint64_t y_f32_va, int32_t n_out, int32_t k_dim, int32_t y_stride,
                               int32_t batch_m, int32_t stream_id);

#ifdef __cplusplus
}
#endif
#endif /* PASCAL_SM61_H */
