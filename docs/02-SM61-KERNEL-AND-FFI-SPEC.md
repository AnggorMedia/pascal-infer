> **Historical design document (December 2025, Indonesian body).** Predates the production architecture in docs/10-12; retained for provenance. Current documentation: README.md and docs/10-12.

# 02 — Spesifikasi Kernel CUDA 12 `sm_61`, CPU AVX2, dan Kontrak FFI

Dokumen ini mendefinisikan batas eksak antara **Rust Runtime** dan **Native Compute Library (`libpascal_sm61`)** beserta aturan implementasi kernel khusus chip **GP104 Pascal `sm_61` (Quadro P4000)** dan CPU **Intel Core i5-8400T (AVX2)**.

---

## 1. Profil Mikroarsitektur GP104 (`sm_61`) & Aturan Kompilasi

### 1.1 Fakta Hardware Quadro P4000 yang Mengatur Desain Kernel
| Parameter GP104 (`sm_61`) | Nilai Fisik | Aturan Kernel Wajib |
|---|---|---|
| Streaming Multiprocessors (SM) | `14 SM` × `128 CUDA Cores` = `1.792 Cores` | Grid launch decode harus kelipatan/memenuhi `>= 28–56 blocks` agar seluruh 14 SM sibuk penuh. |
| Register File per SM | `65.536` × 32-bit (`256 KiB` / SM) | Kernel `__dp4a` matvec idealnya memakai `<= 64 registers/thread` (occupancy `>= 50%` = 1024 threads/SM). |
| Shared Memory per SM | `96 KiB` per SM (maks `48 KiB` per threadblock di `sm_61` standar) | Jangan alokasikan `> 48 KiB` dynamic shared memory per block! (`>48 KiB` baru didukung mulai Volta `sm_70`). |
| Instruksi INT8 Native | `dp4a.s32.s32` (`__dp4a`) — 1/4 rate per FP32 core × 4 MAC = **4x throughput FP32 (~21,2 TOPS)** | Jalur utama semua perkalian matriks-vektor (`M = 1..16`) pada bobot terkuantisasi. |
| Instruksi FP32 Native | `ffma` — **~5,3 TFLOPS** | Jalur utama akumulator, RoPE, RMSNorm, Softmax, DeltaNet state, dan `cublasSgemm` prefill. |
| Instruksi FP16 / BF16 / Tensor Core | FP16 = **1:64 rate (`0,08 TFLOPS`)**; BF16 = **Tidak Ada**; Tensor Core = **Tidak Ada** | `half` / `__nv_bfloat16` **hanya** boleh dipakai sebagai format penyimpanan memori (dikonversi ke `float` di register via `__half2float` / bit-shift `bf16<<16`). Dilarang keras berhitung dalam `half2` atau memanggil `cublasHgemm`! |
| Anotasi Parameter Kernel | `__grid_constant__` **DITOLAK** `< sm_70` | Bungkus dengan makro `#if __CUDA_ARCH__ >= 700` atau hilangkan sama sekali. |

### 1.2 Flag Kompilasi Wajib (`kernels/CMakeLists.txt`)
- **Compiler CUDA:** `/bin/nvcc` (CUDA 12.4 native CT 102) atau CUDA 12.9 (`nvidia/cuda:12.9.1-devel-ubuntu24.04`).
- **NVCC Flags:**
  ```cmake
  set(CMAKE_CUDA_ARCHITECTURES 61)
  set(CMAKE_CUDA_STANDARD 17)
  add_compile_options(
    $<$<COMPILE_LANGUAGE:CUDA>:
      -O3
      --use_fast_math
      -gencode=arch=compute_61,code=sm_61
      -Xptxas=-v
      -DSTRATA_EXPERIMENTAL_SM60=1
      -DPASCAL_SM61_ONLY=1
    >
  )
  ```
  *(Catatan: periksa `--use_fast_math` pada kernel Softmax/DeltaNet; untuk numerik sensitif seperti `deltanet_ssm.cu` dan `rms_norm`, gunakan intrinsik presisi eksplisit `__fdividef` atau matikan `--use_fast_math` per-file agar tidak terjadi drift NaN pada konteks 32K).*
- **CXX Host Flags (i5-8400T Coffee Lake):**
  ```cmake
  add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:
      -O3 -mavx2 -mfma -mf16c -mbmi2 -fno-math-errno -pthread
    >
  )
  # DILARANG KERAS: -mavx512f, -mavx512bw, -mavxvnni (langsung SIGILL di i5-8400T!)
  ```
- **Linker Guard terhadap Bug Dual-`libcuda.so` CT 102:**
  ```cmake
  set(CMAKE_BUILD_RPATH "/usr/lib/x86_64-linux-gnu")
  set(CMAKE_INSTALL_RPATH "/usr/lib/x86_64-linux-gnu")
  set(CMAKE_SKIP_BUILD_RPATH FALSE)
  ```

---

## 2. Kontrak C-ABI (`kernels/include/pascal_sm61.h`)

Seluruh komunikasi antara Rust (`crates/pascal-kernels-ffi`) dan C/CUDA melewati satu header `extern "C"` yang bebas exception C++ dan bebas alokasi tersembunyi.

```c
#ifndef PASCAL_SM61_H
#define PASCAL_SM61_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    PASCAL_OK = 0,
    PASCAL_ERR_CUDA = 1,
    PASCAL_ERR_CUBLAS = 2,
    PASCAL_ERR_INVALID_ARG = 3,
    PASCAL_ERR_UNSUPPORTED_QUANT = 4,
    PASCAL_ERR_ARCH_MISMATCH = 5,
    PASCAL_ERR_SHARED_MEM_LIMIT = 6,
} PascalStatus;

/* Selaras dengan GGML type ID + ekstensi GSQ/Ternary di koleksi /root/models */
typedef enum {
    PASCAL_DTYPE_F32     = 0,
    PASCAL_DTYPE_F16     = 1,
    PASCAL_DTYPE_Q4_0    = 2,
    PASCAL_DTYPE_Q8_0    = 8,
    PASCAL_DTYPE_Q2_K    = 10,
    PASCAL_DTYPE_Q3_K    = 11,
    PASCAL_DTYPE_Q4_K    = 12,
    PASCAL_DTYPE_Q5_K    = 13,
    PASCAL_DTYPE_Q6_K    = 14,
    PASCAL_DTYPE_Q8_1    = 15,
    PASCAL_DTYPE_IQ2_XXS = 16,
    PASCAL_DTYPE_IQ2_XS  = 17,
    PASCAL_DTYPE_IQ3_XXS = 18,
    PASCAL_DTYPE_IQ2_S   = 22,
    PASCAL_DTYPE_IQ3_S   = 21,
    PASCAL_DTYPE_IQ4_NL  = 20,
    PASCAL_DTYPE_IQ4_XS  = 23,
    PASCAL_DTYPE_BF16    = 30,
    PASCAL_DTYPE_TQ2_0   = 35, /* Ternary-Bonsai 27B Q2_0 */
    PASCAL_DTYPE_GSQ_RCO = 64, /* GSQ-RCO layout (Qwen4 / Inkling) */
} PascalDType;

typedef struct PascalContext PascalContext;

typedef struct {
    int device_id;                  /* 0 (Quadro P4000) */
    int cpu_worker_threads;         /* Default: 4 pada 4-core CT, 5 pada 6-core CT */
    size_t scratch_dequant_bytes;   /* Mis. 128 MiB buffer FP32 di VRAM untuk cublasSgemm */
    void* scratch_dequant_d;        /* Dialokasikan oleh Rust Slab Broker! */
} PascalInitConfig;

/* 1. Lifecycle & Sinkronisasi Stream */
PascalStatus pascal_ctx_create(const PascalInitConfig* cfg, PascalContext** out_ctx);
void         pascal_ctx_destroy(PascalContext* ctx);

/* Stream IDs: 0 = Compute Utama, 1 = Async H2D DMA, 2 = Async D2H DMA */
PascalStatus pascal_memcpy_async(PascalContext* ctx, int stream_id,
                                 void* dst, const void* src, size_t nbytes, int kind_h2d_d2h_d2d);
PascalStatus pascal_stream_record_wait(PascalContext* ctx, int producer_stream, int consumer_stream);
PascalStatus pascal_stream_sync(PascalContext* ctx, int stream_id);

/* 2. Alamat Device untuk Halaman KV / Slot Expert (VMM Arena ATAU fallback cudaMalloc)
 *
 *    HASIL PROBE TERVERIFIKASI di P4000 (driver 580.178.04): VMM TERSEDIA.
 *    - cuMemGetAllocationGranularity(MINIMUM) = 2.097.152 B (2 MiB)
 *    - cuMemAddressReserve / cuMemCreate / cuMemMap / cuMemSetAccess -> SUCCESS
 *    - handle yang sama boleh di-map ke >= 2 VA (aliasing shared prefix)
 *
 *    Kernel TIDAK PERNAH tahu mana yang dipakai: ia hanya menerima device VA (uint64_t).
 *    Mode VMM   : va = hasil cuMemAddressReserve/cuMemMap (bisa di-remap tanpa copy)
 *    Mode fallback: va = base ptr slab cudaMalloc 128 MiB + offset
 *    Karena itu seluruh signature kernel memakai PascalDevRef, BUKAN tabel indirection. */
typedef struct {
    uint64_t va;      /* device virtual address yang langsung dipakai kernel */
    uint32_t bytes;   /* ukuran region (untuk validasi debug; 0 = abaikan) */
    uint32_t flags;   /* bit0=SHARED_ALIAS (prefix di-alias), bit1=PINNED_SCRATCH, sisanya 0 */
} PascalDevRef;

/* Probe kapabilitas VMM (dipanggil saat startup oleh Rust; mengisi struct di bawah). */
typedef struct {
    int32_t  vmm_supported;
    uint64_t granularity_bytes;      /* 2 MiB di P4000 */
    uint64_t vram_free_bytes;
    uint64_t vram_total_bytes;
    int32_t  sm_major, sm_minor;     /* harus 6, 1 */
    int32_t  max_shared_mem_optin;   /* 49152 di sm_61 -> JANGAN minta >48 KiB/block */
    int32_t  concurrent_kernels;
} PascalDeviceCaps;

PascalStatus pascal_query_device_caps(PascalContext* ctx, PascalDeviceCaps* out_caps);

/* Alokasi fisik + pemetaan VA dikelola Rust lewat API ini (bukan cudaMalloc langsung). */
PascalStatus pascal_vmm_reserve_va(PascalContext* ctx, uint64_t bytes, uint64_t* out_va);
PascalStatus pascal_vmm_create_and_map(PascalContext* ctx, uint64_t va, uint64_t bytes,
                                       uint64_t* out_handle);
PascalStatus pascal_vmm_map_existing(PascalContext* ctx, uint64_t va, uint64_t bytes,
                                     uint64_t handle);   /* aliasing shared prefix */
PascalStatus pascal_vmm_unmap(PascalContext* ctx, uint64_t va, uint64_t bytes);
PascalStatus pascal_vmm_release(PascalContext* ctx, uint64_t handle);

/* 3. Linear / Projection Compute (Otomatis pilih __dp4a vs Wide-Dequant+SGEMM) */
PascalStatus pascal_quantize_act_q8_1(PascalContext* ctx,
                                      const float* x_f32_d,
                                      void* x_q8_1_d,
                                      int32_t n_tokens,
                                      int32_t k_dim);

/* Untuk M <= 16: jalankan kernel __dp4a langsung pada x_q8_1_d.
 * Untuk M > 16 : jalankan wide-dequant sm_61 ke scratch_dequant_d (double-buffered) + cublasSgemm FP32! */
PascalStatus pascal_linear_forward(PascalContext* ctx,
                                   const void* weight_d,
                                   PascalDType weight_dtype,
                                   const float* x_f32_d,
                                   const void* x_q8_1_d, /* boleh NULL jika M > 16 */
                                   float* y_f32_d,
                                   int32_t m_tokens,
                                   int32_t n_out,
                                   int32_t k_in,
                                   float alpha,
                                   float beta);

/* 4. Slab-Indirect Paged Attention (Decode & Chunked Prefill) */
typedef struct {
    PascalDType kv_dtype;           /* PASCAL_DTYPE_Q8_0 (default sm_61) atau PASCAL_DTYPE_Q4_0 */
    int32_t page_tokens;            /* 32 token / page */
    int32_t n_heads_q;
    int32_t n_heads_kv;
    int32_t head_dim;               /* 64, 128, atau 256 */
    float   attn_scale;
    float   softcap;                /* > 0.0 untuk Gemma-4, 0.0 untuk lainnya */
} PascalAttnParams;

PascalStatus pascal_kv_append_paged(PascalContext* ctx,
                                    const PascalAttnParams* p,
                                    const float* k_new_d,
                                    const float* v_new_d,
                                    const PascalDevRef* page_table_d, /* [batch, max_pages_per_seq] */
                                    const int32_t* seq_positions_d,    /* [total_tokens] */
                                    const int32_t* seq_ids_d,          /* [total_tokens] */
                                    int32_t total_tokens,
                                    int32_t max_pages_per_seq,
                                    int32_t layer_kv_stride_bytes);

PascalStatus pascal_paged_attention(PascalContext* ctx,
                                    const PascalAttnParams* p,
                                    const float* q_f32_d,
                                    const PascalDevRef* page_table_d,
                                    const int32_t* kv_lens_d,
                                    const int32_t* q_offsets_d,        /* CSR offsets per sequence */
                                    float* out_f32_d,
                                    int32_t n_seqs,
                                    int32_t max_pages_per_seq,
                                    int32_t layer_kv_stride_bytes);

/* 5. Hybrid Recurrent Kernels (Gated DeltaNet untuk Qwen3.5/3.6/4 & ShortConv untuk LFM) */
PascalStatus pascal_gated_deltanet_step(PascalContext* ctx,
                                        const float* qkv_gate_d,
                                        const float* beta_alpha_d,
                                        float* recurrent_state_d,      /* [n_seqs, n_v_heads, d_k, d_v] */
                                        float* out_f32_d,
                                        int32_t n_seqs,
                                        int32_t seq_tokens_each,
                                        int32_t n_k_heads,
                                        int32_t n_v_heads,
                                        int32_t head_dim);

/* 6. MoE Hybrid Dispatch (VRAM Hit + Async DMA + Parallel AVX2 CPU Tail) */
typedef struct {
    int32_t n_tokens;
    int32_t top_k;
    int32_t hidden_dim;
    int32_t ffn_dim;
    PascalDType expert_dtype;
    /* Array penugasan yang sudah dipartisi oleh Router + Cache Lookup: */
    int32_t n_gpu_hits;
    const PascalDevRef* gpu_expert_ptrs_d; /* Lokasi (VA) expert di VRAM VMM Arena */
    const int32_t* gpu_token_idx_d;
    const float*   gpu_weights_d;
    /* Miss yang dihitung paralel di CPU AVX2 pada Pinned RAM: */
    int32_t n_cpu_misses;
    const void* const* cpu_expert_ptrs_h;   /* Pointer langsung ke Pinned RAM / mmap */
    const int32_t* cpu_token_idx_h;
    const float*   cpu_weights_h;
} PascalMoeBatchPlan;

PascalStatus pascal_moe_router_topk(PascalContext* ctx,
                                    const float* hidden_d,
                                    const void* gate_weight_d,
                                    PascalDType gate_dtype,
                                    int32_t n_tokens,
                                    int32_t hidden_dim,
                                    int32_t n_experts,
                                    int32_t top_k,
                                    int32_t norm_topk_prob,
                                    int32_t* out_expert_ids_pinned,    /* Ditulis ke pinned untuk dibaca Rust cache broker */
                                    float* out_expert_weights_pinned);

PascalStatus pascal_moe_execute_hybrid(PascalContext* ctx,
                                       const PascalMoeBatchPlan* plan,
                                       const float* x_f32_d,
                                       const void* x_q8_1_d,
                                       const float* x_f32_pinned,      /* Salinan aktivasi kecil untuk worker AVX2 */
                                       float* y_accum_f32_d,
                                       float* cpu_staging_pinned);     /* Buffer hasil CPU sebelum dijumlahkan ke y_accum */

/* 7. Operasi Elementwise, RoPE, Norm, PLE N-Gram, & Sampler */
PascalStatus pascal_rmsnorm(PascalContext* ctx, const float* x_d, const float* w_d,
                            float* y_d, int32_t n_tokens, int32_t dim, float eps);
PascalStatus pascal_rope_inplace(PascalContext* ctx, float* q_d, float* k_d,
                                 const int32_t* pos_d, int32_t n_tokens,
                                 int32_t n_heads_q, int32_t n_heads_kv,
                                 int32_t head_dim, int32_t rotary_dim,
                                 float freq_base, int32_t rope_neox_style);

/* Embedding gather + PLE n-gram add (Qwen4).
 * `token_ids_d` dipakai untuk gather embedding dari tabel quantized;
 * `ngram_pinned_f32` berasal dari pascal_ple_ngram_gather_cpu() di Stream 1. */
PascalStatus pascal_embed_gather(PascalContext* ctx, const void* embed_table_d, PascalDType dtype,
                                 const int32_t* token_ids_d, float* out_f32_d,
                                 int32_t n_tokens, int32_t hidden_dim);
PascalStatus pascal_ple_add(PascalContext* ctx, const float* ngram_f32_d, float* hidden_d,
                            int32_t n_tokens, int32_t hidden_dim, int32_t n_layers);
PascalStatus pascal_ple_ngram_gather_cpu(const void* mmap_ngram_base,
                                         PascalDType ngram_dtype,
                                         const int64_t* row_indices_h,
                                         int32_t n_rows,
                                         int32_t row_dim,
                                         float* out_pinned_f32);

/* Sampler: greedy / top-k / top-p / min-p / DRY, dijalankan penuh di GPU
 * (referensi: /root/atomic-engine/engine/src/kernels/cuda/sampler.cu) */
PascalStatus pascal_sample(PascalContext* ctx, const float* logits_d,
                           const int32_t* penalized_token_ids_d, int32_t n_penalized,
                           float temperature, int32_t top_k, float top_p, float min_p,
                           float repeat_penalty, uint64_t rng_seed, uint32_t step,
                           int32_t* out_token_id_pinned);

/* Embedding lookup untuk tabel quantized aktif + LM head terakhir (§Dense & MoE). */
PascalStatus pascal_lm_head(PascalContext* ctx, const void* head_weight_d, PascalDType dtype,
                            const float* hidden_last_d, float* logits_out_d,
                            int32_t n_vocab, int32_t hidden_dim);

/* Reorder/pindah halaman KV (dipakai Radix Prefix Tree saat memecah satu prefix halaman
 * menjadi dua node sesi). Dengan VMM ini hanya cuMemUnmap+cuMemMap (TANPA copy),
 * dijalankan lewat stream_id agar tidak memblokir compute. */
PascalStatus pascal_kv_page_reorder(PascalContext* ctx, const PascalDevRef* old_pages,
                                    const PascalDevRef* new_pages, int32_t n_pages,
                                    int32_t page_bytes, int32_t stream_id);

/* Cek kesehatan perangkat: memverifikasi sm_61 dan mencetak diagnosa driver ke stderr. */
PascalStatus pascal_probe_device(int device_id, char* out_name, size_t out_name_cap,
                                 int32_t* out_sm_major, int32_t* out_sm_minor,
                                 int32_t* out_vmm_supported, size_t* out_vram_mib);

#ifdef __cplusplus
}
#endif
#endif /* PASCAL_SM61_H */
```

---

## 3. Desain Detail Lima Kernel Kritis di `sm_61`

### 3.1 `__dp4a` Interleaved Small-Batch Matvec (`dp4a_mmvq.cu`)
- **Kapan Dipakai:** `m_tokens` antara `1` s/d `16` (mencakup *single-user decode*, *2–4 slot multi-user decode*, dan *verifikasi token*).
- **Mekanisme:**
  1. Aktivasi input `x_f32_d` (`[M, K]`) dikuantisasi sekali per sub-layer ke `Q8_1` (blok 32 nilai `int8_t` = delapan `int32_t` terpak + `float scale` + `float sum`).
  2. Ketika `M = 2..4` (multi-user decode!), satu threadblock **membaca blok bobot terkuantisasi dari GDDR5 SATU KALI ke register**, lalu menjalankan instruksi `__dp4a(w_pack, x_pack[slot], acc[slot])` secara beruntun terhadap `M` kolom aktivasi!
  3. **Dampak Krusial bagi Multi-User:** Karena decode LLM dibatasi oleh bandwidth GDDR5 (`243 GB/s`), membaca bobot 1 kali untuk 2–4 user berarti **biaya baca bobot dense & shared expert tidak bertambah dari 1 user ke 4 user**!
- **Tabel Interleaved `sm_61`:** Gunakan konfigurasi warp-row `kIlRows_61` (seperti diuji pada Tesla P40/P4000 di `/root/atomic-engine/docs/OLDER_GPUS.md`) yang menggandakan utilisasi beban 128-bit (`int4`) pada GDDR5.

### 3.2 Double-Buffered Wide-Dequant + `cublasSgemm` FP32 (`dequant_gemm_f32.cu`)
- **Kapan Dipakai:** `m_tokens > 16` (saat *chunked prefill* `256` atau `512` token).
- **Mengapa:** Pada `M = 256..512`, operasi matriks berubah menjadi *compute-bound*. `cuBLAS` tidak memiliki kernel GEMM kuantisasi GGUF dan tidak punya BF16 di `sm_61`, sementara `cublasSgemm` (FP32) di GP104 mencapai puncak ~4,8–5,1 TFLOPS.
- **Mekanisme Tanpa Boros VRAM:**
  - Rust menyediakan **1 region scratch `128 MiB`** (`PascalDevRef` flags=`PINNED_SCRATCH`) yang dibagi menjadi 2 paruh (`2 × 64 MiB`) sebagai `scratch_dequant_d`.
  - Kernel *Wide-Dequant* (`1 thread = 8 nilai`, baca `uint16_t`/`uint32_t`, tulis vektor `float4` 16-byte) men-dekuantisasi matriks bobot `W` (atau potongan tile `N_chunk × K` jika matriks `> 64 MiB`) ke buffer FP32, lalu langsung dieksekusi oleh `cublasSgemm`.
  - Terbukti memangkas waktu QKV prefill 7K token hampir **2x lipat** dibanding jalur FP16-operand cuBLAS di `sm_61`.

### 3.3 Paged Flash-Decoding dengan Device VA (`paged_attn_sm61.cu`)
- **Masalah di `sm_61`:** Tidak ada Tensor Core (`mma.sync`), sehingga kernel FlashAttention-2 berbasis `wmma`/`mma` (yang dipakai `sm_75+`) tidak bisa jalan; shared memory maksimum hanya `48 KiB` opt-in.
- **Catatan VMM:** `sm_61` **mendukung** VMM (terverifikasi di P4000 + driver 580), jadi halaman KV boleh berada di VA kontigu hasil `cuMemAddressReserve`. Meskipun begitu, kernel tetap menerima tabel `PascalDevRef` per sesi agar tetap kompatibel dengan mode fallback slab.
- **Solusi `sm_61`:**
  - Setiap halaman KV berukuran **`32 token`**.
  - Format default di `sm_61` adalah **`Q8_0`** (`32 × int8 + fp16/fp32 scale`), di mana dot-product `Q · K^T` menggunakan **`__dp4a`** terhadap vektor Query yang dikuantisasi on-the-fly di shared memory! Ini membuat attention pada konteks panjang `16K–32K` di P4000 **2–3x lebih cepat dan 2x lebih hemat VRAM** dibanding FP16 KV!
  - Untuk sesi konteks sangat panjang (`>= 24K–32K` coding agent) saat VRAM padat, dukung mode opsional **`Q4_0` KV** menggunakan unpack SIMT nibble-ke-int8 + `__dp4a`.
  - Untuk decode (`q_len = 1` per sesi), gunakan **Split-K Flash-Decoding**: pecah panjang konteks `kv_len` menjadi partisi paralel per `256 token` lintas SM agar seluruh 14 SM bekerja penuh walau hanya ada 1–2 user aktif, diikuti reduksi log-sum-exp ringan.

### 3.4 Overlap Tiga Jalur pada MoE (`moe_dispatch.cu` + `avx2_experts.cpp`)
Inilah kunci mencapai **`22–44 tok/s`** pada model `30B–35B` dengan VRAM expert cache yang dibatasi hanya `~2,4–2,8 GB` (bukan `5,5 GB`):
1. Setelah `pascal_moe_router_topk` menulis ID expert terpilih (`M × top_k`, misal `2 token × 8 expert = 16 ID`) ke memori pinned صغير (`< 256 byte`), Rust `ExpertCacheBroker` melakukan lookup tabel hash (`< 2 µs`):
   - **Jalur Hit (~70–92% expert):** Sudah ada di slab VRAM → masuk daftar `gpu_expert_ptrs_d` di `Stream 0`.
   - **Jalur Promosi Panas (miss berulang):** Dijadwalkan async `cudaMemcpyAsync` H2D di `Stream 1` ke slot LFU terdingin di slab VRAM, lalu dieksekusi GPU.
   - **Jalur Cold Tail (miss langka 1-token):** **TIDAK di-upload lewat PCIe** (menghemat bandwidth PCIe!). Thread pool C++ AVX2 (`4–5` thread pinned dengan `pthread_setaffinity_np`, barrier *spin-then-futex* `< 3 µs` seperti `atomic-engine/pool.cpp`) langsung menghitung `FFN_SwiGLU(x, W_gate, W_up, W_down)` di DDR4 secara paralel sementara GPU mengerjakan *Shared Expert* + *VRAM Hits*! Vektor hasil CPU (`M × hidden_dim × 4 byte ≈ 16–32 KiB`) disalin ke GPU dan dijumlahkan ke akumulator output layer.

### 3.5 Zero-VRAM / Zero-Pin PLE N-Gram Gather untuk `Qwen4` (`ngram_gather.cpp`)
- Shard ke-2 `Qwen4-35B-A3B` (`Qwen4-35B-A3B-ngram-Q8_0.gguf`) berukuran **`21,76 GB`**.
- Karena indeks baris PLE n-gram ditentukan murni oleh ID token input (yang sudah diketahui CPU sebelum `layer 0` mulai!), `pascal-infer` memetakan file `21,76 GB` tersebut dengan `mmap(..., PROT_READ, MAP_PRIVATE)` + `madvise(..., MADV_RANDOM)`.
- Sebelum meluncurkan forward pass step `t`, fungsi `pascal_ple_ngram_gather_cpu` mengambil dan men-dekuantisasi baris n-gram untuk seluruh layer hanya bagi token yang sedang diproses (`~40 layer × 4 KiB ≈ 160 KiB` per token!) ke ring buffer pinned, lalu mengirimkannya ke GPU lewat `Stream 1`.
- **Hasil:** Shard `21,76 GB` memakai **0 MiB VRAM** dan **0 MiB Pinned RAM**, hanya meminjam page cache OS seperlunya dari NVMe!

---

## 4. Peta Ekstraksi & Adaptasi Kode Referensi MIT di CT 102

Builder diperbolehkan (dan dianjurkan) mengadaptasi logika dekuantisasi bit-exact & kernel `sm_61` dari repositori berlisensi MIT yang sudah ada di CT 102 (wajib sertakan header atribusi `LICENSE-THIRD-PARTY.md`):

| Komponen `libpascal_sm61` | Sumber Referensi Lokal di CT 102 (MIT / Apache-2.0) | Catatan Adaptasi |
|---|---|---|
| `__dp4a` `Q2_K..Q6_K`, `Q8_0` | `/opt/ai-stack/ghost-infer/src/cuda.rs` (12.469 baris) & `/root/atomic-engine/engine/src/kernels/cuda/native_mmvq.cu` | Sudah murni `__dp4a` tanpa Tensor Core; sesuaikan signature ke `pascal_sm61.h`. |
| Interleaved warp-row decode (`kIlRows_61`, `M=2..4`) | `/root/atomic-engine/engine/src/poly/wide_mmvq.cu` (+ `.hpp`) | **Lokasi: `poly/`, BUKAN `kernels/cuda/`.** Kunci throughput multi-slot. |
| `__dp4a` / Lookup `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `GSQ-RCO` | `/root/atomic-engine/engine/src/kernels/cuda/iq_kernels.cu`, `/opt/ai-stack/ghost-infer/src/iq_tables.cu` (322 baris) | Pertahankan tabel LUT di `__constant__` / shared memory; uji bit-exact via `/root/atomic-engine/engine/src/kernels/iq_parity.cpp`. |
| Ternary `TQ2_0` (`Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf`) | `/root/atomic-engine/engine/src/kernels/cuda/tq_lut_i8.cuh` + `kernels/cpu/tq_avx2.cpp` | Kernel LUT INT8 khusus Pascal; benchmark referensi `/root/atomic-engine/engine/src/kernels/tq_pascal_bench.cpp`. |
| Wide-Dequant `sm_61` + FP32 GEMM | `/root/atomic-engine/engine/src/kernels/cuda/dequant_s2.cu` & `/root/atomic-engine/engine/src/poly/prefill_q8_gemm.cu` (+ `.hpp`) | **`prefill_q8_gemm` ada di `poly/`.** Aktifkan pola `STRATA_DEQUANT_WIDE=1` + `STRATA_DENSE_F32=1` untuk `M > 16`. |
| Gated DeltaNet (`Qwen3.5/3.6/4`) | `/root/atomic-engine/engine/src/kernels/cuda/native_gdn.cu` & `fused_gdn.cu` (**JANGAN** `gdn_mma.cu` / `gdn_mma_*.cuh` / `qwen4_qsa_tc.cu` — semua butuh Tensor Core `sm_75+`!) | Ambil jalur SIMT FP32 non-MMA; ekspos pointer `recurrent_state_d` per slot sesi agar bisa di-hibernate Rust! |
| Paged KV `Q8_0` / `Q4_0` & QSA (`Qwen4`) | `/root/atomic-engine/engine/src/kernels/cuda/kv_q8.cu`, `kv_q4.cu`, `native_flash_attn.cu`, `qwen4_qsa_decode_attn.cu` | Ubah pengalamatan buffer linear menjadi pembacaan `PascalDevRef` (pakai `ref.va` langsung; mode fallback sudah dihitung di Rust, sehingga kernel tidak perlu tahu bedanya). |
| Prompt-side GDN & fused GR/QSA `Qwen4` | `/root/atomic-engine/engine/src/poly/qwen4_gdn_prompt.cu`, `qwen4_gr_fused.cu`, `qwen4_ops.cu` | Relevan pada Phase 4; pastikan tidak memanggil `qwen4_qsa_tc.cu`. |
| AVX2 CPU Cold-Expert Tail | `/root/atomic-engine/engine/src/poly/cpu_iq_avx2_8row.cpp` (+ `.hpp`, `.inc`), `kernels/cpu/iq_avx2.cpp`, `kq_avx2.cpp`, `pool.cpp` | Buang `iq_avx512.cpp`, `kq_avx512.cpp`, `cpu_experts_sme.cpp`, dan `cpu_iq_avxvnni_8row.cpp`; kunci kompilasi AVX2 + FMA. |
| PLE N-Gram Reader (`Qwen4` `21,76 GB`) | `/root/atomic-engine/engine/src/ngram/ple_reader.cpp` & `kernels/cuda/ple.cu` (+ `native_ple_postops.cu`) | Hubungkan ke `mmap` Tier 3 Rust. |
| Profil Warmup Expert Cache (`Static Prior`) | `/root/atomic-engine/terminal/data/expert-profile-qwen4.txt` (juga `expert-profile-coder.bin`, `expert-profile-inkling-mini.txt`) | Format profil wajib diperiksa di awal Phase 4; bila tidak kompatibel, fallback ke ranking L2-norm bias router GGUF. |
