# 02 — CUDA 12 `sm_61` Kernel, AVX2 CPU & FFI Contract Specification

This document defines the exact boundary between the **Rust Runtime** and
the **Native Compute Library (`libpascal_sm61`)**, plus implementation
rules for kernels specific to the **GP104 Pascal `sm_61` (Quadro P4000)**
chip and the **Intel Core i5-8400T (AVX2)** CPU.

---

## 1. GP104 (`sm_61`) microarchitecture profile & compilation rules

### 1.1 Quadro P4000 hardware facts that govern kernel design
| GP104 (`sm_61`) parameter | Physical value | Mandatory kernel rule |
|---|---|---|
| Streaming Multiprocessors (SM) | `14 SM` × `128 CUDA Cores` = `1,792 Cores` | Decode grid launches must be multiples of/saturate `>= 28–56 blocks` so all 14 SMs stay fully busy. |
| Register File per SM | `65,536` × 32-bit (`256 KiB` / SM) | `__dp4a` matvec kernels should ideally use `<= 64 registers/thread` (occupancy `>= 50%` = 1024 threads/SM). |
| Shared Memory per SM | `96 KiB` per SM (max `48 KiB` per threadblock on standard `sm_61`) | Never allocate `> 48 KiB` dynamic shared memory per block! (`>48 KiB` is only supported from Volta `sm_70`). |
| Native INT8 instruction | `dp4a.s32.s32` (`__dp4a`) — 1/4 rate per FP32 core × 4 MAC = **4x FP32 throughput (~21.2 TOPS)** | Main path for all matrix-vector multiplies (`M = 1..16`) on quantized weights. |
| Native FP32 instruction | `ffma` — **~5.3 TFLOPS** | Main path for accumulators, RoPE, RMSNorm, Softmax, DeltaNet state, and `cublasSgemm` prefill. |
| FP16 / BF16 / Tensor Core instructions | FP16 = **1:64 rate (`0.08 TFLOPS`)**; BF16 = **None**; Tensor Core = **None** | `half` / `__nv_bfloat16` may **only** be used as a memory storage format (converted to `float` in registers via `__half2float` / `bf16<<16` bit-shift). Computing in `half2` or calling `cublasHgemm` is strictly forbidden! |
| Kernel parameter annotation | `__grid_constant__` **REJECTED** `< sm_70` | Wrap with `#if __CUDA_ARCH__ >= 700` or drop entirely. |

### 1.2 Mandatory compilation flags (`kernels/CMakeLists.txt`)
- **CUDA compiler:** `/bin/nvcc` (native CUDA 12.4) or CUDA 12.9
  (`nvidia/cuda:12.9.1-devel-ubuntu24.04`).
- **NVCC flags:**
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
  *(Note: check `--use_fast_math` on Softmax/DeltaNet kernels; for
  numerically sensitive code such as `deltanet_ssm.cu` and `rms_norm`, use
  explicit-precision intrinsics like `__fdividef` or disable
  `--use_fast_math` per file so no NaN drift occurs at 32K context).*
- **CXX host flags (i5-8400T Coffee Lake):**
  ```cmake
  add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:
      -O3 -mavx2 -mfma -mf16c -mbmi2 -fno-math-errno -pthread
    >
  )
  # STRICTLY FORBIDDEN: -mavx512f, -mavx512bw, -mavxvnni (instant SIGILL on i5-8400T!)
  ```
- **Linker guard against the dual-`libcuda.so` bug:**
  ```cmake
  set(CMAKE_BUILD_RPATH "/usr/lib/x86_64-linux-gnu")
  set(CMAKE_INSTALL_RPATH "/usr/lib/x86_64-linux-gnu")
  set(CMAKE_SKIP_BUILD_RPATH FALSE)
  ```

---

## 2. The C-ABI contract (`kernels/include/pascal_sm61.h`)

All communication between Rust (`crates/pascal-kernels-ffi`) and C/CUDA
passes through one `extern "C"` header free of C++ exceptions and hidden
allocations.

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

/* Aligned with GGML type IDs + GSQ/Ternary extensions in the model collection */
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
    int cpu_worker_threads;         /* Default: 4 on a 4-core container, 5 on 6-core */
    size_t scratch_dequant_bytes;   /* E.g. 128 MiB FP32 buffer in VRAM for cublasSgemm */
    void* scratch_dequant_d;        /* Allocated by the Rust Slab Broker! */
} PascalInitConfig;

/* 1. Lifecycle & stream synchronization */
PascalStatus pascal_ctx_create(const PascalInitConfig* cfg, PascalContext** out_ctx);
void         pascal_ctx_destroy(PascalContext* ctx);

/* Stream IDs: 0 = Main Compute, 1 = Async H2D DMA, 2 = Async D2H DMA */
PascalStatus pascal_memcpy_async(PascalContext* ctx, int stream_id,
                                 void* dst, const void* src, size_t nbytes, int kind_h2d_d2h_d2d);
PascalStatus pascal_stream_record_wait(PascalContext* ctx, int producer_stream, int consumer_stream);
PascalStatus pascal_stream_sync(PascalContext* ctx, int stream_id);

/* 2. Device addresses for KV pages / expert slots (VMM Arena OR cudaMalloc fallback)
 *
 *    VERIFIED PROBE RESULTS on P4000 (driver 580.178.04): VMM AVAILABLE.
 *    - cuMemGetAllocationGranularity(MINIMUM) = 2,097,152 B (2 MiB)
 *    - cuMemAddressReserve / cuMemCreate / cuMemMap / cuMemSetAccess -> SUCCESS
 *    - the same handle may be mapped at >= 2 VAs (shared-prefix aliasing)
 *
 *    Kernels NEVER know which mode is used: they only receive device VAs (uint64_t).
 *    VMM mode     : va = result of cuMemAddressReserve/cuMemMap (remappable without copy)
 *    Fallback mode: va = 128 MiB cudaMalloc slab base ptr + offset
 *    Therefore every kernel signature uses PascalDevRef, NOT an indirection table. */
typedef struct {
    uint64_t va;      /* device virtual address used directly by kernels */
    uint32_t bytes;   /* region size (for debug validation; 0 = ignore) */
    uint32_t flags;   /* bit0=SHARED_ALIAS (prefix aliased), bit1=PINNED_SCRATCH, rest 0 */
} PascalDevRef;

/* VMM capability probe (called at startup by Rust; fills the struct below). */
typedef struct {
    int32_t  vmm_supported;
    uint64_t granularity_bytes;      /* 2 MiB on P4000 */
    uint64_t vram_free_bytes;
    uint64_t vram_total_bytes;
    int32_t  sm_major, sm_minor;     /* must be 6, 1 */
    int32_t  max_shared_mem_optin;   /* 49152 on sm_61 -> NEVER request >48 KiB/block */
    int32_t  concurrent_kernels;
} PascalDeviceCaps;

PascalStatus pascal_query_device_caps(PascalContext* ctx, PascalDeviceCaps* out_caps);

/* Physical allocation + VA mapping managed by Rust through this API (not raw cudaMalloc). */
PascalStatus pascal_vmm_reserve_va(PascalContext* ctx, uint64_t bytes, uint64_t* out_va);
PascalStatus pascal_vmm_create_and_map(PascalContext* ctx, uint64_t va, uint64_t bytes,
                                       uint64_t* out_handle);
PascalStatus pascal_vmm_map_existing(PascalContext* ctx, uint64_t va, uint64_t bytes,
                                     uint64_t handle);   /* shared-prefix aliasing */
PascalStatus pascal_vmm_unmap(PascalContext* ctx, uint64_t va, uint64_t bytes);
PascalStatus pascal_vmm_release(PascalContext* ctx, uint64_t handle);

/* 3. Linear / projection compute (auto-selects __dp4a vs Wide-Dequant+SGEMM) */
PascalStatus pascal_quantize_act_q8_1(PascalContext* ctx,
                                      const float* x_f32_d,
                                      void* x_q8_1_d,
                                      int32_t n_tokens,
                                      int32_t k_dim);

/* For M <= 16: run the __dp4a kernel directly on x_q8_1_d.
 * For M > 16 : run sm_61 wide-dequant into scratch_dequant_d (double-buffered) + FP32 cublasSgemm! */
PascalStatus pascal_linear_forward(PascalContext* ctx,
                                   const void* weight_d,
                                   PascalDType weight_dtype,
                                   const float* x_f32_d,
                                   const void* x_q8_1_d, /* may be NULL if M > 16 */
                                   float* y_f32_d,
                                   int32_t m_tokens,
                                   int32_t n_out,
                                   int32_t k_in,
                                   float alpha,
                                   float beta);

/* 4. Slab-indirect paged attention (decode & chunked prefill) */
typedef struct {
    PascalDType kv_dtype;           /* PASCAL_DTYPE_Q8_0 (sm_61 default) or PASCAL_DTYPE_Q4_0 */
    int32_t page_tokens;            /* 32 tokens / page */
    int32_t n_heads_q;
    int32_t n_heads_kv;
    int32_t head_dim;               /* 64, 128, or 256 */
    float   attn_scale;
    float   softcap;                /* > 0.0 for Gemma-4, 0.0 otherwise */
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

/* 5. Hybrid recurrent kernels (Gated DeltaNet for Qwen3.5/3.6/4 & ShortConv for LFM) */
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

/* 6. MoE hybrid dispatch (VRAM hit + async DMA + parallel AVX2 CPU tail) */
typedef struct {
    int32_t n_tokens;
    int32_t top_k;
    int32_t hidden_dim;
    int32_t ffn_dim;
    PascalDType expert_dtype;
    /* Assignment arrays pre-partitioned by Router + Cache Lookup: */
    int32_t n_gpu_hits;
    const PascalDevRef* gpu_expert_ptrs_d; /* Expert locations (VAs) in the VRAM VMM Arena */
    const int32_t* gpu_token_idx_d;
    const float*   gpu_weights_d;
    /* Misses computed in parallel on CPU AVX2 in pinned RAM: */
    int32_t n_cpu_misses;
    const void* const* cpu_expert_ptrs_h;   /* Direct pointers into pinned RAM / mmap */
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
                                    int32_t* out_expert_ids_pinned,    /* Written to pinned for the Rust cache broker */
                                    float* out_expert_weights_pinned);

PascalStatus pascal_moe_execute_hybrid(PascalContext* ctx,
                                       const PascalMoeBatchPlan* plan,
                                       const float* x_f32_d,
                                       const void* x_q8_1_d,
                                       const float* x_f32_pinned,      /* Small activation copy for AVX2 workers */
                                       float* y_accum_f32_d,
                                       float* cpu_staging_pinned);     /* CPU result buffer before summing into y_accum */

/* 7. Elementwise ops, RoPE, Norm, PLE n-gram, & sampler */
PascalStatus pascal_rmsnorm(PascalContext* ctx, const float* x_d, const float* w_d,
                            float* y_d, int32_t n_tokens, int32_t dim, float eps);
PascalStatus pascal_rope_inplace(PascalContext* ctx, float* q_d, float* k_d,
                                 const int32_t* pos_d, int32_t n_tokens,
                                 int32_t n_heads_q, int32_t n_heads_kv,
                                 int32_t head_dim, int32_t rotary_dim,
                                 float freq_base, int32_t rope_neox_style);

/* Embedding gather + PLE n-gram add (Qwen4).
 * `token_ids_d` is used to gather embeddings from the quantized table;
 * `ngram_pinned_f32` comes from pascal_ple_ngram_gather_cpu() on Stream 1. */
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

/* Sampler: greedy / top-k / top-p / min-p / DRY, run fully on GPU
 * (reference: sampler.cu in the atomic-engine kernels) */
PascalStatus pascal_sample(PascalContext* ctx, const float* logits_d,
                           const int32_t* penalized_token_ids_d, int32_t n_penalized,
                           float temperature, int32_t top_k, float top_p, float min_p,
                           float repeat_penalty, uint64_t rng_seed, uint32_t step,
                           int32_t* out_token_id_pinned);

/* Embedding lookup for the active quantized table + final LM head (Dense & MoE). */
PascalStatus pascal_lm_head(PascalContext* ctx, const void* head_weight_d, PascalDType dtype,
                            const float* hidden_last_d, float* logits_out_d,
                            int32_t n_vocab, int32_t hidden_dim);

/* Reorder/move KV pages (used by the Radix Prefix Tree when splitting one
 * prefix page into two session nodes). With VMM this is only
 * cuMemUnmap+cuMemMap (NO copy), run via stream_id so compute never blocks. */
PascalStatus pascal_kv_page_reorder(PascalContext* ctx, const PascalDevRef* old_pages,
                                    const PascalDevRef* new_pages, int32_t n_pages,
                                    int32_t page_bytes, int32_t stream_id);

/* Device health check: verifies sm_61 and prints driver diagnostics to stderr. */
PascalStatus pascal_probe_device(int device_id, char* out_name, size_t out_name_cap,
                                 int32_t* out_sm_major, int32_t* out_sm_minor,
                                 int32_t* out_vmm_supported, size_t* out_vram_mib);

#ifdef __cplusplus
}
#endif
#endif /* PASCAL_SM61_H */
```

---

## 3. Detailed design of five critical kernels on `sm_61`

### 3.1 `__dp4a` interleaved small-batch matvec (`dp4a_mmvq.cu`)
- **When used:** `m_tokens` between `1` and `16` (covering *single-user
  decode*, *2–4 slot multi-user decode*, and *token verification*).
- **Mechanism:**
  1. Input activations `x_f32_d` (`[M, K]`) are quantized once per sub-layer
     to `Q8_1` (blocks of 32 `int8_t` values = eight packed `int32_t` +
     `float scale` + `float sum`).
  2. At `M = 2..4` (multi-user decode!), one threadblock **reads a block of
     quantized weights from GDDR5 ONCE into registers**, then runs
     `__dp4a(w_pack, x_pack[slot], acc[slot])` sequentially against all
     `M` activation columns!
  3. **Crucial multi-user impact:** because LLM decode is GDDR5-bandwidth
     bound (`243 GB/s`), reading weights once for 2–4 users means the
     **dense & shared-expert weight-read cost does not grow from 1 to 4 users**!
- **`sm_61` interleaved table:** use the `kIlRows_61` warp-row configuration
  (as tested on Tesla P40/P4000 in atomic-engine's `OLDER_GPUS.md`) which
  doubles 128-bit (`int4`) load utilization on GDDR5.

### 3.2 Double-buffered Wide-Dequant + FP32 `cublasSgemm` (`dequant_gemm_f32.cu`)
- **When used:** `m_tokens > 16` (during *chunked prefill* of `256` or
  `512` tokens).
- **Why:** at `M = 256..512`, matrix ops become *compute-bound*. cuBLAS has
  no GGUF quantization GEMM kernel and no BF16 on `sm_61`, while
  `cublasSgemm` (FP32) peaks at ~4.8–5.1 TFLOPS on GP104.
- **Mechanism without VRAM waste:**
  - Rust provides **1 scratch region of `128 MiB`** (`PascalDevRef`
    flags=`PINNED_SCRATCH`) split into 2 halves (`2 × 64 MiB`) as
    `scratch_dequant_d`.
  - The *Wide-Dequant* kernel (`1 thread = 8 values`, reads
    `uint16_t`/`uint32_t`, writes 16-byte `float4` vectors) dequantizes
    the weight matrix `W` (or an `N_chunk × K` tile if the matrix is
    `> 64 MiB`) into the FP32 buffer, then runs it directly through
    `cublasSgemm`.
  - Proven to nearly **halve** 7K-token QKV prefill time vs the cuBLAS
    FP16-operand path on `sm_61`.

### 3.3 Paged Flash-Decoding with device VAs (`paged_attn_sm61.cu`)
- **The `sm_61` problem:** no Tensor Cores (`mma.sync`), so `wmma`/`mma`
  FlashAttention-2 kernels (used on `sm_75+`) cannot run; shared memory is
  capped at `48 KiB` opt-in.
- **VMM note:** `sm_61` **supports** VMM (verified on P4000 + driver 580),
  so KV pages may live at contiguous VAs from `cuMemAddressReserve`.
  Even so, kernels keep receiving a per-session `PascalDevRef` table to
  stay compatible with slab fallback mode.
- **The `sm_61` solution:**
  - Every KV page is **`32 tokens`**.
  - The default `sm_61` format is **`Q8_0`** (`32 × int8 + fp16/fp32 scale`),
    where the `Q · K^T` dot product uses **`__dp4a`** against the Query
    vector quantized on-the-fly in shared memory! This makes attention on
    `16K–32K` contexts on the P4000 **2–3× faster and 2× more VRAM-frugal**
    than FP16 KV!
  - For extremely long-context sessions (`>= 24K–32K` coding agents) under
    VRAM pressure, support optional **`Q4_0` KV** using SIMT nibble→int8
    unpack + `__dp4a`.
  - For decode (`q_len = 1` per session), use **Split-K Flash-Decoding**:
    split the context length `kv_len` into parallel partitions of
    `256 tokens` across SMs so all 14 SMs stay busy even with only 1–2
    active users, followed by a light log-sum-exp reduction.

### 3.4 Three-path overlap on MoE (`moe_dispatch.cu` + `avx2_experts.cpp`)
This is the key to reaching **`22–44 tok/s`** on `30B–35B` models with an
expert-cache VRAM budget of only `~2.4–2.8 GB` (not `5.5 GB`):
1. After `pascal_moe_router_topk` writes the selected expert IDs
   (`M × top_k`, e.g. `2 tokens × 8 experts = 16 IDs`) to small pinned
   memory (`< 256 bytes`), the Rust `ExpertCacheBroker` does a hash-table
   lookup (`< 2 µs`):
   - **Hit path (~70–92% of experts):** already in a VRAM slab → list
     `gpu_expert_ptrs_d` on `Stream 0`.
   - **Hot promotion path (repeated misses):** scheduled as async
     `cudaMemcpyAsync` H2D on `Stream 1` into the coldest LFU slab slot in
     VRAM, then executed on GPU.
   - **Cold tail path (rare 1-token misses):** **NOT uploaded over PCIe**
     (saves PCIe bandwidth!). The C++ AVX2 thread pool (`4–5` pinned
     threads with `pthread_setaffinity_np`, *spin-then-futex* barrier
     `< 3 µs` like atomic-engine's `pool.cpp`) computes
     `FFN_SwiGLU(x, W_gate, W_up, W_down)` directly in DDR4 in parallel
     while the GPU works on the *Shared Expert* + *VRAM Hits*! The CPU
     result vector (`M × hidden_dim × 4 bytes ≈ 16–32 KiB`) is copied to
     the GPU and summed into the layer output accumulator.

### 3.5 Zero-VRAM / Zero-Pin PLE N-Gram Gather for `Qwen4` (`ngram_gather.cpp`)
- The second shard of `Qwen4-35B-A3B` (`Qwen4-35B-A3B-ngram-Q8_0.gguf`)
  is **`21.76 GB`**.
- Because PLE n-gram row indices are purely determined by input token IDs
  (known to the CPU before `layer 0` starts!), `pascal-infer` maps that
  `21.76 GB` file with `mmap(..., PROT_READ, MAP_PRIVATE)` +
  `madvise(..., MADV_RANDOM)`.
- Before launching the step-`t` forward pass, `pascal_ple_ngram_gather_cpu`
  fetches and dequantizes the n-gram rows for all layers only for the
  token being processed (`~40 layers × 4 KiB ≈ 160 KiB` per token!) into
  a pinned ring buffer, then sends it to the GPU over `Stream 1`.
- **Result:** the `21.76 GB` shard uses **0 MiB of VRAM** and **0 MiB of
  pinned RAM**, borrowing only as much OS page cache from NVMe as needed!

---

## 4. MIT reference-code extraction & adaptation map

Builders may (and are encouraged to) adapt bit-exact dequantization logic
and `sm_61` kernels from the MIT-licensed repositories already on the
reference host (attribution header `LICENSE-THIRD-PARTY.md` mandatory):

| `libpascal_sm61` component | Local reference source (MIT / Apache-2.0) | Adaptation notes |
|---|---|---|
| `__dp4a` `Q2_K..Q6_K`, `Q8_0` | `ghost-infer/src/cuda.rs` (12,469 lines) & `atomic-engine/engine/src/kernels/cuda/native_mmvq.cu` | Already pure `__dp4a` without Tensor Cores; adjust signatures to `pascal_sm61.h`. |
| Interleaved warp-row decode (`kIlRows_61`, `M=2..4`) | `atomic-engine/engine/src/poly/wide_mmvq.cu` (+ `.hpp`) | **Location: `poly/`, NOT `kernels/cuda/`.** The multi-slot throughput key. |
| `__dp4a` / Lookup `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `GSQ-RCO` | `atomic-engine/engine/src/kernels/cuda/iq_kernels.cu`, `ghost-infer/src/iq_tables.cu` (322 lines) | Keep LUT tables in `__constant__` / shared memory; bit-exact test via `atomic-engine/engine/src/kernels/iq_parity.cpp`. |
| Ternary `TQ2_0` (`Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf`) | `atomic-engine/engine/src/kernels/cuda/tq_lut_i8.cuh` + `kernels/cpu/tq_avx2.cpp` | Pascal-specific INT8 LUT kernel; reference benchmark `/root/atomic-engine/engine/src/kernels/tq_pascal_bench.cpp`. |
| Wide-Dequant `sm_61` + FP32 GEMM | `atomic-engine/engine/src/kernels/cuda/dequant_s2.cu` & `atomic-engine/engine/src/poly/prefill_q8_gemm.cu` (+ `.hpp`) | **`prefill_q8_gemm` lives in `poly/`.** Enable the `STRATA_DEQUANT_WIDE=1` + `STRATA_DENSE_F32=1` pattern for `M > 16`. |
| Gated DeltaNet (`Qwen3.5/3.6/4`) | `atomic-engine/engine/src/kernels/cuda/native_gdn.cu` & `fused_gdn.cu` (**NEVER** `gdn_mma.cu` / `gdn_mma_*.cuh` / `qwen4_qsa_tc.cu` — all need Tensor Cores `sm_75+`!) | Take the non-MMA FP32 SIMT path; expose the per-session-slot `recurrent_state_d` pointer so Rust can hibernate it! |
| Paged KV `Q8_0` / `Q4_0` & QSA (`Qwen4`) | `atomic-engine/engine/src/kernels/cuda/kv_q8.cu`, `kv_q4.cu`, `native_flash_attn.cu`, `qwen4_qsa_decode_attn.cu` | Convert linear-buffer addressing to `PascalDevRef` reads (use `ref.va` directly; fallback mode is already computed in Rust, so kernels need not know the difference). |
| Prompt-side GDN & fused GR/QSA `Qwen4` | `atomic-engine/engine/src/poly/qwen4_gdn_prompt.cu`, `qwen4_gr_fused.cu`, `qwen4_ops.cu` | Relevant at Phase 4; ensure `qwen4_qsa_tc.cu` is never called. |
| AVX2 CPU Cold-Expert Tail | `atomic-engine/engine/src/poly/cpu_iq_avx2_8row.cpp` (+ `.hpp`, `.inc`), `kernels/cpu/iq_avx2.cpp`, `kq_avx2.cpp`, `pool.cpp` | Drop `iq_avx512.cpp`, `kq_avx512.cpp`, `cpu_experts_sme.cpp`, and `cpu_iq_avxvnni_8row.cpp`; lock compilation to AVX2 + FMA. |
| PLE N-Gram Reader (`Qwen4` `21.76 GB`) | `atomic-engine/engine/src/ngram/ple_reader.cpp` & `kernels/cuda/ple.cu` (+ `native_ple_postops.cu`) | Wire into the Rust Tier 3 `mmap`. |
| Expert Cache Warmup Profile (`Static Prior`) | `atomic-engine/terminal/data/expert-profile-qwen4.txt` (also `expert-profile-coder.bin`, `expert-profile-inkling-mini.txt`) | Profile format must be checked at the start of Phase 4; if incompatible, fall back to GGUF router-bias L2-norm ranking. |
