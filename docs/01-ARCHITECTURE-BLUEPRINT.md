> **Historical design document (December 2025, Indonesian body).** Predates the production architecture in docs/10-12; retained for provenance. Current documentation: README.md and docs/10-12.

# 01 — Architecture Blueprint: `pascal-infer`

## 1. Context, intent, and why a new engine is needed

On the current production stack (**host CT `llm-core`** and
**CT `corvus-gateway`**):
```text
Client / Coding Agent / Open WebUI
   └──► Corvus Gateway / LiteLLM (:4000)
           └──► llama-swap (:8080)
                   ├── llama-server (llama.cpp)   -> Dense 1.5B-9B (p2), MoE --cpu-moe (slow on Qwen3.6/Inkling, fails on Qwen4)
                   ├── strata container           -> Qwen3.6 (21-37 tok/s), Inkling (12-13 tok/s) [7.4 GB VRAM, parallel 1]
                   └── atomic-engine container    -> Qwen4-35B (40-45 tok/s) [7.9 GB VRAM, parallel 1]
```

Three structural blockers keep an 8 GB Quadro P4000 from becoming a real
**multi-user & multi-session AI gateway** service:
1. **VRAM monopolized by 1 slot (`parallel 1`)**: `Strata` and
   `Atomic Engine` greedily allocate *expert cache* + workspace
   (`7.4–8.0 GB` of `8,192 GB`), leaving no room for multi-slot KV cache
   or a small companion model. The second user must queue in full until
   the first user's generation finishes.
2. **Model-switch penalty & lost session context (`45–95 seconds`)**: when
   a coding agent requests fast autocomplete (`Qwen2.5-Coder-1.5B` / `7B`)
   in the middle of a `Qwen4-35B` chat session, `llama-swap` stops the MoE
   container (`docker stop`), discards the entire painstakingly computed
   KV cache, then needs `45–95 seconds` to return to the MoE.
3. **No session offload hierarchy (VRAM → RAM → Zram/LZ4 → NVMe)**: no
   engine on the host yet explicitly separates *per-token active weight
   memory* (must live in VRAM/pinned RAM for `>= 20 tok/s`) from
   *multi-user session state memory* (KV cache + recurrent DeltaNet state
   that can safely be compressed to LZ4/Zram and stored to NVMe between turns).

**`pascal-infer`** was built to unite Atomic/Strata-class kernel speed on
`sm_61` with **4-tier memory management and a multi-session scheduler**
in one lightweight daemon.

---

## 2. Goals, Non-Goals, and Anti-Goals

### 2.1 Goals (mandatory targets)
1. **Production speed `>= 20 tok/s`**:
   - Mainline MoE (`Qwen4-35B-A3B`, `Qwen3.6-35B-A3B`, `Qwen3-Coder-30B-A3B`, `LFM2.5-24B-A2B`): **`>= 20–42 tok/s`** effective decode.
   - Mid dense (`4B–9B` Q4): **`>= 24–45 tok/s`** with `2–4` active slots.
   - Small dense *sidecars* (`1.5B–3B`): **`>= 50–65 tok/s`** in parallel without *unloading* the MoE.
2. **Real multi-user & multi-session**:
   - Run `2–4` simultaneously active decode slots (*Token-Quantum
     Continuous Batching*, default quantum `48 tokens`) + hold
     **`16–32+` open sessions** concurrently via automatic KV/state swap
     to Tier 1 (pinned RAM), Tier 2 (LZ4/Zram), and Tier 3 (NVMe).
3. **Hard VRAM fence (`<= 7,424 MiB` of `8,192 MiB`)**:
   - Must not touch `8,000+ MiB` like Atomic today; must leave
     `>= 768 MiB` of driver/cuBLAS/scratch headroom so the peak load is
     free of `cudaErrorMemoryAllocation`.
4. **Co-resident dense sidecar (Mode A) & warm-hibernate swap (Mode B)**:
   - Small dense models (`<= 3B`) callable at any time by borrowing slabs
     from the MoE *Elastic Expert Cache* (`< 1 second` warm attach).
   - Mid dense models (`4B–9B`) can take over the GPU via *Warm-Hibernate*
     without destroying MoE KV sessions, with MoE restore `< 2 seconds`
     from pinned RAM.
5. **Drop-in OpenAI gateway backend**:
   - Fully compatible with `LiteLLM`, `Corvus Gateway`, `Open WebUI`, and
     coding-agent CLIs (Claude Code / Pi / Roo / Continue):
     `/v1/chat/completions`, `/v1/completions` (including FIM), SSE
     streaming, tool/function calling, `reasoning_effort`, and Prometheus
     `/metrics`.

### 2.2 Non-Goals (deliberately not done)
- **No training / fine-tuning / LoRA training support** (fast *inference* only).
- **No multi-vendor GPU pursuit** (AMD ROCm, Apple Metal, Intel SYCL, or
  Hopper/Blackwell Tensor Core `sm_90`/`sm_120` features). 100% focus on
  **NVIDIA Pascal `sm_61` (CUDA 12.x)** so the code stays lean and free of
  heavy abstraction branches.
- **Does not force >8 GB dense models (e.g. Dense 27B FP16 / Q4 16 GB) to
  20 tok/s**: physically, PCIe 3.0 x16 (`12 GB/s`) reading 10 GB of dense
  weights from RAM every token is capped at `~1.2 tok/s`. For the
  24B–35B class, the `>= 20 tok/s` target is reached via **MoE
  (`A2B`–`A4B`)** architectures; dense `27B` is only supported in extreme
  quantization (`IQ2_XXS` / `Ternary Q2_0`, `<= 7.4 GB`, full VRAM at
  `~9–14 tok/s`) as an optional model.
- **No new chat WebUI** (the UI is already handled by Open WebUI & Corvus).

### 2.3 Anti-Goals (design failures even if the code runs)
- **Blind page-fault swapping on active weights**: letting per-token-read
  layer weights hit Linux OS swap to NVMe (tok/s collapses to `< 0.5 tok/s`
  and destroys SSD lifespan). Zram/Swap/NVMe tiers may **only** hold
  *paused KV sessions*, *shared prefix snapshots*, and *cold mmap lookup tables*.
- **Single-request lock**: locking a global mutex while one request prefills
  8,000 tokens so other users freeze for 30 seconds (must use *chunked
  prefill* `256–512` tokens interleaved with active-slot decode steps).
- **External tokenizer dependency**: requiring manual per-model tokenizer
  folder extraction prone to vocab mismatches like `atomic-engine` today
  (the tokenizer must be read directly from GGUF metadata in memory).

---

## 3. Hardware physical limits & architecture consequences

| Resource | Actual spec (reference host) | Direct design consequence for `pascal-infer` |
|---|---|---|
| **GPU Compute** | Quadro P4000 (`GP104`, `sm_61`), 14 SM (1792 cores), driver `580.178.04` | No Tensor Cores, no BF16, FP16 only 1:64 (`0.08 TFLOPS`). Decode must use **`__dp4a` INT8 (`21.2 TOPS`)**; prefill must use **Wide-Dequant + FP32 `cublasSgemm` (`5.3 TFLOPS`)**. |
| **GPU VRAM & MMU** | `8,192 MiB` GDDR5 (`243 GB/s`), VMM granule **`2 MiB`** | VMM **AVAILABLE** (verified: `cuMemCreate`/`cuMemMap`/`cuMemSetAccess` succeed). **VMM Elastic Arena** (`2 MiB` chunks) + **handle aliasing** for shared prefixes are mandatory; `cudaMalloc` slab *fallback* if the probe fails. |
| **PCIe Bus** | PCIe 3.0 x16 (`~12.2 GB/s` practical H2D/D2H) | Expert-miss RAM→GPU transfer budget ≤ `250 MB/token` so the PCIe penalty stays `< 20 ms/token` (or is computed in parallel by AVX2 CPU). |
| **Host CPU** | Intel Core i5-8400T (6 physical cores @ 1.7–3.3 GHz, AVX2+FMA, **no AVX-512**) | The container should ideally be raised to `6` cores: `4–5` pinned threads for the AVX2 cold-expert tail, `1–2` threads for Tokio HTTP + LZ4 + NVMe I/O. AVX-512 instructions must never be emitted. |
| **Container & Host RAM** | `24,000 MiB` in the container (`30 GiB` physical on the PVE host), `memlock: unlimited` | Maximum `15–16 GiB` for the pinned host pool (`cudaHostAlloc`), the rest for OS/other containers + Linux page cache + LZ4 buffers (`~2–3 GiB`). |
| **Zram & Swap** | PVE host: `7.7 GiB zram0` (prio 100) + `8 GiB LVM swap` (prio -1); container: `4 GiB` virtual swap | Because the unprivileged container cannot call `zramctl`, the engine has an **in-engine LZ4 Compressed KV Tier (Tier 2)** in RAM, with host Zram as a second OS safety net. |
| **NVMe Storage** | Crucial P1 1 TB (`CT1000P1SSD8`, QLC NVMe, `~1.5–2.0 GB/s` seq read) | Very fast for sequential KV snapshots (`64–256 MB` in `40–150 ms`) and read-only `mmap` of the `21.7 GB` n-gram table, but avoid excessive small random writes (use append/block-aligned `256 KiB` writes to preserve QLC lifespan). |

---

## 4. Approach comparison & why Approach C was chosen

| Criterion | Approach A: Clean-room pure Rust + CUDA from scratch | Approach B: Monolithic C++ fork of `atomic-engine` (`strata-poly`) | **Approach C (CHOSEN): Hybrid Rust memory/control plane + C/CUDA `sm_61` kernel library** |
|---|---|---|---|
| VRAM slab control & co-resident sidecar | Very high | Hard (1-model-per-process assumption baked into >200K LOC of C++) | **Very high** (every device pointer allocation owned by `pascal-mem` in Rust) |
| Speed of exotic-quant support (`IQ2_XXS`, `IQ3_XXS`, `GSQ-RCO`, `PLE`, `DeltaNet`) | Slow & precision-bug-prone when rewritten from scratch | Fast (already exists) | **Fast & accurate** (adapts proven MIT `.cu` units & AVX2 `.cpp` directly behind a clean C-ABI) |
| Multi-user concurrency, SSE, LZ4, async NVMe safety | Excellent (Tokio/Rust) | Race-prone / depends on the Python `server.py` wrapper | **Excellent** (100% native Rust, no Python wrapper) |
| Maintainability | Easy | Heavy | **Modular** (sharp boundary: C/CUDA = pure *stateless compute kernels*; Rust owns *state, memory, scheduling, I/O*) |

**The golden principle of Approach C:**
> **`libpascal_sm61` (C/CUDA + AVX2) is *stateless with respect to large
> memory allocations*.** The C/CUDA library **must not** call large
> `cudaMalloc` behind the scenes; every weight buffer, expert-cache slab,
> KV page table, and scratch workspace is allocated by **Rust
> (`pascal-mem`)** and passed to the C-ABI as *raw device/pinned pointers*
> + `cudaStream_t`.

---

## 5. `pascal-infer` system architecture diagram

```text
+---------------------------------------------------------------------------------------------------+
|                                   pascal-inferd (Single Process)                                  |
|                                                                                                   |
|  +---------------------------------------------------------------------------------------------+  |
|  | 1. API & Gateway Layer (Rust: axum + tokio)                                                 |  |
|  |   - OpenAI REST/SSE: POST /v1/chat/completions, /v1/completions (FIM), GET /v1/models       |  |
|  |   - Session & Admin: POST /v1/sessions/{id}/pin|evict, POST /v1/vram, GET /health, /metrics |  |
|  |   - Integrated GGUF Tokenizer + Jinja2 Chat Template + Reasoning (<think>) & Tool Parser    |  |
|  +----------------------------------------------+----------------------------------------------+  |
|                                                 |                                                 |
|                                                 v                                                 |
|  +---------------------------------------------------------------------------------------------+  |
|  | 2. Token-Quantum Multi-Slot Scheduler (Rust: pascal-sched)                                  |  |
|  |   - Prefix Radix Tree (detects shared system prompts / coding-agent repo context)           |  |
|  |   - Chunked Prefill Queue (256-512 tok chunks so active decode slots never block)           |  |
|  |   - Active Decode Group (2-4 MoE slots / 2-6 Dense slots) + Quantum Preemption (48 tok/turn) |  |
|  |   - Residency Router: Normal MoE  <-->  Mode A (Dense <=3B Sidecar)  <-->  Mode B (4B-9B)   |  |
|  +----------------------------------------------+----------------------------------------------+  |
|                                                 |                                                 |
|                                                 v                                                 |
|  +---------------------------------------------------------------------------------------------+  |
|  | 3. 4-Tier Memory & VMM Arena (Rust: pascal-mem)                                              |  |
|  |                                                                                             |  |
|  |  [TIER 0: VRAM VMM Arena — one 7,120 MiB VA window + 1,024 MiB Driver/Scratch Guard]        |  |
|  |    * Core Weights Chunks  * Elastic Expert Cache (LFU-Aging, 2 MiB granule)                |  |
|  |    * Paged KV Chunks (Q8_0/Q4_0, 32 tok/page, aliased for inter-session shared prefix)      |  |
|  |           ^                              ^                               ^                  |  |
|  |           | Async H2D/D2H DMA            | Swap < 15 ms                  | Warm Restore     |  |
|  |           v                              v                               v                  |  |
|  |  [TIER 1: Pinned Host RAM — ~15 GiB cudaHostAlloc]                                          |  |
|  |    * Cold Routed MoE Experts   * Warm Paused Session KV/State   * Dense/MoE Core Mirror    |  |
|  |                                          |                                                  |  |
|  |                                          v Compress/Decompress (>3 GB/s, ~2.5x saving)       |  |
|  |  [TIER 2: Compressed RAM Pool — In-Engine LZ4 Block Store + Host Zram Safety Net]          |  |
|  |    * Idle Multi-User KV Pages  * Shared Coding-Agent Prefix Checkpoints                     |  |
|  |                                          |                                                  |  |
|  |                                          v Async Block I/O (256 KiB aligned, BLAKE3 keyed)  |  |
|  |  [TIER 3: NVMe Persistent Store — nvme-cache/ + Read-Only mmap]                             |  |
|  |    * Persistent 16K-32K Session Snapshots   * mmap PLE N-Gram 21.7GB & Cold GGUF Shards    |  |
|  +----------------------------------------------+----------------------------------------------+  |
|                                                 | C-ABI FFI (zero-copy device & pinned ptrs)      |
|                                                 v                                                 |
|  +---------------------------------------------------------------------------------------------+  |
|  | 4. Stateless Compute Plane (C/CUDA 12 sm_61 + C++17 AVX2: libpascal_sm61)                   |  |
|  |   - Stream 0 (Compute): __dp4a Matvec, Wide-Dequant + cublasSgemm FP32, Paged Flash-Attn,   |  |
|  |                         Gated DeltaNet / ShortConv / Loop, Router Top-K, PLE Post-Ops       |  |
|  |   - Stream 1 (H2D DMA): Async Expert Promotion & KV Page Swap-In                            |  |
|  |   - Stream 2 (D2H DMA): Async KV Page Swap-Out                                              |  |
|  |   - AVX2 Thread Pool (4-5 threads): Parallel Cold-Expert Tail Compute (no PCIe upload)     |  |
|  +---------------------------------------------------------------------------------------------+  |
+---------------------------------------------------------------------------------------------------+
```

---

## 6. Target project workspace structure (Phase 0+)

When the builder starts implementing Phase 0+, the repository structure
to form is:

```text
pascal-infer/
├── README.md
├── AGENTS.md
├── Cargo.toml                         # Rust workspace root
├── rust-toolchain.toml                # Pin stable Rust (>= 1.85 / 1.100 on the reference host)
├── config/
│   ├── pascal-infer.toml              # Main config: VRAM slabs, tier limits, model registry
│   └── models.d/                      # Per-model profiles (qwen4.toml, qwen36.toml, coder30b.toml, sidecars.toml)
├── docs/                              # Blueprint & technical specs (01 to 05)
├── kernels/                           # C/CUDA 12 sm_61 + AVX2 Compute Library (libpascal_sm61)
│   ├── CMakeLists.txt                 # Static/shared lib target, -arch=sm_61, -mavx2 -mfma
│   ├── include/
│   │   └── pascal_sm61.h              # The single public C-ABI contract to Rust
│   ├── cuda/
│   │   ├── ctx_streams.cu             # cuBLAS handle, CUDA streams & event sync
│   │   ├── quant_act.cu               # F32 -> Q8_1 activation quantizer
│   │   ├── dp4a_mmvq.cu               # __dp4a matvec (Q2_K..Q8_0, IQ2_*, IQ3_*, IQ4_*, TQ2_0, GSQ)
│   │   ├── dequant_gemm_f32.cu        # Wide dequant sm_61 + cublasSgemm FP32 prefill
│   │   ├── paged_attn_sm61.cu         # Slab-indirect Paged Flash-Decoding & Prefill Attention (Q8_0/Q4_0)
│   │   ├── deltanet_ssm.cu            # Gated DeltaNet (Qwen3.5/3.6/4) & ShortConv (LFM)
│   │   ├── moe_dispatch.cu            # Top-K router, Mode-8 expert gather, shared expert
│   │   ├── ple_norm_rope.cu           # RMSNorm, RoPE/MRoPE, SwiGLU/GeGLU, PLE n-gram add, GPU sampler
│   │   └── inkling_loop.cu            # Inkling-2-Mini loop/chain kernel (Phase 4b)
│   ├── cpu/
│   │   ├── avx2_experts.cpp           # AVX2+FMA cold-expert matvec (4-5 worker threads, zero AVX-512)
│   │   └── ngram_gather.cpp           # Fast mmap PLE n-gram row gather into pinned staging buffer
│   └── tests/
│       └── kernel_parity_tests.cu     # CTest bitwise/epsilon parity vs FP32 reference
├── crates/
│   ├── pascal-kernels-ffi/            # build.rs (CMake/nvcc + rpath fix) & safe Rust wrapper over pascal_sm61.h
│   ├── pascal-gguf/                   # Multi-shard GGUF v3 mmap reader & tensor metadata validator
│   ├── pascal-tok/                    # In-GGUF BPE/SentencePiece tokenizer, Jinja2 templates, tool/think parser
│   ├── pascal-mem/                    # 128 MiB VRAM Slab Broker, Paged KV, LFU-Aging Expert Cache, LZ4 & NVMe tiers
│   ├── pascal-models/                 # Forward-pass graph executor (Qwen2/3, Qwen3-MoE, Qwen3.5/3.6, Qwen4, LFM, Inkling)
│   ├── pascal-sched/                  # Radix prefix tree, chunked prefill, token-quantum batcher, Mode A/B switcher
│   └── pascal-inferd/                 # Main server binary (axum OpenAI API, SSE, Prometheus /metrics, CLI)
├── deploy/
│   ├── Dockerfile.cuda12-sm61         # Production container on the ai-net network
│   ├── docker-compose.yml             # pascal-infer service (GPU, ulimit memlock, ro models & nvme-cache mounts)
│   └── pve-host-tuning.sh             # Optional script run only on the PVE host (cores, zram, sysctl)
└── scripts/
    ├── bench_matrix.py                # Single- & multi-user (4-8 sessions) apples-to-apples tests vs baseline
    └── verify_gateway_compat.py       # Tests streaming, tool-calls, FIM, reasoning_effort, and Mode A/B switching
```

---

## 7. The two dense+MoE coexistence modes in detail

### 7.1 Mode A — Co-Resident "Sidecar" (`Dense <= 3B` + `MoE 20B–35B`)
Used when the main MoE model is actively serving users and a request
arrives for a fast small model (e.g. `Qwen2.5-Coder-1.5B` for IDE FIM
autocomplete or `LFM3-1.7B` for fast classification/routing/summaries):
1. `pascal-sched` detects the target model tagged
   `residency_class = "sidecar"` (needs `12–14 slabs` = `1,536–1,792 MiB`,
   including `256 MiB` sidecar KV).
2. `pascal-mem` **does not unload the MoE core and does not evict active
   MoE paged KV**. It calls `expert_cache.shrink_to(min_slabs)` to release
   the `13` coldest MoE expert slabs in `< 5 ms` (just flipping the slab
   ownership bitmap & GPU expert hash table).
3. Sidecar dense weights are copied from the *Tier 1 Pinned Mirror* (or
   *Tier 3 NVMe mmap*) into those `13 slabs` using `Stream 1 (H2D DMA)`
   (`~1.2 GB` done in `~110 ms` from RAM or `~650 ms` from NVMe) **while
   the MoE keeps finishing its in-flight decode step**.
4. The scheduler interleaves sidecar decode/prefill batches
   (`55–65 tok/s`) alternately per-step with the MoE (`~20–28 tok/s`
   while its cache is shrunk).
5. After no sidecar requests for `sidecar_ttl_secs` (default
   `120 seconds`), the `13 slabs` are automatically returned to the MoE
   *Elastic Expert Cache*.

### 7.2 Mode B — Warm-Hibernate Swap (`Dense 4B–9B` ⇄ `MoE 20B–35B`)
Used when a request arrives for a mid dense model needing
`24–40 slabs` (`3.0–5.0 GB` of weights, e.g. `Qwen2.5-Coder-7B`,
`DeepSeek-R1-7B`, `Qwen3-VL-4B`, `Ornith-9B`):
1. The scheduler waits for the current token step to finish (`< 45 ms`),
   then **parks every open MoE session's KV pages & DeltaNet state**
   from VRAM to Tier 1 (pinned RAM) via `Stream 2 (D2H DMA)`
   (`2.0 GB` of KV done in `~170 ms`), then compresses in the background
   to Tier 2 (LZ4) and *checkpoints* to Tier 3 (NVMe).
2. All MoE slabs in VRAM are marked free (without closing the process
   or losing the MoE `mmap`/RAM mirror!).
3. The `4B–9B` dense model loads into VRAM slabs (`~0.4–2.2 seconds`
   depending on page-cache/RAM warmth) and immediately runs with
   **2–6 parallel active slots (`25–45 tok/s`)**.
4. When the turn returns to the MoE, the MoE core (`~2.4 GB`) is DMA'd
   back to VRAM (`~220 ms` from the pinned mirror / `~1.3 s` from page
   cache), active user-session KV pages are pulled back from Tier 1/2
   (`~50–120 ms`), and the conversation continues **without re-prefilling
   the long prompt**.
   - *Anti-thrash guard:* to prevent ping-pong when two users request the
     MoE and a 7B dense in the same second, Mode B has
     `min_dwell_ms = 2500` (2.5 s minimum residency or at least 1 completed
     `48-token` quantum before swapping back).

---

## 8. End-to-end request lifecycle (Chat & Coding Agent)

1. **Ingress & tokenization**: a `POST /v1/chat/completions` request arrives
   at `pascal-inferd`. `pascal-tok` applies the model's Jinja2 template
   (including *tools* schema and `reasoning_effort: none|low|medium|high`
   control) into a `token_ids` sequence.
2. **Prefix & session lookup (4-tier lookup)**:
   - `pascal-sched` hashes the prefix in blocks of `32 tokens` (aligned
     with KV page size).
   - Radix-tree check:
     - Hit in **Tier 0 (VRAM)**: reuse KV pages directly (*zero copy*, `0 ms`).
     - Hit in **Tier 1 (pinned RAM)**: schedule async H2D DMA into a free
       KV slab (`< 5 ms` for an 8K context).
     - Hit in **Tier 2 (LZ4 RAM)**: parallel-decompress into a pinned
       staging buffer (`< 12 ms` for an 8K context) then H2D DMA.
     - Hit in **Tier 3 (NVMe cache)**: sequentially read compressed blocks
       from SSD (`~35–80 ms` for a 16K coding-agent context — saving
       **5–15 seconds** of re-prefill!).
3. **Chunked prefill**: new tail tokens not in cache are processed in
   `256`- or `512`-token chunks via the `Wide-Dequant + FP32 cublasSgemm`
   path. Between prefill chunks, the scheduler runs 1–2 decode tokens for
   other streaming users so their SSE flow never stutters.
4. **Quantum batched decode**:
   - Sessions enter the *Active Decode* group (`max_active_decode = 2`
     default on 35B MoE; `4` on Dense 4B/7B).
   - On every decode step:
     - For `Qwen4` models with a PLE n-gram: the CPU has already prepared
       the previous token's n-gram row from NVMe `mmap` into a small pinned
       buffer (`< 64 KiB`).
     - In every MoE layer: the Router selects Top-K experts for all tokens
       in the micro-batch. Experts that **HIT** in VRAM run immediately on
       the `sm_61` `__dp4a` kernel; **MISS** experts split smartly:
       (a) experts whose frequency score rises past the promotion threshold
       are async-DMA'd to VRAM to be used & kept, while
       (b) one-shot *cold tails* are computed concurrently by 4–5 AVX2 CPU
       threads in pinned RAM and their result (`[hidden_dim]` FP32, only
       `~16 KiB`!) is sent to the GPU to be summed.
5. **Streaming & session parking**: every token is sent immediately via SSE
   chunks. Once generation finishes
   (`finish_reason: stop | tool_calls | length`) or the quantum is exhausted
   under queue pressure, the session's KV pages demote gradually from
   Tier 0 → Tier 1 → Tier 2 → Tier 3 by idle age.

---

## 9. Locked decisions vs builder freedom

### Locked (must be followed)
- Project location on the reference host; target architecture
  **Approach C** (Rust + C/CUDA 12 `sm_61` FFI).
- VRAM allocation based on the **VMM Elastic Arena** (`2 MiB` granule, one
  VA window, hard cap `<= 7,120 MiB` physical) with **handle aliasing** for
  shared KV prefixes, plus a `cudaMalloc` slab **fallback** when the VMM
  probe fails. Kernels always receive `uint64_t` device VAs so both modes
  are identical to kernels.
- Explicit 4-Tier hierarchy (VRAM → pinned RAM → in-engine LZ4 + host Zram
  → NVMe Cache/mmap), **not** OS swap on active weights.
- Mode A (≤3B co-resident dense sidecar) and Mode B (4B–9B warm-hibernate)
  support.
- OpenAI API compatibility for `LiteLLM` & `Corvus Gateway`, staging port
  `18100`.

### Left to the builder (flexible while targets pass)
- Internal supporting Rust crates (e.g. `axum` vs `hyper`, `minijinja` for
  chat templates, `lz4_flex` vs C `lz4` binding, `blake3` vs `xxhash-rust`
  for KV block keys).
- KV micro-page size (`16` vs `32` tokens per page) and physical chunk size
  (`2` vs `4` MiB), as long as fragmentation `< 3%` and per-session swap
  `< 20 ms`.
- LFU-aging expert-cache heuristic constants & prefill chunk size
  (`256` vs `512`) tuned from real Phase 3–4 profiling.
