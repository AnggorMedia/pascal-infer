> **Historical design document (December 2025, Indonesian body).** Predates the production architecture in docs/10-12; retained for provenance. Current documentation: README.md and docs/10-12.

# 05 — Implementation Roadmap & Acceptance Plan (`Phase 0` – `Phase 6`)

This document is the staged execution guide for AI Builders / Engineers
implementing **`pascal-infer`**. **Every phase has a measurable
*Acceptance Gate*** — do not proceed to the next phase before the current
phase's gate passes 100%.

---

## Toolchain already available on the reference host

Builders can build directly on the reference host using one of two
pre-installed environments:
1. **Native on the host:** `/bin/nvcc` (CUDA `12.4.131`), `/bin/gcc` &
   `/bin/g++`, `/bin/cmake`, `/bin/ninja`, `libcuda.so.580.178.04` in
   `/usr/lib/x86_64-linux-gnu` *(install `rustup` to `/root/.cargo` if not
   present on the host, or copy the toolchain from the `ghost-build`
   container)*.
2. **Live `ghost-build` container on the host:** image
   `nvidia/cuda:12.9.1-devel-ubuntu24.04` with `nvcc 12.9.86` and
   `cargo 1.100.1`.
   - **REMEMBER TRAP #1 (`AGENTS.md`):** always export
     `LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu` and set
     `RPATH=/usr/lib/x86_64-linux-gnu`!

---

## Phase 0 — Workspace Bootstrap, `libpascal_sm61` FFI & `128 MiB` VRAM Slab Broker

### Goal
Form the Cargo + CMake CUDA 12 `sm_61` project foundation, prove the
Rust ↔ C/CUDA FFI bridge is free of `libcuda` mis-linking, and validate
`VmmArena` (`cuMemCreate`/`cuMemMap` at `2 MiB` granules, with a
`SlabArena` fallback) on the Quadro P4000.

### Files created
- `Cargo.toml`, `rust-toolchain.toml`, `LICENSE-THIRD-PARTY.md`
- `kernels/CMakeLists.txt`, `kernels/include/pascal_sm61.h`, `kernels/cuda/ctx_streams.cu`
- `crates/pascal-kernels-ffi/{Cargo.toml, build.rs, src/lib.rs}`
- `crates/pascal-mem/{Cargo.toml, src/lib.rs, src/slab_broker.rs, src/pinned_pool.rs}`
- `crates/pascal-gguf/{Cargo.toml, src/lib.rs}` (multi-shard GGUF v3 `mmap` reader + tensor metadata parser)

### Key steps
1. Implement `pascal_ctx_create` with 3 CUDA streams (`Compute`, `H2D`,
   `D2H`) + a `cublasCreate` handle and verify at runtime
   `major == 6 && minor == 1`.
2. Implement `VmmArena`: `cuMemAddressReserve` one `8 GiB` VA window,
   `cuMemCreate/cuMemMap` per **`2 MiB`** granule up to the `7,424 MiB`
   physical limit, leaving `~596 MiB` of free VRAM (measured), with a
   `SlabArena` fallback when `pascal_query_device_caps().vmm_supported == 0`.
3. Implement `PinnedHostPool` (`cudaHostAlloc(...,
   cudaHostAllocPortable)`), test an `8 GiB` allocation exploiting
   `lxc.prlimit.memlock: unlimited`, and measure H2D/D2H DMA speeds to
   VRAM slabs.
4. Implement `pascal-gguf`: able to open a single GGUF and split
   2-shard files with read-only `mmap` in `< 50 ms` (the `pread`
   decision below superseded the mmap plan for tensor data).

### Phase 0 Acceptance Gate
- [ ] `ldd` / `readelf -d` on the test binary points at
  `/usr/lib/x86_64-linux-gnu/libcuda.so.1` (`580.178.04`), **not**
  `nvidia/current` (`550`).
- [ ] Allocation of `58` VRAM slabs (`7,424 MiB`) + partial release
  (`shrink`/`free`) runs `< 50 ms` with no CUDA errors; `nvidia-smi`
  reports `<= 7,650 MiB` total process usage.
- [ ] `PinnedHostPool` ↔ `VramSlab` DMA bandwidth measured
  **`>= 10.5 GB/s`** (healthy PCIe 3.0 x16).
- [ ] The `pascal-gguf` parser successfully reads headers & tensor lists
  of every GGUF file in the model directory.

---

## Phase 1 — Core `sm_61` compute kernels (`__dp4a`, Wide-Dequant FP32 SGEMM, Paged KV `Q8_0`)

### Goal
Complete and numerically validate (*bit/epsilon parity*) all basic
`sm_61` GPU kernels and AVX2 CPU kernels before assembling a full model graph.

### Files created
- `kernels/cuda/quant_act.cu` (`F32` → `Q8_1`)
- `kernels/cuda/dp4a_mmvq.cu` (`__dp4a` matvec `M = 1..16` for `Q4_0`,
  `Q8_0`, `Q2_K..Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`,
  `IQ4_XS`, `TQ2_0`, `GSQ_RCO`)
- `kernels/cuda/dequant_gemm_f32.cu` (double-buffered Wide-Dequant into a
  `128 MiB` scratch slab + FP32 `cublasSgemm` for `M > 16`)
- `kernels/cuda/paged_attn_sm61.cu` (slab-indirect `Q8_0` & `Q4_0` paged
  KV append + Split-K Flash-Decoding + Prefill GQA Attention)
- `kernels/cuda/ple_norm_rope.cu` (RMSNorm, RoPE/NeoX-RoPE, SwiGLU/GeGLU,
  GPU top-k/top-p/min-p sampler)
- `kernels/cpu/avx2_experts.cpp` (`4–5` pinned AVX2+FMA worker threads
  with a `< 5 µs` barrier)
- `kernels/tests/kernel_parity_tests.cu`

### Phase 1 Acceptance Gate
- [ ] `objdump -d` on `libpascal_sm61` confirms **0 AVX-512 instructions**
  (no `zmm`) and the presence of PTX/SASS **`dp4a.s32.s32`** instructions
  in the `sm_61` binary.
- [ ] Every quantization format passes numerical parity tests against an
  FP32 dequantization reference (`cosine_similarity >= 0.9995`,
  `max_abs_err` within quant tolerance).
- [ ] `dp4a_mmvq` micro-benchmark (`4096 × 14336`, `Q4_K` & `IQ3_XXS`,
  `M=1..4`) reaches **`>= 175 GB/s`** effective GDDR5 read bandwidth on
  the P4000.
- [ ] `dequant_gemm_f32` micro-benchmark (`M=512`, `4096 × 4096`) reaches
  **`>= 4.2 TFLOPS`** effective including wide-dequant overhead.

---

## Phase 2 — End-to-End Dense Engine, GGUF Tokenizer, Quantum Batcher & OpenAI Server

### Goal
Bring up the `pascal-inferd` server on the staging port `127.0.0.1:18100`
with full **Dense** model support (`Qwen2.5-Coder-1.5B`, `LFM3-1.7B`,
`Qwen3.5-4B` / `Qwen3-VL-4B` text, `Qwen2.5-Coder-7B`, `DeepSeek-R1-7B`)
at **multi-slot parallel (`2–6` slots)**.

### Files created
- `crates/pascal-tok/{Cargo.toml, src/lib.rs, src/bpe.rs, src/template.rs, src/stream_parser.rs}`
  (vocab extraction straight from GGUF, Jinja2 templates, `<think>` /
  `reasoning_effort` & `tool_calls` parsers)
- `crates/pascal-models/{Cargo.toml, src/lib.rs, src/qwen_dense.rs, src/lfm_dense.rs}`
  *(note: `Qwen3.5-4B` uses hybrid Gated-DeltaNet layers — include
  `kernels/cuda/deltanet_ssm.cu` in this phase or at the start of
  Phase 4; `Qwen2.5-Coder-1.5B/7B` & `DeepSeek-R1-7B` are pure GQA
  Transformers for the fastest bring-up!)*
- `crates/pascal-sched/{Cargo.toml, src/lib.rs, src/radix_prefix.rs, src/quantum_batcher.rs}`
- `crates/pascal-inferd/{Cargo.toml, src/main.rs, src/openai_api.rs, src/metrics.rs}`
- `config/pascal-infer.toml`

### Phase 2 Acceptance Gate
- [ ] With no external tokenizer folder at all, `pascal-inferd` loads
  `Qwen2.5-Coder-1.5B` and `qwen2.5-coder-7b`GGUFs directly and answers
  chat & Python-code prompts correctly via
  `curl http://127.0.0.1:18100/v1/chat/completions`.
- [ ] Measured single-slot speeds on the P4000:
  - `Qwen2.5-Coder-1.5B`: **`>= 55 tok/s`**
  - `Qwen2.5-Coder-7B` / `DeepSeek-R1-7B`: **`>= 28 tok/s`**
- [ ] 4-concurrent-request test (`--max-active-decode 4`,
  `decode_quantum = 48`) on `Qwen2.5-Coder-7B`: all four SSE streams flow
  concurrently without freezes, aggregate throughput speedup
  **`>= 1.7x`** vs sequential, peak VRAM **`<= 7,450 MiB`**.
- [ ] *Chunked prefill* test (`256` tok): while User B sends an
  `8,000-token` prompt, User A's active stream never stalls `> 200 ms`.

---

## Phase 3 — 4-Tier Session/Prefix Offload (`VRAM → Pinned RAM → LZ4/Zram → NVMe`)

### Goal
Enable VRAM savings for dozens of multi-user sessions and long-context
coding agents (`16K–32K`) via in-engine LZ4 compression and persistent
`.pskv` storage on NVMe.

### Files created
- `crates/pascal-mem/src/session_bundle.rs` (`KvPage` +
  `RecurrentCheckpoint` every 512 tokens & at message boundaries)
- `crates/pascal-mem/src/tier2_lz4.rs` (parallel KV block
  compress/decompress with `lz4_flex`)
- `crates/pascal-mem/src/tier3_nvme.rs` (BLAKE3-checksummed `.pskv`
  format in `nvme-cache/`, atomic `256 KiB`-aligned writes, 32 GiB LRU GC)

### Phase 3 Acceptance Gate
- [ ] Simulation of **20 alternating active coding-agent sessions**
  (each an `8,192-token` context = `163,840 tokens` total, far beyond
  8 GB VRAM capacity!):
  - 0 OOM errors (`VRAM <= 7,424 MiB`),
  - Session resume from Tier 1 (pinned RAM) **`< 25 ms`**,
  - Session resume from Tier 2 (LZ4 RAM) **`< 60 ms`** with measured
    compression ratio **`>= 2.0x`**,
  - `16K-token` session resume from Tier 3 (NVMe `.pskv`) **even after
    the `pascal-inferd` process restarts**: TTFT **`< 250 ms`** (vs
    `~8–15 seconds` of full re-prefill!), answer identical to a
    non-evicted session.

---

## Phase 4 — Hybrid MoE Engine (`Qwen3-Coder-30B`, `Qwen3.6-35B`, `Qwen4-35B` + PLE, `LFM2.5-24B`)

### Goal
Bring up the core `sm_61` MoE heart: *Elastic Expert Cache*
(`LFU-Aging` + `Static Prior`), overlapped GPU Hits + Async PCIe DMA +
4–5 AVX2 CPU Tail Threads execution, Gated-DeltaNet/QSA layers, and
`mmap` PLE N-Gram `21.76 GB` without RAM pinning.

### Files created
- `kernels/cuda/deltanet_ssm.cu` (SIMT-FP32 Gated DeltaNet for
  `Qwen3.5` / `Qwen3.6` / `Qwen4` + ShortConv `LFM`)
- `kernels/cuda/moe_dispatch.cu` & `kernels/cpu/ngram_gather.cpp`
- `crates/pascal-mem/src/expert_cache.rs` (LFU-Aging + Static Profile
  loader + `shrink_to` / `grow_to` slab API)
- `crates/pascal-models/src/{qwen3_moe.rs, qwen36_moe.rs, qwen4_moe.rs, lfm2_moe.rs}`
- *(optional Phase 4b)* `kernels/cuda/inkling_loop.cu` &
  `crates/pascal-models/src/inkling2.rs` for `Inkling-2-Mini-IQ2`

### Phase 4 Acceptance Gate (main target `>= 20 tok/s`)
- [ ] All main MoE models run inside the VRAM fence
  **`<= 7,424 MiB`** (never touching `8,000 MiB`!) with correct factual
  & coding answers (`reasoning_effort: "none"` and `"low"` alike):
  - **`Qwen4-35B-A3B` (GSQ IQ3_XXS + `21.7G ngram`):** warm decode
    **`>= 32–42 tok/s`** (1 slot) and **`>= 25–35 tok/s` aggregate**
    (2 active slots), `2K` prefill **`>= 160 tok/s`**, pinned-RAM RSS
    `<= 16 GiB` (the 21.7 GB n-gram file proven not fully pinned).
  - **`Qwen4-35B-Uncensored` (AD-IQ3_S):** warm decode **`>= 24–32 tok/s`**.
  - **`Qwen3.6-35B-A3B` (UD-Q4_K_XL, MTP skipped):** warm decode
    **`>= 22–34 tok/s`**, contexts up to `32K` stable via paged KV +
    DeltaNet checkpoints.
  - **`Qwen3-Coder-30B-A3B` (UD-Q3_K_XL):** warm decode
    **`>= 21–27 tok/s`** at `16K` coding context (up from `19.8 tok/s`
    `llama.cpp`, plus `2` active slots + persistent NVMe KV!).
  - **`LFM2.5-24B-A2B` (Q4_K_M):** warm decode **`>= 22–30 tok/s`**
    (up past `llama.cpp`'s `18.6 tok/s`).
- [ ] Multi-session stress test: **6 parallel users** send chat & coding
  tasks concurrently to `Qwen4-35B-A3B` (`max_active_decode = 2`,
  `decode_quantum = 48`): all 6 requests succeed `200 OK`, no GPU Xid
  errors, no starvation.

---

## Phase 5 — Mode A (Co-Resident Dense Sidecar) & Mode B (Warm-Hibernate Swap)

### Goal
Prove a small dense model (`<= 3B`) can join multi-session *co-resident*
with an MoE without unload, and a mid dense model (`4B–9B`) can swap in
via *Warm-Hibernate* in `< 2 seconds` without losing MoE session context.

### Files created
- `crates/pascal-sched/src/residency_router.rs` (Normal MoE ⇄ Mode A
  Sidecar ⇄ Mode B Hibernate state machine + anti-thrash
  `min_dwell_ms = 2500` + `sidecar_ttl_secs = 120`)
- `scripts/verify_gateway_compat.py`

### Phase 5 Acceptance Gate
- [ ] **Mode A (Sidecar) test:** while `Qwen4-35B-A3B` actively streams a
  long answer for User 1, User 2 sends a FIM request to
  `Qwen2.5-Coder-1.5B`:
  - `ExpertCache` shrinks by `13 slabs` automatically,
    `Qwen2.5-Coder-1.5B` attaches within **`< 1.0 second`**
    (`< 0.3 s` if warm in RAM), answers at **`>= 50 tok/s`** while User 1's
    `Qwen4-35B` stream **never breaks** and keeps running
    **`>= 18–24 tok/s`**!
  - After idle, the `13 slabs` return to `Qwen4-35B` and Qwen4 speed
    recovers to `35+ tok/s`.
- [ ] **Mode B (Warm-Hibernate) test:** a `12K-token` coding session on
  `Qwen3.6-35B` is parked because a request batch arrives for
  `Qwen2.5-Coder-7B` (`>= 28 tok/s`, 3 parallel users); when the turn
  returns to `Qwen3.6-35B`, the model + `12K-token` session is active
  again within **`< 2.5 seconds`** without re-prefilling 12K tokens!

---

## Phase 6 — `ai-net` Containerization, Monitoring Dashboard & `LiteLLM` / `Corvus` Integration

### Goal
Package `pascal-infer` for daily production alongside `LiteLLM`,
`Prometheus/Grafana`, and `Corvus Gateway`.

### Files created
- `deploy/Dockerfile.cuda12-sm61` & `deploy/docker-compose.yml`
  (network `ai-net`, `--gpus all`, `--ulimit memlock=-1:-1`, mounts
  `models:ro` and `nvme-cache:rw`)
- `deploy/pve-host-tuning.sh` (optional, run on the PVE host)
- `scripts/bench_matrix.py` & final report `docs/BENCHMARK-PRODUCTION.md`

### Phase 6 Acceptance Gate
- [ ] The `pascal-infer` container passes a `24-hour / 500-request soak
  test` (mix of chat, coding-agent tool-calling, FIM sidecar, and Mode B
  swaps) with **0 OOM, 0 memory leaks, 0 GPU Xid errors**.
- [ ] The `/metrics` endpoint is scraped by the host's Prometheus (`:9090`).
- [ ] End-to-end tests via `LiteLLM (:4000)` and `Open WebUI (:3000)` /
  `Corvus` run smoothly with virtual API keys & Redis/Postgres token
  tracking staying accurate.

---

## Appendix: Example Configuration Schema (`config/pascal-infer.toml`)

```toml
[server]
bind = "0.0.0.0:8080"            # Use "127.0.0.1:18100" when staging outside Docker
api_key = ""                     # Empty = delegate authentication to LiteLLM / Corvus
metrics_enabled = true

[hardware]
cuda_device = 0                  # Quadro P4000 8 GB (sm_61)
vram_slab_size_mib = 128
vram_max_slabs = 58              # 58 * 128 = 7,424 MiB (leave >= 768 MiB guard from 8,192 MiB)
cpu_avx2_threads = "auto"        # sched_getaffinity() - 1 (3 on a 4-core container, 5 on 6-core)

[memory_tiers]
tier1_pinned_ram_max_mib = 15360 # 15 GiB pinned pool (safe inside 24 GiB container RAM)
tier2_lz4_ram_max_mib = 2560     # 2.5 GiB physical RAM (~6-7 GiB effective compressed KV)
tier3_nvme_cache_dir = "/opt/ai-stack/pascal-infer/nvme-cache"
tier3_nvme_max_gib = 32
tier1_idle_demote_secs = 30
tier2_idle_flush_secs = 300

[scheduler]
prefill_chunk_tokens = 256
decode_quantum_tokens = 48
kv_page_tokens = 32
default_kv_dtype = "q8_0"
recurrent_checkpoint_interval = 512
sidecar_ttl_secs = 120
mode_b_min_dwell_ms = 2500

[models.Qwen4-35B-A3B]
role = "primary_moe"
gguf_shards = [
  "/root/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
]
ple_ngram_mmap = "/root/models/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
expert_profile = "/root/atomic-engine/terminal/data/expert-profile-qwen4.txt"
max_context_per_session = 16384
max_active_decode = 2
expert_cache_default_slabs = 22
expert_cache_min_slabs_with_sidecar = 9
default_thinking_budget = 256

[models.Qwen3_6-35B-A3B]
alias = "Qwen3.6-35B-A3B"
role = "primary_moe"
gguf_shards = ["/root/models/Qwen3.6-35B-A3B-MTP-GGUF.gguf"]
skip_mtp_weights = true          # MTP is slower on P4000 sm_61
max_context_per_session = 32768
max_active_decode = 2
expert_cache_default_slabs = 23
expert_cache_min_slabs_with_sidecar = 10

[models.Qwen3-Coder-30B]
role = "primary_moe"
gguf_shards = ["/root/models/Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf"]
max_context_per_session = 32768
max_active_decode = 3
expert_cache_default_slabs = 26
expert_cache_min_slabs_with_sidecar = 13

[models.Qwen2_5-Coder-1_5B]
alias = "Qwen2.5-Coder-1.5B"
role = "sidecar_dense"           # Mode A: lives alongside the MoE without unload!
gguf_shards = ["/root/models/Qwen2.5-Coder-1.5B-Instruct-GGUF.gguf"]
keep_warm_in_tier1 = true
slabs_required = 13              # 10 weights + 3 KV
max_context_per_session = 8192
max_active_decode = 4

[models.LFM3]
role = "sidecar_dense"           # Mode A: ultra-fast chat/router alongside the MoE
gguf_shards = ["/root/models/lfm3-1.7b.gguf"]
keep_warm_in_tier1 = false
slabs_required = 13
max_context_per_session = 8192
max_active_decode = 4

[models.Qwen2_5-Coder-7B]
alias = "Qwen2.5-Coder-7B"
role = "hibernate_dense"         # Mode B: warm-hibernate the MoE, MoE KV sessions stay intact!
gguf_shards = ["/root/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf"]
max_context_per_session = 16384
max_active_decode = 3
```

---

## Appendix A: Verified model file & reference asset list (as of Dec 2026)

All paths below were **verified to exist** when this blueprint was
written. Builders must use these exact file names in
`config/models.d/*.toml` (never invent names):

### A.1 Main MoE models (`role = "primary_moe"`)
| Model | Exact GGUF path | Size | Notes |
|---|---|---:|---|
| `Qwen4-35B-A3B` | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` **+** `...-00002-of-00002.gguf` | 15.5 GB + 21.8 GB | Shard 2 **is** the same file (hardlink) as `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (link inode `2`). Load shard 1 to VRAM/pinned, `mmap` shard 2. |
| `Qwen4-35B-A3B-Uncensored` | `Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf` **+** `-00002-of-00002.gguf` | 19.6 GB + 11.5 GB | No separate PLE n-gram shard. |
| `Qwen3.6-35B-A3B` | `Qwen3.6-35B-A3B-MTP-GGUF.gguf` | 14.1 GB | Set `skip_mtp_weights = true` (MTP hurts on P4000). |
| `Qwen3-Coder-30B-A3B` | `Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf` | 13.8 GB | `llama.cpp` comparison baseline = 19.8 tok/s. |
| `LFM2.5-24B-A2B` | `LFM2.5-24B-A2B-Q4_K_M.gguf` | 14.5 GB | `llama.cpp` comparison baseline = 18.6 tok/s. |
| `Inkling-2-Mini` *(optional Phase 4b)* | `Inkling-2-Mini-UD-IQ2_XXS.gguf` | 8.5 GB | `inkling2_loop` architecture; physical limit ~13–16 tok/s. |

### A.2 Dense sidecar models (`role = "sidecar_dense"`, Mode A)
| Model | Exact GGUF path | Size |
|---|---|---:|
| `Qwen2.5-Coder-1.5B` | `/root/models/Qwen2.5-Coder-1.5B-Instruct-GGUF.gguf` | 1.89 GB |
| `LFM3-1.7B` | `/root/models/lfm3-1.7b.gguf` | 1.85 GB |

### A.3 Dense warm-hibernate models (`role = "hibernate_dense"`, Mode B)
| Model | Exact GGUF path | Size |
|---|---|---:|
| `Qwen2.5-Coder-7B` | `/root/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf` | 4.68 GB |
| `DeepSeek-R1-7B` | `/root/models/DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf` | 4.68 GB |
| `Qwen3.5-4B` | `/root/models/Qwen3.5-4B-GGUF.gguf` | 2.74 GB |
| `Qwen3-VL-4B` (text) | `/root/models/Qwen3VL-4B-Instruct-Q4_K_M.gguf` | 2.50 GB |
| `Qwen3-VL-4B-Thinking` (text) | `/root/models/Qwen3-VL-4B-Thinking-1M-UD-Q4_K_XL.gguf` | 2.55 GB |
| `Ornith-1.5-9B` | `/root/models/Ornith-1.5-9B-uncensored-GGUF.gguf` | 5.63 GB |
| `DeepSeek-V4-Pro-Qwen3.5-9B` | `/root/models/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF.gguf` | 5.78 GB |

### A.4 Physics-bound models (`< 20 tok/s`, special needs only)
| Model | Exact GGUF path | Size | Why below 20 tok/s |
|---|---|---:|---|
| `Ternary-Bonsai-2.5-27B` | `/root/models/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` | 7.91 GB | Full-VRAM dense 27B (`~56 slabs`), GDDR5 bandwidth-bound (~12–14 tok/s). |
| `Qwen3.8-27B` | `/root/models/Qwen3.8-27B-UD-IQ2_XXS.gguf` | 7.21 GB | Full-VRAM dense 27B, IQ2_XXS dequant-heavy (~9–11 tok/s). |
| `Gemma-4-26B-A4B` | `/root/models/gemma-4-26B-A4B-it-qat-GGUF.gguf` | 14.2 GB | `A4B` active 4B but unprofiled; make it a Phase 4 candidate after the main models pass. |
| `gpt-oss-20b` | `/root/models/gpt-oss-20b-UD-Q4_K_XL.gguf` | 11.9 GB | MoE, but MXFP4/special quants; outside the blueprint's initial scope. |

### A.5 Existing supporting scripts & assets
- Comparison benchmarks: `/opt/ai-stack/bench-strata/` and
  `/opt/ai-stack/bench-inkling/` (`bench_engine.py`, `bench_short.py`,
  `bench_long.py`, `conc_test.py`, dozens of historical `result-*.json`).
- Expert profiles for cache warmup:
  `/root/atomic-engine/terminal/data/expert-profile-qwen4.txt`,
  `expert-profile-coder.bin`, `expert-profile-inkling-mini.txt`.
- Cleanest Rust+CUDA `sm_61` build reference: `/opt/ai-stack/ghost-infer/`
  (`src/cuda.rs` 12,469 lines, `src/gguf.rs`, `src/tokenizer.rs`,
  `src/server.rs`, `src/model.rs`, `src/qwen4.rs`, `src/pool.rs`).
- Pascal kernel & tuning references:
  `/root/atomic-engine/engine/src/{kernels/cuda,kernels/cpu,poly,ngram}/` +
  `/root/atomic-engine/docs/OLDER_GPUS.md` +
  `/root/atomic-engine/docs/BATCHING.md`.

---

## Appendix B: Minimum build & test commands (builder cheat sheet)

```bash
# 0. Always work inside the container, not the PVE host
pct exec 102 -- bash -lc 'cd /opt/ai-stack/pascal-infer && ls'

# 1. Build the kernels (native CUDA 12.4)
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu
export PATH=/usr/local/cuda/bin:$PATH
cd /opt/ai-stack/pascal-infer/kernels
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_COMPILER=/bin/nvcc \
      -DCMAKE_BUILD_RPATH=/usr/lib/x86_64-linux-gnu \
      -DCMAKE_INSTALL_RPATH=/usr/lib/x86_64-linux-gnu
cmake --build build -j4

# 2. Verify the binary does NOT use the old Debian libcuda stub
readelf -d build/libpascal_sm61.so | grep -i 'runpath\|rpath\|cuda'
nm -D build/libpascal_sm61.so | grep -i cuInit   # must resolve to the real libcuda.so.1

# 3. Verify no AVX-512 instructions in the CPU object (must be empty!)
objdump -d build/CMakeFiles/avx2_experts.dir/cpu/avx2_experts.cpp.o | grep -c '%zmm'

# 4. Kernel parity tests
ctest --test-dir build --output-on-failure

# 5. Run the staging server (MUST be port 18100, not 8080)
cd /opt/ai-stack/pascal-infer
cargo build --release -p pascal-inferd
./target/release/pascal-inferd --config config/pascal-infer.toml --bind 127.0.0.1:18100

# 6. Quick functional + tok/s test
curl -s http://127.0.0.1:18100/health | jq
curl -s http://127.0.0.1:18100/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen2.5-Coder-7B","messages":[{"role":"user","content":"Write a Rust fizzbuzz function"}],"max_tokens":128,"stream":true}'

# 7. Before GPU tests: politely free the idle incumbent model's VRAM!
curl -s -X POST http://127.0.0.1:8080/api/models/unload && nvidia-smi
```
