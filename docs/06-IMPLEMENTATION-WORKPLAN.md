# 06 — Execution Implementation Plan (Workplan for the Implementing Model)

> This document is a **work instruction**, not a concept blueprint (those
> are in `01`–`05`). Intended reader: the model/engineer who will **write
> code** in `/opt/ai-stack/pascal-infer/`.
> Every task has an **ID**, a command-testable **Definition of Done (DoD)**,
> and a **gate** that must pass before the next phase may start. Do not skip gates.

---

## 0. Working rules (read before writing your first line)

1. **Language**: Rust (control plane) + C/CUDA (`kernels/`, compiled with
   `nvcc -arch=sm_61`). No C++ in Rust, no large `cudaMalloc` in C.
2. **One phase = one PR = one gate**. Commit format:
   `feat(p1): dp4a matvec parity` / `fix(p3): kv page stride`.
3. **Forbidden** (will fail on sm_61 / break targets): `__half2` MMA,
   `wmma`, `mma.sync`, `cp.async` (Ampere), `__shfl_down_sync` on 64-bit
   types, float `atomicMax`, shared memory `> 48 KiB`, `-arch=sm_70+`,
   AVX-512, `cudaMallocManaged` for weights, and `cudaMalloc` on the
   request path.
4. **Every artifact needs a comparator**: kernels vs CPU/`cublasSgemm`
   reference; tokenizer vs `llama-tokenize`; tok/s vs the `llama.cpp`
   baseline on the old engine. No "probably correct".
5. **Test inside the container directly** (`pct exec 102 -- bash -lc '…'`),
   not in a build container. The `ghost-build` container is only for Rust
   compilation if native breaks.
6. **Measure before optimizing**: every phase closes with numbers in
   `bench/RESULTS.md` (date, commit, model, sessions, tok/s, VRAM, RSS).
7. **Do not touch** running production containers (`litellm*`,
   `llama-swap`, `open-webui`, `prometheus`, `grafana`, `searxng`,
   `nvidia-gpu-exporter`) before Phase 8 completes and cutover is approved.
   Test port: `18100`.

---

## 1. Dependency map (critical path)

```
T0.1 native Rust toolchain ─┐
T0.2 vmm_probe.cu ──────────┤
T0.3 workspace skeleton ────┴─> T1.1 FFI header ─> T1.2 dp4a matvec ─> T1.3 wide-dequant+cuBLAS
                                                          │                    │
T2.1 GGUF reader ─> T2.2 tokenizer parity ────────────────┴────────┬───────────┘
                                                                    v
                                                     T3.x Dense 1.5B end-to-end (GATE-3: ≥40 tok/s)
                                                                    v
                                                     T4.x MoE 35B-A3B + expert cache (GATE-4: ≥20 tok/s)
                                                                    v
                                        T5.x PagedKV + Radix + continuous batching (GATE-5: 4 sessions ≥17 tok/s each)
                                                                    v
                                     T6.x OpenAI-compat gateway (GATE-6: 6 sessions stable 60 min)
                                                                    v
                                T7.x Mode A/B sidecar switch (GATE-7: attach <1 s, restore <2.5 s)
                                                                    v
                                T8.x 24h soak + packaging + cutover (GATE-8)
```

Safe parallelism: `T2.x` (loader/tokenizer) can run alongside `T1.x`
(kernels) — two people/two worktrees.

---

## 2. Phase 0 — Environment bootstrap (0.5 day)

### T0.1 — Native Rust on the host
Fact: **the host container has no Rust yet**; only the `ghost-build`
container does. Don't depend on the container (production must be self-contained).
```bash
pct exec 102 -- bash -lc '
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.83.0
  . "$HOME/.cargo/env"; rustc -V; cargo -V
  rustup component add clippy rustfmt'
```
DoD: `rustc -V` = 1.83.x on the host without a container. Gate: none.

### T0.2 — `kernels/tests/vmm_probe.cu` (first artifact, mandatory)
This is **not** optional: the probe result decides the allocator path.
Verified fact on this machine (driver `580.178.04`, CUDA 12.4):
`VMM_SUPPORTED=1`, granule `2,097,152` B,
`AddressReserve/Create/Map/SetAccess` succeed, handle aliasing succeeds,
release+remap succeeds.
The probe implementation must use the **driver API** (`cuda.h`, `-lcuda`)
because the Debian runtime header does not expose
`cudaDevAttrVirtualMemoryManagement`:
```c
cuInit(0); cuDeviceGet(&dev, 0); cuCtxCreate(&ctx, 0, dev);          // NEVER query before cuInit
cuDeviceGetAttribute(&vmm, 102 /* VMM_SUPPORTED */, dev);
cuMemGetAllocationGranularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM); // expect 2 MiB
// test: reserve 32 MiB, create+map 32 MiB, kernel writes, host verifies, unmap+release
// test: 1 handle -> 2 VAs (aliasing), write via VA-A, read via VA-B
// test: release 8 MiB then create 8 MiB + map into the same VA gap
printf("vmm=%d granule=%llu alias=%d remap=%d\n", ...);
```
DoD: the binary prints `vmm=1 granule=2097152 alias=1 remap=1` and exits
`0`. If `vmm=0` → the engine uses the slab fallback path (see T3.2),
**never** hard-fail.

### T0.3 — Workspace skeleton
```
Cargo.toml (workspace, resolver=2, edition 2021 — NOT 2024, see AGENTS Trap #2)
crates/{pascal-inferd,pascal-sched,pascal-mem,pascal-gguf,pascal-tok,pascal-models,pascal-kernels-ffi}
kernels/{include/pascal_sm61.h, src/*.cu, src/*.cpp, tests/, CMakeLists.txt}
bench/{prompts/, bench_tps.sh, RESULTS.md}
ops/{systemd/*.service, env.example}
```
`CMakeLists.txt` must have: `set(CMAKE_CUDA_ARCHITECTURES 61)`,
`-O3 --use_fast_math -lineinfo`, link `cublas cuda`, no `rpath`.
DoD: `cmake -B build -G Ninja && ninja -C build` produces
`build/libpascal_sm61.so` + `build/vmm_probe`; `cargo build --workspace`
succeeds (empty crates with dummy `lib.rs`).

---

## 3. Phase 1 — Kernel library + FFI (3 days)

| ID | Task | Files | DoD (command) |
|---|---|---|---|
| T1.1 | Copy + tidy the C-ABI header | `kernels/include/pascal_sm61.h` | Every function in `docs/02` §1–§9 present; `nm -D build/libpascal_sm61.so \| grep pascal_ \| wc -l` ≥ function count |
| T1.2 | Port `__dp4a` matvec from `atomic-engine/engine/src/poly/wide_mmvq.cu` | `src/matvec_dp4a.cu` | Parity vs CPU-int8 for `M∈{1,2,4}`, all K (2048..9216), relative `max_abs_err < 2e-2` |
| T1.3 | Wide-dequant → FP32 `cublasSgemm` | `src/dequant_wide.cu` | Parity vs pure FP32 `cublasSgemm` on dequantized weights: `cosine > 0.9999` |
| T1.4 | Router top-k + softmax + shared-expert gate | `src/router.cu` | Vs CPU reference: identical expert indices for 10,000 random vectors; deterministic tie-break |
| T1.5 | RMSNorm + RoPE (NeoX & partial) + fused residual | `src/norm.cu` + `src/rope.cu` | Error < 1e-5 fp32; RoPE frequencies match `ref_rope.py` |
| T1.6 | Flash attention (page-major, quantized KV Q8_0 + Q4_0) | `src/attn_flash_sm61.cu` | Vs fp32 reference (small load): `max_rel_err < 3e-2` (Q8_0) / `< 8e-2` (Q4_0); **shared mem ≤ 48 KiB**, 1 block = 1 query tile. *Achieved: 1.0e-04 (Q8_0), 9.9e-05 (Q4_0), shared 16.5 KiB* |
| T1.7 | Q8_1 activation quantize + KV quantize/dequant | `src/quant_act.cu`, `src/kv_quant.cu` | Round-trip `error < 1e-3`; throughput ≥ 30 GB/s (measured `bench/qact`) |
| T1.8 | Sampler: temp/top-p/top-k/min-p + deterministic RNG | `src/sampler.cu` | Same seed → same tokens, 1,000 steps |
| T1.9 | Recurrent state (DeltaNet/ShortConv) + PLE table lookup (optional) | `src/recurrent.cu`, `src/ple.cu` | Only if Phase 4 picks a model that needs it; parity vs `inkling2.cu`/`qwen4_gdn*` |
| T1.10 | Automated parity harness | `kernels/tests/parity_main.cpp` | `./build/parity --all` prints a PASS/FAIL table, exits ≠0 on any FAIL |

**Gate-1**: T1.10 all PASS; `nvcc` produces no `sm_61` deprecation
warnings; no `wmma`/`mma` symbols in `cuobjdump -sass`.

> **STATUS 2025-12-21: Gate-1 PASSED** via `scripts/gate1.sh` — clean build,
> `35` exported `pascal_*` symbols (32 declared), no tensor-core
> instructions in SASS, no `sm_61` warnings, `parity --all` 46 tests PASS,
> `quantize_act_q8_1` `83.7 GB/s` (gate 30).
> Open note: all kernels still run on the **legacy default stream**
> (`pascal_stream_sync(id)` does not wait for it — see Trap #10).
> Per-request streams follow at T2.4 when the execution graph is built.

---

## 4. Phase 2 — GGUF loader + tokenizer (2 days)

| ID | Task | DoD |
|---|---|---|
| T2.1 | `pascal-gguf`: v3 reader + `GgufSet` shard `-00001-of-00002` | **DONE** — see status block below |
| T2.2 | K-quant dequant (Q4_K/Q6_K/Q5_K) + Q8_0/Q4_0/F16/BF16 → f32 (host, AVX2) and dp4a `vec_dot` Q4_K/Q6_K × Q8_K (device) | Dequantize 1 tensor → `cosine > 0.9999` vs `gguf-py`; K-quant `vec_dot` ≈ scalar reference `rel < 2e-3` |
| T2.3 ✅ | `pascal-tok`: BPE (Qwen/GPT-2 style) + chat template from GGUF `tokenizer.chat_template` | `bench/tok_parity.sh`: 200 prompts → token IDs **identical** to `llama-tokenize` — **PASS 200/200** (Qwen2.5-Coder-1.5B, lfm3-1.7b) and 120/120 (Qwen4-35B qwen4exp) |
| T2.4 | Layout planner: map tensors → `ArenaRole` (core/KV/expert) + compute per-model budgets | `pascal-plan --model X` prints a `2 MiB` chunk table; total ≤ `7,424 MiB` for VRAM |

> **STATUS 2025-12-21: T2.1 DONE.** `crates/pascal-gguf` (parser +
> `GgufSet` + `gguf_dump` bin), `cargo test -p pascal-gguf` 8 tests PASS
> (synthetic all-metadata-types unit test, corrupt-file rejection,
> 4 real models, 35B 2-shard MoE). Parse times: 1.7B/35B-shard1
> `~200–330 ms` per file, enough for progress stdout during model load.

**T2.1 decision — `pread`, not `mmap`.** The initial DoD asked for
`mmap`. What ships: header+metadata read sequentially via `BufReader`,
tensor data read on demand via `read_tensor_into` (`seek`+`read_exact`
on an already-held fd). Reasons: (a) 20+ GB models with 24 GB RAM —
`mmap` + page-cache reclaim makes per-token latency unpredictable,
whereas `pread` gives explicit control over when pages are pinned/
evicted, aligned with the layered offload design (RAM→zram→NVMe);
(b) a 20 GB `mmap` in a long-lived process holds page cache that
`ExpertStore` needs more; (c) sequential NVMe reads still saturate
bandwidth. `read_tensor_into` already accepts a caller buffer, so it can
later become a direct `cudaMemcpyAsync` from a pinned staging buffer (T3.2).

**Real findings from the host's model files** (used to sharpen T2.2/T2.4):

| File | Arch | Tensors | Data | Types actually present |
|---|---|---|---|---|
| `Qwen2.5-Coder-1.5B-Instruct-GGUF.gguf` | qwen2 | 339 | 1.76 GiB | Q8_0 (198), F32 (141) |
| `qwen2.5-coder-7b-instruct-q4_k_m.gguf` | qwen2 | — | 4.35 GiB | Q4K (169), Q6K (29), F32 (141) |
| `Qwen3.5-4B-GGUF.gguf` | qwen35 | 426 | 2.54 GiB | Q4K, Q6K, Q5K, Q8_0, F32 |
| `Spark-X2.6-4B-Q4_K_M.gguf` | spark2_5 | 291 | 3.30 GiB | Q4K, Q6K, Q8_0, BF16, F32 |
| `lfm3-1.7b.gguf` | lfm3 | 287 | 1.71 GiB | Q8_0 (154), F32 (133) |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001/2` | qwen4exp | 912 | 34.73 GiB | IQ3S, IQ2S, BF16, IQ3XXS, IQ2XXS, IQ2XS, Q4K, Q8_0, Q6K, Q5K, IQ4XS, IQ1M, F32 |

Consequences that **change the plan**:

1. **Dense targets need Q4_K + Q6_K first, not IQ3_XXS.** Phase 3 uses
   the 1.5B (pure Q8_0) → 7B Q4_K_M (Q4K+Q6K). So T2.2 narrows to
   K-style K-quants (Q4_K/Q6_K/Q5_K) + Q8_0/Q8_K; the IQ family
   (`IQ3_XXS/IQ3_S/IQ2_*`, LUT `iq_parity.cpp`) only becomes mandatory
   at Phase 4 (35B MoE). Ordering rationale: the Q8_0 1.5B can go
   end-to-end with existing kernels (T1.3/T1.6), so numerical parity &
   the decode loop can be proven before adding 13 quant types.
2. **The tokenizer comes before K-quant** (T2.3 before T2.2) because
   without a tokenizer there is no prompt input for end-to-end tests;
   K-quant dequant doesn't block the 1.5B path at all.
3. **Experts are packed 3D** `blk.N.ffn_{gate,up,down}_exps.weight` =
   `[n_embd, n_ff_exp, n_expert]` (256 experts → 123 expert tensors for
   41 layers), **not** one tensor per expert. `ExpertStore` (T4.2) must
   slice per-expert from the 3D tensor — one `pread` per expert per
   layer, offset = `expert_idx * n_ff_exp * n_embd` — not map one file
   per expert. This also means VRAM chunks for experts are
   `n_embd*n_ff_exp` bytes (≈ 0.5–1 MiB), still under the 2 MiB VMM
   granularity, so expert allocation must pack several experts per chunk
   (5 experts per 2 MiB chunk).
4. **`attention.head_count_kv` can be an ARRAY** (`lfm3-1.7b.gguf`:
   24 entries, `0` for non-attention layers) — the model loader must
   accept scalar *or* per-layer array, and layers with `kv_heads = 0`
   are not attention layers (LFM2/3 uses convolution blocks).
5. **The last shard often holds a single giant tensor** (35B shard-2:
   `output.weight` 20.27 GiB, 3 metadata keys, no
   `general.architecture`). `GgufSet::open` therefore only compares
   architectures when both sides have that metadata, and the metadata
   set is taken from shard 0.
6. `qwen4exp` (35B) has non-standard tensors: `attn_qkv_gate` (fused
   QKV), `ffn_gate_inp_shexp`, `hc_attn_{norm,up,down_inject}`,
   `hc_ffn_*` — **not** a plain llama.cpp architecture, so don't assume
   parity with `llama.cpp` for this model; Phase 4 parity must come
   from a Python reference (`gguf-py` + reference implementation) or a
   `llama.cpp` that does support the arch.

### T2.3 status — DONE (2025-12-21)

`crates/pascal-tok` contains four modules + one test binary:

| file | contents |
|---|---|
| `src/bytes.rs` | GPT-2 byte↔unicode map (`build_tables()`), space → `Ġ` U+0120, round-trip table tested |
| `src/pre.rs` | `PreKind{Gpt2,Llama3,Qwen2,Qwen35}` + `PreSpec{kind,ignore_merges,add_bos}`; `split_words()` scans alternatives **sequentially & greedily** like `llama_vocab_regex_split` |
| `src/bpe.rs` | `Bpe::from_parts(tokens, merges, ignore_merges)`; merge picks `(smallest rank, smallest left index)` one bigram per iteration; `<0xXX>` byte-token fallback |
| `src/lib.rs` | `Vocabulary::from_gguf(&GgufSet)`, `encode(text, add_bos, parse_special)`, `decode()`, `chat_template()`; control/user-defined tokens recognized as single ids |
| `src/bin/tok_dump.rs` | Comparison CLI: `-m model.gguf --ids [--no-bos] [--parse-special]`, output format identical to `llama-tokenize --ids` |
| `tests/paritas.rs` | decode roundtrip, golden token-ids from llama.cpp, special tokens, per-model `pre` checks (skipped when the model is absent) |
| `bench/gen_prompts.py` | 200 deterministic prompts (seed 20251221) covering ID/EN prose, Rust/Python/JS/SQL/JSON/bash code, markdown, numbers/UUID/hex, emoji/accents/CJK/Arabic/Cyrillic/Thai/Devanagari, space extremes, chat special tokens, random-charset prompts |
| `bench/tok_parity.sh` | compare ids per prompt, print first 5 mismatches + summary; `--no-escape` mandatory (default `llama-tokenize` processes escapes so `\'` becomes `'`) |

**Measured results**

| model | prompts | identical | notes |
|---|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct (qwen2) | 200 | **200/200** | |
| lfm3-1.7b (llama3, `ignore_merges`) | 200 | **200/200** | |
| Qwen3.5-4B (qwen35) | 120 | **120/120** | |
| Qwen4-35B-A3B (qwen4exp, pre `qwen4`) | 120 | **120/120** | shard 1 only, no tensor reads needed |

`encode` speed for 72,907 chars → 22,010 tokens: **17 ms** (pascal-tok)
vs **283 ms** (`llama-tokenize`, including model load) — both include
loading 1.85 GB of file metadata. Pure encode ≈ 0.05 ms per short prompt.

**Traps found (entered as AGENTS.md Trap #13)**
1. `\p{N}{1,3}` in llama.cpp's `llama3` pre is `rep(N,1,3)` **greedy
   from the left** (`1234567890` → `123|456|789|0`), not 3-from-right
   grouping. The `num3_right` variant was briefly applied by mistake.
2. `\s*[\r\n]+` must be **leftmost-longest** ending at CR/LF, not the
   whole space run: `"a   \n"` → `"a"` + `"   \n"`.
3. `tokenizer.ggml.add_bos_token` is often **absent**; the default
   depends on the pre name (`llama3`/`lfm2` → true, else false).
   lfm3-1.7b stores `false` explicitly; a misread metadata gives a fake
   BOS and shifts every id (symptom: 40/40 mismatch).
4. GGUF metadata `Bool` may also be written as `UINT32 0/1` — read both
   (`meta_bool()`).
5. `ignore_merges` is a property of the **pre name** (`llama3`, `qwen4`),
   not of the regex shape; `qwen35` and `qwen4` use identical regex
   patterns but different flags.

**Revised Phase 2 order**: T2.3 tokenizer → T2.2 K-quant dequant+vec_dot
→ T2.4 planner (the planner needs the final tensor-role list, certain
only after T2.2 knows each weight's type).

**Gate-2**: load 3 different models (35B MoE, 30B MoE, 7B dense) without
OOM; tokenizer 200/200 identical.

---

## 5. Phase 3 — Small dense end-to-end (2 days) → first proof

Target model: `Qwen2.5-Coder-1.5B-Instruct-GGUF.gguf` (smallest, fastest iteration).

| ID | Task | DoD |
|---|---|---|
| T3.1 | `pascal-models`: dense graph (embed → N×[norm,attn,norm,mlp] → norm → head) | Prefill 128 tokens → logits `cosine > 0.999` vs `llama.cpp` (`--logits-all`) |
| T3.2 | `pascal-mem`: `VmmArena` (8 GiB VA window, 2 MiB chunks, `ArenaRole`) + `SlabArena` fallback | `cargo test -p pascal-mem`: grow/shrink 3,500 chunks without fragmentation; `POST /v1/vram` returns ≥ 500 MiB to `nvidia-smi` |
| T3.3 | Decode loop + KV append (single session, 32-token pages) | Generate 128 tokens; output deterministic (temp 0) & identical to the greedy reference |
| T3.4 | `bench/bench_tps.sh` + `bench/RESULTS.md` | tok/s figures recorded (7B & 1.5B prompts, prefill+decode separated) |

**Gate-3 (numbers)**: Dense 1.5B **≥ 40 tok/s** single-session decode;
Dense 7B (`qwen2.5-coder-7b-instruct-q4_k_m.gguf`) **≥ 18 tok/s**. If
< 70% of target → `nsys` profiling before continuing (likely culprits:
wrong dp4a-vs-SGEMM path choice, or weights read 2×).

---

## 6. Phase 4 — 35B-A3B MoE + tiered offload (4 days) → project core

| ID | Task | DoD |
|---|---|---|
| T4.1 | `pascal-models`: MoE graph (router top-k, shared expert, expert FFN) | 1-layer prefill parity vs `llama.cpp`; MoE 30B & 35B both run |
| T4.2 | `ExpertStore`: VRAM chunks (`ElasticExpertCache`) + pinned RAM + zram + `.pskv` NVMe, LRU + LFU-aging | Hit-rate log; expert miss < 15 % in chat, < 30 % in coding agents |
| T4.3 | Per-expert `cuMemcpyAsync` H2D pipeline with 2 streams + 1-layer router-lookahead prefetch | Decode never `cudaStreamSynchronize` on the H2D path (check `nsys`: overlap > 60 %) |
| T4.4 | Pinned host buffer pool (`16 GiB`) + `mlock` + `MADV_DONTDUMP` | `grep VmLck /proc/<pid>/status` ≈ 16 GiB; RSS does not grow over 1 hour |
| T4.5 | `POST /v1/vram` (release/grow) + `GET /v1/stats` (hit-rate, VRAM, chunk map) | Endpoints work; VRAM in `nvidia-smi` drops within < 200 ms |
| T4.6 | llama-swap-style warm-hibernate (Mode B) for MoE: park KV to `.pskv`, release VRAM | Restore < 2.5 s for 35B-A3B at 4K context |

**Gate-4**: `Qwen4-35B-A3B` (IQ3_XXS + ngram) **≥ 20 tok/s** single
session, `Qwen3-Coder-30B` **≥ 17 tok/s** single session, `Qwen3.6-35B`
**≥ 19 tok/s**. All with VRAM ≤ 7,424 MiB and no OOM over 30 minutes.

---

## 7. Phase 5 — Paged KV, Radix Prefix, Multi-Session (4 days)

| ID | Task | DoD |
|---|---|---|
| T5.1 | `PagedKvPool`: 32-token pages, per-session `PascalDevRef[]` tables | 8 sessions × 4K context without > 3 % fragmentation |
| T5.2 | Radix prefix tree + **handle aliasing** (`pascal_vmm_map_existing`, per-handle refcount) | 6 sessions with identical 8K prefix → KV VRAM ≈ 1× prefix + 6× tails (verified via `GET /v1/stats`) |
| T5.3 | COW of partial pages at divergence | Diverge at token 4000: other sessions' KV unchanged (bit-exact test) |
| T5.4 | **Continuous-batching** scheduler, decode `M ≤ 4` per step + 512-token chunk prefill | 6 active sessions: per-session decode ≥ 17 tok/s; inter-token p99 latency < 120 ms |
| T5.5 | Idle-session KV swap to pinned RAM / zram, `max_sessions` admission control | 20 "sleeping" + 6 active sessions; swap-in < 20 ms/session |
| T5.6 | Isolation: per-user `session_id` + API key, no KV leakage between sessions | 2 parallel sessions with different prompts; outputs don't cross |

**Gate-5**: 4 parallel sessions on 35B-A3B each **≥ 20 tok/s** (≥ 80 tok/s
total), 6 sessions ≥ 17 tok/s/session.

---

## 8. Phase 6 — OpenAI-compatible gateway (2 days)

| ID | Task | DoD |
|---|---|---|
| T6.1 | `pascal-inferd`: `POST /v1/chat/completions` (stream & non-stream), `/v1/completions`, `/v1/models`, `/healthz` | `curl` + Python `openai` client succeed; SSE token-by-token < 30 ms |
| T6.2 | `tools`/`function calling` + `response_format` json | Test with a simple schema; valid JSON output 95 % (temp 0 + rough grammar) |
| T6.3 | Per-user `Authorization: Bearer <key>` auth, rate limit, `max_tokens`, `stop`, cancel (`Ctrl-C` → `pascal_cancel`) | Cancelled request frees its slot within < 50 ms |
| T6.4 | Prometheus metrics: `tps`, `queue_depth`, `kv_pages_used`, `expert_hit_rate`, `vram_bytes` | `curl :18100/metrics` parses; minimal Grafana dashboard (optional) |
| T6.5 | Model registry + model→engine routing (llama-swap-like), `pascal-inferd.toml` | Two registered models, API switching without restart |

**Gate-6**: 6 sessions mixed (chat + coding agent) for 60 minutes without
crash/leak; RSS stable ±2 %; no `cudaErrorMemoryAllocation`.

---

## 9. Phase 7 — Mode A/B sidecar(2 days)

| ID | Task | DoD |
|---|---|---|
| T7.1 | Mode A: Dense ≤3B (`qwen2.5-coder-1.5b`, `lfm3-1.7b`) borrows chunks from `ElasticExpertCache` | Attach < 1 s; active MoE sessions don't drop > 15 % tok/s during attach |
| T7.2 | Mode B: Dense 4B–9B (`Qwen3.5-4B`, `Qwen3VL-4B`, `DeepSeek-R1-Distill-7B`, `Ornith-1.5-9B`) warm-hibernates the MoE | Restore < 2.5 s; `min_dwell_ms = 2500`, `sidecar_ttl_secs = 120` honored |
| T7.3 | Anti-thrash policy: reject switches when dwell < 2.5 s; log reasons | 100 random switches → 0 thrash (< 2 switches/minute) |
| T7.4 | Safe fallback: insufficient VRAM → 503 with `retry_after`, not OOM | Test 3 models alive simultaneously |

**Gate-7**: A→B→A 20 times, no OOM, no KV corruption (identical output
before/after switching).

---

## 10. Phase 8 — Hardening, soak, packaging, cutover (2 days)

| ID | Task | DoD |
|---|---|---|
| T8.1 | 24-hour soak: 6 synthetic sessions, chat+coding pattern, `pascal-bench client` | 0 crashes, flat memory, `nvidia-smi` without Xid, clean logs |
| T8.2 | Chaos: kill clients, 30K prompt, giant `max_tokens`, 20 simultaneous sessions, simulated GPU reset | All recover; `systemd Restart=always` works |
| T8.3 | `ops/systemd/pascal-inferd.service` + `ops/env.example` + `ops/README-DEPLOY.md` | `systemctl enable --now` succeeds on the host; start < 8 s (warm) |
| T8.4 | Final benchmark vs the old engine baseline, write `docs/07-BENCHMARK-REPORT.md` | Table: model × sessions × tok/s × VRAM × RSS, plus `llama.cpp`/`Strata`/`Atomic` comparison |
| T8.5 | Cutover: `llama-swap` → `pascal-inferd` behind LiteLLM (**only after user approval**) | LiteLLM routes `/v1` to `:18100`; rollback < 1 minute |

**Gate-8**: Gates 4/5/6/7 re-pass on the final build; benchmark report
exists; the user approves cutover.

---

## 11. Global Definition of Done (KPIs to measure, not claim)

| KPI | Target | How to measure |
|---|---|---|
| 1-session decode 35B-A3B | ≥ 20 tok/s | `bench/bench_tps.sh --model qwen4-35b-a3b --sessions 1 --tokens 256` |
| 4-session decode | ≥ 20 tok/s/session | `--sessions 4` |
| 6-session decode | ≥ 17 tok/s/session | `--sessions 6` |
| 8K coding-agent prefill | ≥ 250 tok/s | `--prompt-len 8192` |
| TTFT 8K prefix (cache hit) | < 300 ms | `--radix-hit` |
| VRAM | ≤ 7,424 MiB physical | `nvidia-smi` during bench |
| Host RSS | ≤ 22 GiB (including 16 GiB pinned) | `ps -o rss` |
| Chat expert hit-rate | ≥ 85 % | `GET /v1/stats` |
| 24-hour uptime | 0 crashes | T8.1 |

---

## 12. Risks & mitigations (brief, operational)

| Risk | Detection | Mitigation |
|---|---|---|
| Host driver downgraded → VMM lost | `vmm_probe` at start | Automatic `SlabArena` fallback (T3.2), VA stays `uint64_t` |
| Expert thrashing in coding agents | hit-rate < 70 % | Raise `ElasticExpertCache` by 256 MiB, or `--cpu-moe` for the coldest layers |
| OOM mid-serving | `cudaErrorMemoryAllocation` | Admission control + `POST /v1/vram` release + reject new sessions (503) |
| Throughput falls after 6 sessions | per-session tok/s drops > 30 % | Cap decode at `M ≤ 4`, queue the rest; check `nsys` for stream serialization |
| Tokenizer off by one token | parity test fails | Block release; fix pre-tokenizer regex (Qwen uses Unicode `\p{L}`) |
| Zram squeezes GGUF page cache | `zram` usage > 4 GiB | Lower `zram` to 4 GiB, keep `.pskv` on NVMe, `MADV_DONTNEED` on cold mmap |

---

## 13. Bootstrap prompt for the implementing model (copy verbatim)

```text
You are working on /opt/ai-stack/pascal-infer (Quadro P4000 sm_61, driver 580.178.04, CUDA 12.4 at /usr/bin/nvcc).
Read in order: AGENTS.md → docs/01 → docs/02 → docs/03 → docs/04 → docs/05 → docs/06 (this workplan).
Hard rules: sm_61 only (no tensor cores), no cudaMalloc on the request path, no AVX-512, edition 2021,
native rustc on the host (not yet installed — do T0.1), always test via `pct exec 102`.
Start at T0.1 → T0.2 (vmm_probe MANDATORY, expect vmm=1 granule=2097152) → T0.3 → Phase 1.
Never advance a phase before its gate passes and the numbers are written into bench/RESULTS.md.
Do not touch production containers (litellm, llama-swap, open-webui) until Phase 8.
Port references: /root/atomic-engine/engine/src/{poly,kernels/cuda,kernels/cpu} and /opt/ai-stack/ghost-infer/src.
```

---

## 14. First-10-days plan (working calendar)

| Day | Work | Output |
|---|---|---|
| 1 | T0.1–T0.3 | Native Rust, `vmm_probe` (`vmm=1`), green skeleton build |
| 2 | T1.1–T1.3 | FFI header, dp4a matvec parity, wide-dequant+SGEMM parity |
| 3 | T1.4–T1.7 | Router/norm/RoPE/attention KV-quant parity |
| 4 | T1.8–T1.10 + Gate-1 | Parity harness `--all` PASS |
| 5 | T2.1–T2.4 | 35B GGUF loads, tokenizer 200/200 identical |
| 6 | T3.1–T3.2 | Dense 1.5B prefill parity, `VmmArena` tests pass |
| 7 | T3.3–T3.4 + Gate-3 | First tokens from our own engine + tok/s numbers |
| 8–9 | T4.1–T4.4 | 35B-A3B MoE decode with expert cache |
| 10 | T4.5–T4.6 + Gate-4 | ≥ 20 tok/s, `/v1/stats`, warm-hibernate |
