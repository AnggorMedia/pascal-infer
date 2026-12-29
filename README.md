# pascal-infer

**An OpenAI-compatible inference engine built specifically for the NVIDIA
Pascal `sm_61` architecture (GeForce GTX 10-series / Quadro `GP104`), with
multi-session continuous batching, paged KV cache, and a 4-tier memory
hierarchy designed to make a single 8 GB card serve many concurrent users.**

Modern inference stacks have dropped `sm_61`: CUDA 13 removed it, vLLM/
PyTorch wheels no longer target it, and llama.cpp's GPU path is the only
mainstream survivor. `pascal-infer` takes a different route — it is written
*for* this silicon, exploiting what `sm_61` is actually good at:

- **INT8 `__dp4a` dot-product** (4-way integer MAC per instruction, ~21 TOPS
  on a Quadro P4000) for decode and micro-batches, reading quantized weights
  directly against `Q8_1` activations;
- **wide dequantization + FP32 `cublasSgemm`** (~5.3 TFLOPS) for prefill;
- no Tensor Cores, no BF16, and FP16 at 1:64 rate — so none of those paths
  are used anywhere.

The server (`pascal-inferd`, Rust + CUDA) speaks the OpenAI API
(`/v1/chat/completions`, `/v1/completions`, streaming SSE, tool calls,
`reasoning_content` separation) and serves **18 GGUF models** on one
8 GB P4000, including 26B–35B MoE models via paged expert cache.

> **Status: experimental / demo.** `pascal-infer` runs in production on
> the reference host and passes a per-model characterization harness
> against the incumbent engines, but it is **not** a finished,
> general-purpose inference engine. Several targets of the original
> blueprint (`docs/01`) remain unmet, including:
>
> - **Single-stream speed**: still trails the specialized incumbents
>   (e.g. Qwen4 ~23.5 tok/s vs Atomic's 40–45 tok/s warm; the original
>   Gate-5 target of 4 sessions × ≥20 tok/s each was formally waived
>   after measuring a ~60 tok/s aggregate ceiling at 4 sessions).
> - **Long-context prefill**: several MoE models prefill 3–5× slower
>   than llama.cpp on multi-thousand-token prompts (TTFT regression).
> - **Gemma-4 decode** (~5 tok/s vs ~16 incumbent) and heavier
>   sampling-time repetition/looping on some models — behavioral
>   parity is sampled-quality, not token-exact.
> - **Unsupported models**: Qwen3.8-27B (IQ1S kernel missing) and
>   Ternary-Bonsai-27B (TQ2_0 parser type unknown); >10 GB dense
>   models generally do not fit.
>
> APIs, config formats, and env knobs may still change between
> releases. Treat this as a research-grade engine that is proven on
> one specific host/card combination — not yet a drop-in replacement
> for llama.cpp on arbitrary Pascal hardware.

## Highlights

- **True multi-user concurrency on one model.** Continuous batching with
  up to 6 KV slots: measured 4 concurrent users on Qwen2.5-Coder-1.5B at
  ~36 tok/s *per user* (aggregate ~145 tok/s) — batching amortizes weight
  reads, so per-user speed does not collapse under concurrency.
- **Mode A sidecar co-residency.** A small dense model (Qwen2.5-Coder-1.5B)
  stays resident next to the main MoE model by shrinking its expert pool;
  alternating requests answer in ~0.3–1.4 s with no model reload.
- **Mode B warm-hibernate swap.** Sessions park their KV/SSM state to host
  RAM / NVMe and cold-start in ~1–2 s instead of a 60–90 s reload.
- **VMM Elastic Arena.** Runtime-probed CUDA Virtual Memory Management
  (verified working on GP104 + driver 580) grows/shrinks the KV pool in
  2 MiB chunks behind one VA window, shares pages between sessions by
  handle aliasing, and truly releases physical VRAM on unload. Falls back
  to a 128 MiB slab allocator with an indirection table if the probe fails.
- **Hard VRAM fence.** Total process VRAM is capped at 7408 MiB
  (configurable) — the engine sizes its expert pool from measured free
  memory, so it cannot OOM the card.
- **Production cross-engine arbiter.** Loading a pascal model automatically
  unloads any llama-swap model on the same GPU (and vice versa via idle
  auto-unload), eliminating the classic two-engines-one-GPU collision.
- **Persistent sessions & prefix cache.** `session_id` snapshots (KV pages
  + SSM/PLE state) survive restarts; a host-RAM prefix cache makes repeated
  long prompts cost only the delta.
- **Broad GGUF coverage** (see table below): Qwen2/3 dense + MoE, Qwen3-VL,
  Gemma4, GPT-OSS (MXFP4), LFM2/LFM2MoE, LFM3, Spark, DeepSeek distills —
  each validated against the incumbent llama.cpp/Strata stacks with a
  canonical characterization harness (`scripts/f5_characterize.py`).

## Measured performance (Quadro P4000, 8 GB)

Representative decode speeds (tok/s, greedy-ish, resident model):

| Model | Speed | Notes |
|---|---|---|
| Qwen2.5-Coder-1.5B | 32–36 (up to ~145 aggregate ×4 users) | sidecar-capable |
| Qwen3.5-4B | ~25–30 | |
| DeepSeek-V4-Pro-Qwen3.5-9B | ~20 | dense hybrid (SSM+attention) |
| DeepSeek-R1-7B | ~14 single-stream | |
| Qwen3.6-35B-A3B | serves as main MoE | slots 6 |
| Qwen3-Coder-30B / Qwen4-35B-A3B | MoE @ ctx 16384, slots 2 | |
| Gemma-4-26B-A4B | ~5 dense-equivalent | known slower paths, see docs/12 |
| gpt-oss-20b | ~3–6 | MXFP4 + harmony format |

Full benchmark logs and the production rollout record are in
`bench/RESULTS.md` (summary) and `docs/12-PASCAL-PRODUCTION-RUN-PLAN.md`.
Caveats per model (prefill speed on long contexts, sampling behavior) are
documented there and in `docs/BENCHMARK-PRODUCTION.md`.

## How it compares with other engines tested on this card

All engines below were measured on the same Quadro P4000 host during
design and validation (`docs/07-BENCHMARK-ENGINE-PEMBANDING.md`,
`docs/BENCHMARK-PRODUCTION.md`, `bench/RESULTS.md`):

| Engine | Single-stream decode | Multi-user behavior | VRAM / residency | Coverage & limits |
|---|---|---|---|---|
| **llama.cpp** (via llama-swap) | Strong: 1.5B ~56 tok/s, R1-7B ~28, Qwen3.5-4B p4 89.9 tok/s aggregate | `--parallel` slots exist (2 parallel ≈ 1.79× serial); MoE models effectively serial or CPU-offloaded (~11–19 tok/s) | Per-model presets; exclusive groups, one resident model at a time | Broadest format support; the incumbent baseline everything is measured against |
| **Strata** (PolyStrata containers) | Qwen3.6 up to 37.3 tok/s short-stream, 21–37 range | `--parallel 1` only; second user queues in full | 7,411 MiB for one model | Specialized per-model containers; fast but single-slot |
| **Atomic Engine** | Qwen4 40–45 tok/s warm (best Qwen4 decode on this card); prompt processing 132–347 tok/s | One request at a time, no internal batching | 7,377–8,039 MiB — essentially no headroom, OOM-prone | Qwen4exp specialist; tokenizer must be extracted per model beforehand |
| **bmoe** | Qwen3.6 17.1–17.9 tok/s (CUDA ≈ Vulkan) | — | ~7,552–7,636 MiB | Bottleneck identified as expert RAM→GPU transfer (~2 GiB/s), not compute |
| **colibri** | Qwen3.6 19.7 tok/s; Qwen4 13.3–15.8 tok/s | — | Most frugal: 5,839 MiB (Qwen4) | Solid mid-pack engine; prompt processing modest |
| **ghost-infer** | Coder-30B 9.5 tok/s; Ornith-9B dense 30.1 tok/s | Single-request | ~8,013 MiB for Coder-30B | Prefill is flat ~11.5 tok/s at any prompt length (unbatched prefill path); fails qwen4exp, qwen2, and IQ2_XXS 27B models |
| **Mullama 0.5.1** (llama.cpp fork daemon) | 1.5B 55.1 tok/s, R1-7B 27.6 tok/s single-stream | Time-slicing: 1.5B drops to 16.5 tok/s/user at 4 concurrent | True multi-model co-residency (1.5B + R1-7B = 7,795 MiB) with LRU eviction | No `--cpu-moe` (Qwen3.6 partial layers ~9.2 tok/s); qwen4exp unverified in its fork |
| **vLLM** (official image) | — | — | — | Does not run: current PyTorch wheels require `sm_75`+; `sm_61` is unsupported upstream |
| **pascal-infer** (this project) | Mid-pack single-stream: Qwen4 ~23.5, R1-7B ~14, 1.5B ~32 tok/s | **Best same-model concurrency measured**: 1.5B ~36 tok/s/user at 4 concurrent (~145 aggregate); per-user speed does not collapse | Hard 7,408 MiB fence; Mode A sidecar co-residency; cross-engine arbiter with the incumbent | Widest verified coverage on this card (18 models incl. 26B–35B MoE full-GPU); weakest at long-context prefill and Gemma-4 decode |

Reading guide: if you need the fastest *single* stream for Qwen4,
Atomic-class specialists win; for the fastest *concurrent* small-model
serving, pascal-infer and Mullama lead in opposite regimes (aggregate
throughput vs single-stream latency); for maximum model coverage on
one 8 GB Pascal card — including 35B MoE full-GPU — pascal-infer is
currently the only option exercised in production.

## Model coverage (18 GGUF models, all verified in production)

Qwen2.5-Coder-1.5B / 7B, DeepSeek-R1-7B, Qwen3.5-4B, DeepSeek-V4-Pro-Qwen3.5-9B,
Ornith-1.5, Qwen3.6-35B-A3B, Qwen3-Coder-30B, Qwen4-35B-A3B,
Qwen3-VL-4B / 4B-Thinking / 30B-A3B, Gemma-4-26B-A4B, gpt-oss-20b,
LFM3-1.7B, LFM3-Omni-2B, LFM2.5-24B-A2B, Spark-X2.6-4B.

Not supported (hardware/format limits, documented with evidence):
Qwen3.8-27B (IQ1S kernel not implemented) and Ternary-Bonsai-27B
(TQ2_0 tensor type unknown to the GGUF parser).

## Architecture

```
crates/
  pascal-inferd     HTTP/SSE server, scheduler, sessions, prefix cache, arbiter
  pascal-moe        GPU engine: MoE/dense/hybrid forward paths (decode + batch)
  pascal-kernels-ffi  Safe Rust bindings to libpascal_sm61 (C ABI)
  pascal-gguf       GGUF reader (sharded, mmap, read-only)
  pascal-tok        BPE tokenizer + chat-template rendering (minijinja)
  pascal-quant      CPU dequantizers (AVX2, incl. IQ tables) + CPU expert tail
  pascal-models     CPU reference model (parity testing)
  pascal-mem        VMM arena / slab allocators
  pascal-sched      batch scheduler primitives
  pascal-expert     expert cache (LRU pool over VRAM slots)
  pascal-plan       GPU planning helpers
kernels/            CUDA sm_61 kernels (matvec dp4a, attention, SSM/GDN,
                    shortconv, MoE combine, quantize, RoPE, sampler helpers)
```

Key design documents live in `docs/` (01 architecture blueprint →
12 production run plan). `AGENTS.md` collects hard-won environment traps
(dual `libcuda.so`, CUDA 12.x requirement for `sm_61`, VMM probing,
stack-size VRAM cost, `--use_fast_math` RoPE pitfall, and more) — read it
before building on Pascal hardware.

## Building

Requirements:

- Rust 1.83+ (`rust-version` is pinned in the workspace)
- **CUDA 12.4 or 12.9 toolkit** — CUDA 13 dropped `sm_61` compilation.
  Kernels are built with `-gencode arch=compute_61,code=sm_61`.
- A Pascal GPU (`sm_61`) and a matching NVIDIA driver. The driver library
  must resolve to the *real* `libcuda.so` shipped with your driver, not a
  stale stub: link with `-Wl,-rpath,/usr/lib/x86_64-linux-gnu` (or your
  distro equivalent) and run with that directory first in
  `LD_LIBRARY_PATH`. A stub `libcuda.so.550` hiding under
  `.../nvidia/current` causes the classic
  “unsupported display driver / CUDA driver combination” failure.

```bash
# 1. CUDA kernels (sm_61)
cmake -S kernels -B kernels/build -G Ninja
cmake --build kernels/build

# 2. Server
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:$PWD/kernels/build
cargo build --release -p pascal-inferd
```

Never call `cudaDeviceSetLimit(cudaLimitStackSize, ...)` on this hardware:
64 KiB/thread stack costs ~1.9 GiB of VRAM on a P4000. The engine doesn't.

## Running

```bash
cp ops/models.example.json ops/models.json   # point paths at your GGUFs
PASCAL_INFERD_API_KEY=change-me \
LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:$PWD/kernels/build \
./target/release/pascal-inferd \
  --registry ops/models.json \
  --bind 127.0.0.1:18100
curl http://127.0.0.1:18100/healthz
curl http://127.0.0.1:18100/v1/chat/completions -d '{
  "model": "Qwen2.5-Coder-1.5B",
  "messages": [{"role": "user", "content": "Write a Python fib()"}],
  "stream": true}'
```

The first registry entry is the default model and is preloaded at startup.
A systemd unit is provided in `ops/systemd/`. Optional env knobs include
`PASCAL_IDLE_UNLOAD_SECS` (cross-engine arbiter), `PASCAL_VRAM_CAP_MB`,
`PASCAL_VRAM_RESERVE_MB` (Mode A sidecar reserve), `PASCAL_MIN_DWELL_MS`
(anti-thrash between model switches), and `PASCAL_PROFILE=1` (per-stage
profiling counters for tuning).

## License

MIT — see [LICENSE](LICENSE). Kernel sections adapted from the MIT-licensed
`atomic-engine` and `ghost-infer` projects and from llama.cpp/ggml (MIT);
their notices are preserved in the relevant source files.
