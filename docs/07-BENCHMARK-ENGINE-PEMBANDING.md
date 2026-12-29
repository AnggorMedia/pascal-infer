# Inference Engine Recon Report — reference host, Quadro P4000 8 GB (sm_61)

Recon date: 2025-12-21. All reads READ-ONLY (`pct pull` / `pct exec ... grep`).
No file on the host was changed.

Goal: collect real numbers & technical lessons so the `pascal-infer`
implementation can match/beat the tok/s of engines already running on
this machine (multi-session gateway, MoE + Dense, target ≥20 tok/s).

---

## 0. Measured environment (pct exec)

- GPU: Quadro P4000, 8192 MiB, driver 580.178.04, power limit 105 W.
- CPU: i5-8400T, `nproc` = **4** (the main decode-ceiling cause).
- RAM: 24000 MB total. Swap: **4096 MB** partition/file (±1.3 G used).
  zram0 present: `disksize 8265891840` (~7.9 GB), `algo zstd`
  (active: `/sys/block/zram0/comp_algorithm` = `[zstd]`).
  `vm.swappiness = 10`. Zswap = 0.
- Running containers: `llama-swap`, `litellm`, `open-webui`,
  `prometheus`, `grafana`, `nvidia-gpu-exporter`, `ghost-build`,
  `searxng`, `litellm-db`, `litellm-redis`. Stopped (on-demand):
  `strata-inkling`, `strata-qwen36`, `strata-ink2iq2`, `atomic-qwen4`,
  `atomic-qwen4u`.
- `llama-server --version` in the llama-swap container:
  **1.1.0-dev (build 1, commit e94d1c8)**, GNU 13.3.0.
- llama-swap image: `ghcr.io/mostlygeek/llama-swap:unified-cuda`.
- Local llama.cpp build: `nvidia/cuda:12.6.3-devel-ubuntu24.04`.
- Upstream ref: `refs/llama.cpp` @ `d106dbe 2025-12-21` (the only
  content of `refs/` — **there is no `atomic-engine/` in `refs/`**;
  Atomic sources live in `/root/atomic-engine`, and wide_mm* copies in
  `/opt/ai-stack/polystrata-test/engine/src/poly/`).

---

## 1. Benchmark tables (numbers as-is)

### 1.1 Inkling-2-Mini GSQ-RCO (IQ3_S) — `/tmp` copy of the ATOMIC bench report

| Engine | decode tok/s | prompt tok/s | VRAM (MiB) | source |
|---|---:|---:|---:|---|
| Strata (PolyStrata) | 10.1–12.7 | 28 | 6,475 | ATOMIC report :24 |
| Atomic Engine | 9.4–10.4 | **132** | 8,039 | :25 |
| bmoe | 11.5–11.8 | faster | 7,528 | :26 |
| llama.cpp | 3.7 | 9 | 7,281 | :27 |

Note: Atomic VRAM 8,039 MiB of 8,192 = **no headroom, OOM-prone**.
Atomic's single advantage = prompt processing (132 tok/s @ ~2K prompt).

### 1.2 Qwen3.6-35B-A3B MTP — ATOMIC bench report

| Engine | decode | prompt | VRAM | ctx |
|---|---:|---:|---:|---|
| esm (hybrid cpu-moe + moe-cache) | 23–29 | 79 | 7,645 | 2048 |
| Strata | 21–37 | 44–48 | 7,411 | 8K+ |
| Atomic | 18.7–21.7 | **231.7** | 8,009 | — |
| colibri | 19.7 | — | — | — |
| bmoe | 17–18 | — | 7,636 | — |

Prompt 231.7 tok/s = 2.9× Strata. Atomic build:
`/root/atomic-engine` commit `2ce871f`,
`cmake -DSTRATA_EXPERIMENTAL_SM60=ON` + ninja, target `strata-poly`,
~12 minutes on 4 cores; serve:
`terminal/serve/server.py --engine strata --config strata-<tag>.json`.
The tokenizer must be extracted per model and placed FLAT
(vocab 200058 Inkling vs 248320 Qwen3.6).

### 1.3 Qwen3.6-35B-A3B, per-engine (BMOE report)

| Engine | decode | VRAM |
|---|---:|---:|
| bmoe Vulkan | 17.1 | 7,552 |
| bmoe CUDA | 17.1–17.9 | 7,636 |
| colibri | 19.7 (FT 0.86 s) | — |
| Strata | **21.3–37** | 7,411 |

**Important lesson:** CUDA vs Vulkan nearly identical → the bottleneck
is expert RAM→GPU transfer ±**2 GiB/s**, not compute. bmoe-server
v0.57.1, prebuilt CUDA pack 973 MB (libcublas/cudart 12.9), `--auto`
3-tier planner (VRAM cache / RAM cache / flash stream).

### 1.4 colibri & llama.cpp baseline (COLIBRI report)

| Model | decode | VRAM | notes |
|---|---:|---:|---|
| Inkling UD-Q3_K_XL | 1–4 | 7,109–7,767 | weak 4-core CPU expert tail |
| Qwen3.6-35B MTP | 19.7 | 7,081–7,661 | 42K-token prompt @ ~50 tok/s |
| Qwen3.8-27B dense | 2.7 | 6,677 | 1.6× llama.cpp (1.68) |

llama.cpp single-model, all with `--cpu-moe --ctx-size 4096 --cache q8_0 --flash-attn on`:

| Model | VRAM | decode | prompt |
|---|---:|---:|---:|
| LFM2.5-24B-A2B | 1,001 | 18.6 | 25 |
| gpt-oss-20b | 1,391 | 13.1 | 21 |
| Inkling UD-Q3_K_XL | 8,039 ⚠ | 7.0 | 9 |
| Qwen3-VL-4B-Thinking-1M | 2,961 | 41.7 | 139 |
| Qwen3VL-4B-Instruct | 2,913 | 42.2 | 146 |
| Spark-X2.6-4B Q4_K_M | 3,081 | 35.8 | 227 |
| DeepSeek-R1-Distill-7B | 4,531 | 29.0 | 95 |

### 1.5 ESM / hybrid `--cpu-moe --moe-cache-mib` (ESM report)

Qwen3.6 MoE sweep:

| `--moe-cache-mib` | decode | VRAM | first token |
|---|---:|---:|---|
| 3072 | 19.1–20.1 | 5,213 | 0.2 s |
| **5500** | **25.4–29.0** | 7,641 | 0.1–0.2 s |
| 6200 | **OOM** | — | — |

Medium prompt 1.75K: prompt **79.2 tok/s**, decode 23.2, wall 24.9 s.
Inkling with this build: graph ~4.3 GB → only 1536 MiB cache left →
3.8–3.9 tok/s (= vanilla). Hybrid mode = `--cpu-moe --moe-cache-mib N`,
misses computed on CPU via a 3 µs mailbox, **no PCIe upload**
(llama.cpp PR #30594, base `9b2d8001`).

⚠️ **Environment trap:** `libggml-cuda` has RUNPATH to
`/usr/lib/x86_64-linux-gnu/nvidia/current` (libcuda 550) while the host
driver is 580 → `unsupported display driver / cuda driver combination`
error. Fix: `LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu`.

### 1.6 Strata history (Strata results report)

Inkling: llama-swap 3.7 / 7,281; PolyStrata 8.8–9.6 / 7,940;
4gbVramStrata 9.0–9.7 / 7,990; Strata 0.2.20 10.1–12.7 / 6,475.
Qwen3.6: llama-swap cpu-moe 11.1–12.5 / 3,123; PolyStrata q8_0 20.7;
Strata 37.3 short / 21.3 medium / 18.9 long / 7,411.
**`DRAFTING=mtp` is SLOWER on P4000** (26.3 vs 37.3 short; 19.6 vs 21.3
medium) → `DRAFTING=off`.

### 1.7 Qwen4-35B-A3B (QWEN4 report)

colibri qwen4exp: 13.3→15.8 tok/s, VRAM 5,839–5,913 (most frugal),
RSS 14.3 GB.
Atomic — BEST Qwen4 result on P4000:

| Test | Value |
|---|---|
| decode cold→warm | 25.8 → **44.7 tok/s** |
| steady warm | 40.6–43.7 tok/s |
| short benchmark | 26.0 tok/s |
| medium (1.75K prompt) | 33.6 tok/s, prompt 196.6 tok/s |
| ~5.7K prompt | TTFT 16.3 s (prompt **347 tok/s**), decode 12.6 |
| expert cache hit | 83.5–94.1 % |
| VRAM | 7,377–7,917 MiB, ctx cap 8192 |

Decode 40+ only during the thinking phase; ctx 8192 → a 5.7K prompt
already eats 70% of the window.

### 1.8 bench-inkling (prompt-cache disabled, real numbers)

Inkling:

| Engine | prompt_n | pp tok/s | tg tok/s | VRAM | power |
|---|---:|---:|---:|---:|---:|
| llama.cpp | 2134 | 32.0 | 3.6 | 7,199 | 105 W |
| PolyStrata | 21 | 11.2 | 9.6 | 7,589 | 76 W |
| PolyStrata | 2146 | 130.0 | 8.8 | 7,941 | 113 W |
| 4gbVramStrata | 11.2 | 9.7 | 7,635 | 79 W |

Qwen3.6:

| Engine | prompt_n | pp | tg | VRAM |
|---|---:|---:|---:|---:|
| PolyStrata short | 18 | 21.5 | **26.5** | 7,581 |
| PolyStrata | 1753 | 237.0 | 20.7 | 7,963 |
| PolyStrata | 3507 | 255.2 | 18.8 | 7,935 |
| PolyStrata | 5693 | 255.1 | 17.9 | 7,929 |
| 4gbVramStrata | 1753 | 238.1 | 18.3 | 7,983 |
| 4gbVramStrata | 7741 | 219.8 | **11.1** | 7,983 |

32K ctx + `--kv q8_0`: PolyStrata 20211 → 250.9 pp / **17.0** tg /
7,933 MiB / 75 °C; 4gbVramStrata 20211 → 245.5 / **5.3** tg / 7,937 /
77 °C (**collapses**).
q4_0: 4gbVramStrata 32K 29,027 → 227.5 pp / **5.2** tg / 118 W;
PolyStrata 24K 20,211 → 249.8 / **17.5** / 115 W.

### 1.9 Gemma-4 (26B-A4B) — polystrata-test reports

Short prompt_n 25 → pp 25.3 / tg **8.9**; long prompt_n 3209 →
pp 262.5 / tg **21.2**. Log: `[strata] answering: 2 of max 16 tokens, 10.3 tok/s`.

### 1.10 ghost-infer (`ghost-infer/TEST-P4000-2025-12-21.md`)

| Model | Result |
|---|---|
| Qwen3-Coder-30B-A3B UD-Q3_K_XL | runs: decode 9.5–9.6 tok/s, prefill 11.5 tok/s, VRAM ~8,013 (6.5 GB expert cache) |
| Ornith-1.5-9B (dense) | runs: decode 30.1 tok/s, prefill 185.0 tok/s |
| Qwen4-35B-A3B IQ3_XXS | **fails**: `GPU backend does not handle type#23 weights yet` |
| Qwen3.8-27B IQ2_XXS | **fails**: type#19 unsupported |
| Qwen2.5-Coder-1.5B | **fails**: `qwen2` architecture unsupported |

Same-model head-to-head (Qwen3-Coder-30B-A3B): ghost-infer prefill
11.5 / decode 9.5 / 8,013 MiB vs llama.cpp prefill 79.4 (2,893 tok) /
decode 9.0–10.6 / 4,865 MiB. ghost-infer prefill is **flat ~11.5 tok/s**
for every prompt length → the prefill path is not batched; a 2,900-token
prompt needs 248 s.

### 1.11 Other llama-swap reports

- Qwen4-Uncensored AD-IQ2_XS warm 29.5–34.3, short bench 39.9, medium
  1.75K prompt 192 pp wall 11.0 s, cache hit 82.8–89.2 %, VRAM
  7,399–7,529. Compare production Qwen4 GSQ IQ3_XXS **40–45 tok/s @
  83–94 % hit**.
- Qwen2.5-Coder-7B Q4_K_M (4.68 GB) **29.5 tok/s @ 4,817 MiB**,
  parallel 2, ctx 16K → 8K/slot.
- 2 parallel requests, 200 tokens → serial 10.60 s vs concurrent
  5.93 s = **1.79×** with `--parallel 2` (previously 1.0× at p1).

---

## 2. Proven llama-swap / llama-server settings

### 2.1 Production macros (`llama-swap/config.yaml`)

`llama-core`: `llama-server --host 127.0.0.1 --port ${PORT} --jinja
--cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on
--batch-size 256 --ubatch-size 128 --no-warmup --cont-batching --threads 4`

| Macro | Additions | Used by |
|---|---|---|
| `llama-base` | `--ctx-size 8192 --parallel 1` | MoE default |
| `llama-base-p2` | `--ctx-size 16384 --parallel 2` | small dense |
| `llama-dense` | `--n-gpu-layers 99` | DeepSeek/Ornith 9B |
| `llama-dense-p2` | base-p2 + `-ngl 99` | Qwen2.5-Coder-7B, LFM3, Spark |
| `llama-moe` | base `-ngl 99 --cpu-moe --moe-cache-mib 1000 --moe-cache-cpu-share 0.2` | Inkling, gemma4, Qwen3-VL |
| `llama-moe-lite` | base-p2 `-ngl 99 --cpu-moe --moe-cache-mib 2000` | LFM2.5-24B, gpt-oss-20b |
| `llama-moe-coder` | base `-ngl 99 --cpu-moe --moe-cache-mib 3000` | Qwen3-Coder-30B (19.8 tok/s @ 4,267 MiB) |
| `llama-moe-coder-16k` | ctx 16384 p1 + cache 3000 | — |
| `llama-dense-27b` | `--n-gpu-layers 36` | Qwen3.8-27B GSQ 12 GB → 1.68 tok/s (ngl 24 worse) |
| `llama-dense-tight` | ctx 4096 p1 `-ngl 99` | small dense |

Models running via **external containers** (not llama-server):
`Inkling-2-Mini` → `http://strata-inkling:8080`,
`Qwen3.6-35B-A3B` → `strata-qwen36:8080`,
`Qwen4-35B-A3B` → `atomic-qwen4:8080`,
`Qwen4-35B-Uncensored` → `atomic-qwen4u:8080`; pattern
`cmd: docker start --attach <ctr>`, `cmdStop: docker stop <ctr>`,
`checkEndpoint: /health`, `ttl: 900`. Atomic comment: **one request at a
time**, llama-swap queues.

### 2.2 Exclusive groups (the anti-OOM lock) — `config.yaml`

```
# All groups exclusive: true. An MoE alone ~7.3 GB, the smallest dense ~1.9 GB
# -> coexistence does NOT fit in 8 GB.
groups: "active-moe" / "active-dense" / "dense-9b-27b": swap: true, exclusive: true
```
Supporting numbers: Inkling alone 7563 MiB + smallest dense 1925 MiB =
9488 > 8192 MiB → the second model **fails to start (OOM)** with
`exclusive: false`.

### 2.3 Diagnostic Inkling profiles (`llama-swap-inkling-diag.yml` vs `-diagnostic.yml`)

Identical except model name and `--ctx-size`:
```
/usr/local/bin/llama-server --host 127.0.0.1 --port ${PORT} \
  --model /models/Inkling-2-Mini-GSQ-RCO-GGUF.gguf --n-gpu-layers 99 \
  --cpu-moe --moe-cache-mib 1000 --moe-cache-cpu-share 0.2 \
  --ctx-size 8192 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on \
  --batch-size 256 --ubatch-size 128 --parallel 1 --threads 4 --no-warmup --jinja
healthCheckTimeout 240 ; ttl 300
```

### 2.4 Strata engine arguments (real state, not theory)

`bench-strata/data/state/strata/launch/qwen36.json` → `args`:
```
--native /models/Qwen3.6-35B-A3B-MTP-GGUF.gguf --max-context 32768 --prefill auto --prompt-cache-spread
```
`bench-strata/data/install/strata-qwen36-ud-q4_k_xl.json` → `--native ... --max-context 32768 --prefill auto --mtp 2`
`bench-strata/data/install/strata-inkling-2-mini-sq-10.json` → `--native ... --max-context 32768 --draft off --vram-experts-gb 4.01 --ram-experts-gb 4.59`
`bench-strata/data/install/strata-inkling-2-mini-ud-iq2_xxs.json` → `--draft off --vram-experts-gb 4.03 --ram-experts-gb 2.61`

→ **Explicit expert split: ±4.0 GB in VRAM, 2.6–4.6 GB in RAM.** These
are the reference figures for `pascal-infer`.
Strata container: `shm_size = 2147483648` (2 GB), no `mem_limit`, all
GPUs (`Count: -1`), entrypoint `/opt/strata/entrypoint.sh`, read-only
model mount, served via
`terminal/serve/server.py --engine strata --config <json> --port 8080`.

---

## 3. Offload strategies proven to work on the P4000

1. **Dominant pattern = `-ngl 99 --cpu-moe`**: every layer is nominally
   "on GPU", but MoE expert weights stay in RAM and are computed/streamed
   via `--moe-cache-mib`. Note: "`-ngl 99` does not guarantee all experts
   live in VRAM" — llama.cpp has a separate MoE cache option.
2. **Measured cache budget**: cache 3072 → 19-20 tok/s @ 5,213 MiB;
   cache 5500 → 25-29 tok/s @ 7,641 MiB; cache 6200 → OOM. Practical
   VRAM ceiling **±7.64 GB** for MoE+KV.
3. **Explicit expert split (Strata)**: `--vram-experts-gb ~4.0` +
   `--ram-experts-gb 2.6–4.6`, the rest for dense/attention/KV/workspace.
4. **KV on GPU, q8_0 quantization**: `--cache-type-k q8_0
   --cache-type-v q8_0` in every profile. 32K ctx with q8_0 = 7,933 MiB
   and 17.0 tok/s decode (PolyStrata). q4_0 KV on the same engine doesn't
   help (4gbVramStrata's 5.2 tok/s).
5. **mmap / NVMe**: ghost-infer uses **GGUF mmap + pinned-buffer
   streaming** ("weights are never copied on the CPU; on the GPU they
   stream in through pinned buffers, read by all cores straight from the
   file"); 30B model on NVMe. No evidence mmap/NVMe beats RAM throughput —
   ghost-infer is actually the slowest (9.5 tok/s).
6. **Swap/zram**: 4 GB swap + 7.9 GB zstd zram active on the host,
   `swappiness=10`, but host-tuning notes record that of 14 host tuning
   steps only 3 can be done from inside the container (unlimited memlock
   via `lxc.prlimit.memlock`, `nvidia-smi -pl 105`);
   swappiness/THP/zram/read-ahead **cannot** be changed from the
   container. Before/after results: Qwen3.6 short 37.1→35.6, medium
   47.8/21.1→47.4/21.0, Inkling 12.5→11.5 → **no measured gain**; decode
   is bounded by expert RAM→GPU transfer.
7. **Offload conclusion**: the realistic P4000 target = all MoE experts
   in **RAM (not swap/NVMe)**, ±4 GB expert cache in VRAM, plus q8_0 KV
   in VRAM. Swap/zram/NVMe is not the path to 20 tok/s — bmoe CUDA≈Vulkan
   and zero-gain host tuning prove the bottleneck is RAM→GPU bandwidth
   ±2 GiB/s.

---

## 4. Observed practical limits (≥20 tok/s)

| Model | MoE/Dense | Size | decode ≥20 tok/s? | ctx | Engine |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B GSQ IQ3_XXS** | MoE | 37.3 GB (2 shards) | **YES — 40–45 tok/s warm, 25.8 cold** | 8192 | Atomic |
| Qwen4-35B-Uncensored AD-IQ2_XS | MoE | 12.7+11.5 GB | yes — 29–40 tok/s | 8192 | Atomic |
| Qwen3.6-35B-A3B MTP | MoE | ~18 GB | yes — 21–37 tok/s (short–medium); collapses to 12.6 @ 5.7K, 11.1 @ 7.7K | 32K | Strata |
| Qwen3-Coder-30B-A3B UD-Q3_K_XL | MoE | 13.8 GB | marginal — 19.8 (llama.cpp cache 3000) / 20.2 (colibri) | 8192 | llama.cpp |
| Gemma-4-26B-A4B | MoE | — | yes on long prompts (21.2), no on short (8.9) | — | 4gbVramStrata |
| LFM2.5-24B-A2B | MoE | — | no (18.6) | 4096 | llama.cpp |
| gpt-oss-20b | MoE | — | no (13.1) | 4096 | llama.cpp |
| Inkling-2-Mini GSQ-RCO | MoE loop | — | **no** (max 13.3, IQ2_XXS Strata) | 8192/32K | Strata |
| Qwen3.8-27B IQ2_XXS dense | dense | 7.2 GB | no (9.1) | — | llama.cpp full offload |
| Ternary-Bonsai-2.5-27B Q2_0+MTP | dense | 7.9 GB | no (11.9) | — | llama.cpp |
| Qwen3-VL-4B / Spark-X2.6-4B | dense | ~3 GB | yes (35.8–42.2) | 4096 | llama.cpp |
| Qwen2.5-Coder-7B Q4_K_M | dense | 4.68 GB | yes (29.5, p2) | 16K | llama.cpp |
| Ornith-1.5-9B | dense | ~9B | yes (30.1) | — | ghost-infer |

**Practical upper bounds:** the largest MoE still ≥20 tok/s =
**Qwen4-35B-A3B at ctx 8192 (Atomic: 40–45 tok/s warm)**; for 32K ctx,
**Qwen3.6-35B-A3B 20.7 tok/s @ 1.7K prompt and 17.9 tok/s @ 5.7K**. The
largest dense ≥20 tok/s = 7B Q4_K_M / 9B (29.5–30.1 tok/s). Everything
above falls to 9–13 tok/s.

Headroom: any MoE ≈ 7.3–7.9 GB VRAM; the smallest dense ≈ 1.9 GB →
**two resident models are impossible**. Multi-user must go through one
model + `--parallel` (1.79× at p2) or an exclusive swap queue.

---

## 5. Atomic Engine / wide_mmvq — kernel tricks (5–10 points)

Sources: atomic-engine (commit 2ce871f), the
`/opt/ai-stack/polystrata-test/engine/src/poly/wide_mmvq.{cu,hpp}` copy,
`pascal-dp4a.cuh`, `dp4a.hpp`, `host_res_alloc.hpp`, `expert_card.hpp`,
`cpu_experts.hpp`, `docs/BATCHED_DMA.md`, `docs/OLDER_GPUS.md`.

1. **Explicit "wide" blocks, not raw ggml formats** — `kWideQK = 256`,
   `kWideQ8K = 32`. Structs: `WideQ81Block{half2 ds; int8_t qs[32];}`
   (34 B), `WideQ80Block{half d; int8_t qs[32];}`,
   `WideQ4KBlock{half2 dm; uint8_t scales[12]; uint8_t qs[128];}`
   (**144 B**), `WideQ5KBlock` 176 B, `WideQ6KBlock`, with
   `static_assert(sizeof(...))` — the layout is pinned so blocks can be
   `cp.async`'d 16 B at a time.
2. **cp.async 16 B per transfer** — `qm_copy16()`:
   `cp.async.ca.shared.global [dst], [src], 16` +
   `__cvta_generic_to_shared`. This is how 34/144/176 B blocks move from
   global to SMEM without register staging.
3. **Spill-free multi-stage pipeline** — Q8_0 kernel: "Zero-spill 4-stage
   8-block cp.async.ca"; static SMEM **17,408 B** (< 32 KiB),
   256 threads/CTA, 0 register spills, **bitwise identical** to the scalar
   version.
4. **Pinned-small CTA tiles** — Q6_K: `16 rows × 16 cols/CTA, 4 warps,
   32 KiB SMEM`, `__launch_bounds__(128, 2)`; Q8_0 kernel
   `__launch_bounds__(256, 2)`. Occupancy 2 blocks/SM so H2D latency hides.
5. **Exact masked MMA** — kernel names `poly_q6k_mma_wide_kernel` /
   `poly_q80_mma_8blk_kernel` / "Wide exact masked-MMA": uses int8 `mma`
   with masks for remainder rows/cols instead of a separate scalar path →
   one kernel handles any ncols.
6. **Fast unmasked path at large ncols** — "Fast unmasked m16n8k32 INT8 TC
   kernels for Q5_K/Q4_K/Q6_K at ncols = 3x", selected via env
   `STRATA_POLY_WIDE_MMA_FAST`, plus the short-circuit
   `ggml_type == 8 && ncols >= 4 && n_in % 32 == 0` → `run_q80_8blk`.
7. **Warp reduction without full shfl** — native_mmvq's XOR butterfly
   replication (16,8,4,2,1) at lane 0, then `r4[L] = r8[L] + r8[L+4]`,
   `r2a = r4[0]+r4[2]`, `r2b = r4[1]+r4[3]`, final accumulation
   `r2a + r2b` — output bitwise identical to the reference path, which
   matters so benchmark results stay comparable.
8. **K-quants handled by table configuration, not per-type code** —
   `pascal-dp4a.cuh` registers each type via a
   `CASE(type, nthreads=256, occupancy=2, J=64, I=8|16, sram_layout, K_vram=MMQ_ITER_K, stream_k=false, fallback=true)`
   macro for Q1_0, Q2_K, … MXFP4 with `Q8_0`/`Q8_1`/`Q2_K` SMEM layouts.
   `CASE` is defined in the vendored ggml-cuda `mmq.cuh`.
9. **Weight streaming from pinned host + expert cards** —
   `host_res_alloc.hpp` = "host residual buffer allocation with
   pinned-first + pageable fallback, lock-loop headroom checks,
   host-registration overlap detection"; `expert_card.hpp` explains the
   second card owning specific experts, the host routing, and experts
   not in cache computed on CPU; `cpu_experts.hpp` computes experts on
   CPU directly from GGUF bytes (Strata's own dot-product + quantizer,
   results equivalent to ggml-cpu).
10. **Batched DMA (experimental, do NOT rely on it)** —
    `--pcie-mode dma` + `STRATA_DMA_BATCH=1` uses `cudaMemcpyBatchAsync`
    (CUDA 13+); default 0 (per-expert copy). Its own doc states this is
    "an experiment to reduce host submission overhead, **not a
    demonstrated increase in model tokens per second**".
11. **sm_61 specifics**: `-DSTRATA_EXPERIMENTAL_SM60=ON` lowers the floor
    to CC 6.0 and recompiles the missing paths (Volta attention, kernel
    #540 below sm_75); `STRATA_DEQUANT_WIDE=0` and `STRATA_SM61_TABLE=0`
    restore the old dequant/layout. The original engine rejected < CC 7.5
    in CMake, so the sm_61 build is a separate build (`engine-cuda12/`), one
    choice per model based on the oldest card.
12. **Why Atomic prompt processing is 4–5× higher** (132–347 tok/s vs
    44–79 tok/s) = the combination of (2) 16 B cp.async, (3) zero-spill
    4-stage, (6) unmasked INT8 TC path, and (8) the K-quant table — not
    architectural magic.

---

## 6. What FAILS / is bad in other engines (avoid in pascal-infer)

1. **OOM from two resident models** — MoE 7563 MiB + smallest dense
   1925 MiB = 9488 > 8192 → the second model fails to start. Proven
   solution: `exclusive: true` + `swap: true` groups.
2. **`--moe-cache` given to a dense model** →
   `llama_init_from_model: failed to initialize the context: MoE cache req...`;
   Ornith-1.5 & DeepSeek 9B (`qwen35` dense architecture) must return to
   `llama-dense`.
3. **Expert cache too large → OOM** (6200 MiB) and cache too small →
   back to vanilla (Inkling 1536 MiB = 3.8 tok/s).
4. **q4_0 KV cache + 32K ctx collapses decode** in the wrong engine:
   5.2–5.3 tok/s vs PolyStrata's 17.0–17.5 tok/s on the same load.
5. **MTP/drafting slower on P4000** (26.3 vs 37.3 short) → disable
   (state files indeed use `--draft off`).
6. **Atomic tops out at 8,192 MiB (8,039 used)** on medium Inkling →
   no headroom, OOM-prone.
7. **Atomic is one request at a time** — llama-swap queues; no internal
   batching. This is the weakness pascal-infer can beat for the
   multi-session target.
8. **ghost-infer: prefill not batched** — flat 11.5 tok/s for every
   prompt length, 2,900 tokens need 248 s; `GHOST_INFER_RPW` 1/2/4 changes
   nothing. Also doesn't support `qwen2`, `qwen4exp` (type#23),
   `qwen35` 2-bit (type#19).
9. **ghost-infer spends more VRAM for less**: 8,013 MiB / 9.5 tok/s vs
   llama.cpp 4,865 MiB / 9.0–10.6 tok/s on the same model.
10. **Host tuning doesn't help**: 11 of 14 host tuning steps can't be done
    from inside the container; the 3 that can → 0 measured gain. Don't
    waste time on swappiness/THP/zram.
11. **CUDA driver mismatch** — libggml-cuda RUNPATH to libcuda 550 vs
    driver 580 → `unsupported display driver / cuda driver combination`;
    fix `LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu`. This will bite
    pascal-infer too.
12. **Incomplete engine state dumps / native server rejects arguments**:
    `qwen36.engine.log` contains
    `native ERR expected: GEN <max_new> [key=value ...] <id,id,...>`
    (log tail) — the native server needs an explicit GEN protocol;
    don't assume free-form CLI flags.

---

## 7. What data does not exist

- `/opt/ai-stack/refs/atomic-engine/` — **does not exist** (`refs/` holds
  only `llama.cpp`). wide_mmvq sources are in
  `/opt/ai-stack/polystrata-test/engine/src/poly/`.
- `/opt/ai-stack/monitoring/` — **no historical per-model tok/s metrics
  data**. What exists: only `README-MONITORING.md`
  (dashboard/thresholds: VRAM yellow 6500 / red 7800 MiB, temp yellow
  70 °C; LFM3 load verification → 1999 MiB / 41 °C / 30.4 W),
  `prometheus/prometheus.yml` (+2 backups),
  `grafana/{dashboards,provisioning}`; Prometheus retention 30 days.
- `/opt/ai-stack/strata/` holds only `INTEGRASI-2026-12-18.md` + `apikey`.
  `/opt/ai-stack/4gbvramstrata/` has no bench-results README; only
  `MOE-MODEL-DEVELOPMENT.md`, `README-PLAN.md` (draft plan, status
  "prepared for review only"), `setup-work/`, `src/`.
- No `pascal-infer` benchmark table containing tok/s —
  `bench/RESULTS.md` was still Phase 0 (vmm_probe, kernel parity,
  `matvec_dp4a` M=1..4 PASS cosine 1.0, `rmsnorm max_rel 1.9e-07`,
  prefill M=32 cos_err 4.4e-14, attention Q8_0 GQA 4/2 hd128
  cos_err 1.4e-13) — **no model/decoding had been measured yet**.
- No freetoken-pascal data containing tok/s (what exists: PASCAL.md
  about the `__grid_constant__` patch + cu126 wheel, BACKLOG.md, and 4
  Python bench scripts).

---

## 8. Concrete recommendations for pascal-infer

1. **Targets to beat**: 40–45 tok/s Qwen4-35B-class MoE @ ctx 8192, and
   20.7 tok/s @ 32K ctx Qwen3.6. For dense: 29.5 tok/s 7B Q4_K_M,
   30.1 tok/s 9B.
2. **Reference memory budget**: experts in RAM 2.6–4.6 GB; expert cache
   in VRAM ±4.0 GB; q8_0 KV in VRAM; total VRAM ≤ 7.6 GB.
3. **Kernel priorities**: copy cp.async 16 B per transfer + zero-spill
   4-stage pipeline + `__launch_bounds__(N, 2)` + exact masked MMA with
   an unmasked path for large ncols. That is what gives Atomic prompt
   132–347 tok/s.
4. **dp4a**: sm_61 has `__dp4a` (only GP100/P100 doesn't —
   `OLDER_GPUS.md:172`), so the int8 dot-product path is available;
   don't copy P100 bit-exact emulation.
5. **What to beat**: serial Atomic (1 request), ghost-infer's unbatched
   prefill. Continuous batching (`--parallel 2` gave 1.79× on
   llama.cpp) is the biggest gap.
6. **Don't** rely on swap/zram/NVMe/mmap for tok/s: bmoe CUDA≈Vulkan,
   host tuning zero-gain, ghost-infer mmap+pinned is actually slowest
   (9.5 tok/s).
