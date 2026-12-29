# Benchmark Report — pascal-infer (CT host, Quadro P4000 sm_61)

_Measured summary as of 2026-12-22. Raw per-experiment numbers are in
`bench/RESULTS.md`; this document is only the gate summary and main tables._

## Gate summary

| Gate | Target | Status | Evidence |
|---|---|---|---|
| Gate-4 Qwen3-Coder-30B | ≥17 tok/s, VRAM ≤7,424 MiB | **PASS** (18.3–20.8 tok/s, 7,408 MiB) | `gpu_decode` 512 steps |
| Gate-4 Qwen3.6-35B | ≥19 tok/s, VRAM ≤7,424 MiB | **PASS** (19.7–20.5 tok/s, `nvidia-smi` peak 7,409 MiB) | host PVE polling |
| Gate-4 Qwen4-35B | ≥20 tok/s | **PASS** (20.2–20.4 tok/s @512, warm cache) | universal RPP=2 + fusion; see RESULTS entry 12 |
| Gate-5 multi-session | 4 sessions @ ≥20 tok/s (aggregate ≥80) | **NOT YET** (batched SSM+attn installed & exact parity: Qwen4 aggregate 2 slots 28.9 / 4 slots 44.5 / 8 slots 62.1 tok/s; remaining bottleneck = matvec dequantization) | RESULTS entry 18 |
| Gate-7 sidecar/hibernate | Mode A attach <1 s; Mode B restore <2.5 s; A→B→A 20× without OOM/KV corruption | **PARTIAL** (engine session park/restore proven exact incl. `.pskp` files; min-dwell anti-thrash + 503 installed & tested; Mode A blocked by dense GPU engine/Gate-3; 20× test not run) | RESULTS entry 22 |
| Gate-6 server | 6 sessions 60 min no crash/leak; SSE <30 ms/token | **PARTIAL** (formal 60-min soak PASS functionally: 2,668 requests 0 errors, flat VRAM 7,409 MiB, RSS stepped up following expert working set then plateaued; physical SSE <30 ms/token not achieved at ~20 tok/s) | RESULTS entries 16–17 + endpoint tests |

## Single-session decode (ctx 512, 512 steps, inside the 7,408 MiB fence)

| Model | tok/s | Hit | Notes |
|---|---|---|---|
| Qwen3.6-35B-A3B-MTP (qwen35moe) | 19.7–20.5 | 72–74% | SSM GDN + full-attn q-gate |
| Qwen3-Coder-30B-A3B Q3_K_XL | 18.3–20.8 | 92–93% | ±15% host variance between runs |
| Qwen4-35B-A3B GSQ IQ3_XXS | 20.2–20.4 (warm cache) | 77.1% (GPU) | hyper-connection + PLE; remaining misses served by CPU tail |

## Multi-session (sequential round-robin vs lockstep batch)

| Configuration | Aggregate | Per slot |
|---|---|---|
| 2 slots sequential | 18.85 tok/s | 9.43 tok/s |
| 2 slots batch | 23.51 tok/s | 11.76 tok/s |
| 4 slots sequential | 18.79 tok/s | 4.70 tok/s |
| 4 slots batch | 27.04 tok/s | 6.76 tok/s |
| 8 slots batch | 27.76 tok/s | 3.47 tok/s |

Per-slot state isolation proven: per-slot output tokens identical 100%
to single-slot reference (teacher forcing, different order per slot).
Aggregate ceilings at ~28 tok/s because per-slot sections (SSM,
attention, experts) still execute sequentially inside the batch step.

## Short soak (server, not the 60-min Gate-6 soak)

24 sequential+parallel chat requests (3 bursts × 4) + 1 stream:
all responses valid, 0 errors in `/metrics`, stable VRAM
7,409 MiB, process RSS grew from touched mmap expert pages (not a
visible heap leak). The 6-session 60-minute soak had not been run at
report time.

## Limitations still in force (at report time)

- Qwen4: contexts >2048 tokens rejected (sparse indexer not yet implemented).
- Server v1: one generation at a time per model (lockstep batching
  between requests in the engine thread), greedy only, token-by-token prefill.
- Mode A sidecar (dense co-resident) not yet present; Mode B equivalent
  unload/reload already exists (`POST /admin/unload`).
- Production cutover (LiteLLM → :18100) **not yet performed**, awaiting
  explicit system-owner approval after Gate-6 fully passes.
