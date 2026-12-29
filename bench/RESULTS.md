# Benchmark & Validation Results — Summary

Measured on the reference host: **Quadro P4000 (GP104, `sm_61`, 8 GB)**,
driver 580.x, CUDA 12.4, Intel Core i5-8400T (AVX2), 4 vCPU container.
All numbers below are decode tok/s unless stated otherwise. The full
historical lab log (90 numbered entries) is retained in the internal
branch; this file is the public summary.

## Head-to-head vs Mullama 0.5.1 (same models, same prompts)

| Metric | pascal-infer | Mullama (llama.cpp fork) |
|---|---|---|
| Qwen2.5-Coder-1.5B single-stream | 32.4 t/s | 55.1 t/s |
| Qwen2.5-Coder-1.5B, 4 concurrent (per user) | **36.3 t/s** | 16.5 t/s |
| Qwen2.5-Coder-1.5B, 4 concurrent (aggregate) | **145.1 t/s** | 65.9 t/s |
| DeepSeek-R1-7B single-stream | 13.8 t/s | 27.6 t/s |
| VRAM, 1.5B @ 4 concurrent | 7501 MiB (pool-to-fence) | 3369 MiB |
| Two small models co-resident | via Mode A sidecar | 7791 MiB (1.5B+R1) |

Takeaway: llama.cpp-derived engines win single-stream on small dense
models; pascal-infer wins multi-user throughput on the same model
(batching amortizes weight reads) and is the only one of the two that
runs 26B–35B MoE models full-GPU on this card.

## Production model measurements (selected)

- Qwen3.6-35B-A3B (MoE, incumbent Strata): 28.6 tok/s serial reference;
  pascal serves it as the default model with 6 KV slots.
- DeepSeek-V4-Pro-Qwen3.5-9B: ~20 tok/s resident after the expert-pool
  reserve fix (see below); incumbent llama.cpp ~25 tok/s.
- LFM2.5-24B-A2B: ~5 tok/s long-form (parity with incumbent output
  length/behavior; prefill on long contexts ~3.3× slower — tracked
  optimization backlog in `docs/BACKLOG-MOE-PREFILL-QWEN4-SPARSE.md`).
- Gemma-4-26B-A4B: ~5 tok/s decode vs ~16 incumbent (known residual;
  functional parity verified by characterization harness).

## Correctness validation

Every supported model (18 GGUFs) passed a canonical characterization
harness (`scripts/f5_characterize.py`): identical prompt sets through
LiteLLM → incumbent vs pascal staging, checking finish reason,
reasoning/content separation, repetition, and sampled-quality
tolerance. Kernel parity suites (matvec dp4a, attention, router
softmax/sigmoid+selection-bias, SSM, shortconv) pass against CPU
fp32 references.

## Notable engineering findings (detail in docs/ and git history)

- CUDA VMM **is** available on GP104 with driver 580 (2 MiB granularity,
  handle aliasing works) → VMM Elastic Arena with slab fallback.
- `cudaDeviceSetLimit(cudaLimitStackSize, 64 KiB)` costs **1872 MiB**
  VRAM on P4000 — never called.
- `--use_fast_math` silently corrupts RoPE (`__sincosf` range
  reduction) — angles are evaluated in double precision instead.
- Mode A sidecar reserve starving the expert pool caused LRU thrash
  on dense models (DeepSeek-V4-Pro: 40% cache hit rate, ~0.1 tok/s
  effective) — dense models now skip the reserve.
- Streaming detokenization dropped multi-byte characters split across
  tokens (emoji) — fixed with partial-UTF-8 holdback decoding.
