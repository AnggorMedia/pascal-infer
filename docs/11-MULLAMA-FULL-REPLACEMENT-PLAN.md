# 11 — Plan to Fully Replace the Engine with Mullama (replacing llama-swap + Strata + Atomic)

Status: **PLAN** — awaiting per-phase owner decisions (drafted 2026-12-26
from all F0–F5 session evidence, the vLLM trial, and the Mullama trial,
RESULTS entry 70). This document is a plan; it makes no production change
by itself.

> Outcome note (2026-12-28): the owner chose the pascal-infer production
> path instead (`docs/12`). This Mullama plan is retained for analysis;
> head-to-head measurements are in RESULTS entry 83.

## 1. Goal & non-negotiable physical limits

Owner goal: one engine (Mullama) replaces all existing engines, with
multi-session and multi-user working, and a per-request floor of ≥10 tok/s.

Physical limits on this 8 GB card that cannot be negotiated away:

- Mullama is **llama.cpp** (fork `local-llm-net/llama.cpp`, branch
  `mullama-parity`) — the same kernels as the incumbent `llama-server`.
  It is not a faster new engine; its added value is the daemon:
  per-model context pools, multi-residency with LRU eviction, model
  management, and an OpenAI/Ollama API in one process.
- The Mullama daemon **does not expose `--cpu-moe`/moe-cache**
  (verified from source: only an unused field in `sys.rs`; absent from
  ModelParams/daemon config). Large MoE models can therefore only be
  partial-offloaded per layer (`gpu_layers` per load is available).
- Specialized backends that give today's MoE speeds have no Mullama
  equivalent: Strata (Qwen3.6 37 tok/s, Inkling) and Atomic (Qwen4exp).

## 2. Per-model migration matrix (21 LiteLLM models)

The "Mullama path" column is an honest estimate from available evidence;
Phase 0 below must prove every row marked *verify*.

| Model | Engine today | Mullama path | Expectation |
|---|---|---|---|
| Qwen2.5-Coder-1.5B | llama.cpp p2 | native, full GPU | same speed (±62 tok/s) |
| DeepSeek-R1-7B | llama.cpp p2 | native, full GPU | same |
| Qwen2.5-Coder-7B | llama.cpp p2 (not yet in LiteLLM) | native, full GPU | same (needs LiteLLM registration) |
| Qwen3.5-4B, Spark-X2.6 | llama.cpp p4/p2 | native (`qwen35`) | same (identical kernels) |
| DeepSeek-V4-Pro-9B, Ornith-1.5 | llama.cpp p2 | native (`qwen35`) | same |
| LFM3, LFM3-Omni | llama.cpp p2 | *verify* (`lfm3` in fork) | same if supported |
| Qwen3-VL-4B (+Thinking) | llama.cpp p2 no-mmproj | *verify* (text `qwen3vl`) | same if text runs |
| LFM2.5-24B (MoE) | llama.cpp cpu-moe | partial layers / no cpu-moe | **drops** — measure in Phase 0 |
| gpt-oss-20b (MoE) | llama.cpp cpu-moe | partial layers | **drops** — measure |
| gemma-4-26B (MoE) | llama.cpp cpu-moe | partial layers | **drops** — measure |
| Qwen3-VL-30B (MoE) | llama.cpp cpu-moe | partial layers | **drops** — measure |
| Qwen3-Coder-30B (MoE) | llama.cpp cpu-moe p2 | partial layers | **drops** from 35–40 tok/s aggregate |
| Qwen3.6-35B-A3B | **Strata** 37 tok/s | partial layers measured 9.2 tok/s @ngl12 | **large drop** — conscious owner decision |
| Qwen4-35B-A3B (+Unc.) | **Atomic** 25–45 tok/s | *verify* (`qwen4exp` in fork unproven) | possibly **does not run** |
| Inkling-2-Mini (+IQ2) | **Strata** | *verify* (`inkling2_loop` in fork registry, llama.cpp b12600+) | untested |
| Qwen3.8-27B, Ternary-27B | llama.cpp tight/ngl36 | partial layers | stays slow (both CPU-bound) |

## 3. Target architecture

```
User (per key/team, F3 caps unchanged) ──► LiteLLM :4000 (unchanged)
                                            │  per-model api_base →
                                            ▼
                                   Mullama daemon (single process)
                                   ├─ model registry (local GGUF alias/path)
                                   ├─ per-model: gpu_layers, context_size,
                                   │  context_pool_size (session slots)
                                   ├─ LRU eviction under VRAM pressure
                                   └─ Prometheus /metrics (already in Mullama)
```

Configuration decisions to take in Phase 0–1:

- **One daemon vs two**: one daemon simplifies operations but
  `gpu_layers`/context-pool are global-ish per load; two daemons
  (different ports, LiteLLM routes per model to the right daemon) give
  per-group VRAM isolation at the price of two processes. Plan
  recommendation: **one daemon** first, measure eviction; split if needed.
- **Residency sets**: VRAM is not statically allocated per model in
  Mullama — it loads until pressure, then LRU-evicts. For predictable
  latency, popular model groups must always fit together: the measured
  co-resident set is {1.5B (ctx4096) + R1-7B (ctx4096)} = 7795 MiB.
  A large-MoE set never fits with anything else — its behavior becomes
  like llama-swap (load-on-demand, evict others) with per-model reload
  costs that must be measured.
- **CPU threading**: context pool × threads/core — Mullama's own source
  warns about oversubscription (`N contexts × n_threads` drowns the
  CPU). On a 4-vCPU container, sane initial settings: threads=2,
  pool=2–4, validated in every concurrency test.

## 4. Execution phases (each with gate + rollback)

All phases use the same characterization harness (canonical F5-0 prompts,
per-request metrics, ≥10 tok/s floor) and the proven backup pattern
(`LiteLLM_ProxyModelTable` dump + per-model `api_base` PATCH;
llama-swap config untouched until the final phase).

- **Phase 0 — fork capability verification** (staging, no production
  routing touched): load-test every *verify* architecture above on the
  official release binary (qwen4exp, inkling2, lfm3, qwen3vl-text,
  spark2_5); measure MoE partial-offload for Qwen3.6/Coder-30B/gemma/
  gpt-oss/LFM2.5 at several `gpu_layers` points. Output: final
  "runs / doesn't run / speed" matrix per model. Gate: no model claimed
  migratable without its measurement row.
- **Phase 1 — small-subset pilot**: staging Mullama daemon serves
  {1.5B, R1-7B} (already proven co-resident); LiteLLM routes for both
  models switched; Open WebUI + mixed 4-user concurrency test; gate:
  per-user ≥10 tok/s at 2+2, zero 5xx, VRAM ≤7900 MiB.
- **Phase 2 — dense wave**: llama.cpp-native dense models (Qwen3.5-4B,
  Spark, V4-Pro, Ornith, Coder-7B, LFM3 if Phase 0 passes) migrated
  per model with before/after characterization. Same daemon or second
  — decided from Phase 1 eviction data.
- **Phase 3 — llama.cpp MoE wave**: Coder-30B, gemma-4, gpt-oss,
  LFM2.5, VL-30B with Phase-0 `gpu_layers`; per-model gate ≥10 tok/s
  single-session and no quality regression (F5 harness). Models that
  fail the gate stay on llama-swap (old daemon not shut down — full
  replacement happens only if every row passes).
- **Phase 4 — special models**: Qwen3.6 (Strata→Mullama partial) and
  Qwen4/Inkling only if Phase 0 proves they run **and** the owner
  approves the written per-model speed drop. If the fork doesn't
  support qwen4exp, this path stops at Atomic — stated explicitly,
  not hidden.
- **Phase 5 — decommissioning**: if and only if Phases 1–4 pass for
  the entire targeted catalogue: shut down llama-swap + Strata/Atomic
  containers, make Mullama a systemd service with the final registry,
  archive old configs. Rollback at any phase = restore `api_base` from
  the F5b dump (proven <1 min).

## 5. Targeted capacity (from entry-73 calculations)

- Pilot scenario (1.5B+R1 co-resident): 4 generate slots, ±10 tok/s
  per user fully mixed → ±6–7 sustained online users.
- Full dense scenario (one resident dense model, pool 4): equals the
  incumbent F2 profiles (±22 tok/s per user at 4 sessions) because the
  kernels are identical.
- Large MoE: capacity is whatever Phase 0/3 measures per model; the
  honest expectation is below today's Strata/Atomic — that is the main
  price of "one engine for everything" and must be a conscious
  per-model owner decision, not silently accepted.

## 6. Main risks

1. **Fork drift**: Mullama binds its own llama.cpp fork
   (`mullama-parity`); upstream updates and kernel fixes don't flow
   automatically — a real maintenance cost to budget for.
2. **Surprise eviction**: LRU under VRAM pressure can evict a warm
   model mid-long-session; mitigation: budget-aware residency sets per
   phase, not reliance on eviction.
3. **Thread oversubscription**: large pool × default threads can cripple
   a 4-core CPU (their own source warns); every concurrency test must
   use the final thread settings.
4. **Daemon maturity**: young project (v0.5.x); CLI/dev UX still rough
   (observed: daemon auto-start loop during smoke test). Needs
   operational hardening (systemd unit, log rotation, healthcheck)
   before production.
