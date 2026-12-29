# 10 — Multi-Session & Multi-User Optimization Design for the Production Host

Status: **APPROVED by the system owner 2025-12-25** (D1–D4 follow this
document's recommendations; see §11)
Date: 2025-12-25
Founding owner decision: top priority is **both** —
(1) many users concurrently on the same model, and
(2) many users concurrently on different models.

## 1. Intent & why

The production AI service (LiteLLM → llama-swap → one engine) currently
serves users serially per model: the second user waits for the first to
finish, and a user with a different model triggers an expensive
unload/load (swap). The goal is to raise real concurrency without
changing production answer quality — the direct lesson of the T8.5
cutover rollback (2025-12-25), where a replacement engine whose quality
was not yet equal was rejected by the owner and production was returned
to the incumbent.

## 2. Goals, non-goals, anti-goals

**Goals**

- G1 — Same-model concurrency: ≥4 simultaneously active sessions on the
  default model and on small/9B-class models, with measured aggregate
  throughput higher than serial (not merely a moved queue).
- G2 — Different-model concurrency: two selected models can serve
  concurrently without swap-thrash over a ≥30-minute test window; pairs
  that physically do not fit in VRAM are declared explicitly, not promised.
- G3 — Multi-user fairness: one heavy user/team cannot consume every
  slot; per-team/per-user limits are enforced by LiteLLM and measured.
- G4 — Every production configuration change has a tested backup +
  rollback before being applied, following the existing
  `config.yaml.backup-*` and `ops/rollback-cutover.sh` patterns.

**Non-goals**

- Replacing the GPU / adding VRAM (the 8 GB P4000 is a fixed constraint).
- Big-bang cutover to `pascal-infer` (explicitly cancelled at T8.5).
- Co-residing two large MoE models — physically impossible in 8 GB
  (each alone is 6.5–7.4 GB).

**Anti-goals (what failure looks like)**

- Concurrency "up" on paper while aggregate throughput does not rise
  (mere time-slicing) — must be caught by phase gates, not claimed as pass.
- Silent quality regressions: plain-content vs `reasoning_content`,
  tool-calls, JSON schema, or streaming changing without parity.
- OOM/silent crashes at full slots, or swap thrash making every user
  slower than the serial baseline.

## 3. Verified constraints (reference host, 2025-12-25)

- 1× Quadro P4000 8 GB (sm_61, driver 580), unprivileged container
  4 cores, 24 GB RAM, 4 GB swap. There is only one GPU — all concurrency
  shares this card.
- `AGENTS.md` guardrail: do not edit the incumbent router/gateway configs
  without approval + regression; GGUF models are read-only; other
  production containers (chat UI, monitoring, etc.) must not be disturbed.
- LiteLLM: models live in the DB (`LiteLLM_ProxyModelTable`), not YAML;
  `drop_params: true`, `cache: false`, `request_timeout: 900`.
  Accounts: 2 users, 3 teams (Family/Friends = all-proxy-models,
  General Member = subset), 19 API keys (at design time).
- llama-swap (incumbent router): `globalTTL 900`, `unloadTimeout 30`,
  `healthCheckTimeout 400`; three groups all currently
  `exclusive: true` (`active-moe`, `active-dense`, `dense-9b-27b`).

## 4. Current bottleneck map

| Backend | Concurrency now | Evidence/size |
|---|---|---|
| Strata Qwen3.6-35B-A3B (default) | `--parallel 1` (qwen36 launch preset) | Engine supports `--parallel 1..8`; 37.3 tok/s short-stream, 7411 MiB VRAM, ctx 32768 |
| Atomic Qwen4-35B-A3B / Uncensored | 1 request at a time; llama-swap queues | 25.8 tok/s cold → 40–45 tok/s warm; VRAM figures not recorded in config — must be recorded at F0 |
| llama.cpp small dense (≤4B) | `--parallel 2` + `--cont-batching`, total ctx 16384 | Measured: 2 parallel requests = **1.79×**; idle VRAM 1.9–4.8 GB, peak 2-req ~6.1 GB (Qwen3.5-4B) |
| llama.cpp MoE (gemma-4, Qwen3-VL-30B) & MoE-lite (LFM2.5, gpt-oss) | `--parallel 1` (MoE) / p2 (lite) | `--cpu-moe` + expert cache 1000–2000 MiB; small VRAM but single slot |
| llama.cpp dense 7–9B (R1-7B, V4-Pro, Ornith) | `--parallel 1`, ctx 8192, ngl 99 (exception: Qwen2.5-Coder-7B already `llama-dense-p2`, ctx 16384) | VRAM ~5.2 GB — room for a 2nd slot must be proven |
| llama.cpp Coder-30B | `--parallel 1`, ctx 16384, cpu-moe 3000 MiB | Coding agents need long per-session ctx |
| `pascal-inferd` (staging, inactive) | Multi-slot (Qwen3.6 slots6 ctx4096; 1.5B slots10), paged KV, prefix cache, Mode A/B | Burst 8/8 HTTP 200 @ 12.1 tok/s aggregate; but single-stream ~1.59× below incumbent, small ctx, quality parity failed (T8.5) |

VRAM implications (hard wall 8192 MiB):

- A large MoE alone leaves <800 MiB — no room for a second model from
  any incumbent engine.
- Small dense (1.9 GB) + large MoE indeed **does not fit** in the
  incumbent stack (documented 2025-12-18); co-residency was only ever
  proven via pascal Mode A (shrunk expert pool + dense reserve,
  tested peak 7315 MiB).
- Per-slot context shrinks as `--parallel` rises (ctx split across
  slots). Prompts exceeding per-slot ctx must be rejected cleanly
  (HTTP 400), not silently truncated — this behavior is part of every
  phase gate.

## 5. Approaches considered

- **A. Optimize the incumbent only.** Raise `--parallel` on Strata &
  llama.cpp per profile, TTL/anti-thrash tuning, LiteLLM fairness.
  Lowest risk, identical quality; ceiling: still 1 resident model, so
  goal (2) is served only as a fairer queue, not true concurrency.
- **B. Revive pascal-infer as the main backend.** The only proven
  mechanism for multi-model co-residency, but exactly the path rolled
  back at T8.5 for quality parity; needs a parity program first, not
  a cutover.
- **C. Staged hybrid (CHOSEN, per the "both" confirmation).**
  Incumbent track (A) first for goal (1) with hard gates; goal (2) in
  two layers — anti-thrash + fairness in llama-swap/LiteLLM for all
  model pairs, and true co-residency only for certified pairs via the
  pascal path after per-model parity passes. No cutover before parity;
  no co-residency promises that violate the VRAM wall.

## 6. Target architecture

```
User/team (own API key each)                     [T3 fairness]
        │
        ▼
LiteLLM :4000 ── per-team&user rpm/tpm, budgets, per-model-class timeouts
        │
        ▼
llama-swap :8080 ── TTL/min-dwell anti-thrash, model-aware queue
        │                │
        │                ├─ same model: N parallel slots per profile (T1)
        │                └─ different model: 1 resident + fair queue (T2a)
        ▼
Per-model engine (strata / llama.cpp / atomic)     [T1]
        ▲
pascal-inferd :18100 (staging) ── Mode A/B, paged-KV, prefix cache
   └─ only parity-passed models may ascend (T2b/F5)
```

## 7. Work tracks

### T1 — Same-model concurrency (incumbent)

- Strata: spike `--parallel` semantics (truly concurrent decode or
  time-sliced?) then step 1→2→4 on the qwen36 preset. Other presets
  (inkling-class) follow the same pattern if the spike passes.
- llama.cpp: extend the proven `llama-base-p2` pattern —
  9B dense to p2, Coder-30B to p2 with 8192 ctx/slot, small dense
  p2→p4 (4096 ctx/slot), MoE-lite p4 — **only if** concurrency tests
  prove peak VRAM ≤7900 MiB.
- `--cont-batching` and `q8_0` KV are already active in the `llama-core`
  macro; keep them.
- Atomic Qwen4 stays serial until engine concurrency is proven; for
  this model concurrency = fair llama-swap queue (T3), not parallel slots.

### T2 — Different-model concurrency

- **T2a (all pairs, incumbent):** cut swap cost with min-dwell/TTL from
  actual logs + model-aware routing (a request for the resident model
  must not trigger swaps by alternating other-model requests). Target:
  a fair, predictable queue, not parallel illusion.
- **T2b (certified pairs, pascal Mode A):** certify
  "1 large MoE (shrunk pool) + 1 small dense ≤2 GB" pairs in staging
  :18100 with ≥30 min interleaved soak. Pairs outside certification
  (e.g. two large MoEs) are not promised and stay on T2a.

### T3 — Multi-user fairness & identity (LiteLLM)

- Set rpm/tpm and budgets per team & per user/key (LiteLLM model_info),
  initial values from post-F0 traffic data — one heavy user hits their
  quota, others still get slots.
- Evaluate `drop_params` vs `session_id`: if the receiving backend
  rejects unknown fields, don't force it — use user/key identity for
  fairness and queueing; per-session prefix cache only on the direct
  pascal path. Decision recorded from spikes, not assumptions.
- The chat UI is already multi-user at its layer and shares the LiteLLM
  backend; unchanged besides inheriting T3 fairness.

## 8. Execution phases & numeric gates

Every phase: backup config/DB → change → test → decide pass/fail →
rollback script prepared *before* the production change. Standard
concurrency test: N simultaneous users × short measured-token prompts,
from outside LiteLLM (:4000), recording HTTP codes, aggregate & per-user
tok/s, peak VRAM (`nvidia-smi`), RSS, and swap log (switch count).

| Phase | Change | Pass gate (all required) |
|---|---|---|
| F0 Baseline | No change; concurrency matrix {model class} × {1,2,4 users} | Baseline table recorded in `bench/RESULTS.md` (the reference for all speedups) |
| F1 Strata parallel | `--parallel 2`, then 4 (qwen36 preset) | 4 simultaneous users: 4/4 HTTP 200; aggregate tok/s ≥1.5× serial F0; tok/s/user ≥50% single-stream; VRAM ≤7900 MiB; zero OOM/5xx over 10-min soak. Aggregate fail ⇒ time-slice semantics ⇒ stop at p1 + rely on T3 |
| F2 llama.cpp profiles | p2/p4 per class (T1), one profile per iteration | Same as F1 per profile; additionally: prompt > ctx/slot rejected cleanly with 400; 2-user peak VRAM ≤7900 MiB |
| F3 LiteLLM fairness | rpm/tpm/budgets per team&user; `session_id` decision from spike | 2-user test: full user capped at quota (429 from LiteLLM, not backend 500/timeout), other user still 200; no model_list/team-access regression |
| F4 Anti-thrash T2a | TTL/min-dwell/routing in llama-swap from F0–F3 logs | 15-min alternating 2-model workload: switches ≤1 per 5 min; no request hangs past timeout; switch count down vs baseline |
| F5a Mode A certification | Large-MoE + small-dense pair in staging :18100 | 30-min interleaved soak: both models 200 throughout, zero OOM, VRAM ≤7900 MiB, stable RSS |
| F5-0 pascal defect characterization | Same canonical prompts (same GGUF) incumbent vs pascal in staging :18100: `finish_reason` distribution, finished tokens, truncation rate (finish=length mid-sentence), repetition; test each §11 diagnosis item | Measured defect report recorded in `bench/RESULTS.md` before any fix; disproven items explicitly struck |
| F5b pascal per-model parity | Per-model checklist: content, `reasoning_content`, tool-calls, JSON schema, streaming+`finish_reason`, tokenizer parity samples, tok/s single & concurrent | Every checklist item passes apples-to-apples vs incumbent **and** is owner-approved per model before that model is switched; everything else stays on incumbent |

F5 is not a schedule promise: it is the precondition for pascal
ascending, and per-model decisions stay with the system owner
(lesson of T8.5).

## 9. Risks & unknowns that must be spiked (not assumed)

1. Strata `--parallel` semantics: true concurrency vs time-sliced —
   decides whether F1 lives or dies.
2. Real VRAM of extra slots: KV per slot + (`--cpu-moe`) expert cache +
   24 GB host RAM (swap currently 2.8/4 GiB used) — measured, not computed.
3. 4-core contention: `--threads 4` + cpu-moe + many-session prompt
   processing can flatten aggregate; per-class profiling must prove it.
4. `session_id` through LiteLLM (`drop_params`) — backend behavior
   toward extra fields must be proven in staging.
5. Atomic Qwen4 serial: if the engine turns out to support concurrency,
   the path changes; if not, queue fairness is the only tool.

## 10. Decisions left to the builder (after spikes)

- rpm/tpm/budget values per team (from F0 data, not current guesses).
- Strata `--parallel` steps (2→4 vs straight to 4) and which profiles
  merit p4.
- Session passthrough method in LiteLLM, if the spike proves it safe.
- Mode A pair certification order (which pairs have real traffic).

## 11. Builder-check results (2025-12-25) & open decisions

Reviewed by an independent reviewer against live config; two factual
corrections are already applied in §4 (Coder-7B already p2; small-dense
VRAM range 1.9–4.8 GB) and one unverified figure is labeled F0 debt.

**Answered by the project itself (recorded, not a question):** per-human
identity does not reach LiteLLM today — the chat UI uses one service key
(`svc-openwebui-family` → Family team) for all its UI users, and the
gateway layer does not verifiably forward per-human identity; personal
keys exist only on the direct API path.

**Builder decisions (my call, owner may correct):**

- C1 (Q4 fairness): fairness = **concurrency caps**
  (`max_parallel_requests` in LiteLLM per key/user, Redis-backed) **plus**
  rpm/tpm — not rpm/tpm alone, because one long generation holds a slot
  for minutes while counting as 1 rpm. Requires a verification spike
  before F3.
- C2 (Q3 F3 scope): F3 applies per-key/per-team first (including the chat
  UI svc key as one identity); per-human fairness via the chat UI is a
  separate phase needing permission to change chat-UI config.
- C3 (Q2 pascal topology): proposal — promoted models use `api_base`
  directly to pascal (T8.5 pattern, rollback proven), with a hard
  anti-T8.5 rule: promote one model only if its exclusive-group siblings
  are promoted too or its group is disabled, and loading only from
  verified-empty GPU. The single-GPU arbiter is enforced procedurally +
  pascal's VRAM fence, not by two control planes loading simultaneously.
- C4 (Q8 windows & sign-off): every production-touching phase (F1–F4)
  needs per-phase owner sign-off, executed off-peak; the 4-user load
  test is deliberately charged to production because no staging replica
  of strata/atomic exists — this consequence is explicitly approved,
  not silent.

**Open owner decisions:**

- D1 (Q1) — **DECISION 2025-12-25: follow the recommendation** —
  first targets Qwen2.5-Coder-1.5B then Qwen3.6-35B-A3B; checklist
  tolerance is sampled-quality + reasoning/tool/streaming, not
  token-exact. Pascal parity program scope: quality-defect fixes enter
  scope with what budget, what tolerance (token-exact vs sampled
  quality), and which 1–2 models are first targets? This decides
  whether F5 is a days-long gate or an open-ended quality program —
  and whether true G2 co-residency is deliverable or staging-only.
- D2 (Q5) — **DECISION 2025-12-25: follow the recommendation** — model-aware
  queue prioritizing the resident model, wait max 180 s then retryable
  429. Contention policy: queue with priority (resident model first?
  per-user round-robin?) with what maximum wait then retryable 429, or
  immediate fast-fail? This decides whether T2a/T3 suffice as config
  tuning or need a new model-aware fair-queue component in front of
  llama-swap (the largest scope jump in the incumbent track).
- D3 (Q6) — **DECISION 2025-12-25: follow the recommendation** — long-ctx
  profile kept as a separate model alias; overflow in parallel profiles
  = clean 400. Minimum ctx per session per class: Coder-30B is now
  16K/session, the p2 proposal makes it 8192/slot, small-dense p4
  becomes 4096/slot. Is a clean HTTP 400 overflow rejection acceptable,
  or is a long-ctx fallback profile mandatory (separate model alias in
  llama-swap, e.g. `…-Long` p1 16K) for coding agents?
- D4 (Q7) — **DECISION 2025-12-25: follow the recommendation** —
  per-user ≥50% single-stream at 4 users, TTFT ≤2× serial baseline,
  Mode A ≥60% of warm incumbent. Acceptable latency floors: minimum
  per-user tok/s, maximum TTFT, and Mode A speed-drop tolerance
  (expert pool shrinks 4753→2833 MiB at measured regrow stage) —
  which canonical workload is the reference (short chat vs long
  coding vs reasoning)?

**Owner note (2025-12-25) — observed pascal defects:** poor answers,
even truncated, unlike other engines. Code-based diagnosis (F5-0 must
prove/refute each item with identical canonical prompts):

1. **Structurally truncated generation budget.** `clamp_max_tokens`
   defaulted to **256** tokens when the client sent no `max_tokens`,
   then `min(ctx − prompt)` (registry ctx was 4096/2048 vs incumbent
   8192–32768); the generation loop stopped at `pos >= ctx`. Long chat
   history + reasoning consumed the budget → `finish_reason=length`
   mid-answer.
2. **No reasoning separation.** No think/reasoning code existed in
   pascal-inferd: `reasoning_content` always absent, raw `<think>`
   tags entered content — incumbent strata separated correctly.
3. **Hardcoded prompt template.** `build_chat_prompt` assembled its own
   ChatML (`<|im_start|>role…`) and ignored the GGUF
   `tokenizer.chat_template` per model; tool-call format was also
   home-grown, not the arch-native format.
4. **No per-model sampling defaults / repeat penalty.** When the client
   sent no temp/top_p/top_k, the server fell back to greedy argmax —
   degenerative repetition; the incumbent hardcodes
   `--temp/--top-p/--reasoning-budget` per model in llama-swap. EOS
   was relatively safe (`default_eos` + `<|im_end|>` + `<|endoftext|>`)
   — not a prime suspect.

F5 fix direction (outside the gate, proven by F5-0 first): raise
logical per-slot ctx via paged-KV (page pool bounds full sessions, not
ctx), align default `max_tokens` with the incumbent, use the GGUF
template per model as-is, split `<think>` into `reasoning_content`
(streaming & non-streaming), per-model registry sampling defaults
mirroring llama-swap profiles.

## 12. Out of scope for this design

- Adding hardware / a second GPU.
- Enabling the 15 catalogue models that pascal did not support at the
  T8.5 cutover — they stay on the incumbent until per-model parity.
- Changes to non-AI containers (search, dashboards, monitoring) beyond
  reading their metrics.
