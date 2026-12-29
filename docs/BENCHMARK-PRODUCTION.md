# Production Benchmark Report — pascal-infer (Quadro P4000 sm_61)

_Final summary as of 2025-12-24. Raw per-experiment numbers are in
`bench/RESULTS.md` (entries 1–33 for this report); this document is the
final model × sessions × tok/s × VRAM × RSS table for the cutover
decision (T8.4)._

## Recommendation — current status: CUTOVER T8.5 CANCELLED, ROLLBACK COMPLETE (2025-12-25)

Production was fully returned to `llama-swap` (owner decision: pascal-infer
responses did not yet match prior production quality). Recovery verified:
all five models (Qwen3.6, Coder-30B, Qwen4, 1.5B, R1-7B) 200 via LiteLLM on
the incumbent path, streaming normal, VRAM 7411 MiB. Important recovery
note: the original `litellm_params` of the 5 models (containing encrypted
strata api_key) were restored byte-exact from the pre-cutover pg_dump;
switch/rollback scripts now **must never send api_key**. Historical notes
from before the cutover:

1. **Gate-5 waived (owner decision, 2025-12-24)**: the 80 tok/s @4-session
   target was withdrawn. Measured ceiling of the latest build
   **59.5–60.1 tok/s @4** (fixed-token 59.9), **74.4 @8**, **82.6 @16**
   (the 80+ aggregate is reached at 16 sessions, not 4). Single-session
   **23.4–23.5 tok/s** remains below the incumbent's 37.3 tok/s (~1.59×
   slower for 1 stream).
2. **Basic Mode A sidecar exists**: the dense engine is integrated into
   server/registry; small dense models (≤2400 MiB estimate) co-reside with
   an MoE inside the 7,408 MiB fence (tested peak 7315 MiB) while the MoE
   keeps streaming. Missing: warm attach <1 s, dense multi-slot/session,
   automatic MoE pool regrow, the 20× Mode B switch test.
3. **24-hour soak (T8.1) passed** (47,109 requests, zero post-restart
   errors, production pause protection worked 1×240 s) — details in the
   addendum below.

## Gate status

| Gate | Target | Status | Main evidence |
|---|---|---|---|
| Gate-1 sm_61 kernels/FFI | No tensor cores, green parity | **PASS** | `scripts/gate1.sh` (early RESULTS) |
| Gate-2 Loader + tokenizer | 3 models without OOM; identical tokenizer | **PASS** (tokenizer 200/200, Qwen4 120/120) | `bench/tok_parity.sh` |
| Gate-3 Dense GPU | 1.5B ≥40 tok/s; 7B ≥18 tok/s | **BASIC PASS** — GPU decode 1.5B **71.1 tok/s**, 7B **31.1 tok/s**; CPU argmax parity 3/3; dense integrated into server + Mode A sidecar; llama.cpp comparator missing | Entries 36–37 |
| Gate-4 MoE single-session | Qwen4 ≥20, Qwen3.6 ≥19, Coder ≥17 tok/s; VRAM ≤7424 MiB | **PASS** all three models (Qwen4 now 23.4–23.5) | Table below |
| Gate-5 Multi-session | 4×≥20 tok/s (≥80); 6×≥17 tok/s | **WAIVED / CLOSED** (owner decision 2025-12-24; ceiling 59.5–60.1 @4; 82.6 @16) | Entries 27–33, addendum |
| Gate-6 Server | 6 sessions 60 min no crash; SSE <30 ms/token | **PARTIAL** — functional soak passed; SSE bound by decode speed (~43 ms/tok at 23.5 tok/s) | Entries 16–17, 24 |
| Gate-7 Sidecar | Mode A <1 s; Mode B restore <2.5 s; 20× switch | **PASS (basic)** — Mode A warm 0.15 s + automatic regrow (7317↔7409 MiB); Mode B 20× switches pass, restore 2.25–2.30 s (<2.5), sessions identical across swap | Entries 37, 41–43 |
| Gate-8 Hardening | 24 h soak + packaging + cutover | **PASS (T8.1–T8.4)**; T8.5 cutover not done & needs explicit approval | Entries 24–26, addendum |

## Single-session decode (ctx 512, inside the internal 7,408 MiB fence)

| Model | tok/s | Expert hit | Peak VRAM (host) |
|---|---|---|---|
| Qwen4-35B-A3B IQ3_XXS (latest build 2025-12-24) | **23.4–23.5** | 92.6% | 7,408 MiB |
| Qwen3.6-35B-A3B-MTP | 19.7–20.5 (before kernel lanes; needs re-measure) | 72–74% | 7,409 MiB |
| Qwen3-Coder-30B-A3B Q3_K_XL | 16.5–20.8 (before kernel lanes; host variance) | 92–93% | ≤7,408 MiB |

## Multi-session (Qwen4, lockstep batch, ctx 512, greedy, warm cache, latest build)

| Sessions | Aggregate | Per session | Notes |
|---|---|---|---|
| 1 | 23.4–23.5 tok/s | 23.5 tok/s | vs incumbent 37.3 (~1.59× slower) |
| 2 | 36.5 tok/s | 18.2 tok/s | 128 steps |
| 4 | **59.5–60.1 tok/s** (fixed-token 59.9) | 14.9 tok/s | 256 steps, 2 A/B rounds |
| 8 | 74.4 tok/s | 9.3 tok/s | 128 steps |
| 16 | **82.6 tok/s** | 5.2 tok/s | 128 steps; 80+ aggregate reached here |

Batch vs sequential parity: **257/257 tokens** on both slots under
teacher forcing for 256 steps (and new output bit-identical to the
pre-overlap build). VRAM stayed 7,408 MiB at every batch size.
2025-12-24 build journey (all default-on, env fallbacks available):
IQ3S/other-IQ/Q8_0/Q4K/Q5K/Q6K kernel lanes (+FMA parity
`__fmul_rn/__fadd_rn`), single contiguous-slot DMA expert load + pinned
ring buffer, miss pread/DMA overlap with hit segments in `ffn_grouped`,
and skipping `fill_hot` in the decode loop (default `PASCAL_FILL_BUDGET`
0; server still fills when idle). Batch-4 self-gen rose 45.5 → 60.1 tok/s;
single 20.2 → 23.5 tok/s.
4-slot self-gen profile (before fill skip): FFN grouped 7.67 s
(pread 1.58 + dma/sync 2.50), router 1.66, head 1.64, recproj 1.55,
inprep 1.11, ssm 0.85, attncore 0.76, recout 0.70, attnproj 0.55,
beta 0.19, probe 0.22; fill cost 1.03 s removed after the skip.

## Server & stability

| Test | Result |
|---|---|
| Gate-6 soak 60 min, 6 sessions | **PASS**: 2,668 HTTP 200 requests, 0 errors, 49,528 tokens; flat VRAM 7,409 MiB (60 samples); RSS staircase 3.85→5.50 GB following expert working set, then plateau |
| Phase-8 chaos | Giant max_tokens clamped; 30K prompt → clean 400; 20 concurrent: 16×200 correct + 4×429 admission; SSE client kill recovers; **kill -9 → systemd restart → healthy** |
| Important chaos findings | Prompt > context caused illegal-memory-access (fixed: 400 guard + engine backstop); scheduler index bug swapped tokens between queued requests (fixed, concurrent now 16/16 correct) |
| 24-hour soak (T8.1) | **PASS**: 47,109 successful requests, 0 post-restart server errors, 1,336,791 tokens, flat VRAM 7,411 MiB, RSS plateau 2.32 GB; production pause worked 1×240 s. Addendum below |
| Packaging (T8.3) | systemd unit + env + README installed; start→healthz 3.2 s (warm); at report time the service was active only for the soak |

Note: the server soak ran on the pre-kernel-lane build (Qwen3.6 model,
15.63 tok/s average over 6 HTTP sessions). Real HTTP server speeds with
the latest build need a short re-test before any cutover decision; the
`gpu_decode` numbers above are the GPU-path upper bound.

## Comparison with the incumbent

On the same GPU, the incumbent engine (`llama-swap`, Qwen3.6-35B-A3B-MTP)
measured **37.3 tok/s single-session** (no MTP drafting), vs
`pascal-infer` **23.5 tok/s** on Qwen4 with the latest build (~1.59×
ratio). In multi-session aggregate, `pascal-infer` passes the single
incumbent figure from 4 sessions (60 tok/s) and reaches 82.6 tok/s at
16 sessions. pascal-infer's proven advantages are the hard 7,408 MiB
VRAM fence, the multi-model registry with automatic switching,
admission control, and soak stability — not single-stream speed.

## Deliberate / known limitations

- **Gate-5 waived 2025-12-24**: the system owner decided to stay at the
  7,408 MiB ceiling and stop chasing 80 tok/s @4 sessions. The accepted
  ceiling is 59.5–60.1 tok/s @4 (fixed-token 59.9), 74.4 @8, 82.6 @16.
  Accepted consequences: single-stream ~1.59× slower than incumbent;
  SSE ~43 ms/token (> 30 ms target); Qwen4 ctx >2048 and full-GPU dense
  models remain out of scope.
- Qwen4 contexts >2048 tokens rejected (sparse indexer not yet implemented).
- Tools/function-calling remain best-effort (prompt injection, no
  grammar); `response_format json_schema` not yet enforced.
- Sampling now fully supported (`temperature/top_p/top_k/seed`,
  verified: temp=0 ≡ old greedy, reproducible seeds, top_k=1 ≡ greedy)
  at the cost of copying logits per token.
- Mode A (dense sidecar) was blocked by the dense GPU engine (Gate-3).

## Recommended next steps

1. ~~Finish the 24-hour soak → stop the service → addendum to this report.~~ **Done** (soak passed; service already disabled, GPU returned to production).
2. ~~Explicit cutover checkpoint with the system owner: accept the current
   ceiling as a staging/batch engine, or prioritize one of: (a) kernel
   port project, (b) dense GPU engine + Mode A, (c) chunked prefill +
   radix prefix.~~ **Decided 2025-12-24: accept the ceiling, stop chasing
   80 tok/s @4 (Gate-5 waiver).**
3. Next functional priorities (if continued): (b) dense GPU engine +
   Mode A, (c) chunked prefill + radix prefix cache, or persistent
   `session_id`; or apply a hybrid routing strategy (single-stream to
   incumbent, multi-session to pascal-inferd).
4. Before cutover (T8.5, still needs explicit owner approval):
   run a short HTTP load test with the latest build on the production
   model (Qwen3.6) and decide routing/cutover scope.


## Addendum 2025-12-24 — 24-hour soak results (T8.1)

The 24-hour soak completed (86,395 s last sample, 1,440 samples):
47,109 successful requests from 6 mixed workers; the only recorded
"error" was a connection-refused spin during the sampling deploy-restart
window (~60 s) — post-restart server errors_total = 0 and the 24 h
systemd journal is clean. 1,336,791 tokens generated (15.63 tok/s
average over 6 sessions), expert hit-rate 89.8%, flat VRAM 7,411 MiB,
RSS plateau 2.32 GB. Production protection triggered 1× for 240 s
(soak pause + unload, then resumed). Post-soak the service was disabled;
GPU 0 MiB, llama-swap healthy.

## Addendum 2025-12-24 — Gate-5 waiver & latest build (entries 27–33)

Owner decision (2025-12-24): **the 7,408 MiB VRAM ceiling is kept and the
80 tok/s @4 target is no longer pursued**. Gate-5 closed as a waiver with
the latest Qwen4 ctx512 ceiling numbers: single 23.4–23.5 tok/s (hit
92.6%); 2 sessions 36.5; 4 sessions 59.5–60.1 (fixed-token 59.9);
8 sessions 74.4; 16 sessions 82.6 tok/s. Batch-vs-sequential parity
257/257 on both slots; output bit-identical to pre-expert-load-overlap
builds. `pascal-moe`/`pascal-kernels-ffi` tests green; all new kernel
lanes and overlays have env fallback switches (`PASCAL_LANE_*=0`,
`PASCAL_OVERLAP_LOAD=0`, `PASCAL_FILL_BUDGET`). Service `pascal-inferd`
remains disabled; GPU back to production (0 MiB); no changes to
LiteLLM/llama-swap configuration.


## Addendum 2025-12-24 — Persistent `session_id` + server determinism

`pascal-inferd` now supports persistent `session_id` on
`/v1/chat/completions` and `/v1/completions` (meta + `park_session`
blob in `PASCAL_SESSIONS_DIR`, token-prefix resume, 409 guard for a
running session, safe fallback for corrupt files, across restarts).
E2E Qwen4 ctx512: resumed turn-2 greedy output identical to a fresh
request; identical across restart. Note: full KV blob per session
±72 MB (ctx512 Qwen4) — disk management needed.

Correction finding: the server default now **disables the CPU tail**
for non-cached experts (`PASCAL_ENABLE_CPU_TAIL=1` to opt in) because
CPU-vs-GPU summation order made greedy tokens cache-state dependent
(fresh1 ≠ fresh2). All earlier `gpu_decode` benchmarks used
`PASCAL_NO_CPU_TAIL=1`; the old server soak (Qwen3.6) ran with the CPU
tail active, so its tok/s figures are not directly comparable.

Short HTTP validation Qwen3.6 ctx2048 slots4 (latest build, greedy):
cold warmup 15.76 s/64 tok; single 5.76 tok/s; 4 workers × 2 req
(48 tok): 10.04 tok/s aggregate, 8/8 200; stream 64 tok ~6.94 s; expert
hit 87.8%. Host/page-cache variance is large; a longer load/soak test
on this build is still needed before cutover.


## Addendum 2025-12-24 (entry 36) — Automatic prefix cache & PSKP2

`ParkedSession` is now PSKP2 format (used KV pages only; full SSM/PLE
state) — Qwen4 ctx512 23-token session blob 72.08→66.51 MB (dominated
by SSM state). The server adds an **automatic KV prefix cache**
(host RAM, LRU, `PASCAL_PREFIX_CACHE_MB` default 256 MB, `0` off,
`PASCAL_PREFIX_CACHE_MIN_TOKENS` 8): a request without `session_id`
whose prompt starts with a stored snapshot restores KV and processes
only the delta, greedy output identical to fresh (tested raw-token &
multi-turn chat), with `pascal_prefix_cache_*` metrics in /metrics and
/v1/stats. No extra VRAM use; the 256 MB budget ≈ 3 Qwen4 snapshots.


## Addendum 2025-12-24 (entry 36) — Dense GPU engine (Gate-3 core)

Module `pascal-moe/src/dense_gpu.rs` + `dense_decode`: GPU dense decode
for Qwen2/Qwen2.5 (Q8_0/Q4_K/Q6_K, QKV bias, NeoX RoPE, paged Q8_0 KV,
SwiGLU) — Gate-3 speed targets exceeded: **1.5B Q8_0 71.1 tok/s**
(≥40) and **7B Q4_K_M 31.1 tok/s** (≥18), VRAM ~1.8/4.5 GiB. CPU parity
Qwen2Dense 3 tokens: argmax 3/3, cosine 0.9988–0.9997. Prompt text
coherent. Not yet: server/registry integration, Mode A co-resident
sidecar, chunked/batched prefill compute, llama.cpp comparator,
Qwen4 sparse indexer >2048.


## Addendum 2025-12-24 (entry 37) — Dense server integration + Mode A sidecar

The server selects a dense backend (`DenseGpuModel`, arch qwen2) or MoE
(`GpuModel`) per model; the registry scans small dense models
(estimate <=2400 MiB) as Mode A sidecars and reserves
`PASCAL_VRAM_RESERVE_MB` (1920 MiB for Qwen2.5-Coder-1.5B ctx512) from
the 7,408 MiB fence by trimming the MoE expert pool. E2E test: Qwen4
streaming 64 tokens kept running (200 + [DONE]) while the dense sidecar
answered "Hello!"; both models loaded=true; `nvidia-smi` peak
**7315 MiB**; unloading dense dropped VRAM to 5489 MiB and Qwen4 kept
serving; reload co-resident again. Limitations: dense 1 slot/serialized,
dense `session_id` 400, no dense prefix cache yet, no automatic MoE
pool regrow, Mode B 20× switch not yet run.


## Addendum 2025-12-24 (entry 38) — Chunked/batched prefill (dense)

The dense engine now has `prefill(tokens, start)` in chunks of ≤4 tokens
with `m_rows>1` matmul + batched `kv_quantize_at`; the dense server uses
prefill for all prompt tokens except the last. Bit-identical to
token-by-token (`max_abs logits = 0`). Prefill of 120 tokens: 1.5B
0.567 s (~3× vs token-by-token), 7B 1.580 s (~2.5×). Long prompt via
dense HTTP 0.59 s. MoE has no chunked/batched prefill yet.


## Addendum 2025-12-24 (entry 39) — Dense session_id & prefix cache + PDKP1

The dense engine now supports KV park/restore (PDKP1 format, 12-token
ctx512 blob = 487 KB) so persistent `session_id` and the automatic
prefix cache work for dense models (resume across restart identical to
fresh; multi-turn cache-on == cache-off). Dense stays 1 active
slot/serialized.


## Addendum 2025-12-24 (entry 40) — Dense multi-slot/batched decode

The dense engine supports multiple slots (`open_with_slots`) and
inter-slot batched decode (`decode_batch_slots`, ≤4-token chunks with
`m_rows>1` matmul, per-slot KV/attention); the server no longer forces
dense to 1 slot. Two concurrent dense requests 200+correct in 0.25 s;
batch-vs-per-slot parity max_abs logits = 0. Dense session/prefix &
Mode A still pass.


## Addendum 2025-12-24 (entry 41) — Mode A warm attach (sidecar preload)

A small dense sidecar is preloaded at startup (default ON,
`PASCAL_SIDECAR_PRELOAD=0` to disable) using the same VRAM reserve;
startup 3.77 s to healthz, first dense request while the MoE streams
0.154 s (<1 s), peak 7319 MiB (<=7424). Remaining: MoE pool regrow after
sidecar unload and the Mode B 20× switch.


## Addendum 2025-12-24 (entry 42) — Automatic Mode A MoE pool regrow

Unloading the dense sidecar (with no other dense resident) triggers the
MoE to restore its expert pool to the full fence (2833 -> 4753 MiB;
VRAM 7317 -> 7409/7408 MiB); grow is automatically deferred while the
MoE is streaming. Reloading dense shrinks the MoE back to a 1920 MiB
reserve (4753 -> 2833 MiB); both models stay co-resident inside the
fence. The Mode B 20× switch remains backlog.


## Addendum 2025-12-24 (entry 43) — Mode B 20× switch tested

Qwen4 ctx512 + dense 7B DeepSeek Q4_K_M ctx512: 10 A→B→A cycles = 20
successful switches without crash; A→B load dense 7B 4.1–4.3 s; B→A +
parked-session restore + 2 tokens **2.25–2.30 s (<2.5 s)**; output
identical to fresh; resume log 10/10. Mode A warm+regrow and basic
Mode B now pass; note that 12K-token/3-parallel-user sessions were not
yet tested (registry ctx still 512–2048).


## Addendum 2025-12-24 (entry 44) — Pre-cutover HTTP soak validation & measured backlog

Latest-build HTTP soak Qwen3.6 slots6 ctx2048 (180 s, 6 chat workers):
144/144 HTTP 200, 0 errors, 3,132 tokens, 16.84 tok/s aggregate, flat
VRAM 7,409 MiB (37 samples, <=7,424), RSS 540->731 MiB, expert hit
90.2%. The 256 MiB prefix cache held 4 snapshots (254 MiB) with no hits
on random short prompts.

Remaining functional items are documented with numbers/design in
`docs/BACKLOG-MOE-PREFILL-QWEN4-SPARSE.md`: MoE chunked prefill
(Qwen4 TTFT baseline at 32/64/128 tokens = 2.01/3.03/6.27 s;
layer-major `prefill_chunk` recommendation + SSM/PLE loop + grouped
experts) and Qwen4 sparse >2048 (indexer metadata 4 heads×128
top_k 2048, 44 tensors ±29 MB, QSA kernel port from atomic-engine).
The 2048 limit stays a clean 400.

Cutover recommendation stays **not yet** (needs explicit approval;
single-stream ~1.59× incumbent; Mode A only small dense sidecars;
MoE chunked prefill & Qwen4 >2048 backlog).


## Addendum 2025-12-24 (entry 45) — MoE chunked/batched prefill done

`GpuModel::prefill(slot, tokens, start)` in chunks of ≤4 is now active
for all MoE models (Qwen4/Qwen3.6/Coder) and the server uses it for
prompt[..len-1] on every backend. Parity vs token-by-token: identical
argmax, max_abs logits **0.000000** on all three models. Qwen4 ctx512
HTTP TTFT at 32/64/128 prompt tokens dropped from 2.01/3.03/6.27 s to
**1.22/1.93/3.74 s** (+57–68%). Session resume & prefix cache still pass.


## Addendum 2025-12-24 (entry 46) — HTTP re-soak after MoE prefill

Latest build `a1edfd1` (MoE chunked prefill active) re-tested with an
HTTP soak Qwen3.6 slots6 ctx2048 120 s 6 workers: 102/102 HTTP 200,
0 errors, 2,232 tokens, 17.76 tok/s aggregate, flat VRAM 7,409 MiB
(25 samples), RSS 540->731 MiB, expert hit 90.5%. No functional/VRAM
regression.


## Addendum 2025-12-24 (entry 47) — Qwen4 sparse attention >2048

Qwen4 now accepts `ctx > 2048` using the QSA indexer (4 heads ×128,
top_k=2048, idx_block=4): exact dense up to 2051 tokens, after which
the block pool + top-k scoring + new sparse attention kernel
(`pascal_qsa_attn_decode_f32`) take over. Dense ctx2048 vs 2056
compatibility: max_abs logits 0.000000. Sparse ctx2060 test
(pos2051/2052) finite, 0.063/0.082 s; HTTP 2052-token prompt → 200 in
93.68 s. Parity against the atomic-engine reference and long-context
prefill optimization remain backlog. The old 400 limit is lifted for Qwen4.


## Addendum 2025-12-24 (entry 48) — QSA fused D2H & POST /v1/vram

QSA now fuses the two indexer projections + one D2H per layer (no
regression; dense compat max_abs 0). New endpoint `POST /v1/vram`
(grow/release expert pool inside the 7,408 MiB fence) tested: VRAM
7317→5489→7409 MiB; dense 400; not-loaded 404; MoE keeps serving.


## Addendum 2025-12-24 (entry 49) — json_schema enforcement + chaos + regression

`response_format json_schema` is now enforced (subset validator;
violations → structured schema_violations error). Extra chaos passes:
session during streaming, /v1/vram grow during streaming (deferred),
small prefix budget, sidecar unload during streaming + automatic
regrow. Full regression: tests green, dense session/modea/soak re-run
ALL PASS. Cutover status remains not-yet (awaiting explicit owner approval).


## Addendum 2025-12-25 (entry 50) — CUTOVER T8.5 EXECUTED (CANCELLED, see entry 51)

Owner approval received; executed at idle GPU + no traffic (7-day spend
log empty). Changed: api_base of 5 models in the LiteLLM DB (partial
PATCH; cost/rpm/team intact) -> http://172.19.0.1:18100/v1; systemd
pascal-inferd active (5-model registry, full 4643 MiB MoE pool);
UFW allow 18100 on the ai-net bridge; Prometheus pascal_inferd job up;
SSE bug (missing finish_reason on final chunk) found by a strict
LiteLLM client and fixed during cutover. Verification: non-stream/
stream/Mode B switch (1.5B 2 s, back 9 s including anti-thrash retry)/
burst 8/8/flat VRAM 7411 MiB/RSS 968 MB. Rollback tested < 1 minute
(PATCH-back script + service disable; llama-swap auto-load). Limits:
15 exotic models fail while pascal holds the GPU; single-stream ~1.6×
incumbent; session_id does not pass through LiteLLM (drop_params).


## Addendum 2025-12-25 (entry 51) — CUTOVER ROLLBACK (production recovered)

Owner decision to cancel the cutover executed: api_base of 5 models back
to llama-swap; pascal-inferd disable+inactive (GPU 0 MiB); original
`litellm_params` (without api_key) restored exactly from the pre-cutover
pg_dump + litellm restart; switch/rollback scripts updated to never send
api_key. Verification: 5/5 models 200 via LiteLLM (incumbent), streaming
normal, 0 new WARNs; VRAM 7411 MiB. Cutover status: **CANCELLED**;
pascal-infer back to staging mode :18100.
