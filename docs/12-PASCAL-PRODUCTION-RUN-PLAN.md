# 12 — Production Run Plan for the `pascal-infer` Engine

Status: **Phases 0–2 executed 2026-12-28 with owner approval (soak waived;
functional verification instead); Tier 1+2 promoted, Tier 3 (Spark/LFM3
promoted subsequently) pending per-model owner decisions for the rest.**
See the execution notes in §10. This document follows up the F5b decision
(RESULTS entry 67) and the design in `docs/10` (chosen approach C); it does
not replace the per-phase gates in `docs/06`.

## 1. Goals, non-negotiable principles, acknowledged limits

Goal: make `pascal-inferd` the production engine for the models already
proven in staging (16 models) **without a big-bang cutover**, using the
measured advantages from previous sessions: true same-model multi-user
concurrency (pascal 4-concurrent 1.5B: 36 tok/s/user vs mullama 16.5 —
RESULTS 83) and the broadest architecture coverage on this `sm_61` GPU.

Non-negotiable principles (learned from the F5b incident, not theory):

1. **No promotion without a working cross-engine arbiter.** The F5b trial
   proved: a resident pascal 1.5B (5269 MiB) makes Qwen3.6 requests via
   llama-swap fail with HTTP 500 after ±60 s, and vice versa.
   `POST /admin/unload` works manually, but nothing triggers it
   automatically per request.
2. **Per-model, not per-engine.** Each model is promoted individually,
   with numeric gates and per-model rollback (`ops/cutover-switch-models.sh`
   and `ops/rollback-cutover.sh` already accept model lists as arguments;
   full rollback < 1 minute + llama-swap auto-load).
3. **A phase closes only when its gate passes with numbers** recorded in
   `bench/RESULTS.md`, and the rollback drill has actually been run.
4. **The incumbent keeps running** for models outside the pascal registry
   and as the rollback path; no llama-swap configuration is removed.

## 2. Current state (at plan time)

- Production path: LiteLLM (`:4000`, 21 models) → llama-swap (`:8080`).
  `pascal-inferd` systemd `disabled/inactive` (since the T8.5/F5b
  rollback); unit ready in `ops/systemd/pascal-inferd.service`
  (`Restart=always`, bind `172.19.0.1:18100`, `TimeoutStartSec=300`).
- Pascal staging registry (`ops/models.json`): **16 models**, all passed
  F5 characterization vs the incumbent (RESULTS 74–85):
  Qwen3.6-35B-A3B, Qwen3-Coder-30B, Qwen4-35B-A3B, Qwen2.5-Coder-1.5B/7B,
  DeepSeek-R1-7B, Qwen3.5-4B, DeepSeek-V4-Pro-Qwen3.5, Ornith-1.5,
  Qwen3-VL-4B/30B-A3B, Gemma-4-26B-A4B, gpt-oss-20b, LFM3,
  LFM2.5-24B-A2B, Spark-X2.6.
- LiteLLM catalogue ∩ registry = **15 names**, with one name mapping that
  must be handled explicitly (see §3). Outside pascal: LFM3-Omni-2B,
  Qwen3.8-27B, Ternary-Bonsai-27B, Qwen3-VL-4B-Thinking, Inkling-2-Mini +
  Inkling-2-Mini-IQ2 (catalogue entries still present, backend unhealthy —
  IQ2 `api_base` empty — and the owner states the Inkling models were
  deleted; catalogue cleanup decision in §7). Pascal-only:
  Qwen2.5-Coder-7B (not yet registered in LiteLLM).
- Existing, tested assets: T8.5 cutover/rollback scripts (PATCH
  `api_base` per model, model name unchanged), F5b DB backup in
  `ops/f5b-backup-20261226/`, pascal `/admin/unload`, anti-thrash
  `PASCAL_MIN_DWELL_MS`, persistent `session_id` sessions, prefix cache,
  `/metrics` endpoint.
- Still missing: (a) cross-engine arbiter (shim that unloads llama-swap
  before forwarding to pascal + idle auto-unload in pascal), (b) LFM2.5
  name mapping, (c) LiteLLM registration for Qwen2.5-Coder-7B.

## 3. Name mapping (must be settled before Phase 2)

LiteLLM calls pascal with `model` = the name the cutover script sets.
Pascal routes by registry `id`:

| LiteLLM `model_name` | `litellm_params.model` today | pascal registry `id` | Action |
|---|---|---|---|
| LFM2.5-24B | LFM2.5-24B | **LFM2.5-24B-A2B** | Add alias in pascal registry **or** parameterize the cutover script with a name map |
| Gemma-4-26B-A4B | gemma-4-26B-A4B | Gemma-4-26B-A4B | Script sets `model` = `model_name` → matches |
| Ornith-1.5 | openai/Ornith-1.5 | Ornith-1.5 | Script sets `model` = `model_name` → matches |
| 13 other models | == LiteLLM name | == LiteLLM name | Direct match |
| — (none) | — | Qwen2.5-Coder-7B | Register a new model in LiteLLM (F3 pattern: provider `openai/Qwen2.5-Coder-7B`, `api_base` llama-swap first, PATCH on promotion) |

Verification per row = probe request via LiteLLM after PATCH returns
HTTP 200 + correct content (not merely `api_base` changed — the T8.5
script already verifies this; keep it).

## 4. Approaches considered

### A. Pascal primary for the registry subset + two-way arbiter (recommended)

Arbiter = small proxy shim in front of the pascal route (or middleware
inside pascal-inferd) that, before loading a pascal model, unloads the
llama-swap model via `POST /api/models/unload`; plus **idle auto-unload
in pascal** (free VRAM after N idle seconds so llama-swap models can load
again). New production component that must be built and tested on its
own — the single structural blocker.

- Pros: all 21 catalogue models stay available; full pascal same-model
  concurrency; Qwen3.6 et al. can be promoted without sacrificing exotic
  models.
- Cons: new production component; cross-engine switches cost ±60–90 s
  (model load), so minimum dwell must be aggressive (combined
  per-engine anti-thrash, see Phase 1).

### B. Pascal primary subset; llama-swap-only models unavailable while pascal is resident

Original T8.5 design: promote the default model (Qwen3.6) too so pascal
becomes the main engine; the 6 models outside the registry cannot be
served while pascal holds the GPU.

- Pros: no new component; existing scripts used as-is.
- Cons: user-visible availability regression; every exotic-model request
  while pascal is resident = HTTP 500 (proven in F5b), not a queue —
  unless an operator unloads manually. Acceptable only if the owner
  decides those 6 models may leave active service.

### C. Stay fully on the incumbent until the arbiter exists

Pascal stays in staging; per-model promotion deferred until Phase 1 is
done. This is actually the **current state** and the safe default if
Phases 0/1 are not done. Not an end strategy — just a safe starting point.

**Recommendation: A, with C as the Phase 0 state, and B only as an
explicit per-model owner decision in Phase 3.** Rationale: the sole
reason to push pascal into production is same-model multi-user +
16-model coverage; B sacrifices 6 catalogue models unnecessarily, and
the F5b failure mode (HTTP 500, not graceful degradation) would recur
on every exotic request.

## 5. Execution phases (each with gate + rollback)

Common promotion gates (from D1–D4 + measured): HTTP 5xx errors < 1%
during soak, pascal VRAM ≤ 7408 MiB fence (never > 7900), per-user
≥ 50% of single-stream at 4 same-model users, TTFT ≤ 2× serial,
rollback drill < 5 minutes wall-clock including the llama-swap model
loading and answering 200 again.

### Phase 0 — Foundations (no production change)

- [ ] Name mapping §3 settled (LFM2.5 alias **or** name map in script;
      chosen at implementation time, recorded here).
- [ ] LiteLLM registration for Qwen2.5-Coder-7B (defaults to llama-swap).
- [ ] Fresh backups of LiteLLM DB + `llama-swap/config.yaml` +
      `litellm_config.yaml` (`*.backup-prod-YYYYMMDD`), outside the repo.
- [ ] Production baseline recorded: per-model latency/errors from
      LiteLLM/llama-swap logs of the last week as soak comparator.
- Gate: no user-visible behavior change.

### Phase 1 — Cross-engine arbiter

- [ ] Shim: intercept requests to pascal (pre-load) → check resident
      llama-swap model/VRAM → `POST /api/models/unload` → wait for VRAM
      < threshold → forward. The shim listens on a port separate from
      staging (proposed `172.19.0.1:18101`); the cutover script points
      at the shim via `NEW_BASE`, while direct pascal (`:18100`) stays
      for staging/debug. Dwell: never unload more than 1× per
      `PASCAL_MIN_DWELL_MS` (align 2500 ms + load time).
- [ ] Idle auto-unload in pascal-inferd: env `PASCAL_IDLE_UNLOAD_SECS`
      (0 = off, default for this session); after idle, use the same
      unload path as `/admin/unload`. Persistent session files
      (`session_id`, `.pskp`) are not deleted by unload — verify in the
      Phase 1 test that sessions reload after the model reloads.
- [ ] Two-way collision test in staging: (i) llama-swap resident →
      pascal request enters; (ii) pascal resident → idle elapses →
      llama-swap request loads 200. Run **without** operator touching
      anything.
- Gate: both directions pass 3× consecutively; switch times recorded;
  no HTTP 500 on the triggering request or the next request to the
  other engine.
- Phase rollback: disable shim (bypass) + `PASCAL_IDLE_UNLOAD_SECS=0`;
  LiteLLM/llama-swap untouched.

### Phase 2 — One-model pilot (soak)

- First candidate: **Qwen2.5-Coder-1.5B** (small dense; F5b already
  proved the LiteLLM→pascal path; small blast radius).
  `systemctl enable --now pascal-inferd` (staging bind stays
  `172.19.0.1:18100`; LiteLLM reaches it via bridge — proven in F5b),
  then `ops/cutover-switch-models.sh Qwen2.5-Coder-1.5B`.
- 48–72 h soak with real traffic. Gate: general §5 + daily sample
  quality vs Phase 0 baseline (not token-exact; D1 sampled-quality
  tolerance). Daily sample = canonical P1/P3/P4 cases of
  `scripts/f5_characterize.py` against the promoted model.
- Mandatory mid-soak rollback drill: `ops/rollback-cutover.sh
  Qwen2.5-Coder-1.5B` (do not disable systemd first — prove the return
  path), measure time to stable 200, re-promote only if drill clean.

### Phase 3 — Tiered per-model promotion

Order by risk tier (each model = §5 gate + ≥24 h soak):

- **Tier 1 — dense, strongest parity:** Qwen3.5-4B, Qwen2.5-Coder-7B,
  DeepSeek-R1-7B (reasoning_budget 128 in registry — re-verify the cap
  stays 128 on the production path), Ornith-1.5, Qwen3-VL-4B.
- **Tier 2 — main MoE (default group):** Qwen3.6-35B-A3B (already the
  first registry entry, hence preloaded at systemd start),
  Qwen3-Coder-30B, Qwen4-35B-A3B, DeepSeek-V4-Pro-Qwen3.5,
  Qwen3-VL-30B-A3B (near-identical parity in F5; note P5 prefill
  523 s vs incumbent 150 s for long prompts — record as TTFT caveat).
- **Tier 3 — recorded caveats, explicit per-model owner decision:**
  Gemma-4-26B-A4B (thought-channel looping on long-form; decode
  ±5 tok/s vs incumbent ±16), gpt-oss-20b (P5 1041 s vs incumbent 197 s),
  LFM2.5-24B (long prefill 3.3× slower), LFM3 (sampling repetition
  P3/P4), Spark-X2.6 (P2/P5 looping exists in both engines; `<think>`
  channel near-tie).

### Phase 4 — Steady state & catalogue decisions

- Pascal = primary engine for the 16 registry models; llama-swap stays
  for the 6 models outside the registry with the arbiter as switch
  safeguard.
- Owner decisions (§7) executed: clean Inkling entries from LiteLLM
  (model deleted) or leave as dead entries; decide the fate of
  LFM3-Omni-2B / Qwen3.8-27B / Ternary-Bonsai-27B /
  Qwen3-VL-4B-Thinking (stay on llama-swap = needs the arbiter forever;
  or retire).
- Incumbent decommissioning criteria (if ever): no catalogue model
  outside the registry **and** Tier 1–3 soak clean ≥ 2 weeks. Until
  then llama-swap stays as the rollback path — this is not a mandatory
  step.

## 6. Operations & monitoring

- **Unit**: `systemctl enable pascal-inferd` only at Phase 2.
  `PASCAL_IDLE_UNLOAD_SECS` is set in `ops/pascal-inferd.env`
  (initial proposed value 600 — larger than any switch dwell).
  `PASCAL_SIDECAR_PRELOAD=0` stays unless internal Mode A is evaluated
  separately.
- **Simple SLOs**: watch pascal `/metrics` (tps, queue, KV, VRAM,
  expert hit-rate) + LiteLLM `/health/readiness` + VRAM > 7900 MiB
  alarm via existing `nvidia-smi`/exporter. HTTP 500 from llama-swap
  while pascal is resident = arbiter alarm (must not happen post-Phase 1).
- **Manual rollback runbook** (if scripts fail): PATCH `api_base` back
  to `http://llama-swap:8080/v1` via `ops/rollback-cutover.sh`,
  `systemctl disable --now pascal-inferd`, verify one Qwen3.6 request
  via LiteLLM returns 200. Target < 5 minutes (§5 gate). If a
  `LiteLLM_ProxyModelTable` row is corrupted by manual PATCH, restore
  from the Phase 0 SQL dump into the `litellm-db` database, then
  restart the `litellm` container (same procedure as F5b recovery).
- **Forbidden**: editing `llama-swap/config.yaml` / LiteLLM DB outside
  the cutover scripts + Phase 0 backups; stopping other production
  containers; loading pascal while VRAM serves production traffic
  without the arbiter.

## 7. Decisions needed from the owner

1. Approve approach A (arbiter) as the main path? (Recommendation: yes.
   Alternative B sacrifices 6 catalogue models while pascal is resident.)
2. Initial `PASCAL_IDLE_UNLOAD_SECS` value (proposed 600 s) and minimum
   cross-engine switch dwell.
3. Phase 2 pilot = Qwen2.5-Coder-1.5B, or another model the owner trusts
   more (e.g. Qwen3.5-4B)?
4. Tier 3 (§5): promote with caveats, or defer per model? Specifically
   Gemma4 (decode 3× slower than incumbent) and gpt-oss (P5 far slower)
   — promotion means a user-visible speed regression for those models.
5. Catalogue: delete Inkling-2-Mini/-IQ2 entries from LiteLLM now
   (model already deleted), and the fate of the other 4 llama-only models?
6. Qwen2.5-Coder-7B: register it in LiteLLM (1 new model) so it can be
   promoted in Tier 1?

## 8. Main risks

- **Switch thrash**: an over-aggressive arbiter can flip engines per
  request (±60–90 s/load). Mitigation: minimum dwell + idle-unload far
  longer than real inter-request gaps; the Phase 1 gate measures this.
- **Long prefill**: several pascal models (Gemma4, GPT-OSS, LFM2.5,
  VL-30B) prefill far slower than the incumbent on long prompts — TTFT
  regression visible before the first token. Recorded per model in
  RESULTS 76–85; Tier 3 is where the conscious decision lives.
- **Sampling defaults drift**: pascal registry defaults vs llama-swap
  presets can differ per model (Spark already aligned to 0.7/0.9;
  audit all 16 entries during Phase 2–3, including `reasoning_budget`).
- **Persistent sessions**: pascal `session_id` stores KV snapshots on
  disk; an engine migration mid-user-session means the old session
  starts fresh on the other engine — acceptable, note it in per-model
  release changelogs.
- **One GPU only**: everything lives inside the 7408 MiB fence. No phase
  may assume a second VRAM pool.

## 10. Execution notes (2026-12-28)

The owner approved approach A and waived the soak requirement (duration
gates replaced by per-phase functional verification). Deviation from the
original plan: the arbiter was implemented **inside pascal-inferd**,
not as a separate shim port —

- pre-load: the `load` closure calls llama-swap `POST /api/models/unload`
  then waits for an empty status (max 30 s) before opening the model;
- idle: env `PASCAL_IDLE_UNLOAD_SECS` in the engine loop; production set
  to **300** in `ops/pascal-inferd.env`.
- F5b-style collision test passed both ways (llama-swap Qwen3.6 resident →
  pascal preload empties it → probe `408`; 25 s idle in test → VRAM free →
  LiteLLM loads llama-swap again `408`).

Phase 0: full DB backup `ops/prod-backup-20261228/litellm-full.sql` +
configs; name mapping in cutover/rollback scripts (`LFM2.5-24B` →
`LFM2.5-24B-A2B`; `openai/` prefix preserved for Ornith-1.5 and
Qwen2.5-Coder-7B — without it LiteLLM rejects the PATCH);
Qwen2.5-Coder-7B registered in LiteLLM (catalogue now 22).

Phase 2 (pilot): `systemctl enable --now pascal-inferd` (idle 300 s),
promoted Qwen2.5-Coder-1.5B, clean non-stream + streaming probes,
**full rollback drill with the official scripts** (route back to
llama-swap answered 200, systemd stopped by the script), clean re-promotion.

Same session continued — Tier 1 + Tier 2 promoted (11 models now on
pascal, each probed HTTP 200 `408` stop via LiteLLM):
Qwen2.5-Coder-1.5B, Qwen3.5-4B, Qwen2.5-Coder-7B, DeepSeek-R1-7B,
Ornith-1.5, Qwen3-VL-4B, Qwen3.6-35B-A3B, Qwen3-Coder-30B, Qwen4-35B-A3B,
DeepSeek-V4-Pro-Qwen3.5, Qwen3-VL-30B-A3B. Tier 3 (Gemma4, GPT-OSS,
LFM2.5, LFM3, Spark) and 6 non-registry models stayed on llama-swap,
**awaiting explicit per-model owner decisions** (§7.4–7.5 unanswered
besides the soak waiver). Accepted consequence: requests to llama-swap
models while pascal is resident may fail until idle-unload (≤300 s
since the last pascal request) runs.

- Follow-up (next session, owner-approved): Inkling entries deleted
  from the LiteLLM catalog (20 models); Spark-X2.6 + LFM3 promoted
  (13 models on pascal — Tier 3 remaining: Gemma4/GPT-OSS/LFM2.5);
  sampling audit: 1.5B gained `reasoning_budget=128` (previously missing
  vs preset), Gemma4 aligned (temp 1.0/top_p 0.95/rb128) for future
  promotion; Qwen3.6/Qwen4 proxy presets (strata/atomic) not auditable
  from llama-swap config. Mode A evaluated and **enabled**: 1.5B detected
  as sidecar (reserve 2176 MiB), preload 3.1 s, alternating probes
  1.4 s/0.3 s without reload, total VRAM 7501 MiB —
  `PASCAL_SIDECAR_PRELOAD=1` kept.

- Completion (following session): remaining Tier 3 promoted with
  owner approval — Gemma-4-26B-A4B, gpt-oss-20b, LFM2.5-24B
  (Gemma rollback map to lowercase `gemma-4-26B-A4B` fixed first).
  **16/16 registry models now on pascal**; LiteLLM catalogue
  20 models (16 pascal + 4 llama-swap: LFM3-Omni-2B, Qwen3-VL-4B-Thinking,
  Qwen3.8-27B, Ternary-Bonsai-27B). Tier 3 speed caveats stand
  (Gemma4 slow decode + `<turn|>` tail artifact on probe answers;
  GPT-OSS/LFM2.5 slow long prefill) and were accepted by the owner.

- QA follow-up (RESULTS 89–90): two further registry additions
  promoted (Qwen3-VL-4B-Thinking, LFM3-Omni-2B — Omni excluded from
  forced thinking so it answers directly), repetition penalty +
  render/split/think-guard fixes, ctx raised to 16384 for most models,
  and the streaming UTF-8 detokenizer fix. Catalogue now
  20 = 18 pascal + 2 llama-swap (Qwen3.8-27B, Ternary-Bonsai-27B).

- Mode A co-resident internal pascal (dense sidecar + MoE) sebagai
  fitur produksi — server sudah mendukungnya; evaluasinya adalah
  pekerjaan terpisah setelah Fase 2, bukan prasyarat.
- Mullama sebagai daemon subset (`docs/11`) — posisi komplementernya
  tidak berubah oleh rencana ini.
- Model >10 GB (Qwen3.8-27B, Ternary) — tetap notch di luar jangkauan
  VRAM penuh; nasibnya keputusan §7.5.

- Full replacement executed 2026-12-29 (owner directive): the ai-angodia
  portal now talks to pascal-inferd directly
  (`UPSTREAM_DIRECT_URL=http://192.168.0.111:18100/v1`, 18-model
  catalogue, alias map in `.env.local`). CT 102 prerequisites were
  completed the same day: bind `0.0.0.0:18100` and rotation of the API
  key from the dummy `sk-local` to a random 64-hex secret (also PATCHed
  into the 18 LiteLLM routes during transition). The gateway cutover
  rollback drill exposed and fixed an `.env.local` permission bug in
  `scripts/cutover-pascal.sh` (rollback restored mode 0600 → service
  EACCES; fixed by normalizing to 0640 `root:chatportal` after every
  env write/restore, gateway commit `64709b8`). After end-to-end portal
  verification (login, streaming chats saved for Qwen3.6 / 1.5B / LFM3),
  the legacy containers were stopped (not removed): `litellm`,
  `open-webui`, `llama-swap` — one `docker start` each rolls back.
  Portal admin Keys/Usage pages that bridge the LiteLLM management API
  now error by design until the docs/09 §2 parity items are built.
  Qwen3.8-27B and Ternary-Bonsai-27B are retired from the catalogue
  (unsupported IQ1S kernel / TQ2_0 parser type).

- Admin parity for the public paid gateway (2026-12-29, RESULTS 93):
  per-key caps are now editable after creation (PATCH + "Atur limit"
  dialog; enforcement verified live — second rapid `/v1` call at
  rpmLimit=1 returns 429), and admins can add/edit/delete manual
  catalog models in the portal UI (`/admin/models`), with upstream
  sync preserving `source='manual'` rows. Payment/top-up rails remain
  out of scope: `maxBudget`/spend accounting is internal metering.
