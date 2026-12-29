# Deploying `pascal-inferd` (T8.3)

systemd unit for the OpenAI-compatible `pascal-inferd` server on the
staging port **127.0.0.1:18100**. This document is the only official
installation path; never commit `.env`/`models.json` files containing
real values.

## Prerequisites

- CUDA kernels already built with CUDA 12.4 for `sm_61`
  (`cmake --build kernels/build`) and a release binary at
  `target/release/pascal-inferd`. Without the binary the unit fails to
  start with a clear journal message — build first, it is not a unit problem.
- `LD_LIBRARY_PATH` **must** include `/usr/lib/x86_64-linux-gnu` and
  **must not** include the old stub at
  `/usr/lib/x86_64-linux-gnu/nvidia/current` (Trap #1 in `AGENTS.md`:
  Debian 550 stub vs host driver 580). The unit already sets this;
  don't override it from your shell.
- Free GPU: the server loads the default model into VRAM (7408 MiB fence).
  Before starting, make sure `nvidia-smi` shows ~0 MiB or politely unload
  idle incumbent models: `curl -X POST http://127.0.0.1:8080/api/models/unload`.

## Installation

```bash
cd /opt/ai-stack/pascal-infer
cp ops/env.example ops/pascal-inferd.env      # then fill in PASCAL_INFERD_API_KEY
cp ops/models.example.json ops/models.json    # adjust paths/ctx/slots
install -m 644 ops/systemd/pascal-inferd.service /etc/systemd/system/
systemctl daemon-reload

# Brief trial start (recommended before permanent enable):
systemctl start pascal-inferd
curl -s http://127.0.0.1:18100/healthz
systemctl stop pascal-inferd   # VRAM must return to ~0 MiB

# Enable permanently ONLY when actually taking over the GPU from the incumbent:
systemctl enable --now pascal-inferd
```

## Operations

| Command | Function |
|---|---|
| `systemctl status pascal-inferd` | Status + main PID |
| `journalctl -u pascal-inferd -f` | Server log (including anti-thrash rejection reasons) |
| `curl -s http://127.0.0.1:18100/healthz` | Health + number of loaded models |
| `curl -s http://127.0.0.1:18100/metrics` | Prometheus metrics (tps, queue, KV, VRAM, expert hit-rate) |
| `systemctl restart pascal-inferd` | Manual restart (models reload; legacy sessions lost) |
| `POST /admin/unload {"model":"<id>"}` | Free one model's VRAM without stopping the server |

Automatic restart (`Restart=always`) covers process crashes — proven in
chaos tests (kill -9 → recovery). In-flight requests are lost on restart;
finished persistent `session_id` sessions live on disk
(`PASCAL_SESSIONS_DIR`) and can resume once the server is back.

## Rollback

```bash
systemctl disable --now pascal-inferd   # stop + don't start at boot
# The incumbent router auto-loads its model on the next production request.
```

## Environment variables (in `ops/pascal-inferd.env`)

| Name | Default | Function |
|---|---|---|
| `PASCAL_INFERD_API_KEY` | empty (no auth) | Bearer key for all endpoints except `/healthz` and `/metrics` |
| `PASCAL_INFERD_MAX_INFLIGHT` | 4× max slots (min 8) | Cap on admitted concurrent requests; excess gets 429 |
| `PASCAL_MIN_DWELL_MS` | 2500 | Minimum gap between model switches (anti-thrash, T7.3) |
| `PASCAL_SESSIONS_DIR` | `./pascal-sessions` (relative to WorkingDirectory) | Directory for persistent `session_id` files (`<id>.json` + `<id>.pskp`) |
| `PASCAL_ENABLE_CPU_TAIL` | empty (CPU tail off in server) | Set `1` to allow the non-cached expert CPU-tail path (default off so greedy output is deterministic/cache-independent) |
| `PASCAL_PREFIX_CACHE_MB` | 256 | Host-RAM budget for the automatic KV prefix cache (LRU); `0` disables |
| `PASCAL_PREFIX_CACHE_MIN_TOKENS` | 8 | Minimum prompt prefix length for a snapshot to be stored/matched |
| `PASCAL_SIDECAR_PRELOAD` | ON (empty) | Mode A: preload 1 dense sidecar at startup so the first request is <1 s; `0` = cold attach |

## Persistent sessions (`session_id`)

`POST /v1/chat/completions` and `POST /v1/completions` accept an optional
extra field `session_id` (1–128 chars `A-Z a-z 0-9 _ -`).

- Clients still send the full history (`messages` ChatML or token-array
  `prompt`). When the new prompt tokens start with tokens the stored
  session already processed, the server restores KV/SSM/PLE state and
  processes only the delta (continued position), so greedy output is
  identical to a session-less request. On mismatch the session starts
  fresh and overwrites the session file.
- Sessions survive server restarts as long as `PASCAL_SESSIONS_DIR` is the same.
- Two concurrent requests with the same `session_id`: the second is
  rejected `409` + `Retry-After: 1`. Invalid `session_id` → `400`.
- Corrupt/truncated files automatically fall back to a fresh session (not fatal).
- The PSKP2 blob stores used KV pages (ceil(token/32) pages per attention
  layer) + full SSM/PLE state; for Qwen4 ctx512 ±66 MB per session
  (dominated by repeated SSM state), growing with ctx/context length.
  Provide disk space and consider pruning old files. Streaming requests
  (`stream: true`) are supported; if the client disconnects mid-generation,
  session state is not updated.

## Automatic prefix cache (without `session_id`)

The server stores KV snapshots of normally-finished requests in a
budgeted host-RAM cache (`PASCAL_PREFIX_CACHE_MB`, default 256 MB, LRU).
A following request whose prompt starts with a stored snapshot (e.g.
multi-turn chat resending history, or a shared system prompt)
automatically restores KV and processes only the delta; greedy output is
identical to a fresh request. The cache is not used for requests carrying
`session_id` (disk-persistent session path) and adds no VRAM.
Metrics: `pascal_prefix_cache_entries`, `pascal_prefix_cache_bytes`,
`pascal_prefix_cache_hits_total`, `pascal_prefix_cache_misses_total`,
`pascal_prefix_cache_stores_total` (also `prefix_cache_*` fields in
`/v1/stats`). Note: large blobs (±66 MB Qwen4) mean the 256 MB budget
holds ~3 snapshots; tune to your RAM and needs.

## `response_format` (json_object & json_schema)

`response_format: {"type":"json_object"}` injects a JSON-only instruction
and extracts the first valid JSON. `{"type":"json_schema","json_schema":
{"name":"...","schema":{...}}}` also injects the (compact) schema into
the prompt and **enforces** the output: non-streaming responses are
validated against the JSON Schema subset (type/required/properties/
additionalProperties/items/enum/minimum/maximum/minLength/maxLength/
minItems/maxItems); violations produce a structured error response
containing `schema_violations` (not malformed JSON).

## `POST /v1/vram` (T4.5)

`{"action": "grow"|"release", "model": "<id>", "wait_idle": true}` —
resize a MoE model's expert-cache pool inside the 7,408 MiB fence:
`release` shrinks the pool to the sidecar reserve (e.g. 1920 MiB; safe
during active generation when the target already matches), `grow`
restores the pool to the full fence (automatically deferred until the
engine is idle when `wait_idle`). The response contains the new
`expert_pool_bytes`. Dense model → 400; not loaded → 404;
unknown action → 400.

## Mode A dense sidecar (co-resident with an MoE)

The server auto-detects `qwen2`-arch dense models in the registry
(`Qwen2.5-Coder-1.5B`, `DeepSeek-R1-7B`, etc.). Small dense models with
estimated VRAM <= 2400 MiB (e.g. `qwen25-1.5b`) are treated as **Mode A
sidecars**: when loaded, the server does not unload the companion MoE
model; instead it reserves VRAM headroom (`PASCAL_VRAM_RESERVE_MB`
auto-derived from the registry; e.g. 1920 MiB for 1.5B Q8_0) from the
7,408 MiB fence — the MoE expert pool is auto-trimmed at load so the
process total stays <= 7,408 MiB (measured peak ~7,315 MiB in the
Qwen4 + Qwen2.5-1.5B test). MoE streaming requests keep running while
the sidecar answers.

Dense prefill uses chunked/batched execution (`prefill`, ≤4 tokens per
chunk with `m_rows>1` matmul) so long prompts are faster; results are
bit-identical to token-by-token for 1.5B. v1 limitations: dense engine
1 active slot (requests serialize), no `session_id` support (clean 400)
or prefix cache yet, and large dense models (>2400 MiB, e.g. 7B) keep
the regular switch/unload path (basic Mode B). The MoE expert pool is
automatically restored (regrow) after the dense sidecar is unloaded
(deferred until the MoE is idle if streaming; cache entries are reset)
and shrunk back before the sidecar reloads (needs an idle MoE at reload
if the pool already regrew).

## Operational safety notes

- The unit is deliberately **not** permanently enabled before an approved
  cutover: auto-start at boot would seize the GPU from the incumbent.
- Bind only `127.0.0.1:18100` (staging). Cutover behind LiteLLM is a
  separate decision (T8.5) requiring explicit owner approval after all
  gates pass.
- `.pskp` session files and the `models.json` registry live in `ops/`;
  never put real keys in the repo.
