# 04 — AI Gateway API Specification, Quantum Scheduler, & PVE/CT Operations

This document specifies how **`pascal-inferd`** serves multi-user &
multi-session traffic from **Corvus Gateway**, **LiteLLM (`:4000`)**,
**Open WebUI (`:3000`)**, and **Coding Agents**, plus how to tune the
Proxmox (PVE) host and container.

---

## 1. HTTP API Contract (OpenAI-Compatible + Gateway Extensions)

The `pascal-inferd` server is built on `axum` + `tokio` (Rust), listening
on `0.0.0.0:8080` (inside the container network) or `127.0.0.1:18100`
(staging tests on the host).

### 1.1 Standard OpenAI Endpoints (must be 100% LiteLLM & coding-agent compatible)

| Method & Path | Function & required compatibility details |
|---|---|
| `GET /v1/models` | Returns every model registered in `config/models.d/*.toml` (resident in VRAM, sidecar-ready, or warm-hibernated), with the extension field `x_pascal_residency: "resident_primary" \| "resident_sidecar" \| "warm_ram" \| "cold_disk"`. |
| `POST /v1/chat/completions` | Supports: `stream: true/false` (SSE `data: {...}\n\n` + `data: [DONE]\n\n`), `tools` & `tool_choice` (parsing Qwen3/Qwen4/DeepSeek XML/JSON tool calls into the standard OpenAI `tool_calls` array + `finish_reason: "tool_calls"`), `response_format` (`json_object` / grammar), `stream_options.include_usage: true`, and **`reasoning_effort: "none" \| "low" \| "medium" \| "high"`** plus `thinking_budget_tokens`! |
| `POST /v1/completions` | Supports raw prompt completion and **FIM (Fill-In-The-Middle)** (`<|fim_prefix|>...<|fim_suffix|>...<|fim_middle|>`) with ultra-low latency on sidecar models `Qwen2.5-Coder-1.5B` or `Qwen2.5-Coder-7B`. |
| `POST /v1/tokenize` & `/v1/detokenize` | Accurate token-count utilities for coding-agent context-window management. |

#### Special handling for thinking models (`Qwen4`, `Qwen3.6`, `Inkling`, `DeepSeek-R1`)
Based on production findings (tokens often exhausted inside the
`<think>` phase at small `max_tokens`):
1. If the client sends `reasoning_effort: "none"`, `pascal-tok` automatically
   injects a closing block `<think>\n\n</think>\n` at template prefill so the
   model answers directly (`reasoning_content = null`) — crucial for fast
   agent/router calls!
2. If `reasoning_effort` is `"low"` / `"medium"`, the engine caps tokens
   inside `<think>...</think>` to a budget (`128` / `512` tokens), then forces
   a clean `</think>\n` close so the final answer is never truncated
   mid-thought.
3. During the `<think>` phase, tokens are emitted to the
   `delta.reasoning_content` field (fully LiteLLM & Open WebUI compatible),
   and switch to `delta.content` after `</think>`.

### 1.2 Multi-session headers & hints for gateways / coding agents
For lightning-fast multi-turn session matching, `pascal-inferd` recognizes
two session-tracking modes simultaneously:
1. **Automatic (zero-config via prefix radix tree):** even if the client /
   LiteLLM sends no session ID at all, a per-32-token hash over the
   `messages` array automatically finds the matching KV pages + DeltaNet
   snapshot in Tier 0/1/2/3!
2. **Explicit (optional via `X-Session-Id` header or `user` field):** if the
   gateway / LiteLLM forwards `X-Session-Id` or `user`, the scheduler grants
   slot affinity and holds that session longer in Tier 1 pinned RAM.

### 1.3 Management & observability endpoints

| Method & Path | Function |
|---|---|
| `GET /health` | `200 OK` JSON (`status`, `active_primary_model`, `active_sidecar_model`, `vram_slabs_used`, `active_slots`, `parked_sessions`). Compatible with llama-swap's `checkEndpoint: /health`. |
| `GET /metrics` | **Prometheus** text format for direct scraping by the `prometheus` container (`:9090`) & display in `grafana` (`:3001`)! |
| `POST /v1/vram` | `{"reserve_mib": N}` or `{"unload": true}` — instantly frees VRAM slabs (`cudaFree`) to coexist politely with llama-swap. |
| `GET /v1/sessions` & `DELETE /v1/sessions/{id}` | Inspect session counts in Tier 0 / Tier 1 / Tier 2 / Tier 3, actual LZ4 compression ratio, and manual cleanup. |

#### Required Prometheus metrics (`/metrics`)
- `pascal_decode_tokens_per_second{model="..."}` & `pascal_prefill_tokens_per_second{model="..."}`
- `pascal_vram_slabs_allocated{role="core|expert_cache|paged_kv|sidecar|scratch|free"}`
- `pascal_moe_expert_cache_hit_ratio{model="..."}` & `pascal_moe_cpu_tail_share{model="..."}`
- `pascal_sessions_count{tier="vram|pinned_ram|lz4_ram|nvme"}`
- `pascal_tier_transfer_bytes_total{direction="vram_to_ram|ram_to_vram|ram_to_lz4|lz4_to_nvme|nvme_to_ram"}`
- `pascal_queue_wait_seconds_bucket` & `pascal_ttft_seconds_bucket`

---

## 2. Token-Quantum Multi-Slot Continuous Batcher Design (`pascal-sched`)

The classic multi-user problem on an 8 GB GPU: if one coding agent sends a
**16,000-token** prompt and asks for **2,000 tokens** of code, a chat user
asking only *"What is the capital of Japan?"* must not wait 90 seconds!

`pascal-sched` solves this with **3 scheduling rules**:

### Rule 1 — Interleaved Chunked Prefill (`prefill_chunk_tokens = 256`)
- A long `16,000-token` prompt (after prefix-cache hits are subtracted) is
  split into `256-token` chunks (~70–130 ms per chunk on a P4000).
- After each **prefill chunk**, if an active decode slot is ready to produce
  a token, the scheduler interleaves **1–2 decode steps** (`~25–45 ms` per
  step) before continuing to the next prefill chunk.
- **Result:** the streaming SSE flow of an active user stays smooth
  (~15–25 tok/s) with zero freezes, even while a coding agent arrives
  carrying a large context!

### Rule 2 — Architecture-Based Active Decode Cap (`max_active_decode`)
Why must an MoE not run 16 decode slots simultaneously in one kernel step
on a P4000?
- On a **Dense (`4B–7B`)** model, 4–6 users in one step read the exact same
  weight matrix.
- On an **MoE (`35B-A3B`, e.g. 256 experts total, top-8/token)**:
  - 1 user touches `8` unique experts per layer.
  - 2 users touch `~13–15` unique experts per layer (**still in the sweet
    spot: 80%+ cache hit & ~1.4–1.6× total throughput**!).
  - 12 simultaneous users touch `~70+` unique experts per layer → cache
    hit collapses and the PCIe bus floods!
- Therefore `pascal-sched` caps **simultaneously active decode slots in
  one micro-cycle (`max_active_decode`)**:
  - **MoE 30B–35B:** `max_active_decode = 2` (optionally `3` on
    `Qwen3-Coder-30B` / `LFM2.5-24B`).
  - **Dense sidecar `<= 3B`:** `max_active_decode = 4`.
  - **Dense `4B–7B` (Mode B):** `max_active_decode = 4`; **Dense `9B`:**
    `max_active_decode = 2`.

### Rule 3 — Fair Token-Quantum Time-Slicing (`decode_quantum = 48 tokens`)
When **8 users are active** on `Qwen4-35B` while `max_active_decode = 2`:
1. Slot 0 and Slot 1 decode together for `48 tokens` (~1.3–1.8 seconds).
2. If Sessions C and D wait in Tier 1 (pinned RAM):
   - The Slot-0 session that just produced 48 tokens is **temporarily
     paused** (its KV pages are copied asynchronously to Tier 1 pinned
     RAM in `~8–15 ms`),
   - Session C's KV pages are copied from Tier 1 into a VRAM slab
     (`~8–15 ms`) and immediately produce the next `48 tokens`!
   - *Smart exception (tail finish):* if a session is nearly done (e.g.
     remaining `max_tokens <= 24` or a short chat), don't preempt it mid-flight.
3. **User experience:** all 8 users see text flowing fairly and responsively
   (a short 40-token chat finishes in `< 2 seconds` without ever being
   blocked by a 2,000-token coding-agent task!).

---

## 3. Integration strategy with the production stack (`LiteLLM`, `llama-swap`, `Corvus`)

Two seamless integration stages with zero downtime:

### Stage 1 — Co-existence under `llama-swap` (zero risk, instant rollback)
`pascal-infer` runs as a `pascal-infer` container on the host's Docker
`ai-net` network, registered in the router config using the `proxy` +
`POST /v1/vram` pattern (or `cmd: docker start --attach pascal-infer`), so
models not yet ported (e.g. certain VL vision `mmproj`) keep falling back
to the old `llama-server` while all main Chat & Coding models are served
by `pascal-infer`!

### Stage 2 — Direct multi-model upstream for `LiteLLM` (`:4000`) & `Corvus Gateway`
Once the whole main model family is validated on `pascal-infer`:
- `LiteLLM` routes the main MoE group (`Qwen4-35B-A3B`, `Qwen3.6-35B-A3B`,
  `Qwen3-Coder-30B`, `LFM2.5-24B`) **AND** dense models
  (`Qwen2.5-Coder-1.5B`, `LFM3`, `Qwen2.5-Coder-7B`, `Qwen3.5-4B`) directly
  to **`http://pascal-infer:8080/v1`**.
- When `LiteLLM` sends a `Qwen2.5-Coder-1.5B` (FIM) request between
  `Qwen4-35B-A3B` (Chat/Agent) requests, the router no longer kills the
  engine! `pascal-infer` automatically activates **Mode A (Co-Resident
  Sidecar)** in `< 0.5 seconds` and runs both concurrently!

---

## 4. System configuration & tuning: PVE host vs container

Per `TUNING-SETUP-2026-12-19.md` findings, the container is an
**unprivileged LXC**, so configuration duties must be split sharply
between the **PVE host** and the **container**:

### 4.1 Already active in the container (verified)
- `lxc.prlimit.memlock: unlimited` is written in the LXC config →
  `ulimit -l` = `unlimited` in the container and in Docker containers
  with `--ulimit memlock=-1:-1`.
- GPU Persistence Mode (`Persistence-M: On`) & Power Limit `105W` are
  active on the Quadro P4000.

### 4.2 Optional tuning recommended on the **PVE host** (`deploy/pve-host-tuning.sh`)
This script is **not** run from inside the container, but by an admin on
the **PVE host root** to maximize CPU-tail and host Zram performance:
1. **Raise the container's core allocation from 4 to 6 cores (the host CPU
   has 6 physical cores):**
   ```bash
   # Run on the PVE host (no container reboot needed!):
   pct set 102 -cores 6
   ```
   *Impact:* +50% AVX2 compute for the *MoE cold-expert tail* and parallel
   LZ4 compression!
2. **Zram & VM sysctl optimization on the PVE host:**
   - Ensure `/dev/zram0` uses `lz4` or `zstd` (currently `7.7 GiB` prio
     `100` active above LVM swap `8 GiB` prio `-1`).
   - Set `sysctl -w vm.swappiness=15` (so the host kernel doesn't swap out
     engine anonymous pages prematurely while 30 GiB physical RAM still
     suffices, yet still prefers `zram0` prio 100 before touching NVMe
     `pve-swap`).
   - Set `sysctl -w vm.page-cluster=0` (important for Zram: read one
     `4 KiB` page per fault without wasteful 8-page readahead in
     compressed RAM).
   - Create a small systemd service on the PVE host
     (`nvidia-p4000-pl.service`) so `nvidia-smi -pm 1 && nvidia-smi -pl 105`
     persists across host PVE reboots.
