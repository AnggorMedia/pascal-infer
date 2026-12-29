# Design/backlog: MoE chunked prefill & Qwen4 sparse indexer >2048

This document records architecture recommendations and measured blockers
for two functional items not implemented in that iteration, after dense
chunked prefill + Mode A/B + sessions/prefix cache were completed.

## 1. Chunked/batched prefill for hybrid MoE (Qwen4/Qwen3.6/Coder) — **DONE (RESULTS 45)**

Status: implemented via `GpuModel::prefill(slot, tokens, start)`
(chunks ≤4 use the batch path with repeated slots; SSM/PLE/attention
sequential per row; head skipped) and used by the server for all
backends. Bit-identical parity (max_abs logits 0) on Qwen4, Qwen3.6 and
Coder; HTTP TTFT for Qwen4 prompts of 32/64/128 tokens dropped to
1.22/1.93/3.74 s (from 2.01/3.03/6.27). The design below is kept as
reference.

### Measured baseline before implementation (Qwen4 HTTP server ctx512 slots2)
Prefill was token-by-token via `decode_step` per slot:

| Prompt length | Prefill + 1 token time (s) | Effective rate |
|---|---:|---:|
| 32 tokens | 2.01 | 15.9 tok/s |
| 64 tokens | 3.03 | 21.2 tok/s |
| 128 tokens | 6.27 | 20.4 tok/s |

For comparison, the dense engine with chunked `prefill()` (≤4):
120 tokens of Qwen2.5-1.5B took only 0.567 s (≈3× faster than
token-by-token) — an MoE-vs-dense TTFT gap of ~11× at 128 tokens.

### Why it wasn't done that way initially
Unlike dense (Qwen2), hybrid MoE layers have three per-token sequential
dependencies that can't simply be batched:
1. **SSM/DeltaNet** (`ssm_decode`): conv+recurrent state updates
   sequentially per position; the existing batch kernel is only for
   tokens from *different slots* (not consecutive positions in one slot).
2. **PLE n-gram** (qwen4exp): host `conv_hist`/`prev_plus1` state depends
   on the previous token (must loop sequentially).
3. **HC mixer** (qwen4exp) + **MoE FFN top-k**: the per-token router picks
   different experts; with a 4-token chunk, mean expert multiplicity per
   layer is only ~1.1 (of 256 experts, ktop=8), so cross-token expert
   grouping saves little matvec work; the main win is on dense
   projections (qkv/o, shared expert, router, head).

### Architecture recommendation
Add `GpuModel::prefill_chunk(slot, tokens, start, max_chunk=4)`:
- **Layer-major** over C tokens (same as dense `prefill_chunk`):
  batched rmsnorm/quantize, QKV/o projections + shared-expert/HC FFN via
  `lin_q8` with `m_rows=C` (kernel lanes), flat residual `C*h`.
- **Attention layers**: one batched `kv_quantize_at` of C tokens per K/V,
  then `attn_decode` per token with `kv_len=start+i+1` (chunk KV already
  written; tokens > i hidden by `kv_len`), or a new causal-chunk kernel
  if launch overhead matters.
- **SSM layers**: batched qkv/gate/out projections with `m_rows=C`, then
  a per-token `ssm_decode` loop (conv/rec state updated sequentially)
  and batched output quantize/projection.
- **PLE layers** (only one layer in qwen4exp): sequential per-token
  `ple_apply` loop on that layer (host state stays correct).
- **MoE FFN**: batched `router_topk` over C rows, then reuse the
  `(expert, pair)` grouping style of `ffn_grouped` (m_rows per expert =
  multiplicity within the chunk); batched shared expert + combine.
- Server: backend admission calls prefill on `prompt[..len-1]` like
  dense; the last token stays in the lockstep loop for logits/sampling.
- Test gate: chunk vs sequential token-by-token parity for Qwen4,
  Qwen3.6, and Coder (identical argmax/tokens, small max_abs logits);
  TTFT benchmarks at 32/64/128/512 tokens before/after; realistic target
  20–30% speedup (not dense's 3×) because unique expert matvecs dominate.

## 2. Qwen4 sparse attention indexer (`max_ctx > 2048`) — **BASIC IMPLEMENTATION LANDED (RESULTS 47)**

Status: initial implementation active (block top-k via indexer + sparse
attention kernel; dense ≤2051 bit-identical). Remaining: parity/quality
tests vs the atomic-engine reference and long-context prefill
optimization (currently token-by-token).

### Qwen4-35B-A3B GGUF metadata (shard 1)
- `general.architecture = qwen4exp`, block_count = 41.
- `attention.indexer.head_count = 4`, `key_length = 128`,
  `top_k = 2048`; `rope.dimension_count = 64`,
  `rope.dimension_sections = [...]`, `rope.freq_base = 10000000`.
- **44 indexer tensors** (11 QSA attention layers × 4):
  `blk.{3,7,11,...}.indexer.q_proj.weight` [2048, 512] BF16,
  `k_proj` [2048, 128] BF16, `q_norm`/`k_norm` [128] F32.
  Total indexer weights ±29 MB (small; not a VRAM blocker).
- At the time, the engine rejected `max_ctx > top_k` with:
  `qwen4 sparse attention: max_ctx {max_ctx} > indexer.top_k {topk} not supported (exact dense up to top_k)`
  so the server returned 400 for ctx > 2048.

### Why it wasn't done initially
QSA is full sparse attention, not merely trimmed dense KV:
1. Projected K vectors (`k_proj` + RoPE + `k_norm`) must be stored into a
   per-block pool (per-layer compression ratios), then `q_proj`
   (4 heads × 128) scored against the block pool with top-k selection
   (top_k=2048) per query.
2. The current dense attention kernel (`attn_decode`) only reads
   contiguous KV 0..kv_len; it needs a sparse/block-union attention
   kernel gathering selected K/V (or a block-union mask).
3. A complete reference exists in `atomic-engine` (`qwen4.cpp`
   `idx_store_pool`, `qsa_score/topk/attend`,
   `layer_uses_basinkv_qsa`; `qwen4_qsa_select.cu` ~1.6k lines,
   4-head scorer + top-k; `prefill_q8_gemm_test.cu` QSA-union test).
   Porting needs new FFI/kernels (store pool, score, top-k, sparse
   attention) + parity tests vs the reference; estimated multi-day work.

### Staged implementation plan
1. Load the 44 indexer tensors per QSA layer to VRAM (BF16→F32 or BF16
   kernel) + partial RoPE per `rope.dimension_count/sections`.
2. `idx_store_pool` kernel (k projection, normalization, store per
   block) and `qsa_score`/top-k (blocking/top_k=2048) with per-slot
   scratch.
3. Sparse attention kernel (gather top-k or block-union) reading paged
   Q8_0 KV; integrate into `decode_step` for positions > top_k.
4. Gates: logits/token parity vs the dense implementation for ≤2048
   (must not change), staged parity vs the atomic-engine reference for
   2050–4096 contexts, long-prompt generation quality tests, measure
   VRAM (estimated index pool per slot:
   `(ctx/idx_block)*128*4` × 11 layers, a few MB) and decode speed.
5. Until complete, keep the 2048 limit (clean 400 error) so no wrong
   output is ever produced.
