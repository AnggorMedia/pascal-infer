# 09 — Decode, 32-token KV paging, and tok/s baseline (T3.3 + T3.4)

This document records what the `pascal-models` decode path actually runs,
its correctness bounds, and the baseline numbers measured on the host.

## 1. KV cache fix: from one slot to per-layer

`crates/pascal-models/src/dense.rs` (T3.1) wrote KV with

```rust
let dst = (head * kv.kv_cap + start + t) * hd;
```

without a layer component, while `KvCache::new` allocated only
`n_kv_heads * kv_cap * head_dim`. As a result every layer overwrote the
same slot, and `forward()` was only correct when called **once** for the
whole prefix (`start == 0`). Incremental decode (1 token per step,
`start = past`) would read KV belonging to other layers and produce text
diverging from the greedy reference.

Fix (approved as part of T3.3):

1. `KvCache::new`: `n = cfg.n_layers * cfg.n_kv_heads * kv_cap * cfg.head_dim`.
2. Write offset: `dst = ((l * cfg.n_kv_heads + head) * kv.kv_cap + start + t) * hd`.
3. Attention reads the layer slice: `&kv.k[layer_base..]` with
   `layer_base = l * cfg.n_kv_heads * kv.kv_cap * hd`.

Memory cost: 1.5B (28 layers, 2 KV heads, head_dim 128) at 256 positions =
28 × 2 × 256 × 128 × 4 B × 2 (K and V) ≈ **15 MiB**; 7B (28 layers,
4 KV heads, head_dim 128) ≈ **29 MiB** at 256 positions. No API change.

## 2. `kv_page.rs` — 32-token paged KV arena

```
PAGE_TOKENS = 32
```

One physical page holds `PAGE_TOKENS` positions for **all** layers and
**all** KV heads:

```
k[page][layer][row][kv_dim]
```

This layout keeps `(layer, page)` addresses as one contiguous block, so
they can later map directly onto `pascal_mem::VmmArena`
(`ArenaRole::Kv`) as one `map_chunk` per page — without changing index
arithmetic on the compute path.

Each session has a logical → physical *page table* (`SesiKv::pages`).
Pages are allocated *lazily* when the first token of a page is written,
so short sessions don't consume full pages. `close_session` returns
pages to the free list; `stats().halaman_terpakai` counts actually-used
pages.

`Penyimpanan::Vram` is deliberately **rejected** with a clear message:
`pascal-models` does not yet depend on `pascal-mem`, so mapping a VRAM
arena from this crate would be deceptive. The GPU path (another worker)
will use `Penyimpanan::Vram` once `pascal-mem` is a dependency.

## 3. `decode.rs` — decode loop

`Decoder::generate(sesi, prompt, maks_token, suhu, seed)`:

1. prefill: one `forward(prompt, slot, 0, false)`;
2. for each next token: `sample` (`argmax` when `suhu == 0.0`,
   deterministic cumulative xorshift64* sampling when `suhu > 0`) then
   `forward(&[token_baru], slot, past, false)` — **incremental**, one token
   per step, reading KV for all layers from the slot;
3. every computed position is recorded into `PagedKv` (all layers).

The session must be empty (`past_len == 0`) because `SesiKv` stores only
the page table, not token history. A continued-decode request on a
non-empty session is rejected with a clear message instead of silently
producing inconsistent KV.

### Honest limitations

- `PagedKv` is currently a **shadow** of KV: the compute source remains
  the `KvCache` slot (contiguous f32). The paging arena provides
  per-`(layer, page)` addresses the GPU path will use; it is not a
  replacement compute slot on the CPU path.
- Decode cost is high because `forward` **re-dequantizes every tensor on
  every call**. This is the main source of 0.2 tok/s on 7B, not attention.

## 4. Measured baseline (CPU f32, `--release`)

Run `bench/bench_tps.sh` (3 repetitions, median). Full numbers are in
`bench/RESULTS.md` section "Phase 3 — Decode, KV paging, and tok/s" and
`bench/tps.json`.

In brief: prefill reaches tens of tok/s for 1.5B and single-digit tok/s
for 7B; decode **0.2–1 tok/s**. This is a pure-CPU baseline. The ≥20 tok/s
target is not a target of this path: the GPU path (dp4a/Q8_0 kernels) +
MoE is its prerequisite.

## 5. Reproduction

```bash
# 1) pure paging test (fast)
cargo test -p pascal-models --test decode_kv

# 2) 128-token determinism DoD (needs a 1.5B GGUF, ~a dozen CPU minutes)
cargo test -p pascal-models --release --test decode_kv -- --ignored --nocapture

# 3) tok/s bench
bench/bench_tps.sh                     # 1.5B + 7B, 3 repetitions
bench/bench_tps.sh --model 1.5b --tokens 32 --ulang 3
```
