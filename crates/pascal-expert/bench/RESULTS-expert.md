# RESULTS — pascal-expert

## Phase 4 — ExpertStore tiering (T4.2)

Measured on the reference host (Proxmox), `rustc 1.83.0`, `release`
profile (lto = thin, codegen-units = 1, opt-level = 3), GPU **not** used
(`KonfigurasiStore::gpu = false`, Tier 0 = `tidak_ada` / none).

Command:

```bash
cargo run -p pascal-expert --release --bin uji_tiering
```

Simulation configuration: N = 10,000 accesses per pattern, seed =
`0x5EED2026`, expert size = 2 MiB (one granule), Tier 1 (RAM) = 8 MiB,
Tier 2 (zram) = 16 MiB, Tier 3 (`.pskv`) = 768 MiB, `detik_half` = 60 s.
The first 10% of accesses are a warmup phase.

### Hit rate per pattern

| Pattern | hit_vram | hit_ram | hit_zram | hit_nvme | miss | hit_rate | expert_miss | evict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chat (Zipf s=1.1, 64 experts) | 0 | 4119 | 5817 | 64 | 0 | 99.36 % | **0.64 %** | 5877 |
| coding agent (Zipf s=0.25, 256 experts) | 0 | 289 | 9455 | 256 | 0 | 97.44 % | **2.56 %** | 9707 |

T4.2 DoD — expert miss < 15 % for chat, < 30 % for coding agent: **PASS**
(0.64 % and 2.56 %). Note: `expert_miss = (hit_nvme + miss) / total`, i.e.
accesses that must touch `.pskv` on NVMe. Pure `miss` is 0 because every
expert is registered (Tier 3 is the permanent backing store).

### Latency per tier (µs)

| Pattern | tier | n | p50 | p95 |
| --- | --- | --- | --- | --- |
| chat | `ram` | 4119 | 0 | 0 |
| chat | `zram` | 5817 | 1575 | 1891 |
| chat | `nvme` | 64 | 4421 | 43108 |
| coding agent | `ram` | 289 | 0 | 0 |
| coding agent | `zram` | 9455 | 1500 | 1860 |
| coding agent | `nvme` | 256 | 4649 | 5318 |

No `vram` row because Tier 0 was disabled for this measurement.

### Combined

| Pattern | total | p50 | p95 | bytes_ram | bytes_zram | bytes_nvme |
| --- | --- | --- | --- | --- | --- | --- |
| chat | 10000 | 1444 | 1839 | 8388608 | 4980 | 134217728 |
| coding agent | 10000 | 1499 | 1971 | 8388608 | 20916 | 536870912 |

`bytes_ram` saturates at 8 MiB (Tier 1 budget), `bytes_zram` is actually
stored compressed bytes, `bytes_nvme` is used `.pskv` space
(64 experts × 2 MiB = 128 MiB; 256 experts × 2 MiB = 512 MiB).

### Interpretation

1. **High hit rate does not mean everything comes from RAM.** In both
   patterns the majority of accesses are served by Tier 2 (zram):
   58 % for chat, 95 % for coding agent. Tier 1 is only 8 MiB so it
   saturates quickly; that is why Tier 2 is the main support rather
   than a supplement.
2. **The chat pattern stays cheaper even with less zram use.**
   `expert_miss` 0.64 % vs 2.56 % shows high Zipf skew really does
   shrink the working set; evictions 5877 vs 9707 confirm the coding
   agent presses the budget harder.
3. **Latency is dominated by decompression work**, not pattern
   differences: zram p50 1500–1575 µs for 2 MiB (≈1.3 GB/s effective,
   including promotion). Chat `nvme` p95 43,108 µs is a first
   `.pskv` page-fault outlier, not steady-state rate.
4. **Combined p50 1444–1499 µs** is already under the streaming budget
   in `docs/03` (41 MB/token @20 tok/s → 41 expert misses/token on NVMe):
   at ~2 ms per layered miss, 41 parallel misses stay under
   50 ms/token for the storage part. This figure excludes the
   `copy_h2d` cost to VRAM because Tier 0 was off.
5. **Tier 2 compression is measured, but not on weights.** A 256 KiB
   chunk of `ggml-vocab-qwen2.gguf` compressed **2.95×** (test
   `tests/kompresi.rs`, threshold > 1.2×). That chunk is metadata +
   tokenizer, not Q4_K blocks, so this number must not be used as an
   expert capacity ratio.
6. **Tier 0 not yet measured.** `cargo test -p pascal-mem --test vmm_arena`
   fails 2 of 5 on this host, so the VRAM path is only tested via
   `#[ignore]` tests
   (`PASCAL_EXPERT_GPU=1 cargo test -p pascal-expert -- --ignored`).
