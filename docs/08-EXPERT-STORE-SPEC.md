# 08 — ExpertStore Specification (VRAM / RAM / zram / NVMe tiering)

Status: **complete** — crate `pascal-expert` (T4.2).
Related: `docs/03-MEMORY-TIERING-AND-KV-SPEC.md` (tiers 0–3, bandwidth),
`docs/06-IMPLEMENTATION-WORKPLAN.md` row T4.2 (hit-rate DoD).

This crate stores MoE expert slices (one `ExpertId { layer, expert }` = one
3D-tensor slice, per workplan row 155: one `pread` per expert per layer)
and moves them between tiers per the promotion/eviction policy.

---

## 1. Tiers and roles

| Tier | Enum `Lokasi` | Medium | Default budget | Reference bandwidth |
| --- | --- | --- | --- | --- |
| 0 | `Vram` | `VmmArena` role `ArenaRole::Expert` | `VRAM_BUDGET_BYTES` = 7,424 MiB | 200–243 GB/s |
| 1 | `PinnedRam` | host `mlock` buffer (first-fit arena) | 14 GiB of 24 GiB container RAM | 35 GB/s AVX2 |
| 2 | `Zram` | compressed buffer in RAM | 7,700 MiB (logical) | 3.2–4.5 GB/s |
| 3 | `Nvme` | `.pskv` mmap files in `nvme-cache/` | 32 GiB quota | 828 MB/s (O_DIRECT bs=8M) |

Structural rules:

- **Tier 0** is allocated per 2 MiB chunk from `VmmArena` (`pascal-mem`).
  When `KonfigurasiStore::gpu == false` or `VmmArena::new` fails
  (`MemError::NoVmm`, no `/dev/nvidia*`), the store falls back to a fake
  host arena — `cargo test` runs without a GPU. `mode_vram()` reports
  `"tidak_ada" | "tiruan" | "nyata"` (none | fake | real).
- **Tier 1** uses `Arena::host(bytes, kunci = true)`; a failed `mlock` is
  not fatal (`ram_terkunci()` reports `false`).
- **Tier 2** stores one compressed `Vec<u8>` per expert, not mmap: its
  content genuinely is compressed physical RAM. See §5 for codec honesty.
- **Tier 3 is permanent backing, not a cache.** `.pskv` files are never
  evicted; all eviction in tiers 0–2 only discards the copies above them.
  A registered expert can therefore always be fetched back (test
  `expert_tetap_terbaca_setelah_dievict`).

## 2. `.pskv` file format

All fields little-endian. Header size is exactly one page
(`UKURAN_HEADER = 4096`).

```
offset  size    content
0       4       magic "PSKV" (0x56_4B_53_50)
4       4       version (VERSI = 1)
8       4       entry count (u32)
12      4       entry size = 32
16      8       entry table offset (4096)
24      8       data alignment (2 MiB = 2_097_152)
32      4       crc32 of header bytes [0..32)
36      4060    reserved (zero)
4096    32×N    entry table
2 MiB   ...     expert data, each expert starts at a 2 MiB multiple
```

32-byte entry (`EntriPskv`):

| offset | type | field | notes |
| --- | --- | --- | --- |
| 0 | u16 | `layer` | `ExpertId.layer` |
| 2 | u16 | `expert` | `ExpertId.expert` |
| 4 | u64 | `ukuran` | expert data bytes |
| 12 | u64 | `offset` | absolute in file, 2 MiB multiple |
| 20 | u32 | `crc32` | CRC-32 (poly 0xEDB88320) over expert data |
| 24 | 8 | — | reserved |

The 2 MiB data alignment is chosen so that (a) every expert occupies a
full `VmmArena` granule, hence per-expert `pread`/`copy_h2d` never cuts a
granule, and (b) MAP_SHARED `mmap` can be used without page
*read-modify-write*. Consequence: **expert size must be a 2 MiB multiple**
or `.pskv` space bloats (every expert still consumes ≥ 1 granule). The
header is written via `HeaderPskv::tulis`, entries via
`EntriPskv::ke_bytes`.

The header CRC32 validates the table; per-entry CRC32 validates expert
content (checked on full reads, not on promotion).

## 3. Promoter policy

`ambil(id)` determines the category **from where the data was found
before promotion**, then promotes if needed:

| Found in | Category | Action |
| --- | --- | --- |
| Tier 0 | `HitVram` | policy touch only |
| Tier 1 | `HitRam` | promote to Tier 0 if budget allows |
| Tier 2 | `HitZram` | decompress → Tier 1 (+ Tier 0 if it fits) |
| Tier 3 | `HitNvme` | read `.pskv` → Tier 2 → Tier 1 (→ Tier 0) |
| absent | `Miss` | `TidakTerdaftar` error |

Promotion climbs **one rung per access**, never straight to the top:
a second access to the same expert becomes `HitRam`. This stops
one-use experts from polluting Tier 0.

Tiers 1 and 2 hold copies only when they fit; when they don't, the
expert keeps being served from the tier below (no eviction) so an
in-flight access can never fail.

## 4. Evictor policy — LRU + LFU-aging

Pure LRU discards the round-robin working set; pure LFU locks formerly
popular experts so new experts never get a slot (classic MoE cache
pollution). The score therefore multiplies frequency by time decay:

```
skor = frekuensi * 2^(-umur_detik / detik_half)      // kebijakan.rs
```

- `frekuensi` is **decayed** frequency, not a raw count: every `sentuh`
  recomputes `frekuensi = frekuensi * peluruh + 1`, so old history fades
  without periodic sweeps.
- `umur_detik` = distance from last access to the store's virtual clock.
- Default `detik_half` is 60 seconds (`DETIK_HALF_BAWAAN`); overridable
  via `KonfigurasiStore.detik_half`.
- Victim = lowest score. Tie-breaks use `jitter(seed, id)` (splitmix64)
  so selection is deterministic per `seed` and unbiased by hash order.
- `evict` increments whenever one expert is demoted/dropped from a tier.

Tested effect: score halves exactly per half-life
(`skor_meluruh_setengah_per_half_life`), and an entry accessed 100× then
idle for 10 half-lives **loses** to an entry accessed 2× recently
(`lfu_murni_terkunci_aging_membebaskan`).

The store clock is a virtual clock (`LANGKAH_MS = 10` per access,
≈100 accesses/second), not wall time, so simulations and tests repeat
exactly. In real use the caller replaces the virtual clock with
`Instant` without changing the score formula.

## 5. Tier 2: compression codec (honest)

The contract promised to the tiering spec is an **internal LZ77 codec** —
no external process, no new dependency, and no `zstd` CLI (`which zstd`
does not exist on the reference host).

Implementation: `libzstd.so.1` (1.5.7, present in
`/lib/x86_64-linux-gnu`) is loaded via `dlopen` on first use, level 3,
with `ZSTD_compressBound` / `ZSTD_compress` / `ZSTD_decompress` /
`ZSTD_isError`. zstd itself is an LZ77 + entropy-coding codec, so the
"internal LZ77" claim remains true at the algorithm-family level; but it
is **not a hand-written LZ77 implementation**. When `libzstd.so.1` cannot
be loaded, `zstd_tersedia()` = `false` and the store uses **raw 1:1**
mode (first-byte marker `TANDA_MENTAH = 0` vs `TANDA_ZSTD = 1`), so it
stays correct even with no compression at all.

Therefore **the zram capacity figures in §1 are lower bounds**: the
logical 7,700 MiB is only reached at a compression ratio ≥ 1.5×, and that
ratio is data-dependent.

Already measured (`cargo test -p pascal-expert --test kompresi`): the
first 256 KiB chunk of `ggml-vocab-qwen2.gguf` (5,928,681 bytes,
containing header, metadata, and the vocabulary table) compresses
**2.95×** — the test demands > 1.2×. That chunk is dominated by metadata
and tokenizer, **not** Q4_K weight blocks. For Q4_K weights the ratio is
expected to be far lower (near 1×, since 4-bit is already quantized) and
is **not yet verified**. Do not use 2.95× as a Tier 2 capacity claim for
expert weights; re-measure with a real `.gguf` expert slice before
changing budgets.

## 6. Tier → target latency map

`DevRef` returns `ptr`/`handle`; byte movement is the caller's job
(`copy_h2d` for Tier 0). Reported latency is therefore **measured work
time + transfer floor** from documented bandwidth:

| Tier | Components | Target |
| --- | --- | --- |
| `HitVram` | metadata only (data already in VRAM) | < 5 µs |
| `HitRam` | metadata + host→host promotion | < 20 µs |
| `HitZram` | 2 MiB decompression + promotion | < 2,000 µs |
| `HitNvme` | read 2 MiB `.pskv` @828 MB/s + decompression | < 8,000 µs |
| `Miss` | floor `BW_NVME_BPS / 2` | — |

`latency_us_p50` / `p95` on `Statistik` combine all accesses;
`latensi_per_tier()` returns `[LatensiTier; 5]` per category.

## 7. How to measure

```bash
# Hit-rate + latency table for two patterns (fills the DoD)
cargo run -p pascal-expert --release --bin uji_tiering

# Tests without GPU (must be green in CI)
cargo test -p pascal-expert

# Real GPU path, opt-in
PASCAL_EXPERT_GPU=1 cargo test -p pascal-expert -- --ignored
```

`uji_tiering` runs 10,000 accesses per pattern with a fixed seed
(`0x5EED_2026`), Tier 0 off, Tier 1 = 8 MiB, Tier 2 = 16 MiB:

- **chat** — 64 experts, Zipf s = 1.1 (small working set, rare long tail);
- **coding agent** — 256 experts, Zipf s = 0.25 (large working set, low skew).

The first 10% of accesses are a warmup phase touching only the top
quartile of the distribution. DoD definitions:

```
hit_rate    = (hit_vram + hit_ram + hit_zram) / total
expert_miss = (hit_nvme + miss) / total        # target: <15 % chat, <30 % coding
```

Measured results are in `crates/pascal-expert/bench/RESULTS-expert.md`.
`log_hit_rate()` prints a one-line summary via `log::info!` for feeding a
service log without an extra parser; `to_json()` gives the same shape in
machine-readable form.

## 8. Known limits

1. Real Tier 0 has not passed on the reference host:
   `cargo test -p pascal-mem --test vmm_arena` fails 2 of 5
   (commit/unmap). All `pascal-expert` tests therefore use `gpu = false`;
   the VMM path is only tested via `#[ignore]` tests.
2. `ambil` does not copy bytes; real transfer cost appears at the caller.
   `HitRam` latency = 0 µs in simulation because no bytes move.
3. Tier 2 compression ratio measured 2.95× on a real `.gguf`
   metadata/tokenizer chunk, but **not yet** verified on Q4_K weight
   blocks (§5).
4. `kapasitas` (max entry count) is fixed at `new` time; there is no
   dynamic resize.
5. The virtual clock (`LANGKAH_MS`) makes eviction order deterministic;
   production integration must replace it with `Instant` without
   changing the score formula.
