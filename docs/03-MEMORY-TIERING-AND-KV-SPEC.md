# 03 — 4-Tier Memory Hierarchy, VRAM Slab Broker & Hybrid KV Store Specification

This document details the VRAM saving mechanism in **`pascal-infer`**
through explicit 4-tier memory management (**VRAM → Pinned RAM →
In-Engine LZ4 + Host Zram → NVMe SSD**) without sacrificing the
**`>= 20 tok/s`** speed target.

---

## 1. Bandwidth physics & per-tier job division

The most fatal mistake in a small-VRAM inference engine is relying on
*OS page-fault swap* for weights read every token. The table below locks
what **MAY** and **MUST NOT** live in each tier on the reference host:

| Tier | Physical medium | Budget capacity | Effective bandwidth | Data placed in this tier | Data FORBIDDEN in this tier |
|---|---|---:|---:|---|---|
| **Tier 0** | **VRAM GDDR5** (Quadro P4000) | **`7,424 MiB` physical** (`2 MiB` granule) + `~596 MiB` measured guard | `~200–243 GB/s` | Active dense weights / MoE core + hot expert cache + active-slot paged KV & live recurrent state + `128 MiB` scratch | Idle/paused sessions, rarely-used cold experts, the `21.7 GB` PLE n-gram table |
| **Tier 1** | **Pinned host DDR4** (`cudaHostAlloc` / `mlock`) | **14.5–16.0 GiB** (of `24 GiB` container RAM) | `~35 GB/s` CPU AVX2; `~12.2 GB/s` PCIe 3.0 DMA | All cold routed MoE experts, warm paused session KV (`resume < 20 ms`), dense sidecar core mirror (`<= 3B`) | The `21.7 GB` n-gram file (would eat container RAM!), old sessions (>5 min idle) |
| **Tier 2** | **Compressed RAM** (in-engine **LZ4** pool + host **Zram `7.7 GiB`**) | **2.5–3.5 GiB** physical (`~6–9 GiB` effective KV data @ `2.5x` ratio) | `~3.2–4.5 GB/s` LZ4 decompress on i5-8400T | Paged KV pages & DeltaNet checkpoints for `10–30` *idle* sessions and *shared system/repo prefixes* of coding agents | `IQ2/IQ3/Q4` quantized weights (high entropy, poor compression `< 1.08x` & CPU-wasteful) |
| **Tier 3** | **NVMe SSD** (`CT1000P1SSD8` `nvme-cache/` + models dir) | **32 GiB** cache quota (of `226 GiB` free space) + `198 GiB` GGUF | **`~830 MB/s` seq read (measured, not 1.5–2.0 GB/s)** | Long-context session snapshots (`16K–32K`) across turns/model-swaps/restarts; read-only `mmap` of the Qwen4 PLE n-gram (`21.76 GB`) & cold GGUFs | Active per-token swap! (Accessed every decode token, tok/s collapses to `< 0.5 tok/s`) |

### 1.1 Measured bandwidth figures (2025-12-21) & budget consequences

| Path | Measured figure | Notes |
|---|---|---|
| NVMe seq read (O_DIRECT, `bs=8M`) | **`828 MB/s`** | `dd` 512 MiB from a Qwen4 shard; page-cache path `833 MB/s` (≈no difference → truly QLC/platter-limited, not cache) |
| NVMe read of a 20.27 GiB tensor via `pascal-gguf` | `29 s` ≈ **`0.70 GB/s`** | seek+read_exact per tensor, cold |
| VRAM GDDR5 (spec) | `~192 GB/s` | not re-measured; theoretical upper bound |
| PCIe 3.0 x16 H2D (spec) | `~12.2 GB/s` | not re-measured |

**Hard consequence:** the NVMe streaming budget per token =
`828 MB/s ÷ 20 tok/s` = **`41 MB/token`**.
For a 35B MoE (expert triple ≈ `0.26+0.26+0.44 ≈ 1 MB` per expert), that
means **at most ≈ 41 expert misses per token**, i.e. **≈ 1 expert miss per
layer** (41 layers). Therefore:
- every "hot" expert **must** live in VRAM (hot cache) or pinned RAM (Tier 1);
- Tier 3 is only for *cold* experts and KV snapshots — if the miss rate
  exceeds `1 expert/layer/token`, the `20 tok/s` target is impossible and
  the engine must drop to fewer active slots (see docs/03 §6);
- this figure also validates the decision **not** to use `mmap` for weights
  (cold pages would fault on the per-token critical path, at random-latency
  cost far above sequential `pread`).

---

## 2. Tier 0 — VRAM VMM Elastic Arena (`2 MiB` granules) + Slab Fallback

Direct probing on the reference host (Quadro P4000, driver `580.178.04`,
CUDA 12.4) proves Pascal `sm_61` **supports** CUDA VMM:

| Test | Verified result |
|---|---|
| `cuDeviceGetAttribute(..., 102)` (VMM_SUPPORTED) | `1` |
| `cuMemGetAllocationGranularity(MINIMUM)` | `2,097,152` B (`2 MiB`) |
| `cuMemAddressReserve` / `cuMemCreate` / `cuMemMap` / `cuMemSetAccess` | `CUDA_SUCCESS` |
| Map the **same handle** at 2 different VAs (aliasing) | `CUDA_SUCCESS`; kernel writes via VA-A read via VA-B |
| `cuMemUnmap` + `cuMemRelease` + `cuMemCreate(8 MiB)` + `cuMemMap` into the same VA gap | `CUDA_SUCCESS` |
| `cudaMemGetInfo` after context + cuBLAS init | `8,020 MiB` free of `8,107 MiB` total |
| `sharedMemPerBlockOptin` | `49,152` B (48 KiB — hard `sm_61` limit) |

Therefore `crates/pascal-mem` implements **`VmmArena`**, with
**`SlabArena`** only as an automatic fallback when
`pascal_query_device_caps()` reports `vmm_supported == 0` (e.g. the host
driver is downgraded to the 550 series).

### 2.1 Initialization & anti-OOM fence
At `pascal-inferd` startup:
1. `pascal_query_device_caps()`: verify `sm == 6.1`, read
   `granularity_bytes`, `vram_free_bytes`.
2. **Arena physical budget = `7,424 MiB`** (`3,712` granules of `2 MiB`).
   The remaining `~596 MiB` (measured) covers the CUDA context, cuBLAS
   workspace (~64 MiB), per-layer activation buffers, and fragmentation
   margin. **Never** let total allocation exceed this figure — it replaces
   the `cudaErrorMemoryAllocation` fence mid-serving.
3. `cuMemAddressReserve` **one VA window** of `8 GiB` per process (VA costs
   no VRAM; it only reserves address space). Every `2 MiB` chunk maps into
   this window → device addresses for all KV/experts/scratch are known and
   **stable forever** (no pointer invalidation on grow/shrink!).
4. `cuMemCreate(granule)` only when a chunk is actually used;
   `cuMemRelease` when released. This is what lets `POST /v1/vram`
   **return physical VRAM** to the driver without changing VAs.
5. Every chunk is `cuMemSetAccess(PROT_READWRITE)` for
   `location = {DEVICE, 0}` (the only combination proven on GP104).

### 2.2 Concrete advantages over `128 MiB` slabs
| Capability | `128 MiB` slab | `2 MiB` VMM |
|---|---|---|
| KV pool grow/shrink resolution | `128 MiB` | **`2 MiB`** |
| Defragmentation across Mode A/B flips | needs copy | **`unmap`+`map`** (no copy) |
| Sharing prefix pages across sessions (system prompt/tools/repo) | full duplication | **handle aliasing → 1 physical copy for N sessions** |
| Returning VRAM to the driver | `cudaFree` per slab | `cuMemRelease` per granule |
| Stable pointers for KV | needs indirection table | **fixed VA** (large window) |

### 2.3 Chunk ownership status (`ArenaRole`)
Every `2 MiB` chunk (or run of consecutive chunks) is tagged as one of:
- `ScratchDequant` (**fixed `128 MiB`**): `2 × 64 MiB` double-buffered FP32
  wide-dequant for `cublasSgemm` prefill.
- `CoreWeights(ModelId)`: embedding/head (if they fit), RMSNorm, QKV/O
  attention, router gate, and shared experts.
- `PagedKvPool`: **KV pages (`32 tokens/page`)** + recurrent-state slots
  (DeltaNet/ShortConv), including pages `alias`ed for shared prefixes.
- `ElasticExpertCache`: per-model expert slots (`1.5–4.5 MiB` per expert;
  rounded up to `2 MiB`). Can `grow/shrink` per granule when paged KV
  needs room or Mode A enters.
- `SidecarWeights(ModelId)` & `SidecarKv(ModelId)`: borrowed from
  `ElasticExpertCache` while a `<= 3B` dense model is active.

### 2.4 Shared prefixes via handle aliasing (COW)
For a coding agent sending an identical `system prompt + tools schema +
repo context` (`8K–12K tokens`), the attention-layer KV pages of that
prefix are **physically identical**. Flow:
1. Session A prefills the prefix → `N` chunk handles are formed, mapped at
   Session A's VAs (`flags=SHARED_ALIAS`).
2. Session B with the same prefix: `pascal_vmm_map_existing()` maps the
   **same handle** into Session B's VAs → VRAM cost **0 bytes**, no copy.
3. Once a session writes new tokens on the prefix's last page (partial
   page), that page is **not aliased** — the session gets a fresh chunk
   (copy-on-write of one `~33 KiB` page per attention layer), keeping
   isolation intact.
4. When Session A ends, `cuMemRelease` runs only if no other alias exists
   (tracked by per-handle `refcount` in Rust).

**Expected measured effect:** 6 coding-agent sessions with the same `8K`
prefix consume only `~1 × 8K` of prefix KV + `6 ×` tails in VRAM, not
`6 × 8K`.

---

## 3. Exact memory budget calculation for the model collection

The slab budget table below is computed from the real file sizes in the
host's model directory to guarantee OOM-freedom while reaching
**`>= 20 tok/s`**:

| Model | Mode | Core VRAM (`CoreWeights`) | Scratch VRAM | Paged KV + State VRAM | Elastic Expert Cache VRAM | Total Active VRAM | Cold Experts / Mirror in Tier 1 RAM | PLE / Cold `mmap` Tier 3 | Active-slot & tok/s target |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`Qwen4-35B-A3B` (`IQ3_XXS`)** | Primary MoE | `19 slabs` (`2,432 MiB`) | `1 slab` (`128 MiB`) | `16 slabs` (`2,048 MiB`) | `22 slabs` (`2,816 MiB`) | **`7,424 MiB`** | `~12.8 GiB` pinned | `21.76 GiB` `mmap` (`ngram`) | `2–3` active (`32–44 tok/s` 1-slot; `26–36 tok/s` batched) |
| **`Qwen4-35B-Uncensored` (`IQ3_S`)** | Primary MoE | `20 slabs` (`2,560 MiB`) | `1 slab` (`128 MiB`) | `16 slabs` (`2,048 MiB`) | `21 slabs` (`2,688 MiB`) | **`7,424 MiB`** | `~16.2 GiB` (`14G` pinned + `2.2G` page cache) | `11.52 GiB` `mmap` (`shard 2`) | `2` active (`24–33 tok/s`) |
| **`Qwen3.6-35B-A3B` (`UD-Q4_K_XL`)** | Primary MoE *(skip MTP)* | `18 slabs` (`2,304 MiB`) | `1 slab` (`128 MiB`) | `16 slabs` (`2,048 MiB`) | `23 slabs` (`2,944 MiB`) | **`7,424 MiB`** | `~11.4 GiB` pinned | — | `2–3` active (`22–35 tok/s`) |
| **`Qwen3-Coder-30B-A3B` (`Q3_K_XL`)** | Primary MoE Coder | `14 slabs` (`1,792 MiB`) | `1 slab` (`128 MiB`) | `17 slabs` (`2,176 MiB` = **`~40K tok`!**) | `26 slabs` (`3,328 MiB`) | **`7,424 MiB`** | `~11.8 GiB` pinned | — | `2–4` active (`22–28 tok/s`, 16K–32K coding) |
| **`LFM2.5-24B-A2B` (`Q4_K_M`)** | Primary MoE Lite | `9 slabs` (`1,152 MiB`) | `1 slab` (`128 MiB`) | `16 slabs` (`2,048 MiB`) | `32 slabs` (`4,096 MiB`) | **`7,424 MiB`** | `~12.5 GiB` pinned | — | `2–4` active (`24–32 tok/s`) |
| **`Qwen2.5-Coder-1.5B` / `LFM3-1.7B`** | **Mode A Sidecar** | `10 slabs` (`1,280 MiB`) | *(shared)* | `3 slabs` (`384 MiB`) | *(borrows `13 slabs` from MoE)* | *(inside `7,424 MiB`)* | `1.8 GiB` warm mirror | — | `2–4` active (`55–65 tok/s`) alongside the MoE! |
| **`Qwen3-VL-4B` / `Qwen3.5-4B`** | **Mode B Hibernate** | `22 slabs` (`2,816 MiB`) | `1 slab` (`128 MiB`) | `24 slabs` (`3,072 MiB`) | — | **`6,016 MiB`** | Full MoE session parked | — | `4–6` active (`36–45 tok/s`) |
| **`Qwen2.5-Coder-7B` / `R1-7B`** | **Mode B Hibernate** | `36 slabs` (`4,608 MiB`) | `1 slab` (`128 MiB`) | `20 slabs` (`2,560 MiB`) | — | **`7,296 MiB`** | Full MoE session parked | — | `2–4` active (`26–31 tok/s`) |
| **`DeepSeek-9B` / `Ornith-9B`** | **Mode B Hibernate** | `42 slabs` (`5,376 MiB`) | `1 slab` (`128 MiB`) | `15 slabs` (`1,920 MiB`) | — | **`7,424 MiB`** | Full MoE session parked | — | `2` active (`22–26 tok/s`) |

> **Physics honesty note (fallback models below 20 tok/s):**
> The `Inkling-2-Mini-IQ2` model (`~13–16 tok/s`, bounded by the
> `inkling2_loop` architecture) and full-VRAM dense `27B` models
> (`Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` `~12–14 tok/s` &
> `Qwen3.8-27B-UD-IQ2_XXS.gguf` `~9–11 tok/s`, using `55–56 slabs` of
> weights + tight `2 slab` KV at 4K) can still run in Mode B for special
> needs, but mathematically GDDR5 bandwidth (`200 GB/s ÷ 7.4 GB of
> weights = 27 tok/s theoretical max`, practically `11–14 tok/s`) sits
> below the `>= 20 tok/s` main class.

---

## 4. Hybrid KV Store + Recurrent DeltaNet Checkpointing Design

### 4.1 Why plain paged KV alone is NOT enough for `Qwen3.6` & `Qwen4`?
Modern models on the host are **hybrid architectures**:
- **Pure Transformer (`Qwen2.5`, `Qwen3-Coder-30B`, `DeepSeek-R1-7B`):**
  every layer stores only a `(K, V)` pair per token. Cutting context
  from token `4096` back to `2048` just drops KV pages `64..127`.
- **Hybrid Gated-DeltaNet + Attention (`Qwen3.5`, `Qwen3.6`, `Qwen4`) &
  ShortConv (`LFM2.5`, `LFM3`):** most layers (e.g. 3 of every 4!) are
  *linear recurrent / ShortConv layers* that store no per-token KV, but
  instead **one fixed-size recurrent state matrix `S_t`** per layer
  (e.g. `[n_v_heads, d_k, d_v]` FP32/BF16, total `~16–48 MiB` for the
  whole model per session). Matrix `S_t` cannot be rewound to position
  `t - k` without storing *snapshots*!

### 4.2 `SessionStateBundle` structure in `pascal-mem`
Every session (`session_id` or node on the *Prefix Radix Tree*) is
managed as a unified bundle:

1. **Attention KV pages (`KvPage`, `32 tokens/page`):**
   - Stored only for Full-Attention / QSA layers (a huge VRAM saving on
     `Qwen3.6` & `Qwen4` because only 1/4 of layers have long KV!).
   - `Q8_0` page size (`32 tokens × 2(K,V) × n_kv_heads × (head_dim + 4 byte scale)`):
     - Example `4 KV heads`, `head_dim = 128`: `32 × 2 × 4 × 132 B = 33,792 B`
       (`~33 KiB` per attention layer per 32 tokens).
2. **Recurrent-state snapshots (`RecurrentCheckpoint`):**
   - Taken automatically at **3 strategic points**:
     1. End of the *system prompt + tools definition* (lets all coding-agent
        sessions share one *base prefix* snapshot!).
     2. Every **`512-token`** multiple during long-context prefill
        (`16K–32K`), so if a coding agent edits the tail of the
        conversation, rollback replays at most `< 512 tokens`
        (`< 2.5 seconds`), not 16,000 tokens!
     3. At the end of every *assistant turn* when the session finishes
        answering and is parked Tier 1 → Tier 2 → Tier 3.

---

## 5. Adaptive Expert Cache Algorithm (`LFU-Aging + Static Prior`)

So a frugally sized VRAM expert cache (`2.7–3.3 GB` = about
`35%–55%` of all routed experts) yields a ***75%–92%*** hit rate:

1. **Instant warmup at load (`Static Prior`):**
   - When loading `Qwen4` or `Qwen3.6`, if an expert-frequency profile is
     available (e.g. an expert-profile text file or L2-norm ranking of
     GGUF router biases), pre-populate `ElasticExpertCache` slabs with
     the Top-N most popular experts from second 0 (so the first request
     is fast immediately, no *cold-stutter* phase).
2. **Per-expert `LFU-Aging` score (`u16` score):**
   - Every time expert `e` in layer `l` is router-selected:
     `score[l][e] = saturating_add(score[l][e], 16)`.
   - Every `128` decode steps: all scores decay by bit-shift
     `score >>= 1` (so topic shifts from *general chat* to *Rust/Python
     coding* adapt quickly).
3. **PCIe anti-thrash hysteresis:**
   - An expert in pinned RAM is promoted via PCIe DMA to VRAM only if
     `score[l][e] > min_victim_score + 24` (meaning it was selected at
     least 2× in a recent window).
   - One-shot *outlier* experts **do not pollute the VRAM cache** and
     **do not consume the PCIe bus**; they are computed immediately by
     the AVX2 CPU worker pool in pinned RAM!

---

## 6. Tier 1 → Tier 2 (LZ4 + Zram) → Tier 3 (NVMe) offload pipeline

### 6.1 Multi-user session lifecycle (state demotion & promotion)
```text
[Active Decode Slot in Tier 0 VRAM]
   │ (48-token quantum exhausted & queue exists, OR request finished)
   ▼  Async D2H Stream 2 (< 15 ms for an 8K session)
[Tier 1: Warm Paused Ring in Pinned RAM — ~1.5 GiB capacity (~8-12 warm sessions)]
   │ (Idle > 30 seconds OR Tier 1 full)
   ▼  Tokio Blocking Worker: LZ4 Block Compress (default level, >3 GB/s, ~2.4x ratio)
[Tier 2: Compressed RAM Store — 2.5 GiB physical capacity (~25-40 idle sessions & prefixes)]
   │ (Idle > 5 minutes, OR Mode B Hibernate, OR context checkpoint >= 4096 tokens)
   ▼  Sequential 256 KiB-aligned Write to nvme-cache/
[Tier 3: NVMe Persistent Cache — 32 GiB LRU quota (hundreds of sessions & repo prefixes survive restarts)]
```

### 6.2 Tier 3 NVMe block file format (`.pskv`)
Every entry is stored at
`nvme-cache/<prefix_blake3_hex[0..2]>/<prefix_blake3_hex>.pskv` with a
fixed binary structure (little-endian, *256 KiB block-aligned* to be
QLC-NVMe friendly):

```text
Offset  Size   Field
0x00    4 B    Magic: "PSKV" (0x564B5350)
0x04    4 B    Format Version: 1
0x08    32 B   Model Fingerprint: BLAKE3(gguf_path + file_size + tensor_count + quant_type)
0x28    32 B   Token Prefix Hash: BLAKE3(token_ids[0..token_count])
0x48    4 B    token_count (multiple of 32)
0x4C    4 B    kv_dtype (PASCAL_DTYPE_Q8_0 or Q4_0)
0x50    4 B    num_attn_layers
0x54    4 B    num_recurrent_layers
0x58    8 B    uncompressed_kv_bytes
0x60    8 B    compressed_kv_bytes (LZ4 frame)
0x68    8 B    uncompressed_recurrent_bytes
0x70    8 B    compressed_recurrent_bytes (LZ4 frame)
0x78    32 B   Payload BLAKE3 Checksum (integrity validation before upload to GPU!)
0x98    ...    Padding to a 256-byte boundary, followed by LZ4 KV Payload + LZ4 Recurrent Payload
```
- **Atomic writes:** write to `<hash>.pskv.tmp` then `fsync` + `rename`
  to `<hash>.pskv` so a crash/restart never leaves a corrupt snapshot.
- **LRU garbage collector:** a background thread checks total
  `nvme-cache/` size every 60 seconds; past `nvme_cache_max_gib`
  (default `32 GiB`), delete files with the oldest `atime`/`mtime` that
  are not `pinned_prefix` status.
