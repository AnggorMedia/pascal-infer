> **Historical design document (December 2025, Indonesian body).** Predates the production architecture in docs/10-12; retained for provenance. Current documentation: README.md and docs/10-12.

# 03 — Spesifikasi 4-Tier Memory Hierarchy, VRAM Slab Broker, & Hybrid KV Store

Dokumen ini merinci mekanisme penghematan VRAM pada **`pascal-infer`** melalui manajemen memori 4-tier eksplisit (**VRAM → Pinned RAM → In-Engine LZ4 + Host Zram → NVMe SSD**) tanpa mengorbankan target kecepatan **`>= 20 tok/s`**.

---

## 1. Hukum Fisika Bandwidth & Pembagian Tugas Tiap Tier

Kesalahan paling fatal pada inference engine ber-VRAM kecil adalah mengandalkan *OS page-fault swap* untuk bobot yang dibaca setiap token. Tabel berikut mengunci apa yang **BOLEH** dan **DILARANG** ditaruh di tiap tier pada CT 102:

| Tier | Media Fisik di CT 102 | Kapasitas Anggaran | Bandwidth Efektif | Data yang Ditempatkan di Tier Ini | Data yang DILARANG di Tier Ini |
|---|---|---:|---:|---|---|
| **Tier 0** | **VRAM GDDR5** (`Quadro P4000`) | **`7.424 MiB` fisik** (granule `2 MiB`) + `~596 MiB` guard terukur | `~200–243 GB/s` | Bobot Dense aktif / Core MoE + Hot Expert Cache + Active Slot Paged KV & Live Recurrent State + `128 MiB` Scratch | Sesi idle/paused, expert dingin yang jarang terpakai, tabel PLE n-gram `21,7 GB` |
| **Tier 1** | **Pinned Host DDR4** (`cudaHostAlloc` / `mlock`) | **14,5–16,0 GiB** (dari `24 GiB` CT RAM) | `~35 GB/s` CPU AVX2; `~12,2 GB/s` DMA PCIe 3.0 | Seluruh Cold Routed Experts MoE, Warm Paused Session KV (`resume < 20 ms`), Mirror Core Dense Sidecar (`<= 3B`) | File n-gram `21,7 GB` (akan menghabiskan RAM CT!), sesi lama (>5 menit idle) |
| **Tier 2** | **Compressed RAM** (In-Engine **LZ4** Pool + Host PVE **Zram `7,7 GiB`**) | **2,5–3,5 GiB** fisik (`~6–9 GiB` data KV efektif @ `2,5x` rasio) | `~3,2–4,5 GB/s` LZ4 decompress di i5-8400T | Halaman Paged KV & checkpoint DeltaNet untuk `10–30` sesi *idle* dan *Shared System/Repo Prefix* coding agent | Bobot kuantisasi `IQ2/IQ3/Q4` (entropi tinggi, rasio kompresi buruk `< 1,08x` & boros CPU) |
| **Tier 3** | **NVMe SSD** (`CT1000P1SSD8` `/opt/ai-stack/pascal-infer/nvme-cache` + `/root/models`) | Kuota cache **32 GiB** (dari `226 GiB` ruang kosong CT 102) + `198 GiB` GGUF | **`~830 MB/s` seq read (terukur, bukan 1,5–2,0 GB/s)** | Snapshot sesi konteks panjang (`16K–32K`) lintas giliran/model-swap/restart; `mmap` read-only `Qwen4` PLE n-gram (`21,76 GB`) & GGUF dingin | Swap per-token aktif! (Jika diakses tiap token decode, TPS runtuh ke `< 0,5 t/s`) |

### 1.1 Angka bandwidth terukur (2026-12-21) & konsekuensi anggaran

| Jalur | Angka terukur | Catatan |
|---|---|---|
| NVMe seq read (O_DIRECT, `bs=8M`) | **`828 MB/s`** | `dd` 512 MiB dari `Qwen4-35B…-00002.gguf`; page-cache path `833 MB/s` (≈ tidak ada bedanya → memang platter/QLC terbatas, bukan cache) |
| NVMe baca tensor 20,27 GiB lewat `pascal-gguf` | `29 s` ≈ **`0,70 GB/s`** | seek+read_exact per tensor, cold |
| VRAM GDDR5 (spesifikasi) | `~192 GB/s` | belum diukur ulang; batas atas teoretis |
| PCIe 3.0 x16 H2D (spesifikasi) | `~12,2 GB/s` | belum diukur ulang |

**Konsekuensi keras:** anggaran streaming NVMe per token = `828 MB/s ÷ 20 t/s` = **`41 MB/token`**.
Untuk MoE 35B (expert tripel ≈ `0,26+0,26+0,44 ≈ 1 MB` per expert), itu berarti **maksimum ≈ 41 expert
miss per token**, yaitu **≈ 1 expert miss per layer** (41 layer). Jadi:
- semua expert "panas" **wajib** ada di VRAM (hot cache) atau Pinned RAM (Tier 1);
- Tier 3 hanya untuk *cold* expert dan snapshot KV — bila laju miss melebihi `1 expert/layer/token`,
  target `20 t/s` mustahil dan engine harus turun ke mode `N slot` lebih sedikit (lihat docs/03 §6);
- angka ini juga memvalidasi keputusan **tidak** memakai `mmap` untuk bobot (halaman dingin akan
  memicu fault pada jalur kritis per-token, dengan biaya latensi acak yang jauh di atas `pread` urut).

---

## 2. Tier 0 — VRAM VMM Elastic Arena (granule `2 MiB`) + Fallback Slab

Probe langsung di CT 102 (Quadro P4000, driver `580.178.04`, CUDA 12.4) membuktikan Pascal `sm_61` **mendukung** CUDA VMM:

| Uji | Hasil Terverifikasi |
|---|---|
| `cuDeviceGetAttribute(..., 102)` (VMM_SUPPORTED) | `1` |
| `cuMemGetAllocationGranularity(MINIMUM)` | `2.097.152` B (`2 MiB`) |
| `cuMemAddressReserve` / `cuMemCreate` / `cuMemMap` / `cuMemSetAccess` | `CUDA_SUCCESS` |
| Map **handle yang sama** ke 2 VA berbeda (aliasing) | `CUDA_SUCCESS`; tulisan kernel via VA-A terbaca via VA-B |
| `cuMemUnmap` + `cuMemRelease` + `cuMemCreate(8 MiB)` + `cuMemMap` ke celah VA yang sama | `CUDA_SUCCESS` |
| `cudaMemGetInfo` setelah konteks + cuBLAS init | `8.020 MiB` bebas dari `8.107 MiB` total |
| `sharedMemPerBlockOptin` | `49.152` B (48 KiB — batas keras `sm_61`) |

Karena itu `crates/pascal-mem` mengimplementasikan **`VmmArena`**, dengan **`SlabArena`** hanya sebagai fallback otomatis bila `pascal_query_device_caps()` melaporkan `vmm_supported == 0` (mis. driver host di-downgrade ke seri 550).

### 2.1 Inisialisasi & Pagar Anti-OOM
Saat startup `pascal-inferd`:
1. `pascal_query_device_caps()`: verifikasi `sm == 6.1`, baca `granularity_bytes`, `vram_free_bytes`.
2. **Anggaran fisik arena = `7.424 MiB`** (`3.712` granule `2 MiB`). Sisa `~596 MiB` (terukur) dipakai CUDA context, workspace cuBLAS (~64 MiB), buffer aktivasi per-layer, dan margin fragmentasi. **Jangan pernah** membuat total alokasi melebihi angka ini — ini pengganti pagar `cudaErrorMemoryAllocation` di tengah serving.
3. `cuMemAddressReserve` **satu VA window** `8 GiB` per proses (VA tidak memakan VRAM; hanya memesan ruang alamat). Semua chunk `2 MiB` dipetakan ke dalam window ini → alamat device untuk seluruh KV/expert/scratch sudah diketahui dan **stabil selamanya** (tidak ada pointer invalidasi saat grow/shrink!).
4. `cuMemCreate(granule)` hanya saat chunk benar-benar dipakai; `cuMemRelease` saat chunk dilepas. Inilah yang membuat `POST /v1/vram` bisa **mengembalikan VRAM fisik** ke driver tanpa mengubah VA.
5. Seluruh chunk di-`cuMemSetAccess(PROT_READWRITE)` untuk `location = {DEVICE, 0}` (satu-satunya kombinasi yang terbukti di GP104).

### 2.2 Keuntungan Konkret Dibanding Slab `cudaMalloc`
| Kemampuan | Slab `128 MiB` | VMM `2 MiB` |
|---|---|---|
| Resolusi grow/shrink pool KV | `128 MiB` | **`2 MiB`** |
| Defragmentasi saat Mode A/B bolak-balik | perlu copy | **`unmap`+`map`** (tanpa copy) |
| Berbagi halaman prefix antar sesi (system prompt/tools/repo) | duplikasi penuh | **aliasing handle → 1 salinan fisik untuk N sesi** |
| Mengembalikan VRAM ke driver | `cudaFree` per slab | `cuMemRelease` per granule |
| Pointer stabil untuk KV | perlu tabel indirection | **VA tetap** (window besar) |

### 2.3 Status Kepemilikan Chunk (`ArenaRole`)
Setiap chunk `2 MiB` (atau run chunk berurutan) bertag salah satu dari:
- `ScratchDequant` (**`128 MiB` tetap**): `2 × 64 MiB` double-buffer Wide-Dequant FP32 untuk `cublasSgemm` prefill.
- `CoreWeights(ModelId)`: embedding/head (jika muat), RMSNorm, QKV/O attention, router gate, dan shared expert.
- `PagedKvPool`: **halaman KV (`32 token/page`)** + slot Recurrent State (DeltaNet/ShortConv), termasuk halaman yang di-`alias` untuk prefix bersama.
- `ElasticExpertCache`: slot expert per model (`1,5–4,5 MiB` per expert; dibulatkan ke `2 MiB`). Bisa `grow/shrink` per granule saat Paged KV butuh ruang atau saat Mode A masuk.
- `SidecarWeights(ModelId)` & `SidecarKv(ModelId)`: dipinjam dari `ElasticExpertCache` selama model Dense `<= 3B` aktif.

### 2.4 Shared Prefix via Handle Aliasing (COW)
Untuk coding agent yang mengirim `system prompt + tools schema + repo context` yang identik (`8K–12K token`), halaman KV layer attention dari prefix tersebut **identik secara fisik**. Alur:
1. Sesi A melakukan prefill prefix → terbentuk `N` chunk handle, dipetakan pada VA milik Sesi A (`flags=SHARED_ALIAS`).
2. Sesi B dengan prefix sama: `pascal_vmm_map_existing()` memetakan **handle yang sama** ke VA milik Sesi B → biaya VRAM **0 byte**, tanpa copy.
3. Begitu satu sesi menulis token baru pada halaman terakhir prefix (halaman parsial), halaman itu **tidak di-alias** — sesi tersebut mendapat chunk baru (copy-on-write satu halaman `~33 KiB` per layer attention), sehingga isolasi tetap terjaga.
4. Saat sesi A berakhir, `cuMemRelease` hanya dilakukan bila tidak ada alias lain (dilacak `refcount` per handle di Rust).

**Efek terukur yang diharapkan:** 6 sesi coding agent dengan prefix `8K` yang sama hanya memakan `~1 × 8K` KV prefix + `6 ×` ekor masing-masing di VRAM, bukan `6 × 8K`.

---

## 3. Perhitungan Eksak Anggaran Memori untuk Koleksi Model CT 102

Tabel anggaran slab di bawah dihitung dari ukuran nyata file di `CT 102:/root/models/` untuk menjamin bebas OOM sekaligus mencapai **`>= 20 tok/s`**:

| Model (`/root/models`) | Mode | Core VRAM (`CoreWeights`) | Scratch VRAM | Paged KV + State VRAM | Elastic Expert Cache VRAM | Total VRAM Aktif | Cold Experts / Mirror di Tier 1 RAM | PLE / Cold `mmap` Tier 3 | Target Slot Aktif & TPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`Qwen4-35B-A3B` (`IQ3_XXS`)** | Primary MoE | `19 slab` (`2.432 MiB`) | `1 slab` (`128 MiB`) | `16 slab` (`2.048 MiB`) | `22 slab` (`2.816 MiB`) | **`7.424 MiB`** | `~12,8 GiB` pinned | `21,76 GiB` `mmap` (`ngram`) | `2–3` active (`32–44 t/s` 1-slot; `26–36 t/s` batched) |
| **`Qwen4-35B-Uncensored` (`IQ3_S`)** | Primary MoE | `20 slab` (`2.560 MiB`) | `1 slab` (`128 MiB`) | `16 slab` (`2.048 MiB`) | `21 slab` (`2.688 MiB`) | **`7.424 MiB`** | `~16,2 GiB` (`14G` pinned + `2.2G` page cache) | `11,52 GiB` `mmap` (`shard 2`) | `2` active (`24–33 t/s`) |
| **`Qwen3.6-35B-A3B` (`UD-Q4_K_XL`)** | Primary MoE *(skip MTP)* | `18 slab` (`2.304 MiB`) | `1 slab` (`128 MiB`) | `16 slab` (`2.048 MiB`) | `23 slab` (`2.944 MiB`) | **`7.424 MiB`** | `~11,4 GiB` pinned | — | `2–3` active (`22–35 t/s`) |
| **`Qwen3-Coder-30B-A3B` (`Q3_K_XL`)** | Primary MoE Coder | `14 slab` (`1.792 MiB`) | `1 slab` (`128 MiB`) | `17 slab` (`2.176 MiB` = **`~40K tok`!**) | `26 slab` (`3.328 MiB`) | **`7.424 MiB`** | `~11,8 GiB` pinned | — | `2–4` active (`22–28 t/s`, 16K–32K coding) |
| **`LFM2.5-24B-A2B` (`Q4_K_M`)** | Primary MoE Lite | `9 slab` (`1.152 MiB`) | `1 slab` (`128 MiB`) | `16 slab` (`2.048 MiB`) | `32 slab` (`4.096 MiB`) | **`7.424 MiB`** | `~12,5 GiB` pinned | — | `2–4` active (`24–32 t/s`) |
| **`Qwen2.5-Coder-1.5B` / `LFM3-1.7B`** | **Mode A Sidecar** | `10 slab` (`1.280 MiB`) | *(share)* | `3 slab` (`384 MiB`) | *(pinjam `13 slab` dari MoE)* | *(masuk dalam `7.424 MiB`)* | `1,8 GiB` warm mirror | — | `2–4` active (`55–65 t/s`) bareng MoE! |
| **`Qwen3-VL-4B` / `Qwen3.5-4B`** | **Mode B Hibernate** | `22 slab` (`2.816 MiB`) | `1 slab` (`128 MiB`) | `24 slab` (`3.072 MiB`) | — | **`6.016 MiB`** | Sesi MoE parkir utuh | — | `4–6` active (`36–45 t/s`) |
| **`Qwen2.5-Coder-7B` / `R1-7B`** | **Mode B Hibernate** | `36 slab` (`4.608 MiB`) | `1 slab` (`128 MiB`) | `20 slab` (`2.560 MiB`) | — | **`7.296 MiB`** | Sesi MoE parkir utuh | — | `2–4` active (`26–31 t/s`) |
| **`DeepSeek-9B` / `Ornith-9B`** | **Mode B Hibernate** | `42 slab` (`5.376 MiB`) | `1 slab` (`128 MiB`) | `15 slab` (`1.920 MiB`) | — | **`7.424 MiB`** | Sesi MoE parkir utuh | — | `2` active (`22–26 t/s`) |

> **Catatan Kejujuran Fisika (Model Fallback di Bawah 20 t/s):**  
> Model `Inkling-2-Mini-IQ2` (`~13–16 t/s`, terbatasi loop arsitektur `inkling2_loop`) serta Dense `27B` penuh-VRAM (`Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` `~12–14 t/s` & `Qwen3.8-27B-UD-IQ2_XXS.gguf` `~9–11 t/s`, menggunakan `55–56 slab` bobot + `2 slab` KV ketat `4K`) tetap dapat dijalankan pada Mode B untuk kebutuhan khusus, namun secara matematis bandwidth GDDR5 (`200 GB/s ÷ 7,4 GB bobot = maks teoretis 27 t/s`, praktis `11–14 t/s`) berada di bawah kelas utama `>= 20 t/s`.

---

## 4. Desain Hybrid KV Store + Recurrent DeltaNet Checkpointing

### 4.1 Mengapa Paged KV Standar Saja TIDAK Cukup untuk `Qwen3.6` & `Qwen4`?
Model modern di CT 102 adalah **arsitektur hibrida**:
- **Transformer Murni (`Qwen2.5`, `Qwen3-Coder-30B`, `DeepSeek-R1-7B`):** Setiap layer hanya menyimpan pasangan `(K, V)` per token. Memotong konteks dari token `4096` mundur ke `2048` cukup membuang halaman KV `64..127`.
- **Hybrid Gated-DeltaNet + Attention (`Qwen3.5`, `Qwen3.6`, `Qwen4`) & ShortConv (`LFM2.5`, `LFM3`):** Sebagian besar layer (misal 3 dari setiap 4 layer!) adalah *linear recurrent / ShortConv layer* yang tidak menyimpan KV per token, melainkan **satu matriks state rekuren `S_t`** berukuran tetap per layer (misal `[n_v_heads, d_k, d_v]` FP32/BF16, total `~16–48 MiB` untuk seluruh model per sesi). Matriks `S_t` tidak bisa diputar mundur ke posisi `t - k` tanpa menyimpan *snapshot*!

### 4.2 Struktur `SessionStateBundle` di `pascal-mem`
Setiap sesi (`session_id` atau node pada *Prefix Radix Tree*) dikelola sebagai bundel terpadu:

1. **Halaman KV Attention (`KvPage`, `32 token/page`):**
   - Disimpan hanya untuk layer bertipe Full-Attention / QSA (menghemat VRAM luar biasa pada `Qwen3.6` & `Qwen4` karena hanya 1/4 layer yang punya KV panjang!).
   - Ukuran halaman `Q8_0` (`32 token × 2(K,V) × n_kv_heads × (head_dim + 4 byte scale)`):
     - Contoh `4 KV heads`, `head_dim = 128`: `32 × 2 × 4 × 132 B = 33.792 B` (`~33 KiB` per layer attention per 32 token).
2. **Snapshot State Rekuren (`RecurrentCheckpoint`):**
   - Diambil otomatis pada **3 titik strategis**:
     1. Akhir *system prompt + tools definition* (memungkinkan semua sesi coding agent berbagi satu snapshot *base prefix* yang sama!).
     2. Setiap kelipatan **`512 token`** selama prefill konteks panjang (`16K–32K`), sehingga jika coding agent mengedit bagian akhir percakapan, rollback paling jauh hanya perlu me-replay `< 512 token` (`< 2,5 detik`), bukan 16.000 token!
     3. Akhir setiap *assistant turn* ketika sesi selesai menjawab dan diparkir ke Tier 1 → Tier 2 → Tier 3.

---

## 5. Algoritma Adaptive Expert Cache (`LFU-Aging + Static Prior`)

Agar cache expert VRAM yang berukuran hemat (`2,7–3,3 GB` = sekitar `35%–55%` dari total routed experts) menghasilkan *hit rate* **`75%–92%`**:

1. **Warmup Instan Saat Load Model (`Static Prior`):**
   - Saat memuat `Qwen4` atau `Qwen3.6`, jika tersedia profil frekuensi expert (mis. `/root/atomic-engine/terminal/data/expert-profile-qwen4.txt` atau hasil ranking L2-norm bias router GGUF), pre-populate slab `ElasticExpertCache` dengan Top-N expert terpopuler sejak detik ke-0 (sehingga request pertama langsung cepat tanpa fase *cold stutter*).
2. **Skor `LFU-Aging` per Expert (`u16` score):**
   - Setiap kali expert `e` di layer `l` dipilih router: `score[l][e] = saturating_add(score[l][e], 16)`.
   - Setiap `128` langkah decode: seluruh skor mengalami peluruhan bit-shift `score >>= 1` (sehingga pergeseran topik dari *chat umum* ke *coding Rust/Python* cepat beradaptasi).
3. **Histeresis Anti-Thrashing PCIe:**
   - Sebuah expert di Pinned RAM hanya dipromosikan lewat PCIe DMA ke VRAM jika `score[l][e] > min_victim_score + 24` (artinya terpilih minimal 2x dalam jendela dekat).
   - Expert *outlier* yang baru terpanggil 1x **tidak mencemari cache VRAM** dan **tidak memakan bus PCIe**, melainkan langsung dikerjakan oleh worker pool CPU AVX2 di Pinned RAM!

---

## 6. Pipa Offload Tier 1 → Tier 2 (LZ4 + Zram) → Tier 3 (NVMe)

### 6.1 Siklus Hidup Sesi Multi-User (State Demotion & Promotion)
```text
[Active Decode Slot di Tier 0 VRAM]
   │ (Quantum 48-tok habis & ada antrean, ATAU request selesai)
   ▼  Async D2H Stream 2 (< 15 ms untuk sesi 8K)
[Tier 1: Warm Paused Ring di Pinned RAM — Kapasitas ~1,5 GiB (~8-12 sesi hangat)]
   │ (Idle > 30 detik ATAU Tier 1 penuh)
   ▼  Worker Tokio Blocking: LZ4 Block Compress (level default, >3 GB/s, rasio ~2,4x)
[Tier 2: Compressed RAM Store — Kapasitas 2,5 GiB fisik (~25-40 sesi idle & prefix)]
   │ (Idle > 5 menit, ATAU Mode B Hibernate, ATAU checkpoint konteks >= 4096 token)
   ▼  Sequential 256 KiB-aligned Write ke /opt/ai-stack/pascal-infer/nvme-cache/
[Tier 3: NVMe Persistent Cache — Kuota LRU 32 GiB (Ratusan sesi & repo prefix bertahan lintas restart)]
```

### 6.2 Format File Blok Tier 3 NVMe (`.pskv`)
Setiap entri disimpan di `/opt/ai-stack/pascal-infer/nvme-cache/<prefix_blake3_hex[0..2]>/<prefix_blake3_hex>.pskv` dengan struktur biner tetap (little-endian, *256 KiB block-aligned* untuk ramah QLC NVMe Crucial P1):

```text
Offset  Size   Field
0x00    4 B    Magic: "PSKV" (0x564B5350)
0x04    4 B    Format Version: 1
0x08    32 B   Model Fingerprint: BLAKE3(gguf_path + file_size + tensor_count + quant_type)
0x28    32 B   Token Prefix Hash: BLAKE3(token_ids[0..token_count])
0x48    4 B    token_count (kelipatan 32)
0x4C    4 B    kv_dtype (PASCAL_DTYPE_Q8_0 atau Q4_0)
0x50    4 B    num_attn_layers
0x54    4 B    num_recurrent_layers
0x58    8 B    uncompressed_kv_bytes
0x60    8 B    compressed_kv_bytes (LZ4 frame)
0x68    8 B    uncompressed_recurrent_bytes
0x70    8 B    compressed_recurrent_bytes (LZ4 frame)
0x78    32 B   Payload BLAKE3 Checksum (validasi integritas sebelum upload ke GPU!)
0x98    ...    Padding ke batas 256-byte, diikuti LZ4 KV Payload + LZ4 Recurrent Payload
```
- **Penulisan Atomik:** Tulis ke `<hash>.pskv.tmp` lalu `fsync` + `rename` ke `<hash>.pskv` agar crash/restart tidak pernah meninggalkan snapshot korup.
- **Garbage Collector LRU:** Thread background memeriksa total ukuran folder `nvme-cache/` setiap 60 detik; bila melewati `nvme_cache_max_gib` (default `32 GiB`), hapus file dengan `atime`/`mtime` terlama yang tidak berstatus `pinned_prefix`.
