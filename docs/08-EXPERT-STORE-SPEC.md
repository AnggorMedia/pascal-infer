> **Historical design document (December 2025, Indonesian body).** Predates the production architecture in docs/10-12; retained for provenance. Current documentation: README.md and docs/10-12.

# 08 — Spesifikasi ExpertStore (tiering VRAM / RAM / zram / NVMe)

Status: **selesai** — crate `pascal-expert` (T4.2).
Kaitan: `docs/03-MEMORY-TIERING-AND-KV-SPEC.md` (tier 0–3, bandwidth),
`docs/06-IMPLEMENTATION-WORKPLAN.md` baris T4.2 (DoD hit-rate).

Crate ini menyimpan irisan expert MoE (satu `ExpertId { layer, expert }` = satu
irisan tensor 3D, sesuai workplan baris 155: satu `pread` per expert per layer)
dan memindahkannya antar tier sesuai kebijakan promosi/eviction.

---

## 1. Tier dan peran

| Tier | Enum `Lokasi` | Media | Anggaran bawaan | Bandwidth acuan |
| --- | --- | --- | --- | --- |
| 0 | `Vram` | `VmmArena` role `ArenaRole::Expert` | `VRAM_BUDGET_BYTES` = 7.424 MiB | 200–243 GB/s |
| 1 | `PinnedRam` | host buffer `mlock` (arena first-fit) | 14 GiB dari 24 GiB CT RAM | 35 GB/s AVX2 |
| 2 | `Zram` | buffer terkompresi di RAM | 7.700 MiB (logis) | 3,2–4,5 GB/s |
| 3 | `Nvme` | berkas `.pskv` mmap di `nvme-cache/` | 32 GiB kuota | 828 MB/s (O_DIRECT bs=8M) |

Aturan struktural:

- **Tier 0** dialokasikan per chunk 2 MiB dari `VmmArena` (`pascal-mem`). Bila
  `KonfigurasiStore::gpu == false` atau `VmmArena::new` gagal (`MemError::NoVmm`,
  tanpa `/dev/nvidia*`), store jatuh ke arena host **tiruan** — `cargo test`
  berjalan tanpa GPU. `mode_vram()` melaporkan `"tidak_ada" | "tiruan" | "nyata"`.
- **Tier 1** memakai `Arena::host(bytes, kunci = true)`; `mlock` gagal tidak
  fatal (`ram_terkunci()` melaporkan `false`).
- **Tier 2** menyimpan `Vec<u8>` terkompresi per expert, bukan mmap: isinya
  memang RAM fisik terkompresi. Lihat §5 untuk kejujuran soal codec.
- **Tier 3 adalah backing permanen, bukan cache.** Berkas `.pskv` tidak pernah
  dievict; semua eviction di tier 0–2 hanya membuang salinan di atasnya. Karena
  itu expert yang sudah didaftarkan selalu dapat diambil kembali (uji
  `expert_tetap_terbaca_setelah_dievict`).

## 2. Format berkas `.pskv`

Semua field little-endian. Ukuran header tepat satu halaman (`UKURAN_HEADER = 4096`).

```
offset  ukuran  isi
0       4       magic "PSKV" (0x56_4B_53_50)
4       4       versi (VERSI = 1)
8       4       jumlah entri (u32)
12      4       ukuran entri = 32
16      8       offset tabel entri (4096)
24      8       alignment data (2 MiB = 2_097_152)
32      4       crc32 dari byte [0..32) header
36      4060    cadangan (nol)
4096    32×N    tabel entri
2 MiB   ...     data expert, tiap expert mulai pada kelipatan 2 MiB
```

Entri 32 byte (`EntriPskv`):

| offset | tipe | field | catatan |
| --- | --- | --- | --- |
| 0 | u16 | `layer` | `ExpertId.layer` |
| 2 | u16 | `expert` | `ExpertId.expert` |
| 4 | u64 | `ukuran` | byte data expert |
| 12 | u64 | `offset` | absolut di berkas, kelipatan 2 MiB |
| 20 | u32 | `crc32` | CRC-32 (poly 0xEDB88320) atas data expert |
| 24 | 8 | — | cadangan |

Alignment data 2 MiB dipilih agar (a) setiap expert menempati granula penuh
`VmmArena`, sehingga `pread`/`copy_h2d` per expert tidak memotong granula, dan
(b) `mmap` MAP_SHARED dapat dipakai tanpa *read-modify-write* halaman.
Konsekuensi: **ukuran expert harus kelipatan 2 MiB** atau ruang `.pskv`
membengkak (setiap expert tetap memakan ≥ 1 granula). Header ditulis via
`HeaderPskv::tulis`, entri via `EntriPskv::ke_bytes`.

CRC32 di header memvalidasi tabel; CRC32 per entri memvalidasi isi expert
(diperiksa saat pembacaan penuh, bukan saat promosi).

## 3. Kebijakan promotor

`ambil(id)` menentukan kategori **dari tempat data ditemukan sebelum promosi**,
lalu mempromosikan bila perlu:

| Ditemukan di | Kategori | Aksi |
| --- | --- | --- |
| Tier 0 | `HitVram` | sentuh kebijakan saja |
| Tier 1 | `HitRam` | promosi ke Tier 0 bila anggaran ada |
| Tier 2 | `HitZram` | dekompresi → Tier 1 (+ Tier 0 bila muat) |
| Tier 3 | `HitNvme` | baca `.pskv` → Tier 2 → Tier 1 (→ Tier 0) |
| tidak ada | `Miss` | error `TidakTerdaftar` |

Promosi bersifat **naik satu tangga per akses**, tidak langsung ke puncak:
akses kedua atas expert yang sama menjadi `HitRam`. Ini menjaga agar expert
yang hanya terpakai sekali tidak mengotori Tier 0.

Tier 1 dan 2 hanya menampung salinan bila muat; bila tidak muat, expert tetap
dilayani dari tier di bawahnya (tanpa eviction) agar akses yang sedang berjalan
tidak pernah gagal.

## 4. Kebijakan evictor — LRU + LFU-aging

LRU murni membuang working set yang dipakai bergiliran; LFU murni mengunci
expert yang pernah populer sehingga expert baru tidak pernah mendapat tempat
(cache pollution klasik pada MoE). Karena itu skor mengalikan frekuensi dengan
peluruhan waktu:

```
skor = frekuensi * 2^(-umur_detik / detik_half)      // kebijakan.rs
```

- `frekuensi` adalah frekuensi **terluruh**, bukan hitungan mentah: setiap
  `sentuh` menghitung ulang `frekuensi = frekuensi * peluruh + 1`, sehingga
  riwayat lama ikut memudar tanpa perlu sapuan periodik.
- `umur_detik` = jarak dari akses terakhir ke jam virtual store.
- `detik_half` bawaan 60 detik (`DETIK_HALF_BAWAAN`); dapat diubah lewat
  `KonfigurasiStore.detik_half`.
- Korban = skor terkecil. Tie-break memakai `jitter(seed, id)` (splitmix64)
  supaya pemilihan deterministik per `seed` dan tidak bias ke urutan hash.
- `evict` dinaikkan setiap kali satu expert diturunkan/dibuang dari sebuah tier.

Efek yang diuji: skor luruh tepat setengah per half-life
(`skor_meluruh_setengah_per_half_life`), dan entri yang 100× diakses lalu
menganggur 10 half-life **kalah** dari entri yang baru diakses 2×
(`lfu_murni_terkunci_aging_membebaskan`).

Jam store adalah jam maya (`LANGKAH_MS = 10` per akses, ≈100 akses/detik),
bukan jam dinding, supaya simulasi dan uji dapat diulang persis. Pada pemakaian
nyata jam maya diganti `Instant` oleh pemanggil kebijakan.

## 5. Tier 2: codec kompresi (jujur)

Kontrak yang dijanjikan ke spec tiering adalah **codec LZ77 internal** — tanpa
proses eksternal, tanpa dependensi baru, dan tanpa `zstd` CLI (`which zstd` tidak
ada di CT 102).

Implementasinya: `libzstd.so.1` (1.5.7, ada di `/lib/x86_64-linux-gnu`) dimuat
lewat `dlopen` saat pertama dipakai, level 3, dengan `ZSTD_compressBound` /
`ZSTD_compress` / `ZSTD_decompress` / `ZSTD_isError`. zstd sendiri adalah codec
LZ77 + entropy coding, jadi klaim "LZ77 internal" tetap benar secara keluarga
algoritma; tetapi **bukan implementasi LZ77 tulisan sendiri**. Bila
`libzstd.so.1` tidak dapat dimuat, `zstd_tersedia()` = `false` dan store memakai
mode **mentah 1:1** (penanda byte pertama `TANDA_MENTAH = 0` vs
`TANDA_ZSTD = 1`), sehingga tetap benar walau tanpa kompresi sama sekali.

Karena itu **angka kapasitas zram di tabel §1 adalah batas bawah**: 7.700 MiB
logis hanya tercapai pada rasio kompresi ≥ 1,5×, dan rasio itu bergantung data.

Yang sudah terukur (`cargo test -p pascal-expert --test kompresi`): potongan
256 KiB pertama `ggml-vocab-qwen2.gguf` (5.928.681 byte, berisi header, metadata,
dan tabel kosakata) termampat **2,95×** — uji menuntut > 1,2×. Potongan itu
didominasi metadata dan tokenizer, **bukan** blok bobot Q4_K. Untuk bobot Q4_K
rasio diperkirakan jauh lebih rendah (mendekati 1×, karena 4-bit sudah
terkuantisasi) dan **belum diverifikasi**. Jangan memakai 2,95× sebagai klaim
kapasitas Tier 2 untuk bobot expert; ukur ulang dengan irisan expert `.gguf`
nyata sebelum mengubah anggaran.

## 6. Peta tier → latensi target

`DevRef` mengembalikan `ptr`/`handle`; pemindahan byte dilakukan pemanggil
(`copy_h2d` untuk Tier 0). Karena itu latensi yang dilaporkan adalah **waktu
kerja terukur + lantai transfer** dari bandwidth terdokumentasi:

| Tier | Komponen | Target |
| --- | --- | --- |
| `HitVram` | metadata saja (data sudah di VRAM) | < 5 µs |
| `HitRam` | metadata + promosi host→host | < 20 µs |
| `HitZram` | dekompresi 2 MiB + promosi | < 2.000 µs |
| `HitNvme` | baca `.pskv` 2 MiB @828 MB/s + dekompresi | < 8.000 µs |
| `Miss` | lantai `BW_NVME_BPS / 2` | — |

`latency_us_p50` / `p95` pada `Statistik` adalah gabungan semua akses;
`latensi_per_tier()` mengembalikan `[LatensiTier; 5]` per kategori.

## 7. Cara mengukur

```bash
# Tabel hit-rate + latensi dua pola (mengisi DoD)
cargo run -p pascal-expert --release --bin uji_tiering

# Uji tanpa GPU (wajib hijau di CI)
cargo test -p pascal-expert

# Jalur GPU nyata, opt-in
PASCAL_EXPERT_GPU=1 cargo test -p pascal-expert -- --ignored
```

`uji_tiering` menjalankan 10.000 akses per pola dengan seed tetap
(`0x5EED_2026`), Tier 0 dimatikan, Tier 1 = 8 MiB, Tier 2 = 16 MiB:

- **chat** — 64 expert, Zipf s = 1,1 (working set kecil, ekor panjang jarang);
- **coding agent** — 256 expert, Zipf s = 0,25 (working set besar, skew rendah).

10 % akses pertama adalah fase pemanasan yang hanya menyentuh kuartal teratas
distribusi. Definisi DoD:

```
hit_rate    = (hit_vram + hit_ram + hit_zram) / total
expert_miss = (hit_nvme + miss) / total        # target: <15 % chat, <30 % coding
```

Hasil terukur ada di `crates/pascal-expert/bench/RESULTS-expert.md`.
`log_hit_rate()` mencetak ringkasan satu baris lewat `log::info!` agar dapat
disalurkan ke log layanan tanpa parser tambahan; `to_json()` memberi bentuk
mesin-terbaca yang sama.

## 8. Batas yang diketahui

1. Tier 0 nyata belum lolos di CT 102: `cargo test -p pascal-mem --test vmm_arena`
   gagal 2 dari 5 (commit/unmap). Karena itu semua uji `pascal-expert` memakai
   `gpu = false`; jalur VMM hanya diuji lewat test `#[ignore]`.
2. `ambil` tidak menyalin byte; biaya transfer nyata baru muncul di pemanggil.
   Latensi `HitRam` = 0 µs pada simulasi karena tidak ada byte yang dipindah.
3. Rasio kompresi Tier 2 terukur 2,95× pada potongan metadata/tokenizer `.gguf`
   nyata, tetapi **belum** diverifikasi pada blok bobot Q4_K (§5).
4. `kapasitas` (jumlah entri maksimum) bersifat tetap saat `new`; tidak ada
   resize dinamis.
5. Jam maya (`LANGKAH_MS`) membuat urutan eviction deterministik; integrasi
   produksi perlu menggantinya dengan `Instant` tanpa mengubah rumus skor.
