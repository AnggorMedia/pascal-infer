# RESULTS — pascal-expert

## Fase 4 — ExpertStore tiering (T4.2)

Diukur di CT 102 (Proxmox), `rustc 1.83.0`, profil `release`
(lto = thin, codegen-units = 1, opt-level = 3), GPU **tidak** dipakai
(`KonfigurasiStore::gpu = false`, Tier 0 = `tidak_ada`).

Perintah:

```bash
cargo run -p pascal-expert --release --bin uji_tiering
```

Konfigurasi simulasi: N = 10.000 akses per pola, seed = `0x5EED2026`,
ukuran expert = 2 MiB (satu granula), Tier 1 (RAM) = 8 MiB, Tier 2 (zram) =
16 MiB, Tier 3 (`.pskv`) = 768 MiB, `detik_half` = 60 dtk. 10 % akses pertama
adalah fase pemanasan.

### Hit-rate per pola

| Pola | hit_vram | hit_ram | hit_zram | hit_nvme | miss | hit_rate | expert_miss | evict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chat (Zipf s=1.1, 64 expert) | 0 | 4119 | 5817 | 64 | 0 | 99,36 % | **0,64 %** | 5877 |
| coding agent (Zipf s=0.25, 256 expert) | 0 | 289 | 9455 | 256 | 0 | 97,44 % | **2,56 %** | 9707 |

DoD T4.2 — expert miss < 15 % di chat, < 30 % di coding agent: **LULUS**
(0,64 % dan 2,56 %). Catatan: `expert_miss = (hit_nvme + miss) / total`, yaitu
akses yang harus menyentuh `.pskv` di NVMe. `miss` murni 0 karena semua expert
terdaftar (Tier 3 adalah backing permanen).

### Latensi per tier (µs)

| Pola | tier | n | p50 | p95 |
| --- | --- | --- | --- | --- |
| chat | `ram` | 4119 | 0 | 0 |
| chat | `zram` | 5817 | 1575 | 1891 |
| chat | `nvme` | 64 | 4421 | 43108 |
| coding agent | `ram` | 289 | 0 | 0 |
| coding agent | `zram` | 9455 | 1500 | 1860 |
| coding agent | `nvme` | 256 | 4649 | 5318 |

Tidak ada baris `vram` karena Tier 0 dimatikan pada pengukuran ini.

### Gabungan

| Pola | total | p50 | p95 | bytes_ram | bytes_zram | bytes_nvme |
| --- | --- | --- | --- | --- | --- | --- |
| chat | 10000 | 1444 | 1839 | 8388608 | 4980 | 134217728 |
| coding agent | 10000 | 1499 | 1971 | 8388608 | 20916 | 536870912 |

`bytes_ram` jenuh di 8 MiB (anggaran Tier 1), `bytes_zram` adalah byte
terkompresi yang benar-benar tersimpan, `bytes_nvme` adalah ruang `.pskv` yang
terpakai (64 expert × 2 MiB = 128 MiB; 256 expert × 2 MiB = 512 MiB).

### Tafsiran

1. **Hit-rate tinggi bukan berarti semua dari RAM.** Pada kedua pola, mayoritas
   akses dilayani Tier 2 (zram): 58 % di chat, 95 % di coding agent. Tier 1
   hanya 8 MiB sehingga cepat jenuh; inilah alasan Tier 2 menjadi penopang utama
   dan bukan pelengkap.
2. **Pola chat tetap lebih murah walau zram lebih sedikit dipakai.** `expert_miss`
   0,64 % vs 2,56 % menunjukkan skew Zipf tinggi memang mengecilkan working set;
   eviction 5877 vs 9707 mengonfirmasi coding agent menekan anggaran lebih keras.
3. **Latensi didominasi kerja dekompresi**, bukan perbedaan pola: p50 zram
   1500–1575 µs untuk 2 MiB (≈1,3 GB/s efektif, termasuk promosi). p95 `nvme`
   chat 43.108 µs adalah outlier page-fault pertama `.pskv`, bukan laju tunak.
4. **p50 gabungan 1444–1499 µs** sudah berada di bawah anggaran streaming
   `docs/03` (41 MB/token @20 t/s → 41 expert miss/token di NVMe): dengan ~2 ms
   per miss berlapis, 41 miss paralel tetap di bawah 50 ms/token untuk bagian
   storage. Angka ini belum termasuk biaya `copy_h2d` ke VRAM karena Tier 0 mati.
5. **Kompresi Tier 2 terukur, tetapi bukan pada bobot.** Potongan 256 KiB
   `ggml-vocab-qwen2.gguf` termampat **2,95×** (uji `tests/kompresi.rs`, ambang
   > 1,2×). Potongan itu metadata + tokenizer, bukan blok Q4_K, jadi angka ini
   tidak boleh dipakai sebagai rasio kapasitas expert.
6. **Tier 0 belum terukur.** `cargo test -p pascal-mem --test vmm_arena` gagal
   2 dari 5 di CT ini, jadi jalur VRAM hanya diuji lewat test `#[ignore]`
   (`PASCAL_EXPERT_GPU=1 cargo test -p pascal-expert -- --ignored`).
