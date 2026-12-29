> **Historical design document (December 2025, Indonesian body).** Predates the production architecture in docs/10-12; retained for provenance. Current documentation: README.md and docs/10-12.

# 09 — Decode, KV paging 32 token, dan baseline t/s (T3.3 + T3.4)

Dokumen ini mencatat apa yang benar-benar dijalankan oleh jalur decode
`pascal-models`, batas kebenarannya, dan angka baseline yang terukur di CT 102.

## 1. Perbaikan KV cache: dari satu slot menjadi per layer

`crates/pascal-models/src/dense.rs` (T3.1) menulis KV dengan

```rust
let dst = (head * kv.kv_cap + start + t) * hd;
```

tanpa komponen layer, sementara `KvCache::new` mengalokasi hanya
`n_kv_heads * kv_cap * head_dim`. Akibatnya setiap layer menimpa slot yang sama,
dan `forward()` hanya benar bila dipanggil **sekali** untuk seluruh prefix
(`start == 0`). Decode inkremental (1 token per langkah, `start = past`) akan
membaca KV milik layer lain dan menghasilkan teks yang menyimpang dari greedy
referensi.

Perbaikan (disetujui sebagai bagian T3.3):

1. `KvCache::new`: `n = cfg.n_layers * cfg.n_kv_heads * kv_cap * cfg.head_dim`.
2. Offset tulis: `dst = ((l * cfg.n_kv_heads + head) * kv.kv_cap + start + t) * hd`.
3. Atensi membaca slice layer: `&kv.k[layer_base..]` dengan
   `layer_base = l * cfg.n_kv_heads * kv.kv_cap * hd`.

Biaya memori: 1.5B (28 layer, 2 KV head, head_dim 128) pada 256 posisi =
28 × 2 × 256 × 128 × 4 B × 2 (K dan V) ≈ **15 MiB**; 7B (28 layer, 4 KV head,
head_dim 128) ≈ **29 MiB** pada 256 posisi. Tidak ada perubahan API.

## 2. `kv_page.rs` — arena KV berpaging 32 token

```
PAGE_TOKENS = 32
```

Satu halaman fisik menyimpan `PAGE_TOKENS` posisi untuk **semua** layer dan
**semua** KV head:

```
k[page][layer][row][kv_dim]
```

Layout ini dipilih supaya alamat `(layer, halaman)` tetap satu blok
bersambung, sehingga nanti bisa dipetakan langsung ke
`pascal_mem::VmmArena` (`ArenaRole::Kv`) sebagai satu `map_chunk` per halaman —
tanpa mengubah aritmetika indeks di jalur komputasi.

Setiap sesi punya *page table* logis → fisik (`SesiKv::pages`). Halaman
dialokasikan *lazy* saat token pertama sebuah halaman ditulis, jadi sesi pendek
tidak memakan halaman penuh. `close_session` mengembalikan halaman ke daftar
bebas; `stats().halaman_terpakai` menghitung halaman yang benar-benar dipakai.

`Penyimpanan::Vram` sengaja **ditolak** dengan pesan jelas: `pascal-models`
belum bergantung pada `pascal-mem`, jadi memetakan arena VRAM dari crate ini
akan menipu. Jalur GPU (worker lain) yang akan memakai `Penyimpanan::Vram`
setelah `pascal-mem` masuk sebagai dependensi.

## 3. `decode.rs` — decode loop

`Decoder::generate(sesi, prompt, maks_token, suhu, seed)`:

1. prefill: satu `forward(prompt, slot, 0, false)`;
2. untuk setiap token berikutnya: `sample` (`argmax` bila `suhu == 0.0`,
   sampling kumulatif xorshift64* deterministik bila `suhu > 0`) lalu
   `forward(&[token_baru], slot, past, false)` — **inkremental**, satu token
   per langkah, membaca KV seluruh layer dari slot;
3. setiap posisi yang selesai dihitung dicatat ke `PagedKv` (semua layer).

Sesi harus kosong (`past_len == 0`) karena `SesiKv` hanya menyimpan page table,
bukan riwayat token. Permintaan decode lanjutan pada sesi berisi ditolak dengan
pesan jelas alih-alih diam-diam menghasilkan KV tak konsisten.

### Keterbatasan yang jujur

- `PagedKv` saat ini adalah **bayangan** KV: sumber komputasi tetap slot
  `KvCache` (f32 kontigu). Arena paging menyediakan alamat per
  `(layer, halaman)` yang akan dipakai jalur GPU; ia bukan pengganti slot
  komputasi pada jalur CPU.
- Biaya decode tinggi karena `forward` **mendequant ulang setiap tensor pada
  setiap panggilan**. Ini sumber utama 0,2 t/s pada 7B, bukan atensi.

## 4. Baseline terukur (CPU f32, `--release`)

Jalankan `bench/bench_tps.sh` (3 ulangan, median). Angka lengkap ada di
`bench/RESULTS.md` bagian "Fase 3 — Decode, KV paging, dan t/s" dan
`bench/tps.json`.

Ringkas: prefill puluhan t/s untuk 1,5B dan satuan t/s untuk 7B; decode
**0,2–1 t/s**. Ini baseline CPU murni. Target ≥ 20 t/s bukan target jalur ini:
jalur GPU (kernel dp4a/Q8_0) + MoE adalah prasyaratnya.

## 5. Reproduksi

```bash
# 1) uji paging murni (cepat)
cargo test -p pascal-models --test decode_kv

# 2) DoD determinisme 128 token (butuh GGUF 1,5B, belasan menit CPU)
cargo test -p pascal-models --release --test decode_kv -- --ignored --nocapture

# 3) bench t/s
bench/bench_tps.sh                     # 1.5B + 7B, 3 ulangan
bench/bench_tps.sh --model 1.5b --tokens 32 --ulang 3
```
