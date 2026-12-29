# Laporan Benchmark Produksi — pascal-infer (CT 102, Quadro P4000 sm_61)

_Ringkasan akhir per 2026-12-24. Angka mentah per eksperimen ada di
`bench/RESULTS.md` (lanjutan 1–33); dokumen ini adalah tabel final
model × sesi × t/s × VRAM × RSS untuk keputusan cutover (T8.4)._

## Rekomendasi — status terkini: CUTOVER T8.5 DIBATALKAN, ROLLBACK SELESAI (2026-12-25)

Produksi dikembalikan penuh ke `llama-swap` (keputusan pemilik: respons
model pascal-infer belum sesuai/menyamai kualitas produksi sebelumnya).
Verifikasi pemulihan: kelima model (Qwen3.6, Coder-30B, Qwen4, 1.5B,
R1-7B) 200 via LiteLLM jalur incumbent, streaming normal, VRAM 7411 MiB.
Catatan pemulihan teknis penting: `litellm_params` asli 5 model
(mengandung api_key terenkripsi strata) direstore persis dari pg_dump
pra-cutover; skrip switch/rollback kini **dilarang mengirim api_key**.
Catatan historis pra-cutover:

1. **Gate-5 di-waiver (keputusan pemilik, 2026-12-24)**: target 80 t/s
   @4 sesi dicabut. Plafon terukur build terbaru **59,5–60,1 t/s @4**
   (fixed-token 59,9), **74,4 @8**, **82,6 @16** (agregat 80+ tercapai
   di 16 sesi, bukan 4). Single-sesi **23,4–23,5 t/s** masih di bawah
   incumbent 37,3 t/s (~1,59× lebih lambat untuk 1 stream).
2. **Mode A sidecar dasar sudah ada**: dense engine sudah terintegrasi
   ke server/registry; dense kecil (<=2400 MiB estimasi) co-resident
   dengan MoE dalam pagar 7.408 MiB (uji puncak 7315 MiB) sambil MoE tetap
   streaming. Belum: attach warm <1 s, dense multi-slot/session, regrow
   pool MoE otomatis, uji 20× switch Mode B.
3. **Soak 24 jam (T8.1) lulus** (47.109 request, nol error pasca-restart,
   proteksi pause produksi bekerja 1×240 dtk) — detail di adendum bawah.

## Status gate

| Gate | Target | Status | Bukti utama |
|---|---|---|---|
| Gate-1 Kernel/FFI sm_61 | Tanpa tensor-core, parity hijau | **LULUS** | `scripts/gate1.sh` (RESULTS awal) |
| Gate-2 Loader + tokenizer | 3 model tanpa OOM; tokenizer identik | **LULUS** (tokenizer 200/200, Qwen4 120/120) | `bench/tok_parity.sh` |
| Gate-3 Dense GPU | 1.5B ≥40 t/s; 7B ≥18 t/s | **DASAR LULUS** — decode GPU 1.5B **71,1 t/s**, 7B **31,1 t/s**; parity CPU argmax 3/3; dense sudah terintegrasi ke server + Mode A sidecar; pembanding llama.cpp belum | Lanjutan 36–37 |
| Gate-4 MoE 1 sesi | Qwen4 ≥20, Qwen3.6 ≥19, Coder ≥17 t/s; VRAM ≤7424 MiB | **LULUS** ketiga model (Qwen4 kini 23,4–23,5) | Tabel di bawah |
| Gate-5 Multi-sesi | 4×≥20 t/s (≥80); 6×≥17 t/s | **WAIVER / DITUTUP** (keputusan 2026-12-24; plafon 59,5–60,1 @4; 82,6 @16) | Lanjutan 27–33, addendum |
| Gate-6 Server | 6 sesi 60 mnt tanpa crash; SSE <30 ms/token | **SEBAGIAN** — soak fungsional lulus; SSE terikat kecepatan decode (~43 ms/tok di 23,5 t/s) | Lanjutan 16–17, 24 |
| Gate-7 Sidecar | Mode A <1 s; Mode B restore <2,5 s; 20× switch | **LULUS (dasar)** — Mode A warm 0,15 dtk + regrow otomatis (7317↔7409 MiB); Mode B 20× switch lulus, restore 2,25–2,30 dtk (<2,5), sesi lintas swap identik fresh | Lanjutan 37, 41–43 |
| Gate-8 Hardening | Soak 24 h + packaging + cutover | **LULUS (T8.1–T8.4)**; T8.5 cutover belum & butuh persetujuan eksplisit | Lanjutan 24–26, addendum |

## Decode 1 sesi (ctx 512, dalam pagar 7.408 MiB internal)

| Model | t/s | Hit expert | VRAM puncak (host) |
|---|---|---|---|
| Qwen4-35B-A3B IQ3_XXS (build terbaru 2026-12-24) | **23,4–23,5** | 92,6% | 7.408 MiB |
| Qwen3.6-35B-A3B-MTP | 19,7–20,5 (sebelum lane kernel; perlu diukur ulang) | 72–74% | 7.409 MiB |
| Qwen3-Coder-30B-A3B Q3_K_XL | 16,5–20,8 (sebelum lane kernel; variansi host) | 92–93% | ≤7.408 MiB |

## Multi-sesi (Qwen4, batch lockstep, ctx 512, greedy, cache hangat, build terbaru)

| Sesi | Agregat | Per sesi | Catatan |
|---|---|---|---|
| 1 | 23,4–23,5 tok/s | 23,5 t/s | vs incumbent 37,3 (~1,59× lebih lambat) |
| 2 | 36,5 tok/s | 18,2 t/s | 128 langkah |
| 4 | **59,5–60,1 tok/s** (fixed-token 59,9) | 14,9 t/s | 256 langkah, 2 ronde A/B |
| 8 | 74,4 tok/s | 9,3 t/s | 128 langkah |
| 16 | **82,6 tok/s** | 5,2 t/s | 128 langkah; agregat ≥80 tercapai di sini |

Paritas batch vs sekuensial: **257/257 token** kedua slot pada
teacher-forcing 256 langkah (dan output baru bit-identik dengan build
sebelum overlap). VRAM tetap 7.408 MiB di semua ukuran batch.
Perjalanan build 2026-12-24 (semua default-on, fallback env tersedia):
lane kernel IQ3S/5 tipe IQ lain/Q8_0/Q4K/Q5K/Q6K (+paritas FMA
`__fmul_rn/__fadd_rn`), expert-load satu DMA slot kontigu + ring buffer
pinned, overlap pread/DMA miss dengan segmen hit di `ffn_grouped`, dan
skip `fill_hot` di loop decode (default `PASCAL_FILL_BUDGET` 0; server
tetap mengisi saat idle). Batch4 self-gen naik 45,5 → 60,1 t/s; single
20,2 → 23,5 t/s.
Profil 4 slot self-gen (sebelum skip fill): FFN grouped 7,67 dtk
(pread 1,58 + dma/sync 2,50), router 1,66, head 1,64, recproj 1,55,
inprep 1,11, ssm 0,85, attncore 0,76, recout 0,70, attnproj 0,55,
beta 0,19, probe 0,22; fill 1,03 dtk hilang setelah skip.

## Server & stabilitas

| Uji | Hasil |
|---|---|
| Soak Gate-6 60 mnt, 6 sesi | **LULUS**: 2.668 request HTTP 200, 0 error, 49.528 token; VRAM datar 7.409 MiB (60 sampel); RSS tumbuh tangga 3,85→5,50 GB mengikuti working-set expert lalu plateau |
| Chaos Fase 8 | max_tokens raksasa ter-clamp; prompt 30K → 400 bersih; 20 konkuren: 16×200 benar + 4×429 admission; kill klien SSE pulih; **kill -9 → systemd restart → sehat** |
| Temuan penting dari chaos | Prompt > konteks menyebabkan illegal-memory-access (diperbaiki: guard 400 + backstop engine); bug indeks scheduler menukar token antar-request terantre (diperbaiki, konkuren kini 16/16 benar) |
| Soak 24 jam (T8.1) | **LULUS**: 47.109 request sukses, 0 error server pasca-restart, 1.336.791 token, VRAM datar 7.411 MiB, RSS plateau 2,32 GB; pause produksi 1×240 dtk bekerja. Addendum bawah |
| Packaging (T8.3) | Unit systemd + env + README terpasang; start→healthz 3,2 dtk (warm); saat laporan ditulis service aktif hanya untuk soak |

Catatan: soak server dijalankan pada build sebelum lane kernel 2026-12-24
(model Qwen3.6, rata-rata 15,63 t/s pada 6 sesi HTTP). Kecepatan server
HTTP nyata dengan build terbaru perlu diuji ulang singkat sebelum keputusan
cutover; angka `gpu_decode` di atas adalah batas atas jalur GPU.

## Perbandingan dengan incumbent

Pada GPU yang sama, engine incumbent (`llama-swap`, Qwen3.6-35B-A3B-MTP)
terukur **37,3 t/s single-session** (tanpa MTP drafting), vs
`pascal-infer` **23,5 t/s** pada Qwen4 build terbaru (rasio ~1,59×).
Secara agregat multi-sesi `pascal-infer` melampaui angka single incumbent
mulai 4 sesi (60 t/s) dan mencapai 82,6 t/s di 16 sesi. Keunggulan
`pascal-infer` yang sudah terbukti adalah pagar VRAM keras 7.408 MiB,
registry multi-model dengan switch otomatis, admission control, dan
stabilitas soak — bukan kecepatan single-stream.

## Limitasi yang disengaja / diketahui

- **Gate-5 di-waiver 2026-12-24**: pemilik sistem memutuskan tetap pada
  plafon 7.408 MiB dan berhenti mengejar target 80 t/s @4 sesi. Plafon
  diterima pada 59,5–60,1 t/s @4 (fixed-token 59,9), 74,4 @8, 82,6 @16.
  Konsekuensi yang diterima: single-stream ~1,59× lebih lambat dari
  incumbent; SSE per token ~43 ms (> target 30 ms); Qwen4 konteks >2048
  dan model dense GPU penuh tetap di luar cakupan.
- Qwen4 konteks >2048 token ditolak (sparse indexer belum ada).
- Tools/function-calling tetap best-effort (injeksi prompt, tanpa
  grammar); `response_format json_schema` belum ditegakkan.
- Sampling kini didukung penuh (`temperature/top_p/top_k/seed`,
  terverifikasi: temp=0 ≡ greedy lama, seed reproduksibel,
  top_k=1 ≡ greedy) dengan biaya tambahan salin logits per token.
- Mode A (dense sidecar) terblokir dense GPU engine (Gate-3).

## Rekomendasi tindak lanjut

1. ~~Selesaikan soak 24 jam → matikan service → addendum laporan ini.~~ **Selesai** (soak lulus; service sudah di-disable, GPU kembali ke produksi).
2. ~~Checkpoint cutover eksplisit dengan pemilik sistem: terima
   plafon saat ini sebagai engine staging/batch, atau prioritaskan
   satu dari: (a) proyek port kernel, (b) dense GPU engine +
   Mode A, (c) prefill chunked + radix prefix.~~ **Diputuskan 2026-12-24: terima plafon, hentikan pengejaran 80 t/s @4 (waiver Gate-5).**
3. Prioritas fungsional berikutnya (bila dilanjutkan): (b) dense GPU
   engine + Mode A, (c) prefill chunked + radix prefix cache, atau
   `session_id` persisten; atau terapkan strategi routing hibrida
   (single-stream ke incumbent, multi-sesi ke pascal-inferd).
4. Sebelum cutover (T8.5, tetap butuh persetujuan eksplisit pemilik):
   jalankan uji beban HTTP singkat dengan build terbaru pada model
   produksi (Qwen3.6) dan putuskan cakupan routing/cutover.


## Adendum 2026-12-24 — Hasil soak 24 jam (T8.1)

Soak 24 jam selesai (86.395 dtk sampel terakhir, 1.440 sampel):
47.109 request sukses dari 6 worker campuran; satu-satunya
"error" tercatat soak adalah spin connection-refused selama
jendela restart deploy sampling (~60 dtk) — errors_total server
pasca-restart = 0 dan jurnal systemd 24 jam bersih. 1.336.791 token
tergenerasi (tps rata-rata 15,63 pada 6 sesi), hit-rate expert
89,8%, VRAM datar 7.411 MiB, RSS plateau 2,32 GB. Proteksi produksi
terpicu 1 kali selama 240 dtk (soak pause + unload, lalu lanjut).
Pasca-soak service di-disable; GPU 0 MiB, llama-swap sehat.

## Adendum 2026-12-24 — Waiver Gate-5 & build terbaru (lanjutan 27–33)

Keputusan pemilik sistem (2026-12-24): **plafon VRAM 7.408 MiB
dipertahankan dan target 80 t/s @4 sesi tidak lagi dikejar**. Gate-5
ditutup sebagai waiver dengan angka plafon terbaru Qwen4 ctx512:
single 23,4–23,5 t/s (hit 92,6%); 2 sesi 36,5; 4 sesi 59,5–60,1
(fixed-token 59,9); 8 sesi 74,4; 16 sesi 82,6 t/s. Paritas batch vs
sekuensial 257/257 kedua slot; output bit-identik dengan build sebelum
overlap expert-load. Tests `pascal-moe`/`pascal-kernels-ffi` hijau;
semua kernel lane baru dan overlay/overlap memiliki switch env fallback
(`PASCAL_LANE_*=0`, `PASCAL_OVERLAP_LOAD=0`, `PASCAL_FILL_BUDGET`).
Service `pascal-inferd` tetap disabled; GPU kembali ke produksi
(0 MiB); tidak ada perubahan pada konfigurasi LiteLLM/llama-swap.


## Adendum 2026-12-24 — Sesi persisten `session_id` + determinisme server

`pascal-inferd` kini mendukung `session_id` persisten di
`/v1/chat/completions` dan `/v1/completions` (meta + blob `park_session`
di `PASCAL_SESSIONS_DIR`, resume prefix token, guard 409 untuk sesi
berjalan, fallback aman untuk berkas rusak, lintas restart). E2E Qwen4
ctx512: output greedy turn ke-2 yang di-resume identik dengan request
fresh; uji lintas restart identik. Catatan: blob KV penuh per sesi
±72 MB (ctx512 Qwen4) — perlu manajemen disk.

Temuan koreksi: server default kini **mematikan CPU tail** expert
non-cache (`PASCAL_ENABLE_CPU_TAIL=1` untuk opt-in) karena urutan
penjumlahan CPU vs GPU membuat token greedy bergantung state cache
(fresh1 ≠ fresh2). Semua benchmark `gpu_decode` sebelumnya memakai
`PASCAL_NO_CPU_TAIL=1`; soak server lama (Qwen3.6) berjalan dengan CPU
tail aktif sehingga angka tps-nya tidak langsung sebanding.

Validasi HTTP singkat Qwen3.6 ctx2048 slots4 (build terbaru, greedy):
warmup dingin 15,76 dtk/64 tok; single 5,76 tok/s; 4 worker × 2 req
(48 tok): 10,04 tok/s agregat, 8/8 200; stream 64 tok ~6,94 dtk; hit
expert 87,8%. Variasi load host/page-cache besar; sebelum cutover tetap
perlu uji beban/soak yang lebih panjang pada build ini.


## Adendum 2026-12-24 (lanjutan) — Prefix cache otomatis & PSKP2

`ParkedSession` kini format PSKP2 (hanya halaman KV terpakai; state
SSM/PLE penuh) — blob sesi Qwen4 ctx512 23 token 72,08→66,51 MB
(didominasi state SSM). Server menambah **prefix cache KV otomatis**
(host RAM, LRU, `PASCAL_PREFIX_CACHE_MB` default 256 MB, `0` off,
`PASCAL_PREFIX_CACHE_MIN_TOKENS` 8): request tanpa `session_id` yang
promptnya berawalan snapshot tersimpan me-restore KV dan memproses delta,
output greedy identik dengan fresh (diuji raw-token & chat multi-turn),
dengan metrik `pascal_prefix_cache_*` di /metrics dan /v1/stats. Tidak
menambah pemakaian VRAM; anggaran 256 MB ≈ 3 snapshot Qwen4.


## Adendum 2026-12-24 (lanjutan 36) — Dense GPU engine (Gate-3 core)

Modul `pascal-moe/src/dense_gpu.rs` + `dense_decode`: decode GPU dense
Qwen2/Qwen2.5 (Q8_0/Q4_K/Q6_K, bias QKV, RoPE NeoX, KV Q8_0 paged,
SwiGLU) — target kecepatan Gate-3 terlampaui: **1.5B Q8_0 71,1 t/s**
(≥40) dan **7B Q4_K_M 31,1 t/s** (≥18), VRAM ~1,8/4,5 GiB. Paritas CPU
Qwen2Dense 3 token: argmax 3/3, cosine 0,9988–0,9997. Teks prompt
koheren. Belum: integrasi server/registry, Mode A co-resident sidecar,
chunked/batched prefill compute, pembanding llama.cpp, Qwen4 sparse
indexer >2048.


## Adendum 2026-12-24 (lanjutan 37) — Integrasi dense ke server + Mode A sidecar

Server memilih backend dense (`DenseGpuModel`, arch qwen2) atau MoE
(`GpuModel`) per model; registry memindai model dense kecil (estimasi
<=2400 MiB) sebagai sidecar Mode A dan menyisihkan `PASCAL_VRAM_RESERVE_MB`
(1920 MiB untuk Qwen2.5-Coder-1.5B ctx512) dari pagar 7.408 MiB dengan
memangkas pool expert MoE. Uji E2E: Qwen4 streaming 64 token tetap jalan
(200 + [DONE]) sementara dense sidecar menjawab "Hello!"; kedua model
loaded=true; puncak `nvidia-smi` **7315 MiB**; unload dense menurunkan
VRAM ke 5489 MiB dan Qwen4 tetap melayani; reload co-resident lagi.
Batasan: dense 1 slot/serialize, `session_id` dense 400, prefix cache
dense belum ada, pool MoE belum regrow otomatis, Mode B 20× switch belum.


## Adendum 2026-12-24 (lanjutan 38) — Chunked/batched prefill (dense)

Dense engine kini punya `prefill(tokens, start)` chunk ≤4 token dengan
matmul m_rows>1 + `kv_quantize_at` batch; server dense memakai prefill
untuk semua token prompt kecuali token terakhir. Bit-identik dengan
token-demi-token (`max_abs logits = 0`). Prefill 120 token: 1.5B 0,567 dtk
(~3× vs token-demi-token), 7B 1,580 dtk (~2,5×). Prompt panjang lewat
HTTP dense 0,59 dtk. MoE belum chunked/batched prefill.


## Adendum 2026-12-24 (lanjutan 39) — Dense session_id & prefix cache + PDKP1

Dense engine kini mendukung park/restore KV (format PDKP1, blob 12 token
ctx512 = 487 KB) sehingga `session_id` persisten dan prefix cache otomatis
aktif untuk model dense (resume lintas restart identik fresh; multi-turn
cache-on == cache-off). Dense tetap 1 slot aktif/serialize.


## Adendum 2026-12-24 (lanjutan 40) — Dense multi-slot/batched decode

Dense engine mendukung beberapa slot (`open_with_slots`) dan decode batch
antar-slot (`decode_batch_slots`, chunk ≤4 matmul m_rows>1, KV/attention
per slot); server tidak lagi memaksa dense 1 slot. Dua request dense
konkuren 200+benar dalam 0,25 dtk; paritas batch vs per-slot max_abs
logits = 0. Dense session/prefix & Mode A tetap lulus.


## Adendum 2026-12-24 (lanjutan 41) — Mode A warm attach (preload sidecar)

Sidecar dense kecil di-preload saat startup (default ON,
PASCAL_SIDECAR_PRELOAD=0 untuk off) memakai reserve VRAM yang sama;
startup 3,77 dtk sampai healthz, request dense pertama saat MoE streaming
0,154 dtk (<1 dtk), puncak 7319 MiB (<=7424). Sisa: regrow pool MoE
setelah unload sidecar dan Mode B 20x switch.


## Adendum 2026-12-24 (lanjutan 42) — Mode A regrow pool MoE otomatis

Unload dense sidecar (tanpa dense lain) memicu MoE memulihkan pool expert
ke pagar penuh (2833 -> 4753 MiB; VRAM 7317 -> 7409/7408 MiB); grow
ditunda otomatis bila MoE sedang streaming. Reload dense men-shrink MoE
kembali ke reserve 1920 MiB (4753 -> 2833 MiB); kedua model tetap
co-resident dalam pagar. Mode B 20x switch masih backlog.


## Adendum 2026-12-24 (lanjutan 43) — Mode B 20× switch teruji

Qwen4 ctx512 + dense 7B DeepSeek Q4_K_M ctx512: 10 siklus A→B→A = 20
switch sukses tanpa crash; A→B load dense 7B 4,1–4,3 dtk; B→A + restore
sesi parkir + 2 token **2,25–2,30 dtk (<2,5 dtk)**; output identik fresh;
log resume 10/10. Mode A warm+regrow dan Mode B dasar kini lulus; catatan
sesi 12K token/3 user paralel belum diuji (ctx registry masih 512–2048).


## Adendum 2026-12-24 (lanjutan 44) — Validasi soak HTTP pra-cutover & backlog terukur

Soak HTTP build terbaru Qwen3.6 slots6 ctx2048 (180 dtk, 6 worker chat):
144/144 HTTP 200, 0 error, 3.132 token, 16,84 tok/s agregat, VRAM datar
7.409 MiB (37 sampel, <=7.424), RSS 540->731 MiB, hit expert 90,2%.
Prefix cache 256 MiB berisi 4 snapshot (254 MiB) tanpa hit pada prompt
pendek acak.

Sisa item fungsional didokumentasikan dengan angka/rancangan di
`docs/BACKLOG-MOE-PREFILL-QWEN4-SPARSE.md`: MoE chunked prefill (baseline
Qwen4 TTFT 32/64/128 token = 2,01/3,03/6,27 dtk; rekomendasi
prefill_chunk layer-major + loop SSM/PLE + grouped expert) dan Qwen4
sparse >2048 (metadata indexer 4 head×128 top_k 2048, 44 tensor ±29 MB,
port kernel QSA dari atomic-engine). Batas 2048 tetap 400 bersih.

Rekomendasi cutover tetap **belum** (butuh persetujuan eksplisit; single
stream ~1,59× incumbent; Mode A hanya sidecar dense kecil; MoE chunked
prefill & Qwen4 >2048 backlog).


## Adendum 2026-12-24 (lanjutan 45) — MoE chunked/batched prefill selesai

`GpuModel::prefill(slot, tokens, start)` chunk ≤4 kini aktif untuk semua
model MoE (Qwen4/Qwen3.6/Coder) dan server memakainya untuk prompt[..len-1]
pada semua backend. Paritas vs token-demi-token: argmax sama, max_abs
logits **0,000000** ketiga model. TTFT HTTP Qwen4 ctx512 prompt 32/64/128
token turun dari 2,01/3,03/6,27 dtk menjadi **1,22/1,93/3,74 dtk**
(+57–68%). Session resume & prefix cache tetap lulus.


## Adendum 2026-12-24 (lanjutan 46) — Re-soak HTTP setelah MoE prefill

Build terbaru `a1edfd1` (MoE chunked prefill aktif) diuji soak HTTP ulang
Qwen3.6 slots6 ctx2048 120 dtk 6 worker: 102/102 HTTP 200, 0 error,
2.232 token, 17,76 tok/s agregat, VRAM datar 7.409 MiB (25 sampel),
RSS 540->731 MiB, hit expert 90,5%. Tidak ada regresi fungsional/VRAM.


## Adendum 2026-12-24 (lanjutan 47) — Qwen4 sparse attention >2048

Qwen4 kini menerima `ctx > 2048` memakai QSA indexer (4 head ×128,
top_k=2048, idx_block=4): dense eksak sampai 2051 token, setelahnya
pool blok + skor top-k + kernel sparse attention baru
(`pascal_qsa_attn_decode_f32`). Kompatibilitas dense ctx2048 vs 2056:
max_abs logits 0,000000. Uji sparse ctx2060 (pos2051/2052) finite,
0,063/0,082 dtk; HTTP prompt 2052 token → 200 dalam 93,68 dtk. Paritas
terhadap referensi atomic-engine dan optimasi prefill long-context masih
backlog. Batas 400 lama sudah dibuka untuk Qwen4.


## Adendum 2026-12-24 (lanjutan 48) — QSA fused D2H & POST /v1/vram

QSA kini memfusikan dua proyeksi indexer + satu D2H per layer (tanpa
regresi; dense compat max_abs 0). Endpoint baru `POST /v1/vram`
(grow/release pool expert dalam pagar 7.408 MiB) teruji: VRAM
7317→5489→7409 MiB; dense 400; not-loaded 404; MoE tetap melayani.


## Adendum 2026-12-24 (lanjutan 49) — json_schema enforcement + chaos + regresi

`response_format json_schema` kini ditegakkan (validator subset; pelanggaran
-> error terstruktur schema_violations). Chaos tambahan lulus: session saat
streaming, /v1/vram grow saat streaming (deferred), prefix budget kecil,
unload sidecar saat streaming + regrow otomatis. Regresi penuh: tests hijau,
dense session/modea/soak ulang ALL PASS. Status cutover tetap belum
(menunggu persetujuan eksplisit pemilik).


## Adendum 2026-12-25 (lanjutan 50) — CUTOVER T8.5 DIEKSEKUSI (DIBATALKAN, lihat lanjutan 51)

Persetujuan pemilik diterima; eksekusi saat GPU idle + tanpa traffic
(spend-log 7 hari kosong). Yang berubah: api_base 5 model di DB LiteLLM
(PATCH partial; cost/rpm/team utuh) -> http://172.19.0.1:18100/v1;
systemd pascal-inferd aktif (registry 5 model, pool MoE 4643 MiB penuh);
UFW allow 18100 di bridge ai-net; Prometheus job pascal_inferd up; bug
SSE (chunk final finish_reason) ditemukan oleh klien ketat LiteLLM dan
diperbaiki saat cutover. Verifikasi: non-stream/stream/Mode B switch
(1.5B 2 dtk, kembali 9 dtk termasuk retry anti-thrash)/burst 8/8/VRAM
datar 7411 MiB/RSS 968 MB. Rollback teruji < 1 menit (skrip PATCH balik
+ disable service; llama-swap auto-load). Batasan: 15 model eksotik
gagal selama pascal pegang GPU; single-stream ~1,6x incumbent;
session_id tidak tembus LiteLLM (drop_params).


## Adendum 2026-12-25 (lanjutan 51) — ROLLBACK CUTOVER (produksi pulih)

Keputusan pemilik untuk membatalkan cutover dieksekusi: api_base 5 model
kembali ke llama-swap; pascal-inferd disable+inactive (GPU 0 MiB);
`litellm_params` asli (tanpa api_key) direstore dari pg_dump
pra-cutover + restart litellm; skrip switch/rollback diperbarui agar
tidak pernah mengirim api_key. Verifikasi: 5/5 model 200 via LiteLLM
(incumbent), streaming normal, 0 WARN baru; VRAM 7411 MiB. Status
cutover: **DIBATALKAN**; pascal-infer kembali ke mode staging :18100.
