# 11 — Rencana Ganti Penuh Engine ke Mullama (pengganti llama-swap + Strata + Atomic)

Status: **RENCANA** — menunggu keputusan pemilik per fase (disusun 2026-12-26
dari seluruh bukti sesi F0–F5, trial vLLM, dan trial mullama lanjutan 70).
Dokumen ini adalah rencana; tidak ada perubahan produksi yang dilakukan
oleh dokumen ini sendiri.

## 1. Tujuan & batasan yang diakui sejak awal

Tujuan pemilik: satu engine (mullama) menggantikan semua engine yang ada,
dengan multi-session dan multi-user tetap berjalan, dan ambang
per-request ≥10 t/s.

Batasan fisik yang tidak bisa dinegosiasi di kartu 8 GB ini:

- Mullama adalah **llama.cpp** (fork `local-llm-net/llama.cpp` cabang
  `mullama-parity`) — kernel yang sama dengan `llama-server` incumbent.
  Ia bukan engine baru yang lebih cepat; nilai tambahnya adalah daemon:
  context-pool per model, multi-residency dengan eviction LRU,
  manajemen model, dan API OpenAI/Ollama dalam satu proses.
- Daemon mullama **tidak mengekspos `--cpu-moe`/moe-cache** (terverifikasi
  dari source: hanya field tak terpakai di `sys.rs`; tidak ada di
  ModelParams/config daemon). MoE besar karenanya hanya bisa
  partial-offload per-layer (`gpu_layers` per-load tersedia).
- Backend khusus yang hari ini memberi kecepatan MoE tidak punya padanan
  di mullama: Strata (Qwen3.6 37 t/s, Inkling) dan Atomic (Qwen4exp).

## 2. Matriks migrasi per model (21 model LiteLLM)

Kolom "jalur mullama" adalah perkiraan jujur dari bukti yang ada;
Phase 0 di bawah wajib membuktikan baris yang ditandai *verify*.

| Model | Engine hari ini | Jalur mullama | Ekspektasi |
|---|---|---|---|
| Qwen2.5-Coder-1.5B | llama.cpp p2 | native, full GPU | sama cepat (±62 t/s) |
| DeepSeek-R1-7B | llama.cpp p2 | native, full GPU | sama |
| Qwen2.5-Coder-7B | llama.cpp p2 (belum di LiteLLM) | native, full GPU | sama (perlu pendaftaran LiteLLM) |
| Qwen3.5-4B, Spark-X2.6 | llama.cpp p4/p2 | native (`qwen35`) | sama (kernel sama persis) |
| DeepSeek-V4-Pro-9B, Ornith-1.5 | llama.cpp p2 | native (`qwen35`) | sama |
| LFM3, LFM3-Omni | llama.cpp p2 | *verify* (`lfm3` di fork) | sama bila didukung |
| Qwen3-VL-4B (+Thinking) | llama.cpp p2 no-mmproj | *verify* (`qwen3vl` teks) | sama bila teks jalan |
| LFM2.5-24B (MoE) | llama.cpp cpu-moe | partial layers / tanpa cpu-moe | **turun** — ukur di Phase 0 |
| gpt-oss-20b (MoE) | llama.cpp cpu-moe | partial layers | **turun** — ukur |
| gemma-4-26B (MoE) | llama.cpp cpu-moe | partial layers | **turun** — ukur |
| Qwen3-VL-30B (MoE) | llama.cpp cpu-moe | partial layers | **turun** — ukur |
| Qwen3-Coder-30B (MoE) | llama.cpp cpu-moe p2 | partial layers | **turun** dari 35–40 t/s agregat |
| Qwen3.6-35B-A3B | **Strata** 37 t/s | partial layers terukur 9,2 t/s @ngl12 | **turun besar** — keputusan sadar pemilik |
| Qwen4-35B-A3B (+Unc.) | **Atomic** 25–45 t/s | *verify* (`qwen4exp` di fork belum terbukti) | kemungkinan **tidak jalan** |
| Inkling-2-Mini (+IQ2) | **Strata** | *verify* (`inkling2_loop` ada di registry fork, llama.cpp b12600+) | belum teruji |
| Qwen3.8-27B, Ternary-27B | llama.cpp tight/ngl36 | partial layers | tetap lambat (sama-sama terikat CPU) |

## 3. Arsitektur target

```
User (per key/team, cap F3 tetap) ──► LiteLLM :4000 (tidak berubah)
                                            │  api_base per model →
                                            ▼
                                   Mullama daemon (satu proses)
                                   ├─ registry model (alias/path GGUF lokal)
                                   ├─ per-model: gpu_layers, context_size,
                                   │  context_pool_size (slot sesi)
                                   ├─ LRU eviction saat tekanan VRAM
                                   └─ /metrics Prometheus (sudah ada di mullama)
```

Keputusan konfigurasi yang harus diambil di Phase 0–1:

- **Satu daemon vs dua**: satu daemon menyederhanakan operasi tetapi
  `gpu_layers`/context-pool bersifat global-ish per load; dua daemon
  (port berbeda, LiteLLM route per model ke daemon yang tepat) memberi
  isolasi VRAM per kelompok model dengan harga dua proses. Rekomendasi
  rencana: **satu daemon** dulu, ukur eviction; pecah bila perlu.
- **Residency sets**: VRAM bukan dialokasikan per-model secara statis di
  mullama — ia memuat sampai tekanan lalu evict LRU. Untuk profil
  latensi yang dapat diprediksi, kelompok model populer harus selalu
  muat bersamaan: set awal yang terukur muat adalah
  {1.5B (ctx4096) + R1-7B (ctx4096)} = 7795 MiB. Set MoE-besar tidak
  pernah muat bersama model lain — perilakunya menjadi seperti
  llama-swap (muat-saat-diminta, evict yang lain) dengan biaya load
  ulang yang harus diukur per model.
- **CPU threading**: pool konteks × threads/core — source mullama sendiri
  memperingatkan oversubscription (`N contexts × n_threads` menenggelamkan
  CPU). Di CT 4 vCPU, setting awal yang waras: threads=2, pool=2–4,
  divalidasi di semua uji konkurensi.

## 4. Fase eksekusi (masing-masing dengan gate + rollback)

Semua fase memakai harness karakterisasi yang sama (prompt kanonik
F5-0, metrik per-request, ambang ≥10 t/s) dan pola backup yang sudah
terbukti (dump `LiteLLM_ProxyModelTable` + PATCH api_base per model;
llama-swap config tidak disentuh sampai fase terakhir).

- **Phase 0 — verifikasi kemampuan fork** (staging, tanpa menyentuh
  routing produksi): load-test tiap arsitektur `*verify*` di atas di
  binary rilis resmi (qwen4exp, inkling2, lfm3, qwen3vl-teks,
  spark2_5); ukur MoE partial-offload untuk Qwen3.6/Coder-30B/gemma/
  gpt-oss/LFM2.5 pada beberapa titik gpu_layers. Output: matriks
  final "jalan / tidak / kecepatan" per model. Gate: tidak ada model
  yang diklaim bisa migrasi tanpa baris ukur ini.
- **Phase 1 — pilot subset kecil**: daemon mullama staging melayani
  {1.5B, R1-7B} (sudah terbukti bersamaan); LiteLLM route kedua model
  dialihkan; uji Open WebUI + konkurensi 4-user campuran; gerbang:
  per-user ≥10 t/s pada 2+2, nol 5xx, VRAM ≤7900 MiB.
- **Phase 2 — gelombang dense**: model dense llama.cpp-native
  (Qwen3.5-4B, Spark, V4-Pro, Ornith, Coder-7B, LFM3 bila lulus
  Phase 0) dimigrasi per model dengan karakterisasi sebelum/sesudah.
  Daemon yang sama atau kedua — diputuskan dari data eviction Phase 1.
- **Phase 3 — gelombang MoE llama.cpp**: Coder-30B, gemma-4, gpt-oss,
  LFM2.5, VL-30B dengan gpu_layers hasil Phase 0; gerbang per model
  ≥10 t/s pada 1 sesi dan tidak ada regresi kualitas (harness F5).
  Model yang gagal gerbang tetap di llama-swap (daemon lama belum
  dimatikan — penggantian penuh hanya terjadi bila semua baris lulus).
- **Phase 4 — model khusus**: Qwen3.6 (Strata→mullama partial) dan
  Qwen4/Inkling hanya bila Phase 0 membuktikan jalan **dan** pemilik
  menyetujui penurunan kecepatan tertulis per model. Bila Qwen4exp
  tidak didukung fork, jalur ini berhenti di Atomic — dinyatakan
  eksplisit, bukan disembunyikan.
- **Phase 5 — dekomisioning**: bila dan hanya bila Phase 1–4 lulus
  untuk seluruh katalog yang ditargetkan: llama-swap + container
  Strata/Atomic dimatikan, mullama dijadikan layanan systemd dengan
  registry final, backup config lama disimpan. Rollback di fase mana
  pun langkah ini = kembalikan api_base dari dump F5b (terbukti <1 mnt).

## 5. Kapasitas yang ditargetkan (dari hitungan lanjutan 73)

- Skenario pilot (1.5B+R1 bersamaan): 4 slot generate, ±10 t/s per-user
  pada campuran penuh → ±6–7 user online berkelanjutan.
- Skenario dense penuh (satu model dense residen, pool 4): setara
  profil incumbent F2 (±22 t/s per-user pada 4 sesi) karena kernel sama.
- MoE besar: kapasitas ditentukan hasil ukur Phase 0/3 per model;
  ekspektasi jujurnya di bawah Strata/Atomic hari ini — inilah harga
  utama "satu engine untuk semua" dan harus disetujui sadar oleh pemilik
  per model, bukan diterima diam-diam.

## 6. Risiko utama

1. **Fork drift**: mullama mengikat fork llama.cpp-nya sendiri
   (`mullama-parity`); pembaruan upstream dan perbaikan kernel tidak
   mengalir otomatis — biaya pemeliharaan nyata yang harus dihitung.
2. **Eviction tak terduga**: LRU di bawah tekanan VRAM dapat meng-evict
   model yang sedang hangat di tengah sesi panjang; mitigasi: residency
   set sadar-budget per fase, bukan mengandalkan eviction.
3. **Thread oversubscription**: pool besar × threads default dapat
   melumpuhkan CPU 4-core (peringatan dari source mereka sendiri);
   semua uji konkurensi wajib memakai setting threads final.
4. **Kematangan daemon**: proyek muda (v0.5.x); CLI/dev UX masih kasar
   (teramati: loop auto-start daemon saat smoke test). Perlu hardening
   operasional (systemd unit, log rotation, healthcheck) sebelum prod.
