# 12 — Rencana Run Production Engine `pascal-infer` di CT 102 `llm-core`

Status: **Fase 0–2 dieksekusi 2026-12-28 atas persetujuan pemilik (tanpa soak;
verifikasi fungsional sebagai gantinya); Tier 1+2 terpromosi, Tier 3 (Spark/LFM3 kemudian terpromosi) menunggu
keputusan eksplisit per-model untuk sisanya.** Lihat catatan eksekusi di §10. Dokumen ini adalah tindak lanjut keputusan F5b (RESULTS
lanjutan 67) dan desain `docs/10` (pendekatan terpilih C); ia tidak
menggantikan gate per-fase `docs/06`.

## 1. Tujuan, prinsip, dan batas yang diakui sejak awal

Tujuan: menjadikan `pascal-inferd` engine produksi untuk model-model yang
sudah terbukti di staging (16 model) **tanpa big-bang cutover**, dengan
keuntungan terukur yang sudah dibuktikan sesi-sesi sebelumnya:
multi-user semodel yang sesungguhnya (pascal 4-konkurensi 1.5B:
36 t/s/user vs mullama 16,5 — RESULTS 83) dan cakupan arsitektur terluas
di GPU `sm_61` ini.

Prinsip yang tidak ditawar (berasal dari insiden F5b, bukan teori):

1. **Tidak ada promosi tanpa arbiter lintas-engine yang bekerja.** Trial
   F5b membuktikan: 1.5B pascal residen (5269 MiB) membuat request
   Qwen3.6 via llama-swap gagal HTTP 500 setelah ±60 dtk, dan sebaliknya.
   `POST /admin/unload` pascal bekerja manual, tetapi tidak ada yang
   memicunya otomatis per-request.
2. **Per-model, bukan per-engine.** Setiap model dipromosikan sendiri,
   dengan gate angka dan rollback per-model (`ops/cutover-switch-models.sh`
   dan `ops/rollback-cutover.sh` sudah mendukung daftar model sebagai
   argumen; rollback penuh < 1 menit + auto-load llama-swap).
3. **Setiap fase ditutup hanya bila gate-nya lulus dengan angka** yang
   dicatat di `bench/RESULTS.md`, dan drill rollback benar-benar dijalankan.
4. **Incumbent tetap jalan** untuk model di luar registry pascal dan
   sebagai jalur rollback; tidak ada penghapusan konfigurasi llama-swap.

## 2. State saat ini (CT 102, 2026-12-28)

- Jalur produksi: LiteLLM (`:4000`, 21 model) → llama-swap (`:8080`).
  `pascal-inferd` systemd `disabled/inactive` (sejak rollback T8.5/F5b);
  unit siap di `ops/systemd/pascal-inferd.service` (`Restart=always`,
  bind `172.19.0.1:18100`, `TimeoutStartSec=300`).
- Registry staging pascal (`ops/models.json`): **16 model**, semuanya
  sudah melewati karakterisasi F5 vs incumbent (RESULTS 74–85):
  Qwen3.6-35B-A3B, Qwen3-Coder-30B, Qwen4-35B-A3B, Qwen2.5-Coder-1.5B/7B,
  DeepSeek-R1-7B, Qwen3.5-4B, DeepSeek-V4-Pro-Qwen3.5, Ornith-1.5,
  Qwen3-VL-4B/30B-A3B, Gemma-4-26B-A4B, gpt-oss-20b, LFM3,
  LFM2.5-24B-A2B, Spark-X2.6.
- Irisan katalog LiteLLM ∩ registry = **15 nama**, dengan satu pemetaan
  nama yang wajib ditangani eksplisit (lihat §3). Di luar pascal:
  LFM3-Omni-2B, Qwen3.8-27B, Ternary-Bonsai-27B, Qwen3-VL-4B-Thinking,
  Inkling-2-Mini + Inkling-2-Mini-IQ2 (entri katalognya masih ada,
  back-end-nya sudah tidak sehat — `api_base` IQ2 kosong — dan pemilik
  menyatakan model Inkling sudah dihapus; keputusan pembersihan katalog
  ada di §7). Pascal-only: Qwen2.5-Coder-7B (belum terdaftar di LiteLLM).
- Aset yang sudah ada dan teruji: skrip cutover/rollback T8.5 (PATCH
  `api_base` per model, nama model tidak berubah), backup DB F5b di
  `ops/f5b-backup-20261226/`, `/admin/unload` pascal, anti-thrash
  `PASCAL_MIN_DWELL_MS`, sesi persisten `session_id`, prefix-cache,
  metrik `/metrics`.
- Yang **belum** ada: (a) arbiter lintas-engine (shim yang meng-unload
  llama-swap sebelum forward ke pascal + auto-unload idle di pascal),
  (b) pemetaan nama LFM2.5, (c) registrasi LiteLLM untuk Qwen2.5-Coder-7B.

## 3. Pemetaan nama (wajib beres sebelum Fase 2)

LiteLLM memanggil pascal dengan `model` = nama yang disetel skrip cutover.
Pascal me-route berdasarkan `id` registry. Tabelnya:

| LiteLLM `model_name` | `litellm_params.model` hari ini | `id` registry pascal | Aksi |
|---|---|---|---|
| LFM2.5-24B | LFM2.5-24B | **LFM2.5-24B-A2B** | Tambah alias di registry pascal **atau** parameterkan skrip cutover dengan peta nama |
| Gemma-4-26B-A4B | gemma-4-26B-A4B | Gemma-4-26B-A4B | Skrip menyetel `model` = `model_name` → cocok |
| Ornith-1.5 | openai/Ornith-1.5 | Ornith-1.5 | Skrip menyetel `model` = `model_name` → cocok |
| 13 model lain | == nama LiteLLM | == nama LiteLLM | Langsung cocok |
| — (tidak ada) | — | Qwen2.5-Coder-7B | Registrasi model baru di LiteLLM (pola F3: provider `openai/Qwen2.5-Coder-7B`, `api_base` llama-swap dulu, PATCH saat promosi) |

Verifikasi tiap baris = request probe via LiteLLM setelah PATCH
mengembalikan HTTP 200 + konten benar (bukan sekadar `api_base` berubah —
skrip T8.5 sudah memverifikasi ini, pertahankan).

## 4. Pendekatan yang dipertimbangkan

### A. Pascal primary untuk subset registry + arbiter dua sisi (direkomendasikan)

Arbiter = shim proxy kecil di depan route pascal (atau middleware di
pascal-inferd sendiri) yang, sebelum memuat model pascal, meng-unload
model llama-swap via `POST /api/models/unload`; ditambah **auto-unload
idle di pascal** (bebaskan VRAM setelah N detik tanpa request, agar
model llama-swap bisa termuat lagi). Komponen baru yang perlu dibangun
dan diuji tersendiri — inilah satu-satunya blocker struktural.

- Kelebihan: semua 21 model katalog tetap tersedia; konkurensi semodel
  pascal penuh; Qwen3.6 dkk. bisa dipromosikan tanpa mengorbankan model
  eksotik.
- Kekurangan: komponen produksi baru; switch lintas-engine berharga
  ±60–90 dtk (load model) sehingga dwell minimum wajib agresif
  (anti-thrash per-engine digabung, lihat Fase 1).

### B. Pascal primary subset, model llama-swap-only tidak tersedia selama pascal residen

Desain T8.5 asli: promosikan juga model default (Qwen3.6) agar pascal
menjadi engine utama; 6 model di luar registry tidak bisa dilayani
selama pascal memegang GPU.

- Kelebihan: tanpa komponen baru; skrip yang ada langsung dipakai.
- Kekurangan: regresi ketersediaan yang terlihat pengguna; setiap
  request model eksotik saat pascal residen = HTTP 500 (terbukti F5b),
  bukan antre — kecuali operator meng-unload manual. Hanya dapat
  diterima bila pemilik memutuskan 6 model itu memang boleh hilang
  dari layanan aktif.

### C. Tetap incumbent penuh sampai arbiter ada

Pascal tetap staging; promosi per-model ditunda sampai Fase 1 selesai.

- Ini sebenarnya **keadaan saat ini** dan posisi aman default bila
  Fase 0/1 tidak dikerjakan. Bukan strategi akhir — hanya titik awal
  yang aman.

**Rekomendasi: A, dengan C sebagai keadaan Fase 0, dan B hanya sebagai
keputusan eksplisit pemilik untuk model-model tertentu di Fase 3.**
Alasan: satu-satunya alasan pascal didorong ke produksi adalah
multi-user semodel + cakupan 16 model; B mengorbankan 6 model katalog
tanpa perlu, dan kerusakan F5b (HTTP 500, bukan degrade anggun) akan
terulang pada setiap request eksotik.

## 5. Fase eksekusi (masing-masing dengan gate + rollback)

Gate umum semua fase promosi (dari D1–D4 + terukur): error HTTP 5xx
< 1% pada soak, VRAM pascal ≤ pagar 7408 MiB (tak pernah > 7900),
per-user ≥ 50% single-stream pada 4 user semodel, TTFT ≤ 2× serial,
drill rollback < 5 menit wall-clock termasuk model llama-swap termuat
lagi menjawab 200.

### Fase 0 — Fondasi (tanpa perubahan produksi)

- [ ] Pemetaan nama §3 beres (alias LFM2.5 **atau** peta nama di skrip;
      dipilih saat implementasi, dicatat di sini).
- [ ] Registrasi LiteLLM Qwen2.5-Coder-7B (default ke llama-swap).
- [ ] Backup segar DB LiteLLM + `llama-swap/config.yaml` + `litellm_config.yaml`
      (`*.backup-prod-YYYYMMDD`), di luar repo.
- [ ] Baseline produksi tercatat: latency/error per model dari log
      LiteLLM/llama-swap seminggu terakhir sebagai pembanding soak.
- Gate: tidak ada perubahan perilaku terlihat pengguna.

### Fase 1 — Arbiter lintas-engine

- [ ] Shim: intercept request ke pascal (pre-load) → cek VRAM/model
      residen llama-swap → `POST /api/models/unload` → tunggu VRAM
      < threshold → forward. Shim mendengar di port terpisah dari
      staging (usulan `172.19.0.1:18101`); skrip cutover diarahkan ke
      shim via `NEW_BASE`, sedangkan pascal langsung (`:18100`) tetap
      untuk staging/debug. Dwell: jangan unload-ulang lebih dari
      1× per `PASCAL_MIN_DWELL_MS` (selaraskan 2500 ms + jeda load).
- [ ] Auto-unload idle di pascal-inferd: env `PASCAL_IDLE_UNLOAD_SECS`
      (0 = mati, default sesi ini); setelah idle, panggil jalur unload
      yang sama dengan `/admin/unload`. Berkas sesi persisten
      (`session_id`, `.pskp`) tidak dihapus oleh unload — verifikasi di
      uji Fase 1 bahwa sesi termuat lagi setelah model dimuat ulang.
- [ ] Uji tabrakan dua arah di staging: (i) llama-swap residen →
      request pascal masuk; (ii) pascal residen → idle lewat →
      request llama-swap termuat 200. Jalankan **tanpa** operator
      menyentuh apa pun.
- Gate: kedua arah lolos 3× berturut-turut; waktu switch tercatat;
  tidak ada HTTP 500 pada request pemicu maupun request berikutnya
  ke engine seberang.
- Rollback fase: matikan shim (bypass) + `PASCAL_IDLE_UNLOAD_SECS=0`;
  tidak menyentuh LiteLLM/llama-swap.

### Fase 2 — Pilot satu model (soak)

- Kandidat pertama: **Qwen2.5-Coder-1.5B** (dense kecil, F5b sudah
  membuktikan jalur LiteLLM→pascal jalan; risiko blast kecil).
  `systemctl enable --now pascal-inferd` (bind staging tetap
  `172.19.0.1:18100`; LiteLLM menjangkau via bridge — terbukti F5b),
  lalu `ops/cutover-switch-models.sh Qwen2.5-Coder-1.5B`.
- Soak 48–72 jam dengan trafik nyata. Gate: §5 umum + bandingkan
  kualitas jawaban sampel harian vs baseline Fase 0 (bukan token-exact;
  toleransi sampled-quality D1). Sampel harian = kasus kanonik P1/P3/P4
  `scripts/f5_characterize.py` terhadap model yang dipromosikan.
- Rollback drill wajib di tengah soak: `ops/rollback-cutover.sh
  Qwen2.5-Coder-1.5B` (jangan disable systemd dulu — buktikan jalur
  baliknya), ukur waktu sampai 200 stabil, lalu promosikan ulang
  hanya bila drill bersih.

### Fase 3 — Promosi bertingkat per-model

Urutan per tier risiko (tiap model = gate §5 + soak ≥ 24 jam):

- **Tier 1 — dense, paritas terkuat:** Qwen3.5-4B, Qwen2.5-Coder-7B,
  DeepSeek-R1-7B (reasoning_budget 128 di registry — verifikasi ulang
  roof-nya tetap 128 di jalan produksi), Ornith-1.5, Qwen3-VL-4B.
- **Tier 2 — MoE utama (grup default):** Qwen3.6-35B-A3B (sudah entri
  pertama registry sehingga ter-preload saat systemd start), Qwen3-Coder-30B,
  Qwen4-35B-A3B, DeepSeek-V4-Pro-Qwen3.5, Qwen3-VL-30B-A3B
  (paritas nyaris identik di F5; perhatikan prefill P5 523s vs 150s
  incumbent untuk prompt panjang — catat sebagai caveat TTFT).
- **Tier 3 — caveat tercatat, keputusan per-model oleh pemilik:**
  Gemma-4-26B-A4B (looping channel thought pada long-form; decode
  ±5 t/s vs incumbent ±16), gpt-oss-20b (P5 1041s vs 197s incumbent),
  LFM2.5-24B (prefill panjang 3.3× lebih lambat), LFM3 (rep sampling
  P3/P4), Spark-X2.6 (looping P2/P5 ada di kedua engine; channel
  `<think>` near-tie).

### Fase 4 — Steady state & keputusan katalog

- Pascal = engine utama 16 model registry; llama-swap tetap untuk
  6 model di luar registry dengan arbiter sebagai pengaman switch.
- Keputusan pemilik (§7) dijalankan: bersihkan entri Inkling dari
  LiteLLM (model sudah dihapus) atau biarkan sebagai entri mati;
  putuskan nasib LFM3-Omni-2B / Qwen3.8-27B / Ternary-Bonsai-27B /
  Qwen3-VL-4B-Thinking (tetap llama-swap = butuh arbiter selamanya;
  atau pensiunkan).
- Kriteria dekomisioning incumbent (bila pernah): tidak ada model
  katalog di luar registry **dan** soak Tier 1–3 ≥ 2 minggu bersih.
  Sampai titik itu llama-swap dipertahankan sebagai jalur rollback —
  ini bukan langkah wajib.

## 6. Operasional & monitoring

- **Unit**: `systemctl enable pascal-inferd` hanya pada Fase 2.
  `PASCAL_IDLE_UNLOAD_SECS` disetel di `ops/pascal-inferd.env`
  (nilai awal usulan 600 — lebih besar dari dwell switch mana pun).
  `PASCAL_SIDECAR_PRELOAD=0` dipertahankan kecuali Mode A internal
  dievaluasi terpisah.
- **Slo sederhana**: pantau `/metrics` pascal (tps, antrean, KV, VRAM,
  hit-rate expert) + `/health/readiness` LiteLLM + alarm VRAM > 7900 MiB
  di `nvidia-smi`/exporter yang sudah ada. HTTP 500 dari llama-swap
  saat pascal residen = alarm arbiter (harusnya tidak terjadi pasca-Fase 1).
- **Runbook rollback manual** (bila skrip gagal): PATCH balik
  `api_base` → `http://llama-swap:8080/v1` per `ops/rollback-cutover.sh`,
  `systemctl disable --now pascal-inferd`, verifikasi satu request
  Qwen3.6 via LiteLLM 200. Target < 5 menit (gate §5). Bila baris
  `LiteLLM_ProxyModelTable` terkorupsi oleh PATCH manual, restore dari
  dump SQL backup Fase 0 ke DB `litellm-db`, lalu restart container
  `litellm` (prosedur sama dengan pemulihan F5b).
- **Dilarang**: mengedit `llama-swap/config.yaml` / LiteLLM DB di luar
  skrip cutover + backup Fase 0; mematikan container produksi lain;
  memuat pascal saat VRAM dipakai trafik produksi tanpa arbiter.

## 7. Keputusan yang dibutuhkan pemilik

1. Setujui pendekatan A (arbiter) sebagai jalur utama? (Rekomendasi: ya.
   Alternatif B mengorbankan 6 model katalog selama pascal residen.)
2. Nilai `PASCAL_IDLE_UNLOAD_SECS` awal (usulan 600 dtk) dan dwell
   switch lintas-engine minimum.
3. Pilot Fase 2 = Qwen2.5-Coder-1.5B, atau model lain yang pemilik
   lebih percaya diri (mis. Qwen3.5-4B)?
4. Tier 3 (§5): promosikan dengan caveat, atau tunda per-model?
   Khusus Gemma4 (decode 3× lebih lambat dari incumbent) dan gpt-oss
   (P5 jauh lebih lambat) — promosi berarti regresi kecepatan yang
   terlihat pengguna untuk model itu.
5. Katalog: hapus entri Inkling-2-Mini/-IQ2 dari LiteLLM sekarang
   (model sudah dihapus), dan nasib 4 model llama-only lain?
6. Qwen2.5-Coder-7B: daftarkan ke LiteLLM (1 model baru) agar bisa
   dipromosikan Tier 1?

## 8. Risiko utama

- **Switch thrash**: arbiter yang terlalu agresif meng-unload bisa
  membuat setiap request berganti engine (±60–90 dtk/load). Mitigasi:
  dwell minimum + idle-unload yang jauh lebih panjang dari jeda antar
  request pengguna nyata; gate Fase 1 mengukur ini.
- **Prefill panjang**: beberapa model pascal (Gemma4, GPT-OSS, LFM2.5,
  VL-30B) prefill jauh lebih lambat dari incumbent pada prompt panjang
  — TTFT regresi terlihat sebelum token pertama. Tercatat per-model
  di RESULTS 76–85; Tier 3 adalah tempat keputusan sadarnya.
- **Sampling default bergeser**: defaults registry pascal vs preset
  llama-swap bisa berbeda per model (sudah diselaraskan Spark 0.7/0.9;
  audit semua 16 entri saat Fase 2–3, termasuk `reasoning_budget`).
- **Sesi persisten**: `session_id` pascal menyimpan snapshot KV di disk;
  migrasi engine di tengah sesi pengguna berarti sesi lama mulai baru
  di engine seberang — dapat diterima, catat di changelog rilis per-model.
- **GPU adalah satu-satunya**: semua rencana ini hidup dalam pagar
  7408 MiB. Tidak ada fase yang boleh mengasumsikan VRAM kedua.

## 10. Catatan eksekusi (2026-12-28)

Pemilik menyetujui pendekatan A dan meniadakan kewajiban soak (gate
durasi diganti verifikasi fungsional per fase di bawah). Deviasi dari
rencana awal: arbiter diimplementasikan **di dalam pascal-inferd**,
bukan shim port terpisah —

- pre-load: closure `load` memanggil `POST /api/models/unload` llama-swap
  lalu menunggu status kosong (maks 30 dtk) sebelum membuka model;
- idle: env `PASCAL_IDLE_UNLOAD_SECS` di loop engine; produksi disetel **300**
  di `ops/pascal-inferd.env`.
- Uji tabrakan gaya-F5b lulus dua arah (llama-swap Qwen3.6 residen →
  preload pascal mengosongkan → probe `408`; idle 25 dtk pada uji →
  VRAM bebas → LiteLLM memuat llama-swap lagi `408`).

Fase 0: backup DB penuh `ops/prod-backup-20261228/litellm-full.sql` +
config; pemetaan nama di skrip cutover/rollback (`LFM2.5-24B` →
`LFM2.5-24B-A2B`; prefiks `openai/` dipertahankan untuk Ornith-1.5 dan
Qwen2.5-Coder-7B — tanpa itu PATCH ditolak LiteLLM); Qwen2.5-Coder-7B
terdaftar di LiteLLM (katalog kini 22).

Fase 2 (pilot): `systemctl enable --now pascal-inferd` (idle 300 dtk),
promosi Qwen2.5-Coder-1.5B, probe non-stream + streaming bersih,
**drill rollback penuh dengan skrip resmi** (route kembali ke
llama-swap menjawab 200, systemd mati oleh skrip), promosi ulang bersih.

Lanjutan sesi yang sama — Tier 1 + Tier 2 terpromosi (11 model kini di
pascal, masing-masing terprobe HTTP 200 `408` stop via LiteLLM):
Qwen2.5-Coder-1.5B, Qwen3.5-4B, Qwen2.5-Coder-7B, DeepSeek-R1-7B,
Ornith-1.5, Qwen3-VL-4B, Qwen3.6-35B-A3B, Qwen3-Coder-30B, Qwen4-35B-A3B,
DeepSeek-V4-Pro-Qwen3.5, Qwen3-VL-30B-A3B. Tier 3 (Gemma4, GPT-OSS,
LFM2.5, LFM3, Spark) dan 6 model di luar registry tetap di llama-swap,
**menunggu keputusan eksplisit pemilik per-model** (§7.4–7.5 belum
dijawab selain peniadaan soak). Konsekuensi yang diterima: request ke
model llama-swap saat pascal masih residen dapat gagal sampai
idle-unload (≤300 dtk sejak request pascal terakhir) berjalan.

- Susulan (sesi berikutnya, atas persetujuan pemilik): entri Inkling
  dihapus dari katalog LiteLLM (20 model); Spark-X2.6 + LFM3 terpromosi
  (13 model di pascal — Tier 3 tersisa Gemma4/GPT-OSS/LFM2.5);
  audit sampling: 1.5B ditambah `reasoning_budget=128` (sebelumnya
  hilang vs preset), Gemma4 diselaraskan (temp 1.0/top_p 0.95/rb128)
  untuk promosi masa depan; preset proxy Qwen3.6/Qwen4 (strata/atomic)
  tidak ter-audit dari config llama-swap. Mode A dievaluasi dan
  **diaktifkan**: 1.5B terdeteksi sidecar (reserve 2176 MiB), preload
  3,1 dtk, alternating probe 1,4s/0,3s tanpa reload, VRAM total
  7501 MiB — `PASCAL_SIDECAR_PRELOAD=1` dipertahankan.

- Pelengkap (sesi berikutnya): Tier 3 tersisa ikut terpromosi atas
  persetujuan pemilik — Gemma-4-26B-A4B, gpt-oss-20b, LFM2.5-24B
  (peta rollback Gemma ke `gemma-4-26B-A4B` huruf kecil diperbaiki
  dulu). **16/16 model registry kini di pascal**; katalog LiteLLM
  20 model (16 pascal + 4 llama-swap: LFM3-Omni-2B, Qwen3-VL-4B-Thinking,
  Qwen3.8-27B, Ternary-Bonsai-27B). Caveat kecepatan Tier 3 tetap
  berlaku (Gemma4 decode lambat + artefak `<turn|>` di ekor jawaban
  probe; GPT-OSS/LFM2.5 prefill panjang lambat) dan diterima pemilik.

## 9. Di luar cakupan dokumen ini

- Mode A co-resident internal pascal (dense sidecar + MoE) sebagai
  fitur produksi — server sudah mendukungnya; evaluasinya adalah
  pekerjaan terpisah setelah Fase 2, bukan prasyarat.
- Mullama sebagai daemon subset (`docs/11`) — posisi komplementernya
  tidak berubah oleh rencana ini.
- Model >10 GB (Qwen3.8-27B, Ternary) — tetap notch di luar jangkauan
  VRAM penuh; nasibnya keputusan §7.5.
