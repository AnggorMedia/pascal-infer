# 10 — Desain Optimalisasi Multi-Session & Multi-User CT 102 `llm-core`

Status: **DISETUJUI pemilik sistem 2026-12-25** (D1–D4 ikut rekomendasi dokumen ini; lihat §11)
Tanggal: 2026-12-25
Keputusan pemilik yang mendasari: prioritas utama adalah **keduanya** —
(1) banyak user bersamaan pada model yang sama, dan
(2) banyak user dengan model berbeda bersamaan.

## 1. Intent & why

Layanan AI produksi CT 102 (LiteLLM → llama-swap → satu engine) saat ini
melayani user secara serial per model: user kedua menunggu user pertama
selesai, dan user dengan model berbeda memicu unload/load (swap) yang
mahal. Tujuannya menaikkan konkurensi nyata tanpa mengganti kualitas
respons produksi — pelajaran langsung dari rollback cutover T8.5
(2026-12-25), di mana engine pengganti yang belum setara kualitasnya
ditolak pemilik dan produksi dikembalikan ke incumbent.

## 2. Goals, non-goals, anti-goals

**Goals**

- G1 — Konkurensi model-sama: ≥4 sesi aktif bersamaan pada model default
  dan model kelas kecil/9B, dengan throughput agregat terukur lebih tinggi
  daripada serial (bukan sekadar antrean yang dipindahkan).
- G2 — Konkurensi model-beda: dua model terpilih dapat melayani bersamaan
  tanpa swap-thrash dalam jendela uji ≥30 menit; pasangan yang secara fisik
  tidak muat di VRAM dinyatakan eksplisit, bukan dijanjikan.
- G3 — Fairness multi-user: satu user/tim yang berat tidak dapat
  menghabiskan seluruh slot; batas per tim/user ditegakkan LiteLLM dan
  terukur.
- G4 — Setiap perubahan konfigurasi produksi memiliki backup + rollback
  teruji sebelum diterapkan, sesuai pola `config.yaml.backup-*` dan
  `ops/rollback-cutover.sh` yang sudah ada.

**Non-goals**

- Mengganti GPU/menambah VRAM (P4000 8 GB adalah constraint tetap).
- Cutover big-bang ke `pascal-infer` (secara eksplisit dibatalkan T8.5).
- Membuat dua MoE besar co-resident — tidak mungkin fisik di 8 GB
  (masing-masing saja 6,5–7,4 GB).

**Anti-goals (kegagalan berarti)**

- Konkurensi "naik" di atas kertas tetapi throughput agregat tidak naik
  (hanya time-slicing) — harus terdeteksi gate fase, bukan diklaim lulus.
- Regresi kualitas diam-diam: plain-content vs `reasoning_content`,
  tool-call, JSON schema, atau streaming yang berubah tanpa paritas.
- OOM/silent crash saat slot penuh, atau thrash swap yang membuat semua
  user lebih lambat dari baseline serial.

## 3. Constraints terverifikasi (CT 102, 2026-12-25)

- 1× Quadro P4000 8 GB (sm_61, driver 580), CT unprivileged 4 core,
  RAM 24 GB, swap 4 GB. GPU hanya satu — semua konkurensi berbagi kartu ini.
- Guardrail `AGENTS.md`: dilarang mengedit
  `/opt/ai-stack/llama-swap/config.yaml` dan
  `/opt/ai-stack/litellm/litellm_config.yaml` tanpa persetujuan + regresi;
  model GGUF di `/root/models` read-only; container produksi lain
  (Open WebUI, Prometheus, dll.) tidak boleh diganggu.
- LiteLLM: model disimpan di DB (`LiteLLM_ProxyModelTable`), bukan YAML;
  `drop_params: true`, `cache: false`, `request_timeout: 900`.
  Akun: 2 user, 3 tim (Family/Friends = all-proxy-models,
  General Member = subset), 19 API key.
- llama-swap: `globalTTL 900`, `unloadTimeout 30`,
  `healthCheckTimeout 400`; tiga grup yang kini semuanya
  `exclusive: true` (`active-moe`, `active-dense`, `dense-9b-27b`).

## 4. Peta bottleneck saat ini

| Backend | Konkurensi sekarang | Bukti/ukuran |
|---|---|---|
| Strata Qwen3.6-35B-A3B (default) | `--parallel 1` (launch preset qwen36) | Engine mendukung `--parallel 1..8`; 37,3 t/s short-stream, VRAM 7411 MiB, ctx 32768 |
| Atomic Qwen4-35B-A3B / Uncensored | 1 request/waktu; llama-swap mengantrekan | 25,8 t/s cold → 40–45 t/s warm; angka VRAM tidak tercatat di config — wajib dicatat di F0 |
| llama.cpp dense kecil (≤4B) | `--parallel 2` + `--cont-batching`, ctx total 16384 | Terukur: 2 request paralel = **1,79×** (dok. `PARALLEL-2-2026-12-18.md`); VRAM idle 1,9–4,8 GB (Spark-X2.6 sekelas p2 idle 4753 MiB), puncak 2 req ~6,1 GB (Qwen3.5-4B) |
| llama.cpp MoE (gemma-4, Qwen3-VL-30B) & MoE-lite (LFM2.5, gpt-oss) | `--parallel 1` (MoE) / p2 (lite) | `--cpu-moe` + expert cache 1000–2000 MiB; VRAM kecil tapi slot tunggal |
| llama.cpp dense 7–9B (R1-7B, V4-Pro, Ornith) | `--parallel 1`, ctx 8192, ngl 99 (pengecualian: Qwen2.5-Coder-7B sudah `llama-dense-p2`, ctx 16384) | VRAM ~5,2 GB — ruang slot ke-2 harus dibuktikan |
| llama.cpp Coder-30B | `--parallel 1`, ctx 16384, cpu-moe 3000 MiB | Coding agent butuh ctx panjang per sesi |
| `pascal-inferd` (staging :18100, nonaktif) | Multi-slot (Qwen3.6 slots6 ctx4096; 1.5B slots10), paged KV, prefix cache, Mode A/B | Burst 8/8 HTTP 200 @ 12,1 t/s agregat; tapi single-stream ~1,59× di bawah incumbent, ctx kecil, paritas kualitas gagal (T8.5) |

Implikasi VRAM (dinding keras 8192 MiB):

- MoE besar sendirian menyisakan <800 MiB — tidak ada ruang untuk model
  kedua dari engine incumbent mana pun.
- Dense kecil (1,9 GB) + MoE besar memang **tidak muat** di stack
  incumbent (didokumentasikan 2026-12-18); ko-residensi hanya pernah
  terbukti lewat pascal Mode A (pool expert dikecilkan + reserve dense,
  puncak teruji 7315 MiB).
- Konteks per slot menyusut saat `--parallel` naik (ctx dibagi slot).
  Prompt yang melebihi ctx per slot harus ditolak bersih (HTTP 400),
  bukan terpotong diam-diam — perilaku ini bagian dari gate tiap fase.

## 5. Pendekatan yang dipertimbangkan

- **A. Optimalkan incumbent saja.** Naikkan `--parallel` Strata &
  llama.cpp per profil, tuning TTL/anti-thrash, fairness LiteLLM.
  Risiko terendah, kualitas identik; plafon: tetap 1 model residen,
  sehingga tujuan (2) hanya terlayani sebagai antrean yang lebih adil,
  bukan bersamaan sejati.
- **B. Hidupkan lagi pascal-infer sebagai backend utama.** Satu-satunya
  jalan multi-model co-resident yang terbukti mekanismenya, tetapi
  persis jalur yang di-rollback pada T8.5 karena paritas kualitas;
  memerlukan program paritas dulu, bukan cutover.
- **C. Hibrida bertahap (DIPILIH, sesuai konfirmasi "keduanya").**
  Track incumbent (A) dikerjakan lebih dulu untuk tujuan (1) dengan
  gate keras; tujuan (2) dicapai dua lapis — anti-thrash + fairness di
  llama-swap/LiteLLM untuk semua pasangan model, dan ko-residensi sejati
  hanya untuk pasangan tersertifikasi lewat jalur pascal setelah
  paritas per model lulus. Tidak ada cutover sebelum paritas; tidak ada
  janji ko-residensi yang melanggar dinding VRAM.

## 6. Arsitektur target

```
User/tim (API key sendiri-sendiri)                [T3 fairness]
        │
        ▼
LiteLLM :4000 ── rpm/tpm per tim&user, budget, timeout per kelas model
        │
        ▼
llama-swap :8080 ── TTL/min-dwell anti-thrash, antrean sadar-model
        │                │
        │                ├─ model-sama: N slot paralel per profil (T1)
        │                └─ model-beda: 1 residen + antrean adil (T2a)
        ▼
Engine per model (strata / llama.cpp / atomic)     [T1]
        ▲
pascal-inferd :18100 (staging) ── Mode A/B, paged-KV, prefix cache
   └─ hanya model yang paritasnya lulus yang boleh naik (T2b/F5)
```

## 7. Track kerja

### T1 — Konkurensi model-sama (incumbent)

- Strata: spike semantik `--parallel` (apakah decode benar-benar konkuren
  atau time-sliced?) lalu naik bertahap 1→2→4 pada preset qwen36.
  Preset lain (inkling) mengikuti pola sama bila spike lulus.
- llama.cpp: perluas pola `llama-base-p2` yang sudah terbukti —
  dense 9B ke p2, Coder-30B ke p2 dengan ctx per slot 8192, dense kecil
  p2→p4 (ctx per slot 4096), MoE-lite p4 — **masing-masing hanya bila**
  uji konkurensi membuktikan VRAM puncak ≤7900 MiB.
- `--cont-batching` dan KV `q8_0` sudah aktif di makro `llama-core`;
  dipertahankan.
- Atomic Qwen4 tetap serial sampai ada bukti engine mendukung konkurensi;
  untuk model ini konkurensi = antrean llama-swap yang adil (T3), bukan
  slot paralel.

### T2 — Konkurensi model-beda

- **T2a (semua pasangan, incumbent):** kurangi biaya swap dengan
  min-dwell/TTL berbasis log aktual + routing sadar-model (request model
  yang sedang residen tidak boleh memicu swap oleh request model lain
  secara bergantian/berdekatan). Targetnya antrean yang adil dan
  terprediksi, bukan ilusi paralel.
- **T2b (pasangan tersertifikasi, pascal Mode A):** sertifikasi pasangan
  "1 MoE besar (pool dikecilkan) + 1 dense kecil ≤2 GB" di staging :
  18100 dengan soak interleaved ≥30 menit. Pasangan di luar sertifikasi
  (mis. dua MoE besar) tidak dijanjikan dan tetap lewat T2a.

### T3 — Fairness & identitas multi-user (LiteLLM)

- Tetapkan rpm/tpm dan budget per tim & per user/key (model_info LiteLLM),
  dengan nilai awal dari data traffic pasca-F0 — satu user berat mentok
  di kuotanya, user lain tetap dapat slot.
- Evaluasi `drop_params` terhadap `session_id`: bila backend penerima
  menolak field tak dikenal, jangan dipaksa — gunakan identitas
  user/key untuk fairness dan antrean; prefix-cache per sesi hanya
  aktif di jalur pascal langsung. Keputusan dicatat dari spike, bukan asumsi.
- Open WebUI sudah multi-user di lapisannya dan berbagi backend LiteLLM;
  tidak diubah selain mewarisi fairness T3.

## 8. Fase eksekusi & gate angka

Setiap fase: backup config/DB → ubah → uji → putuskan lulus/gagal →
rollback script disiapkan *sebelum* perubahan produksi. Uji konkurensi
standar: request serentak N user × prompt pendek terukur token, dari luar
LiteLLM (:4000), dicatat HTTP code, tok/s agregat & per user, VRAM puncak
(`nvidia-smi`), RSS, dan log swap (jumlah switch).

| Fase | Perubahan | Gate lulus (semua wajib) |
|---|---|---|
| F0 Baseline | Tanpa perubahan; matriks konkurensi {kelas model} × {1,2,4 user} | Tabel baseline tercatat di `bench/RESULTS.md` (ini acuan semua speedup) |
| F1 Strata parallel | `--parallel 2`, lalu 4 (preset qwen36) | 4 user serentak: 4/4 HTTP 200; tok/s agregat ≥1,5× serial F0; tok/s/user ≥50% single-stream; VRAM ≤7900 MiB; nol OOM/5xx selama soak 10 mnt. Gagal agregat ⇒ semantik time-slice ⇒ berhenti di p1 + andalkan T3 |
| F2 Profil llama.cpp | p2/p4 per kelas (T1), satu profil per iterasi | Sama seperti F1 per profil; khusus: prompt > ctx/slot ditolak 400 bersih; VRAM puncak 2-user tidak melampaui 7900 MiB |
| F3 Fairness LiteLLM | rpm/tpm/budget per tim&user; keputusan `session_id` dari spike | Uji 2 user: user-penuh mentok di kuota (429 dari LiteLLM, bukan 500/timeout backend), user lain tetap 200; tidak ada regresi model_list/team-access |
| F4 Anti-thrash T2a | TTL/min-dwell/routing llama-swap berbasis log F0–F3 | Workload bergantian 2 model 15 mnt: switch ≤1 per 5 mnt; tidak ada request menggantung >timeout; switch count turun vs baseline |
| F5a Sertifikasi Mode A | Pasangan MoE-besar+denso-kecil di staging :18100 | Soak interleaved 30 mnt: kedua model 200 sepanjang uji, nol OOM, VRAM ≤7900 MiB, RSS stabil |
| F5-0 Karakterisasi defek pascal | Prompt kanonik sama (GGUF sama) incumbent vs pascal di staging :18100: distribusi `finish_reason`, token selesai, laju terpotong (finish=length di tengah kalimat), repetisi; uji tiap butir diagnosis §11 | Laporan defek terukur tercatat di `bench/RESULTS.md` sebelum perbaikan apa pun; butir yang tidak terbukti dicoret eksplisit |
| F5b Paritas pascal per model | Checklist per model: konten, `reasoning_content`, tool-calls, JSON schema, streaming+`finish_reason`, sampel paritas tokenizer, tok/s single & konkuren | Semua item checklist lulus apples-to-apples vs incumbent **dan** disetujui pemilik per model sebelum model itu dialihkan; selainnya tetap di incumbent |

F5 bukan bagian janji jadwal: ia adalah syarat naiknya pascal, dan
keputusan per model tetap di pemilik sistem (pelajaran T8.5).

## 9. Risiko & unknowns yang wajib di-spike (bukan diasumsikan)

1. Semantik Strata `--parallel`: konkuren sejati vs time-sliced —
   menentukan apakah F1 hidup atau mati.
2. VRAM nyata slot tambahan: KV per slot + (--cpu-moe) expert cache +
   RAM host 24 GB (swap kini 2,8/4 GiB terpakai) — diukur, bukan dihitung.
3. Kontensi 4 core: `--threads 4` + cpu-moe + prompt-processing banyak
   sesi dapat membuat agregat datar; profil per kelas harus membuktikannya.
4. `session_id` menembus LiteLLM (`drop_params`) — perilaku backend
   strata/llama.cpp terhadap field ekstra harus dibuktikan di staging.
5. Atomic Qwen4 serial: bila engine ternyata mendukung konkurensi,
   jalur berubah; bila tidak, fairness antrean adalah satu-satunya alat.

## 10. Keputusan yang diserahkan ke builder (setelah spike)

- Nilai rpm/tpm/budget per tim (dari data F0, bukan tebakan sekarang).
- Langkah `--parallel` Strata (2→4 vs langsung 4) dan profil mana yang
  layak p4.
- Metode passthrough sesi di LiteLLM, bila spike membuktikan aman.
- Urutan sertifikasi pasangan Mode A (pasangan mana yang traffic-nya nyata).

## 11. Hasil builder-check (2026-12-25) & keputusan terbuka

Diperiksa reviewer independen terhadap config live; dua koreksi faktual
sudah diterapkan di §4 (Coder-7B sudah p2; rentang VRAM dense-kecil
1,9–4,8 GB) dan satu angka tak terverifikasi dilabeli sebagai utang F0.

**Terjawab oleh proyek sendiri (dicatat, bukan pertanyaan):** identitas
per-manusia tidak sampai ke LiteLLM hari ini — Open WebUI memakai satu
service key (`svc-openwebui-family` → tim Family) untuk semua user UI-nya,
Corvus (CT 103, nginx gateway) tidak meneruskan identitas per-human yang
terbukti; key personal hanya ada di jalur API langsung.

**Keputusan builder (call saya, boleh dikoreksi pemilik):**

- C1 (Q4 fairness): fairness = **cap konkurensi** (`max_parallel_requests`
  LiteLLM per key/user, berbasis Redis) **ditambah** rpm/tpm — bukan
  rpm/tpm saja, karena satu generasi panjang menghabiskan slot selama
  bermenit-menit dengan hitungan 1 rpm. Wajib spike verifikasi mekanisme
  ini sebelum F3.
- C2 (Q3 cakupan F3): F3 berlaku per-key/per-tim dulu (termasuk svc
  Open WebUI sebagai satu identitas); fairness per-manusia via Open WebUI
  adalah fase terpisah yang butuh izin mengubah konfigurasi Open WebUI.
- C3 (Q2 topologi pascal): usulan — model terpromosi memakai `api_base`
  langsung ke pascal (pola T8.5, rollback-nya terbukti), dengan syarat
  keras anti-T8.5: promosi satu model hanya bila model segrup eksklusifnya
  ikut terpromosi atau grupnya dinonaktifkan, dan load hanya dari GPU
  kosong terverifikasi. Arbiter GPU tunggal ditegakkan prosedural + fence
  VRAM pascal, bukan dua control-plane yang sama-sama load.
- C4 (Q8 jendela & sign-off): setiap fase yang menyentuh produksi
  (F1–F4) butuh sign-off pemilik per fase, dikerjakan off-peak; load test
  4-user sengaja dibebankan ke produksi karena tidak ada replika staging
  strata/atomic — konsekuensi ini disetujui eksplisit, bukan diam-diam.

**Keputusan terbuka milik pemilik:**

- D1 (Q1) — **KEPUTUSAN 2026-12-25: ikut rekomendasi** — target pertama Qwen2.5-Coder-1.5B lalu Qwen3.6-35B-A3B; toleransi checklist kualitas sampel + reasoning/tool/streaming, bukan token-exact. Cakupan program paritas pascal: perbaikan defek kualitas
  masuk scope dengan budget apa, tolerance apa (token-exact vs kualitas
  sampel), dan 1–2 model pertama yang jadi target? Ini menentukan
  apakah F5 gate berhari-hari atau program kualitas terbuka — dan apakah
  ko-residensi sejati G2 benar-benar bisa diserahkan atau staging-only.
- D2 (Q5) — **KEPUTUSAN 2026-12-25: ikut rekomendasi** — antre sadar-model prioritas model residen, tunggu maks 180 dtk lalu 429 retryable. Kebijakan kontenensi: antre dengan prioritas (model residen
  dulu? round-robin per user?) dengan tunggu maksimum berapa lama lalu
  429 retryable, atau fast-fail langsung? Ini menentukan apakah T2a/T3
  cukup tuning config atau butuh komponen fair-queue sadar-model baru
  di depan llama-swap (lompatan scope terbesar di track incumbent).
- D3 (Q6) — **KEPUTUSAN 2026-12-25: ikut rekomendasi** — profil long-ctx dipertahankan sebagai alias model terpisah; overflow di profil paralel = 400 bersih. Minimum ctx per sesi per kelas: Coder-30B kini 16K/sesi,
  usulan p2 membuatnya 8192/slot, dense-kecil p4 menjadi 4096/slot.
  Apakah prompt overflow yang ditolak HTTP 400 bersih dapat diterima,
  atau wajib profil cadangan long-ctx (alias model terpisah di
  llama-swap, mis. `…-Long` p1 16K) untuk coding agent?
- D4 (Q7) — **KEPUTUSAN 2026-12-25: ikut rekomendasi** — per-user ≥50% single-stream saat 4 user, TTFT ≤2× baseline serial, Mode A ≥60% incumbent warm. Lantai latensi yang dapat diterima: tok/s minimum per user,
  TTFT maksimum, dan toleransi penurunan kecepatan Mode A (pool expert
  menyusut 4753→2833 MiB saat regrow-stage terukur) — canonical workload
  mana yang jadi acuan (chat pendek vs coding panjang vs reasoning)?

**Catatan pemilik (2026-12-25) — defek pascal teramati:** jawaban buruk
bahkan terpotong, tidak seperti engine lain. Diagnosis berbasis kode
(F5-0 wajib membuktikan/menolak tiap butir dengan prompt kanonik yang sama):

1. **Anggaran generasi terpotong secara struktural.** `clamp_max_tokens`
   (`crates/pascal-inferd/src/main.rs:1591`) default **256** token bila
   klien tidak mengirim `max_tokens`, lalu `min(ctx − prompt)`
   (main.rs:2056/2123; registry produksi ctx 4096/2048 di `ops/models.json`
   vs incumbent 8192–32768); loop generasi berhenti di `pos >= ctx`
   (main.rs:1160). Riwayat chat panjang + reasoning menghabiskan anggaran
   → `finish_reason=length` di tengah jawaban.
2. **Tidak ada pemisahan reasoning.** Tidak ditemukan kode
   think/reasoning di pascal-inferd: `reasoning_content` selalu absen,
   tag `<think>` mentah masuk content — incumbent strata terisi benar.
3. **Template prompt hardcoded.** `build_chat_prompt` (main.rs:1497)
   merakit ChatML sendiri (`<|im_start|>role…`) dan mengabaikan
   `tokenizer.chat_template` GGUF per model; format tool-call juga
   karangan sendiri, bukan format native arch.
4. **Tidak ada default sampling per model / repeat-penalty.** Bila klien
   tak mengirim temp/top_p/top_k, server jatuh ke greedy argmax
   (`sample_token` main.rs:605) — repetisi degeneratif; incumbent
   meng-hardcode `--temp/--top-p/--reasoning-budget` per model di
   llama-swap. EOS relatif aman (`default_eos` + `<|im_end|>` +
   `<|endoftext|>`, main.rs:1335-1344) — bukan tersangka utama.

Arah perbaikan F5 (di luar gate, dibuktikan F5-0 lebih dulu): ctx logis
per slot dinaikkan lewat paged-KV (pool halaman membatasi sesi penuh,
bukan ctx), default `max_tokens` diselaraskan incumbent, template
GGUF per model dipakai apa adanya, `<think>` dipecah ke
`reasoning_content` (streaming & non-streaming), default sampling
per model di registry meniru profil llama-swap.

## 12. Di luar cakupan desain ini

- Penambahan perangkat keras / GPU kedua.
- Menghidupkan 15 model katalog yang saat cutover T8.5 tidak terdukung
  pascal — mereka tetap di incumbent sampai paritas per model tercapai.
- Perubahan pada container non-AI (searxng, grafana, prometheus) selain
  membaca metriknya.
