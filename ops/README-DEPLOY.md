# Deploy `pascal-inferd` di CT 102 (T8.3)

Unit systemd untuk server OpenAI-compatible `pascal-inferd` pada port staging
**127.0.0.1:18100**. Dokumen ini adalah satu-satunya jalur instalasi resmi;
jangan commit berkas `.env`/`models.json` yang berisi nilai nyata.

## Prasyarat

- Kernel CUDA sudah ter-build dengan CUDA 12.4 untuk `sm_61`
  (`cmake --build kernels/build`) dan binary rilis ada di
  `target/release/pascal-inferd`. Tanpa binary, unit gagal start dengan
  pesan jelas di jurnal — build dulu, bukan masalah unit.
- `LD_LIBRARY_PATH` wajib menyertakan `/usr/lib/x86_64-linux-gnu` dan
  **tidak boleh** menyertakan stub lama
  `/usr/lib/x86_64-linux-gnu/nvidia/current` (Jebakan #1 di `AGENTS.md`:
  stub 550 dari Debian vs driver host 580). Unit ini sudah menyetelnya;
  jangan menimpa dari shell.
- GPU bebas: server memuat model default ke VRAM (pagar 7.408 MiB).
  Sebelum start, pastikan `nvidia-smi` menunjukkan ~0 MiB atau kosongkan
  model idle llama-swap secara sopan: `curl -X POST http://127.0.0.1:8080/unload`.

## Instalasi

```bash
cd /opt/ai-stack/pascal-infer
cp ops/env.example ops/pascal-inferd.env      # lalu isi PASCAL_INFERD_API_KEY
cp ops/models.example.json ops/models.json    # sesuaikan path/ctx/slots
install -m 644 ops/systemd/pascal-inferd.service /etc/systemd/system/
systemctl daemon-reload

# Uji start sesaat (disarankan sebelum enable permanen):
systemctl start pascal-inferd
curl -s http://127.0.0.1:18100/healthz
systemctl stop pascal-inferd   # VRAM harus kembali ~0 MiB

# Aktifkan permanen HANYA bila memang mengambil alih GPU dari llama-swap:
systemctl enable --now pascal-inferd
```

## Operasional

| Perintah | Fungsi |
|---|---|
| `systemctl status pascal-inferd` | Status + PID utama |
| `journalctl -u pascal-inferd -f` | Log server (termasuk alasan penolakan anti-thrash) |
| `curl -s http://127.0.0.1:18100/healthz` | Kesehatan + jumlah model ter-load |
| `curl -s http://127.0.0.1:18100/metrics` | Metrik Prometheus (tps, antrean, KV, VRAM, hit-rate expert) |
| `systemctl restart pascal-inferd` | Restart manual (model dimuat ulang; sesi cara lama hilang) |
| `POST /admin/unload {"model":"<id>"}` | Bebaskan VRAM satu model tanpa mematikan server |

Restart otomatis (`Restart=always`) berlaku untuk crash proses — terbukti
pada uji chaos (kill -9 → pulih). Request yang sedang berjalan saat restart
hilang; namun sesi persisten `session_id` yang sudah selesai tersimpan di
disk (`PASCAL_SESSIONS_DIR`) dan dapat dilanjutkan setelah server hidup lagi.

## Rollback

```bash
systemctl disable --now pascal-inferd   # berhenti + tidak start saat boot
# llama-swap akan memuat ulang modelnya pada request produksi berikutnya.
```

## Variabel lingkungan (di `ops/pascal-inferd.env`)

| Nama | Default | Fungsi |
|---|---|---|
| `PASCAL_INFERD_API_KEY` | kosong (tanpa auth) | Kunci Bearer untuk semua endpoint kecuali `/healthz` dan `/metrics` |
| `PASCAL_INFERD_MAX_INFLIGHT` | 4× slot maks (min 8) | Batas request konkuren yang diadmit; lebihnya 429 |
| `PASCAL_MIN_DWELL_MS` | 2500 | Jeda minimum antar-switch model (anti-thrash, T7.3) |
| `PASCAL_SESSIONS_DIR` | `./pascal-sessions` (relatif WorkingDirectory) | Direktori berkas sesi persisten `session_id` (`<id>.json` + `<id>.pskp`) |
| `PASCAL_ENABLE_CPU_TAIL` | kosong (CPU tail dimatikan di server) | Set `1` untuk mengizinkan jalur CPU tail expert non-cache (default off agar output greedy deterministik/independen cache) |
| `PASCAL_PREFIX_CACHE_MB` | 256 | Anggaran host-RAM cache prefix KV otomatis (LRU); `0` mematikan |
| `PASCAL_PREFIX_CACHE_MIN_TOKENS` | 8 | Panjang prefix token minimum agar snapshot disimpan/dicocokkan |
| `PASCAL_SIDECAR_PRELOAD` | ON (kosong) | Mode A: preload 1 sidecar dense saat startup agar request pertama <1 dtk; `0` = attach dingin |

## Sesi persisten (`session_id`)

`POST /v1/chat/completions` dan `POST /v1/completions` menerima field
tambahan opsional `session_id` (1–128 karakter `A-Z a-z 0-9 _ -`).

- Klien tetap mengirim riwayat penuh (`messages` ChatML atau array token
  `prompt`). Bila token prompt yang baru dimulai dengan token yang sudah
  diproses sesi tersimpan, server me-restore state KV/SSM/PLE dan hanya
  memproses token delta (posisi lanjut), sehingga output greedy identik
  dengan request tanpa sesi. Bila tidak cocok, sesi dimulai baru (prompt
  penuh) dan menimpa berkas sesi.
- Sesi bertahan lintas restart server selama `PASCAL_SESSIONS_DIR` sama.
- Dua request bersamaan dengan `session_id` yang sama: yang kedua ditolak
  `409` + `Retry-After: 1`. `session_id` tidak valid ditolak `400`.
- Berkas rusak/terpotong otomatis jatuh ke sesi baru (bukan error fatal).
- Blob PSKP2 menyimpan halaman KV yang terpakai (ceil(token/32) halaman
  per layer atensi) + state SSM/PLE penuh; untuk Qwen4 ctx512 ±66 MB per
  sesi (didominasi state SSM berulang), bertambah dengan ctx/panjang
  konteks. Sediakan ruang disk dan pertimbangkan pembersihan berkas lama.
  Request streaming (`stream: true`) didukung; jika klien putus di tengah
  generasi, state sesi tidak diperbarui.

## Prefix cache otomatis (tanpa `session_id`)

Server menyimpan snapshot KV dari request yang selesai normal ke cache
host-RAM beranggaran (`PASCAL_PREFIX_CACHE_MB`, default 256 MB, LRU).
Request berikut yang token prompt-nya berawalan snapshot tersebut (mis.
chat multi-turn yang mengirim ulang riwayat, atau system prompt bersama)
otomatis me-restore KV dan hanya memproses token delta; output greedy
identik dengan request fresh. Cache tidak dipakai untuk request yang
membawa `session_id` (jalur sesi persisten disk) dan tidak menambah VRAM.
Metrik: `pascal_prefix_cache_entries`, `pascal_prefix_cache_bytes`,
`pascal_prefix_cache_hits_total`, `pascal_prefix_cache_misses_total`,
`pascal_prefix_cache_stores_total` (juga fields `prefix_cache_*` di
`/v1/stats`). Catatan: blob yang besar (±66 MB Qwen4) berarti anggaran
256 MB menampung ~3 snapshot; naikkan/turunkan sesuai RAM dan kebutuhan.

## `response_format` (json_object & json_schema)

`response_format: {"type":"json_object"}` menyuntik instruksi JSON-only dan
mengekstrak JSON pertama yang valid. `{"type":"json_schema","json_schema":
{"name":"...","schema":{...}}}` juga menyuntik skema (compact) ke prompt dan
**menegakkan** keluaran: respons non-stream divalidasi terhadap subset JSON
Schema (type/required/properties/additionalProperties/items/enum/minimum/
maximum/minLength/maxLength/minItems/maxItems); pelanggaran menghasilkan
respons error terstruktur berisi `schema_violations` (bukan JSON salah).

## `POST /v1/vram` (T4.5)

`{"action": "grow"|"release", "model": "<id>", "wait_idle": true}` — atur
pool expert cache model MoE dalam pagar 7.408 MiB: `release` men-shrink
pool ke reserve sidecar (contoh 1920 MiB; aman saat generasi aktif bila
target sudah sesuai), `grow` memulihkan pool ke pagar penuh (deferred
otomatis sampai engine idle bila `wait_idle`). Respons berisi
`expert_pool_bytes` baru. Model dense → 400; model tidak termuat → 404;
action tak dikenal → 400.

## Mode A sidecar dense (co-resident dengan MoE)

Server mendeteksi model dense arch `qwen2` di registry secara otomatis
(`Qwen2.5-Coder-1.5B`, `DeepSeek-R1-7B`, dst). Model dense kecil dengan
estimasi VRAM <= 2400 MiB (mis. `qwen25-1.5b`) diperlakukan sebagai
**sidecar Mode A**: saat dimuat, server tidak meng-unload model MoE
pendamping, melainkan menyisihkan headroom VRAM (`PASCAL_VRAM_RESERVE_MB`
otomatis dari registry; contoh 1920 MiB untuk 1.5B Q8_0) dari pagar
7.408 MiB — pool expert MoE otomatis dipangkas saat load sehingga total
proses tetap <= 7.408 MiB (terukur puncak ~7.315 MiB pada uji Qwen4 +
Qwen2.5-1.5B). Request streaming MoE tetap berjalan saat sidecar menjawab.

Prefill dense memakai chunked/batched (`prefill`, ≤4 token/chunk matmul
m_rows>1) sehingga prompt panjang lebih cepat; hasil bit-identik dengan
token-demi-token untuk 1.5B. Batasan v1: dense engine 1 slot aktif
(request serialize), belum mendukung `session_id` (400 bersih) maupun
prefix cache, dan model dense besar (>2400 MiB, mis. 7B) tetap memakai
jalur switch/unload biasa (Mode B dasar). Pool expert MoE dipulihkan otomatis (regrow) setelah sidecar dense
di-unload (ditunda sampai MoE idle bila sedang streaming; entries cache
di-reset) dan di-shrink kembali sebelum sidecar dimuat ulang (butuh MoE
idle saat reload bila pool sudah regrow).

## Catatan keamanan operasional

- Unit sengaja **tidak** di-enable permanen sebelum cutover disetujui:
  start otomatis saat boot akan merebut GPU dari `llama-swap` produksi.
- Bind hanya `127.0.0.1:18100` (staging). Cutover ke belakang LiteLLM
  adalah keputusan terpisah (T8.5) dan membutuhkan persetujuan eksplisit
  pemilik sistem setelah seluruh gate lulus.
- Berkas `.pskp` (park sesi) dan registry `models.json` berada di
  `ops/`; jangan letakkan kunci asli di repo.
