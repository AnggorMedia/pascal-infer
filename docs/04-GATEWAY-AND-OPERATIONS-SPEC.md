> **Historical design document (December 2025, Indonesian body).** Predates the production architecture in docs/10-12; retained for provenance. Current documentation: README.md and docs/10-12.

# 04 — Spesifikasi AI Gateway API, Quantum Scheduler, & Operasional PVE/CT 102

Dokumen ini menetapkan bagaimana **`pascal-inferd`** melayani trafik multi-user & multi-session dari **Corvus Gateway (CT 103)**, **LiteLLM (`:4000`)**, **Open WebUI (`:3000`)**, dan **Coding Agents**, serta cara tuning host Proxmox (PVE) & CT 102.

---

## 1. Kontrak HTTP API (OpenAI-Compatible + Ekstensi Gateway)

Server `pascal-inferd` dibangun di atas `axum` + `tokio` (Rust), mendengarkan di `0.0.0.0:8080` (di dalam container `ai-net`) atau `127.0.0.1:18100` (saat uji staging di host CT 102).

### 1.1 Endpoint Standar OpenAI (Wajib 100% Kompatibel dengan LiteLLM & Coding Agents)

| Method & Path | Fungsi & Detail Kompatibilitas Wajib |
|---|---|
| `GET /v1/models` | Mengembalikan seluruh daftar model yang terdaftar di `config/models.d/*.toml` (baik yang sedang *resident* di VRAM, *sidecar-ready*, maupun *warm-hibernated*), lengkap dengan field ekstensi `x_pascal_residency: "resident_primary" \| "resident_sidecar" \| "warm_ram" \| "cold_disk"`. |
| `POST /v1/chat/completions` | Mendukung: `stream: true/false` (SSE `data: {...}\n\n` + `data: [DONE]\n\n`), `tools` & `tool_choice` (parsing XML/JSON tool call Qwen3/Qwen4/DeepSeek ke array `tool_calls` standar OpenAI + `finish_reason: "tool_calls"`), `response_format` (`json_object` / grammar), `stream_options.include_usage: true`, serta **`reasoning_effort: "none" \| "low" \| "medium" \| "high"`** dan `thinking_budget_tokens`! |
| `POST /v1/completions` | Mendukung raw prompt completion dan **FIM (Fill-In-The-Middle)** (`<|fim_prefix|>...<|fim_suffix|>...<|fim_middle|>`) dengan latensi ultra-rendah pada model Sidecar `Qwen2.5-Coder-1.5B` atau `Qwen2.5-Coder-7B`. |
| `POST /v1/tokenize` & `/v1/detokenize` | Utility hitung token akurat bagi coding agent untuk manajemen context window. |

#### Penanganan Khusus Model Thinking (`Qwen4`, `Qwen3.6`, `Inkling`, `DeepSeek-R1`)
Berdasarkan temuan produksi di CT 102 (di mana token sering habis di fase `<think>` saat `max_tokens` kecil):
1. Jika klien mengirim `reasoning_effort: "none"`, `pascal-tok` otomatis menyuntikkan blok penutup `<think>\n\n</think>\n` pada prefill template sehingga model langsung menjawab isi utama (`reasoning_content = null`) — krusial untuk panggilan agent/router cepat!
2. Jika `reasoning_effort` adalah `"low"` / `"medium"`, engine membatasi token di dalam `<think>...</think>` sesuai anggaran (`128` / `512` token), lalu memaksa penutupan `</think>\n` secara bersih agar jawaban akhir tidak pernah terpotong habis di tengah proses berpikir.
3. Selama fase `<think>`, token dipancarkan ke field `delta.reasoning_content` (kompatibel penuh dengan LiteLLM & Open WebUI), dan setelah `</think>` berpindah ke `delta.content`.

### 1.2 Header & Hint Multi-Session untuk Gateway / Coding Agent
Agar pencocokan sesi multi-turn secepat kilat, `pascal-inferd` mengenali dua cara pelacakan sesi secara bersamaan:
1. **Otomatis (Zero-Config via Prefix Radix Tree):** Walau klien/LiteLLM tidak mengirim ID sesi sama sekali, hash per-32 token pada array `messages` otomatis menemukan halaman KV + snapshot DeltaNet yang cocok di Tier 0/1/2/3!
2. **Eksplisit (Opsional via Header `X-Session-Id` atau `user` field):** Jika Corvus Gateway / LiteLLM meneruskan `X-Session-Id` atau `user`, scheduler memberikan afinitas slot dan menahan sesi tersebut lebih lama di Tier 1 Pinned RAM.

### 1.3 Endpoint Manajemen & Observabilitas

| Method & Path | Fungsi |
|---|---|
| `GET /health` | `200 OK` JSON (`status`, `active_primary_model`, `active_sidecar_model`, `vram_slabs_used`, `active_slots`, `parked_sessions`). Kompatibel dengan `checkEndpoint: /health` milik `llama-swap`. |
| `GET /metrics` | Format teks **Prometheus** untuk langsung di-scrape oleh container `prometheus` (`:9090`) & ditampilkan di `grafana` (`:3001`) di `/opt/ai-stack/monitoring`! |
| `POST /v1/vram` | `{"reserve_mib": N}` atau `{"unload": true}` — membebaskan slab VRAM secara instan (`cudaFree`) agar ramah bila dioperasikan berdampingan dengan `llama-swap`. |
| `GET /v1/sessions` & `DELETE /v1/sessions/{id}` | Inspeksi jumlah sesi di Tier 0 / Tier 1 / Tier 2 / Tier 3, rasio kompresi LZ4 aktual, dan pembersihan manual. |

#### Metrik Prometheus Wajib (`/metrics`)
- `pascal_decode_tokens_per_second{model="..."}` & `pascal_prefill_tokens_per_second{model="..."}`
- `pascal_vram_slabs_allocated{role="core|expert_cache|paged_kv|sidecar|scratch|free"}`
- `pascal_moe_expert_cache_hit_ratio{model="..."}` & `pascal_moe_cpu_tail_share{model="..."}`
- `pascal_sessions_count{tier="vram|pinned_ram|lz4_ram|nvme"}`
- `pascal_tier_transfer_bytes_total{direction="vram_to_ram|ram_to_vram|ram_to_lz4|lz4_to_nvme|nvme_to_ram"}`
- `pascal_queue_wait_seconds_bucket` & `pascal_ttft_seconds_bucket`

---

## 2. Desain Token-Quantum Multi-Slot Continuous Batcher (`pascal-sched`)

Masalah klasik multi-user pada GPU 8 GB: jika seorang coding agent mengirim prompt **16.000 token** lalu meminta output **2.000 token kode**, user chat biasa yang hanya bertanya *"Apa ibu kota Jepang?"* tidak boleh menunggu 90 detik!

`pascal-sched` menyelesaikan ini dengan **3 aturan penjadwalan**:

### Aturan 1 — Interleaved Chunked Prefill (`prefill_chunk_tokens = 256`)
- Prompt panjang `16.000 token` (setelah dikurangi prefix cache hit) dipecah menjadi potongan `256 token` (~70–130 ms per chunk di P4000).
- Setiap selesai **1 chunk prefill**, apabila ada slot decode aktif yang siap menghasilkan token, scheduler menyelipkan **1–2 langkah decode** (`~25–45 ms` per langkah) sebelum melanjutkan chunk prefill berikutnya.
- **Hasil:** Aliran streaming SSE user yang sedang aktif tetap mulus (~15–25 t/s) tanpa patah-patah (*zero freeze*) walau ada coding agent masuk membawa konteks besar!

### Aturan 2 — Active Decode Cap Berdasarkan Arsitektur (`max_active_decode`)
Mengapa MoE tidak boleh dipaksa menjalankan 16 slot decode serentak sekaligus dalam 1 kernel step di P4000?
- Pada model **Dense (`4B–7B`)**, 4–6 user dalam satu step membaca matriks bobot yang 100% sama.
- Pada model **MoE (`35B-A3B`, mis. 256 expert total, top-8/token)**:
  - 1 user menyentuh `8` expert unik per layer.
  - 2 user menyentuh `~13–15` expert unik per layer (**masih di zona manis cache hit 80%+ & throughput total naik ~1,4–1,6x**!).
  - 12 user serentak akan menyentuh `~70+` expert unik per layer → cache hit hancur dan bus PCIe banjir!
- Oleh karena itu, `pascal-sched` membatasi **slot decode yang aktif bersamaan dalam 1 siklus mikro (`max_active_decode`)**:
  - **MoE 30B–35B:** `max_active_decode = 2` (opsional `3` pada `Qwen3-Coder-30B` / `LFM2.5-24B`).
  - **Dense Sidecar `<= 3B`:** `max_active_decode = 4`.
  - **Dense `4B–7B` (Mode B):** `max_active_decode = 4`; **Dense `9B`:** `max_active_decode = 2`.

### Aturan 3 — Fair Token-Quantum Time-Slicing (`decode_quantum = 48 tokens`)
Ketika terdapat **8 user aktif** pada `Qwen4-35B` sementara `max_active_decode = 2`:
1. Slot 0 dan Slot 1 men-decode bersama selama `48 token` (~1,3–1,8 detik).
2. Jika ada Sesi C dan D yang menunggu giliran di Tier 1 (Pinned RAM):
   - Sesi di Slot 0 yang baru menghasilkan 48 token **di-pause sementara** (halaman KV-nya disalin async ke Tier 1 Pinned RAM dalam `~8–15 ms`),
   - Halaman KV Sesi C disalin dari Tier 1 ke slab VRAM (`~8–15 ms`) dan langsung menghasilkan `48 token` berikutnya!
   - *Pengecualian Cerdas (Tail Finish):* Jika sebuah sesi terdeteksi hampir selesai (misal sisa `max_tokens <= 24` atau chat pendek), jangan di-preempt di tengah jalan.
3. **Pengalaman User:** Semua 8 user melihat teks mengalir secara adil dan responsif (chat pendek 40 token langsung selesai dalam `< 2 detik` tanpa pernah terblokir oleh tugas 2.000 token coding agent!).

---

## 3. Strategi Integrasi dengan Stack Produksi (`LiteLLM`, `llama-swap`, `Corvus`)

Tersedia **dua tahap integrasi mulus** tanpa downtime:

### Tahap 1 — Co-Existence di Bawah `llama-swap` (Risiko Nol, Rollback Instan)
`pascal-infer` dijalankan sebagai container `pascal-infer` di jaringan Docker `ai-net` CT 102, didaftarkan ke `/opt/ai-stack/llama-swap/config.yaml` menggunakan pola `proxy` + `POST /v1/vram` (atau `cmd: docker start --attach pascal-infer`), sehingga model-model yang belum di-porting (misal VL vision `mmproj` tertentu) tetap bisa jatuh ke `llama-server` lama sementara semua model utama Chat & Coding dilayani `pascal-infer`!

### Tahap 2 — Direct Multi-Model Upstream untuk `LiteLLM` (`:4000`) & `Corvus Gateway`
Begitu seluruh keluarga model utama sudah tervalidasi di `pascal-infer`:
- `LiteLLM` mengarahkan grup model MoE utama (`Qwen4-35B-A3B`, `Qwen3.6-35B-A3B`, `Qwen3-Coder-30B`, `LFM2.5-24B`) **DAN** model Dense (`Qwen2.5-Coder-1.5B`, `LFM3`, `Qwen2.5-Coder-7B`, `Qwen3.5-4B`) langsung ke **`http://pascal-infer:8080/v1`**.
- Saat `LiteLLM` mengirim request `Qwen2.5-Coder-1.5B` (FIM) di sela-sela request `Qwen4-35B-A3B` (Chat/Agent), `llama-swap` tidak lagi mematikan engine! `pascal-infer` otomatis mengaktifkan **Mode A (Co-Resident Sidecar)** dalam `< 0,5 detik` dan menjalankan keduanya bersamaan!

---

## 4. Konfigurasi & Tuning Sistem: Host PVE vs CT 102

 Sesuai temuan di `TUNING-SETUP-2026-12-19.md`, CT 102 adalah **unprivileged LXC** sehingga pemisahan tugas konfigurasi antara **Host PVE** dan **CT 102** harus tegas:

### 4.1 Yang Sudah Aktif di CT 102 (Terverifikasi)
- `lxc.prlimit.memlock: unlimited` sudah tertulis di `/etc/pve/lxc/102.conf` → `ulimit -l` = `unlimited` di CT 102 maupun container Docker dengan `--ulimit memlock=-1:-1`.
- Persistence Mode GPU (`Persistence-M: On`) & Power Limit `105W` sudah aktif pada Quadro P4000.

### 4.2 Tuning Opsional yang Direkomendasikan di **Host PVE (`pve`)** (`deploy/pve-host-tuning.sh`)
Skrip ini **tidak dijalankan dari dalam CT 102**, melainkan oleh admin di root **Host PVE** bila ingin memaksimalkan performa CPU tail & Zram host:
1. **Naikkan Alokasi Core CT 102 dari 4 ke 6 Core (`i5-8400T` punya 6 core fisik):**
   ```bash
   # Dijalankan di Host PVE (tanpa perlu reboot CT 102!):
   pct set 102 -cores 6
   ```
   *Dampak:* Memberi +50% tenaga komputasi AVX2 pada *MoE cold-expert tail* dan kompresi paralel LZ4!
2. **Optimasi Zram & VM Sysctl di Host PVE:**
   - Pastikan algoritma `/dev/zram0` memakai `lz4` atau `zstd` (saat ini `7,7 GiB` prio `100` sudah aktif di atas LVM swap `8 GiB` prio `-1`).
   - Set `sysctl -w vm.swappiness=15` (agar kernel host tidak men-swap halaman anonim engine secara prematur selama RAM fisik `30 GiB` masih cukup, namun tetap memakai `zram0` prio 100 lebih dulu sebelum menyentuh `pve-swap` NVMe).
   - Set `sysctl -w vm.page-cluster=0` (penting untuk Zram: membaca 1 halaman `4 KiB` per fault tanpa readahead 8 halaman yang sia-sia di RAM terkompresi).
   - Buat service systemd kecil di Host PVE (`nvidia-p4000-pl.service`) agar `nvidia-smi -pm 1 && nvidia-smi -pl 105` persisten saat host PVE reboot.
