> **Historical design document (December 2025, Indonesian body).** Predates the production architecture in docs/10-12; retained for provenance. Current documentation: README.md and docs/10-12.

# 01 — Architecture Blueprint: `pascal-infer`

## 1. Konteks, Intent, dan Mengapa Engine Baru Dibutuhkan

Pada stack produksi **CT 102 (`llm-core`)** dan **CT 103 (`corvus-gateway`)** saat ini:
```text
Client / Coding Agent / Open WebUI
   └──► Corvus Gateway (CT 103) / LiteLLM (:4000, CT 102)
           └──► llama-swap (:8080, CT 102)
                   ├── llama-server (llama.cpp)   -> Dense 1.5B-9B (p2), MoE --cpu-moe (lambat di Qwen3.6/Inkling, gagal di Qwen4)
                   ├── container strata-0.2.20    -> Qwen3.6 (21-37 t/s), Inkling (12-13 t/s) [7.4 GB VRAM, parallel 1]
                   └── container atomic-engine    -> Qwen4-35B (40-45 t/s) [7.9 GB VRAM, parallel 1]
```

Tiga hambatan struktural menghalangi Quadro P4000 8 GB menjadi layanan **AI Gateway multi-user & multi-session** yang sesungguhnya:
1. **Monopoli VRAM oleh 1 Slot (`parallel 1`)**: `Strata` dan `Atomic Engine` mengalokasikan *expert cache* + workspace secara rakus (`7,4–8,0 GB` dari `8,192 GB`), sehingga tidak menyisakan ruang untuk multi-slot KV cache maupun model pendamping kecil. User kedua harus mengantre penuh sampai generasi user pertama selesai.
2. **Penalti Ganti Model & Hilangnya Sesi Konteks (`45–95 detik`)**: Ketika coding agent meminta autocomplete cepat (`Qwen2.5-Coder-1.5B` / `7B`) di tengah sesi chat `Qwen4-35B` atau `Qwen3.6-35B`, `llama-swap` mematikan container MoE (`docker stop`), membuang seluruh KV cache yang sudah dihitung susah payah, lalu butuh `45–95 detik` saat harus kembali ke MoE.
3. **Ketiadaan Hierarki Offload Sesi (VRAM → RAM → Zram/LZ4 → NVMe)**: Belum ada engine di CT 102 yang secara eksplisit memisahkan *memori bobot aktif per-token* (wajib di VRAM/Pinned RAM agar `>= 20 t/s`) dari *memori state sesi multi-user* (KV cache + recurrent DeltaNet state yang aman dikompresi ke LZ4/Zram dan disimpan ke NVMe antar-giliran).

**`pascal-infer`** dibangun untuk menyatukan kecepatan kernel kelas `Atomic`/`Strata` di `sm_61` dengan **manajemen memori 4-tier dan multi-session scheduler** dalam satu daemon tunggal yang ringan.

---

## 2. Goals, Non-Goals, dan Anti-Goals

### 2.1 Goals (Target Wajib)
1. **Kecepatan Produksi `>= 20 tok/s`**:
   - MoE utama (`Qwen4-35B-A3B`, `Qwen3.6-35B-A3B`, `Qwen3-Coder-30B-A3B`, `LFM2.5-24B-A2B`): **`>= 20–42 tok/s`** decode efektif.
   - Dense menengah (`4B–9B` Q4): **`>= 24–45 tok/s`** dengan `2–4` slot aktif.
   - Dense kecil *Sidecar* (`1.5B–3B`): **`>= 50–65 tok/s`** paralel tanpa meng-*unload* MoE.
2. **Multi-User & Multi-Session Nyata**:
   - Menjalankan `2–4` slot decode aktif serentak (*Token-Quantum Continuous Batching*, quantum default `48 token`) + menahan **`16–32+` sesi terbuka** secara bersamaan melalui swap otomatis KV/state ke Tier 1 (Pinned RAM), Tier 2 (LZ4/Zram), dan Tier 3 (NVMe).
3. **Pagar Keras VRAM (`<= 7.424 MiB` dari `8.192 MiB`)**:
   - Tidak boleh menyentuh `8.000+ MiB` seperti Atomic saat ini; wajib menyisakan `>= 768 MiB` headroom driver/cuBLAS/scratch sehingga bebas `cudaErrorMemoryAllocation` di beban puncak.
4. **Co-Resident Dense Sidecar (Mode A) & Warm-Hibernate Swap (Mode B)**:
   - Model Dense kecil (`<= 3B`) dapat dipanggil sewaktu-waktu dengan meminjam slab dari *Elastic Expert Cache* MoE (`< 1 detik` warm attach).
   - Model Dense menengah (`4B–9B`) dapat mengambil alih GPU via *Warm-Hibernate* tanpa menghancurkan sesi KV MoE, dengan pemulihan MoE `< 2 detik` dari Pinned RAM.
5. **Drop-in OpenAI Gateway Backend**:
   - Kompatibel penuh dengan `LiteLLM`, `Corvus Gateway`, `Open WebUI`, dan coding agent CLI (Claude Code / Pi / Roo / Continue): `/v1/chat/completions`, `/v1/completions` (termasuk FIM), SSE streaming, tool/function calling, `reasoning_effort`, dan `/metrics` Prometheus.

### 2.2 Non-Goals (Sengaja Tidak Dilakukan)
- **Tidak mendukung training / fine-tuning / LoRA training** (murni *inference* cepat).
- **Tidak mengejar dukungan multi-vendor GPU** (AMD ROCm, Apple Metal, Intel SYCL, atau fitur khusus Hopper/Blackwell Tensor Core `sm_90`/`sm_120`). Fokus 100% pada **NVIDIA Pascal `sm_61` (CUDA 12.x)** agar kode ramping dan tanpa cabang abstraksi berat.
- **Tidak memaksakan model Dense > 8 GB (mis. Dense 27B FP16 / Q4 16 GB) mencapai 20 t/s**: secara fisika PCIe 3.0 x16 (`12 GB/s`), membaca 10 GB bobot Dense dari RAM setiap token terkunci di `~1,2 t/s`. Untuk kelas parameter 24B–35B, target `>= 20 t/s` dicapai lewat arsitektur **MoE (`A2B`–`A4B`)**; sedangkan Dense `27B` hanya didukung dalam kuantisasi ekstrem `IQ2_XXS` / `Ternary Q2_0` (`<= 7,4 GB`, muat penuh di VRAM pada `~9–14 t/s`) sebagai model opsional.
- **Tidak membangun WebUI chat baru** (UI sudah ditangani Open WebUI & Corvus).

### 2.3 Anti-Goals (Kegagalan Desain Walau Kode Jalan)
- **Page-Fault Swapping Buta pada Bobot Aktif**: Membiarkan bobot layer aktif yang dibaca tiap token terkena Linux OS swap ke NVMe (membuat TPS jatuh ke `< 0,5 t/s` dan merusak umur SSD). Tier Zram/Swap/NVMe **hanya** boleh dipakai untuk *paused KV sessions*, *shared prefix snapshots*, dan *cold mmap lookup tables*.
- **Single-Request Lock**: Mengunci mutex global selama satu request melakukan prefill 8.000 token sehingga user lain membeku total selama 30 detik (wajib memakai *chunked prefill* `256–512` token yang diselingi step decode slot aktif).
- **Ketergantungan Manual Tokenizer Eksternal**: Mengharuskan ekstraksi folder tokenizer manual per model yang rawan salah vocab seperti `atomic-engine` saat ini (tokenizer wajib dibaca langsung dari metadata GGUF di memori).

---

## 3. Batasan Fisik Hardware & Konsekuensi Arsitektur

| Sumber Daya | Spesifikasi Aktual CT 102 / Host PVE | Konsekuensi Desain Langsung pada `pascal-infer` |
|---|---|---|
| **GPU Compute** | Quadro P4000 (`GP104`, `sm_61`), 14 SM (1792 core), Driver `580.178.04` | Tanpa Tensor Core, tanpa BF16, FP16 hanya 1:64 (`0,08 TFLOPS`). Decode wajib **`__dp4a` INT8 (`21,2 TOPS`)**; prefill wajib **Wide-Dequant + `cublasSgemm` FP32 (`5,3 TFLOPS`)**. |
| **GPU VRAM & MMU** | `8.192 MiB` GDDR5 (`243 GB/s`), granule VMM **`2 MiB`** | VMM **TERSEDIA** (terverifikasi: `cuMemCreate`/`cuMemMap`/`cuMemSetAccess` sukses). Wajib **VMM Elastic Arena** (`2 MiB` chunks) + **aliasing handle** untuk shared prefix; *fallback* slab `cudaMalloc` bila probe gagal. |
| **Bus PCIe** | PCIe 3.0 x16 (`~12,2 GB/s` praktis H2D/D2H) | Budget transfer expert miss RAM→GPU maksimum `<= 250 MB/token` agar penalti PCIe `< 20 ms/token` (atau dihitung paralel oleh CPU AVX2). |
| **CPU Host** | Intel Core i5-8400T (6 core fisik @ 1.7–3.3 GHz, AVX2+FMA, **tanpa AVX-512**) | CT 102 idealnya dinaikkan ke `6` core (`pct set 102 -cores 6`): `4–5` pinned thread untuk AVX2 cold-expert tail, `1–2` thread untuk Tokio HTTP + LZ4 + NVMe I/O. Dilarang emit instruksi AVX-512. |
| **RAM CT & Host** | `24.000 MiB` di CT 102 (`30 GiB` fisik di Host PVE), `memlock: unlimited` | Maksimum `15–16 GiB` untuk Pinned Host Pool (`cudaHostAlloc`), sisanya untuk OS/container lain + Linux page cache + buffer LZ4 (`~2–3 GiB`). |
| **Zram & Swap** | Host PVE: `7,7 GiB zram0` (prio 100) + `8 GiB LVM swap` (prio -1); CT: `4 GiB` virtual swap | Karena CT unprivileged tidak bisa memanggil `zramctl`, engine memiliki **In-Engine LZ4 Compressed KV Tier (Tier 2)** di RAM, sementara Zram host menjadi jaring pengaman OS kedua. |
| **NVMe Storage** | Crucial P1 1 TB (`CT1000P1SSD8`, QLC NVMe, `~1,5–2,0 GB/s` seq read) | Sangat cepat untuk sequential snapshot KV (`64–256 MB` selesai dalam `40–150 ms`) dan `mmap` read-only tabel n-gram `21,7 GB`, tetapi hindari penulisan kecil acak berlebih (gunakan append/block-aligned `256 KiB` writes agar QLC awet). |

---

## 4. Perbandingan Pendekatan & Alasan Memilih Pendekatan C

| Kriteria | Pendekatan A: Clean-Room Rust + CUDA Murni dari Nol | Pendekatan B: Fork Monolitik C++ `atomic-engine` (`strata-poly`) | **Pendekatan C (DIPILIH): Hybrid Rust Memory/Control Plane + C/CUDA `sm_61` Kernel Library** |
|---|---|---|---|
| Kontrol Slab VRAM & Co-Resident Sidecar | Sangat tinggi | Sulit (asumsi 1 model/proses tertanam dalam di >200K LOC C++) | **Sangat tinggi** (seluruh alokasi device pointer dimiliki `pascal-mem` di Rust) |
| Kecepatan Dukungan Quant Eksotis (`IQ2_XXS`, `IQ3_XXS`, `GSQ-RCO`, `PLE`, `DeltaNet`) | Lambat & rawan bug presisi saat tulis ulang dari nol | Cepat (sudah ada) | **Cepat & akurat** (mengadaptasi langsung unit `.cu` & AVX2 `.cpp` MIT yang teruji di CT 102 ke balik C-ABI bersih) |
| Keamanan Konkurensi Multi-User, SSE, LZ4, Async NVMe | Sangat baik (Tokio/Rust) | Rentan race condition / bergantung wrapper Python `server.py` | **Sangat baik** (100% Rust native tanpa wrapper Python) |
| Kemudahan Maintenance | Mudah | Berat | **Modular** (batas tegas: C/CUDA murni *stateless compute kernels*; Rust mengurus *state, memory, scheduling, I/O*) |

**Prinsip Emas Pendekatan C:**  
> **`libpascal_sm61` (C/CUDA + AVX2) bersifat *stateless terhadap alokasi memori besar*.** Library C/CUDA **tidak boleh** memanggil `cudaMalloc` besar sendiri di balik layar; semua buffer bobot, slab expert cache, tabel halaman KV, dan scratch workspace dialokasikan oleh **Rust (`pascal-mem`)** dan dikirim ke C-ABI sebagai *raw device/pinned pointers* + `cudaStream_t`.

---

## 5. Diagram Arsitektur Sistem `pascal-infer`

```text
+---------------------------------------------------------------------------------------------------+
|                                   pascal-inferd (Single Process)                                  |
|                                                                                                   |
|  +---------------------------------------------------------------------------------------------+  |
|  | 1. API & Gateway Layer (Rust: axum + tokio)                                                 |  |
|  |   - OpenAI REST/SSE: POST /v1/chat/completions, /v1/completions (FIM), GET /v1/models       |  |
|  |   - Session & Admin: POST /v1/sessions/{id}/pin|evict, POST /v1/vram, GET /health, /metrics |  |
|  |   - Integrated GGUF Tokenizer + Jinja2 Chat Template + Reasoning (<think>) & Tool Parser    |  |
|  +----------------------------------------------+----------------------------------------------+  |
|                                                 |                                                 |
|                                                 v                                                 |
|  +---------------------------------------------------------------------------------------------+  |
|  | 2. Token-Quantum Multi-Slot Scheduler (Rust: pascal-sched)                                  |  |
|  |   - Prefix Radix Tree (deteksi kesamaan system prompt / konteks repo coding agent)          |  |
|  |   - Chunked Prefill Queue (potongan 256-512 tok agar tidak memblokir slot decode aktif)     |  |
|  |   - Active Decode Group (2-4 slot MoE / 2-6 slot Dense) + Quantum Preemption (48 tok/turn)  |  |
|  |   - Residency Router: Normal MoE  <-->  Mode A (Dense <=3B Sidecar)  <-->  Mode B (4B-9B)   |  |
|  +----------------------------------------------+----------------------------------------------+  |
|                                                 |                                                 |
|                                                 v                                                 |
|  +---------------------------------------------------------------------------------------------+  |
|  | 3. 4-Tier Memory & VMM Arena (Rust: pascal-mem)                                              |  |
|  |                                                                                             |  |
|  |  [TIER 0: VRAM VMM Arena — satu VA window 7.120 MiB + 1.024 MiB Driver/Scratch Guard]        |  |
|  |    * Core Weights Chunks  * Elastic Expert Cache (LFU-Aging, granule 2 MiB)                |  |
|  |    * Paged KV Chunks (Q8_0/Q4_0, 32 tok/page, di-alias untuk shared prefix antar sesi)      |  |
|  |           ^                              ^                               ^                  |  |
|  |           | Async H2D/D2H DMA            | Swap < 15 ms                  | Warm Restore     |  |
|  |           v                              v                               v                  |  |
|  |  [TIER 1: Pinned Host RAM — ~15 GiB cudaHostAlloc]                                          |  |
|  |    * Cold Routed Experts MoE   * Warm Paused Session KV/State   * Dense/MoE Core Mirror     |  |
|  |                                          |                                                  |  |
|  |                                          v Compress/Decompress (>3 GB/s, ~2.5x hemat)       |  |
|  |  [TIER 2: Compressed RAM Pool — In-Engine LZ4 Block Store + Host PVE Zram Safety Net]       |  |
|  |    * Idle Multi-User KV Pages  * Shared Coding-Agent Prefix Checkpoints                     |  |
|  |                                          |                                                  |  |
|  |                                          v Async Block I/O (256 KiB aligned, BLAKE3 keyed)  |  |
|  |  [TIER 3: NVMe Persistent Store — /opt/ai-stack/pascal-infer/nvme-cache + Read-Only mmap]   |  |
|  |    * Persistent 16K-32K Session Snapshots   * mmap PLE N-Gram 21.7GB & Cold GGUF Shards     |  |
|  +----------------------------------------------+----------------------------------------------+  |
|                                                 | C-ABI FFI (zero-copy device & pinned ptrs)      |
|                                                 v                                                 |
|  +---------------------------------------------------------------------------------------------+  |
|  | 4. Stateless Compute Plane (C/CUDA 12 sm_61 + C++17 AVX2: libpascal_sm61)                   |  |
|  |   - Stream 0 (Compute): __dp4a Matvec, Wide-Dequant + cublasSgemm FP32, Paged Flash-Attn,   |  |
|  |                         Gated DeltaNet / ShortConv / Loop, Router Top-K, PLE Post-Ops       |  |
|  |   - Stream 1 (H2D DMA): Async Expert Promotion & KV Page Swap-In                            |  |
|  |   - Stream 2 (D2H DMA): Async KV Page Swap-Out                                              |  |
|  |   - AVX2 Thread Pool (4-5 threads): Parallel Cold-Expert Tail Compute (tanpa upload PCIe)   |  |
|  +---------------------------------------------------------------------------------------------+  |
+---------------------------------------------------------------------------------------------------+
```

---

## 6. Struktur Target Workspace Proyek (`/opt/ai-stack/pascal-infer`)

Saat builder mulai mengimplementasikan kode pada Phase 0+, struktur repositori yang harus dibentuk di `/opt/ai-stack/pascal-infer/` adalah sebagai berikut:

```text
/opt/ai-stack/pascal-infer/
├── README.md
├── AGENTS.md
├── Cargo.toml                         # Rust workspace root
├── rust-toolchain.toml                # Pin stable Rust (>= 1.85 / 1.100 yang ada di CT 102)
├── config/
│   ├── pascal-infer.toml              # Konfigurasi utama: VRAM slabs, tier limits, model registry
│   └── models.d/                      # Profil spesifik model (qwen4.toml, qwen36.toml, coder30b.toml, sidecars.toml)
├── docs/                              # Blueprint & spesifikasi teknis (01 s/d 05)
├── kernels/                           # C/CUDA 12 sm_61 + AVX2 Compute Library (libpascal_sm61)
│   ├── CMakeLists.txt                 # Target static/shared lib, -arch=sm_61, -mavx2 -mfma
│   ├── include/
│   │   └── pascal_sm61.h              # Satu-satunya kontrak C-ABI publik ke Rust
│   ├── cuda/
│   │   ├── ctx_streams.cu             # cuBLAS handle, CUDA streams & event sync
│   │   ├── quant_act.cu               # F32 -> Q8_1 activation quantizer
│   │   ├── dp4a_mmvq.cu               # __dp4a matvec (Q2_K..Q8_0, IQ2_*, IQ3_*, IQ4_*, TQ2_0, GSQ)
│   │   ├── dequant_gemm_f32.cu        # Wide dequant sm_61 + cublasSgemm FP32 prefill
│   │   ├── paged_attn_sm61.cu         # Slab-indirect Paged Flash-Decoding & Prefill Attention (Q8_0/Q4_0)
│   │   ├── deltanet_ssm.cu            # Gated DeltaNet (Qwen3.5/3.6/4) & ShortConv (LFM)
│   │   ├── moe_dispatch.cu            # Top-K router, Mode-8 expert gather, shared expert
│   │   ├── ple_norm_rope.cu           # RMSNorm, RoPE/MRoPE, SwiGLU/GeGLU, PLE n-gram add, GPU sampler
│   │   └── inkling_loop.cu            # Kernel khusus loop/chain Inkling-2-Mini (Phase 4b)
│   ├── cpu/
│   │   ├── avx2_experts.cpp           # AVX2+FMA cold-expert matvec (4-5 worker threads, zero AVX-512)
│   │   └── ngram_gather.cpp           # Fast mmap PLE n-gram row gather ke pinned staging buffer
│   └── tests/
│       └── kernel_parity_tests.cu     # CTest bitwise/epsilon parity vs referensi FP32
├── crates/
│   ├── pascal-kernels-ffi/            # build.rs (CMake/nvcc + rpath fix) & safe Rust wrapper atas pascal_sm61.h
│   ├── pascal-gguf/                   # Multi-shard GGUF v3 mmap reader & tensor metadata validator
│   ├── pascal-tok/                    # In-GGUF BPE/SentencePiece tokenizer, Jinja2 templates, tool/think parser
│   ├── pascal-mem/                    # 128 MiB VRAM Slab Broker, Paged KV, LFU-Aging Expert Cache, LZ4 & NVMe tiers
│   ├── pascal-models/                 # Eksekutor forward-pass graph (Qwen2/3, Qwen3-MoE, Qwen3.5/3.6, Qwen4, LFM, Inkling)
│   ├── pascal-sched/                  # Radix prefix tree, chunked prefill, token-quantum batcher, Mode A/B switcher
│   └── pascal-inferd/                 # Binary server utama (axum OpenAI API, SSE, Prometheus /metrics, CLI)
├── deploy/
│   ├── Dockerfile.cuda12-sm61         # Container produksi di jaringan ai-net
│   ├── docker-compose.yml             # Service pascal-infer (GPU, ulimit memlock, mount /root/models:ro & nvme-cache)
│   └── pve-host-tuning.sh             # Skrip opsional khusus dijalankan di host PVE (cores, zram, sysctl)
└── scripts/
    ├── bench_matrix.py                # Uji single-user & multi-user (4-8 sesi) apel-ke-apel terhadap baseline
    └── verify_gateway_compat.py       # Uji streaming, tool-calls, FIM, reasoning_effort, dan Mode A/B switch
```

---

## 7. Detail Dua Mode Koeksistensi Model Dense & MoE

### 7.1 Mode A — Co-Resident "Sidecar" (`Dense <= 3B` + `MoE 20B–35B`)
Digunakan ketika model utama MoE sedang aktif melayani user, lalu masuk request ke model kecil cepat (mis. `Qwen2.5-Coder-1.5B` untuk FIM autocomplete IDE atau `LFM3-1.7B` untuk klasifikasi/router/ringkasan cepat):
1. `pascal-sched` mendeteksi model target bertanda `residency_class = "sidecar"` (kebutuhan `12–14 slab` = `1.536–1.792 MiB`, termasuk `256 MiB` KV sidecar).
2. `pascal-mem` **tidak meng-unload Core MoE dan tidak mengusir Paged KV aktif MoE**. Ia memanggil `expert_cache.shrink_to(min_slabs)` untuk melepas `13 slab` expert MoE terdingin dalam `< 5 ms` (cukup mengubah bitmap kepemilikan slab & tabel hash expert di GPU).
3. Bobot Dense Sidecar disalin dari *Tier 1 Pinned Mirror* (atau *Tier 3 NVMe mmap*) ke `13 slab` tersebut menggunakan `Stream 1 (H2D DMA)` (`~1,2 GB` selesai dalam `~110 ms` dari RAM atau `~650 ms` dari NVMe) **sambil MoE tetap menyelesaikan step decode yang sedang jalan**.
4. Scheduler menyelipkan batch decode/prefill Sidecar (`55–65 t/s`) secara bergantian per-step dengan MoE (`~20–28 t/s` selama cache menyusut).
5. Setelah tidak ada request ke Sidecar selama `sidecar_ttl_secs` (default `120 detik`), `13 slab` dikembalikan otomatis ke *Elastic Expert Cache* MoE.

### 7.2 Mode B — Warm-Hibernate Swap (`Dense 4B–9B` ⇄ `MoE 20B–35B`)
Digunakan ketika request masuk ke model Dense menengah yang butuh `24–40 slab` (`3,0–5,0 GB` bobot, mis. `Qwen2.5-Coder-7B`, `DeepSeek-R1-7B`, `Qwen3-VL-4B`, `Ornith-9B`):
1. Scheduler menunggu step token saat ini selesai (`< 45 ms`), lalu **memarkir seluruh halaman KV & state DeltaNet sesi MoE yang terbuka** dari VRAM ke Tier 1 (Pinned RAM) via `Stream 2 (D2H DMA)` (`2,0 GB` KV selesai dalam `~170 ms`), yang kemudian dikompresi di background ke Tier 2 (LZ4) dan di-*checkpoint* ke Tier 3 (NVMe).
2. Seluruh slab MoE di VRAM ditandai bebas (tanpa menutup proses atau kehilangan `mmap`/mirror RAM MoE!).
3. Model Dense `4B–9B` dimuat ke slab VRAM (`~0,4–2,2 detik` tergantung sudah hangat di page-cache/RAM) dan langsung berjalan dengan **2–6 slot paralel aktif (`25–45 t/s`)**.
4. Saat giliran kembali ke MoE, core MoE (`~2,4 GB`) di-DMA kembali ke VRAM (`~220 ms` dari Pinned Mirror / `~1,3 dtk` dari page cache), halaman KV sesi user yang aktif ditarik balik dari Tier 1/2 (`~50–120 ms`), dan percakapan berlanjut **tanpa re-prefill prompt panjang**.
   - *Guard Anti-Thrashing*: Untuk mencegah ping-pong bila dua user meminta MoE dan Dense 7B di detik yang sama persis, Mode B memiliki `min_dwell_ms = 2500` (2,5 detik minimum masa tinggal atau minimal 1 quantum `48 token` selesai sebelum swap balik).

---

## 8. Alur Hidup Request End-to-End (Chat & Coding Agent)

1. **Ingress & Tokenisasi**: Request `POST /v1/chat/completions` tiba di `pascal-inferd`. `pascal-tok` menerapkan template Jinja2 model (termasuk *tools* schema dan kontrol `reasoning_effort: none|low|medium|high`) menjadi deretan `token_ids`.
2. **Lookup Prefix & Sesi (4-Tier Lookup)**:
   - `pascal-sched` menghitung hash prefix blok per `32 token` (selaras ukuran halaman KV).
   - Cek Radix Tree:
     - Jika ada di **Tier 0 (VRAM)**: langsung reuse halaman KV (*zero copy*, `0 ms`).
     - Jika ada di **Tier 1 (Pinned RAM)**: jadwalkan async H2D DMA ke slab KV bebas (`< 5 ms` untuk konteks 8K).
     - Jika ada di **Tier 2 (LZ4 RAM)**: dekompresi paralel ke staging pinned buffer (`< 12 ms` untuk konteks 8K) lalu H2D DMA.
     - Jika ada di **Tier 3 (NVMe Cache)**: baca sekuensial blok terkompresi dari SSD (`~35–80 ms` untuk konteks 16K coding agent — menghemat **5–15 detik** waktu re-prefill!).
3. **Chunked Prefill**: Token ekor baru yang belum ada di cache diproses dalam potongan `256` atau `512` token menggunakan jalur `Wide-Dequant + cublasSgemm FP32`. Di antara dua potongan prefill, scheduler menjalankan 1–2 token decode bagi user lain yang sedang streaming sehingga aliran SSE user lain tidak tersendat.
4. **Quantum Batched Decode**:
   - Sesi masuk ke grup *Active Decode* (`max_active_decode = 2` default pada MoE 35B; `4` pada Dense 4B/7B).
   - Pada setiap langkah decode:
     - Untuk model `Qwen4` dengan PLE n-gram: CPU sudah menyiapkan baris n-gram token sebelumnya dari `mmap` NVMe ke buffer pinned kecil (`< 64 KiB`).
     - Di setiap layer MoE: Router memilih Top-K expert untuk seluruh token dalam micro-batch. Expert yang **HIT** di VRAM dijalankan seketika oleh kernel `__dp4a` `sm_61`; expert yang **MISS** dibagi dua secara cerdas: (a) expert yang skor frekuensinya naik melewati ambang promosi langsung di-DMA async ke VRAM untuk dipakai & disimpan, sementara (b) *cold tail* sekali-lewat dihitung serentak oleh 4–5 thread CPU AVX2 di Pinned RAM dan hasilnya (`[hidden_dim]` FP32, hanya `~16 KiB`!) dikirim ke GPU untuk dijumlahkan.
5. **Streaming & Parkir Sesi**: Setiap token langsung dikirim via SSE chunk. Begitu generasi selesai (`finish_reason: stop | tool_calls | length`) atau jatah quantum habis saat antrean padat, halaman KV sesi diturunkan secara bertahap dari Tier 0 → Tier 1 → Tier 2 → Tier 3 sesuai usia idle.

---

## 9. Keputusan yang Sudah Dikunci vs Kebebasan Builder

### Sudah Dikunci (Wajib Diikuti)
- Lokasi proyek `/opt/ai-stack/pascal-infer` di CT 102; target arsitektur **Pendekatan C** (Rust + C/CUDA 12 `sm_61` FFI).
- Alokasi VRAM berbasis **VMM Elastic Arena** (granule `2 MiB`, satu VA window, hard cap `<= 7.120 MiB` fisik) dengan **aliasing handle** untuk shared prefix KV, plus **fallback** slab `cudaMalloc` bila probe VMM gagal. Kernel selalu menerima `uint64_t` device VA sehingga kedua mode identik bagi kernel.
- Hirarki 4-Tier eksplisit (VRAM → Pinned RAM → In-Engine LZ4 + Host Zram → NVMe Cache/mmap), **bukan** OS swap pada bobot aktif.
- Dukungan Mode A (*Co-Resident Dense Sidecar `<= 3B`*) dan Mode B (*Warm-Hibernate `4B–9B`*).
- Kompatibilitas OpenAI API untuk `LiteLLM` & `Corvus Gateway`, port staging `18100`.

### Diserahkan ke Builder (Fleksibel Selama Lulus Target)
- Pemilihan crate internal Rust pendukung (mis. `axum` vs `hyper`, `minijinja` untuk template chat, `lz4_flex` vs `lz4` C-binding, `blake3` vs `xxhash-rust` untuk kunci blok KV).
- Ukuran mikro halaman KV (`16` vs `32` token per page) dan ukuran chunk fisik (`2` vs `4` MiB), selama fragmentasi `< 3%` dan swap per sesi `< 20 ms`.
- Penalaan konstanta heuristik LFU-aging expert cache & ukuran chunk prefill (`256` vs `512`) berdasarkan hasil profil nyata di Phase 3–4.
