> **Historical design document (December 2025, Indonesian body).** Predates the production architecture in docs/10-12; retained for provenance. Current documentation: README.md and docs/10-12.

# 05 — Implementation Roadmap & Acceptance Plan (`Phase 0` – `Phase 6`)

Dokumen ini adalah panduan eksekusi bertahap bagi AI Builder / Engineer yang mengimplementasikan **`pascal-infer`** di `CT 102:/opt/ai-stack/pascal-infer`. **Setiap fase memiliki Gerbang Kelulusan (*Acceptance Gate*) terukur**—jangan lanjut ke fase berikutnya sebelum gerbang fase saat ini lulus 100%.

---

## Ringkasan Toolchain yang Sudah Tersedia di CT 102

Builder dapat langsung membangun di CT 102 menggunakan salah satu dari dua lingkungan yang sudah terpasang:
1. **Native di CT 102:** `/bin/nvcc` (CUDA `12.4.131`), `/bin/gcc` & `/bin/g++`, `/bin/cmake`, `/bin/ninja`, `libcuda.so.580.178.04` di `/usr/lib/x86_64-linux-gnu` *(pasang `rustup` ke `/root/.cargo` bila belum ada di host CT, atau salin toolchain dari container `ghost-build`)*.
2. **Container Build `ghost-build` yang sudah hidup di CT 102:** Image `nvidia/cuda:12.9.1-devel-ubuntu24.04` dengan `nvcc 12.9.86` dan `cargo 1.100.1`.
   - **INGAT JEBAKAN #1 (`AGENTS.md`):** Selalu ekspor `LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu` dan set `RPATH=/usr/lib/x86_64-linux-gnu`!

---

## Phase 0 — Workspace Bootstrap, FFI `libpascal_sm61`, & `128 MiB` VRAM Slab Broker

### Tujuan
Membentuk pondasi proyek Cargo + CMake CUDA 12 `sm_61`, membuktikan jembatan FFI Rust ↔ C/CUDA bebas salah-link `libcuda`, serta memvalidasi `VmmArena` (`cuMemCreate`/`cuMemMap` granule `2 MiB`, dengan `SlabArena` fallback) di Quadro P4000.

### File yang Dibuat
- `Cargo.toml`, `rust-toolchain.toml`, `LICENSE-THIRD-PARTY.md`
- `kernels/CMakeLists.txt`, `kernels/include/pascal_sm61.h`, `kernels/cuda/ctx_streams.cu`
- `crates/pascal-kernels-ffi/{Cargo.toml, build.rs, src/lib.rs}`
- `crates/pascal-mem/{Cargo.toml, src/lib.rs, src/slab_broker.rs, src/pinned_pool.rs}`
- `crates/pascal-gguf/{Cargo.toml, src/lib.rs}` (multi-shard GGUF v3 `mmap` reader + parser metadata tensor)

### Langkah Kunci
1. Implementasikan `pascal_ctx_create` dengan 3 CUDA stream (`Compute`, `H2D`, `D2H`) + handle `cublasCreate` dan verifikasi runtime `major == 6 && minor == 1`.
2. Implementasikan `VmmArena`: `cuMemAddressReserve` satu VA window `8 GiB`, `cuMemCreate/cuMemMap` per granule **`2 MiB`** hingga batas fisik `7.424 MiB`, sisakan `~596 MiB` bebas VRAM (terukur), dan sediakan `SlabArena` fallback bila `pascal_query_device_caps().vmm_supported == 0`.
3. Implementasikan `PinnedHostPool` (`cudaHostAlloc(..., cudaHostAllocPortable)`), uji alokasi `8 GiB` memanfaatkan `lxc.prlimit.memlock: unlimited` di CT 102, dan ukur kecepatan DMA H2D/D2H ke slab VRAM.
4. Implementasikan `pascal-gguf`: mampu membuka GGUF tunggal maupun split 2-shard (`/root/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` + `00002`) dengan `mmap` read-only dalam `< 50 ms`.

### Acceptance Gate Phase 0
- [ ] `ldd` / `readelf -d` pada binary test menunjuk `/usr/lib/x86_64-linux-gnu/libcuda.so.1` (`580.178.04`), **bukan** `nvidia/current` (`550`).
- [ ] Alokasi `58` slab VRAM (`7.424 MiB`) + pembebasan parsial (`shrink`/`free`) berjalan `< 50 ms` tanpa error CUDA; `nvidia-smi` melaporkan `<= 7.650 MiB` total pemakaian proses.
- [ ] Bandwidth DMA `PinnedHostPool` ↔ `VramSlab` terukur **`>= 10,5 GB/s`** (PCIe 3.0 x16 sehat).
- [ ] Parser `pascal-gguf` berhasil membaca header & daftar tensor seluruh file GGUF di `/root/models/`.

---

## Phase 1 — Kernel Komputasi Inti `sm_61` (`__dp4a`, Wide-Dequant FP32 SGEMM, Paged KV `Q8_0`)

### Tujuan
Menyelesaikan dan memvalidasi kebenaran numerik (*bit/epsilon parity*) seluruh kernel dasar GPU `sm_61` dan CPU AVX2 sebelum merakit graph model penuh.

### File yang Dibuat
- `kernels/cuda/quant_act.cu` (`F32` → `Q8_1`)
- `kernels/cuda/dp4a_mmvq.cu` (`__dp4a` matvec `M = 1..16` untuk `Q4_0`, `Q8_0`, `Q2_K..Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `TQ2_0`, `GSQ_RCO`)
- `kernels/cuda/dequant_gemm_f32.cu` (double-buffered Wide-Dequant ke `128 MiB` scratch slab + `cublasSgemm` FP32 untuk `M > 16`)
- `kernels/cuda/paged_attn_sm61.cu` (Slab-indirect `Q8_0` & `Q4_0` Paged KV append + Split-K Flash-Decoding + Prefill GQA Attention)
- `kernels/cuda/ple_norm_rope.cu` (RMSNorm, RoPE/Neox-RoPE, SwiGLU/GeGLU, GPU top-k/top-p/min-p sampler)
- `kernels/cpu/avx2_experts.cpp` (`4–5` pinned AVX2+FMA worker threads dengan barrier `< 5 µs`)
- `kernels/tests/kernel_parity_tests.cu`

### Acceptance Gate Phase 1
- [ ] `objdump -d` pada `libpascal_sm61` memastikan **0 instruksi AVX-512** (`zmm` tidak ada) dan keberadaan instruksi PTX/SASS **`dp4a.s32.s32`** di binary `sm_61`.
- [ ] Seluruh format kuantisasi lulus uji paritas numerik terhadap dekuantisasi referensi FP32 (`cosine_similarity >= 0.9995`, `max_abs_err` sesuai toleransi quant).
- [ ] Micro-benchmark `dp4a_mmvq` (`4096 × 14336`, `Q4_K` & `IQ3_XXS`, `M=1..4`) mencapai **`>= 175 GB/s`** bandwidth baca GDDR5 efektif di P4000.
- [ ] Micro-benchmark `dequant_gemm_f32` (`M=512`, `4096 × 4096`) mencapai **`>= 4,2 TFLOPS`** efektif termasuk overhead wide-dequant.

---

## Phase 2 — Dense End-to-End Engine, GGUF Tokenizer, Quantum Batcher, & OpenAI Server

### Tujuan
Menghidupkan server `pascal-inferd` di port staging `127.0.0.1:18100` dengan dukungan penuh model **Dense** (`Qwen2.5-Coder-1.5B`, `LFM3-1.7B`, `Qwen3.5-4B` / `Qwen3-VL-4B` teks, `Qwen2.5-Coder-7B`, `DeepSeek-R1-7B`) secara **multi-slot paralel (`2–6` slot)**.

### File yang Dibuat
- `crates/pascal-tok/{Cargo.toml, src/lib.rs, src/bpe.rs, src/template.rs, src/stream_parser.rs}` (ekstraksi vocab langsung dari GGUF, template Jinja2, parser `<think>` / `reasoning_effort` & `tool_calls`)
- `crates/pascal-models/{Cargo.toml, src/lib.rs, src/qwen_dense.rs, src/lfm_dense.rs}` *(catatan: `Qwen3.5-4B` memakai layer Gated-DeltaNet hibrida — sertakan `kernels/cuda/deltanet_ssm.cu` di fase ini atau di awal Phase 4; `Qwen2.5-Coder-1.5B/7B` & `DeepSeek-R1-7B` adalah GQA Transformer murni untuk bring-up paling cepat!)*
- `crates/pascal-sched/{Cargo.toml, src/lib.rs, src/radix_prefix.rs, src/quantum_batcher.rs}`
- `crates/pascal-inferd/{Cargo.toml, src/main.rs, src/openai_api.rs, src/metrics.rs}`
- `config/pascal-infer.toml`

### Acceptance Gate Phase 2
- [ ] Tanpa folder tokenizer eksternal apa pun, `pascal-inferd` memuat `/root/models/Qwen2.5-Coder-1.5B-Instruct-GGUF.gguf` dan `/root/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf` langsung dari GGUF dan menjawab prompt chat & kode Python dengan benar via `curl http://127.0.0.1:18100/v1/chat/completions`.
- [ ] Kecepatan single-slot terukur di P4000:
  - `Qwen2.5-Coder-1.5B`: **`>= 55 tok/s`**
  - `Qwen2.5-Coder-7B` / `DeepSeek-R1-7B`: **`>= 28 tok/s`**
- [ ] Uji konkurensi 4 request serentak (`--max-active-decode 4`, `decode_quantum = 48`) pada `Qwen2.5-Coder-7B`: keempat stream SSE mengalir serentak tanpa freeze, speedup throughput agregat **`>= 1,7x`** dibanding sekuensial, VRAM puncak **`<= 7.450 MiB`**.
- [ ] Uji *chunked prefill* (`256` tok): saat User B mengirim prompt `8.000 token`, stream aktif User A tidak pernah berhenti `> 200 ms`.

---

## Phase 3 — 4-Tier Session/Prefix Offload (`VRAM → Pinned RAM → LZ4/Zram → NVMe`)

### Tujuan
Menghidupkan penghematan VRAM untuk puluhan sesi multi-user & konteks panjang coding agent (`16K–32K`) lewat kompresi LZ4 in-engine dan penyimpanan persisten `.pskv` di NVMe.

### File yang Dibuat
- `crates/pascal-mem/src/session_bundle.rs` (`KvPage` + `RecurrentCheckpoint` tiap 512 token & batas pesan)
- `crates/pascal-mem/src/tier2_lz4.rs` (kompresi/dekompresi paralel blok KV dengan `lz4_flex`)
- `crates/pascal-mem/src/tier3_nvme.rs` (format `.pskv` ber-checksum BLAKE3 di `/opt/ai-stack/pascal-infer/nvme-cache`, penulisan atomik `256 KiB`-aligned, LRU GC `32 GiB`)

### Acceptance Gate Phase 3
- [ ] Simulasi **20 sesi coding agent aktif bergantian** (masing-masing konteks `8.192 token` = total `163.840 token`, jauh melebihi kapasitas VRAM 8 GB!):
  - 0 error OOM (`VRAM <= 7.424 MiB`),
  - Resume sesi dari Tier 1 (Pinned RAM) **`< 25 ms`**,
  - Resume sesi dari Tier 2 (LZ4 RAM) **`< 60 ms`** dengan rasio kompresi terukur **`>= 2,0x`**,
  - Resume sesi `16K token` dari Tier 3 (NVMe `.pskv`) bahkan **setelah proses `pascal-inferd` di-restart**: TTFT **`< 250 ms`** (dibanding `~8–15 detik` re-prefill penuh!), jawaban identik dengan sesi non-evicted.

---

## Phase 4 — Hybrid MoE Engine (`Qwen3-Coder-30B`, `Qwen3.6-35B`, `Qwen4-35B` + PLE, `LFM2.5-24B`)

### Tujuan
Menghidupkan jantung utama MoE `sm_61`: *Elastic Expert Cache* (`LFU-Aging` + `Static Prior`), eksekusi overlap GPU Hits + Async PCIe DMA + 4–5 Thread CPU AVX2 Tail, layer Gated-DeltaNet/QSA, serta `mmap` PLE N-Gram `21,76 GB` tanpa pin RAM.

### File yang Dibuat
- `kernels/cuda/deltanet_ssm.cu` (Gated DeltaNet SIMT FP32 untuk `Qwen3.5` / `Qwen3.6` / `Qwen4` + ShortConv `LFM`)
- `kernels/cuda/moe_dispatch.cu` & `kernels/cpu/ngram_gather.cpp`
- `crates/pascal-mem/src/expert_cache.rs` (LFU-Aging + Static Profile loader + `shrink_to` / `grow_to` slab API)
- `crates/pascal-models/src/{qwen3_moe.rs, qwen36_moe.rs, qwen4_moe.rs, lfm2_moe.rs}`
- *(Phase 4b opsional)* `kernels/cuda/inkling_loop.cu` & `crates/pascal-models/src/inkling2.rs` untuk `Inkling-2-Mini-IQ2`

### Acceptance Gate Phase 4 (Target Utama `>= 20 tok/s`)
- [ ] Seluruh model MoE utama berjalan dalam pagar VRAM **`<= 7.424 MiB`** (tidak menyentuh `8.000 MiB`!) dengan jawaban faktual & koding benar (`reasoning_effort: "none"` maupun `"low"`):
  - **`Qwen4-35B-A3B` (`GSQ IQ3_XXS` + `21,7G ngram`):** Decode warm **`>= 32–42 tok/s`** (1 slot) dan **`>= 25–35 tok/s` agregat** (2 slot aktif), prefill `2K` **`>= 160 tok/s`**, RSS pinned RAM `<= 16 GiB` (file n-gram 21,7 GB terbukti tidak di-pin penuh).
  - **`Qwen4-35B-Uncensored` (`AD-IQ3_S`):** Decode warm **`>= 24–32 tok/s`**.
  - **`Qwen3.6-35B-A3B` (`UD-Q4_K_XL`, MTP skipped):** Decode warm **`>= 22–34 tok/s`**, konteks hingga `32K` stabil lewat Paged KV + DeltaNet checkpoint.
  - **`Qwen3-Coder-30B-A3B` (`UD-Q3_K_XL`):** Decode warm **`>= 21–27 tok/s`** pada konteks coding `16K` (naik dari `19,8 t/s` `llama.cpp`, plus mendukung `2` slot aktif + persistent NVMe KV!).
  - **`LFM2.5-24B-A2B` (`Q4_K_M`):** Decode warm **`>= 22–30 tok/s`** (naik melampaui `18,6 t/s` `llama.cpp`).
- [ ] Multi-session stress test: **6 user paralel** mengirim chat & coding task bersamaan ke `Qwen4-35B-A3B` (`max_active_decode = 2`, `decode_quantum = 48`): semua 6 request sukses `200 OK`, tidak ada Xid GPU error, tidak ada starvation.

---

## Phase 5 — Mode A (Co-Resident Dense Sidecar) & Mode B (Warm-Hibernate Swap)

### Tujuan
Membuktikan model Dense kecil (`<= 3B`) dapat masuk ke multi-session secara *co-resident* bersama MoE tanpa unload, dan model Dense menengah (`4B–9B`) dapat bertukar tempat lewat *Warm-Hibernate* dalam hitungan `< 2 detik` tanpa menghilangkan konteks sesi MoE.

### File yang Dibuat
- `crates/pascal-sched/src/residency_router.rs` (State machine Normal MoE ⇄ Mode A Sidecar ⇄ Mode B Hibernate + anti-thrash `min_dwell_ms = 2500` + `sidecar_ttl_secs = 120`)
- `scripts/verify_gateway_compat.py`

### Acceptance Gate Phase 5
- [ ] **Uji Mode A (Sidecar):** Saat `Qwen4-35B-A3B` sedang aktif men-streaming jawaban panjang untuk User 1, User 2 mengirim request FIM ke `Qwen2.5-Coder-1.5B`:
  - `ExpertCache` menyusut `13 slab` otomatis, `Qwen2.5-Coder-1.5B` terpasang dalam **`< 1,0 detik`** (`< 0,3 dtk` jika warm di RAM), menjawab pada **`>= 50 tok/s`** sementara stream `Qwen4-35B` User 1 **tidak terputus** dan tetap berjalan **`>= 18–24 tok/s`**!
  - Setelah idle, `13 slab` kembali ke `Qwen4-35B` dan kecepatan `Qwen4` pulih ke `35+ tok/s`.
- [ ] **Uji Mode B (Warm-Hibernate):** Sesi coding `12K token` di `Qwen3.6-35B` diparkir karena masuk batch request ke `Qwen2.5-Coder-7B` (`>= 28 tok/s`, 3 user paralel); saat giliran kembali ke `Qwen3.6-35B`, model + sesi `12K token` aktif kembali dalam **`< 2,5 detik`** tanpa re-prefill 12K token!

---

## Phase 6 — Containerisasi `ai-net`, Dashboard Monitoring, & Integrasi `LiteLLM` / `Corvus`

### Tujuan
Memaketkan `pascal-infer` untuk produksi harian di CT 102 berdampingan dengan `LiteLLM`, `Prometheus/Grafana`, dan `Corvus Gateway`.

### File yang Dibuat
- `deploy/Dockerfile.cuda12-sm61` & `deploy/docker-compose.yml` (network `ai-net`, `--gpus all`, `--ulimit memlock=-1:-1`, mount `/root/models:/root/models:ro` dan `/opt/ai-stack/pascal-infer/nvme-cache:/var/cache/pascal-infer:rw`)
- `deploy/pve-host-tuning.sh` (opsional dijalankan di host PVE)
- `scripts/bench_matrix.py` & laporan hasil akhir `docs/BENCHMARK-PRODUCTION.md`

### Acceptance Gate Phase 6
- [ ] Container `pascal-infer` lulus `24-hour / 500-request soak test` (campuran chat, tool-calling coding agent, FIM sidecar, dan Mode B swap) dengan **0 OOM, 0 memory leak, 0 GPU Xid error**.
- [ ] Endpoint `/metrics` terbaca oleh Prometheus CT 102 (`:9090`).
- [ ] Uji end-to-end melalui `LiteLLM (:4000)` dan `Open WebUI (:3000)` / `Corvus (CT 103)` berjalan mulus dengan virtual API keys & tracking token Redis/Postgres tetap akurat.

---

## Lampiran: Contoh Skema Konfigurasi (`config/pascal-infer.toml`)

```toml
[server]
bind = "0.0.0.0:8080"            # Gunakan "127.0.0.1:18100" saat staging di luar Docker
api_key = ""                     # Kosong = delegasikan autentikasi ke LiteLLM / Corvus
metrics_enabled = true

[hardware]
cuda_device = 0                  # Quadro P4000 8 GB (sm_61)
vram_slab_size_mib = 128
vram_max_slabs = 58              # 58 * 128 = 7.424 MiB (sisakan >= 768 MiB guard dari 8.192 MiB)
cpu_avx2_threads = "auto"        # sched_getaffinity() - 1 (3 pada 4-core CT, 5 pada 6-core CT)

[memory_tiers]
tier1_pinned_ram_max_mib = 15360 # 15 GiB pinned pool (aman dalam 24 GiB CT RAM)
tier2_lz4_ram_max_mib = 2560     # 2,5 GiB RAM fisik (~6-7 GiB KV efektif terkompresi)
tier3_nvme_cache_dir = "/opt/ai-stack/pascal-infer/nvme-cache"
tier3_nvme_max_gib = 32
tier1_idle_demote_secs = 30
tier2_idle_flush_secs = 300

[scheduler]
prefill_chunk_tokens = 256
decode_quantum_tokens = 48
kv_page_tokens = 32
default_kv_dtype = "q8_0"
recurrent_checkpoint_interval = 512
sidecar_ttl_secs = 120
mode_b_min_dwell_ms = 2500

[models.Qwen4-35B-A3B]
role = "primary_moe"
gguf_shards = [
  "/root/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
]
ple_ngram_mmap = "/root/models/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
expert_profile = "/root/atomic-engine/terminal/data/expert-profile-qwen4.txt"
max_context_per_session = 16384
max_active_decode = 2
expert_cache_default_slabs = 22
expert_cache_min_slabs_with_sidecar = 9
default_thinking_budget = 256

[models.Qwen3_6-35B-A3B]
alias = "Qwen3.6-35B-A3B"
role = "primary_moe"
gguf_shards = ["/root/models/Qwen3.6-35B-A3B-MTP-GGUF.gguf"]
skip_mtp_weights = true          # MTP lebih lambat di P4000 sm_61
max_context_per_session = 32768
max_active_decode = 2
expert_cache_default_slabs = 23
expert_cache_min_slabs_with_sidecar = 10

[models.Qwen3-Coder-30B]
role = "primary_moe"
gguf_shards = ["/root/models/Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf"]
max_context_per_session = 32768
max_active_decode = 3
expert_cache_default_slabs = 26
expert_cache_min_slabs_with_sidecar = 13

[models.Qwen2_5-Coder-1_5B]
alias = "Qwen2.5-Coder-1.5B"
role = "sidecar_dense"           # Mode A: Hidup bareng MoE tanpa unload!
gguf_shards = ["/root/models/Qwen2.5-Coder-1.5B-Instruct-GGUF.gguf"]
keep_warm_in_tier1 = true
slabs_required = 13              # 10 bobot + 3 KV
max_context_per_session = 8192
max_active_decode = 4

[models.LFM3]
role = "sidecar_dense"           # Mode A: Chat/router ultra-cepat bareng MoE
gguf_shards = ["/root/models/lfm3-1.7b.gguf"]
keep_warm_in_tier1 = false
slabs_required = 13
max_context_per_session = 8192
max_active_decode = 4

[models.Qwen2_5-Coder-7B]
alias = "Qwen2.5-Coder-7B"
role = "hibernate_dense"         # Mode B: Warm-Hibernate MoE, sesi KV MoE tetap utuh!
gguf_shards = ["/root/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf"]
max_context_per_session = 16384
max_active_decode = 3
```

---

## Lampiran A: Daftar File Model & Aset Referensi Terverifikasi (per Des 2026, di CT 102)

Semua path di bawah ini **sudah diverifikasi ada** saat blueprint ini ditulis. Builder wajib memakai nama file persis ini di `config/models.d/*.toml` (jangan mengarang nama):

### A.1 Model Utama MoE (`role = "primary_moe"`)
| Model | Path GGUF Eksak (`/root/models/`) | Ukuran | Catatan |
|---|---|---:|---|
| `Qwen4-35B-A3B` | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` **+** `...-00002-of-00002.gguf` | 15,5 GB + 21,8 GB | Shard 2 **adalah** file yang sama (hardlink) dengan `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (inode link `2`). Muat shard 1 ke VRAM/Pinned, `mmap` shard 2. |
| `Qwen4-35B-A3B-Uncensored` | `Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf` **+** `-00002-of-00002.gguf` | 19,6 GB + 11,5 GB | Tidak ada shard PLE n-gram terpisah. |
| `Qwen3.6-35B-A3B` | `Qwen3.6-35B-A3B-MTP-GGUF.gguf` | 14,1 GB | Set `skip_mtp_weights = true` (MTP merugikan di P4000). |
| `Qwen3-Coder-30B-A3B` | `Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf` | 13,8 GB | Baseline pembanding `llama.cpp` = 19,8 t/s. |
| `LFM2.5-24B-A2B` | `LFM2.5-24B-A2B-Q4_K_M.gguf` | 14,5 GB | Baseline pembanding `llama.cpp` = 18,6 t/s. |
| `Inkling-2-Mini` *(opsional Phase 4b)* | `Inkling-2-Mini-UD-IQ2_XXS.gguf` | 8,5 GB | Arsitektur `inkling2_loop`; batas fisik ~13–16 t/s. |

### A.2 Model Dense Sidecar (`role = "sidecar_dense"`, Mode A)
| Model | Path GGUF Eksak | Ukuran |
|---|---|---:|
| `Qwen2.5-Coder-1.5B` | `/root/models/Qwen2.5-Coder-1.5B-Instruct-GGUF.gguf` | 1,89 GB |
| `LFM3-1.7B` | `/root/models/lfm3-1.7b.gguf` | 1,85 GB |

### A.3 Model Dense Warm-Hibernate (`role = "hibernate_dense"`, Mode B)
| Model | Path GGUF Eksak | Ukuran |
|---|---|---:|
| `Qwen2.5-Coder-7B` | `/root/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf` | 4,68 GB |
| `DeepSeek-R1-7B` | `/root/models/DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf` | 4,68 GB |
| `Qwen3.5-4B` | `/root/models/Qwen3.5-4B-GGUF.gguf` | 2,74 GB |
| `Qwen3-VL-4B` (teks) | `/root/models/Qwen3VL-4B-Instruct-Q4_K_M.gguf` | 2,50 GB |
| `Qwen3-VL-4B-Thinking` (teks) | `/root/models/Qwen3-VL-4B-Thinking-1M-UD-Q4_K_XL.gguf` | 2,55 GB |
| `Ornith-1.5-9B` | `/root/models/Ornith-1.5-9B-uncensored-GGUF.gguf` | 5,63 GB |
| `DeepSeek-V4-Pro-Qwen3.5-9B` | `/root/models/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF.gguf` | 5,78 GB |

### A.4 Model Fisika-Berbatas (`< 20 t/s`, hanya untuk kebutuhan khusus)
| Model | Path GGUF Eksak | Ukuran | Kenapa di bawah 20 t/s |
|---|---|---:|---|
| `Ternary-Bonsai-2.5-27B` | `/root/models/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` | 7,91 GB | Dense 27B penuh VRAM (`~56 slab`), bandwidth GDDR5 membatasi (~12–14 t/s). |
| `Qwen3.8-27B` | `/root/models/Qwen3.8-27B-UD-IQ2_XXS.gguf` | 7,21 GB | Dense 27B penuh VRAM, IQ2_XXS dequant-heavy (~9–11 t/s). |
| `Gemma-4-26B-A4B` | `/root/models/gemma-4-26B-A4B-it-qat-GGUF.gguf` | 14,2 GB | `A4B` aktif 4B tapi belum diprofilkan; jadikan kandidat Phase 4 setelah model utama lulus. |
| `gpt-oss-20b` | `/root/models/gpt-oss-20b-UD-Q4_K_XL.gguf` | 11,9 GB | MoE, tapi MXFP4/quant khusus; di luar cakupan awal blueprint. |

### A.5 Skrip & Aset Pendukung yang Sudah Ada
- Benchmark pembanding: `/opt/ai-stack/bench-strata/` dan `/opt/ai-stack/bench-inkling/` (`bench_engine.py`, `bench_short.py`, `bench_long.py`, `conc_test.py`, puluhan `result-*.json` historis).
- Profil expert untuk warmup cache: `/root/atomic-engine/terminal/data/expert-profile-qwen4.txt`, `expert-profile-coder.bin`, `expert-profile-inkling-mini.txt`.
- Referensi build Rust+CUDA `sm_61` paling bersih: `/opt/ai-stack/ghost-infer/` (`src/cuda.rs` 12.469 baris, `src/gguf.rs`, `src/tokenizer.rs`, `src/server.rs`, `src/model.rs`, `src/qwen4.rs`, `src/pool.rs`).
- Referensi kernel & dokumen tuning Pascal: `/root/atomic-engine/engine/src/{kernels/cuda,kernels/cpu,poly,ngram}/` + `/root/atomic-engine/docs/OLDER_GPUS.md` + `/root/atomic-engine/docs/BATCHING.md`.

---

## Lampiran B: Perintah Build & Uji Minimum (Cheat Sheet untuk Builder)

```bash
# 0. Selalu bekerja di dalam CT 102, bukan host PVE
pct exec 102 -- bash -lc 'cd /opt/ai-stack/pascal-infer && ls'

# 1. Bangun kernel (CUDA 12.4 native di CT 102)
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu
export PATH=/usr/local/cuda/bin:$PATH
cd /opt/ai-stack/pascal-infer/kernels
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_COMPILER=/bin/nvcc \
      -DCMAKE_BUILD_RPATH=/usr/lib/x86_64-linux-gnu \
      -DCMAKE_INSTALL_RPATH=/usr/lib/x86_64-linux-gnu
cmake --build build -j4

# 2. Verifikasi binary TIDAK memakai stub libcuda Debian lama
readelf -d build/libpascal_sm61.so | grep -i 'runpath\|rpath\|cuda'
nm -D build/libpascal_sm61.so | grep -i cuInit   # harus resolve ke libcuda.so.1 asli

# 3. Verifikasi tidak ada instruksi AVX-512 di objek CPU (harus kosong!)
objdump -d build/CMakeFiles/avx2_experts.dir/cpu/avx2_experts.cpp.o | grep -c '%zmm'

# 4. Uji paritas kernel
ctest --test-dir build --output-on-failure

# 5. Jalankan server staging (WAJIB port 18100, bukan 8080)
cd /opt/ai-stack/pascal-infer
cargo build --release -p pascal-inferd
./target/release/pascal-inferd --config config/pascal-infer.toml --bind 127.0.0.1:18100

# 6. Uji cepat fungsional + TPS
curl -s http://127.0.0.1:18100/health | jq
curl -s http://127.0.0.1:18100/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen2.5-Coder-7B","messages":[{"role":"user","content":"Tulis fungsi Rust fizzbuzz"}],"max_tokens":128,"stream":true}'

# 7. Sebelum tes GPU: kosongkan VRAM model idle llama-swap (sopan!)
curl -s -X POST http://127.0.0.1:8080/unload && nvidia-smi
```
