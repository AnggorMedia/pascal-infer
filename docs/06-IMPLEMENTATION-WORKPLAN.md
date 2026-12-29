> **Historical design document (December 2025, Indonesian body).** Predates the production architecture in docs/10-12; retained for provenance. Current documentation: README.md and docs/10-12.

# 06 — Rencana Implementasi Eksekusi (Workplan untuk Model Pelaksana)

> Dokumen ini adalah **instruksi kerja**, bukan blueprint konsep (itu di `01`–`05`).
> Pembaca yang dituju: model/engineer yang akan **menulis kode** di `/opt/ai-stack/pascal-infer/`.
> Setiap tugas punya **ID**, **Definition of Done (DoD)** yang bisa diuji dengan perintah, dan **gate** yang
> harus lulus sebelum fase berikutnya boleh dimulai. Jangan melompati gate.

---

## 0. Aturan Kerja (baca sebelum menulis baris pertama)

1. **Bahasa**: Rust (control plane) + C/CUDA (`kernels/`, di-compile dengan `nvcc -arch=sm_61`). Tidak ada C++ di Rust, tidak ada `cudaMalloc` besar di C.
2. **Satu fase = satu PR = satu gate**. Commit format: `feat(p1): dp4a matvec parity` / `fix(p3): kv page stride`.
3. **Dilarang** (akan gagal di sm_61 / merusak target): `__half2` MMA, `wmma`, `mma.sync`, `cp.async` (Ampere), `__shfl_down_sync` pada tipe 64-bit, `atomicMax` float, shared memory `> 48 KiB`, `-arch=sm_70+`, AVX-512, `cudaMallocManaged` untuk bobot, dan `cudaMalloc` di jalur request.
4. **Setiap artefak wajib punya pembanding**: kernel vs referensi CPU/`cublasSgemm`; tokenizer vs `llama-tokenize`; TPS vs baseline `llama.cpp` di engine lama. Tidak ada "kayaknya benar".
5. **Uji di CT 102 langsung** (`pct exec 102 -- bash -lc '…'`), bukan di container build. Container `ghost-build` hanya untuk kompilasi Rust jika native bermasalah.
6. **Ukur sebelum optimasi**: setiap fase menutup dengan angka di `bench/RESULTS.md` (tanggal, commit, model, sesi, t/s, VRAM, RSS).
7. **Jangan menyentuh** container produksi yang sedang hidup (`litellm*`, `llama-swap`, `open-webui`, `prometheus`, `grafana`, `searxng`, `nvidia-gpu-exporter`) sebelum Fase 8 selesai dan cutover disetujui. Port uji: `18100`.

---

## 1. Peta Ketergantungan (critical path)

```
T0.1 toolchain Rust native ─┐
T0.2 vmm_probe.cu ──────────┤
T0.3 skeleton workspace ────┴─> T1.1 FFI header ─> T1.2 dp4a matvec ─> T1.3 wide-dequant+cuBLAS
                                                          │                    │
T2.1 GGUF reader ─> T2.2 tokenizer parity ────────────────┴────────┬───────────┘
                                                                    v
                                                     T3.x Dense 1.5B end-to-end (GATE-3: ≥40 t/s)
                                                                    v
                                                     T4.x MoE 35B-A3B + expert cache (GATE-4: ≥20 t/s)
                                                                    v
                                        T5.x PagedKV + Radix + continuous batching (GATE-5: 4 sesi ≥17 t/s each)
                                                                    v
                                     T6.x Gateway OpenAI-compat (GATE-6: 6 sesi stabil 60 menit)
                                                                    v
                                T7.x Mode A/B sidecar switch (GATE-7: attach <1 s, restore <2,5 s)
                                                                    v
                                T8.x Soak 24 jam + packaging + cutover (GATE-8)
```

Paralel yang aman: `T2.x` (loader/tokenizer) bisa jalan bersamaan dengan `T1.x` (kernel) — dua orang/dua worktree.

---

## 2. Fase 0 — Bootstrap Lingkungan (0,5 hari)

### T0.1 — Rust native di CT 102
Fakta: **CT 102 belum punya Rust**; hanya container `ghost-build` yang punya. Jangan bergantung pada container (produksi harus mandiri).
```bash
pct exec 102 -- bash -lc '
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.83.0
  . "$HOME/.cargo/env"; rustc -V; cargo -V
  rustup component add clippy rustfmt'
```
DoD: `rustc -V` = 1.83.x di CT 102 tanpa container. Gate: tidak ada.

### T0.2 — `kernels/tests/vmm_probe.cu` (artefak pertama, wajib)
Ini **bukan** opsional: hasil probe menentukan jalur allocator. Fakta terverifikasi di mesin ini (driver `580.178.04`, CUDA 12.4):
`VMM_SUPPORTED=1`, granule `2.097.152` B, `AddressReserve/Create/Map/SetAccess` sukses, aliasing handle sukses, releak+remap ulang sukses.
Implementasi probe harus memakai **driver API** (`cuda.h`, `-lcuda`) karena header runtime Debian tidak mengekspos `cudaDevAttrVirtualMemoryManagement`:
```c
cuInit(0); cuDeviceGet(&dev, 0); cuCtxCreate(&ctx, 0, dev);          // JANGAN query sebelum cuInit
cuDeviceGetAttribute(&vmm, 102 /* VMM_SUPPORTED */, dev);
cuMemGetAllocationGranularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM); // harap 2 MiB
// uji: reserve 32 MiB, create+map 32 MiB, kernel tulis, verify host, unmap+release
// uji: 1 handle -> 2 VA (aliasing), tulis via VA-A, baca via VA-B
// uji: release 8 MiB lalu create 8 MiB + map ke celah VA yang sama
printf("vmm=%d granule=%llu alias=%d remap=%d\n", ...);
```
DoD: binary mencetak `vmm=1 granule=2097152 alias=1 remap=1` dan keluar `0`. Jika `vmm=0` → engine memakai jalur fallback slab (lihat T3.2), **jangan** hard-fail.

### T0.3 — Skeleton workspace
```
Cargo.toml (workspace, resolver=2, edition 2021 — BUKAN 2024, lihat AGENTS Jebakan #2)
crates/{pascal-inferd,pascal-sched,pascal-mem,pascal-gguf,pascal-tok,pascal-models,pascal-kernels-ffi}
kernels/{include/pascal_sm61.h, src/*.cu, src/*.cpp, tests/, CMakeLists.txt}
bench/{prompts/, bench_tps.sh, RESULTS.md}
ops/{systemd/*.service, env.example}
```
`CMakeLists.txt` wajib: `set(CMAKE_CUDA_ARCHITECTURES 61)`, `-O3 --use_fast_math -lineinfo`, link `cublas cuda`, tanpa `rpath`.
DoD: `cmake -B build -G Ninja && ninja -C build` menghasilkan `build/libpascal_sm61.so` + `build/vmm_probe`; `cargo build --workspace` sukses (crate kosong dengan `lib.rs` dummy).

---

## 3. Fase 1 — Kernel Library + FFI (3 hari)

| ID | Tugas | Berkas | DoD (perintah) |
|---|---|---|---|
| T1.1 | Salin + rapikan header C-ABI | `kernels/include/pascal_sm61.h` | Semua fungsi di `docs/02` §1–§9 ada; `nm -D build/libpascal_sm61.so \| grep pascal_ \| wc -l` ≥ jumlah fungsi |
| T1.2 | Port `__dp4a` matvec dari `atomic-engine/engine/src/poly/wide_mmvq.cu` | `src/matvec_dp4a.cu` | Parity vs CPU-int8 untuk `M∈{1,2,4}`, semua K (2048..9216), `max_abs_err < 2e-2` relatif |
| T1.3 | Wide-dequant → `cublasSgemm` FP32 | `src/dequant_wide.cu` | Parity vs `cublasSgemm` FP32 murni pada bobot hasil dequant: `cosine > 0.9999` |
| T1.4 | Router top-k + softmax + shared-expert gate | `src/router.cu` | Vs referensi CPU: indeks expert identik untuk 10.000 vektor acak; tie-break deterministik |
| T1.5 | RMSNorm + RoPE (NeoX & partial) + residual fused | `src/norm.cu` + `src/rope.cu` | Error < 1e-5 fp32; RoPE frekuensi cocok dengan `ref_rope.py` |
| T1.6 | Attention flash (page-major, KV terkuantisasi Q8_0 + Q4_0) | `src/attn_flash_sm61.cu` | Vs referensi fp32 (beban kecil): `max_rel_err < 3e-2` (Q8_0) / `< 8e-2` (Q4_0); **shared mem ≤ 48 KiB**, 1 blok = 1 query tile. *Tercapai: 1.0e-04 (Q8_0), 9.9e-05 (Q4_0), shared 16.5 KiB* |
| T1.7 | Quantize akt Q8_1 + KV quantize/dequant | `src/quant_act.cu`, `src/kv_quant.cu` | Round-trip `error < 1e-3`; throughput ≥ 30 GB/s (diukur `bench/qact`) |
| T1.8 | Sampler: temp/top-p/top-k/min-p + RNG deterministik | `src/sampler.cu` | Seed sama → token sama, 1.000 langkah |
| T1.9 | Recurrent state (DeltaNet/ShortConv) + PLE table lookup (opsional) | `src/recurrent.cu`, `src/ple.cu` | Hanya jika Fase 4 memilih model yang butuh; parity vs `inkling2.cu`/`qwen4_gdn*` |
| T1.10 | Harness parity otomatis | `kernels/tests/parity_main.cpp` | `./build/parity --all` cetak tabel PASS/FAIL, exit≠0 jika ada FAIL |

**Gate-1**: T1.10 semua PASS; `nvcc` tidak menghasilkan warning `sm_61` deprecated; tidak ada simbol `wmma`/`mma` di `cuobjdump -sass`.

> **STATUS 2026-12-21: Gate-1 LULUS** lewat `scripts/gate1.sh` — build bersih, `35` simbol `pascal_*` diekspor (32 dideklarasikan), tidak ada instruksi tensor core di SASS, tanpa warning `sm_61`, `parity --all` 46 uji PASS, `quantize_act_q8_1` `83.7 GB/s` (gate 30).
> Catatan terbuka: semua kernel masih berjalan di **legacy default stream** (`pascal_stream_sync(id)` tidak menunggunya — lihat Jebakan #10). Stream per-request menyusul di T2.4 saat graph eksekusi dibangun.

---

## 4. Fase 2 — Loader GGUF + Tokenizer (2 hari)

| ID | Tugas | DoD |
|---|---|---|
| T2.1 | `pascal-gguf`: reader v3 + `GgufSet` shard `-00001-of-00002` | **SELESAI** — lihat blok status di bawah |
| T2.2 | Dequant K-quant (Q4_K/Q6_K/Q5_K) + Q8_0/Q4_0/F16/BF16 → f32 (host, AVX2) dan `vec_dot` dp4a Q4_K/Q6_K × Q8_K (device) | Dequant 1 tensor → `cosine > 0.9999` vs `gguf-py`; `vec_dot` K-quant ≈ skalar referensi `rel < 2e-3` |
| T2.3 ✅ | `pascal-tok`: BPE (Qwen/GPT-2 style) + chat template dari GGUF `tokenizer.chat_template` | `bench/tok_parity.sh`: 200 prompt → token ID **identik** dengan `llama-tokenize` — **LULUS 200/200** (Qwen2.5-Coder-1.5B, lfm3-1.7b) dan 120/120 (Qwen4-35B qwen4exp) |
| T2.4 | Layout planner: petakan tensor → `ArenaRole` (core/KV/expert) + hitung anggaran per model | `pascal-plan --model X` cetak tabel chunk `2 MiB`; total ≤ `7.424 MiB` untuk VRAM |

> **STATUS 2026-12-21: T2.1 SELESAI.** `crates/pascal-gguf` (parser + `GgufSet` + bin `gguf_dump`),
> `cargo test -p pascal-gguf` 8 uji PASS (unit sintetis semua tipe metadata, penolakan berkas rusak,
> 4 model sungguhan, MoE 35B 2-shard). Waktu parse: 1.7B/35B-shard1 `~200–330 ms` per berkas,
> cukup untuk stdout progres saat model dimuat.

**Keputusan T2.1 — `pread`, bukan `mmap`.** DoD awal minta `mmap`. Yang dipakai: header+metadata dibaca
berurutan lewat `BufReader`, data tensor dibaca on-demand via `read_tensor_into` (`seek`+`read_exact`
pada fd yang sudah dipegang). Alasan: (a) model 20+ GB dengan RAM 24 GB — `mmap` + page-cache reclaim
membuat latensi per-token tak terprediksi, sementara `pread` memberi kita kendali eksplisit kapan
halaman di-pin/di-evict, sejalan dengan desain offload berlapis (RAM→zram→NVMe); (b) `mmap` 20 GB di
proses berumur panjang menahan page cache yang justru dibutuhkan `ExpertStore`; (c) pembacaan urut
sekuensial dari NVMe tetap saturasi bandwidth. `read_tensor_into` sudah menerima buffer pemanggil,
jadi nanti bisa langsung jadi `cudaMemcpyAsync` dari pinned staging buffer (T3.2).

**Temuan nyata dari berkas model di CT 102** (dipakai untuk menajamkan T2.2/T2.4):

| Berkas | Arch | Tensor | Data | Tipe yang benar-benar ada |
|---|---|---|---|---|
| `Qwen2.5-Coder-1.5B-Instruct-GGUF.gguf` | qwen2 | 339 | 1.76 GiB | Q8_0 (198), F32 (141) |
| `qwen2.5-coder-7b-instruct-q4_k_m.gguf` | qwen2 | — | 4.35 GiB | Q4K (169), Q6K (29), F32 (141) |
| `Qwen3.5-4B-GGUF.gguf` | qwen35 | 426 | 2.54 GiB | Q4K, Q6K, Q5K, Q8_0, F32 |
| `Spark-X2.6-4B-Q4_K_M.gguf` | spark2_5 | 291 | 3.30 GiB | Q4K, Q6K, Q8_0, BF16, F32 |
| `lfm3-1.7b.gguf` | lfm3 | 287 | 1.71 GiB | Q8_0 (154), F32 (133) |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001/2` | qwen4exp | 912 | 34.73 GiB | IQ3S, IQ2S, BF16, IQ3XXS, IQ2XXS, IQ2XS, Q4K, Q8_0, Q6K, Q5K, IQ4XS, IQ1M, F32 |

Konsekuensi yang **mengubah rencana**:

1. **Target Dense butuh Q4_K + Q6_K lebih dulu, bukan IQ3_XXS.** Fase 3 memakai 1.5B (Q8_0 murni) →
   7B Q4_K_M (Q4K+Q6K). Jadi T2.2 dipersempit ke K-quant K-style (Q4_K/Q6_K/Q5_K) + Q8_0/Q8_K;
   keluarga IQ (`IQ3_XXS/IQ3_S/IQ2_*`, LUT `iq_parity.cpp`) baru wajib di Fase 4 (MoE 35B). Alasan
   urutan: 1.5B Q8_0 bisa end-to-end dengan kernel yang sudah ada (T1.3/T1.6), sehingga paritas
   numerik & loop decode bisa dibuktikan sebelum menambah 13 tipe kuantisasi.
2. **Tokenizer dikerjakan sebelum K-quant** (T2.3 sebelum T2.2) karena tanpa tokenizer tidak ada
   input prompt untuk uji end-to-end; dequant K-quant tidak memblokir jalur 1.5B sama sekali.
3. **Expert dipaket 3D** `blk.N.ffn_{gate,up,down}_exps.weight` = `[n_embd, n_ff_exp, n_expert]`
   (256 expert → 123 tensor expert untuk 41 layer), **bukan** satu tensor per expert. `ExpertStore`
   (T4.2) harus mengiris per-expert dari tensor 3D — satu `pread` per expert per layer, offset =
   `expert_idx * n_ff_exp * n_embd` — bukan memetakan berkas per expert. Ini juga berarti chunk VRAM
   untuk expert berukuran `n_embd*n_ff_exp` byte (≈ 0.5–1 MiB), masih di bawah granularitas 2 MiB
   VMM, jadi alokasi expert harus menggabungkan beberapa expert per chunk (5 expert per chunk 2 MiB).
4. **`attention.head_count_kv` bisa berupa ARRAY** (`lfm3-1.7b.gguf`: 24 entri, `0` untuk layer
   non-attention) — loader model wajib menerima skalar *atau* array per-layer, dan layer dengan
   `kv_heads = 0` bukan layer attention (LFM2/3 memakai blok konvolusi).
5. **Shard terakhir sering hanya 1 tensor raksasa** (35B shard-2: `output.weight` 20.27 GiB, 3 kunci
   metadata, tanpa `general.architecture`). `GgufSet::open` karena itu hanya membandingkan arsitektur
   bila kedua sisi punya metadata itu, dan metadata set diambil dari shard 0.
6. `qwen4exp` (35B) punya tensor non-standar: `attn_qkv_gate` (fused QKV), `ffn_gate_inp_shexp`,
   `hc_attn_{norm,up,down_inject}`, `hc_ffn_*` — **bukan** arsitektur llama.cpp biasa, jadi jangan
   berasumsi paritas dengan `llama.cpp` untuk model ini; parity Fase 4 harus dari referensi Python
   (`gguf-py` + implementasi rujukan) atau `llama.cpp` yang memang mendukung arch tersebut.

### Status T2.3 — SELESAI (2026-12-21)

`crates/pascal-tok` berisi empat modul + satu binari uji:

| berkas | isi |
|---|---|
| `src/bytes.rs` | peta byte↔unicode GPT-2 (`build_tables()`), spasi → `Ġ` U+0120, tabel bolak-balik diuji |
| `src/pre.rs` | `PreKind{Gpt2,Llama3,Qwen2,Qwen35}` + `PreSpec{kind,ignore_merges,add_bos}`; `split_words()` memindai alternatif **berurutan & greedy** seperti `llama_vocab_regex_split` |
| `src/bpe.rs` | `Bpe::from_parts(tokens, merges, ignore_merges)`; merge memilih `(rank terkecil, indeks kiri terkecil)` satu bigram per iterasi; fallback token byte `<0xXX>` |
| `src/lib.rs` | `Vocabulary::from_gguf(&GgufSet)`, `encode(text, add_bos, parse_special)`, `decode()`, `chat_template()`; token kontrol/user-defined dikenali sebagai id tunggal |
| `src/bin/tok_dump.rs` | CLI pembanding: `-m model.gguf --ids [--no-bos] [--parse-special]`, format keluaran sama dengan `llama-tokenize --ids` |
| `tests/paritas.rs` | roundtrip decode, golden token-id dari llama.cpp, token spesial, cek `pre` per model (dilewati bila model tidak ada) |
| `bench/gen_prompts.py` | 200 prompt deterministik (seed 20251221) mencakup prosa ID/EN, kode Rust/Python/JS/SQL/JSON/bash, markdown, angka/UUID/hex, emoji/aksen/CJK/Arab/Kiril/Thai/Devanagari, ekstrem spasi, token spesial chat, prompt acak charset |
| `bench/tok_parity.sh` | bandingkan id per prompt, cetak 5 mismatch pertama + ringkasan; `--no-escape` wajib (default `llama-tokenize` memproses escape sehingga `\'` berubah jadi `'`) |

**Hasil ukur**

| model | prompt | identik | catatan |
|---|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct (qwen2) | 200 | **200/200** | |
| lfm3-1.7b (llama3, `ignore_merges`) | 200 | **200/200** | |
| Qwen3.5-4B (qwen35) | 120 | **120/120** | |
| Qwen4-35B-A3B (qwen4exp, pre `qwen4`) | 120 | **120/120** | shard 1 saja, tidak perlu baca tensor |

Kecepatan `encode` 72.907 char → 22.010 token: **17 ms** (pascal-tok) vs **283 ms** (`llama-tokenize`, termasuk load model) — keduanya menyertakan load 1,85 GB metadata file. Angka murni encode ≈ 0,05 ms per prompt pendek.

**Jebakan yang ditemukan (masuk AGENTS.md Jebakan #13)**
1. `\p{N}{1,3}` pada pre `llama3` di llama.cpp adalah `rep(N,1,3)` **greedy dari kiri** (`1234567890` → `123|456|789|0`), bukan pengelompokan 3-dari-kanan. Sempat salah menerapkan varian `num3_right`.
2. `\s*[\r\n]+` harus **leftmost-longest** berakhir di CR/LF, bukan seluruh run spasi: `"a   \n"` → `"a"` + `"   \n"`.
3. `tokenizer.ggml.add_bos_token` sering **tidak ada**; nilai default bergantung pada nama pre (`llama3`/`lfm2` → true, sisanya false). lfm3-1.7b menyimpan `false` eksplisit; bila metadata dibaca salah, BOS palsu muncul dan semua id bergeser (gejala: 40/40 mismatch).
4. `Bool` di metadata GGUF bisa juga ditulis sebagai `UINT32 0/1` — baca keduanya (`meta_bool()`).
5. `ignore_merges` adalah properti **nama pre** (`llama3`, `qwen4`), bukan properti jenis pola; `qwen35` dan `qwen4` memakai pola regex identik tetapi flag berbeda.

**Urutan kerja Fase 2 (revisi)**: T2.3 tokenizer → T2.2 K-quant dequant+vec_dot → T2.4 planner
(planner butuh daftar peran tensor yang baru pasti setelah T2.2 tahu tipe tiap bobot).

**Gate-2**: muat 3 model berbeda (MoE 35B, MoE 30B, Dense 7B) tanpa OOM; tokenizer 200/200 identik.

---

## 5. Fase 3 — End-to-End Dense Kecil (2 hari) → bukti pertama

Target model: `Qwen2.5-Coder-1.5B-Instruct-GGUF.gguf` (paling kecil, cepat iterasi).

| ID | Tugas | DoD |
|---|---|---|
| T3.1 | `pascal-models`: graph Dense (embed → N×[norm,attn,norm,mlp] → norm → head) | Prefill 128 token → logits `cosine > 0.999` vs `llama.cpp` (`--logits-all`) |
| T3.2 | `pascal-mem`: `VmmArena` (VA window 8 GiB, chunk 2 MiB, `ArenaRole`) + `SlabArena` fallback | `cargo test -p pascal-mem`: grow/shrink 3.500 chunk tanpa fragmentasi; `POST /v1/vram` mengembalikan ≥ 500 MiB ke `nvidia-smi` |
| T3.3 | Decode loop + KV append (single session, halaman 32 token) | 128 token generate; output deterministik (temp 0) & sama dengan referensi greedy |
| T3.4 | `bench/bench_tps.sh` + `bench/RESULTS.md` | Angka t/s tercatat (prompt 7B & 1.5B, prefill+decode terpisah) |

**Gate-3 (angka)**: Dense 1.5B **≥ 40 t/s** decode 1 sesi; Dense 7B (`qwen2.5-coder-7b-instruct-q4_k_m.gguf`) **≥ 18 t/s**. Jika < 70 % target → profiling `nsys` sebelum lanjut (kemungkinan: salah pilih jalur dp4a vs SGEMM, atau bobot dibaca 2×).

---

## 6. Fase 4 — MoE 35B-A3B + Offload Bertingkat (4 hari) → inti proyek

| ID | Tugas | DoD |
|---|---|---|
| T4.1 | `pascal-models`: graph MoE (router top-k, shared expert, expert FFN) | Prefill 1 layer parity vs `llama.cpp`; MoE 30B & 35B keduanya jalan |
| T4.2 | `ExpertStore`: chunk VRAM (`ElasticExpertCache`) + pinned RAM + zram + `.pskv` NVMe, LRU + LFU-aging | Hit-rate log; expert miss < 15 % di chat, < 30 % di coding agent |
| T4.3 | Pipeline `cuMemcpyAsync` H2D per-expert dengan 2 stream + prefetch router-lookahead 1 layer | Decode tidak pernah `cudaStreamSynchronize` di jalur H2D (cek `nsys`: overlap > 60 %) |
| T4.4 | Pinned host buffer pool (`16 GiB`) + `mlock` + `MADV_DONTDUMP` | `grep VmLck /proc/<pid>/status` ≈ 16 GiB; RSS tidak tumbuh selama 1 jam |
| T4.5 | `POST /v1/vram` (release/grow) + `GET /v1/stats` (hit-rate, VRAM, chunk map) | Endpoint berfungsi; VRAM `nvidia-smi` turun dalam < 200 ms |
| T4.6 | `llama-swap` style warm-hibernate (Mode B) untuk MoE: parkir KV ke `.pskv`, release VRAM | Restore < 2,5 s untuk 35B-A3B konteks 4K |

**Gate-4**: `Qwen4-35B-A3B` (IQ3_XXS + ngram) **≥ 20 t/s** 1 sesi, `Qwen3-Coder-30B` **≥ 17 t/s** 1 sesi, `Qwen3.6-35B` **≥ 19 t/s**. Semua dengan VRAM ≤ 7.424 MiB dan tanpa OOM 30 menit.

---

## 7. Fase 5 — Paged KV, Radix Prefix, Multi-Session (4 hari)

| ID | Tugas | DoD |
|---|---|---|
| T5.1 | `PagedKvPool`: halaman 32 token, tabel `PascalDevRef[]` per sesi | 8 sesi × 4K konteks tanpa fragmentasi > 3 % |
| T5.2 | Radix prefix tree + **handle aliasing** (`pascal_vmm_map_existing`, refcount per handle) | 6 sesi prefix 8K identik → VRAM KV ≈ 1× prefix + 6× ekor (diverifikasi via `GET /v1/stats`) |
| T5.3 | COW halaman parsial saat diverge | Diverge di token 4000: isi KV sesi lain tidak berubah (bit-exact test) |
| T5.4 | Scheduler **continuous batching** decode `M ≤ 4` per langkah + prefill chunk 512 token | 6 sesi aktif: decode per-sesi ≥ 17 t/s; latensi p99 antar-token < 120 ms |
| T5.5 | Swap KV sesi idle ke pinned RAM / zram, admission control `max_sessions` | 20 sesi "tidur" + 6 aktif; swap-in < 20 ms/sesi |
| T5.6 | Isolation: `session_id` + API key per user, tidak ada kebocoran KV antar sesi | Test 2 sesi paralel dengan prompt berbeda; output tidak saling silang |

**Gate-5**: 4 sesi paralel pada 35B-A3B masing-masing **≥ 20 t/s** (total ≥ 80 t/s throughput), 6 sesi ≥ 17 t/s/sesi.

---

## 8. Fase 6 — Gateway OpenAI-Compatible (2 hari)

| ID | Tugas | DoD |
|---|---|---|
| T6.1 | `pascal-inferd`: `POST /v1/chat/completions` (stream & non-stream), `/v1/completions`, `/v1/models`, `/healthz` | `curl` + `openai` python client sukses; SSE token-by-token < 30 ms |
| T6.2 | `tools`/`function calling` + `response_format` json | Tes dengan schema sederhana; keluaran valid JSON 95 % (temp 0 + grammar kasar) |
| T6.3 | Auth `Authorization: Bearer <key>` per user, rate limit, `max_tokens`, `stop`, cancel (`Ctrl-C` → `pascal_cancel`) | Request dibatalkan melepas slot dalam < 50 ms |
| T6.4 | Metrik Prometheus: `tps`, `queue_depth`, `kv_pages_used`, `expert_hit_rate`, `vram_bytes` | `curl :18100/metrics` terparse; dashboard Grafana minimal (opsional) |
| T6.5 | Model registry + routing model→engine (mirip `llama-swap`), `pascal-inferd.toml` | Dua model terdaftar, switch via API tanpa restart |

**Gate-6**: 6 sesi 60 menit campuran (chat + coding agent) tanpa crash/leak; RSS stabil ±2 %; tidak ada `cudaErrorMemoryAllocation`.

---

## 9. Fase 7 — Sidecar Mode A/B (2 hari)

| ID | Tugas | DoD |
|---|---|---|
| T7.1 | Mode A: Dense ≤3B (`qwen2.5-coder-1.5b`, `lfm3-1.7b`) pinjam chunk dari `ElasticExpertCache` | Attach < 1 s; MoE sesi aktif tidak drop > 15 % t/s selama attach |
| T7.2 | Mode B: Dense 4B–9B (`Qwen3.5-4B`, `Qwen3VL-4B`, `DeepSeek-R1-Distill-7B`, `Ornith-1.5-9B`) warm-hibernate MoE | Restore < 2,5 s; `min_dwell_ms = 2500`, `sidecar_ttl_secs = 120` dihormati |
| T7.3 | Kebijakan anti-thrash: tolak switch jika dwell < 2,5 s; log alasan | 100 switch acak → 0 thrash (< 2 switch/menit) |
| T7.4 | Fallback aman: jika VRAM tidak cukup → 503 dengan `retry_after`, bukan OOM | Uji 3 model hidup bersamaan |

**Gate-7**: A→B→A 20 kali, tidak ada OOM, tidak ada KV corruption (output identik sebelum/sesudah switch).

---

## 10. Fase 8 — Hardening, Soak, Packaging, Cutover (2 hari)

| ID | Tugas | DoD |
|---|---|---|
| T8.1 | Soak 24 jam: 6 sesi sintetis, pola chat+coding, `pascal-bench client` | 0 crash, memori datar, `nvidia-smi` tanpa Xid, log bersih |
| T8.2 | Chaos: matikan klien, prompt 30K, `max_tokens` besar, 20 sesi sekaligus, GPU reset simulasi | Semua pulih; `systemd Restart=always` jalan |
| T8.3 | `ops/systemd/pascal-inferd.service` + `ops/env.example` + `ops/README-DEPLOY.md` | `systemctl enable --now` sukses di CT 102; start < 8 s (warm) |
| T8.4 | Benchmark final vs baseline engine lama, tulis `docs/07-BENCHMARK-REPORT.md` | Tabel: model × sesi × t/s × VRAM × RSS, plus perbandingan `llama.cpp`/`Strata`/`Atomic` |
| T8.5 | Cutover: `llama-swap` → `pascal-inferd` di belakang LiteLLM (**hanya setelah persetujuan user**) | LiteLLM route `/v1` ke `:18100`; rollback < 1 menit |

**Gate-8**: Gate-4/5/6/7 terulang di build final; laporan benchmark ada; user menyetujui cutover.

---

## 11. Definition of Done Global (KPI yang harus diukur, bukan diklaim)

| KPI | Target | Cara ukur |
|---|---|---|
| Decode 1 sesi 35B-A3B | ≥ 20 t/s | `bench/bench_tps.sh --model qwen4-35b-a3b --sessions 1 --tokens 256` |
| Decode 4 sesi | ≥ 20 t/s/sesi | `--sessions 4` |
| Decode 6 sesi | ≥ 17 t/s/sesi | `--sessions 6` |
| Prefill coding agent 8K | ≥ 250 t/s | `--prompt-len 8192` |
| TTFT 8K prefix (cache hit) | < 300 ms | `--radix-hit` |
| VRAM | ≤ 7.424 MiB fisik | `nvidia-smi` selama bench |
| RSS host | ≤ 22 GiB (termasuk 16 GiB pinned) | `ps -o rss` |
| Expert hit-rate chat | ≥ 85 % | `GET /v1/stats` |
| Uptime 24 jam | 0 crash | T8.1 |

---

## 12. Risiko & Mitigasi (ringkas, operasional)

| Risiko | Deteksi | Mitigasi |
|---|---|---|
| Driver host di-downgrade → VMM hilang | `vmm_probe` saat start | `SlabArena` fallback otomatis (T3.2), VA tetap `uint64_t` |
| Expert thrashing di coding agent | hit-rate < 70 % | Naikkan `ElasticExpertCache` 256 MiB, atau `--cpu-moe` untuk layer terdingin |
| OOM di tengah serving | `cudaErrorMemoryAllocation` | Admission control + `POST /v1/vram` release + tolak sesi baru (503) |
| Throughput jatuh setelah 6 sesi | `tps` per sesi turun > 30 % | Batasi `M ≤ 4` decode, antrekan sisanya; cek `nsys` untuk serialisasi stream |
| Tokenizer beda 1 token | parity test gagal | Blokir rilis; perbaiki pre-tokenizer regex (Qwen pakai `\p{L}` Unicode) |
| Zram menekan page cache GGUF | `zram` usage > 4 GiB | Turunkan `zram` ke 4 GiB, pastikan `.pskv` di NVMe, `MADV_DONTNEED` pada mmap dingin |

---

## 13. Prompt Bootstrap untuk Model Pelaksana (salin apa adanya)

```text
Kamu mengerjakan /opt/ai-stack/pascal-infer (CT 102, Quadro P4000 sm_61, driver 580.178.04, CUDA 12.4 di /usr/bin/nvcc).
Baca berurutan: AGENTS.md → docs/01 → docs/02 → docs/03 → docs/04 → docs/05 → docs/06 (workplan ini).
Aturan keras: sm_61 hanya (tanpa tensor core), tanpa cudaMalloc di jalur request, tanpa AVX-512, edition 2021,
rustc native di CT 102 (belum terpasang — kerjakan T0.1), uji selalu lewat `pct exec 102`.
Mulai dari T0.1 → T0.2 (vmm_probe WAJIB, ekspektasi vmm=1 granule=2097152) → T0.3 → Fase 1.
Jangan lanjut fase berikutnya sebelum gate fase sebelumnya lulus dan angkanya ditulis di bench/RESULTS.md.
Jangan menyentuh container produksi (litellm, llama-swap, open-webui) sampai Fase 8.
Referensi port: /root/atomic-engine/engine/src/{poly,kernels/cuda,kernels/cpu} dan /opt/ai-stack/ghost-infer/src.
```

---

## 14. Rencana 10 Hari Pertama (kalender kerja)

| Hari | Pekerjaan | Keluaran |
|---|---|---|
| 1 | T0.1–T0.3 | Rust native, `vmm_probe` (`vmm=1`), skeleton build hijau |
| 2 | T1.1–T1.3 | FFI header, dp4a matvec parity, wide-dequant+SGEMM parity |
| 3 | T1.4–T1.7 | Router/norm/RoPE/attention KV-quant parity |
| 4 | T1.8–T1.10 + Gate-1 | Harness parity `--all` PASS |
| 5 | T2.1–T2.4 | GGUF 35B termuat, tokenizer 200/200 identik |
| 6 | T3.1–T3.2 | Dense 1.5B prefill parity, `VmmArena` lulus test |
| 7 | T3.3–T3.4 + Gate-3 | Token pertama dari engine sendiri + angka t/s |
| 8–9 | T4.1–T4.4 | MoE 35B-A3B decode dengan expert cache |
| 10 | T4.5–T4.6 + Gate-4 | ≥ 20 t/s, `/v1/stats`, warm-hibernate |
