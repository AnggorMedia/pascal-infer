> **Historical design document (December 2025, Indonesian body).** Predates the production architecture in docs/10-12; retained for provenance. Current documentation: README.md and docs/10-12.

# Laporan Recon Engine Inference — CT 102 `llm-core`, Quadro P4000 8 GB (sm_61)

Tanggal recon: 2026-12-21. Semua pembacaan READ-ONLY (`pct pull` / `pct exec ... grep`). Tidak ada file di CT 102 yang diubah.

Tujuan: kumpulkan angka & pelajaran teknis nyata agar implementasi `pascal-infer` (`/opt/ai-stack/pascal-infer`) bisa menyamai/melewati TPS engine yang sudah jalan di mesin ini (gateway multi-session, MoE + Dense, target ≥20 t/s).

---

## 0. Lingkungan terukur (pct exec 102)

- GPU: Quadro P4000, 8192 MiB, driver 580.178.04, power limit 105 W.
- CPU: i5-8400T, `nproc` = **4** (ini penyebab utama plafon decode).
- RAM: 24000 MB total. Swap: partisi/file **4096 MB** (terpakai ±1,3 G). zram0 ada: `disksize 8265891840` (~7,9 GB), `algo zstd` (aktif: `/sys/block/zram0/comp_algorithm` = `[zstd]`). `vm.swappiness = 10`. Zswap = 0.
- Container jalan: `llama-swap`, `litellm`, `open-webui`, `prometheus`, `grafana`, `nvidia-gpu-exporter`, `ghost-build`, `searxng`, `litellm-db`, `litellm-redis`. Stop (dipakai on-demand): `strata-inkling`, `strata-qwen36`, `strata-ink2iq2`, `atomic-qwen4`, `atomic-qwen4u`.
- `llama-server --version` di container llama-swap: **1.1.0-dev (build 1, commit e94d1c8)**, GNU 13.3.0.
- Image llama-swap: `ghcr.io/mostlygeek/llama-swap:unified-cuda` (`/opt/ai-stack/llama-swap/docker-compose.yml:3`).
- Build llama.cpp lokal: `nvidia/cuda:12.6.3-devel-ubuntu24.04` (`/opt/ai-stack/llama-cpp/Dockerfile:1`).
- Ref upstream: `/opt/ai-stack/refs/llama.cpp` @ `d106dbe 2026-12-21` (satu-satunya isi `refs/` — **tidak ada `atomic-engine/` di `refs/`**; sumber Atomic ada di `/root/atomic-engine`, dan salinan wide_mm* di `/opt/ai-stack/polystrata-test/engine/src/poly/`).

---

## 1. Tabel benchmark (angka apa adanya)

### 1.1 Inkling-2-Mini GSQ-RCO (IQ3_S) — `/tmp`-copy dari `/opt/ai-stack/bench-strata/ATOMIC-2026-12-19.md`

| Engine | decode t/s | prompt t/s | VRAM (MiB) | sumber |
|---|---:|---:|---:|---|
| Strata (PolyStrata) | 10,1–12,7 | 28 | 6.475 | ATOMIC-2026-12-19.md:24 |
| Atomic Engine | 9,4–10,4 | **132** | 8.039 | :25 |
| bmoe | 11,5–11,8 | lebih cepat | 7.528 | :26 |
| llama.cpp | 3,7 | 9 | 7.281 | :27 |

Catatan: Atomic VRAM 8.039 MiB dari 8.192 = **tanpa headroom, rawan OOM** (`ATOMIC-2026-12-19.md:41-42`). Keunggulan tunggal Atomic = prompt processing (132 t/s @ ~2K prompt).

### 1.2 Qwen3.6-35B-A3B MTP — `bench-strata/ATOMIC-2026-12-19.md`

| Engine | decode | prompt | VRAM | ctx |
|---|---:|---:|---:|---|
| esm (hybrid cpu-moe + moe-cache) | 23–29 | 79 | 7.645 | 2048 |
| Strata | 21–37 | 44–48 | 7.411 | 8K+ |
| Atomic | 18,7–21,7 | **231,7** | 8.009 | — |
| colibri | 19,7 | — | — | — |
| bmoe | 17–18 | — | 7.636 | — |

(`:33-37`.) Prompt 231,7 t/s = 2,9× Strata. Build Atomic: `/root/atomic-engine` commit `2ce871f`, `cmake -DSTRATA_EXPERIMENTAL_SM60=ON` + ninja, target `strata-poly`, ~12 menit di 4 core; serve: `terminal/serve/server.py --engine strata --config strata-<tag>.json`. Tokenizer harus diekstrak per model dan ditaruh FLAT (vocab 200058 Inkling vs 248320 Qwen3.6) (`:43-44`).

### 1.3 Qwen3.6-35B-A3B, per-engine (`bench-strata/BMOE-2026-12-19.md`)

| Engine | decode | VRAM |
|---|---:|---:|
| bmoe Vulkan | 17,1 | 7.552 |
| bmoe CUDA | 17,1–17,9 | 7.636 |
| colibri | 19,7 (FT 0,86 s) | — |
| Strata | **21,3–37** | 7.411 |

`:19-23`. **Pelajaran penting:** CUDA vs Vulkan hampir identik → bottleneck = transfer expert RAM→GPU ±**2 GiB/s**, bukan compute (`:42-43`). bmoe-server v0.57.1, pak CUDA prebuilt 973 MB (libcublas/cudart 12.9), planner `--auto` 3-tier (VRAM cache / RAM cache / flash stream).

### 1.4 colibri & llama.cpp baseline (`bench-strata/COLIBRI-2026-12-19.md`)

| Model | decode | VRAM | catatan |
|---|---:|---:|---|
| Inkling UD-Q3_K_XL | 1–4 | 7.109–7.767 | CPU expert tail di 4 core lemah (`:15-17`) |
| Qwen3.6-35B MTP | 19,7 | 7.081–7.661 | prompt 42K tok @ ~50 t/s |
| Qwen3.8-27B dense | 2,7 | 6.677 | 1,6× llama.cpp (1,68) |

llama.cpp single-model (`:31-39`), semua dengan flag `--cpu-moe --ctx-size 4096 --cache q8_0 --flash-attn on`:

| Model | VRAM | decode | prompt |
|---|---:|---:|---:|
| LFM2.5-24B-A2B | 1.001 | 18,6 | 25 |
| gpt-oss-20b | 1.391 | 13,1 | 21 |
| Inkling UD-Q3_K_XL | 8.039 ⚠ | 7,0 | 9 |
| Qwen3-VL-4B-Thinking-1M | 2.961 | 41,7 | 139 |
| Qwen3VL-4B-Instruct | 2.913 | 42,2 | 146 |
| Spark-X2.6-4B Q4_K_M | 3.081 | 35,8 | 227 |
| DeepSeek-R1-Distill-7B | 4.531 | 29,0 | 95 |

### 1.5 ESM / hybrid `--cpu-moe --moe-cache-mib` (`bench-strata/ESM-2026-12-19.md`)

Qwen3.6 MoE sweep (`:19-22`):

| `--moe-cache-mib` | decode | VRAM | first token |
|---|---:|---:|---|
| 3072 | 19,1–20,1 | 5.213 | 0,2 s |
| **5500** | **25,4–29,0** | 7.641 | 0,1–0,2 s |
| 6200 | **OOM** | — | — |

Prompt medium 1,75K: prompt **79,2 t/s**, decode 23,2, wall 24,9 s. Inkling dengan build ini: graph ~4,3 GB → sisa cache hanya 1536 MiB → 3,8–3,9 t/s (= vanilla) (`:26-27`). Hybrid mode = `--cpu-moe --moe-cache-mib N`, miss dihitung di CPU via mailbox 3 µs, **tanpa upload PCIe** (llama.cpp PR #30594, base `9b2d8001`) (`:12-13`).

⚠️ **Jebakan lingkungan:** `libggml-cuda` punya RUNPATH ke `/usr/lib/x86_64-linux-gnu/nvidia/current` (libcuda 550) sementara driver host 580 → error `unsupported display driver / cuda driver combination`. Fix: `LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu` (`ESM-2026-12-19.md:8-11`).

### 1.6 Riwayat Strata (`bench-strata/HASIL-STRATA-2026-12-18.md`)

Inkling (`:28-31`): llama-swap 3,7 / 7.281; PolyStrata 8,8–9,6 / 7.940; 4gbVramStrata 9,0–9,7 / 7.990; Strata 0.2.20 10,1–12,7 / 6.475.
Qwen3.6 (`:39-42`): llama-swap cpu-moe 11,1–12,5 / 3.123; PolyStrata q8_0 20,7; Strata 37,3 short / 21,3 medium / 18,9 long / 7.411.
**`DRAFTING=mtp` lebih LAMBAT di P4000** (26,3 vs 37,3 short; 19,6 vs 21,3 medium) → `DRAFTING=off` (`:46-47`).

### 1.7 Qwen4-35B-A3B (`bench-strata/QWEN4-2026-12-19.md`)

colibri qwen4exp (`:14-15`): 13,3→15,8 t/s, VRAM 5.839–5.913 (paling hemat), RSS 14,3 GB.
Atomic (`:23-29`) — HASIL TERBAIK Qwen4 di P4000:

| Uji | Nilai |
|---|---|
| decode cold→warm | 25,8 → **44,7 t/s** |
| steady warm | 40,6–43,7 t/s |
| benchmark short | 26,0 t/s |
| medium (1,75K prompt) | 33,6 t/s, prompt 196,6 t/s |
| prompt ~5,7K | TTFT 16,3 s (prompt **347 t/s**), decode 12,6 |
| expert cache hit | 83,5–94,1 % |
| VRAM | 7.377–7.917 MiB, ctx cap 8192 |

`:32-34`: decode 40+ hanya selama fase thinking; ctx 8192 → prompt 5,7K sudah 70% jendela.

### 1.8 Bench bench-inkling (prompt-cache dimatikan, angka nyata)

Inkling (`bench-inkling/SUMMARY.md:14-17`):

| Engine | prompt_n | pp t/s | tg t/s | VRAM | daya |
|---|---:|---:|---:|---:|---:|
| llama.cpp | 2134 | 32,0 | 3,6 | 7.199 | 105 W |
| PolyStrata | 21 | 11,2 | 9,6 | 7.589 | 76 W |
| PolyStrata | 2146 | 130,0 | 8,8 | 7.941 | 113 W |
| 4gbVramStrata | 11,2 | 9,7 | 7.635 | 79 W |

Qwen3.6 (`SUMMARY-qwen36.md:12-18`):

| Engine | prompt_n | pp | tg | VRAM |
|---|---:|---:|---:|---:|
| PolyStrata short | 18 | 21,5 | **26,5** | 7.581 |
| PolyStrata | 1753 | 237,0 | 20,7 | 7.963 |
| PolyStrata | 3507 | 255,2 | 18,8 | 7.935 |
| PolyStrata | 5693 | 255,1 | 17,9 | 7.929 |
| 4gbVramStrata | 1753 | 238,1 | 18,3 | 7.983 |
| 4gbVramStrata | 7741 | 219,8 | **11,1** | 7.983 |

ctx 32K + `--kv q8_0` (`:22-24`): PolyStrata 20211 → 250,9 pp / **17,0** tg / 7.933 MiB / 75 °C; 4gbVramStrata 20211 → 245,5 / **5,3** tg / 7.937 / 77 °C (**runtuh**).
q4_0 (`SUMMARY-qwen36-q4.md:19-20`): 4gbVramStrata 32K 29.027 → 227,5 pp / **5,2** tg / 118 W; PolyStrata 24K 20.211 → 249,8 / **17,5** / 115 W.

### 1.9 Gemma-4 (26B-A4B) — `polystrata-test/reports/gemma-4gbvramstrata-{short,long}.json`

short prompt_n 25 → pp 25,3 / tg **8,9**; long prompt_n 3209 → pp 262,5 / tg **21,2**. Log: `[strata] answering: 2 of max 16 tokens, 10.3 tok/s`.

### 1.10 ghost-infer (`ghost-infer/TEST-P4000-2026-12-21.md`)

| Model | Hasil |
|---|---|
| Qwen3-Coder-30B-A3B UD-Q3_K_XL | jalan: decode 9,5–9,6 tok/s, prefill 11,5 tok/s, VRAM ~8.013 (expert cache 6,5 GB) |
| Ornith-1.5-9B (dense) | jalan: decode 30,1 tok/s, prefill 185,0 tok/s |
| Qwen4-35B-A3B IQ3_XXS | **gagal**: `GPU backend does not handle type#23 weights yet` |
| Qwen3.8-27B IQ2_XXS | **gagal**: type#19 tidak didukung |
| Qwen2.5-Coder-1.5B | **gagal**: arsitektur `qwen2` tidak didukung |

Head-to-head model sama (Qwen3-Coder-30B-A3B) `:24-27`: ghost-infer prefill 11,5 / decode 9,5 / 8.013 MiB vs llama.cpp prefill 79,4 (2.893 tok) / decode 9,0–10,6 / 4.865 MiB. Prefill ghost-infer **datar ~11,5 t/s** untuk semua panjang prompt → jalur prefill tidak ter-batch (`:33-34`); prompt 2.900 tok butuh 248 s (`:29`).

### 1.11 llama-swap laporan lain

- `lswap/QWEN4-IQ2XS-2026-12-20.md:10-21`: Qwen4-Uncensored AD-IQ2_XS warm 29,5–34,3, short bench 39,9, medium 1,75K prompt 192 pp wall 11,0 s, cache hit 82,8–89,2 %, VRAM 7.399–7.529. Bandingkan Qwen4 GSQ IQ3_XXS produksi **40–45 t/s @ 83–94 % hit**.
- `lswap/QWEN4U-2026-12-20.md:6`: Qwen2.5-Coder-7B Q4_K_M (4,68 GB) **29,5 t/s @ 4.817 MiB**, parallel 2, ctx 16K → 8K/slot.
- `lswap/PARALLEL-2-2026-12-18.md:41-44`: 2 request paralel, 200 token → serial 10,60 s vs concurrent 5,93 s = **1,79×** dengan `--parallel 2` (sebelumnya 1,0× di p1).

---

## 2. Setelan llama-swap / llama-server yang terbukti dipakai

### 2.1 Makro produksi (`/opt/ai-stack/llama-swap/config.yaml`)

`llama-core` (baris 10-24): `llama-server --host 127.0.0.1 --port ${PORT} --jinja --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on --batch-size 256 --ubatch-size 128 --no-warmup --cont-batching --threads 4`

| Makro | Tambahan | Dipakai |
|---|---|---|
| `llama-base` (:26) | `--ctx-size 8192 --parallel 1` | MoE, default |
| `llama-base-p2` (:30) | `--ctx-size 16384 --parallel 2` | dense kecil |
| `llama-dense` (:43) | `--n-gpu-layers 99` | DeepSeek/Ornith 9B |
| `llama-dense-p2` | base-p2 + `-ngl 99` | Qwen2.5-Coder-7B, LFM3, Spark |
| `llama-moe` (:56-59) | base `-ngl 99 --cpu-moe --moe-cache-mib 1000 --moe-cache-cpu-share 0.2` | Inkling, gemma4, Qwen3-VL |
| `llama-moe-lite` (:48-52) | base-p2 `-ngl 99 --cpu-moe --moe-cache-mib 2000` | LFM2.5-24B, gpt-oss-20b |
| `llama-moe-coder` | base `-ngl 99 --cpu-moe --moe-cache-mib 3000` | Qwen3-Coder-30B (19,8 t/s @ 4.267 MiB) |
| `llama-moe-coder-16k` | ctx 16384 p1 + cache 3000 | — |
| `llama-dense-27b` | `--n-gpu-layers 36` | Qwen3.8-27B GSQ 12 GB → 1,68 t/s (ngl 24 lebih buruk) |
| `llama-dense-tight` | ctx 4096 p1 `-ngl 99` | dense kecil |

Model yang jalan via **container eksternal** (bukan llama-server): `Inkling-2-Mini` → `http://strata-inkling:8080`, `Qwen3.6-35B-A3B` → `strata-qwen36:8080`, `Qwen4-35B-A3B` → `atomic-qwen4:8080`, `Qwen4-35B-Uncensored` → `atomic-qwen4u:8080`; pola `cmd: docker start --attach <ctr>`, `cmdStop: docker stop <ctr>`, `checkEndpoint: /health`, `ttl: 900` (config.yaml:97-141). Komentar `:128`: Atomic = **satu request per waktu**, llama-swap yang mengantre.

### 2.2 Grup eksklusif (kunci anti-OOM) — `config.yaml:225-260`

```
# Semua grup exclusive: true. MoE sendirian ~7,3 GB, dense terkecil ~1,9 GB
# -> koexistensi TIDAK muat di 8 GB.
groups: "active-moe" / "active-dense" / "dense-9b-27b": swap: true, exclusive: true
```
Angka pendukung: `PARALLEL-2-2026-12-18.md:61-66` — Inkling sendiri 7563 MiB + dense terkecil 1925 MiB = 9488 > 8192 MiB → model kedua **gagal start (OOM)** bila `exclusive: false`.

### 2.3 Profil Inkling diagnostik (`/opt/ai-stack/llama-swap-inkling-diag.yml` vs `-diagnostic.yml`)

Identik kecuali nama model dan `--ctx-size`:
```
/usr/local/bin/llama-server --host 127.0.0.1 --port ${PORT} \
  --model /models/Inkling-2-Mini-GSQ-RCO-GGUF.gguf --n-gpu-layers 99 \
  --cpu-moe --moe-cache-mib 1000 --moe-cache-cpu-share 0.2 \
  --ctx-size 8192 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on \
  --batch-size 256 --ubatch-size 128 --parallel 1 --threads 4 --no-warmup --jinja
healthCheckTimeout 240 ; ttl 300
```

### 2.4 Argumen engine Strata (state nyata, bukan teori)

`bench-strata/data/state/strata/launch/qwen36.json` → `args`:
```
--native /models/Qwen3.6-35B-A3B-MTP-GGUF.gguf --max-context 32768 --prefill auto --prompt-cache-spread
```
`bench-strata/data/install/strata-qwen36-ud-q4_k_xl.json` → `--native ... --max-context 32768 --prefill auto --mtp 2`
`bench-strata/data/install/strata-inkling-2-mini-sq-10.json` → `--native ... --max-context 32768 --draft off --vram-experts-gb 4.01 --ram-experts-gb 4.59`
`bench-strata/data/install/strata-inkling-2-mini-ud-iq2_xxs.json` → `--draft off --vram-experts-gb 4.03 --ram-experts-gb 2.61`

→ **Pembagian expert eksplisit: ±4,0 GB di VRAM, 2,6–4,6 GB di RAM.** Ini angka acuan untuk `pascal-infer`.
Container Strata: `shm_size = 2147483648` (2 GB), tanpa `mem_limit`, semua GPU (`Count: -1`), entrypoint `/opt/strata/entrypoint.sh`, mount model read-only (`/root/gguf-qwen36:/models:ro`), serve via `terminal/serve/server.py --engine strata --config <json> --port 8080`.

---

## 3. Strategi offload yang terbukti jalan di P4000

1. **Pola dominan = `-ngl 99 --cpu-moe`**: seluruh layer "di GPU", tapi bobot expert MoE tetap di RAM dan dihitung/streaming lewat `--moe-cache-mib`. Catatan `4gbvramstrata/MOE-MODEL-DEVELOPMENT.md:12`: "`-ngl 99` tidak menjamin semua expert ada di VRAM" — llama.cpp punya opsi cache MoE terpisah.
2. **Anggaran cache yang terukur**: cache 3072 → 19-20 t/s @ 5.213 MiB; cache 5500 → 25-29 t/s @ 7.641 MiB; cache 6200 → OOM. Plafon VRAM praktis **±7,64 GB** untuk MoE+KV.
3. **Pembagian expert eksplisit (Strata)**: `--vram-experts-gb ~4,0` + `--ram-experts-gb 2,6–4,6`, sisanya untuk dense/attention/KV/workspace.
4. **KV di GPU, kuantisasi q8_0**: `--cache-type-k q8_0 --cache-type-v q8_0` di semua profil. ctx 32K dengan q8_0 = 7.933 MiB dan decode 17,0 t/s (PolyStrata). q4_0 KV di engine yang sama tidak menolong (5,2 t/s milik 4gbVramStrata).
5. **mmap / NVMe**: ghost-infer pakai **mmap GGUF + pinned buffer streaming** (`ghost/docs/how-it-works.md:6-7`: "weights are never copied on the CPU; on the GPU they stream in through pinned buffers, read by all cores straight from the file"); model 30B di NVMe (`benchmarks.md:14`). Tidak ada bukti mmap/NVMe memberi throughput lebih baik — ghost-infer justru paling lambat (9,5 t/s).
6. **Swap/zram**: swap 4 GB + zram 7,9 GB zstd aktif di CT, `swappiness=10`, tapi `TUNING-SETUP-2026-12-19.md:14-19` mencatat dari 14 langkah tuning host hanya 3 bisa dari dalam CT (memlock unlimited lewat `lxc.prlimit.memlock`, `nvidia-smi -pl 105`); swappiness/THP/zram/read-ahead **tidak bisa** diubah dari CT. Hasil before/after: Qwen3.6 short 37,1→35,6, medium 47,8/21,1→47,4/21,0, Inkling 12,5→11,5 → **tidak ada gain terukur**; decode dibatasi transfer expert RAM→GPU (`:25-27`).
7. **Kesimpulan offload**: target realistis di P4000 = semua expert MoE di **RAM (bukan swap/NVMe)**, ±4 GB cache expert di VRAM, plus KV q8_0 di VRAM. Swap/zram/NVMe bukan jalan menuju 20 t/s — bmoe CUDA≈Vulkan & tuning host nol-gain membuktikan bottleneck-nya bandwidth RAM→GPU ±2 GiB/s.

---

## 4. Batas praktis yang teramati (≥20 t/s)

| Model | MoE/Dense | Ukuran | decode ≥20 t/s? | ctx | Engine |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B GSQ IQ3_XXS** | MoE | 37,3 GB (2 shard) | **YA — 40–45 t/s warm, 25,8 cold** | 8192 | Atomic |
| Qwen4-35B-Uncensored AD-IQ2_XS | MoE | 12,7+11,5 GB | ya — 29–40 t/s | 8192 | Atomic |
| Qwen3.6-35B-A3B MTP | MoE | ~18 GB | ya — 21–37 t/s (short–medium); runtuh ke 12,6 @ 5,7K, 11,1 @ 7,7K | 32K | Strata |
| Qwen3-Coder-30B-A3B UD-Q3_K_XL | MoE | 13,8 GB | marginal — 19,8 (llama.cpp cache 3000) / 20,2 (colibri) | 8192 | llama.cpp |
| Gemma-4-26B-A4B | MoE | — | ya pada prompt panjang (21,2), tidak pada short (8,9) | — | 4gbVramStrata |
| LFM2.5-24B-A2B | MoE | — | tidak (18,6) | 4096 | llama.cpp |
| gpt-oss-20b | MoE | — | tidak (13,1) | 4096 | llama.cpp |
| Inkling-2-Mini GSQ-RCO | MoE loop | — | **tidak** (maks 13,3, IQ2_XXS Strata) | 8192/32K | Strata |
| Qwen3.8-27B IQ2_XXS dense | dense | 7,2 GB | tidak (9,1) | — | llama.cpp full offload |
| Ternary-Bonsai-2.5-27B Q2_0+MTP | dense | 7,9 GB | tidak (11,9) | — | llama.cpp |
| Qwen3-VL-4B / Spark-X2.6-4B | dense | ~3 GB | ya (35,8–42,2) | 4096 | llama.cpp |
| Qwen2.5-Coder-7B Q4_K_M | dense | 4,68 GB | ya (29,5, p2) | 16K | llama.cpp |
| Ornith-1.5-9B | dense | ~9B | ya (30,1) | — | ghost-infer |

**Batas atas praktis:** MoE terbesar yang masih ≥20 t/s = **Qwen4-35B-A3B pada ctx 8192 (Atomic: 40–45 t/s warm)**; untuk ctx 32K, **Qwen3.6-35B-A3B 20,7 t/s @ 1,7K prompt dan 17,9 t/s @ 5,7K**. Dense terbesar ≥20 t/s = 7B Q4_K_M / 9B (29,5–30,1 t/s). Semua di atas itu jatuh ke 9–13 t/s.

Headroom: MoE apa pun ≈ 7,3–7,9 GB VRAM; dense terkecil ≈ 1,9 GB → **tidak mungkin dua model residen**. Multi-user harus lewat satu model + `--parallel` (1,79× di p2) atau antrean swap eksklusif.

---

## 5. Atomic Engine / wide_mmvq — trik kernel (5–10 butir)

Sumber: `/root/atomic-engine` (commit 2ce871f), salinan `/opt/ai-stack/polystrata-test/engine/src/poly/wide_mmvq.{cu,hpp}`, `pascal-dp4a.cuh`, `dp4a.hpp`, `host_res_alloc.hpp`, `expert_card.hpp`, `cpu_experts.hpp`, `docs/BATCHED_DMA.md`, `docs/OLDER_GPUS.md`.

1. **Blok "wide" eksplisit, bukan format ggml apa adanya** — `kWideQK = 256`, `kWideQ8K = 32` (`wide_mmvq.cu:27-28`). Struct: `WideQ81Block{half2 ds; int8_t qs[32];}` (34 B), `WideQ80Block{half d; int8_t qs[32];}`, `WideQ4KBlock{half2 dm; uint8_t scales[12]; uint8_t qs[128];}` (**144 B**), `WideQ5KBlock` 176 B, `WideQ6KBlock`, dengan `static_assert(sizeof(...))` di `:57-59` — layout dipatok agar bisa di-`cp.async` 16 B per langkah.
2. **cp.async 16 B per transfer** — `qm_copy16()` (`wide_mmvq.cu:82-86`): `cp.async.ca.shared.global [dst], [src], 16` + `__cvta_generic_to_shared`. Inilah cara memindahkan blok 34/144/176 B dari global ke SMEM tanpa register staging.
3. **Multi-stage pipeline bebas spill** — kernel Q8_0: "Zero-spill 4-stage 8-block cp.async.ca" ; SMEM statis **17.408 B** (< 32 KiB), 256 thread/CTA, 0 register spill, **bitwise identik** dengan versi scalar (`:131-134`).
4. **Tile per-CTA dipatok kecil** — Q6_K: `16 rows × 16 cols/CTA, 4 warps, 32 KiB SMEM`, `__launch_bounds__(128, 2)` (`:384-388`); Q8_0 kernel `__launch_bounds__(256, 2)`. Occupancy 2 blok/SM supaya latensi H2D tersembunyi.
5. **Masked-MMA eksak** — nama kernel `poly_q6k_mma_wide_kernel` / `poly_q80_mma_8blk_kernel` / "Wide exact masked-MMA" (`:279`, `:384`, `:521`): pakai `mma` int8 dengan topeng untuk baris/kolom sisa, bukan jalur skalar terpisah → satu kernel menangani ncols berapa pun.
6. **Jalur cepat unmasked di ncols besar** — "Fast unmasked m16n8k32 INT8 TC kernels for Q5_K/Q4_K/Q6_K at ncols = 3x" (`:698`), dipilih via env `STRATA_POLY_WIDE_MMA_FAST` (`:1182-1185`), plus short-circuit `ggml_type == 8 && ncols >= 4 && n_in % 32 == 0` → `run_q80_8blk` (`:1180-1181`).
7. **Reduksi warp tanpa shfl penuh** — replikasi XOR butterfly (16,8,4,2,1) milik `native_mmvq` di lane 0 (`:101-102`), lalu `r4[L] = r8[L] + r8[L+4]`, `r2a = r4[0]+r4[2]`, `r2b = r4[1]+r4[3]`, akumulasi akhir `r2a + r2b` (`:268-270`) — output bitwise sama dengan jalur referensi, penting agar hasil bench bisa dibandingkan.
8. **K-quant ditangani dengan konfigurasi tabel, bukan kode khusus per tipe** — `pascal-dp4a.cuh` mendaftarkan tiap tipe via makro `CASE(type, nthreads=256, occupancy=2, J=64, I=8|16, sram_layout, K_vram=MMQ_ITER_K, stream_k=false, fallback=true)` untuk Q1_0, Q2_K (`:88-89`), … MXFP4 (`:248`) dengan layout SMEM `Q8_0`/`Q8_1`/`Q2_K` (`pascal_dp4a`:1-2, 86-89, 246-249). `CASE` didefinisikan di `third_party/strata-llama/ggml/src/ggml-cuda/mmq.cuh:206`.
9. **Streaming bobot dari pinned host + expert card** — `host_res_alloc.hpp:1-2` = "host residual buffer allocation with pinned-first + pageable fallback, lock-loop headroom checks, host-registration overlap detection"; `expert_card.hpp:1-7` menjelaskan kartu kedua yang memiliki expert tertentu, host yang me-route, expert yang tidak masuk cache dihitung CPU; `cpu_experts.hpp:1-6` menghitung expert di CPU langsung dari byte GGUF (dot-product + quantizer milik Strata, hasilnya setara ggml-cpu).
10. **Batched DMA (eksperimental, JANGAN diandalkan)** — `docs/BATCHED_DMA.md:1-7`: `--pcie-mode dma` + `STRATA_DMA_BATCH=1` memakai `cudaMemcpyBatchAsync` (CUDA 13+); default 0 (copy per-expert). Dokumennya sendiri menyatakan ini "an experiment to reduce host submission overhead, **not a demonstrated increase in model tokens per second**".
11. **Sm_61 khusus**: `docs/OLDER_GPUS.md:136-140` — `-DSTRATA_EXPERIMENTAL_SM60=ON` menurunkan floor ke CC 6.0 dan mengompilasi ulang jalur yang hilang (attention Volta, kernel #540 di bawah sm_75); `STRATA_DEQUANT_WIDE=0` dan `STRATA_SM61_TABLE=0` mengembalikan dequant/layout lama (`:153-154`). `dp4a.hpp:1-2`: engine aslinya menolak < CC 7.5 di CMake, jadi build sm_61 adalah build terpisah (`engine-cuda12/`), satu pilihan per model berdasarkan kartu tertua (`:62-66`).
12. **Alasan prompt processing Atomic 4–5× lebih tinggi** (132–347 t/s vs 44–79 t/s) = kombinasi (2) cp.async 16 B, (3) zero-spill 4-stage, (6) jalur unmasked INT8 TC, dan (8) tabel K-quant — bukan sihir arsitektur.

---

## 6. Yang GAGAL / jelek di engine lain (hindari di pascal-infer)

1. **OOM karena dua model residen** — MoE 7563 MiB + dense 1925 MiB = 9488 > 8192 → model kedua gagal start. Solusi terbukti: grup `exclusive: true` + `swap: true` (`lswap/PARALLEL-2-2026-12-18.md:61-66`, `config.yaml:225-227`).
2. **`--moe-cache` diberikan ke model dense** → `llama_init_from_model: failed to initialize the context: MoE cache req...`; Ornith-1.5 & DeepSeek 9B (arsitektur `qwen35` dense) harus kembali ke `llama-dense` (`PARALLEL-2-2026-12-18.md:26-35`).
3. **Cache expert terlalu besar → OOM** (6200 MiB) dan cache kecil → balik ke vanilla (Inkling 1536 MiB = 3,8 t/s) (`ESM-2026-12-19.md:21`, `:26-27`).
4. **KV cache q4_0 + ctx 32K meruntuhkan decode** di engine yang salah: 5,2–5,3 t/s vs 17,0–17,5 t/s PolyStrata pada beban yang sama (`SUMMARY-qwen36.md:22-24`, `SUMMARY-qwen36-q4.md:19-20`).
5. **MTP/drafting lebih lambat di P4000** (26,3 vs 37,3 short) → matikan (`HASIL-STRATA-2026-12-18.md:46-47`; state file memang `--draft off`).
6. **Atomic mentok 8.192 MiB (8.039 terpakai)** pada Inkling medium → tanpa headroom, rawan OOM (`ATOMIC-2026-12-19.md:41-42`; `COLIBRI-2026-12-19.md:54`).
7. **Atomic hanya satu request per waktu** — llama-swap yang mengantre; tidak ada batching internal (`config.yaml:128`). Ini titik lemah yang bisa dikalahkan pascal-infer untuk target multi-session.
8. **ghost-infer: prefill tidak ter-batch** — datar 11,5 t/s untuk semua panjang prompt, 2.900 token butuh 248 s; `GHOST_INFER_RPW` 1/2/4 tidak mengubah apa pun (`TEST-P4000-2026-12-21.md:29-34`). Juga tidak mendukung `qwen2`, `qwen4exp` (type#23), `qwen35` 2-bit (type#19).
9. **ghost-infer memakan VRAM lebih banyak untuk hasil lebih rendah**: 8.013 MiB / 9,5 t/s vs llama.cpp 4.865 MiB / 9,0–10,6 t/s pada model yang sama.
10. **Tuning host tidak menolong**: 11 dari 14 langkah tuning tidak bisa dari dalam CT; 3 yang bisa → 0 gain terukur (`TUNING-SETUP-2026-12-19.md:14-27`). Jangan buang waktu di swappiness/THP/zram.
11. **Mismatch driver CUDA** — RUNPATH libggml-cuda ke libcuda 550 vs driver 580 → `unsupported display driver / cuda driver combination`; fix `LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu` (`ESM-2026-12-19.md:8-11`). Ini akan menggigit pascal-infer juga.
12. **dump state engine tidak lengkap / server native menolak argumen**: `qwen36.engine.log` berisi `native ERR expected: GEN <max_new> [key=value ...] <id,id,...>` (tail log) — server native butuh protokol GEN eksplisit; jangan asumsikan CLI flag bebas.

---

## 7. Yang tidak ada datanya

- `/opt/ai-stack/refs/atomic-engine/` — **tidak ada** (refs hanya berisi `llama.cpp`). Sumber wide_mmvq ada di `/opt/ai-stack/polystrata-test/engine/src/poly/`.
- `/opt/ai-stack/monitoring/` — **tidak ada data metrik historis tok/s per model**. Yang ada hanya: `README-MONITORING.md` (dashboard/threshold: VRAM kuning 6500 / merah 7800 MiB, suhu kuning 70 °C; verifikasi load LFM3 → 1999 MiB / 41 °C / 30,4 W), `prometheus/prometheus.yml` (+2 backup), `grafana/{dashboards,provisioning}`; retensi Prometheus 30 hari (`monitoring/docker-compose.yml:17`).
- `/opt/ai-stack/strata/` hanya `INTEGRASI-2026-12-18.md` + `apikey`. `/opt/ai-stack/4gbvramstrata/` tidak punya README hasil bench; hanya `MOE-MODEL-DEVELOPMENT.md`, `README-PLAN.md` (draft plan, status "prepared for review only"), `setup-work/`, `src/`.
- Tidak ada tabel benchmark `pascal-infer` yang berisi tok/s — `bench/RESULTS.md` masih Fase 0 (vmm_probe, parity kernel, `matvec_dp4a` M=1..4 PASS cosine 1.0, `rmsnorm max_rel 1.9e-07`, prefill M=32 cos_err 4.4e-14, attention Q8_0 GQA 4/2 hd128 cos_err 1.4e-13) — **belum ada model/decoding yang diukur**.
- Tidak ada data freetoken-pascal yang berisi tok/s (yang ada: PASCAL.md tentang patch `__grid_constant__` + wheel cu126, BACKLOG.md, dan 4 script bench python).

---

## 8. Rekomendasi konkret untuk pascal-infer

1. **Target yang harus dilewati**: 40–45 t/s Qwen4-35B kelas MoE @ ctx 8192, dan 20,7 t/s @ ctx 32K Qwen3.6. Untuk dense: 29,5 t/s 7B Q4_K_M, 30,1 t/s 9B.
2. **Anggaran memori acuan**: expert di RAM 2,6–4,6 GB; cache expert di VRAM ±4,0 GB; KV q8_0 di VRAM; total VRAM jangan > 7,6 GB.
3. **Prioritas kernel**: tiru cp.async 16 B per transfer + pipeline 4-stage zero-spill + `__launch_bounds__(N, 2)` + masked MMA eksak dengan jalur unmasked untuk ncols besar. Itu yang memberi Atomic prompt 132–347 t/s.
4. **dp4a**: sm_61 punya `__dp4a` (hanya GP100/P100 yang tidak — `OLDER_GPUS.md:172`), jadi jalur int8 dot-product tersedia; jangan tiru emulasi bit-exact P100.
5. **Yang harus dikalahkan**: Atomic serial (1 request), ghost-infer prefill non-batch. Continuous batching (`--parallel 2` memberi 1,79× pada llama.cpp) adalah celah terbesar.
6. **Jangan** mengandalkan swap/zram/NVMe/mmap untuk TPS: bmoe CUDA≈Vulkan, tuning host 0 gain, ghost-infer mmap+pinned justru 9,5 t/s.
