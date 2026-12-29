# Laporan Benchmark — pascal-infer (CT 102, Quadro P4000 sm_61)

_Ringkasan hasil terukur per 2026-12-22. Angka mentah per eksperimen ada di
`bench/RESULTS.md`; dokumen ini hanya ringkasan gate dan tabel utama._

## Ringkasan gate

| Gate | Target | Status | Bukti |
|---|---|---|---|
| Gate-4 Qwen3-Coder-30B | ≥17 t/s, VRAM ≤7.424 MiB | **LULUS** (18,3–20,8 t/s, 7.408 MiB) | `gpu_decode` 512 langkah |
| Gate-4 Qwen3.6-35B | ≥19 t/s, VRAM ≤7.424 MiB | **LULUS** (19,7–20,5 t/s, puncak nvidia-smi 7.409 MiB) | polling host PVE |
| Gate-4 Qwen4-35B | ≥20 t/s | **LULUS** (20,2–20,4 t/s @512, cache hangat) | RPP=2 universal + fusion; lihat RESULTS lanjutan 12 |
| Gate-5 multi-sesi | 4 sesi @ ≥20 t/s (agregat ≥80) | **BELUM** (SSM+attn batched terpasang & paritas eksak: agregat Qwen4 2 slot 28,9 / 4 slot 44,5 / 8 slot 62,1 tok/s; bottleneck sisa = dekuantisasi kernel matvec) | RESULTS lanjutan 18 |
| Gate-7 sidecar/hibernate | Mode A attach <1s; Mode B restore <2,5s; A→B→A 20× tanpa OOM/korupsi KV | **SEBAGIAN** (park/restore sesi engine terbukti paritas-eksak incl. file .pskp; anti-thrash min-dwell + 503 terpasang & teruji; Mode A terblokir dense GPU engine/Gate-3; uji 20× belum) | RESULTS lanjutan 22 |
| Gate-6 server | 6 sesi 60 mnt tanpa crash/leak; SSE <30 mdtk/token | **SEBAGIAN** (soak formal 60 mnt LULUS fungsional: 2.668 request 0 error, VRAM datar 7.409 MiB, RSS naik bentuk-tangga mengikuti working-set expert lalu plateau; SSE <30 mdtk fisik tak tercapai pada ~20 t/s) | RESULTS lanjutan 16-17 + uji endpoint |

## Decode 1 sesi (ctx 512, 512 langkah, dalam pagar 7.408 MiB)

| Model | t/s | Hit | Catatan |
|---|---|---|---|
| Qwen3.6-35B-A3B-MTP (qwen35moe) | 19,7–20,5 | 72–74% | SSM GDN + full-attn q-gate |
| Qwen3-Coder-30B-A3B Q3_K_XL | 18,3–20,8 | 92–93% | variansi host ±15% antar-run |
| Qwen4-35B-A3B GSQ IQ3_XXS | 20,2–20,4 (cache hangat) | 77,1% (GPU) | hyper-connection + PLE; sisa miss dilayani CPU tail |

## Multi-session (round-robin sekuensial vs batch lockstep)

| Konfigurasi | Agregat | Per-slot |
|---|---|---|
| 2 slot sekuensial | 18,85 tok/s | 9,43 t/s |
| 2 slot batch | 23,51 tok/s | 11,76 t/s |
| 4 slot sekuensial | 18,79 tok/s | 4,70 t/s |
| 4 slot batch | 27,04 tok/s | 6,76 t/s |
| 8 slot batch | 27,76 tok/s | 3,47 t/s |

Isolasi state antar-slot terbukti: token keluaran per slot identik 100%
dengan referensi single-slot (teacher-forcing, urutan berbeda per slot).
Agregat mentok ~28 tok/s karena bagian per-slot (SSM, atensi, expert)
masih dieksekusi sekuensial di dalam langkah batch.

## Soak pendek (server, bukan soak 60 menit Gate-6)

24 request chat sekuensial+paralel (3 burst × 4) + 1 stream:
semua respons valid, 0 error tercatat di `/metrics`, VRAM stabil
7.409 MiB, RSS proses tumbuh karena halaman mmap expert yang tersentuh
(bukan kebocoran heap yang terlihat). Soak 6 sesi 60 menit belum dijalankan.

## Batasan yang masih berlaku

- Qwen4: konteks >2048 token ditolak (sparse indexer belum diimplementasikan).
- Server v1: satu generasi dalam satu waktu per model (batching antar-request
  lockstep di thread engine), greedy saja, prefill token-demi-token.
- Mode A sidecar (dense co-resident) belum ada; Mode B setara unload/reload
  model sudah ada (`POST /admin/unload`).
- Cutover produksi (LiteLLM → :18100) **belum dilakukan** dan menunggu
  persetujuan eksplisit pemilik sistem setelah Gate-6 lulus penuh.
