# Rancangan/backlog: Chunked prefill MoE & Qwen4 sparse indexer >2048

Dokumen ini mencatat rekomendasi arsitektur dan blocker terukur untuk dua
item fungsional yang belum diimplementasikan pada iterasi ini, setelah
dense chunked prefill + Mode A/B + sesi/prefix cache selesai.

## 1. Chunked/batched prefill untuk MoE hybrid (Qwen4/Qwen3.6/Coder) — **SELESAI (RESULTS 45)**

Status: diimplementasikan lewat `GpuModel::prefill(slot, tokens, start)`
(chunk ≤4 memakai jalur batch dengan slot diulang; SSM/PLE/attention
sekuensial per baris; head dilewati) dan dipakai server untuk semua
backend. Paritas bit-identik (max_abs logits 0) pada Qwen4, Qwen3.6, dan
Coder; TTFT HTTP Qwen4 prompt 32/64/128 token turun ke 1,22/1,93/3,74 dtk
(dari 2,01/3,03/6,27). Rancangan di bawah dipertahankan sebagai referensi.

### Baseline terukur sebelum implementasi (server HTTP Qwen4 ctx512 slots2)
Prefill masih token-demi-token lewat `decode_step` per slot:

| Panjang prompt | Waktu prefill + 1 token (detik) | Laju efektif |
|---|---:|---:|
| 32 token | 2,01 | 15,9 tok/s |
| 64 token | 3,03 | 21,2 tok/s |
| 128 token | 6,27 | 20,4 tok/s |

Sebagai pembanding, dense engine dengan `prefill()` chunk ≤4: 120 token
Qwen2.5-1.5B hanya 0,567 dtk (≈3× lebih cepat dari token-demi-token) —
selisih TTFT MoE vs dense ~11× pada 128 token.

### Kenapa belum dikerjakan
Berbeda dari dense (Qwen2), layer MoE hybrid memiliki tiga dependensi
sekuensial per token yang tidak bisa di-batch begitu saja:
1. **SSM/DeltaNet** (`ssm_decode`): state conv+recurrent diperbarui
   berurutan per posisi; kernel batch yang ada hanya untuk token dari
   slot berbeda (bukan posisi berurutan dalam satu slot).
2. **PLE n-gram** (qwen4exp): state `conv_hist`/`prev_plus1` di host
   bergantung token sebelumnya (harus loop berurutan).
3. **HC mixer** (qwen4exp) + **MoE FFN top-k**: router per token memilih
   expert berbeda; dengan chunk 4 token, rata-rata multiplicitas expert
   per layer hanya ~1,1 (dari 256 expert, ktop=8), sehingga pengelompokan
   expert antar-token memberi penghematan matvec kecil; keuntungan utama
   hanya pada proyeksi dense (qkv/o, shared expert, router, head).

### Rekomendasi arsitektur
Tambahkan `GpuModel::prefill_chunk(slot, tokens, start, max_chunk=4)`:
- **Layer-major** untuk C token (sama seperti dense `prefill_chunk`):
  rmsnorm/quantize batch, proyeksi QKV/o + FFN shared/HC memakai
  `lin_q8` `m_rows=C` (lane kernel), residual flat `C*h`.
- **Attention layer**: satu `kv_quantize_at` batch C token per K/V,
  lalu `attn_decode` per token dengan `kv_len=start+i+1` (KV chunk sudah
  ditulis; token >i tersembunyi oleh `kv_len`), atau kernel causal-chunk
  baru bila ingin mengurangi launch overhead.
- **SSM layer**: proyeksi qkv/gate/out di-batch `m_rows=C`, lalu loop
  `ssm_decode` per token (state conv/rec di-update berurutan) dan
  quantize/proyeksi out batch.
- **PLE layer** (hanya satu layer ber-PLE di qwen4exp): loop `ple_apply`
  berurutan per token pada layer tersebut (state host tetap benar).
- **MoE FFN**: router `router_topk` batch C baris, lalu pakai ulang
  pengelompokan `(expert, pair)` gaya `ffn_grouped` (m_rows per expert
  = multiplicitiy dalam chunk); shared expert + combine batch.
- Server: admission backend memanggil prefill `prompt[..len-1]` seperti
  dense; token terakhir tetap di loop lockstep untuk logits/sampling.
- Gate uji: paritas chunk vs sequential token-demi-token untuk Qwen4,
  Qwen3.6, dan Coder (argmax/token identik, max_abs logits kecil);
  benchmark TTFT 32/64/128/512 token sebelum-sesudah; target realistis
  percepatan 20–30% (bukan 3× dense) karena expert matvec unik dominan.

## 2. Qwen4 sparse attention indexer (`max_ctx > 2048`) — **TERPASANG DASAR (RESULTS 47)**

Status: implementasi awal aktif (top-k blok via indexer + kernel sparse attention; dense ≤2051 bit-identik). Sisa: uji paritas/quality vs referensi atomic-engine dan optimasi prefill long-context (saat ini token-demi-token).

### Data metadata GGUF Qwen4-35B-A3B (shard 1)
- `general.architecture = qwen4exp`, block_count = 41.
- `attention.indexer.head_count = 4`, `key_length = 128`,
  `top_k = 2048`; `rope.dimension_count = 64`,
  `rope.dimension_sections = [...]`, `rope.freq_base = 10000000`.
- **44 tensor indexer** (11 layer atensi QSA × 4): `blk.{3,7,11,...}.indexer.q_proj.weight`
  [2048, 512] BF16, `k_proj` [2048, 128] BF16, `q_norm`/`k_norm` [128] F32.
  Total bobot indexer ±29 MB (kecil; bukan blocker VRAM).
- Saat ini engine menolak `max_ctx > top_k` dengan pesan:
  `qwen4 sparse attention: max_ctx {max_ctx} > indexer.top_k {topk} belum didukung (dense tepat sampai top_k)`
  sehingga server mengembalikan 400 untuk ctx > 2048.

### Kenapa belum dikerjakan
QSA adalah sparse attention penuh, bukan sekadar memangkas KV dense:
1. Perlu store index vektor K terproyeksi (`k_proj` + RoPE + `k_norm`)
   ke pool per blok (rasio kompresi per layer), lalu score `q_proj`
   (4 head ×128) terhadap pool blok dan top-k seleksi (top_k=2048) per
   query.
2. Kernel attention dense saat ini (`attn_decode`) hanya membaca KV
   kontigu 0..kv_len; perlu kernel sparse/block-union attention yang
   mengumpulkan K/V terpilih (gather) atau memakai block-union mask.
3. Referensi lengkap ada di `/root/atomic-engine/engine/src/poly/`:
   `qwen4.cpp` (`idx_store_pool`, `qsa_score/topk/attend`,
   `layer_uses_basinkv_qsa`), `qwen4_qsa_select.cu` (~1,6 ribu baris,
   scorer 4-head + top-k), `prefill_q8_gemm_test.cu` (uji QSA union).
   Porting membutuhkan FFI/kernel baru (store pool, score, top-k, sparse
   attention) + uji paritas terhadap referensi; estimasi multi-hari.

### Rencana implementasi bertahap
1. Load 44 tensor indexer per layer QSA ke VRAM (BF16→F32 atau kernel
   BF16) + RoPE partial sesuai `rope.dimension_count/sections`.
2. Kernel `idx_store_pool` (proyeksi k, normalisasi, simpan per blok) dan
   `qsa_score`/top-k (blocking/top_k=2048) dengan scratch per slot.
3. Kernel sparse attention (gather top-k atau block-union) yang membaca
   KV paged Q8_0; integrasikan di `decode_step` untuk posisi > top_k.
4. Gate: paritas logits/token vs implementasi dense untuk ≤2048 (tidak
   boleh berubah), parity bertahap vs referensi atomic-engine untuk
   konteks 2050–4096, uji kualitas generasi prompt panjang, ukur VRAM
   (perkiraan index pool per slot: `(ctx/idx_block)*128*4` ×11 layer,
   beberapa MB) dan kecepatan decode.
5. Sampai selesai, batas 2048 dipertahankan (error 400 bersih) agar
   tidak menghasilkan output salah.
