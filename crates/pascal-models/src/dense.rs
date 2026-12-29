//! Loader + graph **Dense Qwen2/Qwen2.5** (Llama-like) untuk T3.1.
//!
//! Ruang lingkup task ini: kebenaran numerik dulu. Seluruh graph dijalankan
//! di CPU host f32, bobot didequant dari GGUF memakai `pascal_quant`
//! (tidak ada duplikasi logika dequant). Jalur GPU (VmmArena + dp4a)
//! direncanakan pada T3.2 dan sengaja tidak dipakai di sini.
//!
//! Memori: bobot didequant **per tensor** saat dibutuhkan lalu dilepas.
//! Model 7B q4_k_m ≈ 26 GB bila didequant penuh, sedangkan RAM host 23 GB,
//! jadi puncak pemakaian dijaga ~2.7 GB (tensor terbesar = `output.weight`).

use anyhow::{bail, Context as _, Result};

use crate::cpu;

/// Konfigurasi arsitektur hasil pembacaan metadata GGUF `qwen2.*`.
#[derive(Debug, Clone)]
pub struct Qwen2Config {
    pub arch: String,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub head_dim: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
    pub n_ctx_train: usize,
}

impl Qwen2Config {
    pub fn from_gguf(set: &pascal_gguf::GgufSet) -> Result<Self> {
        let arch = set
            .arch()
            .context("GGUF tanpa metadata general.architecture")?
            .to_string();
        if arch != "qwen2" {
            bail!(
                "arsitektur '{arch}' tidak didukung; pascal-models T3.1 hanya mendukung 'qwen2' \
                 (Qwen2/Qwen2.5 dense)"
            );
        }
        let key = |k: &str| format!("{arch}.{k}");
        let need_u32 = |k: &str| -> Result<usize> {
            set.u32_of(&key(k))
                .map(|v| v as usize)
                .with_context(|| format!("metadata '{}' tidak ada", key(k)))
        };

        let n_layers = need_u32("block_count")?;
        let n_heads = need_u32("attention.head_count")?;
        let n_kv_heads = set
            .u32_of(&key("attention.head_count_kv"))
            .map(|v| v as usize)
            .unwrap_or(n_heads);
        let n_embd = need_u32("embedding_length")?;
        let n_ff = need_u32("feed_forward_length")?;
        let head_dim = set
            .u32_of(&key("attention.key_length"))
            .map(|v| v as usize)
            .unwrap_or(n_embd / n_heads);
        let rope_base = set.f32_of(&key("rope.freq_base")).unwrap_or(10_000.0);
        let rms_eps = set
            .f32_of(&key("attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-5);

        if n_heads == 0 || n_kv_heads == 0 || n_heads % n_kv_heads != 0 {
            bail!("konfigurasi head tidak valid: n_heads={n_heads}, n_kv_heads={n_kv_heads}");
        }

        Ok(Self {
            arch: arch.clone(),
            n_layers,
            n_heads,
            n_kv_heads,
            n_embd,
            n_ff,
            head_dim,
            rope_base,
            rms_eps,
            n_ctx_train: need_u32("context_length").unwrap_or(0),
        })
    }

    /// Dimensi keluaran proyeksi q/k/v: `n_heads * head_dim`.
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// Dimensi keluaran proyeksi k/v (GQA): `n_kv_heads * head_dim`.
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
}

/// Satu tensor bobot yang sudah didequant ke f32, layout baris `[n_out][k]`.
#[derive(Debug, Clone)]
pub struct DenseTensor {
    pub name: String,
    pub k: usize,
    pub n_out: usize,
    pub data: Vec<f32>,
}

impl DenseTensor {
    pub fn row(&self, n: usize) -> &[f32] {
        &self.data[n * self.k..(n + 1) * self.k]
    }
}

/// Semua bobot satu blok transformer.
#[derive(Debug, Clone)]
pub struct DenseLayer {
    pub idx: usize,
    pub attn_norm: Vec<f32>,
    pub wq: DenseTensor,
    pub bq: Vec<f32>,
    pub wk: DenseTensor,
    pub bk: Vec<f32>,
    pub wv: DenseTensor,
    pub bv: Vec<f32>,
    pub wo: DenseTensor,
    pub ffn_norm: Vec<f32>,
    pub w_gate: DenseTensor,
    pub w_up: DenseTensor,
    pub w_down: DenseTensor,
}

/// Cache KV kontigu f32 untuk seluruh konteks.
///
/// Layout: `[n_layers][n_kv_heads][kv_cap][head_dim]` untuk `k` dan `v`
/// masing-masing. Slot per layer wajib ada: tanpa itu setiap layer menimpa
/// posisi yang sama dan decode inkremental membaca KV layer lain.

#[derive(Debug, Clone)]
pub struct KvCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub kv_cap: usize,
    pub filled: usize,
}

impl KvCache {
    pub fn new(cfg: &Qwen2Config, kv_cap: usize) -> Self {
        let n = cfg.n_layers * cfg.n_kv_heads * kv_cap * cfg.head_dim;
        Self {
            k: vec![0.0; n],
            v: vec![0.0; n],
            kv_cap,
            filled: 0,
        }
    }
}

/// Model Dense Qwen2 yang siap menjalankan prefill (batched) dan decode.
pub struct Qwen2Dense {
    pub cfg: Qwen2Config,
    set: pascal_gguf::GgufSet,
}

impl Qwen2Dense {
    /// Buka GGUF (single file maupun shard `-00001-of-000NN`) dan validasi arsitektur.
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let set = pascal_gguf::GgufSet::open(path)?;
        let cfg = Qwen2Config::from_gguf(&set)?;
        Ok(Self { cfg, set })
    }

    pub fn gguf(&self) -> &pascal_gguf::GgufSet {
        &self.set
    }

    /// Dequant satu tensor bobot penuh menjadi f32 `[n_out][k]`.
    fn tensor(&self, name: &str) -> Result<DenseTensor> {
        let tr = self
            .set
            .tensor(name)
            .with_context(|| format!("tensor '{name}' tidak ada di GGUF"))?;
        let dims = &tr.info.dims;
        if dims.len() != 2 {
            bail!("tensor '{name}' bukan matriks 2D (dims={dims:?})");
        }
        let k = dims[0] as usize;
        let n_out = dims[1] as usize;
        let raw = self.set.read_tensor(tr)?;
        let mut data = vec![0.0f32; n_out * k];
        pascal_quant::dequant_to_f32(tr.info.dtype, &raw, n_out * k, &mut data)
            .map_err(|e| anyhow::anyhow!("dequant '{name}' gagal: {e}"))?;
        Ok(DenseTensor {
            name: name.to_string(),
            k,
            n_out,
            data,
        })
    }

    /// Vektor 1D f32 (bias / bobot norm).
    fn vector(&self, name: &str, expected: usize) -> Result<Vec<f32>> {
        let tr = self
            .set
            .tensor(name)
            .with_context(|| format!("tensor '{name}' tidak ada di GGUF"))?;
        let n = tr.info.n_elements() as usize;
        if n != expected {
            bail!("tensor '{name}' panjang {n}, seharusnya {expected}");
        }
        let raw = self.set.read_tensor(tr)?;
        let mut data = vec![0.0f32; n];
        pascal_quant::dequant_to_f32(tr.info.dtype, &raw, n, &mut data)
            .map_err(|e| anyhow::anyhow!("dequant '{name}' gagal: {e}"))?;
        Ok(data)
    }

    /// Baris-baris `token_embd` untuk token tertentu (gather per baris, hemat RAM).
    fn embed_rows(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let tr = self
            .set
            .tensor("token_embd.weight")
            .context("tensor 'token_embd.weight' tidak ada")?;
        let dims = &tr.info.dims;
        if dims.len() != 2 {
            bail!("token_embd.weight bukan 2D (dims={dims:?})");
        }
        let k = dims[0] as usize;
        let n_vocab = dims[1] as usize;
        let raw = self.set.read_tensor(tr)?;
        let row_bytes = raw.len() / n_vocab;
        let mut out = vec![0.0f32; tokens.len() * k];
        for (t, &id) in tokens.iter().enumerate() {
            let id = id as usize;
            if id >= n_vocab {
                bail!("token id {id} di luar vocab ({n_vocab})");
            }
            let src = &raw[id * row_bytes..(id + 1) * row_bytes];
            let mut row = vec![0.0f32; k];
            pascal_quant::dequant_to_f32(tr.info.dtype, src, k, &mut row)
                .map_err(|e| anyhow::anyhow!("dequant token_embd baris {id} gagal: {e}"))?;
            out[t * k..t * k + k].copy_from_slice(&row);
        }
        Ok(out)
    }

    pub fn layer(&self, idx: usize) -> Result<DenseLayer> {
        let p = |n: &str| format!("blk.{idx}.{n}");
        let cfg = &self.cfg;
        Ok(DenseLayer {
            idx,
            attn_norm: self.vector(&p("attn_norm.weight"), cfg.n_embd)?,
            wq: self.tensor(&p("attn_q.weight"))?,
            bq: self.vector(&p("attn_q.bias"), cfg.q_dim())?,
            wk: self.tensor(&p("attn_k.weight"))?,
            bk: self.vector(&p("attn_k.bias"), cfg.kv_dim())?,
            wv: self.tensor(&p("attn_v.weight"))?,
            bv: self.vector(&p("attn_v.bias"), cfg.kv_dim())?,
            wo: self.tensor(&p("attn_output.weight"))?,
            ffn_norm: self.vector(&p("ffn_norm.weight"), cfg.n_embd)?,
            w_gate: self.tensor(&p("ffn_gate.weight"))?,
            w_up: self.tensor(&p("ffn_up.weight"))?,
            w_down: self.tensor(&p("ffn_down.weight"))?,
        })
    }

    /// Jalankan graph untuk `tokens` pada posisi mulai `start`.
    ///
    /// `kv` harus punya `filled == start`; setelah selesai `filled` bertambah
    /// `tokens.len()`. Mengembalikan logits `[n_tokens][n_vocab]` bila
    /// `all_logits`, atau hanya baris terakhir `[1][n_vocab]`.
    pub fn forward(
        &self,
        tokens: &[u32],
        kv: &mut KvCache,
        start: usize,
        all_logits: bool,
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let m = tokens.len();
        if m == 0 {
            bail!("forward dipanggil tanpa token");
        }
        if start + m > kv.kv_cap {
            bail!(
                "kv_cap {} tidak cukup untuk posisi {}..{}",
                kv.kv_cap,
                start,
                start + m
            );
        }
        let h = cfg.n_embd;
        let hd = cfg.head_dim;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let scale = 1.0 / (hd as f32).sqrt();

        // 1) embedding lookup + dequant baris.
        let mut x = self.embed_rows(tokens)?;

        let mut buf_norm = vec![0.0f32; m * h];
        let mut q = vec![0.0f32; m * q_dim];
        let mut k_new = vec![0.0f32; m * kv_dim];
        let mut v_new = vec![0.0f32; m * kv_dim];
        let mut attn = vec![0.0f32; m * q_dim];
        let mut proj = vec![0.0f32; m * h];

        for l in 0..cfg.n_layers {
            let layer = self.layer(l)?;

            // --- atensi ---
            cpu::rmsnorm_rows(&x, &layer.attn_norm, cfg.rms_eps, m, h, &mut buf_norm);
            cpu::linear(
                &buf_norm,
                m,
                h,
                &layer.wq.data,
                Some(&layer.bq),
                q_dim,
                &mut q,
            );
            cpu::linear(
                &buf_norm,
                m,
                h,
                &layer.wk.data,
                Some(&layer.bk),
                kv_dim,
                &mut k_new,
            );
            cpu::linear(
                &buf_norm,
                m,
                h,
                &layer.wv.data,
                Some(&layer.bv),
                kv_dim,
                &mut v_new,
            );

            cpu::rope_neox(&mut q, m, cfg.n_heads, hd, hd, cfg.rope_base, start);
            cpu::rope_neox(&mut k_new, m, cfg.n_kv_heads, hd, hd, cfg.rope_base, start);

            // tulis token baru ke cache KV.
            for t in 0..m {
                for head in 0..cfg.n_kv_heads {
                    let src = (t * cfg.n_kv_heads + head) * hd;
                    let dst = ((l * cfg.n_kv_heads + head) * kv.kv_cap + start + t) * hd;
                    kv.k[dst..dst + hd].copy_from_slice(&k_new[src..src + hd]);
                    kv.v[dst..dst + hd].copy_from_slice(&v_new[src..src + hd]);
                }
            }

            let layer_base = l * cfg.n_kv_heads * kv.kv_cap * hd;
            cpu::attention_causal(
                &q,
                &kv.k[layer_base..],
                &kv.v[layer_base..],
                &mut attn,
                m,
                start,
                cfg.n_heads,
                cfg.n_kv_heads,
                hd,
                kv.kv_cap,
                scale,
            );

            cpu::linear(&attn, m, q_dim, &layer.wo.data, None, h, &mut proj);
            cpu::add_assign(&mut x, &proj);

            // --- MLP (SwiGLU) ---
            cpu::rmsnorm_rows(&x, &layer.ffn_norm, cfg.rms_eps, m, h, &mut buf_norm);
            let n_ff = layer.w_gate.n_out;
            let mut gate = vec![0.0f32; m * n_ff];
            let mut up = vec![0.0f32; m * n_ff];
            cpu::linear(&buf_norm, m, h, &layer.w_gate.data, None, n_ff, &mut gate);
            cpu::linear(&buf_norm, m, h, &layer.w_up.data, None, n_ff, &mut up);
            let mut act = vec![0.0f32; m * n_ff];
            cpu::silu_mul(&gate, &up, &mut act);
            let mut down = vec![0.0f32; m * h];
            cpu::linear(&act, m, n_ff, &layer.w_down.data, None, h, &mut down);
            cpu::add_assign(&mut x, &down);

            // laporkan progres agar pemanggil bisa memantau model besar.
        }

        kv.filled = start + m;

        // 2) norm akhir + head output.
        let out_norm = self.vector("output_norm.weight", h)?;
        cpu::rmsnorm_rows(&x, &out_norm, cfg.rms_eps, m, h, &mut buf_norm);

        let head = self.tensor("output.weight")?;
        let n_vocab = head.n_out;
        if all_logits {
            let mut logits = vec![0.0f32; m * n_vocab];
            cpu::linear(&buf_norm, m, h, &head.data, None, n_vocab, &mut logits);
            Ok(logits)
        } else {
            let last = &buf_norm[(m - 1) * h..m * h];
            let mut logits = vec![0.0f32; n_vocab];
            cpu::linear(last, 1, h, &head.data, None, n_vocab, &mut logits);
            Ok(logits)
        }
    }

    /// Nomor vocab dari `output.weight` / `token_embd.weight`.
    pub fn n_vocab(&self) -> Result<usize> {
        let tr = self
            .set
            .tensor("output.weight")
            .or_else(|| self.set.tensor("token_embd.weight"))
            .context("GGUF tanpa output.weight/token_embd.weight")?;
        Ok(tr.info.dims[1] as usize)
    }
}
