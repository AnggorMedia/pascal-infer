//! Konfigurasi MoE yang diturunkan dari metadata GGUF.
//!
//! Loader bersifat generik: ia hanya membaca kunci metadata yang memang ada di
//! GGUF (`general.architecture` + `{arch}.expert_count` dan kawan-kawan), lalu
//! menyimpulkan bentuk graph dari tensor yang ada. Dengan begitu model
//! Qwen3-MoE, Qwen3.5-MoE (hibrida SSM), Qwen3-VL-MoE, maupun MoE bergaya lain
//! dengan susunan tensor sama dapat dimuat tanpa cabang per-arsitektur.

use anyhow::{Result, bail};

use pascal_gguf::{GgufSet, MetaValue};

/// Fungsi gating router, mengikuti `llama_expert_gating_func_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GatingFunc {
    /// Bobot router = softmax penuh, lalu ambil top-k dan normalisasi ulang.
    Softmax,
    /// Bobot router = sigmoid per expert, lalu ambil top-k dan normalisasi ulang.
    Sigmoid,
    /// Bobot router = softmax, dipakai apa adanya (tanpa normalisasi ulang top-k).
    SoftmaxWeight,
    /// Bobot router = sqrt(softplus(logit)).
    SqrtSoftplus,
}

impl GatingFunc {
    /// Terjemahkan nilai `expert_gating_func` dari GGUF; `None` → softmax.
    pub fn from_kode(kode: Option<u32>) -> Self {
        match kode {
            Some(2) => GatingFunc::Sigmoid,
            Some(3) => GatingFunc::SoftmaxWeight,
            Some(4) => GatingFunc::SqrtSoftplus,
            _ => GatingFunc::Softmax,
        }
    }
}

/// Parameter blok recurrent (Gated DeltaNet) pada model hibrida seperti
/// `qwen35moe`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SsmConfig {
    pub conv_kernel: usize,
    pub state_size: usize,
    pub group_count: usize,
    pub dt_rank: usize,
    pub inner_size: usize,
}

impl SsmConfig {
    /// Jumlah kanal konvolusi: `inner + 2 * group_count * state_size`
    /// (Q + K + V).
    pub fn conv_channels(&self) -> usize {
        self.inner_size + 2 * self.group_count * self.state_size
    }
    pub fn key_dim(&self) -> usize {
        self.state_size * self.group_count
    }
    pub fn value_dim(&self) -> usize {
        self.inner_size
    }
    pub fn n_k_heads(&self) -> usize {
        self.group_count
    }
    pub fn n_v_heads(&self) -> usize {
        self.dt_rank
    }
    pub fn head_k_dim(&self) -> usize {
        self.state_size
    }
    pub fn head_v_dim(&self) -> usize {
        self.inner_size / self.dt_rank
    }
    /// True bila bentuk DeltaNet memenuhi asumsi graph (S_k == S_v dan
    /// `n_v_heads` kelipatan `n_k_heads`).
    pub fn valid(&self) -> bool {
        self.dt_rank > 0
            && self.group_count > 0
            && self.inner_size % self.dt_rank == 0
            && self.head_v_dim() == self.state_size
            && self.n_v_heads() % self.n_k_heads() == 0
    }
}

/// Konfigurasi hyper-connection (qwen4exp): residual = `count` stream
/// berdimensi `n_embd`; mixer low-rank `low_rank` menggantikan RMSNorm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HcConfig {
    pub count: usize,
    pub low_rank: usize,
}

impl HcConfig {
    pub fn wide(&self, dim: usize) -> usize {
        self.count * dim
    }
}

/// Konfigurasi PLE (per-layer embedding n-gram, qwen4exp).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleConfig {
    pub layer: usize,
    pub ngram: usize,
    pub per_gram: usize,
    pub head_dim: usize,
    pub mult: Vec<u64>,
    pub offsets: Vec<u64>,
    pub vocab: Vec<u64>,
    pub eos: u32,
    pub kernel: usize,
}

impl PleConfig {
    pub fn heads(&self) -> usize {
        (self.ngram - 1) * self.per_gram
    }
    /// Posisi history konvolusi (tap mundur tiap `ngram` token).
    pub fn hist(&self) -> usize {
        (self.kernel - 1) * self.ngram
    }
}

/// Konfigurasi lengkap satu model MoE.
///
/// Field `dense.*` mengikuti `Qwen2Config` agar helper `pascal_models::cpu`
/// dapat dipakai langsung; field `moe.*` menjelaskan jalur feed-forward.
#[derive(Debug, Clone)]
pub struct MoeConfig {
    /// Nilai `general.architecture`, mis. `qwen3moe`.
    pub arch: String,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub n_embd: usize,
    /// Lebar feed-forward dense (dipakai hanya oleh layer `leading_dense`).
    pub n_ff: usize,
    pub head_dim: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
    pub n_ctx_train: usize,
    /// Jumlah expert per layer (routed).
    pub n_expert: usize,
    /// Jumlah expert yang diaktifkan per token (`expert_used_count`).
    pub n_expert_used: usize,
    /// Lebar FFN satu expert (`expert_feed_forward_length`).
    pub n_ff_expert: usize,
    /// Lebar FFN shared expert; `None` bila model tidak punya shared expert.
    pub n_ff_shexp: Option<usize>,
    /// Arsitektur dense-hibrid tanpa expert (qwen35 dense): FFN dipakai
    /// sebagai satu expert semu oleh jalur loader MoE.
    pub is_dense_ffn: bool,
    /// Jumlah layer dense di awal model (`leading_dense_block_count`), 0 bila semua MoE.
    pub n_leading_dense: usize,
    pub gating: GatingFunc,
    /// Skala tambahan bobot expert (`expert_weights_scale`), umumnya 1.0.
    pub expert_weights_scale: f32,
    /// Jumlah blok di GGUF (termasuk blok MTP/NextN yang tidak dijalankan
    /// pada pass utama). Untuk model non-MTP sama dengan `n_layers`.
    pub n_layers_total: usize,
    /// Jumlah dimensi yang dirotasi RoPE (`rope.dimension_count`).
    pub n_rot: usize,
    /// Parameter SSM/DeltaNet; `Some` pada model hibrida `qwen35moe`.
    pub ssm: Option<SsmConfig>,
    /// `true` untuk layer yang memakai full attention (KV cache); `false`
    /// untuk layer recurrent DeltaNet.
    pub recurrent_layers: Vec<bool>,
    /// Hyper-connection (qwen4exp); `None` pada arsitektur lain.
    pub hc: Option<HcConfig>,
    /// PLE n-gram (qwen4exp); `None` bila tidak ada layer PLE.
    pub ple: Option<PleConfig>,
    /// Gerbang norm akhir SSM memakai sigmoid(z) (qwen4exp), bukan silu(z).
    pub ssm_gate_sigmoid: bool,
    /// Budget sparse-attention indexer (qwen4exp); di bawah nilai ini
    /// atensi bersifat dense persis.
    pub qsa_top_k: Option<usize>,
    /// Geometri indexer QSA: jumlah head (4) dan panjang key per head (128).
    pub qsa_heads: usize,
    pub qsa_dim: usize,
    /// Rasio kompresi blok indexer per layer (`attention.compress_ratios`).
    pub qsa_ratios: Vec<usize>,
    /// Layer shortconv (LFM): tanpa KV cache, mixer konvolusi kausal.
    pub conv_layers: Vec<bool>,
    /// Jendela sliding-window SWA (0 = full attention di semua layer).
    pub swa_window: usize,
    /// Pola per-layer SWA (`attention.sliding_window_pattern`); kosong = tidak ada.
    pub swa_pattern: Vec<bool>,
    pub rope_dim_swa: usize,
    pub rope_base_swa: f32,
    /// Aktivasi FFN GELU-erf (spark2_5) alih-alih SiLU.
    pub ffn_gelu_erf: bool,
    /// Jumlah kepala KV per layer (gemma4: SWA 8 vs global 2); kosong =
    /// pakai `n_kv_heads` global di semua layer.
    pub kv_heads_layers: Vec<usize>,
    /// head_dim K/V per layer (gemma4: SWA 256 vs global 512); kosong =
    /// pakai `head_dim` global.
    pub head_dim_layers: Vec<usize>,
    /// Softcapping logit akhir (gemma4: 30.0); 0 = nonaktif.
    pub final_logit_softcap: f32,
    /// Aktivasi FFN GELU aproksimasi-tanh ggml (gemma4).
    pub ffn_gelu_tanh: bool,
    /// Skala embedding input (gemma4: sqrt(n_embd)); 1.0 = tanpa skala.
    pub embed_scale: f32,
    /// Toggle diagnostik isolasi jalur gemma4 (env PASCAL_GEMMA_*).
    pub gemma_no_vnorm: bool,
    pub gemma_no_dense: bool,
    pub gemma_no_moe: bool,
    /// Faktor YaRN (gpt-oss: 32); 0 = tanpa scaling rope.
    pub rope_yarn_factor: f32,
    pub rope_orig_ctx: usize,
    /// Aktivasi expert SWIGLU_OAI (gpt-oss) alih-alih SiLU.
    pub ffn_swiglu_oai: bool,
}

impl MoeConfig {
    pub fn layer_swa(&self, li: usize) -> bool {
        self.swa_pattern.get(li).copied().unwrap_or(false)
    }

    pub fn layer_kv_heads(&self, li: usize) -> usize {
        self.kv_heads_layers.get(li).copied().filter(|v| *v > 0).unwrap_or(self.n_kv_heads)
    }

    pub fn layer_head_dim(&self, li: usize) -> usize {
        self.head_dim_layers.get(li).copied().filter(|v| *v > 0).unwrap_or(self.head_dim)
    }

    /// Skala softmax atensi layer ini (gemma4 memakai 1.0 tanpa 1/sqrt(d)).
    pub fn attn_scale(&self, li: usize) -> f32 {
        if self.arch == "gemma4" && std::env::var_os("PASCAL_GEMMA_ATTN_INV_SQRT").is_none() {
            1.0
        } else if self.arch == "gpt-oss" && self.rope_yarn_factor > 1.0
            && std::env::var_os("PASCAL_GPTOSS_NO_YARN_SCALE").is_none() {
            // YaRN: llama.cpp membagi-balik faktor internal rope_yarn
            // pada yarn_attn_factor (llama-context.cpp), sehingga skala
            // cos/sin efektif = m=(0.1*ln(f)+1) sekali saja; dot q.k
            // diskalakan m^2.
            if let Ok(v) = std::env::var("PASCAL_GPTOSS_ATTN_SCALE") {
                if let Ok(x) = v.parse::<f32>() {
                    return x;
                }
            }
            let m = 0.1 * self.rope_yarn_factor.ln() + 1.0;
            (m * m) / (self.layer_head_dim(li) as f32).sqrt()
        } else {
            1.0 / (self.layer_head_dim(li) as f32).sqrt()
        }
    }

    /// Jendela atensi layer ini untuk parameter kernel (0 = penuh).
    pub fn layer_window(&self, li: usize) -> i32 {
        if std::env::var_os("PASCAL_SPARK_FULLROPE").is_some() {
            return 0;
        }
        if self.layer_swa(li) && self.swa_window > 0 {
            self.swa_window as i32
        } else {
            0
        }
    }
    /// Bangun konfigurasi dari `GgufSet`, menolak model tanpa metadata MoE.
    pub fn from_gguf(set: &GgufSet) -> Result<Self> {
        let Some(arch) = set.arch() else {
            bail!("GGUF tidak punya metadata general.architecture");
        };
        let arch = arch.to_string();
        let kunci = |nama: &str| format!("{arch}.{nama}");
        let u32d = |nama: &str, default: u32| set.u32_of(&kunci(nama)).unwrap_or(default);

        // Model dense-hibrid qwen35 (mis. Qwen3.5-4B) tidak punya expert:
        // FFN dense-nya diperlakukan sebagai satu expert semu (n_expert=1)
        // agar jalur loader/decode MoE yang ada bisa memakainya.
        let dense_hybrid = matches!(arch.as_str(), "qwen35" | "spark2_5" | "qwen3vl" | "lfm3")
            && set.u32_of(&kunci("expert_count")).is_none();
        let n_expert = match set.u32_of(&kunci("expert_count")) {
            Some(n) => n,
            None if dense_hybrid => 1,
            None => bail!(
                "model arsitektur '{arch}' tidak punya kunci {}.expert_count; \
                 bukan model MoE, gunakan Qwen2Dense di pascal-models",
                arch
            ),
        };
        let n_expert_used =
            set.u32_of(&kunci("expert_used_count")).unwrap_or(if dense_hybrid { 1 } else { 0 });
        if n_expert_used == 0 || n_expert_used as usize > n_expert as usize {
            bail!(
                "expert_used_count tidak valid ({n_expert_used}) untuk expert_count {n_expert} \
                 pada arsitektur '{arch}'"
            );
        }

        let n_embd = u32d("embedding_length", 0) as usize;
        if n_embd == 0 {
            bail!("metadata {}.embedding_length hilang atau nol", arch);
        }

        let n_heads = u32d("attention.head_count", 0) as usize;
        if n_heads == 0 {
            bail!("metadata {}.attention.head_count hilang atau nol", arch);
        }
        let n_kv_heads = match set.u32_of(&kunci("attention.head_count_kv")) {
            Some(v) => v as usize,
            None => set
                .get(&kunci("attention.head_count_kv"))
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_u64()).find(|x| *x > 0).unwrap_or(0) as usize)
                .filter(|v| *v > 0)
                .unwrap_or(n_heads),
        };
        // Sebagian model (mis. LFM2-MoE) tidak menulis key_length; turunkan dari n_embd.
        let head_dim = set
            .u32_of(&kunci("attention.key_length"))
            .map(|v| v as usize)
            .unwrap_or(n_embd / n_heads.max(1));

        let n_ff = u32d("feed_forward_length", 0) as usize;
        let n_ff_expert = match set.u32_of(&kunci("expert_feed_forward_length")) {
            Some(v) => v as usize,
            None if dense_hybrid => n_ff,
            None => 0,
        };
        if n_ff_expert == 0 {
            bail!(
                "metadata {}.expert_feed_forward_length hilang; \
                 tidak dapat menentukan lebar FFN expert",
                arch
            );
        }
        let n_ff_shexp = set
            .u32_of(&kunci("expert_shared_feed_forward_length"))
            .map(|v| v as usize)
            .filter(|v| *v > 0);

        // `expert_shared_count` adalah jumlah shared expert; graph kita hanya
        // menangani satu blok shared expert (seperti llama.cpp).
        let n_shared = u32d("expert_shared_count", 0);
        if n_shared > 1 {
            bail!(
                "expert_shared_count = {n_shared} belum didukung (maksimum 1 shared expert)"
            );
        }

        Ok(MoeConfig {
            arch: arch.clone(),
            n_layers: u32d("block_count", 0) as usize,
            n_heads,
            n_kv_heads,
            n_embd,
            n_ff,
            head_dim,
            rope_base: set.f32_of(&kunci("rope.freq_base")).unwrap_or(10_000.0),
            rms_eps: set
                .f32_of(&kunci("attention.layer_norm_rms_epsilon"))
                .unwrap_or(1e-6),
            n_ctx_train: u32d("context_length", 0) as usize,
            n_expert: n_expert as usize,
            n_expert_used: n_expert_used as usize,
            n_ff_expert,
            n_ff_shexp,
            is_dense_ffn: dense_hybrid,
            n_leading_dense: u32d("leading_dense_block_count", 0) as usize,
            gating: GatingFunc::from_kode(set.u32_of(&kunci("expert_gating_func"))),
            expert_weights_scale: set
                .f32_of(&kunci("expert_weights_scale"))
                .unwrap_or(1.0),
            n_layers_total: 0,
            n_rot: 0,
            ssm: None,
            recurrent_layers: Vec::new(),
            hc: None,
            ple: None,
            ssm_gate_sigmoid: false,
            qsa_top_k: None,
            qsa_heads: 0,
            qsa_dim: 0,
            qsa_ratios: Vec::new(),
            conv_layers: Vec::new(),
            swa_window: 0,
            swa_pattern: Vec::new(),
            rope_dim_swa: 0,
            rope_base_swa: 0.0,
            ffn_gelu_erf: arch == "spark2_5",
            kv_heads_layers: Vec::new(),
            head_dim_layers: Vec::new(),
            final_logit_softcap: 0.0,
            ffn_gelu_tanh: arch == "gemma4",
            embed_scale: 1.0,
            gemma_no_vnorm: std::env::var_os("PASCAL_GEMMA_NO_VNORM").is_some(),
            gemma_no_dense: std::env::var_os("PASCAL_GEMMA_NO_DENSE").is_some(),
            gemma_no_moe: std::env::var_os("PASCAL_GEMMA_NO_MOE").is_some(),
            rope_yarn_factor: 0.0,
            rope_orig_ctx: 0,
            ffn_swiglu_oai: arch == "gpt-oss",
        })
        .and_then(|mut cfg| {
            let total = u32d("block_count", 0) as usize;
            let nextn = u32d("nextn_predict_layers", 0) as usize;
            if nextn >= total {
                bail!("nextn_predict_layers ({nextn}) tidak valid untuk block_count {total}");
            }
            cfg.n_layers_total = total;
            cfg.n_layers = total - nextn;
            cfg.n_rot = set
                .u32_of(&kunci("rope.dimension_count"))
                .map(|v| v as usize)
                .filter(|v| *v > 0)
                .unwrap_or(cfg.head_dim);
            cfg.swa_window = set.u32_of(&kunci("attention.sliding_window")).unwrap_or(0) as usize;
            cfg.swa_pattern = set
                .get(&kunci("attention.sliding_window_pattern"))
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .map(|v| match v {
                            MetaValue::Bool(b) => *b,
                            other => other.as_u64().map(|x| x != 0).unwrap_or(false),
                        })
                        .collect()
                })
                .unwrap_or_default();
            if cfg.swa_pattern.is_empty() && arch == "gpt-oss" {
                // llama.cpp load_swa_pattern(ml, 2) dense_first=false:
                // layer genap SWA, ganjil penuh.
                if std::env::var_os("PASCAL_GPTOSS_SWA_ODD").is_some() {
                    cfg.swa_pattern = (0..cfg.n_layers).map(|i| i % 2 == 1).collect();
                } else {
                    cfg.swa_pattern = (0..cfg.n_layers).map(|i| i % 2 == 0).collect();
                }
            }
            if set.str_of(&kunci("rope.scaling.type")) == Some("yarn") {
                cfg.rope_yarn_factor =
                    set.f32_of(&kunci("rope.scaling.factor")).unwrap_or(0.0);
                cfg.rope_orig_ctx =
                    set.u32_of(&kunci("rope.scaling.original_context_length")).unwrap_or(0) as usize;
            }
            cfg.rope_dim_swa = set
                .u32_of(&kunci("rope.dimension_count_swa"))
                .map(|v| v as usize)
                .filter(|v| *v > 0)
                .unwrap_or(cfg.n_rot);
            cfg.rope_base_swa = set.f32_of(&kunci("rope.freq_base_swa")).unwrap_or(cfg.rope_base);
            // Geometri atensi per-layer (gemma4): kepala KV dan head_dim
            // berbeda antara layer SWA dan layer global.
            cfg.kv_heads_layers = set
                .get(&kunci("attention.head_count_kv"))
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .map(|v| v.as_u64().unwrap_or(0) as usize)
                        .map(|n| if n == 0 { cfg.n_kv_heads } else { n })
                        .collect()
                })
                .unwrap_or_default();
            let key_len_swa = set.u32_of(&kunci("attention.key_length_swa")).map(|v| v as usize);
            if !cfg.swa_pattern.is_empty() || key_len_swa.is_some() {
                cfg.head_dim_layers = (0..cfg.n_layers)
                    .map(|li| {
                        if cfg.layer_swa(li) {
                            key_len_swa.unwrap_or(cfg.head_dim)
                        } else {
                            cfg.head_dim
                        }
                    })
                    .collect();
            }
            cfg.final_logit_softcap = set.f32_of(&kunci("final_logit_softcapping")).unwrap_or(0.0);
            if arch == "gemma4" && std::env::var_os("PASCAL_GEMMA_NO_EMBED_SCALE").is_none() {
                cfg.embed_scale = (cfg.n_embd as f32).sqrt();
            }
            // Prioritas: array metadata `attention.recurrent_layers` bila ada
            // (qwen4exp menamakan proyeksi recurrent `attn_qkv_gate`);
            // selain itu deteksi dari tensor attn_qkv/attn_qkv_gate.
            let rec_meta: Option<Vec<bool>> = set
                .get(&kunci("attention.recurrent_layers"))
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .map(|v| match v {
                            MetaValue::Bool(b) => *b,
                            other => other.as_u64().map(|x| x != 0).unwrap_or(false),
                        })
                        .collect()
                });
            cfg.recurrent_layers = match rec_meta {
                Some(v) if v.len() >= cfg.n_layers => v[..cfg.n_layers].to_vec(),
                _ => (0..cfg.n_layers)
                    .map(|i| {
                        (set.tensor(&format!("blk.{i}.attn_qkv.weight")).is_some()
                            || set.tensor(&format!("blk.{i}.attn_qkv_gate.weight")).is_some())
                            && set.tensor(&format!("blk.{i}.ssm_conv1d.weight")).is_some()
                    })
                    .collect(),
            };
            if let (Some(c), Some(lr)) = (
                set.u32_of(&kunci("hyper_connection.count")),
                set.u32_of(&kunci("hyper_connection.low_rank")),
            ) {
                if (c as usize) < 2 || lr == 0 {
                    bail!("hyper_connection tak didukung: count={c} low_rank={lr}");
                }
                cfg.hc = Some(HcConfig { count: c as usize, low_rank: lr as usize });
            }
            cfg.conv_layers = (0..cfg.n_layers)
                .map(|i| set.tensor(&format!("blk.{i}.shortconv.conv.weight")).is_some())
                .collect();
            cfg.ssm_gate_sigmoid = arch == "qwen4exp";
            cfg.qsa_top_k = set.u32_of(&kunci("attention.indexer.top_k")).map(|v| v as usize);
            cfg.qsa_heads = set.u32_of(&kunci("attention.indexer.head_count")).unwrap_or(0) as usize;
            cfg.qsa_dim = set.u32_of(&kunci("attention.indexer.key_length")).unwrap_or(0) as usize;
            cfg.qsa_ratios = set
                .get(&kunci("attention.compress_ratios"))
                .and_then(|v| v.as_array())
                .map(|a| a.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect())
                .unwrap_or_default();
            if let Some(a) = set.get(&kunci("ple.layers")).and_then(|v| v.as_array()) {
                if !a.is_empty() {
                    if a.len() > 1 {
                        bail!("lebih dari satu layer PLE belum didukung ({})", a.len());
                    }
                    let arr_u64 = |nama: &str| -> Result<Vec<u64>> {
                        set.get(&kunci(nama))
                            .and_then(|v| v.as_array())
                            .map(|arr| arr.iter().filter_map(|v| v.as_u64()).collect::<Vec<u64>>())
                            .filter(|v| !v.is_empty())
                            .ok_or_else(|| anyhow::anyhow!("metadata {}.{nama} hilang/kosong", arch))
                    };
                    let perlu = |nama: &str| -> Result<usize> {
                        set.u32_of(&kunci(nama))
                            .map(|v| v as usize)
                            .ok_or_else(|| anyhow::anyhow!("metadata {}.{nama} hilang", arch))
                    };
                    let ple = PleConfig {
                        layer: a[0].as_u64().ok_or_else(|| anyhow::anyhow!("ple.layers bukan bilangan"))? as usize,
                        ngram: perlu("ple.ngram_size")?,
                        per_gram: perlu("ple.heads_per_ngram")?,
                        head_dim: perlu("embedding_length_per_layer_input")?,
                        mult: arr_u64("ple.layer_multipliers")?,
                        offsets: arr_u64("ple.head_offsets")?,
                        vocab: arr_u64("ple.head_vocab_sizes")?,
                        eos: perlu("ple.eos_token_id")? as u32,
                        kernel: perlu("ple.conv_kernel")?,
                    };
                    if ple.ngram < 2 || ple.mult.len() < ple.ngram
                        || ple.offsets.len() < ple.heads() || ple.vocab.len() < ple.heads()
                        || ple.kernel == 0 || ple.layer >= cfg.n_layers {
                        bail!("konfigurasi PLE tidak konsisten: {ple:?}");
                    }
                    cfg.ple = Some(ple);
                }
            }
            if cfg.recurrent_layers.iter().any(|&r| r) {
                let perlu = |nama: &str| -> Result<usize> {
                    set.u32_of(&kunci(nama))
                        .map(|v| v as usize)
                        .ok_or_else(|| anyhow::anyhow!("metadata {}.{nama} hilang", arch))
                };
                let ssm = SsmConfig {
                    conv_kernel: perlu("ssm.conv_kernel")?,
                    state_size: perlu("ssm.state_size")?,
                    group_count: perlu("ssm.group_count")?,
                    dt_rank: perlu("ssm.time_step_rank")?,
                    inner_size: perlu("ssm.inner_size")?,
                };
                if !ssm.valid() {
                    bail!(
                        "konfigurasi SSM tidak didukung: head_v_dim {} vs state_size {} ",
                        ssm.head_v_dim(),
                        ssm.state_size
                    );
                }
                cfg.ssm = Some(ssm);
            }
            Ok(cfg)
        })
    }

    /// True bila layer `idx` memakai blok recurrent DeltaNet.
    pub fn is_recurrent(&self, idx: usize) -> bool {
        self.recurrent_layers.get(idx).copied().unwrap_or(false)
    }

    /// True bila layer full-attention memakai proyeksi Q tergabung gate
    /// (`attn_q` mengeluarkan `2 * q_dim`, layout per head `[q, gate]`).
    pub fn attn_q_gate(&self) -> bool {
        self.ssm.is_some()
    }

    /// Jumlah layer full-attention (slot KV cache yang benar-benar dipakai).
    pub fn n_full_attn_layers(&self) -> usize {
        self.recurrent_layers.iter().filter(|&&r| !r).count()
    }

    /// Pandangan konfigurasi yang kompatibel dengan `pascal_models::cpu::KvCache`.
    pub fn dense_view(&self) -> pascal_models::Qwen2Config {
        pascal_models::Qwen2Config {
            arch: self.arch.clone(),
            // Hanya layer full-attention yang memakai slot KV cache.
            n_layers: self.n_full_attn_layers(),
            n_heads: self.n_heads,
            n_kv_heads: self.n_kv_heads,
            n_embd: self.n_embd,
            n_ff: self.n_ff,
            head_dim: self.head_dim,
            rope_base: self.rope_base,
            rms_eps: self.rms_eps,
            n_ctx_train: self.n_ctx_train,
        }
    }

    /// Lebar keluaran proyeksi Q (`n_heads * head_dim`).
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// Lebar keluaran proyeksi K/V (`n_kv_heads * head_dim`).
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// True bila layer `idx` memakai jalur dense, bukan MoE.
    pub fn layer_dense(&self, idx: usize) -> bool {
        idx < self.n_leading_dense
    }
}
