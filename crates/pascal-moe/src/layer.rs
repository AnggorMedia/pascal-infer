//! Layer MoE: pemuatan tensor (lazy per layer) dan alur forward satu layer.
//!
//! Alur per layer mengikuti graph Dense di `pascal-models` untuk bagian
//! attention, lalu mengganti feed-forward dengan blok MoE:
//!
//! ```text
//! x = x + attn(rmsnorm(x))
//! x = x + moe_ffn(rmsnorm_ffn(x))
//! moe_ffn(z) = sum_{e in topk} w_e * down_e(silu(gate_e(z)) * up_e(z))
//!              + shexp_down(silu(shexp_gate(z)) * shexp_up(z)) * sigmoid(z·g_shexp)
//! ```

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use pascal_gguf::{GgmlType, GgufSet, TensorRef};
use pascal_models::cpu;
use pascal_models::dense::KvCache;
use pascal_models::DenseTensor;

use crate::config::{GatingFunc, HcConfig, MoeConfig, PleConfig};
use crate::router::{RouterPilihan, router_topk};

/// Tensor bobot expert 3D `[k][n_out][n_expert]` yang disimpan mentah dan
/// didequant per expert saat dibutuhkan.
///
/// Layout GGUF menempatkan indeks expert pada dimensi terakhir (`ne2`), sehingga
/// seluruh baris satu expert bersambung: cukup memotong `data` pada batas
/// `n_out * row_bytes`.
#[derive(Debug, Clone)]
pub struct ExpertTensor {
    pub nama: String,
    pub dtype: GgmlType,
    /// Panjang baris (jumlah elemen masukan tiap neuron).
    pub k: usize,
    /// Jumlah baris (lebar keluaran) satu expert.
    pub n_out: usize,
    pub n_expert: usize,
    /// Byte per baris; `data.len() == n_out * n_expert * row_bytes`.
    pub row_bytes: usize,
    /// Isi tensor bila dimuat penuh ke memori; kosong bila `berkas` dipakai.
    pub data: Vec<u8>,
    /// Sumber berkas untuk pembacaan per-expert (`pread`) tanpa memuat seluruh
    /// tensor 3D ke RAM. `(berkas, offset_absolut_awal_tensor)`.
    berkas: Option<(Arc<File>, u64)>,
}

impl ExpertTensor {
    /// Jumlah elemen satu expert (`k * n_out`).
    pub fn elemen_per_expert(&self) -> usize {
        self.k * self.n_out
    }

    /// Dequant satu expert ke `out` (panjang `k * n_out`, layout `[n_out][k]`).
    pub fn expert_into(&self, idx: usize, out: &mut [f32]) -> Result<()> {
        if idx >= self.n_expert {
            bail!(
                "indeks expert {idx} di luar jangkauan ({} expert) pada tensor {}",
                self.n_expert,
                self.nama
            );
        }
        let n = self.elemen_per_expert();
        if out.len() != n {
            bail!(
                "buffer expert {} butuh {n} elemen, diberi {}",
                self.nama,
                out.len()
            );
        }
        let mulai = idx * self.n_out * self.row_bytes;
        let panjang = self.n_out * self.row_bytes;
        if let Some((berkas, base)) = &self.berkas {
            let mut raw = vec![0u8; panjang];
            berkas
                .read_exact_at(&mut raw, *base + mulai as u64)
                .map_err(|e| anyhow::anyhow!("baca expert {idx} tensor {} gagal: {e}", self.nama))?;
            pascal_quant::dequant_to_f32(self.dtype, &raw, n, out)
                .map_err(|e| anyhow::anyhow!("dequant tensor {} gagal: {e}", self.nama))
        } else {
            let akhir = mulai + panjang;
            pascal_quant::dequant_to_f32(self.dtype, &self.data[mulai..akhir], n, out)
                .map_err(|e| anyhow::anyhow!("dequant tensor {} gagal: {e}", self.nama))
        }
    }
}

/// Shared expert tunggal (gate/up/down) plus bobot gerbang per-layer opsional.
#[derive(Debug, Clone)]
pub struct SharedExpert {
    pub gate: DenseTensor,
    pub up: DenseTensor,
    pub down: DenseTensor,
    /// `ffn_gate_inp_shexp.weight` (panjang `n_embd`); keluaran shared expert
    /// dikalikan `sigmoid(z · w)` bila ada.
    pub gate_inp: Option<Vec<f32>>,
}

/// Feed-forward satu layer: dense (leading block) atau MoE.
#[derive(Debug, Clone)]
pub enum FfnLapis {
    Dense {
        w_gate: DenseTensor,
        w_up: DenseTensor,
        w_down: DenseTensor,
    },
    Moe {
        /// Router `ffn_gate_inp` (`k = n_embd`, `n_out = n_expert`).
        router: DenseTensor,
        gate_exps: ExpertTensor,
        up_exps: ExpertTensor,
        down_exps: ExpertTensor,
        shared: Option<SharedExpert>,
    },
}

/// Bobot blok recurrent DeltaNet (Gated DeltaNet) satu layer.
#[derive(Debug, Clone)]
pub struct SsmBobot {
    /// `attn_qkv` (`k = n_embd`, `n_out = 2*key_dim + value_dim`).
    pub attn_qkv: DenseTensor,
    /// `attn_gate` (`k = n_embd`, `n_out = inner_size`).
    pub attn_gate: DenseTensor,
    /// `ssm_beta` (`n_out = n_v_heads`).
    pub beta: DenseTensor,
    /// `ssm_alpha` (`n_out = n_v_heads`).
    pub alpha: DenseTensor,
    /// `ssm_conv1d` mentah, layout `[channel][kernel]`.
    pub conv1d: Vec<f32>,
    /// `ssm_dt.bias` (`n_v_heads`).
    pub dt_bias: Vec<f32>,
    /// `ssm_a` (`n_v_heads`, sudah bernilai negatif seperti di GGUF).
    pub a: Vec<f32>,
    /// `ssm_norm` (`head_v_dim`).
    pub norm: Vec<f32>,
    /// `ssm_out` (`k = inner_size`, `n_out = n_embd`).
    pub out: DenseTensor,
}

/// Mixer hyper-connection CPU (qwen4exp), bobot sudah didequant f32.
#[derive(Debug, Clone)]
pub struct HcMixCpu {
    pub norm: Vec<f32>,
    pub down: DenseTensor,
    pub up: DenseTensor,
    pub inject: bool,
}

/// Bobot PLE CPU (qwen4exp, satu layer), sudah didequant f32.
#[derive(Debug, Clone)]
pub struct PleLayerCpu {
    pub key: DenseTensor,
    pub value: DenseTensor,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    pub conv: Vec<f32>,
}

/// Tabel n-gram PLE: akses baris acak dari berkas (Q8_0, head_dim per baris).
#[derive(Debug)]
pub struct PleTableCpu {
    file: File,
    base: u64,
    row_bytes: usize,
}

/// State PLE antar-panggilan batch dalam satu forward (history konvolusi +
/// token sebelumnya tersimpan sbg id+1, 0 = tidak ada).
#[derive(Debug, Clone)]
pub struct PleStateCpu {
    pub conv_hist: Vec<f32>,
    pub prev_plus1: Vec<u32>,
}

/// Mekanisme atensi satu layer: full attention (KV) atau recurrent DeltaNet.
#[derive(Debug, Clone)]
pub enum JenisAtensi {
    Penuh {
        wq: DenseTensor,
        bq: Option<Vec<f32>>,
        wk: DenseTensor,
        bk: Option<Vec<f32>>,
        wv: DenseTensor,
        bv: Option<Vec<f32>>,
        wo: DenseTensor,
        bo: Option<Vec<f32>>,
        /// `attn_q_norm` (RMS per head) bila model memakainya.
        q_norm: Option<Vec<f32>>,
        /// `attn_k_norm` (RMS per head) bila model memakainya.
        k_norm: Option<Vec<f32>>,
    },
    Recurrent(SsmBobot),
}

/// Satu layer transformer dengan blok MoE.
#[derive(Debug, Clone)]
pub struct MoeLayer {
    pub idx: usize,
    pub attn_norm: Vec<f32>,
    pub atensi: JenisAtensi,
    pub ffn_norm: Vec<f32>,
    pub ffn: FfnLapis,
    /// Mixer hyper-connection [attn, ffn] (qwen4exp saja).
    pub hc: Option<[HcMixCpu; 2]>,
    /// Bobot PLE layer ini bila layer ini adalah layer PLE (qwen4exp saja).
    pub ple: Option<PleLayerCpu>,
}

/// State recurrent (conv + matriks DeltaNet) untuk semua layer recurrent dan
/// sejumlah slot sesi. Slot yang berbeda punya state yang saling lepas.
#[derive(Debug, Clone)]
pub struct SsmCache {
    /// Per layer recurrent (urutan kemunculan): `n_slots * n_v_heads * S * S`.
    pub rec: Vec<Vec<f32>>,
    /// Per layer recurrent: `n_slots * conv_channels * (conv_kernel - 1)`.
    pub conv: Vec<Vec<f32>>,
    pub n_slots: usize,
}

impl SsmCache {
    /// Alokasi state nol untuk `n_slots` sesi.
    pub fn new(cfg: &MoeConfig, n_slots: usize) -> Self {
        let ssm = cfg.ssm.expect("SsmCache::new dipanggil untuk model non-SSM");
        let n_rec = cfg.recurrent_layers.iter().filter(|&&r| r).count();
        let rec_stride = ssm.n_v_heads() * ssm.state_size * ssm.state_size;
        let conv_stride = ssm.conv_channels() * ssm.conv_kernel.saturating_sub(1);
        Self {
            rec: (0..n_rec).map(|_| vec![0.0; n_slots * rec_stride]).collect(),
            conv: (0..n_rec).map(|_| vec![0.0; n_slots * conv_stride]).collect(),
            n_slots,
        }
    }

    fn kosong() -> Self {
        Self {
            rec: Vec::new(),
            conv: Vec::new(),
            n_slots: 0,
        }
    }
}

/// Deskripsi bentuk tensor MoE satu layer (dipakai untuk validasi & laporan).
#[derive(Debug, Clone, PartialEq)]
pub struct DeskripsiExps {
    pub router: Vec<usize>,
    pub gate: Vec<usize>,
    pub up: Vec<usize>,
    pub down: Vec<usize>,
    pub shared: Option<Vec<usize>>,
}

/// Peran sebuah tensor menurut namanya (tanpa prefix `blk.N.`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeranTensor {
    Router,
    GateExps,
    UpExps,
    DownExps,
    GateShared,
    UpShared,
    DownShared,
    GateSharedInp,
    Lain,
}

/// Klasifikasikan tensor berdasarkan suffix namanya.
pub fn peran_tensor(suffix: &str) -> PeranTensor {
    match suffix {
        "ffn_gate_inp.weight" => PeranTensor::Router,
        "ffn_gate_exps.weight" => PeranTensor::GateExps,
        "ffn_up_exps.weight" => PeranTensor::UpExps,
        "ffn_down_exps.weight" => PeranTensor::DownExps,
        "ffn_gate_shexp.weight" | "ffn_gate_shexp" => PeranTensor::GateShared,
        "ffn_up_shexp.weight" | "ffn_up_shexp" => PeranTensor::UpShared,
        "ffn_down_shexp.weight" | "ffn_down_shexp" => PeranTensor::DownShared,
        "ffn_gate_inp_shexp.weight" => PeranTensor::GateSharedInp,
        _ => PeranTensor::Lain,
    }
}

/// Bentuk tensor MoE satu layer (kosong bila layer itu dense).
pub fn deskripsi_moe(set: &GgufSet, idx: usize) -> DeskripsiExps {
    let ambil = |suffix: &str| -> Vec<usize> {
        let nama = format!("blk.{idx}.{suffix}");
        set.tensor(&nama)
            .map(|t| t.info.dims.iter().map(|d| *d as usize).collect())
            .unwrap_or_default()
    };
    let shexp = ambil("ffn_gate_shexp.weight");
    DeskripsiExps {
        router: ambil("ffn_gate_inp.weight"),
        gate: ambil("ffn_gate_exps.weight"),
        up: ambil("ffn_up_exps.weight"),
        down: ambil("ffn_down_exps.weight"),
        shared: if shexp.is_empty() { None } else { Some(shexp) },
    }
}

/// Model MoE siap forward.
///
/// Layer dimuat *lazy* dan di-cache di dalam `RefCell` — model 13 GiB tidak
/// boleh didequant seluruhnya ke f32 (akan butuh >100 GiB RAM). Karena memakai
/// `Rc`/`RefCell`, `Qwen2Moe` tidak `Sync`: satu instance per thread.
pub struct Qwen2Moe {
    cfg: MoeConfig,
    set: GgufSet,
    layers: RefCell<Vec<Option<Rc<MoeLayer>>>>,
    /// Cache `token_embd.weight` mentah (row_bytes, n_vocab, dtype).
    embed: RefCell<Option<TabelEmbed>>,
    /// Cache kepala keluaran yang sudah didequant.
    head: RefCell<Option<DenseTensor>>,
    /// State recurrent internal untuk API satu-sesi (`forward`/`forward_hidden`).
    ssm_internal: RefCell<Option<SsmCache>>,
    /// Cache mixer kepala hyper-connection (qwen4exp saja).
    hc_head: RefCell<Option<Rc<HcMixCpu>>>,
    /// Tabel n-gram PLE (qwen4exp saja).
    ple_table: Option<PleTableCpu>,
}

struct TabelEmbed {
    dtype: GgmlType,
    n_vocab: usize,
    k: usize,
    row_bytes: usize,
    data: Vec<u8>,
}

impl std::fmt::Debug for Qwen2Moe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen2Moe")
            .field("arch", &self.cfg.arch)
            .field("n_layers", &self.cfg.n_layers)
            .field("n_expert", &self.cfg.n_expert)
            .field("n_expert_used", &self.cfg.n_expert_used)
            .finish()
    }
}

impl Qwen2Moe {
    /// Buka berkas GGUF MoE dan baca konfigurasinya (tanpa mendequant bobot).
    pub fn open(path: &Path) -> Result<Self> {
        let set = GgufSet::open(path)
            .with_context(|| format!("gagal membuka GGUF {}", path.display()))?;
        let cfg = MoeConfig::from_gguf(&set)?;
        let layers = (0..cfg.n_layers).map(|_| None).collect();
        let ple_table = match &cfg.ple {
            Some(pc) => {
                let t = set
                    .tensor("per_layer_token_embd.weight")
                    .ok_or_else(|| anyhow::anyhow!("per_layer_token_embd.weight tidak ada"))?;
                if t.info.dims.len() != 2 || t.info.dims[0] as usize != pc.head_dim {
                    bail!("per_layer_token_embd: dims {:?} != [{}, rows]", t.info.dims, pc.head_dim);
                }
                let (file, base) = set.tensor_file(t)?;
                let row_bytes = (t.info.nbytes() as usize) / (t.info.dims[1] as usize);
                Some(PleTableCpu { file, base, row_bytes })
            }
            None => None,
        };
        Ok(Self {
            cfg,
            set,
            layers: RefCell::new(layers),
            embed: RefCell::new(None),
            head: RefCell::new(None),
            ssm_internal: RefCell::new(None),
            hc_head: RefCell::new(None),
            ple_table,
        })
    }

    /// Konfigurasi model.
    pub fn konfigurasi(&self) -> &MoeConfig {
        &self.cfg
    }

    /// Akses ke GGUF mentah (untuk inspeksi tensor / bench).
    pub fn gguf(&self) -> &GgufSet {
        &self.set
    }

    /// Jumlah token dalam kosakata.
    pub fn n_vocab(&self) -> usize {
        for nama in ["output.weight", "token_embd.weight"] {
            if let Some(t) = self.set.tensor(nama) {
                if t.info.dims.len() == 2 {
                    return t.info.dims[1] as usize;
                }
            }
        }
        0
    }

    /// Muat (atau ambil dari cache) satu layer.
    pub fn layer(&self, idx: usize) -> Result<Rc<MoeLayer>> {
        if idx >= self.cfg.n_layers {
            bail!(
                "layer {idx} di luar jangkauan (model punya {} layer)",
                self.cfg.n_layers
            );
        }
        if let Some(l) = self.layers.borrow()[idx].as_ref() {
            return Ok(Rc::clone(l));
        }
        let lapis = Rc::new(self.muat_layer(idx)?);
        self.layers.borrow_mut()[idx] = Some(Rc::clone(&lapis));
        Ok(lapis)
    }

    /// Forward `tokens` mulai posisi `start` memakai cache KV `kv`.
    ///
    /// Mode satu sesi (slot 0). Untuk model hibrida ber-state recurrent, state
    /// internal disimpan di dalam model (satu sesi). Multi-sesi memakai
    /// [`Qwen2Moe::forward_sesi`] dengan `SsmCache` milik pemanggil.
    ///
    /// `all_logits = false` mengembalikan logits token terakhir (`n_vocab` nilai),
    /// `true` mengembalikan logits semua token.
    pub fn forward(
        &self,
        tokens: &[u32],
        kv: &mut KvCache,
        start: usize,
        all_logits: bool,
    ) -> Result<Vec<f32>> {
        if self.cfg.ssm.is_some() {
            let mut g = self.ssm_internal.borrow_mut();
            if g.is_none() {
                *g = Some(SsmCache::new(&self.cfg, 1));
            }
            let ssm = g.as_mut().expect("state internal baru diisi");
            return self.forward_sesi(tokens, kv, ssm, 0, start, all_logits);
        }
        let mut kosong = SsmCache::kosong();
        self.forward_sesi(tokens, kv, &mut kosong, 0, start, all_logits)
    }

    /// Forward untuk satu sesi `slot` di dalam `ssm` (aman untuk multi-sesi
    /// selama tiap sesi punya `KvCache` dan `slot` sendiri).
    pub fn forward_sesi(
        &self,
        tokens: &[u32],
        kv: &mut KvCache,
        ssm: &mut SsmCache,
        slot: usize,
        start: usize,
        all_logits: bool,
    ) -> Result<Vec<f32>> {
        let m = tokens.len();
        let h = self.cfg.n_embd;
        if m == 0 {
            bail!("forward dipanggil tanpa token");
        }
        let x = self.forward_hidden_sesi(tokens, kv, ssm, slot, start, self.cfg.n_layers)?;

        let mut norm_akhir = vec![0f32; m * h];
        if self.cfg.hc.is_some() {
            // x sudah merupakan keluaran mixer kepala (termasuk RMSNorm per stream).
            norm_akhir.copy_from_slice(&x);
        } else {
            let w_norm = self.vektor("output_norm.weight", h)?;
            cpu::rmsnorm_rows(&x, &w_norm, self.cfg.rms_eps, m, h, &mut norm_akhir);
        }
        let n_vocab = self.n_vocab();
        if n_vocab == 0 {
            bail!("model tidak punya output.weight maupun token_embd.weight");
        }
        self.siapkan_head(n_vocab)?;
        let head = self.head.borrow();
        let head = head.as_ref().expect("kepala keluaran baru disiapkan");
        let n_baris = if all_logits { m } else { 1 };
        let awal = if all_logits { 0 } else { m - 1 };
        let mut logits = vec![0f32; n_baris * n_vocab];
        cpu::linear(
            &norm_akhir[awal * h..(awal + n_baris) * h],
            n_baris,
            h,
            &head.data,
            None,
            n_vocab,
            &mut logits,
        );
        Ok(logits)
    }

    /// Jalankan `sampai_layer` layer pertama, kembalikan hidden state `[m][n_embd]`.
    ///
    /// Dipakai bin `paritas_layer` untuk membandingkan satu layer MoE terhadap
    /// referensi tanpa menghitung seluruh model. Mode satu sesi (slot 0).
    pub fn forward_hidden(
        &self,
        tokens: &[u32],
        kv: &mut KvCache,
        start: usize,
        sampai_layer: usize,
    ) -> Result<Vec<f32>> {
        if self.cfg.ssm.is_some() {
            let mut g = self.ssm_internal.borrow_mut();
            if g.is_none() {
                *g = Some(SsmCache::new(&self.cfg, 1));
            }
            let ssm = g.as_mut().expect("state internal baru diisi");
            return self.forward_hidden_sesi(tokens, kv, ssm, 0, start, sampai_layer);
        }
        let mut kosong = SsmCache::kosong();
        self.forward_hidden_sesi(tokens, kv, &mut kosong, 0, start, sampai_layer)
    }

    /// Versi multi-sesi dari `forward_hidden`.
    pub fn forward_hidden_sesi(
        &self,
        tokens: &[u32],
        kv: &mut KvCache,
        ssm: &mut SsmCache,
        slot: usize,
        start: usize,
        sampai_layer: usize,
    ) -> Result<Vec<f32>> {
        let m = tokens.len();
        if m == 0 {
            bail!("forward dipanggil tanpa token");
        }
        if start + m > kv.kv_cap {
            bail!(
                "forward butuh posisi {}..{}, cache KV hanya {} token",
                start,
                start + m,
                kv.kv_cap
            );
        }
        let cfg = &self.cfg;
        let h = cfg.n_embd;
        let hd = cfg.head_dim;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let skala = 1.0 / (hd as f32).sqrt();

        let punya_ssm = cfg.ssm.is_some();
        if punya_ssm {
            let n_rec = cfg.recurrent_layers.iter().filter(|&&r| r).count();
            if ssm.n_slots <= slot {
                bail!(
                    "slot sesi {slot} di luar jangkauan SsmCache (n_slots = {})",
                    ssm.n_slots
                );
            }
            if ssm.rec.len() != n_rec || ssm.conv.len() != n_rec {
                bail!(
                    "SsmCache tidak cocok: punya {} layer rec / {} conv, model punya {n_rec}",
                    ssm.rec.len(),
                    ssm.conv.len()
                );
            }
        }

        let mut x = self.embed_rows(tokens)?;
        let mut buf_norm = vec![0f32; m * h];
        // ---- hyper-connection (qwen4exp): stream residual xhc ----
        let hc_cfg = cfg.hc;
        let mut xhc: Vec<f32> = Vec::new();
        let mut inj_attn = vec![0f32; m * hc_cfg.map(|c| c.count).unwrap_or(0)];
        let mut inj_ffn = vec![0f32; m * hc_cfg.map(|c| c.count).unwrap_or(0)];
        let mut ple_state: Option<PleStateCpu> = cfg.ple.as_ref().map(|pc| {
            let wide = hc_cfg.map(|c| c.wide(h)).unwrap_or(0);
            PleStateCpu { conv_hist: vec![0f32; pc.hist() * wide], prev_plus1: vec![0u32; pc.ngram - 1] }
        });
        if let Some(hc) = hc_cfg {
            xhc = vec![0f32; m * hc.wide(h)];
            for t in 0..m {
                for st in 0..hc.count {
                    let at = (t * hc.count + st) * h;
                    xhc[at..at + h].copy_from_slice(&x[t * h..(t + 1) * h]);
                }
            }
        }
        let mut q = vec![0f32; m * q_dim];
        let mut q_full = if cfg.attn_q_gate() {
            vec![0f32; m * 2 * q_dim]
        } else {
            Vec::new()
        };
        let mut gate_q = if cfg.attn_q_gate() {
            vec![0f32; m * q_dim]
        } else {
            Vec::new()
        };
        let mut k_baru = vec![0f32; m * kv_dim];
        let mut v_baru = vec![0f32; m * kv_dim];
        let mut attn = vec![0f32; m * q_dim];
        let mut proj = vec![0f32; m * h];
        let layer_stride = cfg.n_kv_heads * kv.kv_cap * hd;
        let mut kv_slot = 0usize;
        let mut rec_ord = 0usize;

        for il in 0..sampai_layer.min(cfg.n_layers) {
            let lapis = self.layer(il)?;

            if lapis.ple.is_some() {
                let pw = lapis.ple.as_ref().unwrap();
                let pc = cfg.ple.as_ref().unwrap();
                let st = ple_state.as_mut().expect("state PLE belum dibuat");
                self.ple_apply(pw, pc, &mut xhc, tokens, st)?;
            }
            // ---- normalisasi sebelum atensi ----
            if let Some(mix) = &lapis.hc {
                hc_mix_cpu(&mix[0], &xhc, m, cfg, &mut buf_norm, &mut inj_attn);
            } else {
                cpu::rmsnorm_rows(&x, &lapis.attn_norm, cfg.rms_eps, m, h, &mut buf_norm);
            }

            match &lapis.atensi {
                JenisAtensi::Penuh {
                    wq,
                    bq,
                    wk,
                    bk,
                    wv,
                    bv,
                    wo,
                    bo,
                    q_norm,
                    k_norm,
                } => {
                    let gate_tergabung = cfg.attn_q_gate();
                    if gate_tergabung {
                        cpu::linear(
                            &buf_norm,
                            m,
                            h,
                            &wq.data,
                            bq.as_deref(),
                            2 * q_dim,
                            &mut q_full,
                        );
                        for t in 0..m {
                            for head in 0..cfg.n_heads {
                                let src = (t * cfg.n_heads + head) * 2 * hd;
                                let dst = (t * cfg.n_heads + head) * hd;
                                q[dst..dst + hd].copy_from_slice(&q_full[src..src + hd]);
                                gate_q[dst..dst + hd]
                                    .copy_from_slice(&q_full[src + hd..src + 2 * hd]);
                            }
                        }
                    } else {
                        cpu::linear(
                            &buf_norm,
                            m,
                            h,
                            &wq.data,
                            bq.as_deref(),
                            q_dim,
                            &mut q,
                        );
                    }
                    cpu::linear(
                        &buf_norm,
                        m,
                        h,
                        &wk.data,
                        bk.as_deref(),
                        kv_dim,
                        &mut k_baru,
                    );
                    cpu::linear(
                        &buf_norm,
                        m,
                        h,
                        &wv.data,
                        bv.as_deref(),
                        kv_dim,
                        &mut v_baru,
                    );
                    if let Some(w) = q_norm {
                        rmsnorm_per_head(&mut q, m, cfg.n_heads, hd, w, cfg.rms_eps);
                    }
                    if let Some(w) = k_norm {
                        rmsnorm_per_head(&mut k_baru, m, cfg.n_kv_heads, hd, w, cfg.rms_eps);
                    }
                    cpu::rope_neox(&mut q, m, cfg.n_heads, hd, cfg.n_rot, cfg.rope_base, start);
                    cpu::rope_neox(
                        &mut k_baru,
                        m,
                        cfg.n_kv_heads,
                        hd,
                        cfg.n_rot,
                        cfg.rope_base,
                        start,
                    );
                    if kv.k.len() < (kv_slot + 1) * layer_stride
                        || kv.v.len() < (kv_slot + 1) * layer_stride
                    {
                        bail!(
                            "KvCache terlalu kecil: butuh {} layer full-attn, tersedia {}",
                            kv_slot + 1,
                            kv.k.len() / layer_stride
                        );
                    }
                    let k_base = &mut kv.k[kv_slot * layer_stride..(kv_slot + 1) * layer_stride];
                    let v_base = &mut kv.v[kv_slot * layer_stride..(kv_slot + 1) * layer_stride];
                    for t in 0..m {
                        let pos = start + t;
                        for head in 0..cfg.n_kv_heads {
                            let dst = (head * kv.kv_cap + pos) * hd;
                            let src = (t * cfg.n_kv_heads + head) * hd;
                            k_base[dst..dst + hd].copy_from_slice(&k_baru[src..src + hd]);
                            v_base[dst..dst + hd].copy_from_slice(&v_baru[src..src + hd]);
                        }
                    }
                    kv.filled = kv.filled.max(start + m);
                    cpu::attention_causal(
                        &q,
                        k_base,
                        v_base,
                        &mut attn,
                        m,
                        start,
                        cfg.n_heads,
                        cfg.n_kv_heads,
                        hd,
                        kv.kv_cap,
                        skala,
                    );
                    if gate_tergabung {
                        for i in 0..m * q_dim {
                            attn[i] *= sigmoid_f32(gate_q[i]);
                        }
                    }
                    cpu::linear(
                        &attn,
                        m,
                        q_dim,
                        &wo.data,
                        bo.as_deref(),
                        h,
                        &mut proj,
                    );
                    if hc_cfg.is_some() {
                        hc_combine_cpu(&mut xhc, &proj, &inj_attn, m, cfg);
                    } else {
                        cpu::add_assign(&mut x, &proj);
                    }
                    kv_slot += 1;
                }
                JenisAtensi::Recurrent(sw) => {
                    if !punya_ssm {
                        bail!("layer {il}: bobot recurrent tanpa konfigurasi SSM");
                    }
                    let SsmCache { rec, conv, .. } = ssm;
                    let proj_rec = self.blok_recurrent(
                        sw,
                        cfg,
                        rec_ord,
                        slot,
                        &buf_norm,
                        m,
                        &mut rec[rec_ord],
                        &mut conv[rec_ord],
                    )?;
                    if hc_cfg.is_some() {
                        hc_combine_cpu(&mut xhc, &proj_rec, &inj_attn, m, cfg);
                    } else {
                        cpu::add_assign(&mut x, &proj_rec);
                    }
                    rec_ord += 1;
                }
            }

            // ---- feed-forward ----
            if let Some(mix) = &lapis.hc {
                hc_mix_cpu(&mix[1], &xhc, m, cfg, &mut buf_norm, &mut inj_ffn);
            } else {
                cpu::rmsnorm_rows(&x, &lapis.ffn_norm, cfg.rms_eps, m, h, &mut buf_norm);
            }
            match &lapis.ffn {
                FfnLapis::Dense {
                    w_gate,
                    w_up,
                    w_down,
                } => {
                    let n_ff = w_gate.n_out;
                    let mut gate = vec![0f32; m * n_ff];
                    let mut up = vec![0f32; m * n_ff];
                    let mut ffn_out = vec![0f32; m * h];
                    cpu::linear(&buf_norm, m, h, &w_gate.data, None, n_ff, &mut gate);
                    cpu::linear(&buf_norm, m, h, &w_up.data, None, n_ff, &mut up);
                    let mut aktif = vec![0f32; m * n_ff];
                    cpu::silu_mul(&gate, &up, &mut aktif);
                    cpu::linear(&aktif, m, n_ff, &w_down.data, None, h, &mut ffn_out);
                    if hc_cfg.is_some() {
                        hc_combine_cpu(&mut xhc, &ffn_out, &inj_ffn, m, cfg);
                    } else {
                        cpu::add_assign(&mut x, &ffn_out);
                    }
                }
                FfnLapis::Moe {
                    router,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shared,
                } => {
                    let out = self.ffn_moe(&buf_norm, m, router, gate_exps, up_exps, down_exps, shared)?;
                    if hc_cfg.is_some() {
                        hc_combine_cpu(&mut xhc, &out, &inj_ffn, m, cfg);
                    } else {
                        cpu::add_assign(&mut x, &out);
                    }
                }
            }
        }

        if hc_cfg.is_some() {
            // Hidden HC didefinisikan sebagai keluaran mixer kepala per token
            // (logits di forward_sesi memakai ini apa adanya). Untuk
            // `sampai_layer` parsial, mixer kepala tetap diterapkan pada
            // stream sejauh itu - cukup untuk paritas logits penuh.
            let head = self.hc_head_mixer()?;
            let mut mixed = vec![0f32; m * h];
            let mut inj_dummy = vec![0f32; m * hc_cfg.unwrap().count];
            hc_mix_cpu(&head, &xhc, m, cfg, &mut mixed, &mut inj_dummy);
            return Ok(mixed);
        }
        Ok(x)
    }

    /// Blok recurrent DeltaNet (Gated DeltaNet) untuk `m` token sekaligus,
    /// memperbarui state `rec_state` dan `conv_state` milik sesi `slot`.
    #[allow(clippy::too_many_arguments)]
    fn blok_recurrent(
        &self,
        sw: &SsmBobot,
        cfg: &MoeConfig,
        rec_ord: usize,
        slot: usize,
        z_in: &[f32],
        m: usize,
        rec_state: &mut [f32],
        conv_state: &mut [f32],
    ) -> Result<Vec<f32>> {
        let ssm = cfg
            .ssm
            .ok_or_else(|| anyhow::anyhow!("blok recurrent dipanggil tanpa konfigurasi SSM"))?;
        let h = cfg.n_embd;
        let inner = ssm.inner_size;
        let conv_ch = ssm.conv_channels();
        let key_dim = ssm.key_dim();
        let n_k_heads = ssm.n_k_heads();
        let n_v_heads = ssm.n_v_heads();
        let s_dim = ssm.state_size;
        let kk = ssm.conv_kernel;
        let kprev = kk.saturating_sub(1);
        let eps_l2 = cfg.rms_eps;
        let eps_rms = cfg.rms_eps;

        if rec_state.len() < (slot + 1) * n_v_heads * s_dim * s_dim {
            bail!("state recurrent layer {rec_ord} slot {slot} terlalu kecil");
        }
        if conv_state.len() < (slot + 1) * conv_ch * kprev {
            bail!("state conv layer {rec_ord} slot {slot} terlalu kecil");
        }

        // 1) Proyeksi linear dari input ternormalisasi.
        let mut qkv = vec![0f32; m * conv_ch];
        cpu::linear(z_in, m, h, &sw.attn_qkv.data, None, conv_ch, &mut qkv);
        let mut z_gate = vec![0f32; m * inner];
        cpu::linear(z_in, m, h, &sw.attn_gate.data, None, inner, &mut z_gate);
        let mut beta = vec![0f32; m * n_v_heads];
        cpu::linear(z_in, m, h, &sw.beta.data, None, n_v_heads, &mut beta);
        for v in beta.iter_mut() {
            *v = sigmoid_f32(*v);
        }
        let mut alpha = vec![0f32; m * n_v_heads];
        cpu::linear(z_in, m, h, &sw.alpha.data, None, n_v_heads, &mut alpha);
        let mut gate_g = vec![0f32; m * n_v_heads];
        for t in 0..m {
            for vh in 0..n_v_heads {
                let a = alpha[t * n_v_heads + vh] + sw.dt_bias[vh];
                gate_g[t * n_v_heads + vh] = softplus_f32(a) * sw.a[vh];
            }
        }

        // 2) Konvolusi kausal per kanal memakai state 3 baris sebelumnya.
        let mut conv_out = vec![0f32; m * conv_ch];
        for t in 0..m {
            let in_row = &qkv[t * conv_ch..(t + 1) * conv_ch];
            let out_row = &mut conv_out[t * conv_ch..(t + 1) * conv_ch];
            for c in 0..conv_ch {
                let lag_off = (slot * conv_ch + c) * kprev;
                let wbase = c * kk;
                let mut acc = 0f32;
                if kprev > 0 {
                    let st = &mut conv_state[lag_off..lag_off + kprev];
                    for i in 0..kprev {
                        acc += st[i] * sw.conv1d[wbase + i];
                    }
                    acc += in_row[c] * sw.conv1d[wbase + kk - 1];
                    for i in 0..kprev - 1 {
                        st[i] = st[i + 1];
                    }
                    st[kprev - 1] = in_row[c];
                } else {
                    acc = in_row[c] * sw.conv1d[wbase];
                }
                out_row[c] = silu_f32(acc);
            }
        }

        // 3) L2-normalisasi Q/K per kepala (tanpa bobot).
        let eps2 = eps_l2;
        for t in 0..m {
            let row = &mut conv_out[t * conv_ch..(t + 1) * conv_ch];
            for kh in 0..n_k_heads {
                let qs = &mut row[kh * s_dim..(kh + 1) * s_dim];
                let mut sq = 0f32;
                for v in qs.iter() {
                    sq += *v * *v;
                }
                let inv = 1.0 / (sq + eps2).sqrt();
                for v in qs.iter_mut() {
                    *v *= inv;
                }
                let ks = &mut row[key_dim + kh * s_dim..key_dim + (kh + 1) * s_dim];
                let mut sk = 0f32;
                for v in ks.iter() {
                    sk += *v * *v;
                }
                let inv = 1.0 / (sk + eps2).sqrt();
                for v in ks.iter_mut() {
                    *v *= inv;
                }
            }
        }

        // 4) Gated DeltaNet per token per value-head (state tersimpan transpos:
        //    baris j = S[i][j] untuk i=key-dim, j=value-dim).
        let mut attn_out = vec![0f32; m * inner];
        let state_base = slot * n_v_heads * s_dim * s_dim;
        let mut delta = vec![0f32; s_dim];
        let state_scale = 1.0 / (s_dim as f32).sqrt();
        for t in 0..m {
            let row = &conv_out[t * conv_ch..(t + 1) * conv_ch];
            let q_row = &row[..key_dim];
            let k_row = &row[key_dim..2 * key_dim];
            let v_row = &row[2 * key_dim..2 * key_dim + inner];
            for vh in 0..n_v_heads {
                let kh = vh % n_k_heads;
                let qd = &q_row[kh * s_dim..(kh + 1) * s_dim];
                let kd = &k_row[kh * s_dim..(kh + 1) * s_dim];
                let vd = &v_row[vh * s_dim..(vh + 1) * s_dim];
                let off = state_base + vh * s_dim * s_dim;
                let st = &mut rec_state[off..off + s_dim * s_dim];

                let decay = gate_g[t * n_v_heads + vh].exp();
                for x in st.iter_mut() {
                    *x *= decay;
                }
                let b = beta[t * n_v_heads + vh];
                for j in 0..s_dim {
                    let srow = &st[j * s_dim..(j + 1) * s_dim];
                    let mut dot = 0f32;
                    for i in 0..s_dim {
                        dot += srow[i] * kd[i];
                    }
                    delta[j] = (vd[j] - dot) * b;
                }
                for j in 0..s_dim {
                    let srow = &mut st[j * s_dim..(j + 1) * s_dim];
                    let dj = delta[j];
                    for i in 0..s_dim {
                        srow[i] += dj * kd[i];
                    }
                }
                let out_row = &mut attn_out[t * inner + vh * s_dim..t * inner + (vh + 1) * s_dim];
                for j in 0..s_dim {
                    let srow = &st[j * s_dim..(j + 1) * s_dim];
                    let mut dot = 0f32;
                    for i in 0..s_dim {
                        dot += srow[i] * qd[i];
                    }
                    out_row[j] = dot * state_scale;
                }
            }
        }

        // 5) RMSNorm per v-head + gerbang SiLU dari z, lalu proyeksi keluaran.
        let mut tmp = vec![0f32; s_dim];
        for t in 0..m {
            for vh in 0..n_v_heads {
                let off = t * inner + vh * s_dim;
                cpu::rmsnorm_row(
                    &attn_out[off..off + s_dim],
                    &sw.norm,
                    eps_rms,
                    &mut tmp,
                );
                for d in 0..s_dim {
                    let zg = z_gate[off + d];
                    attn_out[off + d] = tmp[d] * if cfg.ssm_gate_sigmoid { sigmoid_f32(zg) } else { silu_f32(zg) };
                }
            }
        }
        let mut proj = vec![0f32; m * h];
        cpu::linear(&attn_out, m, inner, &sw.out.data, None, h, &mut proj);
        Ok(proj)
    }

    /// Blok MoE untuk `m` token: router → top-k → FFN terpilih → shared expert.
    fn ffn_moe(
        &self,
        z: &[f32],
        m: usize,
        router: &DenseTensor,
        gate_exps: &ExpertTensor,
        up_exps: &ExpertTensor,
        down_exps: &ExpertTensor,
        shared: &Option<SharedExpert>,
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let h = cfg.n_embd;
        let n_ff = cfg.n_ff_expert;
        let mut out = vec![0f32; m * h];

        let mut logits_router = vec![0f32; m * cfg.n_expert];
        cpu::linear(z, m, h, &router.data, None, cfg.n_expert, &mut logits_router);

        // Cache expert terpilih per panggilan (prefill sering memilih expert sama).
        let mut cache: HashMap<usize, (Vec<f32>, Vec<f32>, Vec<f32>)> = HashMap::new();
        let normalize = cfg.gating != GatingFunc::SoftmaxWeight;
        let mut gate = vec![0f32; n_ff];
        let mut up = vec![0f32; n_ff];
        let mut ffn = vec![0f32; n_ff];
        let mut y = vec![0f32; h];

        for t in 0..m {
            let baris = &z[t * h..(t + 1) * h];
            let pilihan: RouterPilihan = router_topk(
                &logits_router[t * cfg.n_expert..(t + 1) * cfg.n_expert],
                cfg.n_expert_used,
                cfg.gating,
                normalize,
            );
            for (e, w) in pilihan.idx.iter().zip(pilihan.bobot.iter()) {
                if !cache.contains_key(e) {
                    let mut g = vec![0f32; n_ff * h];
                    let mut u = vec![0f32; n_ff * h];
                    let mut d = vec![0f32; h * n_ff];
                    gate_exps.expert_into(*e, &mut g)?;
                    up_exps.expert_into(*e, &mut u)?;
                    down_exps.expert_into(*e, &mut d)?;
                    cache.insert(*e, (g, u, d));
                }
                let (g, u, d) = &cache[e];
                cpu::linear(baris, 1, h, g, None, n_ff, &mut gate);
                cpu::linear(baris, 1, h, u, None, n_ff, &mut up);
                cpu::silu_mul(&gate, &up, &mut ffn);
                let bobot = *w * cfg.expert_weights_scale;
                for j in 0..h {
                    y[j] = 0.0;
                }
                cpu::linear(&ffn, 1, n_ff, d, None, h, &mut y);
                for j in 0..h {
                    out[t * h + j] += bobot * y[j];
                }
            }
        }

        // Shared expert dihitung untuk semua token sekaligus.
        if let Some(s) = shared {
            let n_shexp = s.gate.n_out;
            let mut g = vec![0f32; m * n_shexp];
            let mut u = vec![0f32; m * n_shexp];
            cpu::linear(z, m, h, &s.gate.data, None, n_shexp, &mut g);
            cpu::linear(z, m, h, &s.up.data, None, n_shexp, &mut u);
            let mut gated = vec![0f32; m * n_shexp];
            cpu::silu_mul(&g, &u, &mut gated);
            let mut shexp_out = vec![0f32; m * h];
            cpu::linear(&gated, m, n_shexp, &s.down.data, None, h, &mut shexp_out);
            if let Some(gate_inp) = &s.gate_inp {
                for t in 0..m {
                    let baris = &z[t * h..(t + 1) * h];
                    let mut akumulasi = 0f32;
                    for j in 0..h {
                        akumulasi += baris[j] * gate_inp[j];
                    }
                    let bobot = 1.0 / (1.0 + (-akumulasi).exp());
                    for j in 0..h {
                        out[t * h + j] += bobot * shexp_out[t * h + j];
                    }
                }
            } else {
                for i in 0..m * h {
                    out[i] += shexp_out[i];
                }
            }
        }

        Ok(out)
    }

    // ---------- helper pemuatan tensor ----------

    fn muat_layer(&self, idx: usize) -> Result<MoeLayer> {
        let cfg = &self.cfg;
        let h = cfg.n_embd;
        let prefix = format!("blk.{idx}.");

        let (attn_norm, ffn_norm) = if cfg.hc.is_some() {
            // qwen4exp: norm digantikan mixer hyper-connection (di bawah).
            (Vec::new(), Vec::new())
        } else {
            let an = self.vektor(&format!("{prefix}attn_norm.weight"), h)?;
            // Qwen3.5-MoE menamai norm pasca-atensi `post_attention_norm`.
            let fnn = if self.set.tensor(&format!("{prefix}ffn_norm.weight")).is_some() {
                self.vektor(&format!("{prefix}ffn_norm.weight"), h)?
            } else {
                self.vektor(&format!("{prefix}post_attention_norm.weight"), h)?
            };
            (an, fnn)
        };
        let hc_mixers: Option<[HcMixCpu; 2]> = match cfg.hc {
            Some(hc) => Some([
                self.muat_hc_mix(&hc, &format!("{prefix}hc_attn_norm.weight"), &format!("{prefix}hc_attn_down_inject.weight"), &format!("{prefix}hc_attn_up.weight"), true)?,
                self.muat_hc_mix(&hc, &format!("{prefix}hc_ffn_norm.weight"), &format!("{prefix}hc_ffn_down_inject.weight"), &format!("{prefix}hc_ffn_up.weight"), true)?,
            ]),
            None => None,
        };
        let ple_layer: Option<PleLayerCpu> = match &cfg.ple {
            Some(pc) if pc.layer == idx => Some(self.muat_ple(idx, pc, cfg.hc.unwrap())?),
            _ => None,
        };

        let atensi = if cfg.is_recurrent(idx) {
            JenisAtensi::Recurrent(self.muat_ssm(idx)?)
        } else {
            let wq = self.tensor(&format!("{prefix}attn_q.weight"))?;
            let harap_q = if cfg.attn_q_gate() {
                2 * cfg.q_dim()
            } else {
                cfg.q_dim()
            };
            if wq.n_out != harap_q {
                bail!(
                    "layer {idx}: attn_q berkeluaran {} (harapan {harap_q})",
                    wq.n_out
                );
            }
            let wk = self.tensor(&format!("{prefix}attn_k.weight"))?;
            let wv = self.tensor(&format!("{prefix}attn_v.weight"))?;
            let wo = self.tensor(&format!("{prefix}attn_output.weight"))?;
            JenisAtensi::Penuh {
                wq,
                bq: self.vektor_opsional(&format!("{prefix}attn_q.bias")),
                wk,
                bk: self.vektor_opsional(&format!("{prefix}attn_k.bias")),
                wv,
                bv: self.vektor_opsional(&format!("{prefix}attn_v.bias")),
                wo,
                bo: self.vektor_opsional(&format!("{prefix}attn_output.bias")),
                q_norm: self.vektor_opsional(&format!("{prefix}attn_q_norm.weight")),
                k_norm: self.vektor_opsional(&format!("{prefix}attn_k_norm.weight")),
            }
        };

        let ffn = if let Some(desk) = self.ada_moe(idx) {
            if desk.router.is_empty() || desk.gate.is_empty() || desk.up.is_empty() || desk.down.is_empty() {
                bail!(
                    "layer {idx}: tensor MoE tidak lengkap (router {:?}, gate {:?}, up {:?}, down {:?})",
                    desk.router,
                    desk.gate,
                    desk.up,
                    desk.down
                );
            }
            let router = self.tensor(&format!("{prefix}ffn_gate_inp.weight"))?;
            if router.n_out != cfg.n_expert {
                bail!(
                    "layer {idx}: router berkeluaran {} , metadata expert_count {}",
                    router.n_out,
                    cfg.n_expert
                );
            }
            let gate_exps = self.exps(&format!("{prefix}ffn_gate_exps.weight"), cfg.n_expert)?;
            let up_exps = self.exps(&format!("{prefix}ffn_up_exps.weight"), cfg.n_expert)?;
            let down_exps = self.exps(&format!("{prefix}ffn_down_exps.weight"), cfg.n_expert)?;
            if gate_exps.n_out != cfg.n_ff_expert || gate_exps.k != h {
                bail!(
                    "layer {idx}: ffn_gate_exps berbentuk [{}, {}, {}], harapan [{h}, {}, {}]",
                    gate_exps.k,
                    gate_exps.n_out,
                    gate_exps.n_expert,
                    cfg.n_ff_expert,
                    cfg.n_expert
                );
            }
            let shared = if desk.shared.is_some() {
                Some(self.muat_shared(idx)?)
            } else {
                None
            };
            FfnLapis::Moe {
                router,
                gate_exps,
                up_exps,
                down_exps,
                shared,
            }
        } else {
            FfnLapis::Dense {
                w_gate: self.tensor(&format!("{prefix}ffn_gate.weight"))?,
                w_up: self.tensor(&format!("{prefix}ffn_up.weight"))?,
                w_down: self.tensor(&format!("{prefix}ffn_down.weight"))?,
            }
        };

        Ok(MoeLayer {
            idx,
            attn_norm,
            atensi,
            ffn_norm,
            ffn,
            hc: hc_mixers,
            ple: ple_layer,
        })
    }

    /// Muat satu mixer hyper-connection (bobot didequant f32 penuh).
    fn muat_hc_mix(&self, hc: &HcConfig, norm_name: &str, down_name: &str, up_name: &str, inject: bool) -> Result<HcMixCpu> {
        let h = self.cfg.n_embd;
        let wide = hc.wide(h);
        let norm = self.vektor(norm_name, wide)?;
        let down = self.tensor(down_name)?;
        let up = self.tensor(up_name)?;
        let want_rows = hc.low_rank + if inject { hc.count } else { 0 };
        if down.k != wide || down.n_out != want_rows || up.k != hc.low_rank || up.n_out != wide {
            bail!("{down_name}/{up_name}: bentuk {}/{} + {}/{}, harapan down {wide}x{want_rows}, up {}x{wide}",
                down.k, down.n_out, up.k, up.n_out, hc.low_rank);
        }
        Ok(HcMixCpu { norm, down, up, inject })
    }

    /// Mixer kepala (pengganti output_norm pada model HC), ter-cache.
    fn hc_head_mixer(&self) -> Result<Rc<HcMixCpu>> {
        if let Some(c) = self.hc_head.borrow().as_ref() {
            return Ok(Rc::clone(c));
        }
        let hc = self.cfg.hc.ok_or_else(|| anyhow::anyhow!("model tanpa hyper-connection"))?;
        let mix = self.muat_hc_mix(&hc, "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", false)?;
        let rc = Rc::new(mix);
        *self.hc_head.borrow_mut() = Some(Rc::clone(&rc));
        Ok(rc)
    }

    /// Muat bobot PLE satu layer (qwen4exp).
    fn muat_ple(&self, idx: usize, pc: &PleConfig, hc: HcConfig) -> Result<PleLayerCpu> {
        let h = self.cfg.n_embd;
        let wide = hc.wide(h);
        let emb_w = pc.heads() * pc.head_dim;
        let prefix = format!("blk.{idx}.");
        let key = self.tensor(&format!("{prefix}ple_key.weight"))?;
        let value = self.tensor(&format!("{prefix}ple_value.weight"))?;
        if key.k != emb_w || key.n_out != wide || value.k != emb_w || value.n_out != h {
            bail!("layer {idx}: bentuk PLE key {}/{} value {}/{} != {emb_w}/{wide}, {emb_w}/{h}",
                key.k, key.n_out, value.k, value.n_out);
        }
        let conv = self.tensor(&format!("{prefix}ple_conv1d.weight"))?.data;
        if conv.len() != wide * pc.kernel {
            bail!("layer {idx}: ple_conv1d {} elemen != {}", conv.len(), wide * pc.kernel);
        }
        Ok(PleLayerCpu {
            key,
            value,
            norm_key: self.vektor(&format!("{prefix}ple_norm_key.weight"), wide)?,
            norm_query: self.vektor(&format!("{prefix}ple_norm_query.weight"), wide)?,
            norm_conv: self.vektor(&format!("{prefix}ple_norm_conv.weight"), wide)?,
            conv,
        })
    }

    /// Terapkan PLE ke stream `xhc` untuk batch `tokens` (formula ghost
    /// `PleLayer::apply` termasuk konvolusi dilated + update state).
    fn ple_apply(&self, pw: &PleLayerCpu, pc: &PleConfig, xhc: &mut [f32], tokens: &[u32],
                 state: &mut PleStateCpu) -> Result<()> {
        let cfg = &self.cfg;
        let h = cfg.n_embd;
        let hc = cfg.hc.ok_or_else(|| anyhow::anyhow!("PLE tanpa hyper-connection"))?;
        let wide = hc.wide(h);
        let n = tokens.len();
        let heads = pc.heads();
        let width = heads * pc.head_dim;
        let hist = pc.hist();
        let prev_n = pc.ngram - 1;
        let table = self.ple_table.as_ref().ok_or_else(|| anyhow::anyhow!("PLE tanpa tabel"))?;
        let before = |b: usize, back: usize, prev: &[u32]| -> Option<u32> {
            if back <= b {
                Some(tokens[b - back])
            } else {
                let i = prev_n - (back - b);
                let v = prev[i];
                if v > 0 { Some(v - 1) } else { None }
            }
        };
        let mut emb = vec![0f32; n * width];
        {
            use std::os::unix::fs::FileExt;
            let mut raw = vec![0u8; table.row_bytes];
            for b in 0..n {
                let mut c = vec![tokens[b] as u64; pc.ngram];
                let mut cut = false;
                for slot in 1..pc.ngram {
                    let t = if cut { None } else { before(b, slot, &state.prev_plus1) };
                    cut = cut || t.is_none_or(|t| t == pc.eos);
                    c[slot] = if cut { pc.eos as u64 } else { t.unwrap() as u64 };
                }
                for order in 2..=pc.ngram {
                    let mut mixed = c[0].wrapping_mul(pc.mult[0]);
                    for j in 1..order { mixed ^= c[j].wrapping_mul(pc.mult[j]); }
                    for gi in 0..pc.per_gram {
                        let head = (order - 2) * pc.per_gram + gi;
                        let row = (mixed % pc.vocab[head] + pc.offsets[head]) as usize;
                        table.file.read_exact_at(&mut raw, table.base + (row * table.row_bytes) as u64)
                            .with_context(|| format!("baca baris PLE {row}"))?;
                        pascal_quant::dequant_to_f32(GgmlType::Q8_0, &raw, pc.head_dim,
                            &mut emb[b * width + head * pc.head_dim..b * width + (head + 1) * pc.head_dim])
                            .map_err(|e| anyhow::anyhow!("dequant baris PLE {row}: {e}"))?;
                    }
                }
            }
        }
        let mut key = vec![0f32; n * wide];
        let mut value = vec![0f32; n * h];
        cpu::linear(&emb, n, width, &pw.key.data, None, wide, &mut key);
        cpu::linear(&emb, n, width, &pw.value.data, None, h, &mut value);
        let eps = cfg.rms_eps;
        let rmsn = |x: &[f32], w: &[f32], out: &mut [f32]| {
            let ms: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let sc = 1.0 / (ms + eps).sqrt();
            for i in 0..x.len() { out[i] = x[i] * sc * w[i]; }
        };
        let mut gated = vec![0f32; n * wide];
        let mut normed = vec![0f32; n * wide];
        let mut gates = vec![0f32; n * hc.count];
        let (mut kn, mut q) = (vec![0f32; h], vec![0f32; h]);
        for b in 0..n {
            for st in 0..hc.count {
                let at = (b * hc.count + st) * h;
                let w = st * h..(st + 1) * h;
                rmsn(&key[b * wide + st * h..b * wide + (st + 1) * h], &pw.norm_key[w.clone()], &mut kn);
                rmsn(&xhc[at..at + h], &pw.norm_query[w.clone()], &mut q);
                let v: f32 = kn.iter().zip(&q).map(|(a, bb)| a * bb).sum::<f32>() / (h as f32).sqrt();
                let mag = v.abs().max(1e-6).sqrt();
                gates[b * hc.count + st] = sigmoid_f32(v.signum() * mag);
                for d in 0..h { gated[b * wide + st * h + d] = value[b * h + d] * gates[b * hc.count + st]; }
                let mut tmp = vec![0f32; h];
                rmsn(&gated[b * wide + st * h..b * wide + (st + 1) * h], &pw.norm_conv[w], &mut tmp);
                normed[b * wide + st * h..b * wide + (st + 1) * h].copy_from_slice(&tmp);
            }
        }
        let old_hist = state.conv_hist.clone();
        let at_time = |t: isize, c: usize| -> f32 {
            if t >= 0 {
                normed[t as usize * wide + c]
            } else {
                let i = hist as isize + t;
                if i >= 0 { old_hist[i as usize * wide + c] } else { 0.0 }
            }
        };
        for b in 0..n {
            for c in 0..wide {
                let mut acc = 0f32;
                for tap in 0..pc.kernel {
                    let back = ((pc.kernel - 1 - tap) * pc.ngram) as isize;
                    acc += pw.conv[c * pc.kernel + tap] * at_time(b as isize - back, c);
                }
                let conv_out = acc * sigmoid_f32(acc);
                xhc[b * wide + c] += gated[b * wide + c] + conv_out;
            }
        }
        let mut new_hist = vec![0f32; hist * wide];
        for i in 0..hist {
            let t = n as isize - hist as isize + i as isize;
            for c in 0..wide { new_hist[i * wide + c] = at_time(t, c); }
        }
        state.conv_hist = new_hist;
        let mut new_prev = vec![0u32; prev_n];
        for i in 0..prev_n {
            let back = prev_n - i;
            new_prev[i] = if back <= n { tokens[n - back] + 1 } else { state.prev_plus1[i + n] };
        }
        state.prev_plus1 = new_prev;
        Ok(())
    }

    /// Muat bobot blok recurrent DeltaNet satu layer.
    fn muat_ssm(&self, idx: usize) -> Result<SsmBobot> {
        let cfg = &self.cfg;
        let h = cfg.n_embd;
        let ssm = cfg
            .ssm
            .ok_or_else(|| anyhow::anyhow!("layer {idx} recurrent tetapi metadata SSM tidak ada"))?;
        let prefix = format!("blk.{idx}.");
        let conv_ch = ssm.conv_channels();
        let nv = ssm.n_v_heads();
        let inner = ssm.inner_size;

        // qwen4exp memfusikan [attn_qkv | attn_gate] dan [beta | alpha];
        // pecah barisnya setelah dequant penuh (transien, satu layer).
        let split2 = |full: DenseTensor, rows: usize| -> (DenseTensor, DenseTensor) {
            let (head, tail) = full.data.split_at(rows * full.k);
            (
                DenseTensor { name: full.name.clone(), k: full.k, n_out: rows, data: head.to_vec() },
                DenseTensor { name: full.name, k: full.k, n_out: full.n_out - rows, data: tail.to_vec() },
            )
        };
        let (attn_qkv, attn_gate) = if self.set.tensor(&format!("{prefix}attn_qkv_gate.weight")).is_some() {
            let full = self.tensor(&format!("{prefix}attn_qkv_gate.weight"))?;
            if full.n_out != conv_ch + inner {
                bail!("layer {idx}: attn_qkv_gate berkeluaran {}, harapan {}", full.n_out, conv_ch + inner);
            }
            split2(full, conv_ch)
        } else {
            (self.tensor(&format!("{prefix}attn_qkv.weight"))?,
             self.tensor(&format!("{prefix}attn_gate.weight"))?)
        };
        if attn_qkv.k != h || attn_qkv.n_out != conv_ch {
            bail!(
                "layer {idx}: attn_qkv berbentuk [{}×{}], harapan [{h}×{conv_ch}]",
                attn_qkv.k,
                attn_qkv.n_out
            );
        }
        if attn_gate.k != h || attn_gate.n_out != inner {
            bail!(
                "layer {idx}: attn_gate berbentuk [{}×{}], harapan [{h}×{inner}]",
                attn_gate.k,
                attn_gate.n_out
            );
        }
        let (beta, alpha) = if self.set.tensor(&format!("{prefix}ssm_beta_alpha.weight")).is_some() {
            let full = self.tensor(&format!("{prefix}ssm_beta_alpha.weight"))?;
            if full.n_out != 2 * nv {
                bail!("layer {idx}: ssm_beta_alpha berkeluaran {}, harapan {}", full.n_out, 2 * nv);
            }
            split2(full, nv)
        } else {
            (self.tensor(&format!("{prefix}ssm_beta.weight"))?,
             self.tensor(&format!("{prefix}ssm_alpha.weight"))?)
        };
        if beta.k != h || beta.n_out != nv {
            bail!(
                "layer {idx}: ssm_beta berbentuk [{}×{}], harapan [{h}×{nv}]",
                beta.k,
                beta.n_out
            );
        }
        if alpha.k != h || alpha.n_out != nv {
            bail!(
                "layer {idx}: ssm_alpha berbentuk [{}×{}], harapan [{h}×{nv}]",
                alpha.k,
                alpha.n_out
            );
        }
        {
            let t = self.tinfo(&format!("{prefix}ssm_conv1d.weight"))?;
            if t.info.dims.len() != 2
                || t.info.dims[0] as usize != ssm.conv_kernel
                || t.info.dims[1] as usize != conv_ch
            {
                bail!(
                    "layer {idx}: ssm_conv1d berbentuk {:?}, harapan [{}, {conv_ch}]",
                    t.info.dims,
                    ssm.conv_kernel
                );
            }
        }
        let conv1d = self.vektor(
            &format!("{prefix}ssm_conv1d.weight"),
            conv_ch * ssm.conv_kernel,
        )?;
        let dt_bias = self.vektor(&format!("{prefix}ssm_dt.bias"), nv)?;
        let a = self.vektor(&format!("{prefix}ssm_a"), nv)?;
        let norm = self.vektor(&format!("{prefix}ssm_norm.weight"), ssm.head_v_dim())?;
        let out = self.tensor(&format!("{prefix}ssm_out.weight"))?;
        if out.k != inner || out.n_out != h {
            bail!(
                "layer {idx}: ssm_out berbentuk [{}×{}], harapan [{inner}×{h}]",
                out.k,
                out.n_out
            );
        }
        Ok(SsmBobot {
            attn_qkv,
            attn_gate,
            beta,
            alpha,
            conv1d,
            dt_bias,
            a,
            norm,
            out,
        })
    }

    fn muat_shared(&self, idx: usize) -> Result<SharedExpert> {
        let prefix = format!("blk.{idx}.");
        Ok(SharedExpert {
            gate: self.tensor(&format!("{prefix}ffn_gate_shexp.weight"))?,
            up: self.tensor(&format!("{prefix}ffn_up_shexp.weight"))?,
            down: self.tensor(&format!("{prefix}ffn_down_shexp.weight"))?,
            gate_inp: self.vektor_opsional(&format!("{prefix}ffn_gate_inp_shexp.weight")),
        })
    }

    /// True bila layer ini punya tensor MoE.
    fn ada_moe(&self, idx: usize) -> Option<DeskripsiExps> {
        let d = deskripsi_moe(&self.set, idx);
        if d.router.is_empty() && d.gate.is_empty() {
            None
        } else {
            Some(d)
        }
    }

    fn cek_dtype(&self, nama: &str, dtype: GgmlType) -> Result<()> {
        if !pascal_quant::didukung(dtype) {
            bail!(
                "dtype {dtype:?} pada tensor '{nama}' belum didukung pascal-quant"
            );
        }
        Ok(())
    }

    fn tinfo(&self, nama: &str) -> Result<&TensorRef> {
        self.set
            .tensor(nama)
            .ok_or_else(|| anyhow::anyhow!("tensor '{nama}' tidak ada di GGUF"))
    }

    /// Baca tensor 2D menjadi matriks baris `[n_out][k]` (f32).
    fn tensor(&self, nama: &str) -> Result<DenseTensor> {
        let t = self.tinfo(nama)?;
        if t.info.dims.len() != 2 {
            bail!(
                "tensor '{nama}' berdimensi {} (harapan 2)",
                t.info.dims.len()
            );
        }
        self.cek_dtype(nama, t.info.dtype)?;
        let k = t.info.dims[0] as usize;
        let n_out = t.info.dims[1] as usize;
        let n = k * n_out;
        let raw = self.set.read_tensor(t)?;
        let mut data = vec![0f32; n];
        pascal_quant::dequant_to_f32(t.info.dtype, &raw, n, &mut data)
            .map_err(|e| anyhow::anyhow!("dequant tensor '{nama}' gagal: {e}"))?;
        Ok(DenseTensor {
            name: nama.to_string(),
            k,
            n_out,
            data,
        })
    }

    /// Baca tensor expert 3D menjadi `ExpertTensor` mentah (belum didequant).
    fn exps(&self, nama: &str, n_expert: usize) -> Result<ExpertTensor> {
        let t = self.tinfo(nama)?;
        if t.info.dims.len() != 3 {
            bail!(
                "tensor expert '{nama}' berdimensi {} (harapan 3: k × n_out × n_expert)",
                t.info.dims.len()
            );
        }
        self.cek_dtype(nama, t.info.dtype)?;
        let k = t.info.dims[0] as usize;
        let n_out = t.info.dims[1] as usize;
        let ne = t.info.dims[2] as usize;
        if ne != n_expert {
            bail!(
                "tensor '{nama}' punya {ne} expert, metadata expert_count {n_expert}"
            );
        }
        let nbytes = t.info.nbytes() as usize;
        let total = n_out * ne;
        if total == 0 || nbytes % total != 0 {
            bail!(
                "ukuran tensor '{nama}' ({nbytes}) tidak habis dibagi {total} baris"
            );
        }
        let (berkas, base) = self.set.tensor_file(t)?;
        Ok(ExpertTensor {
            nama: nama.to_string(),
            dtype: t.info.dtype,
            k,
            n_out,
            n_expert: ne,
            row_bytes: nbytes / total,
            data: Vec::new(),
            berkas: Some((Arc::new(berkas), base)),
        })
    }

    fn vektor(&self, nama: &str, harapan: usize) -> Result<Vec<f32>> {
        let t = self.tinfo(nama)?;
        self.cek_dtype(nama, t.info.dtype)?;
        let n: usize = t.info.dims.iter().map(|d| *d as usize).product();
        if n != harapan {
            bail!("tensor '{nama}' punya {n} elemen, harapan {harapan}");
        }
        let raw = self.set.read_tensor(t)?;
        let mut data = vec![0f32; n];
        pascal_quant::dequant_to_f32(t.info.dtype, &raw, n, &mut data)
            .map_err(|e| anyhow::anyhow!("dequant tensor '{nama}' gagal: {e}"))?;
        Ok(data)
    }

    fn vektor_opsional(&self, nama: &str) -> Option<Vec<f32>> {
        if self.set.tensor(nama).is_none() {
            return None;
        }
        let n: usize = {
            let t = self.tinfo(nama).ok()?;
            t.info.dims.iter().map(|d| *d as usize).product()
        };
        self.vektor(nama, n).ok()
    }

    fn tabel_embed(&self) -> Result<()> {
        if self.embed.borrow().is_some() {
            return Ok(());
        }
        let nama = "token_embd.weight";
        let t = self.tinfo(nama)?;
        self.cek_dtype(nama, t.info.dtype)?;
        let k = t.info.dims[0] as usize;
        let n_vocab = t.info.dims[1] as usize;
        let raw = self.set.read_tensor(t)?;
        let row_bytes = raw.len() / n_vocab;
        *self.embed.borrow_mut() = Some(TabelEmbed {
            dtype: t.info.dtype,
            n_vocab,
            k,
            row_bytes,
            data: raw,
        });
        Ok(())
    }

    fn embed_rows(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.tabel_embed()?;
        let tabel = self.embed.borrow();
        let tabel = tabel.as_ref().expect("tabel embed baru diisi");
        let mut out = vec![0f32; tokens.len() * tabel.k];
        for (i, id) in tokens.iter().enumerate() {
            let id = *id as usize;
            if id >= tabel.n_vocab {
                bail!("token id {id} di luar kosakata ({})", tabel.n_vocab);
            }
            let src = &tabel.data[id * tabel.row_bytes..(id + 1) * tabel.row_bytes];
            pascal_quant::dequant_to_f32(
                tabel.dtype,
                src,
                tabel.k,
                &mut out[i * tabel.k..(i + 1) * tabel.k],
            )
            .map_err(|e| anyhow::anyhow!("dequant token_embd token {id} gagal: {e}"))?;
        }
        Ok(out)
    }

    /// Pastikan kepala keluaran sudah didequant dan tersimpan di cache.
    fn siapkan_head(&self, n_vocab: usize) -> Result<()> {
        if self.head.borrow().is_some() {
            return Ok(());
        }
        let nama = if self.set.tensor("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let t = self.tensor(nama)?;
        if t.n_out != n_vocab {
            bail!(
                "kepala keluaran '{nama}' berkeluaran {}, kosakata {n_vocab}",
                t.n_out
            );
        }
        *self.head.borrow_mut() = Some(t);
        Ok(())
    }
}

fn rmsnorm_per_head(x: &mut [f32], n_tokens: usize, n_heads: usize, hd: usize, w: &[f32], eps: f32) {
    let mut buf = vec![0f32; hd];
    for t in 0..n_tokens {
        for head in 0..n_heads {
            let off = (t * n_heads + head) * hd;
            cpu::rmsnorm_row(&x[off..off + hd], w, eps, &mut buf);
            x[off..off + hd].copy_from_slice(&buf);
        }
    }
}

/// Sigmoid numerik stabil.
/// Mixer hyper-connection CPU (formula ghost `HcMix::mix`, batch `m` token).
fn hc_mix_cpu(mix: &HcMixCpu, xhc: &[f32], m: usize, cfg: &MoeConfig, out: &mut [f32], inj: &mut [f32]) {
    let hc = cfg.hc.expect("hc_mix_cpu tanpa hc");
    let h = cfg.n_embd;
    let wide = hc.wide(h);
    let rows = mix.down.n_out;
    let mut xn = vec![0f32; m * wide];
    for t in 0..m {
        for st in 0..hc.count {
            let at = (t * hc.count + st) * h;
            let row = &xhc[at..at + h];
            let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / h as f32;
            let sc = 1.0 / (ms + cfg.rms_eps).sqrt();
            for d in 0..h { xn[t * wide + st * h + d] = row[d] * sc * mix.norm[st * h + d]; }
        }
    }
    let mut li = vec![0f32; m * rows];
    cpu::linear(&xn, m, wide, &mix.down.data, None, rows, &mut li);
    let mut lo = vec![0f32; m * hc.low_rank];
    for t in 0..m {
        for i in 0..hc.low_rank {
            let v = li[t * rows + i] / hc.count as f32;
            lo[t * hc.low_rank + i] = v * sigmoid_f32(v);
        }
        if mix.inject {
            for j in 0..hc.count { inj[t * hc.count + j] = li[t * rows + hc.low_rank + j] / hc.count as f32; }
        }
    }
    let mut gate = vec![0f32; m * wide];
    cpu::linear(&lo, m, hc.low_rank, &mix.up.data, None, wide, &mut gate);
    for t in 0..m {
        for d in 0..h {
            let mut acc = 0f32;
            for st in 0..hc.count {
                let at = t * wide + st * h + d;
                acc += xn[at] * sigmoid_f32(gate[at]);
            }
            out[t * h + d] = acc / hc.count as f32;
        }
    }
}

/// Sebarkan keluaran blok ke semua stream (formula ghost `combine`).
fn hc_combine_cpu(xhc: &mut [f32], y: &[f32], inj: &[f32], m: usize, cfg: &MoeConfig) {
    let hc = cfg.hc.expect("hc_combine_cpu tanpa hc");
    let h = cfg.n_embd;
    for t in 0..m {
        for st in 0..hc.count {
            let w = 2.0 * sigmoid_f32(inj[t * hc.count + st]);
            let at = (t * hc.count + st) * h;
            for d in 0..h { xhc[at + d] += w * y[t * h + d]; }
        }
    }
}

fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// SiLU: `x * sigmoid(x)`.
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

/// Softplus numerik stabil: `ln(1 + e^x)`.
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}
