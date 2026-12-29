//! Dense GPU engine (Qwen2/Qwen2.5 Llama-like, single-token decode).
//! Memakai kernel lane/dp4a + attention paged Q8_0 yang sama dengan `gpu_engine`,
//! lengkap dengan bias Q/K/V F32 dan RoPE NeoX penuh.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context as _, Result};
use pascal_gguf::{GgmlType, GgufSet};
use pascal_kernels_ffi::{Context, DevRef, KvViewRaw, RopeParamsRaw};
use pascal_models::Qwen2Config;

const PAGE_TOKENS: usize = 32;
const PREFILL_MAX: usize = 4;

fn as_bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
fn as_bytes_mut<T>(v: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) }
}
fn align256(x: usize) -> usize { (x + 255) & !255 }

fn qcode(t: GgmlType) -> Result<i32> {
    Ok(match t {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
        GgmlType::Q4_0 => 2,
        GgmlType::Q8_0 => 8,
        GgmlType::Q2K => 10,
        GgmlType::Q3K => 11,
        GgmlType::Q4K => 12,
        GgmlType::Q5K => 13,
        GgmlType::Q6K => 14,
        GgmlType::IQ3S => 21,
        GgmlType::IQ2S => 22,
        GgmlType::IQ4XS => 23,
        GgmlType::IQ2XXS => 16,
        GgmlType::IQ2XS => 17,
        GgmlType::IQ3XXS => 18,
        GgmlType::IQ1M => 29,
        GgmlType::BF16 => 30,
        other => bail!("dense: tipe {other:?} belum didukung kernel GPU"),
    })
}

fn dp4a_ok(qt: i32) -> bool {
    matches!(qt, 2 | 8 | 10 | 11 | 12 | 13 | 14 | 16 | 17 | 18 | 21 | 22 | 23 | 29)
}

struct QMat { va: u64, qtype: i32, n_out: usize, k: usize, _bytes: usize }
struct F32Vec { va: u64, n: usize, _bytes: usize }

fn load_bytes(ctx: &Context, bytes: &[u8]) -> Result<u64> {
    let va = ctx.malloc(bytes.len() as u64).map_err(|e| anyhow!("malloc {}: {e}", bytes.len()))?;
    ctx.copy_h2d(va, bytes).map_err(|e| anyhow!("copy_h2d: {e}"))?;
    Ok(va)
}

fn load_qmat(ctx: &Context, set: &GgufSet, name: &str, k_exp: usize, n_exp: usize) -> Result<QMat> {
    let t = set.tensor(name).ok_or_else(|| anyhow!("tensor {name} tidak ada"))?;
    if t.info.dims.len() != 2 { bail!("{name}: dims {:?} bukan 2D", t.info.dims); }
    let k = t.info.dims[0] as usize;
    let n_out = t.info.dims[1] as usize;
    if k != k_exp || n_out != n_exp {
        bail!("{name}: dims [{k}, {n_out}] != harapan [{k_exp}, {n_exp}]");
    }
    let qtype = qcode(t.info.dtype)?;
    if !dp4a_ok(qtype) { bail!("{name}: qtype {qtype} tidak didukung dp4a"); }
    let bytes = set.read_tensor(t).map_err(|e| anyhow!("baca {name}: {e}"))?;
    let va = load_bytes(ctx, &bytes)?;
    Ok(QMat { va, qtype, n_out, k, _bytes: bytes.len() })
}

fn load_f32vec(ctx: &Context, set: &GgufSet, name: &str, expected: usize) -> Result<F32Vec> {
    let t = set.tensor(name).ok_or_else(|| anyhow!("tensor {name} tidak ada"))?;
    if t.info.dtype != GgmlType::F32 { bail!("{name}: dtype {:?} bukan F32", t.info.dtype); }
    let n = t.info.n_elements() as usize;
    if n != expected { bail!("{name}: elemen {n} != {expected}"); }
    let bytes = set.read_tensor(t).map_err(|e| anyhow!("baca {name}: {e}"))?;
    let va = load_bytes(ctx, &bytes)?;
    Ok(F32Vec { va, n, _bytes: bytes.len() })
}

fn alloc_f32(ctx: &Context, n: usize) -> Result<u64> {
    ctx.malloc((n.max(1) * 4) as u64).map_err(|e| anyhow!("malloc {n} f32: {e}"))
}

struct DenseLayer {
    attn_norm: F32Vec,
    wq: QMat, bq: F32Vec,
    wk: QMat, bk: F32Vec,
    wv: QMat, bv: F32Vec,
    wo: QMat,
    ffn_norm: F32Vec,
    w_gate: QMat, w_up: QMat, w_down: QMat,
}

struct DenseScratch {
    x: u64,
    xnorm: u64,
    xq: u64,
    q: u64,
    k: u64,
    v: u64,
    attn: u64,
    attn_q8: u64,
    proj: u64,
    gate_out: u64,
    up_out: u64,
    gated: u64,
    gated_q8: u64,
    ffn_out: u64,
    logits: u64,
    argmax_out: u64,
}

#[derive(Clone, Copy)]
struct PrefillScratch {
    x: u64,
    xnorm: u64,
    xq: u64,
    q: u64,
    k: u64,
    v: u64,
    attn: u64,
    attn_q8: u64,
    proj: u64,
    gate: u64,
    up: u64,
    gated: u64,
    gated_q8: u64,
    down: u64,
    logits: u64,
}

pub struct DenseGpuModel {
    ctx: Arc<Context>,
    pub cfg: Qwen2Config,
    max_ctx: usize,
    embed_file: File,
    embed_base: u64,
    embed_row_bytes: usize,
    embed_dtype: GgmlType,
    vocab: usize,
    output_norm: F32Vec,
    head: QMat,
    layers: Vec<DenseLayer>,
    n_slots: usize,
    k_tab: Vec<u64>,
    v_tab: Vec<u64>,
    k_base: Vec<u64>,
    v_base: Vec<u64>,
    n_pages: usize,
    page_bytes: usize,
    inv_freq: u64,
    rope_dim: usize,
    s: DenseScratch,
    pre: PrefillScratch,
}

impl DenseGpuModel {
    pub fn open(path: impl AsRef<Path>, max_ctx: usize) -> Result<Self> {
        Self::open_with_slots(path, max_ctx, 1)
    }

    pub fn open_with_slots(path: impl AsRef<Path>, max_ctx: usize, n_slots_want: usize) -> Result<Self> {
        let path = path.as_ref();
        let n_slots = n_slots_want.max(1);
        let set = GgufSet::open(path).map_err(|e| anyhow!("buka gguf: {e}"))?;
        let cfg = Qwen2Config::from_gguf(&set).map_err(|e| anyhow!("config: {e}"))?;
        let h = cfg.n_embd;
        let nv = cfg.n_heads;
        let nkv = cfg.n_kv_heads;
        let hd = cfg.head_dim;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let n_ff = cfg.n_ff;
        if h % 32 != 0 || q_dim % 32 != 0 || n_ff % 32 != 0 {
            bail!("dense: dimensi bukan kelipatan 32 (h={h}, q_dim={q_dim}, n_ff={n_ff})");
        }
        let arch = cfg.arch.clone();
        let rope_dim = set.u32_of(&format!("{arch}.rope.dimension_count"))
            .map(|v| v as usize).unwrap_or(hd);
        if rope_dim > hd || rope_dim % 2 != 0 {
            bail!("rope_dim {rope_dim} tidak valid utk head_dim {hd}");
        }

        let ctx = Context::new().map_err(|e| anyhow!("ctx: {e}"))?;

        let embed_t = set.tensor("token_embd.weight").ok_or_else(|| anyhow!("token_embd.weight tidak ada"))?;
        if embed_t.info.dims.len() != 2 { bail!("token_embd.weight bukan 2D"); }
        let embed_h = embed_t.info.dims[0] as usize;
        let vocab = embed_t.info.dims[1] as usize;
        if embed_h != h { bail!("token_embd h {embed_h} != {h}"); }
        let embed_dtype = embed_t.info.dtype;
        let embed_row_bytes = (embed_t.info.nbytes() as usize) / vocab;
        let (embed_file, embed_base) = set.tensor_file(embed_t).map_err(|e| anyhow!("tensor_file embed: {e}"))?;

        let output_norm = load_f32vec(&ctx, &set, "output_norm.weight", h)?;
        let head = load_qmat(&ctx, &set, "output.weight", h, vocab)?;

        let n_pages = (max_ctx + PAGE_TOKENS) / PAGE_TOKENS;
        let page_bytes = PAGE_TOKENS * nkv * (hd / 32) * 34;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut k_tab = Vec::with_capacity(cfg.n_layers * n_slots);
        let mut v_tab = Vec::with_capacity(cfg.n_layers * n_slots);
        let mut k_base = Vec::with_capacity(cfg.n_layers * n_slots);
        let mut v_base = Vec::with_capacity(cfg.n_layers * n_slots);
        for li in 0..cfg.n_layers {
            let p = |n: &str| format!("blk.{li}.{n}");
            layers.push(DenseLayer {
                attn_norm: load_f32vec(&ctx, &set, &p("attn_norm.weight"), h)?,
                wq: load_qmat(&ctx, &set, &p("attn_q.weight"), h, q_dim)?,
                bq: load_f32vec(&ctx, &set, &p("attn_q.bias"), q_dim)?,
                wk: load_qmat(&ctx, &set, &p("attn_k.weight"), h, kv_dim)?,
                bk: load_f32vec(&ctx, &set, &p("attn_k.bias"), kv_dim)?,
                wv: load_qmat(&ctx, &set, &p("attn_v.weight"), h, kv_dim)?,
                bv: load_f32vec(&ctx, &set, &p("attn_v.bias"), kv_dim)?,
                wo: load_qmat(&ctx, &set, &p("attn_output.weight"), q_dim, h)?,
                ffn_norm: load_f32vec(&ctx, &set, &p("ffn_norm.weight"), h)?,
                w_gate: load_qmat(&ctx, &set, &p("ffn_gate.weight"), h, n_ff)?,
                w_up: load_qmat(&ctx, &set, &p("ffn_up.weight"), h, n_ff)?,
                w_down: load_qmat(&ctx, &set, &p("ffn_down.weight"), n_ff, h)?,
            });
        }
        for _slot in 0..n_slots {
            for li in 0..cfg.n_layers {
                let kp = ctx.malloc((n_pages * page_bytes) as u64).map_err(|e| anyhow!("malloc kv k slot{_slot} l{li}: {e}"))?;
                let vp = ctx.malloc((n_pages * page_bytes) as u64).map_err(|e| anyhow!("malloc kv v slot{_slot} l{li}: {e}"))?;
                let kt: Vec<DevRef> = (0..n_pages).map(|pg| DevRef {
                    va: kp + (pg * page_bytes) as u64, bytes: page_bytes as u32, flags: 0,
                }).collect();
                let vt: Vec<DevRef> = (0..n_pages).map(|pg| DevRef {
                    va: vp + (pg * page_bytes) as u64, bytes: page_bytes as u32, flags: 0,
                }).collect();
                k_tab.push(load_bytes(&ctx, as_bytes(&kt))?);
                v_tab.push(load_bytes(&ctx, as_bytes(&vt))?);
                k_base.push(kp);
                v_base.push(vp);
            }
        }

        let half = rope_dim / 2;
        let inv: Vec<f32> = (0..half)
            .map(|i| (1.0f64 / (cfg.rope_base as f64).powf(2.0 * i as f64 / rope_dim as f64)) as f32)
            .collect();
        let inv_freq = load_bytes(&ctx, as_bytes(&inv))?;

        let s = DenseScratch {
            x: alloc_f32(&ctx, h)?,
            xnorm: alloc_f32(&ctx, h)?,
            xq: ctx.malloc(((h / 32).max(1) * 40) as u64).map_err(|e| anyhow!("malloc xq: {e}"))?,
            q: alloc_f32(&ctx, q_dim)?,
            k: alloc_f32(&ctx, kv_dim)?,
            v: alloc_f32(&ctx, kv_dim)?,
            attn: alloc_f32(&ctx, q_dim)?,
            attn_q8: ctx.malloc(((q_dim / 32).max(1) * 40) as u64).map_err(|e| anyhow!("malloc attn_q8: {e}"))?,
            proj: alloc_f32(&ctx, h)?,
            gate_out: alloc_f32(&ctx, n_ff)?,
            up_out: alloc_f32(&ctx, n_ff)?,
            gated: alloc_f32(&ctx, n_ff)?,
            gated_q8: ctx.malloc(((n_ff / 32).max(1) * 40) as u64).map_err(|e| anyhow!("malloc gated_q8: {e}"))?,
            ffn_out: alloc_f32(&ctx, h)?,
            logits: alloc_f32(&ctx, vocab)?,
            argmax_out: ctx.malloc(8).map_err(|e| anyhow!("malloc argmax: {e}"))?,
        };
        let pm = PREFILL_MAX;
        let pre = PrefillScratch {
            x: alloc_f32(&ctx, pm * h)?,
            xnorm: alloc_f32(&ctx, pm * h)?,
            xq: ctx.malloc((pm * (h / 32) * 40) as u64).map_err(|e| anyhow!("malloc pre xq: {e}"))?,
            q: alloc_f32(&ctx, pm * q_dim)?,
            k: alloc_f32(&ctx, pm * kv_dim)?,
            v: alloc_f32(&ctx, pm * kv_dim)?,
            attn: alloc_f32(&ctx, pm * q_dim)?,
            attn_q8: ctx.malloc((pm * (q_dim / 32) * 40) as u64).map_err(|e| anyhow!("malloc pre attn_q8: {e}"))?,
            proj: alloc_f32(&ctx, pm * h)?,
            gate: alloc_f32(&ctx, pm * n_ff)?,
            up: alloc_f32(&ctx, pm * n_ff)?,
            gated: alloc_f32(&ctx, pm * n_ff)?,
            gated_q8: ctx.malloc((pm * (n_ff / 32) * 40) as u64).map_err(|e| anyhow!("malloc pre gated_q8: {e}"))?,
            down: alloc_f32(&ctx, pm * h)?,
            logits: alloc_f32(&ctx, pm * vocab)?,
        };

        Ok(Self {
            ctx, cfg, max_ctx, embed_file, embed_base, embed_row_bytes, embed_dtype,
            vocab, output_norm, head, layers, n_slots, k_tab, v_tab, k_base, v_base, n_pages, page_bytes,
            inv_freq, rope_dim, s, pre,
        })
    }

    pub fn vocab(&self) -> usize { self.vocab }
    pub fn n_slots(&self) -> usize { self.n_slots }
    fn kv_off(&self, slot: usize, li: usize) -> usize { slot * self.layers.len() + li }
    pub fn max_ctx(&self) -> usize { self.max_ctx }
    pub fn vram_info(&self) -> (u64, u64) { self.ctx.mem_get_info().unwrap_or((0, 0)) }

    fn embed_host(&self, token: u32) -> Result<Vec<f32>> {
        if token as usize >= self.vocab { bail!("token {token} di luar vocab {}", self.vocab); }
        let mut raw = vec![0u8; self.embed_row_bytes];
        self.embed_file
            .read_exact_at(&mut raw, self.embed_base + (token as usize * self.embed_row_bytes) as u64)
            .with_context(|| format!("pread embed token {token}"))?;
        let mut f = vec![0f32; self.cfg.n_embd];
        pascal_quant::dequant_to_f32(self.embed_dtype, &raw, self.cfg.n_embd, &mut f)
            .map_err(|e| anyhow!("dequant embed: {e}"))?;
        Ok(f)
    }

    fn linear(&self, w: &QMat, xq: u64, y: u64, n_out: usize, k: usize) -> Result<()> {
        self.ctx.linear_quant_q8_1(w.va, xq, y, w.qtype, 1, 1, n_out as i32, k as i32, false, false, 0)
            .map_err(|e| anyhow!("dense linear: {e}"))
    }

    fn linear_rows(&self, w: &QMat, xq: u64, y: u64, m: usize, n_out: usize, k: usize) -> Result<()> {
        self.ctx.linear_quant_q8_1(w.va, xq, y, w.qtype, 1, m as i32, n_out as i32, k as i32, false, false, 0)
            .map_err(|e| anyhow!("dense linear rows: {e}"))
    }

    fn add_bias(&self, y: u64, b: &F32Vec, n: usize) -> Result<()> {
        self.ctx.add_inplace(y, b.va, n as i32).map_err(|e| anyhow!("dense bias: {e}"))
    }

    fn forward_layers(&mut self, token: u32, pos: usize, stop_after: Option<usize>, slot: usize) -> Result<()> {
        if pos >= self.max_ctx { bail!("pos {pos} >= max_ctx {}", self.max_ctx); }
        if slot >= self.n_slots { bail!("slot {slot} di luar n_slots {}", self.n_slots); }
        let cfg = self.cfg.clone();
        let h = cfg.n_embd;
        let nv = cfg.n_heads;
        let nkv = cfg.n_kv_heads;
        let hd = cfg.head_dim;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let n_ff = cfg.n_ff;
        let s = DenseScratch {
            x: self.s.x, xnorm: self.s.xnorm, xq: self.s.xq, q: self.s.q, k: self.s.k, v: self.s.v,
            attn: self.s.attn, attn_q8: self.s.attn_q8, proj: self.s.proj,
            gate_out: self.s.gate_out, up_out: self.s.up_out, gated: self.s.gated,
            gated_q8: self.s.gated_q8, ffn_out: self.s.ffn_out, logits: self.s.logits,
            argmax_out: self.s.argmax_out,
        };
        let emb = self.embed_host(token)?;
        self.ctx.copy_h2d(s.x, as_bytes(&emb)).map_err(|e| anyhow!("upload embed: {e}"))?;
        let scale = 1.0f32 / (hd as f32).sqrt();
        for li in 0..self.layers.len() {
            let l = &self.layers[li];
            self.ctx.rmsnorm(s.x, l.attn_norm.va, s.xnorm, 1, h as i32, cfg.rms_eps)
                .map_err(|e| anyhow!("rmsnorm attn l{li}: {e}"))?;
            self.ctx.quantize_act_q8_1(s.xnorm, s.xq, 1, h as i32)
                .map_err(|e| anyhow!("q8 attn l{li}: {e}"))?;
            self.linear(&l.wq, s.xq, s.q, q_dim, h)?;
            self.linear(&l.wk, s.xq, s.k, kv_dim, h)?;
            self.linear(&l.wv, s.xq, s.v, kv_dim, h)?;
            self.add_bias(s.q, &l.bq, q_dim)?;
            self.add_bias(s.k, &l.bk, kv_dim)?;
            self.add_bias(s.v, &l.bv, kv_dim)?;
            let rq = RopeParamsRaw { n_heads: nv as i32, head_dim: hd as i32, rope_dim: self.rope_dim as i32, style: 0, pos_offset: pos as i32 };
            let rk = RopeParamsRaw { n_heads: nkv as i32, ..rq };
            self.ctx.rope(s.q, self.inv_freq, &rq, 1).map_err(|e| anyhow!("rope q l{li}: {e}"))?;
            self.ctx.rope(s.k, self.inv_freq, &rk, 1).map_err(|e| anyhow!("rope k l{li}: {e}"))?;
            let ko = self.kv_off(slot, li);
            self.ctx.kv_quantize_at(s.k, self.k_tab[ko], 1, pos as i32, nkv as i32, hd as i32, PAGE_TOKENS as i32, true)
                .map_err(|e| anyhow!("kvq k l{li}: {e}"))?;
            self.ctx.kv_quantize_at(s.v, self.v_tab[ko], 1, pos as i32, nkv as i32, hd as i32, PAGE_TOKENS as i32, true)
                .map_err(|e| anyhow!("kvq v l{li}: {e}"))?;
            let view = KvViewRaw {
                k_page_table_va: self.k_tab[ko],
                v_page_table_va: self.v_tab[ko],
                n_pages: self.n_pages as i32,
                page_tokens: PAGE_TOKENS as i32,
                n_kv_heads: nkv as i32,
                n_heads: nv as i32,
                head_dim: hd as i32,
                kv_len: (pos + 1) as i32,
                q8_0: 1,
                window: 0,
                sink_va: 0,
            };
            self.ctx.attn_decode(s.q, &view, s.attn, scale).map_err(|e| anyhow!("attn l{li}: {e}"))?;
            self.ctx.quantize_act_q8_1(s.attn, s.attn_q8, 1, q_dim as i32)
                .map_err(|e| anyhow!("q8 attn_out l{li}: {e}"))?;
            self.linear(&l.wo, s.attn_q8, s.proj, h, q_dim)?;
            self.ctx.add_inplace(s.x, s.proj, h as i32).map_err(|e| anyhow!("add attn l{li}: {e}"))?;

            self.ctx.rmsnorm(s.x, l.ffn_norm.va, s.xnorm, 1, h as i32, cfg.rms_eps)
                .map_err(|e| anyhow!("rmsnorm ffn l{li}: {e}"))?;
            self.ctx.quantize_act_q8_1(s.xnorm, s.xq, 1, h as i32)
                .map_err(|e| anyhow!("q8 ffn l{li}: {e}"))?;
            self.linear(&l.w_gate, s.xq, s.gate_out, n_ff, h)?;
            self.linear(&l.w_up, s.xq, s.up_out, n_ff, h)?;
            self.ctx.silu_mul(s.gate_out, s.up_out, s.gated, n_ff as i32)
                .map_err(|e| anyhow!("silu l{li}: {e}"))?;
            self.ctx.quantize_act_q8_1(s.gated, s.gated_q8, 1, n_ff as i32)
                .map_err(|e| anyhow!("q8 gated l{li}: {e}"))?;
            self.linear(&l.w_down, s.gated_q8, s.ffn_out, h, n_ff)?;
            self.ctx.add_inplace(s.x, s.ffn_out, h as i32).map_err(|e| anyhow!("add ffn l{li}: {e}"))?;
            if stop_after == Some(li + 1) { return Ok(()); }
        }
        Ok(())
    }

    /// Park KV dense ke blob PDKP1: hanya halaman KV terpakai
    /// (ceil(n_tokens/32) halaman per layer, K lalu V).
    pub fn park_blob(&self, n_tokens: usize) -> Result<Vec<u8>> {
        self.park_blob_slot(0, n_tokens)
    }

    pub fn park_blob_slot(&self, slot: usize, n_tokens: usize) -> Result<Vec<u8>> {
        if slot >= self.n_slots { bail!("slot {slot} di luar n_slots {}", self.n_slots); }
        let pu = if n_tokens == 0 { 0 } else {
            ((n_tokens + PAGE_TOKENS - 1) / PAGE_TOKENS).min(self.n_pages)
        };
        let mut data = Vec::new();
        data.extend_from_slice(b"PDKP1\0\0\0");
        data.extend_from_slice(&(pu as u32).to_le_bytes());
        let total = pu * self.page_bytes;
        if total > 0 {
            for li in 0..self.layers.len() {
                let ko = self.kv_off(slot, li);
                for base in [self.k_base[ko], self.v_base[ko]] {
                    let mut buf = vec![0u8; total];
                    self.ctx.copy_d2h(&mut buf, base).map_err(|e| anyhow!("dense park l{li}: {e}"))?;
                    data.extend_from_slice(&buf);
                }
            }
        }
        Ok(data)
    }

    pub fn restore_blob(&mut self, data: &[u8]) -> Result<()> {
        self.restore_blob_slot(0, data)
    }

    pub fn restore_blob_slot(&mut self, slot: usize, data: &[u8]) -> Result<()> {
        if slot >= self.n_slots { bail!("slot {slot} di luar n_slots {}", self.n_slots); }
        if !data.starts_with(b"PDKP1\0\0\0") || data.len() < 12 {
            bail!("blob park dense tidak valid (magic/header)");
        }
        let pu = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
        if pu > self.n_pages { bail!("blob park dense pages_used {pu} > n_pages {}", self.n_pages); }
        let total = pu * self.page_bytes;
        let mut off = 12usize;
        if total > 0 {
            for li in 0..self.layers.len() {
                let ko = self.kv_off(slot, li);
                for base in [self.k_base[ko], self.v_base[ko]] {
                    let end = off + total;
                    if end > data.len() { bail!("blob park dense terpotong di layer {li}"); }
                    self.ctx.copy_h2d(base, &data[off..end]).map_err(|e| anyhow!("dense restore l{li}: {e}"))?;
                    off = end;
                }
            }
        }
        Ok(())
    }

    pub fn kv_pages_used(&self, poss: &[usize]) -> (u64, u64) {
        let layers = self.layers.len() as u64;
        let cap = self.n_pages as u64 * layers * self.n_slots as u64;
        let mut used = 0u64;
        for &pos in poss {
            let pages = ((pos + 1 + PAGE_TOKENS - 1) / PAGE_TOKENS) as u64;
            used += pages.min(self.n_pages as u64) * layers;
        }
        (used, cap)
    }

    /// Prefill chunked/batched: proses `tokens` mulai posisi `start`
    /// dalam potongan <= 8 token memakai matmul m_rows>1 (lane kernel),
    /// attention kausal per token di dalam chunk (KV ditulis batch),
    /// tanpa head/logits. Panggil decode_step untuk token berikutnya.
    pub fn prefill(&mut self, tokens: &[u32], start: usize) -> Result<()> {
        self.prefill_slot(tokens, start, 0)
    }

    pub fn prefill_slot(&mut self, tokens: &[u32], start: usize, slot: usize) -> Result<()> {
        if slot >= self.n_slots { bail!("slot {slot} di luar n_slots {}", self.n_slots); }
        if tokens.is_empty() { return Ok(()); }
        if start + tokens.len() > self.max_ctx {
            bail!("prefill pos {start}..{} melebihi max_ctx {}", start + tokens.len(), self.max_ctx);
        }
        let mut off = 0usize;
        while off < tokens.len() {
            let c = (tokens.len() - off).min(PREFILL_MAX);
            self.prefill_chunk(&tokens[off..off + c], start + off, slot)?;
            off += c;
        }
        Ok(())
    }

    fn prefill_chunk(&mut self, tokens: &[u32], start: usize, slot: usize) -> Result<()> {
        let c = tokens.len();
        let cfg = self.cfg.clone();
        let h = cfg.n_embd;
        let nv = cfg.n_heads;
        let nkv = cfg.n_kv_heads;
        let hd = cfg.head_dim;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let n_ff = cfg.n_ff;
        let s = self.pre;
        let mut emb = vec![0f32; c * h];
        for (i, &t) in tokens.iter().enumerate() {
            let row = self.embed_host(t)?;
            emb[i * h..(i + 1) * h].copy_from_slice(&row);
        }
        self.ctx.copy_h2d(s.x, as_bytes(&emb)).map_err(|e| anyhow!("upload embed prefill: {e}"))?;
        let scale = 1.0f32 / (hd as f32).sqrt();
        for li in 0..self.layers.len() {
            let l = &self.layers[li];
            self.ctx.rmsnorm(s.x, l.attn_norm.va, s.xnorm, c as i32, h as i32, cfg.rms_eps)
                .map_err(|e| anyhow!("prefill rmsnorm attn l{li}: {e}"))?;
            self.ctx.quantize_act_q8_1(s.xnorm, s.xq, c as i32, h as i32)
                .map_err(|e| anyhow!("prefill q8 attn l{li}: {e}"))?;
            self.linear_rows(&l.wq, s.xq, s.q, c, q_dim, h)?;
            self.linear_rows(&l.wk, s.xq, s.k, c, kv_dim, h)?;
            self.linear_rows(&l.wv, s.xq, s.v, c, kv_dim, h)?;
            for i in 0..c {
                let pos = start + i;
                self.add_bias(s.q + (i * q_dim * 4) as u64, &l.bq, q_dim)?;
                self.add_bias(s.k + (i * kv_dim * 4) as u64, &l.bk, kv_dim)?;
                self.add_bias(s.v + (i * kv_dim * 4) as u64, &l.bv, kv_dim)?;
                let rq = RopeParamsRaw { n_heads: nv as i32, head_dim: hd as i32, rope_dim: self.rope_dim as i32, style: 0, pos_offset: pos as i32 };
                let rk = RopeParamsRaw { n_heads: nkv as i32, ..rq };
                self.ctx.rope(s.q + (i * q_dim * 4) as u64, self.inv_freq, &rq, 1)
                    .map_err(|e| anyhow!("prefill rope q l{li}: {e}"))?;
                self.ctx.rope(s.k + (i * kv_dim * 4) as u64, self.inv_freq, &rk, 1)
                    .map_err(|e| anyhow!("prefill rope k l{li}: {e}"))?;
            }
            let ko = self.kv_off(slot, li);
            self.ctx.kv_quantize_at(s.k, self.k_tab[ko], c as i32, start as i32, nkv as i32, hd as i32, PAGE_TOKENS as i32, true)
                .map_err(|e| anyhow!("prefill kvq k l{li}: {e}"))?;
            self.ctx.kv_quantize_at(s.v, self.v_tab[ko], c as i32, start as i32, nkv as i32, hd as i32, PAGE_TOKENS as i32, true)
                .map_err(|e| anyhow!("prefill kvq v l{li}: {e}"))?;
            for i in 0..c {
                let pos = start + i;
                let view = KvViewRaw {
                    k_page_table_va: self.k_tab[ko],
                    v_page_table_va: self.v_tab[ko],
                    n_pages: self.n_pages as i32,
                    page_tokens: PAGE_TOKENS as i32,
                    n_kv_heads: nkv as i32,
                    n_heads: nv as i32,
                    head_dim: hd as i32,
                    kv_len: (pos + 1) as i32,
                    q8_0: 1,
                    window: 0,
                    sink_va: 0,
                };
                self.ctx.attn_decode(s.q + (i * q_dim * 4) as u64, &view, s.attn + (i * q_dim * 4) as u64, scale)
                    .map_err(|e| anyhow!("prefill attn l{li}: {e}"))?;
            }
            self.ctx.quantize_act_q8_1(s.attn, s.attn_q8, c as i32, q_dim as i32)
                .map_err(|e| anyhow!("prefill q8 attn_out l{li}: {e}"))?;
            self.linear_rows(&l.wo, s.attn_q8, s.proj, c, h, q_dim)?;
            self.ctx.add_inplace(s.x, s.proj, (c * h) as i32).map_err(|e| anyhow!("prefill add attn l{li}: {e}"))?;
            self.ctx.rmsnorm(s.x, l.ffn_norm.va, s.xnorm, c as i32, h as i32, cfg.rms_eps)
                .map_err(|e| anyhow!("prefill rmsnorm ffn l{li}: {e}"))?;
            self.ctx.quantize_act_q8_1(s.xnorm, s.xq, c as i32, h as i32)
                .map_err(|e| anyhow!("prefill q8 ffn l{li}: {e}"))?;
            self.linear_rows(&l.w_gate, s.xq, s.gate, c, n_ff, h)?;
            self.linear_rows(&l.w_up, s.xq, s.up, c, n_ff, h)?;
            self.ctx.silu_mul(s.gate, s.up, s.gated, (c * n_ff) as i32)
                .map_err(|e| anyhow!("prefill silu l{li}: {e}"))?;
            self.ctx.quantize_act_q8_1(s.gated, s.gated_q8, c as i32, n_ff as i32)
                .map_err(|e| anyhow!("prefill q8 gated l{li}: {e}"))?;
            self.linear_rows(&l.w_down, s.gated_q8, s.down, c, h, n_ff)?;
            self.ctx.add_inplace(s.x, s.down, (c * h) as i32).map_err(|e| anyhow!("prefill add ffn l{li}: {e}"))?;
        }
        Ok(())
    }

    pub fn decode_step(&mut self, token: u32, pos: usize, want_logits: bool) -> Result<(u32, Vec<f32>)> {
        self.decode_step_slot(token, pos, want_logits, 0)
    }

    pub fn decode_step_slot(&mut self, token: u32, pos: usize, want_logits: bool, slot: usize) -> Result<(u32, Vec<f32>)> {
        self.forward_layers(token, pos, None, slot)?;
        let cfg = self.cfg.clone();
        let h = cfg.n_embd;
        let s = DenseScratch {
            x: self.s.x, xnorm: self.s.xnorm, xq: self.s.xq, q: self.s.q, k: self.s.k, v: self.s.v,
            attn: self.s.attn, attn_q8: self.s.attn_q8, proj: self.s.proj,
            gate_out: self.s.gate_out, up_out: self.s.up_out, gated: self.s.gated,
            gated_q8: self.s.gated_q8, ffn_out: self.s.ffn_out, logits: self.s.logits,
            argmax_out: self.s.argmax_out,
        };
        self.ctx.rmsnorm(s.x, self.output_norm.va, s.xnorm, 1, h as i32, cfg.rms_eps)
            .map_err(|e| anyhow!("rmsnorm out: {e}"))?;
        self.ctx.quantize_act_q8_1(s.xnorm, s.xq, 1, h as i32)
            .map_err(|e| anyhow!("q8 out: {e}"))?;
        self.linear(&self.head, s.xq, s.logits, self.vocab, h)?;
        if want_logits {
            let mut lg = vec![0f32; self.vocab];
            self.ctx.copy_d2h(as_bytes_mut(&mut lg), s.logits).map_err(|e| anyhow!("d2h logits: {e}"))?;
            let mut best = 0usize;
            let mut bv = f32::NEG_INFINITY;
            for (i, &v) in lg.iter().enumerate() { if v > bv { bv = v; best = i; } }
            Ok((best as u32, lg))
        } else {
            self.ctx.argmax(s.logits, s.argmax_out, self.vocab as i32)
                .map_err(|e| anyhow!("argmax: {e}"))?;
            let mut tok = [0i32; 1];
            self.ctx.copy_d2h(as_bytes_mut(&mut tok), s.argmax_out).map_err(|e| anyhow!("d2h argmax: {e}"))?;
            Ok((tok[0] as u32, Vec::new()))
        }
    }
    /// Decode batch lockstep untuk beberapa slot: tiap baris i memakai slot
    /// slots[i] pada posisi poss[i]; matmul diproses m_rows>1 (chunk <=4).
    /// Mengembalikan token berikut per baris; bila want_logits, logits datar
    /// [m][vocab] ikut dikembalikan (urutan baris sama).
    pub fn decode_batch_slots(
        &mut self,
        tokens: &[u32],
        poss: &[usize],
        slots: &[usize],
        want_logits: bool,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let m = tokens.len();
        if poss.len() != m || slots.len() != m {
            bail!("decode_batch_slots: panjang tokens/poss/slots tidak sama");
        }
        let mut nexts = Vec::with_capacity(m);
        let mut logits_all: Vec<f32> = Vec::new();
        let mut off = 0usize;
        while off < m {
            let c = (m - off).min(PREFILL_MAX);
            let (nx, lgs) = self.decode_batch_chunk(
                &tokens[off..off + c], &poss[off..off + c], &slots[off..off + c], want_logits,
            )?;
            nexts.extend_from_slice(&nx);
            if want_logits { logits_all.extend_from_slice(&lgs); }
            off += c;
        }
        Ok((nexts, logits_all))
    }

    fn decode_batch_chunk(
        &mut self,
        tokens: &[u32],
        poss: &[usize],
        slots: &[usize],
        want_logits: bool,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let c = tokens.len();
        for i in 0..c {
            if slots[i] >= self.n_slots { bail!("slot {} di luar n_slots {}", slots[i], self.n_slots); }
            if poss[i] >= self.max_ctx { bail!("pos {} >= max_ctx {}", poss[i], self.max_ctx); }
        }
        let cfg = self.cfg.clone();
        let h = cfg.n_embd;
        let nv = cfg.n_heads;
        let nkv = cfg.n_kv_heads;
        let hd = cfg.head_dim;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let n_ff = cfg.n_ff;
        let s = self.pre;
        let mut emb = vec![0f32; c * h];
        for (i, &t) in tokens.iter().enumerate() {
            let row = self.embed_host(t)?;
            emb[i * h..(i + 1) * h].copy_from_slice(&row);
        }
        self.ctx.copy_h2d(s.x, as_bytes(&emb)).map_err(|e| anyhow!("upload embed decode_batch: {e}"))?;
        let scale = 1.0f32 / (hd as f32).sqrt();
        for li in 0..self.layers.len() {
            let l = &self.layers[li];
            self.ctx.rmsnorm(s.x, l.attn_norm.va, s.xnorm, c as i32, h as i32, cfg.rms_eps)
                .map_err(|e| anyhow!("db rmsnorm attn l{li}: {e}"))?;
            self.ctx.quantize_act_q8_1(s.xnorm, s.xq, c as i32, h as i32)
                .map_err(|e| anyhow!("db q8 attn l{li}: {e}"))?;
            self.linear_rows(&l.wq, s.xq, s.q, c, q_dim, h)?;
            self.linear_rows(&l.wk, s.xq, s.k, c, kv_dim, h)?;
            self.linear_rows(&l.wv, s.xq, s.v, c, kv_dim, h)?;
            for i in 0..c {
                self.add_bias(s.q + (i * q_dim * 4) as u64, &l.bq, q_dim)?;
                self.add_bias(s.k + (i * kv_dim * 4) as u64, &l.bk, kv_dim)?;
                self.add_bias(s.v + (i * kv_dim * 4) as u64, &l.bv, kv_dim)?;
                let rq = RopeParamsRaw { n_heads: nv as i32, head_dim: hd as i32, rope_dim: self.rope_dim as i32, style: 0, pos_offset: poss[i] as i32 };
                let rk = RopeParamsRaw { n_heads: nkv as i32, ..rq };
                self.ctx.rope(s.q + (i * q_dim * 4) as u64, self.inv_freq, &rq, 1)
                    .map_err(|e| anyhow!("db rope q l{li}: {e}"))?;
                self.ctx.rope(s.k + (i * kv_dim * 4) as u64, self.inv_freq, &rk, 1)
                    .map_err(|e| anyhow!("db rope k l{li}: {e}"))?;
                let ko = self.kv_off(slots[i], li);
                self.ctx.kv_quantize_at(s.k + (i * kv_dim * 4) as u64, self.k_tab[ko], 1, poss[i] as i32, nkv as i32, hd as i32, PAGE_TOKENS as i32, true)
                    .map_err(|e| anyhow!("db kvq k l{li}: {e}"))?;
                self.ctx.kv_quantize_at(s.v + (i * kv_dim * 4) as u64, self.v_tab[ko], 1, poss[i] as i32, nkv as i32, hd as i32, PAGE_TOKENS as i32, true)
                    .map_err(|e| anyhow!("db kvq v l{li}: {e}"))?;
            }
            for i in 0..c {
                let ko = self.kv_off(slots[i], li);
                let view = KvViewRaw {
                    k_page_table_va: self.k_tab[ko],
                    v_page_table_va: self.v_tab[ko],
                    n_pages: self.n_pages as i32,
                    page_tokens: PAGE_TOKENS as i32,
                    n_kv_heads: nkv as i32,
                    n_heads: nv as i32,
                    head_dim: hd as i32,
                    kv_len: (poss[i] + 1) as i32,
                    q8_0: 1,
                    window: 0,
                    sink_va: 0,
                };
                self.ctx.attn_decode(s.q + (i * q_dim * 4) as u64, &view, s.attn + (i * q_dim * 4) as u64, scale)
                    .map_err(|e| anyhow!("db attn l{li}: {e}"))?;
            }
            self.ctx.quantize_act_q8_1(s.attn, s.attn_q8, c as i32, q_dim as i32)
                .map_err(|e| anyhow!("db q8 attn_out l{li}: {e}"))?;
            self.linear_rows(&l.wo, s.attn_q8, s.proj, c, h, q_dim)?;
            self.ctx.add_inplace(s.x, s.proj, (c * h) as i32).map_err(|e| anyhow!("db add attn l{li}: {e}"))?;
            self.ctx.rmsnorm(s.x, l.ffn_norm.va, s.xnorm, c as i32, h as i32, cfg.rms_eps)
                .map_err(|e| anyhow!("db rmsnorm ffn l{li}: {e}"))?;
            self.ctx.quantize_act_q8_1(s.xnorm, s.xq, c as i32, h as i32)
                .map_err(|e| anyhow!("db q8 ffn l{li}: {e}"))?;
            self.linear_rows(&l.w_gate, s.xq, s.gate, c, n_ff, h)?;
            self.linear_rows(&l.w_up, s.xq, s.up, c, n_ff, h)?;
            self.ctx.silu_mul(s.gate, s.up, s.gated, (c * n_ff) as i32)
                .map_err(|e| anyhow!("db silu l{li}: {e}"))?;
            self.ctx.quantize_act_q8_1(s.gated, s.gated_q8, c as i32, n_ff as i32)
                .map_err(|e| anyhow!("db q8 gated l{li}: {e}"))?;
            self.linear_rows(&l.w_down, s.gated_q8, s.down, c, h, n_ff)?;
            self.ctx.add_inplace(s.x, s.down, (c * h) as i32).map_err(|e| anyhow!("db add ffn l{li}: {e}"))?;
        }
        self.ctx.rmsnorm(s.x, self.output_norm.va, s.xnorm, c as i32, h as i32, cfg.rms_eps)
            .map_err(|e| anyhow!("db rmsnorm out: {e}"))?;
        self.ctx.quantize_act_q8_1(s.xnorm, s.xq, c as i32, h as i32)
            .map_err(|e| anyhow!("db q8 out: {e}"))?;
        self.linear_rows(&self.head, s.xq, s.logits, c, self.vocab, h)?;
        let mut nexts = Vec::with_capacity(c);
        if want_logits {
            let mut lgs = vec![0f32; c * self.vocab];
            self.ctx.copy_d2h(as_bytes_mut(&mut lgs), s.logits).map_err(|e| anyhow!("db d2h logits: {e}"))?;
            for i in 0..c {
                let row = &lgs[i * self.vocab..(i + 1) * self.vocab];
                let mut best = 0usize;
                let mut bv = f32::NEG_INFINITY;
                for (j, &v) in row.iter().enumerate() { if v > bv { bv = v; best = j; } }
                nexts.push(best as u32);
            }
            Ok((nexts, lgs))
        } else {
            for i in 0..c {
                let row_va = s.logits + (i * self.vocab * 4) as u64;
                self.ctx.argmax(row_va, self.s.argmax_out, self.vocab as i32)
                    .map_err(|e| anyhow!("db argmax: {e}"))?;
                let mut tok = [0i32; 1];
                self.ctx.copy_d2h(as_bytes_mut(&mut tok), self.s.argmax_out)
                    .map_err(|e| anyhow!("db d2h argmax: {e}"))?;
                nexts.push(tok[0] as u32);
            }
            Ok((nexts, Vec::new()))
        }
    }

    pub fn debug_layers(&mut self, token: u32, pos: usize, n_layers: usize) -> Result<Vec<f32>> {
        self.forward_layers(token, pos, Some(n_layers), 0)?;
        let mut v = vec![0f32; self.cfg.n_embd];
        self.ctx.copy_d2h(as_bytes_mut(&mut v), self.s.x).map_err(|e| anyhow!("d2h debug: {e}"))?;
        Ok(v)
    }
}
