//! Engine GPU decode MoE (dipakai bin `gpu_decode` dan server `pascal-inferd`).
//! Model MoE full-attention dan hibrida (SSM/DeltaNet, qwen4exp).
//! Jalur: bobot non-expert resident di VRAM, expert cache LRU di VRAM, decode M=1
//! memakai kernel dp4a Q8_1 + attention paged Q8_0.
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc::{self, Sender, Receiver};
use std::time::Instant;

use anyhow::{anyhow, bail, Context as _, Result};
use pascal_gguf::{GgmlType, GgufSet, TensorRef};
use pascal_kernels_ffi::{AttnBatchParamsRaw, Context, DevRef, KvQBatchParamsRaw, KvViewRaw, PinnedHost, RopeBatchParamsRaw, RopeParamsRaw, SsmBatchParamsRaw, SsmParamsRaw};
use crate::config::MoeConfig;

const PAGE_TOKENS: usize = 32;
const MOE_PREFILL_CHUNK: usize = 4;

extern "C" {
    fn pascal_cpu_quantize_q8k(x: *const f32, k: i32, out: *mut u8);
    fn pascal_cpu_q3k_matvec(n_rows: i32, k: i32, w: *const u8, xq: *const u8, y: *mut f32);
    fn pascal_cpu_q3k_ffn_tail(n_experts: i32, h: i32, n_ff: i32,
        gate_p: *const *const u8, up_p: *const *const u8, down_p: *const *const u8,
        x: *const f32, weights: *const f32, out: *mut f32);
    fn pascal_cpu_iq_ffn_tail(qgate: i32, qup: i32, qdown: i32,
        n_experts: i32, h: i32, n_ff: i32,
        gate_p: *const *const u8, up_p: *const *const u8, down_p: *const *const u8,
        x: *const f32, weights: *const f32, out: *mut f32);
}

// Job CPU tail untuk satu layer: pointer slice expert + bobot router + xnorm.
// Pointer disimpan sebagai usize agar bisa dikirim lintas thread (mmap GGUF
// tetap hidup sepanjang proses).
struct CpuTailJob {
    h: usize,
    n_ff: usize,
    scale: f32,
    qgate: i32,
    qup: i32,
    qdown: i32,
    slices: Vec<[usize; 3]>,
    weights: Vec<f32>,
    x: Vec<f32>,
}

struct CpuTailMsg {
    job: CpuTailJob,
    reply: Sender<Vec<f32>>,
}

struct CpuTailPool {
    tx: Sender<CpuTailMsg>,
}

impl CpuTailPool {
    fn new() -> Self {
        let (tx, rx): (Sender<CpuTailMsg>, Receiver<CpuTailMsg>) = mpsc::channel();
        std::thread::Builder::new().name("pascal-cpu-tail".into()).spawn(move || {
            // Turunkan prioritas thread CPU tail agar main thread (peluncur kernel GPU)
            // tidak kelaparan saat 4 thread OpenMP aktif; anak OpenMP mewarisi nice ini.
            if let Some(n) = std::env::var("PASCAL_CPU_NICE").ok().and_then(|v| v.parse::<i32>().ok()) {
                if n > 0 {
                    let tid = unsafe { libc::syscall(libc::SYS_gettid) };
                    unsafe { libc::setpriority(libc::PRIO_PROCESS, tid as libc::id_t, n); }
                }
            }
            // Thread persisten: tim OpenMP dibuat sekali lalu dipakai ulang tiap layer.
            for msg in rx {
                let out = run_cpu_tail(&msg.job);
                let _ = msg.reply.send(out);
            }
        }).expect("spawn cpu tail worker");
        Self { tx }
    }
    fn submit(&self, job: CpuTailJob) -> Receiver<Vec<f32>> {
        let (rtx, rrx) = mpsc::channel();
        self.tx.send(CpuTailMsg { job, reply: rtx }).expect("cpu tail worker mati");
        rrx
    }
}

pub static TAIL_COMPUTE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P_LAUNCH_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P_RECV_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P_SYNC_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P_UPBUF_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P_ATTN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P_ROUTER_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P3_PRE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P3_LIN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P3_TOP_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P3_D2H_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P3_SX_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P4_RPROJ_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P4_RSSM_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P4_ROUT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P4_APROJ_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P4_ACORE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static P4_AOUT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn run_cpu_tail(job: &CpuTailJob) -> Vec<f32> {
    let n = job.slices.len();
    let mut out = vec![0f32; job.h];
    if n == 0 { return out; }
    let gate: Vec<*const u8> = job.slices.iter().map(|s| s[0] as *const u8).collect();
    let up: Vec<*const u8> = job.slices.iter().map(|s| s[1] as *const u8).collect();
    let down: Vec<*const u8> = job.slices.iter().map(|s| s[2] as *const u8).collect();
    let mut w = job.weights.clone();
    for v in w.iter_mut() { *v *= job.scale; }
    let t = Instant::now();
    unsafe {
        if job.qgate == 11 && job.qup == 11 && job.qdown == 11 {
            pascal_cpu_q3k_ffn_tail(n as i32, job.h as i32, job.n_ff as i32,
                gate.as_ptr(), up.as_ptr(), down.as_ptr(),
                job.x.as_ptr(), w.as_ptr(), out.as_mut_ptr());
        } else {
            pascal_cpu_iq_ffn_tail(job.qgate, job.qup, job.qdown, n as i32, job.h as i32, job.n_ff as i32,
                gate.as_ptr(), up.as_ptr(), down.as_ptr(),
                job.x.as_ptr(), w.as_ptr(), out.as_mut_ptr());
        }
    }
    TAIL_COMPUTE_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    out
}

struct MmapFile { ptr: *mut c_void, len: usize }
impl MmapFile {
    fn open(file: &File) -> Result<Self> {
        let len = file.metadata()?.len() as usize;
        if len == 0 { bail!("mmap file kosong"); }
        let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_PRIVATE, file.as_raw_fd(), 0) };
        if p == libc::MAP_FAILED { bail!("mmap gagal: {}", std::io::Error::last_os_error()); }
        Ok(Self { ptr: p, len })
    }
}
impl Drop for MmapFile {
    fn drop(&mut self) { unsafe { libc::munmap(self.ptr, self.len); } }
}

fn as_bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn qcode(t: GgmlType) -> Result<i32> {
    Ok(match t {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
        GgmlType::Q4_0 => 2,
        GgmlType::Q5_0 => 6,
        GgmlType::MXFP4 => 39,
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
        other => bail!("tipe {other:?} belum didukung kernel GPU"),
    })
}

fn align256(x: usize) -> usize { (x + 255) & !255 }

/// qtype yang didukung jalur matvec dp4a (pascal_linear_quant_q8_1).
fn dp4a_ok(qt: i32) -> bool {
    matches!(qt, 2 | 6 | 8 | 10 | 11 | 12 | 13 | 14 | 16 | 17 | 18 | 21 | 22 | 23 | 29 | 39)
}

struct QMat {
    va: u64,
    qtype: i32,
    n_out: usize,
    k: usize,
    _bytes: usize,
}

struct F32Vec {
    va: u64,
    n: usize,
    _bytes: usize,
}

struct ExpMeta {
    file: File,
    base: u64,
    map: MmapFile,
    qtype: i32,
    k: usize,
    n_out: usize,
    n_expert: usize,
    slice_bytes: usize,
    /// Jarak antar-slice expert (== slice_bytes kecuali fused gate_up).
    stride: usize,
    /// Offset paruh di dalam slice fused (0 = gate, slice_bytes = up).
    part_off: usize,
}

impl ExpMeta {
    fn slice_ptr(&self, e: usize) -> *const u8 {
        unsafe { (self.map.ptr as *const u8).add(self.base as usize + self.part_off + e * self.stride) }
    }
    fn open(set: &GgufSet, name: &str, n_expert: usize) -> Result<Self> {
        let t = set.tensor(name).ok_or_else(|| anyhow!("tensor {name} tidak ada"))?;
        let (file, base) = set.tensor_file(t)?;
        let qtype = qcode(t.info.dtype)?;
        if t.info.dims.len() != 3 {
            bail!("{name}: dims {:?} bukan 3D", t.info.dims);
        }
        let k = t.info.dims[0] as usize;
        let n_out = t.info.dims[1] as usize;
        if t.info.dims[2] as usize != n_expert {
            bail!("{name}: n_expert {} != {}", t.info.dims[2], n_expert);
        }
        let total = t.info.nbytes() as usize;
        if total % n_expert != 0 {
            bail!("{name}: nbytes {total} tidak habis dibagi n_expert {n_expert}");
        }
        let map = MmapFile::open(&file)?;
        Ok(Self { file, base, map, qtype, k, n_out, n_expert, slice_bytes: total / n_expert, stride: total / n_expert, part_off: 0 })
    }

    /// Varian FFN dense 2D sebagai satu expert (n_expert=1).
    fn open_dense(set: &GgufSet, name: &str) -> Result<Self> {
        let t = set.tensor(name).ok_or_else(|| anyhow!("tensor {name} tidak ada"))?;
        let (file, base) = set.tensor_file(t)?;
        let qtype = qcode(t.info.dtype)?;
        if t.info.dims.len() != 2 {
            bail!("{name}: dims {:?} bukan 2D untuk FFN dense", t.info.dims);
        }
        let k = t.info.dims[0] as usize;
        let n_out = t.info.dims[1] as usize;
        let total = t.info.nbytes() as usize;
        let map = MmapFile::open(&file)?;
        Ok(Self { file, base, map, qtype, k, n_out, n_expert: 1, slice_bytes: total, stride: total, part_off: 0 })
    }

    /// Bagian (gate=0/up=1) dari tensor fused `ffn_gate_up_exps` gemma4:
    /// layout per expert [gate rows ; up rows] sepanjang dim1.
    fn open_fused_part(set: &GgufSet, name: &str, n_expert: usize, part: usize) -> Result<Self> {
        let t = set.tensor(name).ok_or_else(|| anyhow!("tensor {name} tidak ada"))?;
        let (file, base) = set.tensor_file(t)?;
        let qtype = qcode(t.info.dtype)?;
        if t.info.dims.len() != 3 {
            bail!("{name}: dims {:?} bukan 3D", t.info.dims);
        }
        let k = t.info.dims[0] as usize;
        let n_out_full = t.info.dims[1] as usize;
        if t.info.dims[2] as usize != n_expert || n_out_full % 2 != 0 {
            bail!("{name}: dims {:?} tak terduga untuk fused gate_up", t.info.dims);
        }
        let total = t.info.nbytes() as usize;
        if total % n_expert != 0 {
            bail!("{name}: nbytes {total} tidak habis dibagi n_expert {n_expert}");
        }
        let stride = total / n_expert;
        if stride % 2 != 0 {
            bail!("{name}: slice fused ganjil ({stride})");
        }
        let half = stride / 2;
        let map = MmapFile::open(&file)?;
        Ok(Self { file, base, map, qtype, k, n_out: n_out_full / 2, n_expert,
                   slice_bytes: half, stride, part_off: part * half })
    }
}

/// Cabang FFN dense paralel MoE (gemma4): gate/up/down 2D + post-norm-1.
struct DenseBranch {
    gate: QMat,
    up: QMat,
    down: QMat,
    post_norm_1: F32Vec,
}

/// Bias expert F32 per layer (gpt-oss): slice kontigu per expert dari mmap.
struct BiasMeta {
    map: MmapFile,
    base: u64,
    slice_elems: usize,
}

impl BiasMeta {
    fn slice_ptr(&self, e: usize) -> *const f32 {
        unsafe { (self.map.ptr as *const f32).add((self.base as usize / 4) + e * self.slice_elems) }
    }
    fn open(set: &GgufSet, name: &str, n_expert: usize, expected_elems: usize) -> Result<Self> {
        let t = set.tensor(name).ok_or_else(|| anyhow!("tensor {name} tidak ada"))?;
        let (file, base) = set.tensor_file(t)?;
        if t.info.dims.len() != 2 || t.info.dims[0] as usize != expected_elems || t.info.dims[1] as usize != n_expert {
            bail!("{name}: dims {:?} tak terduga", t.info.dims);
        }
        if t.info.dtype != GgmlType::F32 {
            bail!("{name}: dtype {:?} bukan F32", t.info.dtype);
        }
        Ok(Self { map: MmapFile::open(&file)?, base, slice_elems: expected_elems })
    }
}

/// Shared expert satu layer (bobot terkuantisasi + gating F32 host).
struct Shexp {
    gate: QMat,
    up: QMat,
    down: QMat,
    gate_inp_host: Vec<f32>,
}

/// Bobot blok recurrent Gated DeltaNet + state per slot (saat ini 1 slot).
struct SsmWeights {
    qkv: QMat,      // attn_qkv [conv_channels, h]
    gate: QMat,     // attn_gate [inner, h]
    beta: QMat,     // F32 [n_v_heads, h]
    alpha: QMat,    // F32 [n_v_heads, h]
    conv1d: F32Vec, // [conv_channels * conv_k]
    dt_bias: F32Vec,// [n_v_heads]
    a: F32Vec,      // [n_v_heads]
    norm: F32Vec,   // [state_dim]
    out: QMat,      // ssm_out [h, inner]
    conv_state: u64,
    rec_state: u64,
    /// attn_qkv dan attn_gate adalah dua rentang baris dari SATU tensor
    /// attn_qkv_gate (satu matvec gabungan di jalur decode).
    fused_qkv: bool,
    /// beta dan alpha berurutan dalam satu alokasi (satu gemv gabungan).
    fused_ba: bool,
}

/// Mixer hyper-connection satu blok (qwen4exp): norm per-stream + down/up.
struct HcMixer {
    norm: F32Vec,
    down: QMat, // block: Q8_0 dp4a [lr(+hc), wide]; head: F32 gemv [lr, wide]
    up: QMat,   // block: Q8_0 dp4a [wide, lr];       head: F32 gemv [wide, lr]
}

/// Bobot PLE (qwen4exp, satu layer): key/value BF16->F32 resident untuk gemv.
struct PleWeights {
    key: QMat,
    value: QMat,
    norm_key_host: Vec<f32>,
    norm_query_host: Vec<f32>,
    norm_conv_host: Vec<f32>,
    conv_host: Vec<f32>,
}

/// Tabel n-gram PLE (per_layer_token_embd): akses baris acak via pread.
struct PleTable {
    file: File,
    base: u64,
    row_bytes: usize,
}

/// State PLE antar-token: history konvolusi (host) + token-token sebelumnya.
struct PleState {
    conv_hist: Vec<f32>,
    prev_plus1: Vec<u32>,
}

struct QsaWeights {
    q_proj: QMat,
    k_proj: QMat,
    q_norm_host: Vec<f32>,
    k_norm_host: Vec<f32>,
    idx_block: usize,
    dense_limit: usize,
}
struct QsaScratch {
    kraw: u64,
    qraw: u64,
    sel_ids: u64,
    cap_ids: usize,
}
struct QsaModel {
    heads: usize,
    dim: usize,
    top_k: usize,
    scratch: QsaScratch,
}
struct QsaLayerState {
    acc: Vec<f32>,
    cnt: usize,
    pool: Vec<f32>,
}
struct QsaSlotState {
    layers: Vec<Option<QsaLayerState>>,
}

/// Mixer shortconv LFM: in_proj [3h], conv1d kedalaman F32, out_proj.
struct ShortConvWeights {
    in_proj: QMat,
    conv_w: u64,
    out_proj: QMat,
    kernel: usize,
}

struct GpuLayer {
    attn_norm: F32Vec,
    ffn_norm: F32Vec,
    q_norm: Option<F32Vec>,
    k_norm: Option<F32Vec>,
    router: QMat,
    wq: QMat,
    wk: QMat,
    wv: QMat,
    wo: QMat,
    /// Matrix qkv gabungan kontinu [q_dim+2*kv_dim, h] (0 = tidak terpakai).
    qkv_single: u64,
    /// Gate output atensi per-head terpisah (spark2_5); None pada arsitektur lain.
    attn_gate: Option<QMat>,
    gate: ExpMeta,
    up: ExpMeta,
    down: ExpMeta,
    shexp: Option<Shexp>,
    k_pages_va: u64,
    v_pages_va: u64,
    k_table_va: u64,
    v_table_va: u64,
    page_bytes: usize,
    n_pages: usize,
    recurrent: Option<SsmWeights>,
    shortconv: Option<ShortConvWeights>,
    post_attn_norm: Option<F32Vec>,
    post_ffn_norm: Option<F32Vec>,
    hc: Option<[HcMixer; 2]>,
    ple: Option<PleWeights>,
    qsa: Option<QsaWeights>,
    /// Cabang dense paralel (gemma4); None pada arsitektur lain.
    dense_branch: Option<DenseBranch>,
    moe_pre_norm: Option<F32Vec>,
    moe_post_norm: Option<F32Vec>,
    router_scale: Option<F32Vec>,
    down_scale: Option<Vec<f32>>,
    out_scale: f32,
    v_from_k: bool,
    v_norm: bool,
    q_bias: Option<F32Vec>,
    k_bias: Option<F32Vec>,
    v_bias: Option<F32Vec>,
    o_bias: Option<F32Vec>,
    router_bias: Option<F32Vec>,
    /// Bias seleksi expert `exp_probs_b.bias` (LFM2MoE/DeepSeek): ditambahkan
    /// ke probabilitas sigmoid HANYA untuk pemilihan top-k (mode kernel 2).
    exp_probs_b: Option<F32Vec>,
    /// Layer FFN dense murni di dalam model MoE hibrid (leading dense
    /// LFM2MoE): lebar FFN = cfg.n_ff (bukan n_ff_expert), tanpa router
    /// top-k; dieksekusi sebagai satu FFN dense (lihat ffn_launch).
    dense_ffn_only: bool,
    attn_sinks: Option<F32Vec>,
    gate_bias: Option<BiasMeta>,
    up_bias: Option<BiasMeta>,
    down_bias: Option<BiasMeta>,
}

#[derive(Clone, Copy)]
struct Scratch {
    x: u64,
    xnorm: u64,
    xq: u64,
    q: u64,
    k: u64,
    v: u64,
    attn: u64,
    attn_q8: u64,
    proj: u64,
    router_logits: u64,
    router_idx: u64,
    router_w: u64,
    gate_out: u64,
    up_out: u64,
    gated: u64,
    gated_q8: u64,
    down_partial: u64,
    sx_gate: u64,
    sx_up: u64,
    sx_gated: u64,
    sx_gated_q8: u64,
    ffn_out: u64,
    ffn_cpu: u64,
    logits: u64,
    inv_freq: u64,
    inv_freq_swa: u64,
    exp_table: u64,
    gated_table: u64,
    q_full: u64,
    gate_q: u64,
    ssm_qkv: u64,
    ssm_z: u64,
    ssm_y: u64,
    ssm_y_q8: u64,
    conv_in: u64,
    conv_y: u64,
    conv_y_q8: u64,
    ssm_beta: u64,
    ssm_alpha: u64,
    xhc: u64,
    xn: u64,
    hc_li: u64,
    hc_lo: u64,
    hc_gate: u64,
    hc_inj: u64,
    xq_wide: u64,
    ple_emb: u64,
    ple_key: u64,
    ple_value: u64,
    xdnorm: u64,
    xdense: u64,
    rx: u64,
    ones: u64,
    inv_freq_prop: u64,
    dgate: u64,
    dup: u64,
    dgated: u64,
    dgated_q8: u64,
    bias_buf: u64,
}

#[derive(Clone, Debug)]
struct CacheEntry {
    key: (u16, u16),
    off: usize,
    size: usize,
    last: u64,
    freq: u32,
}

pub struct ExpertCache {
    base: u64,
    pub capacity: usize,
    entries: Vec<CacheEntry>,
    index: HashMap<(u16, u16), usize>,
    free: Vec<(usize, usize)>,
    clock: u64,
    pub hits: u64,
    pub misses: u64,
}

impl ExpertCache {
    fn new(base: u64, capacity: usize) -> Self {
        Self { base, capacity, entries: Vec::new(), index: HashMap::new(), free: vec![(0, capacity)], clock: 0, hits: 0, misses: 0 }
    }
    pub fn len(&self) -> usize { self.entries.len() }
    fn free_bytes(&self) -> usize { self.free.iter().map(|x| x.1).sum() }
    fn find(&self, key: (u16, u16)) -> Option<usize> {
        self.index.get(&key).copied()
    }
    fn contains(&self, key: (u16, u16)) -> bool { self.find(key).is_some() }
    fn bump_freq(&mut self, key: (u16, u16), f: u32) {
        if let Some(i) = self.find(key) { if f > self.entries[i].freq { self.entries[i].freq = f; } }
    }
    fn touch(&mut self, key: (u16, u16)) -> Option<usize> {
        let idx = self.find(key)?;
        self.clock += 1;
        self.entries[idx].last = self.clock;
        self.entries[idx].freq = self.entries[idx].freq.saturating_add(1);
        Some(self.entries[idx].off)
    }
    fn coalesce_free(&mut self) {
        self.free.sort_unstable_by_key(|x| x.0);
        let mut out: Vec<(usize, usize)> = Vec::with_capacity(self.free.len());
        for (off, sz) in self.free.drain(..) {
            if sz == 0 { continue; }
            if let Some(last) = out.last_mut() {
                if last.0 + last.1 == off { last.1 += sz; continue; }
            }
            out.push((off, sz));
        }
        self.free = out;
    }
    fn take_space(&mut self, size: usize, protect: &std::collections::HashSet<(u16, u16)>) -> Result<usize, String> {
        loop {
            let best = (0..self.free.len()).filter(|&i| self.free[i].1 >= size)
                .min_by_key(|&i| self.free[i].1);
            if let Some(bi) = best {
                let (off, sz) = self.free.swap_remove(bi);
                if sz > size {
                    self.free.push((off + size, sz - size));
                    self.coalesce_free();
                }
                return Ok(off);
            }
            if self.entries.is_empty() {
                return Err(format!("pool expert {} byte tidak cukup untuk slot {} byte", self.capacity, size));
            }
            // Jangan usir entry yang VA-nya sedang dipegang panggilan ini
            // (out[] ensure_experts): mengusirnya lalu memakai ulang ruangnya
            // membuat expert awal membaca bobot expert lain (korupsi).
            let victim = (0..self.entries.len())
                .filter(|&i| !protect.contains(&self.entries[i].key))
                .min_by_key(|&i| (self.entries[i].freq, self.entries[i].last))
                .ok_or_else(|| "semua entry pool terkunci panggilan ini; tidak ada korban eviction".to_string())?;
            let e = self.entries.swap_remove(victim);
            self.index.remove(&e.key);
            if victim < self.entries.len() {
                self.index.insert(self.entries[victim].key, victim);
            }
            self.free.push((e.off, e.size));
            self.coalesce_free();
        }
    }
    fn allocate(&mut self, key: (u16, u16), size: usize, protect: &std::collections::HashSet<(u16, u16)>) -> Result<usize, String> {
        self.clock += 1;
        let off = self.take_space(size, protect)?;
        let idx = self.entries.len();
        self.entries.push(CacheEntry { key, off, size, last: self.clock, freq: 1 });
        let prev = self.index.insert(key, idx);
        debug_assert!(prev.is_none(), "allocate key sudah ada: {key:?}");
        Ok(off)
    }
}

/// Pekerjaan FFN yang sudah diluncurkan (GPU) tapi belum selesai (CPU tail).
struct FfnPending {
    rx: Option<std::sync::mpsc::Receiver<Vec<f32>>>,
    gpu_n: usize,
    ns: usize,
    scale: f32,
    out_va: u64,
    t_ffn: std::time::Instant,
    load: f64,
    sx: f64,
    job: f64,
}

/// Waktu profil badan FFN (dipakai akumulator prof pemanggil).
struct FfnTimes {
    load: f64,
    sx: f64,
    job: f64,
    ffn: f64,
}

/// Buffer batched untuk continuous batching (M = jumlah slot, layout [M][...]).
#[derive(Clone, Copy)]
struct BatchScratch {
    bx: u64,
    bxnorm: u64,
    bidx: u64,
    brw: u64,
    bxq: u64,
    bxhc: u64,
    bxn: u64,
    bxq_wide: u64,
    bhc_li: u64,
    bhc_lo: u64,
    bxq_lo: u64,
    bhc_gate: u64,
    bhc_inj: u64,
    bqkv: u64,
    bz: u64,
    by: u64,
    by_q8: u64,
    bbeta: u64,
    balpha: u64,
    bqfull: u64,
    bq: u64,
    bk: u64,
    bv: u64,
    battn: u64,
    battn_q8: u64,
    conv_in: u64,
    conv_y: u64,
    conv_y_q8: u64,
    bgate_q: u64,
    bproj: u64,
    brouter_logits: u64,
    blogits: u64,
    // grouped expert FFN
    gact: u64,
    gout: u64,
    gup: u64,
    ggated: u64,
    ggated_q8: u64,
    gdown: u64,
    gdown_b: u64,
    gw: u64,
    gidx_src: u64,
    gidx_dst: u64,
    bsx_gate: u64,
    bsx_up: u64,
    bsx_gated: u64,
    bsx_gated_q8: u64,
    bsx_down: u64,
    brx: u64,
    bdnorm: u64,
    bdense: u64,
    bd_gate: u64,
    bd_up: u64,
    bd_gated: u64,
    bd_gated_q8: u64,
}

/// State satu sesi decode: tabel KV per layer, state SSM per layer
/// recurrent (urutan kemunculan), dan state PLE. Buffer scratch bersama
/// dipakai ulang antar-slot karena langkah decode berjalan sekuensial.
/// Blob state sesi hasil park_session (format: magic + halaman KV per
/// layer atensi [k,v] + state SSM conv/rec + state PLE host).
pub struct ParkedSession {
    data: Vec<u8>,
}

const PARK_MAGIC: &[u8; 8] = b"PSKP1\0\0\0";
const PARK_MAGIC2: &[u8; 8] = b"PSKP2\0\0\0";
const PARK_MAGIC_DENSE: &[u8; 8] = b"PDKP1\0\0\0";

impl ParkedSession {
    pub fn len(&self) -> usize { self.data.len() }
    pub fn is_empty(&self) -> bool { self.data.is_empty() }
    pub fn as_slice(&self) -> &[u8] { &self.data }
    pub fn from_data(data: Vec<u8>) -> Self { Self { data } }
    pub fn save(&self, path: &Path) -> Result<()> {
        std::fs::write(path, &self.data).map_err(|e| anyhow!("tulis park {path:?}: {e}"))?;
        Ok(())
    }
    pub fn load(path: &Path) -> Result<Self> {
        let data = std::fs::read(path).map_err(|e| anyhow!("baca park {path:?}: {e}"))?;
        if !data.starts_with(PARK_MAGIC) && !data.starts_with(PARK_MAGIC2)
            && !data.starts_with(PARK_MAGIC_DENSE) {
            bail!("berkas park {path:?} tidak valid (magic)");
        }
        Ok(Self { data })
    }
}

struct SessionState {
    kv_k_tab: Vec<u64>,
    kv_v_tab: Vec<u64>,
    ssm_conv: Vec<u64>,
    ssm_rec: Vec<u64>,
    conv_state: Vec<u64>,
    ple: Option<PleState>,
    qsa: Option<RefCell<QsaSlotState>>,
}

/// Toggle diagnostik: lewati layer tertentu (daftar indeks koma).
/// PERINGATAN: continue di tengah loop membuat rec_ord tidak sinkron
/// untuk model recurrent — hanya untuk isolasi bug per-layer.
fn spark_skip_layer(li: usize) -> bool {
    match std::env::var("PASCAL_SPARK_SKIP_LAYERS") {
        Ok(v) => v.split(',').filter_map(|x| x.trim().parse::<usize>().ok()).any(|x| x == li),
        Err(_) => false,
    }
}

pub struct GpuModel {
    ctx: Arc<Context>,
    pub cfg: MoeConfig,
    nudged: bool,
    layers: Vec<GpuLayer>,
    output_norm: F32Vec,
    head: QMat,
    embed_file: File,
    embed_base: u64,
    embed_row_bytes: usize,
    embed_dtype: GgmlType,
    embed_h: usize,
    pub vocab: usize,
    hc_head: Option<HcMixer>,
    ple_table: Option<PleTable>,
    sessions: Vec<SessionState>,
    batch: Option<BatchScratch>,
    batch_cap: usize,
    scratch: Scratch,
    pub cache: ExpertCache,
    pub counts: std::collections::HashMap<(u16, u16), u32>,
    page_va_misc: Vec<u64>,
    pinned: PinnedHost,
    pub profile: bool,
    pub prof: [f64; 9],
    pub prof_b: [f64; 12],
    want_logits: bool,
    logits_buf: Vec<f32>,
    qsa: Option<QsaModel>,
    ssm_ptrs: Vec<(u64, u64)>,
    kv_ptrs: Vec<(u64, u64)>,
    conv_ord: Vec<Option<usize>>,
    pub t_read: f64,
    pub t_dma: f64,
    pub t_cpu: f64,
    pub t_fill: f64,
    cpu_pool: CpuTailPool,
    rope_dim_prop: usize,
}

fn load_bytes(ctx: &Context, bytes: &[u8]) -> Result<u64> {
    let va = ctx.malloc(bytes.len() as u64).map_err(|e| anyhow!("malloc {}: {e}", bytes.len()))?;
    ctx.copy_h2d(va, bytes).map_err(|e| anyhow!("copy_h2d: {e}"))?;
    Ok(va)
}

fn load_qmat(ctx: &Context, set: &GgufSet, name: &str) -> Result<QMat> {
    let t = set.tensor(name).ok_or_else(|| anyhow!("tensor {name} tidak ada"))?;
    let qtype = qcode(t.info.dtype)?;
    if t.info.dims.len() != 2 { bail!("{name}: dims {:?} bukan 2D", t.info.dims); }
    let k = t.info.dims[0] as usize;
    let n_out = t.info.dims[1] as usize;
    let bytes = set.read_tensor(t).map_err(|e| anyhow!("baca {name}: {e}"))?;
    let va = load_bytes(ctx, &bytes)?;
    Ok(QMat { va, qtype, n_out, k, _bytes: bytes.len() })
}

fn load_f32vec(ctx: &Context, set: &GgufSet, name: &str) -> Result<F32Vec> {
    let t = set.tensor(name).ok_or_else(|| anyhow!("tensor {name} tidak ada"))?;
    if t.info.dtype != GgmlType::F32 { bail!("{name}: dtype {:?} bukan F32", t.info.dtype); }
    let n = t.info.n_elements() as usize;
    let bytes = set.read_tensor(t).map_err(|e| anyhow!("baca {name}: {e}"))?;
    let va = load_bytes(ctx, &bytes)?;
    Ok(F32Vec { va, n, _bytes: bytes.len() })
}

fn dummy_f32vec() -> F32Vec { F32Vec { va: 0, n: 0, _bytes: 0 } }

/// Muat baris [row_start, row_end) dari tensor 2D terkuantisasi (split fused).
fn load_qmat_rows(ctx: &Context, set: &GgufSet, name: &str, row_start: usize, row_end: usize) -> Result<QMat> {
    let t = set.tensor(name).ok_or_else(|| anyhow!("tensor {name} tidak ada"))?;
    if t.info.dims.len() != 2 { bail!("{name}: dims {:?} bukan 2D", t.info.dims); }
    let k = t.info.dims[0] as usize;
    let n_out = t.info.dims[1] as usize;
    if row_end > n_out || row_start >= row_end { bail!("{name}: rentang baris {row_start}..{row_end} di luar {n_out}"); }
    let bytes = set.read_tensor(t).map_err(|e| anyhow!("baca {name}: {e}"))?;
    let rb = bytes.len() / n_out;
    let slice = &bytes[row_start * rb..row_end * rb];
    let va = load_bytes(ctx, slice)?;
    Ok(QMat { va, qtype: qcode(t.info.dtype)?, n_out: row_end - row_start, k, _bytes: slice.len() })
}

/// Muat tensor BF16/F16/F32 sebagai F32 resident di VRAM (qtype 0, jalur gemv_f32).
fn load_qmat_f32(ctx: &Context, set: &GgufSet, name: &str) -> Result<QMat> {
    let t = set.tensor(name).ok_or_else(|| anyhow!("tensor {name} tidak ada"))?;
    if t.info.dims.len() != 2 { bail!("{name}: dims {:?} bukan 2D", t.info.dims); }
    if !matches!(t.info.dtype, GgmlType::BF16 | GgmlType::F16 | GgmlType::F32) {
        bail!("{name}: dtype {:?} tidak bisa dimuat sbg f32", t.info.dtype);
    }
    let k = t.info.dims[0] as usize;
    let n_out = t.info.dims[1] as usize;
    let raw = set.read_tensor(t).map_err(|e| anyhow!("baca {name}: {e}"))?;
    let mut f = vec![0f32; k * n_out];
    pascal_quant::dequant_to_f32(t.info.dtype, &raw, k * n_out, &mut f)
        .map_err(|e| anyhow!("dequant {name}: {e}"))?;
    let va = load_bytes(ctx, as_bytes(&f))?;
    Ok(QMat { va, qtype: 0, n_out, k, _bytes: raw.len() })
}

/// Seperti load_qmat, tapi tensor BF16/F16 dimuat sebagai F32 (qtype 0).
fn load_qmat_or_f32(ctx: &Context, set: &GgufSet, name: &str) -> Result<QMat> {
    let t = set.tensor(name).ok_or_else(|| anyhow!("tensor {name} tidak ada"))?;
    if matches!(t.info.dtype, GgmlType::BF16 | GgmlType::F16) {
        load_qmat_f32(ctx, set, name)
    } else {
        load_qmat(ctx, set, name)
    }
}

/// Vektor f32 host dari tensor F32/BF16/F16 (untuk norm PLE dsb).
fn load_f32_host(set: &GgufSet, name: &str) -> Result<Vec<f32>> {
    let t = set.tensor(name).ok_or_else(|| anyhow!("tensor {name} tidak ada"))?;
    let raw = set.read_tensor(t).map_err(|e| anyhow!("baca {name}: {e}"))?;
    let n = t.info.n_elements() as usize;
    let mut f = vec![0f32; n];
    pascal_quant::dequant_to_f32(t.info.dtype, &raw, n, &mut f)
        .map_err(|e| anyhow!("dequant {name}: {e}"))?;
    Ok(f)
}

/// Muat tensor 2D (ssm_beta/ssm_alpha terpisah) sebagai QMat F32 resident
/// via dekuantisasi host, dtype apa pun (file dense qwen35 menyimpannya F16).
fn load_qmat_as_f32(ctx: &Context, set: &GgufSet, name: &str) -> Result<QMat> {
    let t = set.tensor(name).ok_or_else(|| anyhow!("tensor {name} tidak ada"))?;
    if t.info.dims.len() != 2 {
        bail!("{name}: dims {:?} bukan 2D", t.info.dims);
    }
    let raw = set.read_tensor(t).map_err(|e| anyhow!("baca {name}: {e}"))?;
    let n = t.info.n_elements() as usize;
    let mut f = vec![0f32; n];
    pascal_quant::dequant_to_f32(t.info.dtype, &raw, n, &mut f)
        .map_err(|e| anyhow!("dequant {name}: {e}"))?;
    let va = load_bytes(ctx, as_bytes(&f))?;
    Ok(QMat {
        va,
        qtype: 0,
        n_out: t.info.dims[1] as usize,
        k: t.info.dims[0] as usize,
        _bytes: n * 4,
    })
}

/// Split ssm_beta_alpha BF16 [h, 2*nv] -> (beta, alpha) F32 resident.
fn load_beta_alpha(ctx: &Context, set: &GgufSet, name: &str, nv: usize, h: usize) -> Result<(QMat, QMat)> {
    let t = set.tensor(name).ok_or_else(|| anyhow!("tensor {name} tidak ada"))?;
    let raw = set.read_tensor(t).map_err(|e| anyhow!("baca {name}: {e}"))?;
    let n = t.info.n_elements() as usize;
    if n != 2 * nv * h { bail!("{name}: {n} elemen, harap {}", 2 * nv * h); }
    let mut f = vec![0f32; n];
    pascal_quant::dequant_to_f32(t.info.dtype, &raw, n, &mut f)
        .map_err(|e| anyhow!("dequant {name}: {e}"))?;
    let vb = load_bytes(ctx, as_bytes(&f))?;
    let va = vb + (nv * h * 4) as u64;
    Ok((QMat { va: vb, qtype: 0, n_out: nv, k: h, _bytes: nv * h * 4 },
        QMat { va, qtype: 0, n_out: nv, k: h, _bytes: nv * h * 4 }))
}

/// Muat satu mixer HC. `head=true`: down/up BF16->F32 dan down tanpa baris inject.
#[allow(clippy::too_many_arguments)]
fn load_hc_mixer(ctx: &Context, set: &GgufSet, norm_name: &str, down_name: &str, up_name: &str,
                 hc_count: usize, lr: usize, h: usize, head: bool) -> Result<HcMixer> {
    let wide = hc_count * h;
    let norm = load_f32vec(ctx, set, norm_name)?;
    if norm.n != wide { bail!("{norm_name}: {} != wide {wide}", norm.n); }
    let down = if head { load_qmat_f32(ctx, set, down_name)? } else { load_qmat(ctx, set, down_name)? };
    let up = if head { load_qmat_f32(ctx, set, up_name)? } else { load_qmat(ctx, set, up_name)? };
    let want_down_rows = lr + if head { 0 } else { hc_count };
    if (down.k, down.n_out) != (wide, want_down_rows) {
        bail!("{down_name}: {}/{} != {wide}/{want_down_rows}", down.k, down.n_out);
    }
    if (up.k, up.n_out) != (lr, wide) {
        bail!("{up_name}: {}/{} != {lr}/{wide}", up.k, up.n_out);
    }
    if !head {
        for q in [down.qtype, up.qtype] {
            if !dp4a_ok(q) { bail!("mixer HC {down_name}/{up_name}: qtype {q} tidak didukung dp4a"); }
        }
    }
    Ok(HcMixer { norm, down, up })
}

fn alloc_f32(ctx: &Context, n: usize) -> Result<u64> {
    let va = ctx.malloc((n * 4) as u64).map_err(|e| anyhow!("malloc f32 {n}: {e}"))?;
    Ok(va)
}

fn alloc_zero_f32(ctx: &Context, n: usize) -> Result<u64> {
    let bytes = n * 4;
    let va = ctx.malloc(bytes as u64).map_err(|e| anyhow!("malloc zero f32 {n}: {e}"))?;
    if bytes > 0 {
        ctx.memset_d8(va, 0, bytes as u64).map_err(|e| anyhow!("memset zero f32 {n}: {e}"))?;
    }
    Ok(va)
}

fn dummy_qmat() -> QMat { QMat { va: 0, qtype: 0, n_out: 0, k: 0, _bytes: 0 } }

impl GpuModel {
    /// Mode kernel router + normalisasi + VA bias untuk satu layer.
    /// Softmax: bias `ffn_gate_inp.bias` (gate_inp_b, bila ada) masuk logit
    /// sebelum softmax. Sigmoid: mode 2 bila ada `exp_probs_b` (bias seleksi
    /// pasca-sigmoid), mode 1 polos bila tidak. Normalisasi selalu aktif
    /// (norm_w=true di llama.cpp untuk LFM; setara jalur CPU
    /// `router_topk(normalize = gating != SoftmaxWeight)`).
    fn router_mode(&self, li: usize) -> (i32, bool, u64) {
        let l = &self.layers[li];
        match self.cfg.gating {
            crate::config::GatingFunc::Sigmoid => match &l.exp_probs_b {
                Some(b) => (2, true, b.va),
                None => (1, true, 0),
            },
            _ => (0, true, l.router_bias.as_ref().map(|v| v.va).unwrap_or(0)),
        }
    }

    pub fn open(path: &Path, max_ctx: usize, cache_mb: usize) -> Result<Self> {
        let n_slots: usize = std::env::var("PASCAL_SLOTS").ok()
            .and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
        Self::open_with_slots(path, max_ctx, cache_mb, n_slots)
    }

    pub fn open_with_slots(path: &Path, max_ctx: usize, cache_mb: usize, n_slots_want: usize) -> Result<Self> {
        let set = GgufSet::open(path).map_err(|e| anyhow!("buka gguf: {e}"))?;
        let cfg = MoeConfig::from_gguf(&set).map_err(|e| anyhow!("config: {e}"))?;
        // Shexp hanya butuh kernel matvec dp4a (qtype terkuantisasi, k_dim % 256).
        if let Some(ns) = cfg.n_ff_shexp {
            if ns % 32 != 0 { bail!("n_ff_shexp {ns} bukan kelipatan 32"); }
            if cfg.n_embd % 256 != 0 { bail!("shexp butuh n_embd kelipatan 256, dapat {}", cfg.n_embd); }
        }
        if cfg.gating != crate::config::GatingFunc::Softmax
            && cfg.gating != crate::config::GatingFunc::Sigmoid {
            bail!("gating {:?} belum didukung di jalur GPU (baru Softmax/Sigmoid)", cfg.gating);
        }
        let ctx = Context::new().map_err(|e| anyhow!("ctx: {e}"))?;
        let h = cfg.n_embd;
        let nv = cfg.n_heads;
        let nkv = cfg.n_kv_heads;
        let hd = cfg.head_dim;
        let q_dim = nv * hd;
        let kv_dim = nkv * hd;
        let n_ff = cfg.n_ff_expert;
        let ktop = cfg.n_expert_used;
        // +1 halaman cadangan: loop decode menulis pos = max_ctx (token ke-513)
        let n_pages = (max_ctx + PAGE_TOKENS) / PAGE_TOKENS;
        let page_bytes = PAGE_TOKENS * nkv * (hd / 32) * 34;

        let qsa_dense_limit: Option<usize> = cfg.qsa_top_k.and_then(|tk| {
            let mut lim = usize::MAX;
            for i in 0..cfg.n_layers {
                let r = cfg.qsa_ratios.get(i).copied().unwrap_or(0);
                if r > 0 { lim = lim.min((tk / r + 1) * r - 1); }
            }
            if lim == usize::MAX { None } else { Some(lim) }
        });
        let qsa_active = qsa_dense_limit.map(|dl| max_ctx > dl).unwrap_or(false);
        if qsa_active {
            if cfg.qsa_heads == 0 || cfg.qsa_dim != 128 || cfg.qsa_top_k.is_none() {
                bail!("qwen4 sparse attention: geometri indexer tidak didukung (heads={}, dim={})", cfg.qsa_heads, cfg.qsa_dim);
            }
            let tk = cfg.qsa_top_k.unwrap();
            for i in 0..cfg.n_layers {
                let r = cfg.qsa_ratios.get(i).copied().unwrap_or(0);
                if r > 0 && (tk % r != 0) {
                    bail!("qwen4 sparse attention: top_k {tk} tidak habis dibagi idx_block {r}");
                }
            }
        }
        let (hc_count, hc_lr, wide_hc) = match cfg.hc {
            Some(c) => (c.count, c.low_rank, c.count * h),
            None => (0, 0, 0),
        };
        // LFM2MoE menamai norm akhir `token_embd_norm.weight` (llama.cpp
        // OUTPUT_NORM_LFM2); arsitektur lain memakai `output_norm.weight`.
        let output_norm = if cfg.hc.is_some() { dummy_f32vec() } else if set.tensor("output_norm.weight").is_some() {
            load_f32vec(&ctx, &set, "output_norm.weight")?
        } else {
            load_f32vec(&ctx, &set, "token_embd_norm.weight")?
        };
        let head = match set.tensor("output.weight") {
            Some(_) => load_qmat(&ctx, &set, "output.weight")?,
            // Tied embeddings (qwen35 dense): head output memakai
            // token_embd yang layout dimensinya identik [embd, vocab].
            None => load_qmat(&ctx, &set, "token_embd.weight")?,
        };
        let hc_head = match cfg.hc {
            Some(c) => Some(load_hc_mixer(&ctx, &set, "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", c.count, c.low_rank, h, true)?),
            None => None,
        };
        let ple_table = match &cfg.ple {
            Some(pc) => {
                let t = set.tensor("per_layer_token_embd.weight")
                    .ok_or_else(|| anyhow!("per_layer_token_embd.weight tidak ada"))?.clone();
                if t.info.dims.len() != 2 || t.info.dims[0] as usize != pc.head_dim {
                    bail!("per_layer_token_embd: dims {:?} != [{}]", t.info.dims, pc.head_dim);
                }
                let (file, base) = set.tensor_file(&t)?;
                let row_bytes = (t.info.nbytes() as usize) / (t.info.dims[1] as usize);
                Some(PleTable { file, base, row_bytes })
            }
            None => None,
        };
        let embed_t = set.tensor("token_embd.weight").ok_or_else(|| anyhow!("token_embd.weight tidak ada"))?;
        let embed_dtype = embed_t.info.dtype;
        let embed_h = embed_t.info.dims[0] as usize;
        let vocab = embed_t.info.dims[1] as usize;
        let (embed_file, embed_base) = set.tensor_file(embed_t)?;
        let embed_row_bytes = (embed_t.info.nbytes() as usize) / vocab;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut max_slice = 0usize;
        let ssm_cfg = cfg.ssm;
        if let Some(sc) = ssm_cfg {
            if !sc.valid() { bail!("konfigurasi SSM tidak valid: {:?}", sc); }
            if sc.state_size > 128 { bail!("ssm.state_size {} > 128 belum didukung kernel", sc.state_size); }
            if sc.inner_size % 32 != 0 { bail!("ssm.inner_size {} bukan kelipatan 32", sc.inner_size); }
        }
        for i in 0..cfg.n_layers {
            let p = format!("blk.{i}.");
            let (attn_norm, ffn_norm) = if cfg.hc.is_some() {
                (dummy_f32vec(), dummy_f32vec())
            } else {
                let an = load_f32vec(&ctx, &set, &format!("{p}attn_norm.weight"))?;
                let fnn = if set.tensor(&format!("{p}ffn_norm.weight")).is_some() {
                    load_f32vec(&ctx, &set, &format!("{p}ffn_norm.weight"))?
                } else {
                    load_f32vec(&ctx, &set, &format!("{p}post_attention_norm.weight"))?
                };
                (an, fnn)
            };
            // Post-norm sandwich hanya arsitektur LFM; di qwen35moe tensor
            // post_attention_norm adalah norm pra-FFN (sudah dimuat sebagai
            // ffn_norm di atas) — menerapkannya lagi pasca-atensi merusak.
            let want_post_norms = (cfg.arch.starts_with("lfm") || cfg.arch == "gemma4")
                && std::env::var_os("PASCAL_GEMMA_NO_POSTNORM").is_none();
            let post_attn_norm = match set.tensor(&format!("{p}post_attention_norm.weight")) {
                _ if !want_post_norms => None,
                Some(_) => Some(load_f32vec(&ctx, &set, &format!("{p}post_attention_norm.weight"))?),
                None => None,
            };
            let post_ffn_norm = match set.tensor(&format!("{p}post_ffw_norm.weight")) {
                _ if !want_post_norms => None,
                Some(_) => Some(load_f32vec(&ctx, &set, &format!("{p}post_ffw_norm.weight"))?),
                None => None,
            };
            // Post norms opsional per-tensor (qwen35moe hanya punya
            // post_attention_norm); terapkan yang ada saja.
            if let Some(pn) = &post_attn_norm {
                if pn.n != h { bail!("layer {i}: post_attention_norm n {} != {h}", pn.n); }
            }
            if let Some(pn) = &post_ffn_norm {
                if pn.n != h { bail!("layer {i}: post_ffw_norm n {} != {h}", pn.n); }
            }
            let hc_mixers: Option<[HcMixer; 2]> = match cfg.hc {
                Some(c) => Some([
                    load_hc_mixer(&ctx, &set, &format!("{p}hc_attn_norm.weight"), &format!("{p}hc_attn_down_inject.weight"), &format!("{p}hc_attn_up.weight"), c.count, c.low_rank, h, false)?,
                    load_hc_mixer(&ctx, &set, &format!("{p}hc_ffn_norm.weight"), &format!("{p}hc_ffn_down_inject.weight"), &format!("{p}hc_ffn_up.weight"), c.count, c.low_rank, h, false)?,
                ]),
                None => None,
            };
            let ple_weights: Option<PleWeights> = match &cfg.ple {
                Some(pc) if pc.layer == i => {
                    let key = load_qmat_f32(&ctx, &set, &format!("{p}ple_key.weight"))?;
                    let value = load_qmat_f32(&ctx, &set, &format!("{p}ple_value.weight"))?;
                    let emb_w = pc.heads() * pc.head_dim;
                    if (key.k, key.n_out) != (emb_w, wide_hc) || (value.k, value.n_out) != (emb_w, h) {
                        bail!("layer {i}: bentuk PLE key {}/{} value {}/{} != {emb_w}/{wide_hc}, {emb_w}/{h}",
                            key.k, key.n_out, value.k, value.n_out);
                    }
                    let norm_key_host = load_f32_host(&set, &format!("{p}ple_norm_key.weight"))?;
                    let norm_query_host = load_f32_host(&set, &format!("{p}ple_norm_query.weight"))?;
                    let norm_conv_host = load_f32_host(&set, &format!("{p}ple_norm_conv.weight"))?;
                    let conv_host = load_f32_host(&set, &format!("{p}ple_conv1d.weight"))?;
                    if norm_key_host.len() != wide_hc || norm_query_host.len() != wide_hc
                        || norm_conv_host.len() != wide_hc || conv_host.len() != wide_hc * pc.kernel {
                        bail!("layer {i}: vektor PLE ukuran salah (wide={wide_hc}, kernel={})", pc.kernel);
                    }
                    Some(PleWeights { key, value, norm_key_host, norm_query_host, norm_conv_host, conv_host })
                }
                _ => None,
            };
            let dense_layer = cfg.is_dense_ffn
                || (i < cfg.n_leading_dense
                    && set.tensor(&format!("{p}ffn_gate_exps.weight")).is_none()
                    && set.tensor(&format!("{p}ffn_gate.weight")).is_some());
            // Model dense penuh (is_dense_ffn) tetap lewat jalur expert
            // lama (n_expert=1); flag ini hanya untuk leading dense di
            // model MoE yang lebar dense-nya != lebar expert.
            let dense_ffn_only = dense_layer && !cfg.is_dense_ffn;
            let (router, gate, up, down) = if dense_layer {
                // FFN dense: router dummy semua-nol (softmax satu logit =
                // bobot 1.0, expert 0 selalu terpilih); sisanya memakai
                // jalur expert yang sama persis.
                let zva = ctx.malloc((h * 4) as u64).map_err(|e| anyhow!("router dummy: {e}"))?;
                ctx.memset_d8(zva, 0, (h * 4) as u64).map_err(|e| anyhow!("router dummy memset: {e}"))?;
                let router = QMat { va: zva, qtype: 0, n_out: 1, k: h, _bytes: h * 4 };
                let gate = ExpMeta::open_dense(&set, &format!("{p}ffn_gate.weight"))?;
                let up = ExpMeta::open_dense(&set, &format!("{p}ffn_up.weight"))?;
                let down = ExpMeta::open_dense(&set, &format!("{p}ffn_down.weight"))?;
                (router, gate, up, down)
            } else {
                let router = load_f32vec(&ctx, &set, &format!("{p}ffn_gate_inp.weight"))?;
                let router = QMat { va: router.va, qtype: 0, n_out: cfg.n_expert, k: h, _bytes: router._bytes };
                let (gate, up) = if set.tensor(&format!("{p}ffn_gate_exps.weight")).is_some() {
                    (ExpMeta::open(&set, &format!("{p}ffn_gate_exps.weight"), cfg.n_expert)?,
                     ExpMeta::open(&set, &format!("{p}ffn_up_exps.weight"), cfg.n_expert)?)
                } else {
                    // Fused gate+up per expert (gemma4): paruh pertama = gate.
                    (ExpMeta::open_fused_part(&set, &format!("{p}ffn_gate_up_exps.weight"), cfg.n_expert, 0)?,
                     ExpMeta::open_fused_part(&set, &format!("{p}ffn_gate_up_exps.weight"), cfg.n_expert, 1)?)
                };
                let down = ExpMeta::open(&set, &format!("{p}ffn_down_exps.weight"), cfg.n_expert)?;
                (router, gate, up, down)
            };
            let want_ff = if dense_ffn_only { cfg.n_ff } else { n_ff };
            if (gate.k, gate.n_out) != (h, want_ff) || (up.k, up.n_out) != (h, want_ff) ||
               (down.k, down.n_out) != (want_ff, h) {
                bail!("layer {i}: bentuk expert tak terduga gate {}/{}, up {}/{}, down {}/{}",
                    gate.k, gate.n_out, up.k, up.n_out, down.k, down.n_out);
            }
            max_slice = max_slice.max(gate.slice_bytes).max(up.slice_bytes).max(down.slice_bytes);
            let shexp = match cfg.n_ff_shexp {
                None => None,
                Some(ns) => {
                    let sg = load_qmat(&ctx, &set, &format!("{p}ffn_gate_shexp.weight"))?;
                    let su = load_qmat(&ctx, &set, &format!("{p}ffn_up_shexp.weight"))?;
                    let sd = load_qmat(&ctx, &set, &format!("{p}ffn_down_shexp.weight"))?;
                    if (sg.k, sg.n_out) != (h, ns) || (su.k, su.n_out) != (h, ns) || (sd.k, sd.n_out) != (ns, h) {
                        bail!("layer {i}: bentuk shexp tak terduga gate {}/{}, up {}/{}, down {}/{}",
                            sg.k, sg.n_out, su.k, su.n_out, sd.k, sd.n_out);
                    }
                    for q in [sg.qtype, su.qtype, sd.qtype] {
                        if !dp4a_ok(q) { bail!("layer {i}: shexp qtype {q} tidak didukung kernel dp4a"); }
                    }
                    let gi_t = set.tensor(&format!("{p}ffn_gate_inp_shexp.weight"))
                        .ok_or_else(|| anyhow!("tensor {p}ffn_gate_inp_shexp.weight tidak ada"))?;
                    if gi_t.info.dtype != GgmlType::F32 {
                        bail!("{p}ffn_gate_inp_shexp: dtype {:?} bukan F32", gi_t.info.dtype);
                    }
                    let gi_bytes = set.read_tensor(gi_t).map_err(|e| anyhow!("baca gate_inp_shexp: {e}"))?;
                    let mut gi = vec![0f32; h];
                    for (j, chunk) in gi_bytes.chunks_exact(4).enumerate() {
                        gi[j] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    }
                    Some(Shexp { gate: sg, up: su, down: sd, gate_inp_host: gi })
                }
            };

            let gemma_branch = cfg.arch == "gemma4" && !dense_layer
                && set.tensor(&format!("{p}ffn_gate.weight")).is_some();
            let dense_branch = if gemma_branch {
                Some(DenseBranch {
                    gate: load_qmat(&ctx, &set, &format!("{p}ffn_gate.weight"))?,
                    up: load_qmat(&ctx, &set, &format!("{p}ffn_up.weight"))?,
                    down: load_qmat(&ctx, &set, &format!("{p}ffn_down.weight"))?,
                    post_norm_1: load_f32vec(&ctx, &set, &format!("{p}post_ffw_norm_1.weight"))?,
                })
            } else { None };
            let moe_pre_norm = if set.tensor(&format!("{p}pre_ffw_norm_2.weight")).is_some() {
                Some(load_f32vec(&ctx, &set, &format!("{p}pre_ffw_norm_2.weight"))?)
            } else { None };
            let moe_post_norm = if set.tensor(&format!("{p}post_ffw_norm_2.weight")).is_some() {
                Some(load_f32vec(&ctx, &set, &format!("{p}post_ffw_norm_2.weight"))?)
            } else { None };
            let router_scale = if set.tensor(&format!("{p}ffn_gate_inp.scale")).is_some()
                && std::env::var_os("PASCAL_GEMMA_NO_ROUTER_SCALE").is_none() {
                Some(load_f32vec(&ctx, &set, &format!("{p}ffn_gate_inp.scale"))?)
            } else { None };
            let down_scale_host: Option<Vec<f32>> = if set.tensor(&format!("{p}ffn_down_exps.scale")).is_some() {
                let v = load_f32_host(&set, &format!("{p}ffn_down_exps.scale"))?;
                if v.len() != cfg.n_expert {
                    bail!("layer {i}: ffn_down_exps.scale len {} != {}", v.len(), cfg.n_expert);
                }
                Some(v)
            } else { None };
            let exp_probs_b = if set.tensor(&format!("{p}exp_probs_b.bias")).is_some()
                && std::env::var_os("PASCAL_NO_EXP_PROBS_B").is_none() {
                Some(load_f32vec(&ctx, &set, &format!("{p}exp_probs_b.bias"))?)
            } else { None };
            let out_scale_v: f32 = if set.tensor(&format!("{p}layer_output_scale.weight")).is_some()
                && std::env::var_os("PASCAL_GEMMA_NO_OUTSCALE").is_none() {
                load_f32_host(&set, &format!("{p}layer_output_scale.weight"))?.first().copied().unwrap_or(1.0)
            } else { 1.0 };

            let is_rec = cfg.recurrent_layers.get(i).copied().unwrap_or(false);
            let is_conv = cfg.conv_layers.get(i).copied().unwrap_or(false);
            if is_conv {
                let in_proj = load_qmat(&ctx, &set, &format!("{p}shortconv.in_proj.weight"))?;
                let out_proj = load_qmat(&ctx, &set, &format!("{p}shortconv.out_proj.weight"))?;
                let ct = set.tensor(&format!("{p}shortconv.conv.weight"))
                    .ok_or_else(|| anyhow!("shortconv.conv.weight tidak ada"))?.clone();
                if ct.info.dims.len() != 2 {
                    bail!("layer {i}: shortconv.conv bukan 2D");
                }
                let kernel = ct.info.dims[0] as usize;
                if (in_proj.k, in_proj.n_out) != (h, 3 * h) || (out_proj.k, out_proj.n_out) != (h, h) {
                    bail!("layer {i}: bentuk shortconv in {}x{} out {}x{}",
                        in_proj.k, in_proj.n_out, out_proj.k, out_proj.n_out);
                }
                let conv_raw = set.read_tensor(&ct).map_err(|e| anyhow!("baca shortconv.conv: {e}"))?;
                let conv_w = load_bytes(&ctx, &conv_raw)?;
                layers.push(GpuLayer {
                    attn_norm, ffn_norm, q_norm: None, k_norm: None, router,
                    wq: dummy_qmat(), wk: dummy_qmat(), wv: dummy_qmat(), wo: dummy_qmat(),
                    qkv_single: 0, attn_gate: None, gate, up, down, shexp,
                    k_pages_va: 0, v_pages_va: 0, k_table_va: 0, v_table_va: 0,
                    page_bytes: 0, n_pages: 0,
                    recurrent: None,
                    shortconv: Some(ShortConvWeights { in_proj, conv_w, out_proj, kernel }),
                    post_attn_norm, post_ffn_norm,
                    hc: hc_mixers, ple: ple_weights, qsa: None,
                    dense_branch: None, moe_pre_norm: None, moe_post_norm: None,
                    router_scale: None, down_scale: None, out_scale: 1.0,
                    v_from_k: false, v_norm: false,
                    q_bias: None, k_bias: None, v_bias: None, o_bias: None,
                    router_bias: None, exp_probs_b, dense_ffn_only, attn_sinks: None,
                    gate_bias: None, up_bias: None, down_bias: None,
                });
            } else if is_rec {
                let sc = ssm_cfg.ok_or_else(|| anyhow!("layer {i} recurrent tetapi ssm config tidak ada"))?;
                let conv_ch = sc.conv_channels();
                let inner = sc.inner_size;
                let key_dim = sc.key_dim();
                let nk = sc.n_k_heads();
                let nv = sc.n_v_heads();
                let sdim = sc.state_size;
                let kk = sc.conv_kernel;
                if kk < 2 { bail!("layer {i}: conv_kernel {kk} < 2 belum didukung"); }
                let fused_qkv = set.tensor(&format!("{p}attn_qkv_gate.weight")).is_some();
                let (qkv, agate) = if fused_qkv {
                    let full = load_qmat(&ctx, &set, &format!("{p}attn_qkv_gate.weight"))?;
                    let rb = full._bytes / (conv_ch + inner);
                    (QMat { va: full.va, qtype: full.qtype, n_out: conv_ch, k: h, _bytes: rb * conv_ch },
                     QMat { va: full.va + (rb * conv_ch) as u64, qtype: full.qtype, n_out: inner, k: h, _bytes: rb * inner })
                } else {
                    (load_qmat(&ctx, &set, &format!("{p}attn_qkv.weight"))?,
                     load_qmat(&ctx, &set, &format!("{p}attn_gate.weight"))?)
                };
                let fused_ba = set.tensor(&format!("{p}ssm_beta_alpha.weight")).is_some();
                let (beta, alpha) = if fused_ba {
                    load_beta_alpha(&ctx, &set, &format!("{p}ssm_beta_alpha.weight"), nv, h)?
                } else {
                    (load_qmat_as_f32(&ctx, &set, &format!("{p}ssm_beta.weight"))?,
                     load_qmat_as_f32(&ctx, &set, &format!("{p}ssm_alpha.weight"))?)
                };
                let conv1d = load_f32vec(&ctx, &set, &format!("{p}ssm_conv1d.weight"))?;
                let dt_bias = load_f32vec(&ctx, &set, &format!("{p}ssm_dt.bias"))?;
                let a = load_f32vec(&ctx, &set, &format!("{p}ssm_a"))?;
                let norm = load_f32vec(&ctx, &set, &format!("{p}ssm_norm.weight"))?;
                let out = load_qmat(&ctx, &set, &format!("{p}ssm_out.weight"))?;
                if (qkv.k, qkv.n_out) != (h, conv_ch) {
                    bail!("layer {i}: attn_qkv {}/{} != {}/{}", qkv.k, qkv.n_out, h, conv_ch);
                }
                if (agate.k, agate.n_out) != (h, inner) {
                    bail!("layer {i}: attn_gate {}/{} != {}/{}", agate.k, agate.n_out, h, inner);
                }
                if (beta.k, beta.n_out) != (h, nv) || beta.qtype != 0 ||
                   (alpha.k, alpha.n_out) != (h, nv) || alpha.qtype != 0 {
                    bail!("layer {i}: ssm beta/alpha bukan F32 {}x{}/{}x{}", beta.k, beta.n_out, alpha.k, alpha.n_out);
                }
                if conv1d.n != conv_ch * kk { bail!("layer {i}: conv1d n {} != {}", conv1d.n, conv_ch * kk); }
                if dt_bias.n != nv || a.n != nv || norm.n != sdim {
                    bail!("layer {i}: vektor SSM ukuran salah dt={} a={} norm={} nv={} s={}",
                        dt_bias.n, a.n, norm.n, nv, sdim);
                }
                if (out.k, out.n_out) != (inner, h) {
                    bail!("layer {i}: ssm_out {}/{} != {}/{}", out.k, out.n_out, inner, h);
                }
                for q in [qkv.qtype, agate.qtype, out.qtype] {
                    if !dp4a_ok(q) { bail!("layer {i}: qtype SSM {q} tidak didukung dp4a"); }
                }
                // State SSM dialokasikan per-sesi di tahap sesi (di bawah).
                let conv_state = 0u64;
                let rec_state = 0u64;
                if i == 0 {
                    eprintln!("SSM L0: qkv {}x{} qtype={} gate {}x{} out {}x{} nv={} nk={} s={} inner={} kk={}",
                        qkv.k, qkv.n_out, qkv.qtype, agate.k, agate.n_out, out.k, out.n_out, nv, nk, sdim, inner, kk);
                }
                layers.push(GpuLayer {
                    attn_norm, ffn_norm, q_norm: None, k_norm: None, router,
                    wq: dummy_qmat(), wk: dummy_qmat(), wv: dummy_qmat(), wo: dummy_qmat(),
                    qkv_single: 0, attn_gate: None, gate, up, down, shexp,
                    k_pages_va: 0, v_pages_va: 0, k_table_va: 0, v_table_va: 0,
                    page_bytes: 0, n_pages: 0,
                    recurrent: Some(SsmWeights { qkv, gate: agate, beta, alpha, conv1d, dt_bias, a, norm, out, conv_state, rec_state, fused_qkv, fused_ba }),
                    shortconv: None, post_attn_norm: None, post_ffn_norm: None,
                    hc: hc_mixers, ple: ple_weights, qsa: None,
                    dense_branch: None, moe_pre_norm: None, moe_post_norm: None,
                    router_scale: None, down_scale: None, out_scale: 1.0,
                    v_from_k: false, v_norm: false,
                    q_bias: None, k_bias: None, v_bias: None, o_bias: None,
                    router_bias: None, exp_probs_b, dense_ffn_only, attn_sinks: None,
                    gate_bias: None, up_bias: None, down_bias: None,
                });
            } else {
                let q_norm = match set.tensor(&format!("{p}attn_q_norm.weight")) {
                    Some(_) => Some(load_f32vec(&ctx, &set, &format!("{p}attn_q_norm.weight"))?),
                    None => None,
                };
                let k_norm = match set.tensor(&format!("{p}attn_k_norm.weight")) {
                    Some(_) => Some(load_f32vec(&ctx, &set, &format!("{p}attn_k_norm.weight"))?),
                    None => None,
                };
                let load_bias = |name: &str| -> Result<Option<F32Vec>> {
                    match set.tensor(name) {
                        Some(_) => Ok(Some(load_f32vec(&ctx, &set, name)?)),
                        None => Ok(None),
                    }
                };
                let no_attn_bias = std::env::var_os("PASCAL_GPTOSS_NO_ATTNBIAS").is_some();
                let q_bias = if no_attn_bias { None } else { load_bias(&format!("{p}attn_q.bias"))? };
                let k_bias = if no_attn_bias { None } else { load_bias(&format!("{p}attn_k.bias"))? };
                let v_bias = if no_attn_bias { None } else { load_bias(&format!("{p}attn_v.bias"))? };
                let o_bias = if no_attn_bias { None } else { load_bias(&format!("{p}attn_output.bias"))? };
                let router_bias = if std::env::var_os("PASCAL_GPTOSS_NO_ROUTERBIAS").is_some() {
                    None
                } else {
                    load_bias(&format!("{p}ffn_gate_inp.bias"))?
                };
                let attn_sinks = if std::env::var_os("PASCAL_GPTOSS_NO_SINKS").is_some() {
                    None
                } else {
                    load_bias(&format!("{p}attn_sinks.weight"))?
                };
                let no_exp_bias = std::env::var_os("PASCAL_GPTOSS_NO_EXPBIAS").is_some();
                let gate_bias = if !no_exp_bias && set.tensor(&format!("{p}ffn_gate_exps.bias")).is_some() {
                    Some(BiasMeta::open(&set, &format!("{p}ffn_gate_exps.bias"), cfg.n_expert, n_ff)?)
                } else { None };
                let up_bias = if !no_exp_bias && set.tensor(&format!("{p}ffn_up_exps.bias")).is_some() {
                    Some(BiasMeta::open(&set, &format!("{p}ffn_up_exps.bias"), cfg.n_expert, n_ff)?)
                } else { None };
                let down_bias = if !no_exp_bias && set.tensor(&format!("{p}ffn_down_exps.bias")).is_some() {
                    Some(BiasMeta::open(&set, &format!("{p}ffn_down_exps.bias"), cfg.n_expert, h)?)
                } else { None };
                let q_gate_attn = cfg.attn_q_gate();
                let q_out = if q_gate_attn { 2 * q_dim } else { q_dim };
                // Fused attn_qkv + gate terpisah (spark2_5): satu tensor
                // kontinu [q|k|v] dipakai apa adanya sebagai qkv_single.
                let fused_attn = set.tensor(&format!("{p}attn_qkv.weight")).is_some()
                    && set.tensor(&format!("{p}attn_q.weight")).is_none()
                    && cfg.arch != "gemma4";
                let v_from_k = set.tensor(&format!("{p}attn_v.weight")).is_none()
                    && set.tensor(&format!("{p}attn_qkv.weight")).is_none();
                let (wq, wk, wv, qkv_single) = if fused_attn {
                    let full = load_qmat(&ctx, &set, &format!("{p}attn_qkv.weight"))?;
                    let qt = full.qtype;
                    let rb = full._bytes / full.n_out;
                    (QMat { va: full.va, qtype: qt, n_out: q_dim, k: h, _bytes: rb * q_dim },
                     QMat { va: 0, qtype: qt, n_out: 0, k: 0, _bytes: 0 },
                     QMat { va: 0, qtype: qt, n_out: 0, k: 0, _bytes: 0 }, full.va)
                } else {
                    let tq = set.tensor(&format!("{p}attn_q.weight")).ok_or_else(|| anyhow!("attn_q.weight tidak ada"))?.clone();
                    let tk = set.tensor(&format!("{p}attn_k.weight")).ok_or_else(|| anyhow!("attn_k.weight tidak ada"))?.clone();
                    let tv = set.tensor(&format!("{p}attn_v.weight")).cloned();
                    if !q_gate_attn && cfg.arch != "gemma4" && tq.info.dtype == tk.info.dtype && tv.as_ref().map(|t| t.info.dtype) == Some(tq.info.dtype) {
                        let bq = set.read_tensor(&tq).map_err(|e| anyhow!("baca attn_q: {e}"))?;
                        let bk = set.read_tensor(&tk).map_err(|e| anyhow!("baca attn_k: {e}"))?;
                        let bv = set.read_tensor(tv.as_ref().unwrap()).map_err(|e| anyhow!("baca attn_v: {e}"))?;
                        let mut all = bq; all.extend(bk); all.extend(bv);
                        let va = load_bytes(&ctx, &all)?;
                        let qt = qcode(tq.info.dtype)?;
                        (QMat { va, qtype: qt, n_out: q_dim, k: h, _bytes: tq.info.n_elements() as usize },
                         QMat { va: 0, qtype: qt, n_out: 0, k: 0, _bytes: 0 },
                         QMat { va: 0, qtype: qt, n_out: 0, k: 0, _bytes: 0 }, va)
                    } else {
                        let wk2 = load_qmat_or_f32(&ctx, &set, &format!("{p}attn_k.weight"))?;
                        let wv2 = if v_from_k {
                            QMat { va: wk2.va, qtype: wk2.qtype, n_out: wk2.n_out, k: wk2.k, _bytes: wk2._bytes }
                        } else {
                            load_qmat_or_f32(&ctx, &set, &format!("{p}attn_v.weight"))?
                        };
                        (load_qmat(&ctx, &set, &format!("{p}attn_q.weight"))?, wk2, wv2, 0u64)
                    }
                };
                let wo = load_qmat(&ctx, &set, &format!("{p}attn_output.weight"))?;
                let attn_gate = if !q_gate_attn {
                    match set.tensor(&format!("{p}attn_gate.weight")) {
                        Some(_) => {
                            let g = {
                                let t = set.tensor(&format!("{p}attn_gate.weight")).unwrap();
                                if matches!(t.info.dtype, GgmlType::BF16 | GgmlType::F16 | GgmlType::F32) {
                                    load_qmat_f32(&ctx, &set, &format!("{p}attn_gate.weight"))?
                                } else {
                                    load_qmat(&ctx, &set, &format!("{p}attn_gate.weight"))?
                                }
                            };
                            if (g.k, g.n_out) != (h, nv) {
                                bail!("layer {i}: attn_gate {}/{} != {h}/{nv}", g.k, g.n_out);
                            }
                            Some(g)
                        }
                        None => None,
                    }
                } else {
                    None
                };
                let hd_li = cfg.layer_head_dim(i);
                let nkv_li = cfg.layer_kv_heads(i);
                let q_dim_li = nv * hd_li;
                let kv_dim_li = nkv_li * hd_li;
                let q_out_li = if q_gate_attn { 2 * q_dim_li } else { q_dim_li };
                if (wq.k, wq.n_out) != (h, q_out_li) || (wo.k, wo.n_out) != (q_dim_li, h) {
                    bail!("layer {i}: bentuk atensi tak terduga: q {}x{} (expect n_out {}) o {}x{}", wq.k, wq.n_out, q_out_li, wo.k, wo.n_out);
                }
                if qkv_single == 0 && ((wk.k, wk.n_out) != (h, kv_dim_li) || (wv.k, wv.n_out) != (h, kv_dim_li)) {
                    bail!("layer {i}: bentuk wk/wv tak terduga: k {}x{} v {}x{}", wk.k, wk.n_out, wv.k, wv.n_out);
                }
                for q in [wq.qtype, wk.qtype, wv.qtype, wo.qtype] {
                    // qtype 0 = bobot F32 resident (dari BF16), jalur gemv_f32.
                    if qkv_single == 0 && q != 0 && !dp4a_ok(q) { bail!("layer {i}: qtype atensi {q} tidak didukung"); }
                }
                // Buffer KV dialokasikan per-sesi di tahap sesi (di bawah);
                // layer hanya menyimpan page_bytes/n_pages.
                let (k_pages_va, v_pages_va, k_table_va, v_table_va) = (0u64, 0u64, 0u64, 0u64);
                let qsa = if qsa_active {
                    let r = cfg.qsa_ratios.get(i).copied().unwrap_or(0);
                    if r > 0 {
                        let heads = cfg.qsa_heads;
                        let dim = cfg.qsa_dim;
                        let tk = cfg.qsa_top_k.unwrap();
                        let q_proj = load_qmat_f32(&ctx, &set, &format!("{p}indexer.q_proj.weight"))?;
                        let k_proj = load_qmat_f32(&ctx, &set, &format!("{p}indexer.k_proj.weight"))?;
                        if (q_proj.k, q_proj.n_out) != (h, heads * dim) ||
                           (k_proj.k, k_proj.n_out) != (h, dim) {
                            bail!("layer {i}: indexer proj tak terduga q {}/{} k {}/{}",
                                q_proj.k, q_proj.n_out, k_proj.k, k_proj.n_out);
                        }
                        let q_norm_host = load_f32_host(&set, &format!("{p}indexer.q_norm.weight"))?;
                        let k_norm_host = load_f32_host(&set, &format!("{p}indexer.k_norm.weight"))?;
                        if q_norm_host.len() != dim || k_norm_host.len() != dim {
                            bail!("layer {i}: indexer norm ukuran salah");
                        }
                        Some(QsaWeights { q_proj, k_proj, q_norm_host, k_norm_host, idx_block: r,
                            dense_limit: (tk / r + 1) * r - 1 })
                    } else { None }
                } else { None };
                layers.push(GpuLayer { attn_norm, ffn_norm, q_norm, k_norm, router, wq, wk, wv, wo, qkv_single, attn_gate,
                    gate, up, down, shexp, k_pages_va, v_pages_va, k_table_va, v_table_va,
                    page_bytes: PAGE_TOKENS * nkv_li * (hd_li / 32) * 34, n_pages, recurrent: None, shortconv: None, post_attn_norm, post_ffn_norm, hc: hc_mixers, ple: ple_weights, qsa,
                    dense_branch, moe_pre_norm, moe_post_norm, router_scale, down_scale: down_scale_host,
                    out_scale: out_scale_v, v_from_k, v_norm: cfg.arch == "gemma4",
                    q_bias, k_bias, v_bias, o_bias, router_bias, exp_probs_b, dense_ffn_only, attn_sinks,
                    gate_bias, up_bias, down_bias });
            }
        }

        // ---- alokasi state per-sesi (KV per layer attn, SSM per layer rec, PLE) ----
        let n_slots: usize = n_slots_want.max(1);
        let mut sessions: Vec<SessionState> = Vec::with_capacity(n_slots);
        for _slot in 0..n_slots {
            let mut kv_k_tab = vec![0u64; cfg.n_layers];
            let mut kv_v_tab = vec![0u64; cfg.n_layers];
            let mut ssm_conv: Vec<u64> = Vec::new();
            let mut ssm_rec: Vec<u64> = Vec::new();
            if let Some(sc) = ssm_cfg {
                for li in 0..cfg.n_layers {
                    if cfg.is_recurrent(li) {
                        ssm_conv.push(alloc_zero_f32(&ctx, sc.conv_channels() * (sc.conv_kernel - 1).max(1))?);
                        ssm_rec.push(alloc_zero_f32(&ctx, sc.n_v_heads() * sc.state_size * sc.state_size)?);
                    } else {
                        let pg = &layers[li];
                        if pg.n_pages == 0 || pg.page_bytes == 0 { continue; }
                        let k_pages_va = ctx.malloc((pg.n_pages * pg.page_bytes) as u64).map_err(|e| anyhow!("malloc kv k sesi: {e}"))?;
                        let v_pages_va = ctx.malloc((pg.n_pages * pg.page_bytes) as u64).map_err(|e| anyhow!("malloc kv v sesi: {e}"))?;
                        let mut k_tab = Vec::with_capacity(pg.n_pages);
                        let mut v_tab = Vec::with_capacity(pg.n_pages);
                        for pgi in 0..pg.n_pages {
                            k_tab.push(DevRef { va: k_pages_va + (pgi * pg.page_bytes) as u64, bytes: pg.page_bytes as u32, flags: 0 });
                            v_tab.push(DevRef { va: v_pages_va + (pgi * pg.page_bytes) as u64, bytes: pg.page_bytes as u32, flags: 0 });
                        }
                        kv_k_tab[li] = load_bytes(&ctx, as_bytes(&k_tab))?;
                        kv_v_tab[li] = load_bytes(&ctx, as_bytes(&v_tab))?;
                    }
                }
            } else {
                for li in 0..cfg.n_layers {
                    let pg = &layers[li];
                    if pg.n_pages == 0 || pg.page_bytes == 0 { continue; }
                    let k_pages_va = ctx.malloc((pg.n_pages * pg.page_bytes) as u64).map_err(|e| anyhow!("malloc kv k sesi: {e}"))?;
                    let v_pages_va = ctx.malloc((pg.n_pages * pg.page_bytes) as u64).map_err(|e| anyhow!("malloc kv v sesi: {e}"))?;
                    let mut k_tab = Vec::with_capacity(pg.n_pages);
                    let mut v_tab = Vec::with_capacity(pg.n_pages);
                    for pgi in 0..pg.n_pages {
                        k_tab.push(DevRef { va: k_pages_va + (pgi * pg.page_bytes) as u64, bytes: pg.page_bytes as u32, flags: 0 });
                        v_tab.push(DevRef { va: v_pages_va + (pgi * pg.page_bytes) as u64, bytes: pg.page_bytes as u32, flags: 0 });
                    }
                    kv_k_tab[li] = load_bytes(&ctx, as_bytes(&k_tab))?;
                    kv_v_tab[li] = load_bytes(&ctx, as_bytes(&v_tab))?;
                }
            }
            let mut conv_state: Vec<u64> = Vec::new();
            for li in 0..cfg.n_layers {
                if cfg.conv_layers.get(li).copied().unwrap_or(false) {
                    let k = layers[li].shortconv.as_ref().unwrap().kernel;
                    conv_state.push(alloc_zero_f32(&ctx, h * (k - 1).max(1))?);
                }
            }
            let ple = cfg.ple.as_ref().map(|pc| PleState {
                conv_hist: vec![0f32; pc.hist() * wide_hc],
                prev_plus1: vec![0u32; pc.ngram - 1],
            });
            let qsa_state = if qsa_active {
                Some(RefCell::new(QsaSlotState {
                    layers: (0..cfg.n_layers).map(|i| {
                        if cfg.qsa_ratios.get(i).copied().unwrap_or(0) > 0 {
                            Some(QsaLayerState { acc: vec![0.0f32; cfg.qsa_dim], cnt: 0, pool: Vec::new() })
                        } else { None }
                    }).collect(),
                }))
            } else { None };
            sessions.push(SessionState { kv_k_tab, kv_v_tab, ssm_conv, ssm_rec, conv_state, ple, qsa: qsa_state });
        }
        let qsa_model = if qsa_active {
            let dim = cfg.qsa_dim;
            let heads = cfg.qsa_heads;
            let top_k = cfg.qsa_top_k.unwrap();
            let maxr = cfg.qsa_ratios.iter().copied().max().unwrap_or(1).max(1);
            let cap_ids = top_k + maxr;
            let kraw = alloc_f32(&ctx, dim + heads * dim)?;
            let qraw = kraw + (dim * 4) as u64;
            let sel_ids = ctx.malloc((cap_ids * 4).max(4) as u64)
                .map_err(|e| anyhow!("malloc qsa sel_ids: {e}"))?;
            Some(QsaModel { heads, dim, top_k, scratch: QsaScratch { kraw, qraw, sel_ids, cap_ids } })
        } else { None };

        // ---- array pointer device utk jalur batched (SSM/attn): per ordinal
        // recurrent (conv, rec) dan per layer atensi (k_tab, v_tab), diindeks slot sesi.
        let n_rec_layers = sessions.first().map(|s| s.ssm_conv.len()).unwrap_or(0);
        let mut ssm_ptrs: Vec<(u64, u64)> = Vec::with_capacity(n_rec_layers);
        for ord in 0..n_rec_layers {
            let conv_vas: Vec<u64> = sessions.iter().map(|s| s.ssm_conv[ord]).collect();
            let rec_vas: Vec<u64> = sessions.iter().map(|s| s.ssm_rec[ord]).collect();
            ssm_ptrs.push((load_bytes(&ctx, as_bytes(&conv_vas))?, load_bytes(&ctx, as_bytes(&rec_vas))?));
        }
        let mut kv_ptrs: Vec<(u64, u64)> = vec![(0, 0); cfg.n_layers];
        for li in 0..cfg.n_layers {
            if sessions.first().map(|s| s.kv_k_tab[li] != 0).unwrap_or(false) {
                let ks: Vec<u64> = sessions.iter().map(|s| s.kv_k_tab[li]).collect();
                let vs: Vec<u64> = sessions.iter().map(|s| s.kv_v_tab[li]).collect();
                kv_ptrs[li] = (load_bytes(&ctx, as_bytes(&ks))?, load_bytes(&ctx, as_bytes(&vs))?);
            }
        }
        if n_slots > 1 {
            eprintln!("multi-session: {} slot (round-robin)", n_slots);
        }

        // ---- buffer batched (continuous batching + chunk prefill) ----
        // Selalu dialokasikan dengan kapasitas minimal MOE_PREFILL_CHUNK
        // agar chunked prefill bisa dipakai juga saat n_slots kecil.
        let batch_cap = n_slots.max(MOE_PREFILL_CHUNK);
        let batch: Option<BatchScratch> = {
            let m = batch_cap;
            let bd2h = ctx.malloc(((m * h + 2 * m * ktop + m) * 4) as u64).map_err(|e| anyhow!("malloc bd2h: {e}"))?;
            let bxnorm = bd2h;
            let bidx = bd2h + (m * h * 4) as u64;
            let brw = bidx + (m * ktop * 4) as u64;
            let ssm_inner_b = cfg.ssm.map(|x| x.inner_size).unwrap_or(0);
            let ssm_conv_b = cfg.ssm.map(|x| x.conv_channels()).unwrap_or(0);
            let ssm_nv_b = cfg.ssm.map(|x| x.n_v_heads()).unwrap_or(0);
            Some(BatchScratch {
                bx: alloc_f32(&ctx, m * h)?,
                bxnorm, bidx, brw,
                bxq: ctx.malloc(((m * (h / 32)).max(1) * 40) as u64).map_err(|e| anyhow!("malloc bxq: {e}"))?,
                bxhc: alloc_f32(&ctx, (m * wide_hc).max(1))?,
                bxn: alloc_f32(&ctx, (m * wide_hc).max(1))?,
                bxq_wide: ctx.malloc((((m * wide_hc / 32).max(1)) * 40) as u64).map_err(|e| anyhow!("malloc bxq_wide: {e}"))?,
                bhc_li: alloc_f32(&ctx, m * (hc_lr + hc_count).max(1))?,
                bhc_lo: alloc_f32(&ctx, (m * hc_lr).max(1))?,
                bxq_lo: ctx.malloc((((m * hc_lr / 32).max(1)) * 40) as u64).map_err(|e| anyhow!("malloc bxq_lo: {e}"))?,
                bhc_gate: alloc_f32(&ctx, (m * wide_hc).max(1))?,
                bhc_inj: alloc_f32(&ctx, (m * hc_count).max(1))?,
                bqkv: alloc_f32(&ctx, (m * (ssm_conv_b + ssm_inner_b)).max(1))?,
                bz: alloc_f32(&ctx, (m * ssm_inner_b).max(1))?,
                by: alloc_f32(&ctx, (m * ssm_inner_b).max(1))?,
                by_q8: ctx.malloc((((m * ssm_inner_b / 32).max(1)) * 40) as u64).map_err(|e| anyhow!("malloc by_q8: {e}"))?,
                bbeta: alloc_f32(&ctx, (m * 2 * ssm_nv_b).max(1))?,
                balpha: alloc_f32(&ctx, (m * ssm_nv_b).max(1))?,
                bqfull: alloc_f32(&ctx, (m * (2 * q_dim).max(q_dim + 2 * kv_dim)).max(1))?,
                bq: alloc_f32(&ctx, (m * q_dim).max(1))?,
                bk: alloc_f32(&ctx, (m * kv_dim).max(1))?,
                bv: alloc_f32(&ctx, (m * kv_dim).max(1))?,
                battn: alloc_f32(&ctx, (m * q_dim).max(1))?,
                battn_q8: ctx.malloc((((m * q_dim / 32).max(1)) * 40) as u64).map_err(|e| anyhow!("malloc battn_q8: {e}"))?,
                conv_in: alloc_f32(&ctx, (m * 3 * h).max(1))?,
                conv_y: alloc_f32(&ctx, (m * h).max(1))?,
                conv_y_q8: ctx.malloc((((m * h / 32).max(1)) * 40) as u64).map_err(|e| anyhow!("malloc conv_y_q8: {e}"))?,
                bgate_q: alloc_f32(&ctx, (m * q_dim).max(1))?,
                bproj: alloc_f32(&ctx, (m * h).max(1))?,
                brouter_logits: alloc_f32(&ctx, (m * cfg.n_expert).max(1))?,
                blogits: alloc_f32(&ctx, (m * vocab).max(1))?,
                gact: ctx.malloc((((m * ktop * (h / 32)).max(1)) * 40) as u64).map_err(|e| anyhow!("malloc gact: {e}"))?,
                gout: alloc_f32(&ctx, (m * ktop * n_ff).max(1))?,
                gup: alloc_f32(&ctx, (m * ktop * n_ff).max(1))?,
                ggated: alloc_f32(&ctx, (m * ktop * n_ff).max(1))?,
                ggated_q8: ctx.malloc((((m * ktop * (n_ff / 32)).max(1)) * 40) as u64).map_err(|e| anyhow!("malloc ggated_q8: {e}"))?,
                gdown: alloc_f32(&ctx, (m * ktop * h).max(1))?,
                gdown_b: alloc_f32(&ctx, (m * (ktop + 1) * h).max(1))?,
                gw: alloc_f32(&ctx, (m * (ktop + 1)).max(1))?,
                gidx_src: alloc_f32(&ctx, (m * ktop).max(1))?,
                gidx_dst: alloc_f32(&ctx, (m * ktop).max(1))?,
                bsx_gate: alloc_f32(&ctx, (m * cfg.n_ff_shexp.unwrap_or(0)).max(1))?,
                bsx_up: alloc_f32(&ctx, (m * cfg.n_ff_shexp.unwrap_or(0)).max(1))?,
                bsx_gated: alloc_f32(&ctx, (m * cfg.n_ff_shexp.unwrap_or(0)).max(1))?,
                bsx_gated_q8: ctx.malloc((((m * (cfg.n_ff_shexp.unwrap_or(0) / 32)).max(1)) * 40) as u64).map_err(|e| anyhow!("malloc bsx_gated_q8: {e}"))?,
                bsx_down: alloc_f32(&ctx, (m * h).max(1))?,
                brx: alloc_f32(&ctx, (m * h).max(1))?,
                bdnorm: alloc_f32(&ctx, (m * h).max(1))?,
                bdense: alloc_f32(&ctx, (m * h).max(1))?,
                bd_gate: alloc_f32(&ctx, (m * cfg.n_ff.max(1)).max(1))?,
                bd_up: alloc_f32(&ctx, (m * cfg.n_ff.max(1)).max(1))?,
                bd_gated: alloc_f32(&ctx, (m * cfg.n_ff.max(1)).max(1))?,
                bd_gated_q8: ctx.malloc((((m * cfg.n_ff.max(32) / 32).max(1)) * 40) as u64).map_err(|e| anyhow!("malloc bd_gated_q8: {e}"))?,
            })
        };

        {
            let mut counts = std::collections::BTreeMap::new();
            for l in &layers { *counts.entry(l.gate.qtype).or_insert(0usize) += 1; *counts.entry(l.down.qtype).or_insert(0usize) += 1; }
            eprintln!("expert qtypes (gate+down per layer) counts={:?}", counts);
        }
        // Scratch
        let x = alloc_f32(&ctx, h)?;
        // xnorm + router_idx + router_w dialokasikan KONTIGU (satu malloc) agar
        // d2h ketiganya cukup SATU sync copy per layer (hemat 2 sync/layer).
        // Layout: [xnorm h f32][router_idx ktop i32][router_w ktop+1 f32]
        // +1 f32 di ekor untuk bobot shared expert (shexp), menyatu satu malloc.
        let d2h_block = ctx.malloc(((h + 2 * ktop + 1) * 4) as u64).map_err(|e| anyhow!("malloc d2h block: {e}"))?;
        let xnorm = d2h_block;
        let router_idx_va = d2h_block + (h * 4) as u64;
        let router_w_va = d2h_block + ((h + ktop) * 4) as u64;
        let xq = ctx.malloc((h / 32 * 40) as u64).map_err(|e| anyhow!("malloc xq: {e}"))?;
        // Satu alokasi q||k||v kontigu: q di 0, k di q_dim, v di q_dim+kv_dim.
        let qkv_n_out = q_dim + 2 * kv_dim;
        let qkv_base = alloc_f32(&ctx, qkv_n_out)?;
        let q = qkv_base;
        let k = qkv_base + (q_dim * 4) as u64;
        let v = k + (kv_dim * 4) as u64;
        let attn = alloc_f32(&ctx, q_dim)?;
        let attn_q8 = ctx.malloc((q_dim / 32 * 40) as u64).map_err(|e| anyhow!("malloc attn_q8: {e}"))?;
        let proj = alloc_f32(&ctx, h)?;
        let router_logits = alloc_f32(&ctx, cfg.n_expert)?;
        let router_idx = router_idx_va;
        let router_w = router_w_va;
        let gate_out = alloc_f32(&ctx, ktop * n_ff)?;
        let up_out = alloc_f32(&ctx, ktop * n_ff)?;
        let gated = alloc_f32(&ctx, ktop * n_ff)?;
        let gated_q8 = ctx.malloc((ktop * (n_ff / 32) * 40) as u64).map_err(|e| anyhow!("malloc gated_q8: {e}"))?;
        let ns_shexp = cfg.n_ff_shexp.unwrap_or(0);
        // Tanpa shexp: buffer dummy ukuran minimum (malloc 0 byte ditolak VMM).
        let down_partial = alloc_f32(&ctx, (ktop + 1) * h)?;
        let sx_gate = alloc_f32(&ctx, ns_shexp.max(1))?;
        let sx_up = alloc_f32(&ctx, ns_shexp.max(1))?;
        let sx_gated = alloc_f32(&ctx, ns_shexp.max(1))?;
        let sx_gated_q8 = ctx.malloc((((ns_shexp / 32).max(1)) * 40) as u64).map_err(|e| anyhow!("malloc sx_gated_q8: {e}"))?;
        let ffn_out = alloc_f32(&ctx, h)?;
        let ffn_cpu = alloc_f32(&ctx, h)?;
        let logits = alloc_f32(&ctx, vocab)?;
        let half = cfg.n_rot / 2;
        let inv: Vec<f32> = if cfg.rope_yarn_factor > 1.0 && cfg.rope_orig_ctx > 0
            && std::env::var_os("PASCAL_GPTOSS_PLAIN_ROPE").is_none() {
            // YaRN ggml: inv_i = f_i * (ramp_i + (1-ramp_i)/factor) dengan
            // ramp dari corr dims beta_fast/slow (default 32/1).
            let base = cfg.rope_base as f64;
            let orig = cfg.rope_orig_ctx as f64;
            let bf = set.f32_of(&format!("{}.rope.scaling.yarn_beta_fast", cfg.arch)).unwrap_or(32.0) as f64;
            let bs = set.f32_of(&format!("{}.rope.scaling.yarn_beta_slow", cfg.arch)).unwrap_or(1.0) as f64;
            let corr = |beta: f64| cfg.n_rot as f64 * (orig / (beta * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln());
            let start = corr(bf).floor().max(0.0);
            let end = corr(bs).ceil().min(cfg.n_rot as f64 - 1.0);
            let freq_scale = 1.0 / cfg.rope_yarn_factor as f64;
            (0..half)
                .map(|i| {
                    let f = base.powf(-2.0 * i as f64 / cfg.n_rot as f64);
                    let y = ((i as f64 - start) / (end - start).max(0.001)).clamp(0.0, 1.0);
                    let ramp = 1.0 - y;
                    (f * (ramp + (1.0 - ramp) * freq_scale)) as f32
                })
                .collect()
        } else {
            (0..half)
                .map(|i| (1.0f64 / (cfg.rope_base as f64).powf(2.0 * i as f64 / cfg.n_rot as f64)) as f32)
                .collect()
        };
        let inv_freq = load_bytes(&ctx, as_bytes(&inv))?;
        let inv_freq_swa = if cfg.rope_yarn_factor > 1.0 && std::env::var_os("PASCAL_GPTOSS_PLAIN_ROPE").is_none() && cfg.swa_pattern.iter().any(|b| *b) {
            // Layer SWA gpt-oss memakai tabel YaRN yang sama (freq_base_swa
            // default = freq_base; scaling swa default = scaling penuh).
            load_bytes(&ctx, as_bytes(&inv))?
        } else if cfg.swa_pattern.iter().any(|b| *b) {
            let half_swa = cfg.rope_dim_swa / 2;
            let inv_swa: Vec<f32> = (0..half_swa)
                .map(|i| (1.0f64 / (cfg.rope_base_swa as f64).powf(2.0 * i as f64 / cfg.rope_dim_swa as f64)) as f32)
                .collect();
            load_bytes(&ctx, as_bytes(&inv_swa))?
        } else {
            0
        };
        // RoPE proporsional layer global gemma4: hanya pasangan-dim pertama
        // (faktor == 1.0 pada tabel rope_freqs) yang dirotasi dengan basis
        // cfg.rope_base atas penyebut cfg.n_rot; sisanya sudut ~0.
        let (inv_freq_prop, rope_dim_prop): (u64, usize) = if cfg.arch == "gemma4" || cfg.arch == "lfm3" {
            let freqs = load_f32_host(&set, "rope_freqs.weight")?;
            let pairs = freqs.iter().take_while(|&&v| v == 1.0).count();
            if pairs == 0 || pairs >= freqs.len() {
                bail!("{}: rope_freqs.weight tak terduga (pairs={pairs})", cfg.arch);
            }
            let inv_p: Vec<f32> = (0..pairs)
                .map(|i| (1.0f64 / (cfg.rope_base as f64).powf(2.0 * i as f64 / cfg.n_rot as f64)) as f32)
                .collect();
            (load_bytes(&ctx, as_bytes(&inv_p))?, 2 * pairs)
        } else {
            (0, 0)
        };
        let exp_table = ctx.malloc((3 * ktop * 8) as u64).map_err(|e| anyhow!("malloc exp table: {e}"))?;
        let gated_ptrs: Vec<u64> = (0..ktop).map(|i| gated_q8 + (i * (n_ff / 32) * 40) as u64).collect();
        let gated_table = load_bytes(&ctx, as_bytes(&gated_ptrs))?;
        let q_full = alloc_f32(&ctx, (2 * q_dim).max(1))?;
        let gate_q = alloc_f32(&ctx, q_dim.max(1))?;
        let ssm_inner = cfg.ssm.map(|x| x.inner_size).unwrap_or(0);
        let ssm_conv = cfg.ssm.map(|x| x.conv_channels()).unwrap_or(0);
        let ssm_nv = cfg.ssm.map(|x| x.n_v_heads()).unwrap_or(0);
        let ssm_qkv = alloc_f32(&ctx, (ssm_conv + ssm_inner).max(1))?;
        let ssm_z = alloc_f32(&ctx, ssm_inner.max(1))?;
        let ssm_y = alloc_f32(&ctx, ssm_inner.max(1))?;
        let ssm_y_q8 = ctx.malloc((((ssm_inner / 32).max(1)) * 40) as u64)
            .map_err(|e| anyhow!("malloc ssm_y_q8: {e}"))?;
        let ssm_beta = alloc_f32(&ctx, (2 * ssm_nv).max(1))?;
        let ssm_alpha = alloc_f32(&ctx, ssm_nv.max(1))?;
        let xhc = alloc_f32(&ctx, wide_hc.max(1))?;
        let xn = alloc_f32(&ctx, wide_hc.max(1))?;
        let hc_li = alloc_f32(&ctx, (hc_lr + hc_count).max(1))?;
        let hc_lo = alloc_f32(&ctx, hc_lr.max(1))?;
        let hc_gate = alloc_f32(&ctx, wide_hc.max(1))?;
        let hc_inj = alloc_f32(&ctx, hc_count.max(1))?;
        let xq_wide = ctx.malloc((((wide_hc / 32).max(1)) * 40) as u64).map_err(|e| anyhow!("malloc xq_wide: {e}"))?;
        let ple_emb_w = cfg.ple.as_ref().map(|pc| pc.heads() * pc.head_dim).unwrap_or(0);
        let ple_emb = alloc_f32(&ctx, ple_emb_w.max(1))?;
        let ple_key_va = alloc_f32(&ctx, wide_hc.max(1))?;
        let ple_value_va = alloc_f32(&ctx, h.max(1))?;

        let xdnorm = alloc_f32(&ctx, h)?;
        let xdense = alloc_f32(&ctx, h)?;
        let rx = alloc_f32(&ctx, h)?;
        let ones = load_bytes(&ctx, as_bytes(&vec![1.0f32; 8192]))?;
        let bias_buf = alloc_f32(&ctx, (cfg.n_expert_used * cfg.n_ff_expert.max(h)).max(1))?;
        let dgate = alloc_f32(&ctx, cfg.n_ff.max(1))?;
        let dup = alloc_f32(&ctx, cfg.n_ff.max(1))?;
        let dgated = alloc_f32(&ctx, cfg.n_ff.max(1))?;
        let dgated_q8 = ctx.malloc((((cfg.n_ff.max(32) / 32).max(1)) * 40) as u64).map_err(|e| anyhow!("malloc dgated_q8: {e}"))?;
        let conv_in = alloc_f32(&ctx, 3 * h)?;
        let conv_y = alloc_f32(&ctx, h)?;
        let conv_y_q8 = ctx.malloc((((h / 32).max(1)) * 40) as u64).map_err(|e| anyhow!("malloc conv_y_q8: {e}"))?;
        let conv_ord: Vec<Option<usize>> = {
            let mut c = 0usize;
            cfg.conv_layers.iter().map(|&b| if b { let v = c; c += 1; Some(v) } else { None }).collect()
        };
        let scratch = Scratch { x, xnorm, xq, q, k, v, attn, attn_q8, proj, router_logits, router_idx,
            router_w, gate_out, up_out, gated, gated_q8, down_partial, sx_gate, sx_up, sx_gated, sx_gated_q8, ffn_out, ffn_cpu, logits, inv_freq, inv_freq_swa, exp_table, gated_table,
            q_full, gate_q, ssm_qkv, ssm_z, ssm_y, ssm_y_q8, conv_in, conv_y, conv_y_q8, ssm_beta, ssm_alpha,
            xhc, xn, hc_li, hc_lo, hc_gate, hc_inj, xq_wide, ple_emb, ple_key: ple_key_va, ple_value: ple_value_va,
            xdnorm, xdense, rx, ones, inv_freq_prop, dgate, dup, dgated, dgated_q8, bias_buf };

        // Pool expert cache (slot variabel: ukuran slot per layer sesuai qtype).
        // Pagar VRAM (Gate-4, docs/03 §2): total fisik proses <= 7.424 MiB.
        // `free` diukur SETELAH resident/KV/scratch jadi pool hanya boleh
        // memakai sisa budget sampai pagar itu; reserve lama (free-320 MiB)
        // membuat total ~7.787 MiB. Override eksperimen: PASCAL_VRAM_CAP_MB.
        let (free, total) = ctx.mem_get_info().map_err(|e| anyhow!("mem_get_info: {e}"))?;
        let used_before = total.saturating_sub(free);
        // Margin 16 MiB di bawah pagar 7.424 MiB: puncak terbaca nvidia-smi
        // bisa 1 MiB di atas hitungan driver (cuMemGetInfo), jadi pagar
        // internal dipatok 7.408 MiB agar tidak pernah melampaui 7.424 MiB.
        let cap_total = std::env::var("PASCAL_VRAM_CAP_MB").ok()
            .and_then(|v| v.parse::<u64>().ok()).map(|mb| mb << 20)
            .unwrap_or(7_408u64 << 20);
        // Mode A sidecar: sisihkan headroom dense di bawah pagar yang sama.
        // Pengecualian model dense penuh (is_dense_ffn): FFN-nya dipaging
        // lewat expert cache yang sama, dan working set per-tokennya
        // (seluruh layer) WAJIB muat di pool — reserve sidecar yang
        // memotong pool di bawah working set menyebabkan thrash LRU
        // setiap token (terukur di V4-Pro: hit-rate 40%, decode ~0,1 t/s).
        // Sidecar sudah di-unload get_entry sebelum model ini dimuat,
        // jadi reserve tidak perlu dipertahankan di jalur ini.
        let reserve_mb: u64 = if cfg.is_dense_ffn { 0 } else {
            std::env::var("PASCAL_VRAM_RESERVE_MB").ok()
                .and_then(|v| v.parse::<u64>().ok()).unwrap_or(0)
        };
        let cap_total = cap_total.saturating_sub(reserve_mb << 20);
        let cap_pool = cap_total.saturating_sub(used_before);
        let reserve = 320u64 << 20;
        let want_pool_raw = if cache_mb > 0 {
            (cache_mb as u64) << 20
        } else {
            free.saturating_sub(reserve)
        };
        let want_pool = want_pool_raw.min(cap_pool);
        if want_pool < (16u64 << 20) {
            bail!("VRAM sudah terpakai {} MiB sebelum pool; pagar {} MiB menyisakan {} MiB untuk expert cache (butuh >= 16 MiB)",
                used_before >> 20, cap_total >> 20, cap_pool >> 20);
        }
        let pool_bytes = want_pool & !255u64;
        let est_slots = (pool_bytes / 1_122_304).max(1);
        eprintln!("resident Terpakai: free={} MiB total={} MiB used_before_pool={} MiB pagar={} MiB | kompak slot est={} pool={} MiB{} (max_slice {} B)",
            free >> 20, total >> 20, used_before >> 20, cap_total >> 20, est_slots, pool_bytes >> 20,
            if want_pool < want_pool_raw { " [dipangkas pagar]" } else { "" }, max_slice);
        let cache_base = ctx.malloc(pool_bytes).map_err(|e| anyhow!("malloc pool {} MiB: {e}", pool_bytes >> 20))?;
        {
            let (f2, t2) = ctx.mem_get_info().map_err(|e| anyhow!("mem_get_info pasca-pool: {e}"))?;
            eprintln!("VRAM pasca-pool: terpakai={} MiB dari {} MiB (pagar {} MiB, sisa bebas {} MiB)",
                (t2 - f2) >> 20, t2 >> 20, cap_total >> 20, f2 >> 20);
        }
        let cache = ExpertCache::new(cache_base, pool_bytes as usize);
        // Staging pinned harus menampung satu slot expert utuh
        // (gate+up+down); model dense-hibrid (qwen35) punya slot
        // >32 MiB sehingga ukuran mengikuti max_slice terukur.
        let pinned = ctx
            .host_alloc((max_slice * 3).max(32 << 20))
            .map_err(|e| anyhow!("host_alloc pinned: {e}"))?;
        eprintln!("pinned staging: {} MiB", pinned.len() >> 20);

        Ok(Self { ctx, cfg, nudged: false, layers, output_norm, head, hc_head, ple_table, sessions, batch, embed_file, embed_base,
            embed_row_bytes, embed_dtype, embed_h, vocab, scratch, cache, counts: std::collections::HashMap::new(), page_va_misc: Vec::new(), pinned, profile: std::env::var("PASCAL_PROFILE").is_ok(), prof: [0.0; 9], prof_b: [0.0; 12], want_logits: false, logits_buf: Vec::new(), qsa: qsa_model, t_read: 0.0, t_dma: 0.0, t_cpu: 0.0, t_fill: 0.0, ssm_ptrs, kv_ptrs, conv_ord, cpu_pool: CpuTailPool::new(), batch_cap, rope_dim_prop })
    }

    fn embed_host(&self, token: u32) -> Result<Vec<f32>> {
        if token as usize >= self.vocab { bail!("token {token} di luar vocab {}", self.vocab); }
        let mut raw = vec![0u8; self.embed_row_bytes];
        self.embed_file.read_exact_at(&mut raw, self.embed_base + (token as usize * self.embed_row_bytes) as u64)
            .with_context(|| format!("pread embed token {token}"))?;
        let mut f = vec![0f32; self.embed_h];
        pascal_quant::dequant_to_f32(self.embed_dtype, &raw, self.embed_h, &mut f)
            .map_err(|e| anyhow!("dequant embed: {e}"))?;
        if self.cfg.embed_scale != 1.0 {
            for v in f.iter_mut() { *v *= self.cfg.embed_scale; }
        }
        Ok(f)
    }

    fn load_embed(&self, token: u32) -> Result<()> {
        let f = self.embed_host(token)?;
        self.ctx.copy_h2d(self.scratch.x, as_bytes(&f)).map_err(|e| anyhow!("upload embed: {e}"))?;
        if let Some(hc) = self.cfg.hc {
            let mut wide = Vec::with_capacity(f.len() * hc.count);
            for _ in 0..hc.count { wide.extend_from_slice(&f); }
            self.ctx.copy_h2d(self.scratch.xhc, as_bytes(&wide)).map_err(|e| anyhow!("upload embed xhc: {e}"))?;
        }
        Ok(())
    }

    /// Mixer hyper-connection: tulis input blok ([h]) ke s.xnorm dan injeksi
    /// terakhir ke s.hc_inj. Mengikuti ghost `HcMix::mix` (M=1).
    fn hc_mix(&self, mixer: &HcMixer) -> Result<()> {
        let hc = self.cfg.hc.ok_or_else(|| anyhow!("hc_mix tanpa konfigurasi hc"))?;
        let h = self.cfg.n_embd;
        let wide = hc.wide(h);
        let s = self.scratch;
        self.ctx.hc_norm_q(s.xhc, mixer.norm.va, s.xn, s.xq_wide, 1, hc.count as i32, h as i32, self.cfg.rms_eps)
            .map_err(|e| anyhow!("hc_norm: {e}"))?;
        if mixer.down.qtype == 0 {
            self.ctx.gemv_f32(mixer.down.va, s.xn, s.hc_li, mixer.down.n_out as i32, wide as i32, 0)
                .map_err(|e| anyhow!("hc down f32: {e}"))?;
        } else {
            self.ctx.linear_quant_q8_1(mixer.down.va, s.xq_wide, s.hc_li, mixer.down.qtype, 1, 1,
                mixer.down.n_out as i32, wide as i32, false, false, 0)
                .map_err(|e| anyhow!("hc down: {e}"))?;
        }
        self.ctx.hc_lo_inj_q(s.hc_li, s.hc_lo, s.xq, s.hc_inj, hc.low_rank as i32, hc.count as i32, 1)
            .map_err(|e| anyhow!("hc_lo_inj: {e}"))?;
        if mixer.up.qtype == 0 {
            self.ctx.gemv_f32(mixer.up.va, s.hc_lo, s.hc_gate, wide as i32, hc.low_rank as i32, 0)
                .map_err(|e| anyhow!("hc up f32: {e}"))?;
        } else {
            self.ctx.linear_quant_q8_1(mixer.up.va, s.xq, s.hc_gate, mixer.up.qtype, 1, 1,
                wide as i32, hc.low_rank as i32, false, false, 0)
                .map_err(|e| anyhow!("hc up: {e}"))?;
        }
        self.ctx.hc_gate_mean(s.xn, s.hc_gate, s.xnorm, hc.count as i32, h as i32)
            .map_err(|e| anyhow!("hc_gate_mean: {e}"))
    }

    /// Sebar keluaran blok `y_va` ([h]) ke semua stream dengan bobot injeksi terakhir.
    fn hc_combine(&self, y_va: u64) -> Result<()> {
        let hc = self.cfg.hc.ok_or_else(|| anyhow!("hc_combine tanpa konfigurasi hc"))?;
        self.ctx.hc_combine(self.scratch.xhc, y_va, self.scratch.hc_inj, hc.count as i32, self.cfg.n_embd as i32)
            .map_err(|e| anyhow!("hc_combine: {e}"))
    }

    /// PLE (ghost `PleLayer::apply`, M=1): gather n-gram -> key/value GPU ->
    /// gate per stream + konvolusi dilated di host -> tambah ke xhc.
    fn ple_apply(&mut self, li: usize, token: u32, slot: usize, xhc_va: u64) -> Result<()> {
        let pc = self.cfg.ple.clone().ok_or_else(|| anyhow!("PLE tanpa konfigurasi"))?;
        let table = self.ple_table.as_ref().ok_or_else(|| anyhow!("PLE tanpa tabel"))?;
        let hc = self.cfg.hc.ok_or_else(|| anyhow!("PLE tanpa hc"))?;
        let h = self.cfg.n_embd;
        let wide = hc.wide(h);
        let (key_va, value_va, norm_key, norm_query, norm_conv, conv_w) = {
            let pw = self.layers[li].ple.as_ref().ok_or_else(|| anyhow!("layer {li} tanpa bobot PLE"))?;
            (pw.key.va, pw.value.va, pw.norm_key_host.clone(), pw.norm_query_host.clone(),
             pw.norm_conv_host.clone(), pw.conv_host.clone())
        };
        let emb_w = pc.heads() * pc.head_dim;
        // jendela token: cur + prev (prev_plus1 oldest-first, 0 = tidak ada)
        let prev_old = self.sessions[slot].ple.as_ref().unwrap().prev_plus1.clone();
        let before = |back: usize| -> Option<u32> {
            // back=1 -> token sebelumnya = prev_old[prev_n-1], back=2 -> prev_old[0]
            let pn = prev_old.len();
            if back == 0 || back > pn { return None; }
            let v = prev_old[pn - back];
            if v == 0 { None } else { Some(v - 1) }
        };
        let mut ctx_tok = [token as u64; 3];
        let mut cut = false;
        for slot in 1..pc.ngram.min(3) {
            let t = if cut { None } else { before(slot) };
            cut = cut || t.is_none_or(|t| t == pc.eos);
            ctx_tok[slot] = if cut { pc.eos as u64 } else { t.unwrap() as u64 };
        }
        let mut emb = vec![0f32; emb_w];
        {
            use std::os::unix::fs::FileExt;
            let mut raw = vec![0u8; table.row_bytes];
            for order in 2..=pc.ngram.min(3) {
                let mut mixed = ctx_tok[0].wrapping_mul(pc.mult[0]);
                for j in 1..order { mixed ^= ctx_tok[j].wrapping_mul(pc.mult[j]); }
                for gi in 0..pc.per_gram {
                    let head = (order - 2) * pc.per_gram + gi;
                    let row = (mixed % pc.vocab[head] + pc.offsets[head]) as usize;
                    table.file.read_exact_at(&mut raw, table.base + (row * table.row_bytes) as u64)
                        .with_context(|| format!("pread PLE row {row}"))?;
                    pascal_quant::dequant_to_f32(GgmlType::Q8_0, &raw, pc.head_dim,
                        &mut emb[head * pc.head_dim..(head + 1) * pc.head_dim])
                        .map_err(|e| anyhow!("dequant PLE row {row}: {e}"))?;
                }
            }
        }
        let s = self.scratch;
        self.ctx.copy_h2d(s.ple_emb, as_bytes(&emb)).map_err(|e| anyhow!("upload PLE emb: {e}"))?;
        self.ctx.gemv_f32(key_va, s.ple_emb, s.ple_key, wide as i32, emb_w as i32, 0)
            .map_err(|e| anyhow!("PLE key: {e}"))?;
        self.ctx.gemv_f32(value_va, s.ple_emb, s.ple_value, h as i32, emb_w as i32, 0)
            .map_err(|e| anyhow!("PLE value: {e}"))?;
        let mut key = vec![0f32; wide];
        let mut value = vec![0f32; h];
        let mut xhc = vec![0f32; wide];
        self.ctx.copy_d2h(as_bytes_mut(&mut key), s.ple_key).map_err(|e| anyhow!("d2h PLE key: {e}"))?;
        self.ctx.copy_d2h(as_bytes_mut(&mut value), s.ple_value).map_err(|e| anyhow!("d2h PLE value: {e}"))?;
        self.ctx.copy_d2h(as_bytes_mut(&mut xhc), xhc_va).map_err(|e| anyhow!("d2h xhc PLE: {e}"))?;
        let eps = self.cfg.rms_eps;
        let rmsn = |x: &[f32], w: &[f32], out: &mut [f32]| {
            let ms: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let sc = 1.0 / (ms + eps).sqrt();
            for i in 0..x.len() { out[i] = x[i] * sc * w[i]; }
        };
        let sigmoid = |x: f32| if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { let e = x.exp(); e / (1.0 + e) };
        let mut gated = vec![0f32; wide];
        let mut normed = vec![0f32; wide];
        let (mut kn, mut q) = (vec![0f32; h], vec![0f32; h]);
        for st in 0..hc.count {
            let at = st * h;
            rmsn(&key[at..at + h], &norm_key[at..at + h], &mut kn);
            rmsn(&xhc[at..at + h], &norm_query[at..at + h], &mut q);
            let v: f32 = kn.iter().zip(&q).map(|(a, b)| a * b).sum::<f32>() / (h as f32).sqrt();
            let mag = v.abs().max(1e-6).sqrt();
            let gt = sigmoid(v.signum() * mag);
            for d in 0..h { gated[at + d] = value[d] * gt; }
            let mut tmp = vec![0f32; h];
            rmsn(&gated[at..at + h], &norm_conv[at..at + h], &mut tmp);
            normed[at..at + h].copy_from_slice(&tmp);
        }
        let hist = pc.hist();
        let st = self.sessions[slot].ple.as_mut().unwrap();
        let at_time = |t: isize, c: usize, hist_arr: &[f32], cur: &[f32]| -> f32 {
            if t >= 0 { cur[c] } else {
                let i = hist as isize + t;
                if i >= 0 { hist_arr[i as usize * wide + c] } else { 0.0 }
            }
        };
        let old_hist = st.conv_hist.clone();
        let mut conv_out = vec![0f32; wide];
        for c in 0..wide {
            let mut acc = 0f32;
            for tap in 0..pc.kernel {
                let back = ((pc.kernel - 1 - tap) * pc.ngram) as isize;
                acc += conv_w[c * pc.kernel + tap] * at_time(-back, c, &old_hist, &normed);
            }
            conv_out[c] = acc * sigmoid(acc);
        }
        for c in 0..wide { xhc[c] += gated[c] + conv_out[c]; }
        let mut new_hist = vec![0f32; hist * wide];
        for i in 0..hist {
            let t = 1isize - hist as isize + i as isize;
            for c in 0..wide { new_hist[i * wide + c] = at_time(t, c, &old_hist, &normed); }
        }
        st.conv_hist = new_hist;
        let pn = prev_old.len();
        let mut new_prev = vec![0u32; pn];
        for i in 0..pn {
            let back = pn - i;
            new_prev[i] = if back <= 1 { token + 1 } else { prev_old[i + 1] };
        }
        st.prev_plus1 = new_prev;
        self.ctx.copy_h2d(xhc_va, as_bytes(&xhc)).map_err(|e| anyhow!("upload xhc PLE: {e}"))?;
        Ok(())
    }

    fn is_cached(&self, layer_idx: usize, e: usize) -> bool {
        self.cache.contains((layer_idx as u16, e as u16))
    }
    fn can_cpu_q3k(&self, layer_idx: usize) -> bool {
        if std::env::var_os("PASCAL_NO_CPU_TAIL").is_some() { return false; }
        // CPU tail FFI memakai SiLU tetap; jalur GELU wajib GPU.
        if self.cfg.ffn_gelu_tanh || self.cfg.ffn_gelu_erf { return false; }
        let l = &self.layers[layer_idx];
        let k3 = l.gate.qtype == 11 && l.up.qtype == 11 && l.down.qtype == 11;
        let iq = |q: i32| matches!(q, 16 | 17 | 18 | 21 | 22 | 23);
        k3 || (iq(l.gate.qtype) && iq(l.up.qtype) && iq(l.down.qtype))
    }

    /// Pread gate/up/down tiap expert ke slot kontigu [gate|up|down] di ring
    /// pinned lalu SATU copy_h2d_async seluruh slot ke `dst_va` (stream 1).
    /// Pread expert berikutnya berjalan paralel dengan DMA sebelumnya.
    /// Pemanggil WAJIB ctx.stream_sync(1) sebelum memakai dst_va atau
    /// memanggil fungsi ini lagi (state ring lokal per panggilan).
    fn load_expert_slots_async(&mut self, layer_idx: usize, items: &[(usize, u64)]) -> Result<()> {
        if items.is_empty() { return Ok(()); }
        let ctx = self.ctx.clone();
        let (metas, offs, slot_size) = {
            let layer = &self.layers[layer_idx];
            let b0 = align256(layer.gate.slice_bytes);
            let b1 = align256(layer.up.slice_bytes);
            let b2 = align256(layer.down.slice_bytes);
            ([&layer.gate, &layer.up, &layer.down], [0usize, b0, b0 + b1], b0 + b1 + b2)
        };
        let cap = self.pinned.len();
        if slot_size > cap {
            bail!("slot expert {} B > pinned {} B", slot_size, cap);
        }
        let nbuf = (cap / slot_size).max(1);
        let mut pending = vec![false; nbuf];
        let mut tread = 0f64;
        let mut tdma = 0f64;
        for (idx, &(e, dst_va)) in items.iter().enumerate() {
            let r = idx % nbuf;
            if pending[r] {
                let t = Instant::now();
                ctx.stream_sync(1).map_err(|e| anyhow!("sync stream1 (reuse buf): {e}"))?;
                tdma += t.elapsed().as_secs_f64();
                for b in pending.iter_mut() { *b = false; }
            }
            let poff = r * slot_size;
            {
                let t = Instant::now();
                let dst = &mut self.pinned.as_mut_slice()[poff..poff + slot_size];
                for kind in 0..3 {
                    let m = metas[kind];
                    let o = offs[kind];
                    // Offset file slice expert: WAJIB lewat part_off+stride
                    // (fused gate_up gemma4), bukan e*slice_bytes.
                    let src_off = m.base + (m.part_off + e * m.stride) as u64;
                    m.file
                        .read_exact_at(&mut dst[o..o + m.slice_bytes], src_off)
                        .with_context(|| format!("pread expert layer {layer_idx} e={e} kind={kind}"))?;
                }
                tread += t.elapsed().as_secs_f64();
            }
            let slice = &self.pinned.as_slice()[poff..poff + slot_size];
            ctx.copy_h2d_async(dst_va, slice, 1)
                .map_err(|e| anyhow!("h2d async expert gagal: {e}"))?;
            pending[r] = true;
        }
        self.t_read += tread;
        self.t_dma += tdma;
        Ok(())
    }

    fn ensure_experts(&mut self, layer_idx: usize, experts: &[usize]) -> Result<(Vec<u64>, Vec<u64>, Vec<u64>)> {
        self.ensure_experts_x(layer_idx, experts, &std::collections::HashSet::new())
    }

    fn ensure_experts_x(&mut self, layer_idx: usize, experts: &[usize], extra_protect: &std::collections::HashSet<(u16, u16)>) -> Result<(Vec<u64>, Vec<u64>, Vec<u64>)> {
        let k = experts.len();
        let ctx = self.ctx.clone();
        let layer = &self.layers[layer_idx];
        let metas = [&layer.gate, &layer.up, &layer.down];
        let mut out = [vec![0u64; k], vec![0u64; k], vec![0u64; k]];
        let mut to_load: Vec<(usize, usize)> = Vec::new();
        // Semua key panggilan ini (hit maupun alokasi baru) tidak boleh
        // menjadi korban eviction selama panggilan berjalan.
        let mut protect: std::collections::HashSet<(u16, u16)> =
            experts.iter().map(|&e| (layer_idx as u16, e as u16)).collect();
        protect.extend(extra_protect.iter().copied());
        let b0 = align256(layer.gate.slice_bytes);
        let b1 = align256(layer.up.slice_bytes);
        let b2 = align256(layer.down.slice_bytes);
        let offs = [0usize, b0, b0 + b1];
        let slot_size = b0 + b1 + b2;
        for (i, &e) in experts.iter().enumerate() {
            let key = (layer_idx as u16, e as u16);
            if let Some(off) = self.cache.touch(key) {
                self.cache.hits += 1;
                for kind in 0..3 { out[kind][i] = self.cache.base + (off + offs[kind]) as u64; }
            } else {
                self.cache.misses += 1;
                let off = self.cache.allocate(key, slot_size, &protect)
                    .map_err(|e| anyhow!("alokasi slot expert {key:?}: {e}"))?;
                for kind in 0..3 { out[kind][i] = self.cache.base + (off + offs[kind]) as u64; }
                to_load.push((i, e));
            }
        }
        if !to_load.is_empty() {
            let items: Vec<(usize, u64)> = to_load.iter().map(|&(i, e)| (e, out[0][i])).collect();
            self.load_expert_slots_async(layer_idx, &items)?;
            let t = Instant::now();
            ctx.stream_sync(1).map_err(|e| anyhow!("sync stream1 akhir: {e}"))?;
            self.t_dma += t.elapsed().as_secs_f64();
        }
        Ok((out[0].clone(), out[1].clone(), out[2].clone()))
    }

    /// Isi slot cache yang masih kosong dengan expert Q3K yang paling sering
    /// dipilih router (frequency-based). Slot kosong = n_slots - (Q4K ter-cache).
    /// Dipanggil periodik dari loop decode; biaya DMA diamortisasi.
    pub fn fill_hot(&mut self, budget: usize) -> Result<()> {
        // Isi kapasitas yang masih bebas dengan kandidat terpopuler; jangan
        // menggusur expert yang sudah ter-cache (pemicu thrash).
        let free_bytes = self.cache.free_bytes();
        if free_bytes == 0 { return Ok(()); }
        let mut cands: Vec<(u32, u16, u16)> = self.counts.iter()
            .filter(|(k, _)| !self.is_cached(k.0 as usize, k.1 as usize))
            .map(|(k, v)| (*v, k.0, k.1)).collect();
        // Tie-break deterministik agar komposisi cache tidak bergantung urutan HashMap.
        cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let mut chosen: Vec<(u32, u16, u16)> = Vec::new();
        let mut used = 0usize;
        for (cnt, li, ei) in cands {
            if chosen.len() >= budget { break; }
            let l = &self.layers[li as usize];
            let sz = align256(l.gate.slice_bytes) + align256(l.up.slice_bytes) + align256(l.down.slice_bytes);
            if used + sz > free_bytes { continue; }
            used += sz;
            chosen.push((cnt, li, ei));
        }
        if chosen.is_empty() { return Ok(()); }
        chosen.sort_unstable_by_key(|&(_, li, _)| li);
        let mut i = 0;
        while i < chosen.len() {
            let li = chosen[i].1 as usize;
            let mut j = i;
            let mut exps: Vec<usize> = Vec::new();
            while j < chosen.len() && chosen[j].1 as usize == li { exps.push(chosen[j].2 as usize); j += 1; }
            self.ensure_experts(li, &exps)?;
            for k in i..j {
                let key = (chosen[k].1, chosen[k].2);
                self.cache.bump_freq(key, chosen[k].0);
            }
            i = j;
        }
        Ok(())
    }

    fn dump_stats(&self, tag: &str, va: u64, n: usize) -> Result<()> {
        let mut v = vec![0f32; n];
        self.ctx.copy_d2h(as_bytes_mut(&mut v), va).map_err(|e| anyhow!("dump {tag}: {e}"))?;
        let ss: f64 = v.iter().map(|x| (*x as f64) * (*x as f64)).sum();
        println!("DUMP {tag} norm={:.6} v0={:.5} v1={:.5} v2={:.5} v3={:.5}", ss.sqrt(), v[0], v[1], v[2], v[3]);
        // Biseksi paritas: tulis vektor penuh f32 LE bila prefix diminta.
        if let Ok(pfx) = std::env::var("PASCAL_DUMP_FILE") {
            let path = format!("{pfx}_{tag}.f32");
            let mut raw = Vec::with_capacity(n * 4);
            for x in &v { raw.extend_from_slice(&x.to_le_bytes()); }
            std::fs::write(&path, raw).map_err(|e| anyhow!("tulis dump {path}: {e}"))?;
        }
        Ok(())
    }

    fn dump_pos() -> usize {
        std::env::var("PASCAL_DUMP_POS").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
    }

    /// Badan FFN satu slot: shexp + expert GPU/CPU-tail -> hasil di s.ffn_out
    /// (tanpa add residual akhir; pemanggil yang menggabungkan).
    /// s.xq harus sudah berisi aktivasi terkuantisasi dari xnorm.
    fn ffn_launch(&mut self, li: usize, experts: &[usize], rw: &[f32], xnorm_h: &[f32], out_va: u64) -> Result<FfnPending> {
        let s = self.scratch;
        let h = self.cfg.n_embd;
        let n_ff = self.cfg.n_ff_expert;
        if self.layers[li].dense_ffn_only {
            // Layer dense murni (leading dense LFM2MoE): satu FFN lebar
            // penuh cfg.n_ff, bukan expert top-k. Bobot file-backed lewat
            // slot expert-cache 0; komputasi memakai buffer dense
            // (dgate/dup/dgated berukuran cfg.n_ff). s.xq sudah berisi
            // aktivasi terkuantisasi xnorm dari pemanggil.
            let nff_d = self.cfg.n_ff as i32;
            let (gva, uva, dva) = {
                let (g, u, d) = self.ensure_experts(li, &[0])?;
                (g[0], u[0], d[0])
            };
            let l = &self.layers[li];
            let (gqt, uqt, dqt) = (l.gate.qtype, l.up.qtype, l.down.qtype);
            let c = &self.ctx;
            c.linear_quant_q8_1(gva, s.xq, s.dgate, gqt, 1, 1, nff_d, h as i32, false, false, 0).map_err(|e| anyhow!("dense-only gate: {e}"))?;
            c.linear_quant_q8_1(uva, s.xq, s.dup, uqt, 1, 1, nff_d, h as i32, false, false, 0).map_err(|e| anyhow!("dense-only up: {e}"))?;
            self.ffn_act(s.dgate, s.dup, s.dgated, nff_d)?;
            c.quantize_act_q8_1(s.dgated, s.dgated_q8, 1, nff_d).map_err(|e| anyhow!("dense-only q8: {e}"))?;
            c.linear_quant_q8_1(dva, s.dgated_q8, out_va, dqt, 1, 1, h as i32, nff_d, false, false, 0).map_err(|e| anyhow!("dense-only down: {e}"))?;
            return Ok(FfnPending { rx: None, gpu_n: 1, ns: 0, scale: 1.0, out_va, t_ffn: Instant::now(), load: 0.0, sx: 0.0, job: 0.0 });
        }
        let ktop = self.cfg.n_expert_used;
        let mut sx_secs = 0.0f64;
            let t_sx = Instant::now();
            let mut gpu_pos: Vec<(usize, usize)> = Vec::new();
            let mut cpu_pos: Vec<(usize, usize)> = Vec::new();
            for (i, &e) in experts.iter().enumerate() {
                if self.is_cached(li, e) || !self.can_cpu_q3k(li) {
                    gpu_pos.push((i, e));
                } else {
                    cpu_pos.push((i, e));
                }
            }
            self.cache.misses += cpu_pos.len() as u64;
            // Spawn worker CPU tail SEKARANG: berjalan paralel dengan pread+DMA
            // dan GPU FFN. Pointer slice mmap aman dikirim antar thread.
            // Shexp gate/up (stream0): berjalan paralel dengan pread+DMA CPU tail.
            // Bobot sigmoid = sigmoid(<xnorm, gate_inp>) dihitung di host.
            let mut w_sx = 0f32;
            let ns = self.cfg.n_ff_shexp.unwrap_or(0);
            let t3sx = Instant::now();
            if ns > 0 {
                if let Some(sx) = &self.layers[li].shexp {
                    let dot: f32 = xnorm_h.iter().zip(&sx.gate_inp_host).map(|(a, b)| a * b).sum();
                    w_sx = (1.0 / (1.0 + (-dot as f64).exp())) as f32;
                    let c = &self.ctx;
                    c.linear_quant_q8_1(sx.gate.va, s.xq, s.sx_gate, sx.gate.qtype, 1, 1, ns as i32, h as i32, false, false, 0).map_err(|e| anyhow!("sx gate: {e}"))?;
                    c.linear_quant_q8_1(sx.up.va, s.xq, s.sx_up, sx.up.qtype, 1, 1, ns as i32, h as i32, false, false, 0).map_err(|e| anyhow!("sx up: {e}"))?;
                    self.ffn_act(s.sx_gate, s.sx_up, s.sx_gated, ns as i32)?;
                    c.quantize_act_q8_1(s.sx_gated, s.sx_gated_q8, 1, ns as i32).map_err(|e| anyhow!("sx q8: {e}"))?;
                }
            }
            if self.profile { P3_SX_NS.fetch_add(t3sx.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); } sx_secs = t_sx.elapsed().as_secs_f64();
            let gpu_experts: Vec<usize> = gpu_pos.iter().map(|&(_, e)| e).collect();
            let t_load = Instant::now();
            let (gate_vas, up_vas, down_vas) = if gpu_pos.is_empty() {
                (Vec::new(), Vec::new(), Vec::new())
            } else {
                self.ensure_experts(li, &gpu_experts)?
            };
            let load_secs = if self.profile { t_load.elapsed().as_secs_f64() } else { 0.0 };
            let t_ffn = Instant::now();
            let gpu_n = gpu_pos.len();
            let scale = self.cfg.expert_weights_scale;
            // Launch GPU FFN untuk expert yang ada di cache (async stream0)
            if gpu_n > 0 {
                let mut wt = vec![0u64; 3 * gpu_n];
                for i in 0..gpu_n {
                    wt[i] = gate_vas[i];
                    wt[gpu_n + i] = up_vas[i];
                    wt[2 * gpu_n + i] = down_vas[i];
                }
                self.ctx.copy_h2d(s.exp_table, as_bytes(&wt)).map_err(|e| anyhow!("upload exp table: {e}"))?;
                // Bobot router GPU + shexp (baris terakhir down_partial).
                let mut w_all: Vec<f32> = gpu_pos.iter().map(|&(i, _)| rw[i]).collect();
                if ns > 0 {
                    // moe_combine mengalikan SEMUA baris dengan scale; kompensasi
                    // shexp agar gating sigmoid-nya tidak ikut diskala.
                    w_all.push(if scale != 1.0 { w_sx / scale } else { w_sx });
                }
                self.ctx.copy_h2d(s.router_w, as_bytes(&w_all)).map_err(|e| anyhow!("upload router_w gpu: {e}"))?;
                let l = &self.layers[li];
                self.ctx.linear_quant_q8_1(s.exp_table, s.xq, s.gate_out, l.gate.qtype, gpu_n as i32, 1, n_ff as i32, h as i32, true, false, 0).map_err(|e| anyhow!("gate: {e}"))?;
                self.ctx.linear_quant_q8_1(s.exp_table + (gpu_n * 8) as u64, s.xq, s.up_out, l.up.qtype, gpu_n as i32, 1, n_ff as i32, h as i32, true, false, 0).map_err(|e| anyhow!("up: {e}"))?;
                if let Some(gb) = &l.gate_bias {
                    self.add_expert_bias_rows(gb, &gpu_experts, s.gate_out, n_ff)?;
                }
                if let Some(ub) = &l.up_bias {
                    self.add_expert_bias_rows(ub, &gpu_experts, s.up_out, n_ff)?;
                }
                self.ffn_act(s.gate_out, s.up_out, s.gated, (gpu_n * n_ff) as i32)?;
                self.ctx.quantize_act_q8_1(s.gated, s.gated_q8, gpu_n as i32, n_ff as i32).map_err(|e| anyhow!("q8 gated: {e}"))?;
                self.ctx.linear_quant_q8_1(s.exp_table + (2 * gpu_n * 8) as u64, s.gated_table, s.down_partial, l.down.qtype, gpu_n as i32, 1, h as i32, n_ff as i32, true, true, 0).map_err(|e| anyhow!("down: {e}"))?;
                if let Some(db) = &l.down_bias {
                    self.add_expert_bias_rows(db, &gpu_experts, s.down_partial, h)?;
                }
                // Down shexp: tulis ke baris ke-gpu_n down_partial (diluar baris routed).
                if let Some(sx) = &l.shexp {
                    self.ctx.linear_quant_q8_1(sx.down.va, s.sx_gated_q8, s.down_partial + (gpu_n * h * 4) as u64, sx.down.qtype, 1, 1, h as i32, ns as i32, false, false, 0).map_err(|e| anyhow!("sx down: {e}"))?;
                }
                let k_comb = gpu_n + if ns > 0 { 1 } else { 0 };
                self.ctx.moe_combine(out_va, s.down_partial, s.router_w, k_comb as i32, h as i32, scale).map_err(|e| anyhow!("combine: {e}"))?;
            } else if ns > 0 {
                // Tanpa expert GPU (semua di CPU tail): shexp tetap dari GPU.
                if let Some(sx) = &self.layers[li].shexp {
                    self.ctx.linear_quant_q8_1(sx.down.va, s.sx_gated_q8, s.down_partial, sx.down.qtype, 1, 1, h as i32, ns as i32, false, false, 0).map_err(|e| anyhow!("sx down: {e}"))?;
                    let w = if scale != 1.0 { w_sx / scale } else { w_sx };
                    self.ctx.copy_h2d(s.router_w, as_bytes(&[w])).map_err(|e| anyhow!("upload router_w sx: {e}"))?;
                    self.ctx.moe_combine(out_va, s.down_partial, s.router_w, 1, h as i32, scale).map_err(|e| anyhow!("combine sx: {e}"))?;
                }
            }
            // Submit CPU tail SETELAH kernel GPU FFN diluncurkan supaya main
            // thread tidak menunda peluncuran GPU saat OpenMP worker bersaing
            // memperebutkan core; join worker di bawah menunggu keduanya.
            if self.profile { P_LAUNCH_NS.fetch_add(t_ffn.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); }
            let t_job = Instant::now();
            let tail_handle = if cpu_pos.is_empty() { None } else {
                let l = &self.layers[li];
                let job = CpuTailJob {
                    h, n_ff, scale: self.cfg.expert_weights_scale,
                    qgate: l.gate.qtype, qup: l.up.qtype, qdown: l.down.qtype,
                    slices: cpu_pos.iter().map(|&(_, e)| [
                        l.gate.slice_ptr(e) as usize,
                        l.up.slice_ptr(e) as usize,
                        l.down.slice_ptr(e) as usize]).collect(),
                    weights: cpu_pos.iter().map(|&(i, _)| rw[i]).collect(),
                    x: xnorm_h.to_vec(),
                };
                Some(self.cpu_pool.submit(job))
            };
            let job_secs = if self.profile { t_job.elapsed().as_secs_f64() } else { 0.0 };
            Ok(FfnPending { rx: tail_handle, gpu_n, ns, scale, out_va, t_ffn, load: load_secs, sx: sx_secs, job: job_secs })
    }

    /// Selesaikan FFN yang diluncurkan `ffn_launch`: tunggu CPU tail,
    /// gabungkan ke out_va. Mengembalikan detik ffn (profil).
    fn ffn_finish(&mut self, pend: FfnPending) -> Result<f64> {
        let s = self.scratch;
        let h = self.cfg.n_embd;
            // Tunggu GPU FFN (sudah berjalan paralel dengan CPU tail), lalu
            // join worker dan gabungkan hasilnya.
            let mut cpu_vec: Option<Vec<f32>> = None;
            if let Some(rx) = pend.rx {
                let tr = Instant::now();
                cpu_vec = Some(rx.recv().expect("cpu tail worker panic"));
                if self.profile { P_RECV_NS.fetch_add(tr.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); self.t_cpu += pend.t_ffn.elapsed().as_secs_f64(); }
            }
            if pend.gpu_n > 0 {
                let tsy = Instant::now();
                self.ctx.stream_sync(0).map_err(|e| anyhow!("sync ffn: {e}"))?;
                if self.profile { P_SYNC_NS.fetch_add(tsy.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); }
                let tub = Instant::now();
                if let Some(cv) = &cpu_vec {
                    self.ctx.copy_h2d(s.ffn_cpu, as_bytes(cv)).map_err(|e| anyhow!("upload ffn_cpu: {e}"))?;
                    self.ctx.add_inplace(pend.out_va, s.ffn_cpu, h as i32).map_err(|e| anyhow!("add cpu ffn: {e}"))?;
                }
                if self.profile { P_UPBUF_NS.fetch_add(tub.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); }
            } else if let Some(cv) = &cpu_vec {
                if pend.ns > 0 {
                    // shexp sudah ditulis ke ffn_out lebih awal: jangan ditimpa.
                    self.ctx.copy_h2d(s.ffn_cpu, as_bytes(cv)).map_err(|e| anyhow!("upload cpu ffn: {e}"))?;
                    self.ctx.add_inplace(pend.out_va, s.ffn_cpu, h as i32).map_err(|e| anyhow!("add cpu ffn shexp: {e}"))?;
                } else {
                    self.ctx.copy_h2d(pend.out_va, as_bytes(cv)).map_err(|e| anyhow!("upload cpu ffn: {e}"))?;
                }
            }
        if self.profile { self.ctx.stream_sync(0).ok(); }
        Ok(if self.profile { pend.t_ffn.elapsed().as_secs_f64() } else { 0.0 })
    }

    fn ffn_compute(&mut self, li: usize, experts: &[usize], rw: &[f32], xnorm_h: &[f32]) -> Result<FfnTimes> {
        let out_va = self.scratch.ffn_out;
        let pend = self.ffn_launch(li, experts, rw, xnorm_h, out_va)?;
        let (load, sx, job) = (pend.load, pend.sx, pend.job);
        let ffn = self.ffn_finish(pend)?;
        Ok(FfnTimes { load, sx, job, ffn })
    }


    fn qsa_rope_partial(v: &mut [f32], n_rot: usize, pos: f32, theta_scale: f32) {
        let half = n_rot / 2;
        for d in 0..half {
            let theta = pos * theta_scale.powf(d as f32);
            let (s, c) = theta.sin_cos();
            let x0 = v[d];
            let x1 = v[d + half];
            v[d] = x0 * c - x1 * s;
            v[d + half] = x0 * s + x1 * c;
        }
    }

    fn qsa_layer_norm(v: &mut [f32], w: &[f32], eps: f32) {
        let ss: f32 = v.iter().map(|x| x * x).sum();
        let inv = 1.0 / (ss / v.len() as f32 + eps).sqrt();
        for i in 0..v.len() { v[i] *= inv * w[i]; }
    }

    /// Update pool indexer untuk token pos dan (bila melewati batas dense)
    /// hitung top-k block + ids token terpilih untuk sparse attention.
    fn qsa_step(&self, slot: usize, li: usize, pos: usize, xnorm_va: u64) -> Result<Option<Vec<i32>>> {
        let Some(qm) = &self.qsa else { return Ok(None); };
        let Some(qw) = &self.layers[li].qsa else { return Ok(None); };
        let Some(qsa_slot) = &self.sessions[slot].qsa else { return Ok(None); };
        // Proyeksi k indexer dari xnorm (F32 gemv) lalu update blok pool host.
        // Optimasi: hitung k_proj DAN q_proj sekaligus (dua gemv) lalu SATU
        // d2h gabungan [kraw | qraw] — mengurangi roundtrip D2H per layer.
        let q_dim_all = qm.heads * qm.dim;
        self.ctx.gemv_f32(qw.k_proj.va, xnorm_va, qm.scratch.kraw, qm.dim as i32, self.cfg.n_embd as i32, 0)
            .map_err(|e| anyhow!("qsa k_proj: {e}"))?;
        self.ctx.gemv_f32(qw.q_proj.va, xnorm_va, qm.scratch.qraw, q_dim_all as i32, self.cfg.n_embd as i32, 0)
            .map_err(|e| anyhow!("qsa q_proj: {e}"))?;
        let mut fused = vec![0f32; qm.dim + q_dim_all];
        self.ctx.copy_d2h(as_bytes_mut(&mut fused), qm.scratch.kraw)
            .map_err(|e| anyhow!("qsa d2h fused: {e}"))?;
        let mut kraw = vec![0f32; qm.dim];
        kraw.copy_from_slice(&fused[..qm.dim]);
        let theta_scale = (self.cfg.rope_base as f32).powf(-2.0 / self.cfg.n_rot as f32);
        {
            let mut st = qsa_slot.borrow_mut();
            let ls = st.layers[li].as_mut().ok_or_else(|| anyhow!("qsa state layer {li} hilang"))?;
            for j in 0..qm.dim { ls.acc[j] += kraw[j]; }
            ls.cnt += 1;
            if ls.cnt == qw.idx_block {
                let inv_n = 1.0f32 / qw.idx_block as f32;
                let mut bv = vec![0f32; qm.dim];
                for j in 0..qm.dim { bv[j] = ls.acc[j] * inv_n; }
                Self::qsa_layer_norm(&mut bv, &qw.k_norm_host, self.cfg.rms_eps);
                let block_start = (pos + 1 - qw.idx_block) as f32;
                Self::qsa_rope_partial(&mut bv, self.cfg.n_rot, block_start, theta_scale);
                ls.pool.extend_from_slice(&bv);
                ls.acc.fill(0.0);
                ls.cnt = 0;
            }
        }
        let n_kv = pos + 1;
        if n_kv <= qw.dense_limit { return Ok(None); }
        // Query indexer sudah ikut d2h fused di atas; tinggal norm+rope.
        let q_dim = qm.heads * qm.dim;
        let mut qraw = vec![0f32; q_dim];
        qraw.copy_from_slice(&fused[qm.dim..qm.dim + q_dim]);
        for h in 0..qm.heads {
            let sl = &mut qraw[h * qm.dim..(h + 1) * qm.dim];
            Self::qsa_layer_norm(sl, &qw.q_norm_host, self.cfg.rms_eps);
            Self::qsa_rope_partial(sl, self.cfg.n_rot, pos as f32, theta_scale);
        }
        let n_blocks = n_kv / qw.idx_block;
        let tail = n_kv % qw.idx_block;
        let top_blocks = qm.top_k / qw.idx_block;
        let st = qsa_slot.borrow();
        let ls = st.layers[li].as_ref().ok_or_else(|| anyhow!("qsa state layer {li} hilang"))?;
        if ls.pool.len() / qm.dim < n_blocks {
            bail!("qsa pool kurang: {} blok vs butuh {}", ls.pool.len() / qm.dim, n_blocks);
        }
        let inv_sqrt = 1.0f32 / (qm.dim as f32).sqrt();
        let mut scores: Vec<(f32, usize)> = Vec::with_capacity(n_blocks);
        for b in 0..n_blocks {
            let pool = &ls.pool[b * qm.dim..(b + 1) * qm.dim];
            let mut total = 0f32;
            for h in 0..qm.heads {
                let qh = &qraw[h * qm.dim..(h + 1) * qm.dim];
                let mut dot = 0f32;
                for j in 0..qm.dim { dot += qh[j] * pool[j]; }
                if dot > 0.0 { total += dot; }
            }
            scores.push((total * inv_sqrt, b));
        }
        drop(st);
        let sel_blocks: Vec<usize> = if n_blocks <= top_blocks {
            (0..n_blocks).collect()
        } else {
            scores.sort_unstable_by(|a, b| {
                b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1))
            });
            let mut v: Vec<usize> = scores[..top_blocks].iter().map(|x| x.1).collect();
            v.sort_unstable();
            v
        };
        let mut ids: Vec<i32> = Vec::with_capacity(sel_blocks.len() * qw.idx_block + tail);
        for b in sel_blocks {
            for c in 0..qw.idx_block { ids.push((b * qw.idx_block + c) as i32); }
        }
        for t in 0..tail { ids.push((n_blocks * qw.idx_block + t) as i32); }
        Ok(Some(ids))
    }

    pub fn decode_step(&mut self, token: u32, pos: usize, want_logits: bool, slot: usize) -> Result<(u32, Vec<f32>)> {
        let mut pe = 0f64; let mut pa = 0f64; let mut pl = 0f64; let mut pf = 0f64; let mut po = 0f64; let mut ph = 0f64; let mut pcls = 0f64; let mut psx = 0f64; let mut pjob = 0f64;
        let t_embed = Instant::now();
        self.load_embed(token)?;
        if self.profile { pe += t_embed.elapsed().as_secs_f64(); }
        if (std::env::var("PASCAL_DUMP_LAYER").ok().as_deref() == Some("embed") || std::env::var_os("PASCAL_DUMP_ALL").is_some()) && pos == Self::dump_pos() {
            self.dump_stats("gpu_embed", self.scratch.x, self.cfg.n_embd)?;
        }
        let h = self.cfg.n_embd;
        let nv = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim;
        let q_dim = nv * hd;
        let kv_dim = nkv * hd;
        let qkv_n_out = q_dim + 2 * kv_dim;
        let n_ff = self.cfg.n_ff_expert;
        let ktop = self.cfg.n_expert_used;
        let s = self.scratch;
        if slot >= self.sessions.len() { bail!("slot sesi {slot} di luar jangkauan ({})", self.sessions.len()); }
        let sess_kv_k = self.sessions[slot].kv_k_tab.clone();
        let sess_kv_v = self.sessions[slot].kv_v_tab.clone();
        let sess_ssm_conv = self.sessions[slot].ssm_conv.clone();
        let sess_ssm_rec = self.sessions[slot].ssm_rec.clone();
        let mut rec_ord = 0usize;
        for li in 0..self.layers.len() {
            if spark_skip_layer(li) { continue; }
            let t_pre = Instant::now();
            let mut t_sub = Instant::now();
            if self.layers[li].ple.is_some() { let xv = s.xhc; self.ple_apply(li, token, slot, xv)?; }
            let l = &self.layers[li];
            let hd_l = self.cfg.layer_head_dim(li);
            let nkv_l = self.cfg.layer_kv_heads(li);
            let q_dim_l = nv * hd_l;
            let kv_dim_l = nkv_l * hd_l;
            let has_hc = l.hc.is_some();
            if let Some(conv) = &l.shortconv {
                if let Some(mix) = &l.hc { self.hc_mix(&mix[0])?; } else {
                    self.ctx.rmsnorm(s.x, l.attn_norm.va, s.xnorm, 1, h as i32, self.cfg.rms_eps).map_err(|e| anyhow!("rmsnorm attn conv: {e}"))?;
                }
                if std::env::var_os("PASCAL_DUMP_ALL").is_some() && pos == Self::dump_pos() {
                    self.dump_stats(&format!("dsp_xn_L{li}"), s.xnorm, h)?;
                }
                self.ctx.quantize_act_q8_1(s.xnorm, s.xq, 1, h as i32).map_err(|e| anyhow!("q8 conv: {e}"))?;
                self.ctx.linear_quant_q8_1(conv.in_proj.va, s.xq, s.conv_in, conv.in_proj.qtype, 1, 1, (3 * h) as i32, h as i32, false, false, 0).map_err(|e| anyhow!("shortconv in: {e}"))?;
                let cord = self.conv_ord[li].unwrap();
                self.ctx.shortconv(s.conv_in, conv.conv_w, self.sessions[slot].conv_state[cord], s.conv_y, 1, h as i32, conv.kernel as i32).map_err(|e| anyhow!("shortconv: {e}"))?;
                if std::env::var_os("PASCAL_DUMP_ALL").is_some() && pos == Self::dump_pos() {
                    self.ctx.stream_sync(0).ok();
                    self.dump_stats(&format!("dsp_convy_L{li}"), s.conv_y, h)?;
                    self.dump_stats(&format!("dsp_convin_L{li}"), s.conv_in, 3 * h)?;
                }
                self.ctx.quantize_act_q8_1(s.conv_y, s.conv_y_q8, 1, h as i32).map_err(|e| anyhow!("q8 conv y: {e}"))?;
                self.ctx.linear_quant_q8_1(conv.out_proj.va, s.conv_y_q8, s.proj, conv.out_proj.qtype, 1, 1, h as i32, h as i32, false, false, 0).map_err(|e| anyhow!("shortconv out: {e}"))?;
                if l.hc.is_some() { self.hc_combine(s.proj)?; } else {
                    if let Some(pn) = &l.post_attn_norm {
                        self.ctx.rmsnorm(s.proj, pn.va, s.proj, 1, h as i32, self.cfg.rms_eps).map_err(|e| anyhow!("post attn norm conv: {e}"))?;
                    }
                    self.ctx.add_inplace(s.x, s.proj, h as i32).map_err(|e| anyhow!("add conv: {e}"))?;
                }
                if std::env::var_os("PASCAL_DUMP_ALL").is_some() && pos == Self::dump_pos() {
                    self.ctx.stream_sync(0).ok();
                    self.dump_stats(&format!("dsp_ffninp_L{li}"), s.x, h)?;
                }
            } else if let Some(sw) = &l.recurrent {
                let sc = self.cfg.ssm.ok_or_else(|| anyhow!("ssm config hilang"))?;
                let inner = sc.inner_size;
                let conv_ch = sc.conv_channels();
                let key_dim = sc.key_dim();
                let nk = sc.n_k_heads();
                let nv = sc.n_v_heads();
                let sdim = sc.state_size;
                let kk = sc.conv_kernel;
                if let Some(mix) = &l.hc { self.hc_mix(&mix[0])?; } else {
                    self.ctx.rmsnorm(s.x, l.attn_norm.va, s.xnorm, 1, h as i32, self.cfg.rms_eps).map_err(|e| anyhow!("rmsnorm attn rec: {e}"))?;
                }
                self.ctx.quantize_act_q8_1(s.xnorm, s.xq, 1, h as i32).map_err(|e| anyhow!("q8 rec: {e}"))?;
                let (z_va, beta_va, alpha_va) = if sw.fused_qkv {
                    self.ctx.linear_quant_q8_1(sw.qkv.va, s.xq, s.ssm_qkv, sw.qkv.qtype, 1, 1, (conv_ch + inner) as i32, h as i32, false, false, 0)
                        .map_err(|e| anyhow!("ssm qkv+gate: {e}"))?;
                    (s.ssm_qkv + (conv_ch * 4) as u64, s.ssm_beta, s.ssm_beta + (nv * 4) as u64)
                } else {
                    self.ctx.linear_quant_q8_1(sw.qkv.va, s.xq, s.ssm_qkv, sw.qkv.qtype, 1, 1, conv_ch as i32, h as i32, false, false, 0)
                        .map_err(|e| anyhow!("ssm qkv: {e}"))?;
                    self.ctx.linear_quant_q8_1(sw.gate.va, s.xq, s.ssm_z, sw.gate.qtype, 1, 1, inner as i32, h as i32, false, false, 0)
                        .map_err(|e| anyhow!("ssm gate: {e}"))?;
                    (s.ssm_z, s.ssm_beta, s.ssm_alpha)
                };
                if sw.fused_ba {
                    self.ctx.gemv_f32(sw.beta.va, s.xnorm, beta_va, (2 * nv) as i32, h as i32, 0)
                        .map_err(|e| anyhow!("ssm beta+alpha: {e}"))?;
                } else {
                    self.ctx.gemv_f32(sw.beta.va, s.xnorm, beta_va, nv as i32, h as i32, 0)
                        .map_err(|e| anyhow!("ssm beta: {e}"))?;
                    self.ctx.gemv_f32(sw.alpha.va, s.xnorm, alpha_va, nv as i32, h as i32, 0)
                        .map_err(|e| anyhow!("ssm alpha: {e}"))?;
                }
                if self.profile { self.ctx.stream_sync(0).ok(); P4_RPROJ_NS.fetch_add(t_sub.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); t_sub = Instant::now(); }
                let params = SsmParamsRaw {
                    qkv_va: s.ssm_qkv, z_gate_va: z_va, beta_va,
                    alpha_va, conv_w_va: sw.conv1d.va,
                    conv_state_va: sess_ssm_conv[rec_ord], a_va: sw.a.va, dt_bias_va: sw.dt_bias.va,
                    norm_va: sw.norm.va, rec_state_va: sess_ssm_rec[rec_ord], out_va: s.ssm_y,
                    conv_channels: conv_ch as i32, key_dim: key_dim as i32,
                    n_k_heads: nk as i32, n_v_heads: nv as i32, state_dim: sdim as i32,
                    conv_k: kk as i32, eps: self.cfg.rms_eps, gate_sigmoid: if self.cfg.ssm_gate_sigmoid { 1 } else { 0 }, stream_id: 0,
                };
                self.ctx.ssm_decode(&params).map_err(|e| anyhow!("ssm delta: {e}"))?;
                if self.profile { self.ctx.stream_sync(0).ok(); P4_RSSM_NS.fetch_add(t_sub.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); t_sub = Instant::now(); }
                self.ctx.quantize_act_q8_1(s.ssm_y, s.ssm_y_q8, 1, inner as i32)
                    .map_err(|e| anyhow!("q8 ssm out: {e}"))?;
                self.ctx.linear_quant_q8_1(sw.out.va, s.ssm_y_q8, s.proj, sw.out.qtype, 1, 1, h as i32, inner as i32, false, false, 0)
                    .map_err(|e| anyhow!("ssm out: {e}"))?;
                if l.hc.is_some() { self.hc_combine(s.proj)?; } else {
                    self.ctx.add_inplace(s.x, s.proj, h as i32).map_err(|e| anyhow!("add ssm: {e}"))?;
                }
                if self.profile { self.ctx.stream_sync(0).ok(); P4_ROUT_NS.fetch_add(t_sub.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); }
                rec_ord += 1;
            } else {
            if let Some(mix) = &l.hc { self.hc_mix(&mix[0])?; } else {
                self.ctx.rmsnorm(s.x, l.attn_norm.va, s.xnorm, 1, h as i32, self.cfg.rms_eps).map_err(|e| anyhow!("rmsnorm attn: {e}"))?;
            }
            self.ctx.quantize_act_q8_1(s.xnorm, s.xq, 1, h as i32).map_err(|e| anyhow!("q8 x: {e}"))?;
            let qsa_ids = self.qsa_step(slot, li, pos, s.xnorm)?;
            if l.qkv_single != 0 {
                // qkv gabungan: satu matrix kontinu, y = q||k||v (satu peluncuran)
                self.ctx.linear_quant_q8_1(l.qkv_single, s.xq, s.q, l.wq.qtype, 1, 1, qkv_n_out as i32, h as i32, false, false, 0).map_err(|e| anyhow!("qkv: {e}"))?;
                if std::env::var("PASCAL_DUMP_QKV").is_ok() && pos == 0 {
                    self.dump_stats(&format!("gpu_qkv_L{li}"), s.q, qkv_n_out)?;
                }
            } else {
                if self.cfg.attn_q_gate() {
                    self.ctx.linear_quant_q8_1(l.wq.va, s.xq, s.q_full, l.wq.qtype, 1, 1, (2 * q_dim_l) as i32, h as i32, false, false, 0).map_err(|e| anyhow!("qproj gated: {e}"))?;
                    self.ctx.qgate_split(s.q_full, s.q, s.gate_q, nv as i32, hd_l as i32).map_err(|e| anyhow!("qgate split: {e}"))?;
                } else {
                    self.ctx.linear_quant_q8_1(l.wq.va, s.xq, s.q, l.wq.qtype, 1, 1, q_dim_l as i32, h as i32, false, false, 0).map_err(|e| anyhow!("qproj: {e}"))?;
                }
                if l.wk.qtype == 0 {
                    self.ctx.gemv_f32(l.wk.va, s.xnorm, s.k, kv_dim_l as i32, h as i32, 0).map_err(|e| anyhow!("kproj f32: {e}"))?;
                } else {
                    self.ctx.linear_quant_q8_1(l.wk.va, s.xq, s.k, l.wk.qtype, 1, 1, kv_dim_l as i32, h as i32, false, false, 0).map_err(|e| anyhow!("kproj: {e}"))?;
                }
                if l.wv.qtype == 0 {
                    self.ctx.gemv_f32(l.wv.va, s.xnorm, s.v, kv_dim_l as i32, h as i32, 0).map_err(|e| anyhow!("vproj f32: {e}"))?;
                } else {
                    self.ctx.linear_quant_q8_1(l.wv.va, s.xq, s.v, l.wv.qtype, 1, 1, kv_dim_l as i32, h as i32, false, false, 0).map_err(|e| anyhow!("vproj: {e}"))?;
                }
            }
            if let Some(b) = &l.q_bias {
                self.ctx.add_inplace(s.q, b.va, q_dim_l as i32).map_err(|e| anyhow!("q bias: {e}"))?;
            }
            if let Some(b) = &l.k_bias {
                self.ctx.add_inplace(s.k, b.va, kv_dim_l as i32).map_err(|e| anyhow!("k bias: {e}"))?;
            }
            if let Some(b) = &l.v_bias {
                self.ctx.add_inplace(s.v, b.va, kv_dim_l as i32).map_err(|e| anyhow!("v bias: {e}"))?;
            }
            if let Some(qn) = &l.q_norm {
                if std::env::var_os("PASCAL_LFM3_NO_QKNORM").is_none() {
                    self.ctx.rmsnorm(s.q, qn.va, s.q, nv as i32, hd_l as i32, self.cfg.rms_eps).map_err(|e| anyhow!("qnorm: {e}"))?;
                }
            }
            if let Some(kn) = &l.k_norm {
                if std::env::var_os("PASCAL_LFM3_NO_QKNORM").is_none() {
                    self.ctx.rmsnorm(s.k, kn.va, s.k, nkv_l as i32, hd_l as i32, self.cfg.rms_eps).map_err(|e| anyhow!("knorm: {e}"))?;
                }
            }
            if l.v_norm && !self.cfg.gemma_no_vnorm {
                self.ctx.rmsnorm(s.v, s.ones, s.v, nkv_l as i32, hd_l as i32, self.cfg.rms_eps).map_err(|e| anyhow!("vnorm: {e}"))?;
            }
            let (rdim, ifreq) = Self::layer_rope(&self.cfg, li, s.inv_freq, s.inv_freq_swa, s.inv_freq_prop, self.rope_dim_prop);
            let rp_q = RopeParamsRaw { n_heads: nv as i32, head_dim: hd_l as i32, rope_dim: rdim as i32, style: 0, pos_offset: pos as i32 };
            if rdim > 0 {
                self.ctx.rope(s.q, ifreq, &rp_q, 1).map_err(|e| anyhow!("rope q: {e}"))?;
                let rp_k = RopeParamsRaw { n_heads: nkv_l as i32, ..rp_q };
                self.ctx.rope(s.k, ifreq, &rp_k, 1).map_err(|e| anyhow!("rope k: {e}"))?;
            }
            if std::env::var_os("PASCAL_DUMP_QKV").is_some() && pos == Self::dump_pos() {
                self.ctx.stream_sync(0).ok();
                self.dump_stats(&format!("gpu_q_L{li}"), s.q, q_dim_l)?;
                self.dump_stats(&format!("gpu_k_L{li}"), s.k, kv_dim_l)?;
                self.dump_stats(&format!("gpu_v_L{li}"), s.v, kv_dim_l)?;
            }
            self.ctx.kv_quantize_at(s.k, sess_kv_k[li], 1, pos as i32, nkv_l as i32, hd_l as i32, PAGE_TOKENS as i32, true).map_err(|e| anyhow!("kvq k: {e}"))?;
            self.ctx.kv_quantize_at(s.v, sess_kv_v[li], 1, pos as i32, nkv_l as i32, hd_l as i32, PAGE_TOKENS as i32, true).map_err(|e| anyhow!("kvq v: {e}"))?;
            if self.profile { self.ctx.stream_sync(0).ok(); P4_APROJ_NS.fetch_add(t_sub.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); t_sub = Instant::now(); }
            let view = KvViewRaw { k_page_table_va: sess_kv_k[li], v_page_table_va: sess_kv_v[li], n_pages: l.n_pages as i32,
                page_tokens: PAGE_TOKENS as i32, n_kv_heads: nkv_l as i32, n_heads: nv as i32, head_dim: hd_l as i32,
                kv_len: (pos + 1) as i32, q8_0: 1, window: self.cfg.layer_window(li),
                sink_va: l.attn_sinks.as_ref().map(|v| v.va).unwrap_or(0) };
            let scale = self.cfg.attn_scale(li);
            if let Some(ids) = &qsa_ids {
                let qm = self.qsa.as_ref().ok_or_else(|| anyhow!("qsa model hilang"))?;
                if ids.len() > qm.scratch.cap_ids {
                    bail!("qsa ids {} melebihi kapasitas {}", ids.len(), qm.scratch.cap_ids);
                }
                self.ctx.copy_h2d(qm.scratch.sel_ids, as_bytes(ids))
                    .map_err(|e| anyhow!("qsa upload sel_ids: {e}"))?;
                self.ctx.qsa_attn_decode_f32(s.q, sess_kv_k[li], sess_kv_v[li], qm.scratch.sel_ids,
                    ids.len() as i32, s.attn, nkv_l as i32, nv as i32, hd_l as i32,
                    PAGE_TOKENS as i32, true, scale, 0)
                    .map_err(|e| anyhow!("qsa attn: {e}"))?;
            } else {
                self.ctx.attn_decode(s.q, &view, s.attn, scale).map_err(|e| anyhow!("attn: {e}"))?;
            }
            if self.profile { self.ctx.stream_sync(0).ok(); P4_ACORE_NS.fetch_add(t_sub.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); t_sub = Instant::now(); }
            if std::env::var_os("PASCAL_DUMP_QKV").is_some() && pos == Self::dump_pos() {
                self.dump_stats(&format!("gpu_attnout_L{li}"), s.attn, q_dim_l)?;
            }
            if self.cfg.attn_q_gate() {
                self.ctx.sigmoid_mul_inplace(s.attn, s.gate_q, q_dim_l as i32).map_err(|e| anyhow!("attn gate: {e}"))?;
            } else if let Some(gate) = &l.attn_gate {
                if std::env::var_os("PASCAL_LFM3_NO_GATE").is_none() {
                    self.apply_attn_gate(gate, s.xnorm, s.xq, s.attn, s.gate_q, 1, nv, hd_l, q_dim_l)?;
                }
            }
            self.ctx.quantize_act_q8_1(s.attn, s.attn_q8, 1, q_dim_l as i32).map_err(|e| anyhow!("q8 attn: {e}"))?;
            self.ctx.linear_quant_q8_1(l.wo.va, s.attn_q8, s.proj, l.wo.qtype, 1, 1, h as i32, q_dim_l as i32, false, false, 0).map_err(|e| anyhow!("oproj: {e}"))?;
            if let Some(b) = &l.o_bias {
                self.ctx.add_inplace(s.proj, b.va, h as i32).map_err(|e| anyhow!("o bias: {e}"))?;
            }
            if l.hc.is_some() { self.hc_combine(s.proj)?; } else {
                if let Some(pn) = &l.post_attn_norm {
                    self.ctx.rmsnorm(s.proj, pn.va, s.proj, 1, h as i32, self.cfg.rms_eps).map_err(|e| anyhow!("post attn norm: {e}"))?;
                }
                self.ctx.add_inplace(s.x, s.proj, h as i32).map_err(|e| anyhow!("add attn: {e}"))?;
            }
            if self.profile { self.ctx.stream_sync(0).ok(); P4_AOUT_NS.fetch_add(t_sub.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); }
            if (std::env::var("PASCAL_DUMP_LAYER").ok().as_deref() == Some(&li.to_string()) || std::env::var_os("PASCAL_DUMP_ALL").is_some()) && pos == Self::dump_pos() {
                self.dump_stats(&format!("gpu_attn_L{li}"), s.x, h)?;
            }
            }
            if self.profile { self.ctx.stream_sync(0).ok(); P_ATTN_NS.fetch_add(t_pre.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); }
            let t_router = Instant::now();

            // FFN MoE (gemma4: cabang dense paralel + router khusus)
            let t3 = Instant::now();
            let gemma_ffn = l.dense_branch.is_some() || l.router_scale.is_some();
            if gemma_ffn {
                if l.dense_branch.is_some() && !self.cfg.gemma_no_dense {
                    let nff_d = self.cfg.n_ff as i32;
                    self.ctx.rmsnorm(s.x, l.ffn_norm.va, s.xdnorm, 1, h as i32, self.cfg.rms_eps).map_err(|e| anyhow!("rmsnorm dense branch: {e}"))?;
                    self.ctx.quantize_act_q8_1(s.xdnorm, s.xq, 1, h as i32).map_err(|e| anyhow!("q8 dense branch: {e}"))?;
                    let db_gate = { let d = &l.dense_branch.as_ref().unwrap(); (d.gate.va, d.gate.qtype) };
                    let db_up = { let d = &l.dense_branch.as_ref().unwrap(); (d.up.va, d.up.qtype) };
                    let db_down = { let d = &l.dense_branch.as_ref().unwrap(); (d.down.va, d.down.qtype, d.post_norm_1.va) };
                    self.ctx.linear_quant_q8_1(db_gate.0, s.xq, s.dgate, db_gate.1, 1, 1, nff_d, h as i32, false, false, 0).map_err(|e| anyhow!("dense gate: {e}"))?;
                    self.ctx.linear_quant_q8_1(db_up.0, s.xq, s.dup, db_up.1, 1, 1, nff_d, h as i32, false, false, 0).map_err(|e| anyhow!("dense up: {e}"))?;
                    self.ffn_act(s.dgate, s.dup, s.dgated, nff_d)?;
                    self.ctx.quantize_act_q8_1(s.dgated, s.dgated_q8, 1, nff_d).map_err(|e| anyhow!("q8 dgated: {e}"))?;
                    self.ctx.linear_quant_q8_1(db_down.0, s.dgated_q8, s.xdense, db_down.1, 1, 1, h as i32, nff_d, false, false, 0).map_err(|e| anyhow!("dense down: {e}"))?;
                    self.ctx.rmsnorm(s.xdense, db_down.2, s.xdense, 1, h as i32, self.cfg.rms_eps).map_err(|e| anyhow!("dense post norm: {e}"))?;
                }
                if let Some(rs) = &l.router_scale {
                    self.ctx.rmsnorm(s.x, s.ones, s.rx, 1, h as i32, self.cfg.rms_eps).map_err(|e| anyhow!("router norm: {e}"))?;
                    self.ctx.mul_vec_inplace(s.rx, rs.va, h as i32).map_err(|e| anyhow!("router scale vec: {e}"))?;
                    self.ctx.scale_inplace(s.rx, 1.0 / (h as f32).sqrt(), h as i32).map_err(|e| anyhow!("router scale: {e}"))?;
                }
                let prew = l.moe_pre_norm.as_ref().map(|v| v.va).unwrap_or(l.ffn_norm.va);
                self.ctx.rmsnorm(s.x, prew, s.xnorm, 1, h as i32, self.cfg.rms_eps).map_err(|e| anyhow!("rmsnorm ffn moe: {e}"))?;
            } else if let Some(mix) = &l.hc { self.hc_mix(&mix[1])?; } else {
                self.ctx.rmsnorm(s.x, l.ffn_norm.va, s.xnorm, 1, h as i32, self.cfg.rms_eps).map_err(|e| anyhow!("rmsnorm ffn: {e}"))?;
            }
            self.ctx.quantize_act_q8_1(s.xnorm, s.xq, 1, h as i32).map_err(|e| anyhow!("q8 ffn: {e}"))?;
            if self.profile { self.ctx.stream_sync(0).ok(); P3_PRE_NS.fetch_add(t3.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); }
            let t3 = Instant::now();
            let router_src = if gemma_ffn && l.router_scale.is_some() { s.rx } else { s.xnorm };
            self.ctx.gemv_f32(l.router.va, router_src, s.router_logits, self.cfg.n_expert as i32, h as i32, 0).map_err(|e| anyhow!("router: {e}"))?;
            if self.profile { self.ctx.stream_sync(0).ok(); P3_LIN_NS.fetch_add(t3.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); }
            let t3 = Instant::now();
            let (rmode, rnorm, rbias) = self.router_mode(li);
            self.ctx.router_topk_mode(s.router_logits, s.router_idx, s.router_w, 1, self.cfg.n_expert as i32, ktop as i32, rmode, rnorm, rbias).map_err(|e| anyhow!("topk: {e}"))?;
            if std::env::var_os("PASCAL_DUMP_ALL").is_some() && li == 0 && pos == Self::dump_pos() {
                let mut lg = vec![0f32; self.cfg.n_expert];
                self.ctx.copy_d2h(as_bytes_mut(&mut lg), s.router_logits).map_err(|e| anyhow!("d2h rlogits: {e}"))?;
                let mut idx = vec![0i32; ktop];
                let mut rw = vec![0f32; ktop];
                self.ctx.copy_d2h(as_bytes_mut(&mut idx), s.router_idx).map_err(|e| anyhow!("d2h ridx: {e}"))?;
                self.ctx.copy_d2h(as_bytes_mut(&mut rw), s.router_w).map_err(|e| anyhow!("d2h rw: {e}"))?;
                eprintln!("RTDBG dsp pos={pos} logits0..8={:?} experts={:?} rw={:?}", &lg[..8.min(lg.len())], &idx, &rw);
            }
            if self.profile { self.ctx.stream_sync(0).ok(); P3_TOP_NS.fetch_add(t3.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); }
            // SATU d2h sync: [xnorm h f32][idx ktop i32][rw ktop f32]
            let mut d2h_buf = vec![0u8; (h + 2 * ktop) * 4];
            let t3 = Instant::now();
            self.ctx.copy_d2h(&mut d2h_buf, s.xnorm).map_err(|e| anyhow!("d2h fused: {e}"))?;
            if self.profile { P3_D2H_NS.fetch_add(t3.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); }
            let mut idx = vec![0i32; ktop];
            idx.copy_from_slice(unsafe { std::slice::from_raw_parts(d2h_buf[h * 4..].as_ptr() as *const i32, ktop) });
            let experts: Vec<usize> = idx.iter().map(|&x| x as usize).collect();
            // Layer dense-only: router dummy tidak bermakna; paksa expert 0.
            let experts: Vec<usize> = if self.layers[li].dense_ffn_only { vec![0; ktop] } else { experts };
            for &e in &experts { *self.counts.entry((li as u16, e as u16)).or_insert(0u32) += 1; }
            if self.profile { self.ctx.stream_sync(0).ok(); P_ROUTER_NS.fetch_add(t_router.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); pa += t_pre.elapsed().as_secs_f64(); }
            let t_host = Instant::now();
            let mut rw = vec![0f32; ktop];
            rw.copy_from_slice(unsafe { std::slice::from_raw_parts(d2h_buf[(h + ktop) * 4..].as_ptr() as *const f32, ktop) });
            if let Some(ds) = &self.layers[li].down_scale {
                for (i, &e) in experts.iter().enumerate() { rw[i] *= ds[e]; }
            }
            if self.layers[li].dense_ffn_only { for w in rw.iter_mut() { *w = 1.0; } }
            let mut xnorm_h = vec![0f32; h];
            xnorm_h.copy_from_slice(unsafe { std::slice::from_raw_parts(d2h_buf.as_ptr() as *const f32, h) });
            if self.profile { pcls += t_host.elapsed().as_secs_f64(); }
            if self.profile { ph += t_host.elapsed().as_secs_f64(); }
            if std::env::var_os("PASCAL_DUMP_ALL").is_some() && pos == Self::dump_pos() {
                // ffn_out diisi ffn_compute di bawah; dump dilakukan sesudahnya
            }
            let ft = if self.cfg.gemma_no_moe {
                self.ctx.memset_d8(s.ffn_out, 0, (h * 4) as u64).map_err(|e| anyhow!("no-moe zero: {e}"))?;
                FfnTimes { load: 0.0, sx: 0.0, job: 0.0, ffn: 0.0 }
            } else {
                self.ffn_compute(li, &experts, &rw, &xnorm_h)?
            };
            if std::env::var_os("PASCAL_DUMP_ALL").is_some() && pos == Self::dump_pos() {
                self.ctx.stream_sync(0).ok();
                self.dump_stats(&format!("dsp_ffnout_L{li}"), s.ffn_out, h)?;
                self.dump_stats(&format!("dsp_ffnxn_L{li}"), s.xnorm, h)?;
            }
            if let Some(pn) = &self.layers[li].moe_post_norm {
                self.ctx.rmsnorm(s.ffn_out, pn.va, s.ffn_out, 1, h as i32, self.cfg.rms_eps).map_err(|e| anyhow!("post moe norm: {e}"))?;
            }
            if self.layers[li].dense_branch.is_some() && !self.cfg.gemma_no_dense {
                self.ctx.add_inplace(s.ffn_out, s.xdense, h as i32).map_err(|e| anyhow!("add dense branch: {e}"))?;
            }
            pl += ft.load; psx += ft.sx; pjob += ft.job; pf += ft.ffn;
            if let Some(pn) = &self.layers[li].post_ffn_norm {
                self.ctx.rmsnorm(s.ffn_out, pn.va, s.ffn_out, 1, h as i32, self.cfg.rms_eps).map_err(|e| anyhow!("post ffn norm: {e}"))?;
            }
            if has_hc { self.hc_combine(s.ffn_out)?; } else {
                self.ctx.add_inplace(s.x, s.ffn_out, h as i32).map_err(|e| anyhow!("add ffn: {e}"))?;
            }
            let out_os = self.layers[li].out_scale;
            if out_os != 1.0 {
                self.ctx.scale_inplace(s.x, out_os, h as i32).map_err(|e| anyhow!("layer out scale: {e}"))?;
            }
            if let Ok(minp) = std::env::var("PASCAL_TRACE_POS") {
                if pos >= minp.parse::<usize>().unwrap_or(usize::MAX) {
                    let mut v = vec![0f32; h];
                    self.ctx.copy_d2h(as_bytes_mut(&mut v), s.xhc).map_err(|e| anyhow!("trace xhc: {e}"))?;
                    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    let mx = v.iter().fold(0f32, |a, x| a.max(x.abs()));
                    let nan = v.iter().filter(|x| !x.is_finite()).count();
                    eprintln!("TRACE pos={pos} L{li} xhc0 norm={norm:.4} max={mx:.4} nonfinite={nan} v0={:.4}", v[0]);
                }
            }
            if (std::env::var("PASCAL_DUMP_LAYER").ok().as_deref() == Some(&li.to_string()) || std::env::var_os("PASCAL_DUMP_ALL").is_some()) && pos == Self::dump_pos() {
                self.dump_stats(&format!("gpu_layer_L{li}"), s.x, h)?;
            }
        }
        let t_out = Instant::now();
        if let Some(head_mix) = &self.hc_head { self.hc_mix(head_mix)?; } else {
            self.ctx.rmsnorm(s.x, self.output_norm.va, s.xnorm, 1, h as i32, self.cfg.rms_eps).map_err(|e| anyhow!("rmsnorm out: {e}"))?;
        }
        self.ctx.quantize_act_q8_1(s.xnorm, s.xq, 1, h as i32).map_err(|e| anyhow!("q8 out: {e}"))?;
        self.ctx.linear_quant_q8_1(self.head.va, s.xq, s.logits, self.head.qtype, 1, 1, self.vocab as i32, h as i32, false, false, 0).map_err(|e| anyhow!("head: {e}"))?;
        let mut lg = vec![0f32; if want_logits { self.vocab } else { 0 }];
        if want_logits {
            self.ctx.copy_d2h(as_bytes_mut(&mut lg), s.logits).map_err(|e| anyhow!("d2h logits: {e}"))?;
            if self.cfg.final_logit_softcap > 0.0 {
                let sc = self.cfg.final_logit_softcap;
                for v in lg.iter_mut() { *v = sc * (*v / sc).tanh(); }
            }
        }
        // argmax host
        if want_logits {
            let mut best = 0usize; let mut bv = f32::NEG_INFINITY;
            for (i, &v) in lg.iter().enumerate() { if v > bv { bv = v; best = i; } }
            if self.profile { po += t_out.elapsed().as_secs_f64(); self.prof[0]+=pe; self.prof[1]+=pa; self.prof[2]+=pl; self.prof[3]+=pf; self.prof[4]+=po; self.prof[5]+=ph; self.prof[6]+=pcls; self.prof[7]+=psx; self.prof[8]+=pjob; }
            return Ok((best as u32, lg));
        }
        // tanpa logits: ambil argmax device lalu d2h 4 byte
        let out_va = self.alloc_argmax()?;
        self.ctx.argmax(s.logits, out_va, self.vocab as i32).map_err(|e| anyhow!("argmax: {e}"))?;
        let mut tok = [0i32; 1];
        self.ctx.copy_d2h(as_bytes_mut(&mut tok), out_va).map_err(|e| anyhow!("d2h argmax: {e}"))?;
        if self.profile { po += t_out.elapsed().as_secs_f64(); self.prof[0]+=pe; self.prof[1]+=pa; self.prof[2]+=pl; self.prof[3]+=pf; self.prof[4]+=po; self.prof[5]+=ph; self.prof[6]+=pcls; self.prof[7]+=psx; self.prof[8]+=pjob; }
        Ok((tok[0] as u32, Vec::new()))
    }

    /// Jumlah slot sesi yang dialokasikan.
    pub fn n_slots(&self) -> usize {
        self.sessions.len()
    }

    /// (free,total) VRAM menurut driver — untuk endpoint stats/metrics.
    pub fn ctx_mem_info(&self) -> (u64, u64) {
        self.ctx.mem_get_info().unwrap_or((0, 0))
    }

    /// (halaman KV terpakai, kapasitas) untuk metrik Gate-6. Kapasitas =
    /// total halaman tabel KV semua layer atensi × semua slot sesi.
    /// Terpakai diperkirakan dari posisi aktif yang diberikan pemanggil:
    /// per sesi aktif, ceil((pos+1)/PAGE_TOKENS) halaman per layer atensi.
    pub fn kv_pages_used(&self, poss: &[usize]) -> (u64, u64) {
        let attn_layers: Vec<usize> = self.layers.iter().map(|l| l.n_pages).filter(|&n| n > 0).collect();
        let per_session_cap: u64 = attn_layers.iter().sum::<usize>() as u64;
        let capacity = per_session_cap * self.sessions.len() as u64;
        let mut used = 0u64;
        for &pos in poss {
            let pages = ((pos + 1 + PAGE_TOKENS - 1) / PAGE_TOKENS) as u64;
            for &cap in &attn_layers {
                used += pages.min(cap as u64);
            }
        }
        (used, capacity)
    }

    /// Ubah ukuran pool expert cache (Mode A): target = pagar VRAM
    /// (default 7.408 MiB) dikurangi `reserve_mb` dan resident model.
    /// Pool lama di-free lalu dialokasikan ulang (entries cache hilang;
    /// panggil hanya saat engine idle / allow_resize=true). Bila ukuran
    /// target sudah sama dengan pool sekarang (toleransi 8 MiB), no-op dan
    /// aman dipanggil saat ada generasi aktif (allow_resize=false).
    pub fn resize_cache_reserve(&mut self, reserve_mb: u64, allow_resize: bool) -> Result<u64> {
        let cur = self.cache.capacity as u64;
        // Model dense penuh: jangan kecilkan pool (working set FFN per
        // token harus muat; lihat open_with_slots).
        if self.cfg.is_dense_ffn {
            return Ok(cur);
        }
        let (free, total) = self.ctx.mem_get_info().map_err(|e| anyhow!("mem_get_info: {e}"))?;
        let used = total.saturating_sub(free);
        let resident = used.saturating_sub(cur);
        let cap_total = std::env::var("PASCAL_VRAM_CAP_MB").ok()
            .and_then(|v| v.parse::<u64>().ok()).map(|mb| mb << 20)
            .unwrap_or(7_408u64 << 20);
        let target = cap_total.saturating_sub(reserve_mb << 20).saturating_sub(resident);
        let diff = if target > cur { target - cur } else { cur - target };
        if diff <= (8u64 << 20) {
            return Ok(cur);
        }
        if !allow_resize {
            bail!("resize pool expert butuh engine idle ({} MiB -> {} MiB)", cur >> 20, target >> 20);
        }
        if target < (16u64 << 20) {
            bail!("target pool expert {} MiB < 16 MiB (reserve {} MiB, resident {} MiB)",
                target >> 20, reserve_mb, resident >> 20);
        }
        self.ctx.device_sync().map_err(|e| anyhow!("device_sync sebelum resize: {e}"))?;
        self.ctx.free(self.cache.base).map_err(|e| anyhow!("free pool lama: {e}"))?;
        let new_base = match self.ctx.malloc(target) {
            Ok(b) => b,
            Err(e) => {
                let _ = self.ctx.malloc(cur);
                bail!("malloc pool baru {} MiB: {e}", target >> 20);
            }
        };
        let (hits, misses) = (self.cache.hits, self.cache.misses);
        self.cache = ExpertCache::new(new_base, target as usize);
        self.cache.hits = hits;
        self.cache.misses = misses;
        eprintln!("cache resize: pool {} MiB -> {} MiB (reserve {} MiB, resident {} MiB)",
            cur >> 20, target >> 20, reserve_mb, resident >> 20);
        Ok(target)
    }

    /// Nolkan state satu sesi agar bisa dipakai ulang dari pos 0:
    /// state SSM di VRAM di-memset nol, state PLE di host direset.
    /// Tabel KV tidak perlu direset (ditulis ulang per posisi).
    pub fn reset_session(&mut self, slot: usize) -> Result<()> {
        if slot >= self.sessions.len() {
            bail!("slot sesi {slot} di luar jangkauan ({})", self.sessions.len());
        }
        if let Some(sc) = self.cfg.ssm {
            let conv_bytes = (sc.conv_channels() * (sc.conv_kernel - 1).max(1) * 4) as u64;
            let rec_bytes = (sc.n_v_heads() * sc.state_size * sc.state_size * 4) as u64;
            for &va in &self.sessions[slot].ssm_conv {
                self.ctx.memset_d8(va, 0, conv_bytes).map_err(|e| anyhow!("reset conv sesi: {e}"))?;
            }
            for &va in &self.sessions[slot].ssm_rec {
                self.ctx.memset_d8(va, 0, rec_bytes).map_err(|e| anyhow!("reset rec sesi: {e}"))?;
            }
        }
        for (li, l) in self.layers.iter().enumerate() {
            if let (Some(conv), Some(cord)) = (&l.shortconv, self.conv_ord[li]) {
                let bytes = (self.cfg.n_embd * (conv.kernel - 1).max(1) * 4) as u64;
                self.ctx.memset_d8(self.sessions[slot].conv_state[cord], 0, bytes)
                    .map_err(|e| anyhow!("reset conv sesi: {e}"))?;
            }
        }
        if let Some(p) = &mut self.sessions[slot].ple {
            for x in p.conv_hist.iter_mut() { *x = 0.0; }
            for x in p.prev_plus1.iter_mut() { *x = 0; }
        }
        if let Some(qs) = &self.sessions[slot].qsa {
            let mut st = qs.borrow_mut();
            for l in st.layers.iter_mut().flatten() {
                l.acc.fill(0.0);
                l.cnt = 0;
                l.pool.clear();
            }
        }
        Ok(())
    }

    /// Parkir state satu sesi (isi halaman KV semua layer atensi + state
    /// SSM conv/rec + state PLE) ke blob host. Ini mekanisme inti
    /// warm-hibernate Mode B (T4.6/T7.2): sesi dapat dibekukan, slot
    /// dipakai sesi lain / model di-unload, lalu restore mengembalikan
    /// konteks persis (token setelah restore identik run tanpa park).
    /// Blob hanya berisi data sesi — bukan bobot model.
    pub fn park_session(&mut self, slot: usize) -> Result<ParkedSession> {
        self.park_session_impl(slot, None)
    }

    /// Parkir state sesi hanya sampai halaman KV terpakai
    /// (ceil(n_tokens/PAGE_TOKENS) halaman per layer atensi) -> blob jauh
    /// lebih kecil untuk sesi pendek. Format PSKP2.
    pub fn park_session_upto(&mut self, slot: usize, n_tokens: usize) -> Result<ParkedSession> {
        let max_pages = self.layers.iter().map(|l| l.n_pages).max().unwrap_or(0);
        let pu = if n_tokens == 0 {
            0
        } else {
            ((n_tokens + PAGE_TOKENS - 1) / PAGE_TOKENS).min(max_pages)
        };
        self.park_session_impl(slot, Some(pu))
    }

    fn park_session_impl(&mut self, slot: usize, pages_used: Option<usize>) -> Result<ParkedSession> {
        if slot >= self.sessions.len() {
            bail!("slot sesi {slot} di luar jangkauan ({})", self.sessions.len());
        }
        let mut data: Vec<u8> = Vec::new();
        match pages_used {
            None => data.extend_from_slice(PARK_MAGIC),
            Some(pu) => {
                data.extend_from_slice(PARK_MAGIC2);
                data.extend_from_slice(&(pu as u32).to_le_bytes());
            }
        }
        // Halaman KV per layer atensi (k lalu v), urutan layer naik.
        for li in 0..self.layers.len() {
            let (n_pages, page_bytes) = (self.layers[li].n_pages, self.layers[li].page_bytes);
            if n_pages == 0 || page_bytes == 0 { continue; }
            let pages = pages_used.map(|pu| pu.min(n_pages)).unwrap_or(n_pages);
            if pages == 0 { continue; }
            for kind in 0..2 {
                let tab_va = if kind == 0 { self.sessions[slot].kv_k_tab[li] } else { self.sessions[slot].kv_v_tab[li] };
                let mut first = [0u8; 8];
                self.ctx.copy_d2h(&mut first, tab_va).map_err(|e| anyhow!("park: baca tabel KV l{li}: {e}"))?;
                let base = u64::from_le_bytes(first);
                let total = (pages * page_bytes) as u64;
                let mut buf = vec![0u8; total as usize];
                self.ctx.copy_d2h(&mut buf, base).map_err(|e| anyhow!("park: baca halaman KV l{li}: {e}"))?;
                data.extend_from_slice(&buf);
            }
        }
        // State SSM per ordinal recurrent.
        if let Some(sc) = self.cfg.ssm {
            let conv_bytes = (sc.conv_channels() * (sc.conv_kernel - 1).max(1) * 4) as u64;
            let rec_bytes = (sc.n_v_heads() * sc.state_size * sc.state_size * 4) as u64;
            for &va in &self.sessions[slot].ssm_conv {
                let mut buf = vec![0u8; conv_bytes as usize];
                self.ctx.copy_d2h(&mut buf, va).map_err(|e| anyhow!("park: baca conv SSM: {e}"))?;
                data.extend_from_slice(&buf);
            }
            for &va in &self.sessions[slot].ssm_rec {
                let mut buf = vec![0u8; rec_bytes as usize];
                self.ctx.copy_d2h(&mut buf, va).map_err(|e| anyhow!("park: baca rec SSM: {e}"))?;
                data.extend_from_slice(&buf);
            }
        }
        // State PLE (host) di akhir blob.
        if let Some(p) = &self.sessions[slot].ple {
            data.extend_from_slice(as_bytes(&p.conv_hist));
            data.extend_from_slice(as_bytes(&p.prev_plus1));
        }
        // State QSA host (bila model sparse aktif): cnt u32 + acc[dim] + pool_len u32 + pool f32.
        if let Some(qs) = &self.sessions[slot].qsa {
            let st = qs.borrow();
            for l in st.layers.iter().flatten() {
                data.extend_from_slice(&(l.cnt as u32).to_le_bytes());
                data.extend_from_slice(as_bytes(&l.acc));
                data.extend_from_slice(&(l.pool.len() as u32).to_le_bytes());
                data.extend_from_slice(as_bytes(&l.pool));
            }
        }
        Ok(ParkedSession { data })
    }

    /// Pulihkan state sesi dari blob park_session (model harus sama;
    /// ukuran diverifikasi terhadap bentuk layer/state saat ini).
    pub fn restore_session(&mut self, slot: usize, parked: &ParkedSession) -> Result<()> {
        if slot >= self.sessions.len() {
            bail!("slot sesi {slot} di luar jangkauan ({})", self.sessions.len());
        }
        let data = parked.data.as_slice();
        let v2 = data.starts_with(PARK_MAGIC2);
        if !v2 && !data.starts_with(PARK_MAGIC) {
            bail!("blob park sesi tidak valid (magic)");
        }
        let mut off = if v2 {
            if data.len() < 12 { bail!("blob park sesi terpotong (header)"); }
            12usize
        } else {
            PARK_MAGIC.len()
        };
        let global_pages: Option<usize> = if v2 {
            Some(u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize)
        } else {
            None
        };
        let mut take = |n: usize, off: &mut usize| -> Result<&[u8]> {
            let end = off.checked_add(n).ok_or_else(|| anyhow!("blob park overflow"))?;
            let s = data.get(*off..end).ok_or_else(|| anyhow!("blob park terpotong"))?;
            *off = end;
            Ok(s)
        };
        for li in 0..self.layers.len() {
            let (n_pages, page_bytes) = (self.layers[li].n_pages, self.layers[li].page_bytes);
            if n_pages == 0 || page_bytes == 0 { continue; }
            let pages = global_pages.map(|pu| pu.min(n_pages)).unwrap_or(n_pages);
            if pages == 0 { continue; }
            for kind in 0..2 {
                let tab_va = if kind == 0 { self.sessions[slot].kv_k_tab[li] } else { self.sessions[slot].kv_v_tab[li] };
                let mut first = [0u8; 8];
                self.ctx.copy_d2h(&mut first, tab_va).map_err(|e| anyhow!("restore: baca tabel KV l{li}: {e}"))?;
                let base = u64::from_le_bytes(first);
                let total = pages * page_bytes;
                let chunk = take(total, &mut off)?.to_vec();
                self.ctx.copy_h2d(base, &chunk).map_err(|e| anyhow!("restore: tulis halaman KV l{li}: {e}"))?;
            }
        }
        if let Some(sc) = self.cfg.ssm {
            let conv_bytes = (sc.conv_channels() * (sc.conv_kernel - 1).max(1) * 4) as usize;
            let rec_bytes = (sc.n_v_heads() * sc.state_size * sc.state_size * 4) as usize;
            for &va in &self.sessions[slot].ssm_conv {
                let chunk = take(conv_bytes, &mut off)?.to_vec();
                self.ctx.copy_h2d(va, &chunk).map_err(|e| anyhow!("restore: tulis conv SSM: {e}"))?;
            }
            for &va in &self.sessions[slot].ssm_rec {
                let chunk = take(rec_bytes, &mut off)?.to_vec();
                self.ctx.copy_h2d(va, &chunk).map_err(|e| anyhow!("restore: tulis rec SSM: {e}"))?;
            }
        }
        if let Some(p) = &mut self.sessions[slot].ple {
            let n_hist = p.conv_hist.len();
            let chunk = take(n_hist * 4, &mut off)?.to_vec();
            p.conv_hist.copy_from_slice(unsafe { std::slice::from_raw_parts(chunk.as_ptr() as *const f32, n_hist) });
            let n_prev = p.prev_plus1.len();
            let chunk2 = take(n_prev * 4, &mut off)?.to_vec();
            p.prev_plus1.copy_from_slice(unsafe { std::slice::from_raw_parts(chunk2.as_ptr() as *const u32, n_prev) });
        }
        if let Some(qs) = &self.sessions[slot].qsa {
            let dim = self.cfg.qsa_dim;
            let mut st = qs.borrow_mut();
            for l in st.layers.iter_mut().flatten() {
                let c = take(4, &mut off)?;
                l.cnt = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize;
                let a = take(dim * 4, &mut off)?.to_vec();
                l.acc.copy_from_slice(unsafe { std::slice::from_raw_parts(a.as_ptr() as *const f32, dim) });
                let pl = take(4, &mut off)?;
                let plen = u32::from_le_bytes([pl[0], pl[1], pl[2], pl[3]]) as usize;
                let pool = take(plen * 4, &mut off)?.to_vec();
                l.pool.resize(plen, 0.0);
                l.pool.copy_from_slice(unsafe { std::slice::from_raw_parts(pool.as_ptr() as *const f32, plen) });
            }
        }
        Ok(())
    }

    /// Cetak qtype semua bobot per layer (diagnostik `PASCAL_DUMP_QT`).
    pub fn dump_qtypes(&self) {
        for (i, l) in self.layers.iter().enumerate() {
            if let Some(sw) = &l.recurrent {
                eprintln!("L{i} rec qkv={} gate={} out={} beta={} alpha={} router={}", sw.qkv.qtype, sw.gate.qtype, sw.out.qtype, sw.beta.qtype, sw.alpha.qtype, l.router.qtype);
            } else {
                eprintln!("L{i} attn wq={} wk={} wv={} wo={} qkv_single={} router={}", l.wq.qtype, l.wk.qtype, l.wv.qtype, l.wo.qtype, l.qkv_single != 0, l.router.qtype);
            }
        }
        eprintln!("head qtype={}", self.head.qtype);
    }

    /// Matvec Q8_1 dengan chunking m_rows <= 8 (batas kernel launcher).
    fn lin_q8(&self, w_va: u64, x_va: u64, y_va: u64, qt: i32, rows: usize, n_out: usize, k: usize) -> Result<()> {
        let x_stride = ((k / 32) * 40) as u64;
        let mut done = 0usize;
        while done < rows {
            let c = (rows - done).min(8);
            self.ctx.linear_quant_q8_1(w_va, x_va + (done as u64) * x_stride,
                y_va + (done * n_out * 4) as u64, qt, 1, c as i32, n_out as i32, k as i32, false, false, 0)
                .map_err(|e| anyhow!("lin_q8 chunk: {e}"))?;
            done += c;
        }
        Ok(())
    }

    /// Mixer HC batched: bxhc[M] -> bxnorm[M] (+ bhc_inj[M]).
    fn hc_mix_batch(&self, mixer: &HcMixer, m: usize) -> Result<()> {
        let b = self.batch.ok_or_else(|| anyhow!("hc_mix_batch tanpa BatchScratch"))?;
        let hc = self.cfg.hc.ok_or_else(|| anyhow!("hc_mix_batch tanpa hc"))?;
        let h = self.cfg.n_embd;
        let wide = hc.wide(h);
        let lr = hc.low_rank;
        let mi = m as i32;
        self.ctx.hc_norm_q(b.bxhc, mixer.norm.va, b.bxn, b.bxq_wide, mi, hc.count as i32, h as i32, self.cfg.rms_eps)
            .map_err(|e| anyhow!("hc_norm batch: {e}"))?;
        let use_gemv_b = std::env::var("PASCAL_BATCH_GEMV_HC").ok().as_deref() != Some("0");
        let hc_down_b = use_gemv_b && std::env::var("PASCAL_HC_DOWN_B").ok().as_deref() != Some("0");
        let hc_up_b = use_gemv_b && std::env::var("PASCAL_HC_UP_B").ok().as_deref() != Some("0");
        if mixer.down.qtype == 0 && hc_down_b {
            self.ctx.gemv_f32_b(mixer.down.va, b.bxn, b.bhc_li,
                mixer.down.n_out as i32, wide as i32, (lr + hc.count) as i32, mi)
                .map_err(|e| anyhow!("hc down f32 batched: {e}"))?;
        } else if mixer.down.qtype == 0 {
            for i in 0..m {
                self.ctx.gemv_f32(mixer.down.va, b.bxn + (i * wide * 4) as u64,
                    b.bhc_li + (i * (lr + hc.count) * 4) as u64,
                    mixer.down.n_out as i32, wide as i32, 0)
                    .map_err(|e| anyhow!("hc down f32 batch: {e}"))?;
            }
        } else {
            self.lin_q8(mixer.down.va, b.bxq_wide, b.bhc_li, mixer.down.qtype, m, mixer.down.n_out, wide)?;
        }
        self.ctx.hc_lo_inj_q(b.bhc_li, b.bhc_lo, b.bxq_lo, b.bhc_inj, lr as i32, hc.count as i32, mi)
            .map_err(|e| anyhow!("hc_lo_inj batch: {e}"))?;
        if mixer.up.qtype == 0 && hc_up_b {
            self.ctx.gemv_f32_b(mixer.up.va, b.bhc_lo, b.bhc_gate, wide as i32, lr as i32, wide as i32, mi)
                .map_err(|e| anyhow!("hc up f32 batched: {e}"))?;
        } else if mixer.up.qtype == 0 {
            for i in 0..m {
                self.ctx.gemv_f32(mixer.up.va, b.bhc_lo + (i * lr * 4) as u64,
                    b.bhc_gate + (i * wide * 4) as u64, wide as i32, lr as i32, 0)
                    .map_err(|e| anyhow!("hc up f32 batch: {e}"))?;
            }
        } else {
            self.lin_q8(mixer.up.va, b.bxq_lo, b.bhc_gate, mixer.up.qtype, m, wide, lr)?;
        }
        self.ctx.hc_gate_mean_b(b.bxn, b.bhc_gate, b.bxnorm, hc.count as i32, h as i32, mi)
            .map_err(|e| anyhow!("hc_gate_mean batch: {e}"))
    }

    /// Decode batched lockstep untuk M slot sekaligus:权重 dibaca sekali per
    /// matvec bersama (proyeksi/mixer/head), bagian per-state (SSM, atensi,
    /// expert) tetap per slot. Mengembalikan token berikutnya per slot.
    /// Aktifkan pengambilan logits mentah ([m][vocab]) setelah decode_batch
    /// berikutnya (utk sampling di host). Jalur greedy tidak berubah.
    pub fn set_want_logits(&mut self, on: bool) {
        self.want_logits = on;
    }

    /// Ambil logits langkah batch terakhir (kosong bila tidak diminta).
    pub fn take_logits(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.logits_buf)
    }

    /// Gate output-atensi per-head (spark2_5): logits = xq @ gate^T,
    /// sigmoid+ekspansi per-head di host, lalu sigmoid_mul_inplace.
    fn apply_attn_gate(
        &self,
        gate: &QMat,
        x_f32_va: u64,
        xq_va: u64,
        attn_va: u64,
        gate_q_va: u64,
        rows: usize,
        nv: usize,
        hd: usize,
        q_dim: usize,
    ) -> Result<()> {
        // Toggle diagnostik: lewati gate sepenuhnya (uji isolasi gate).
        if std::env::var_os("PASCAL_SPARK_NO_GATE").is_some() {
            return Ok(());
        }
        if gate.qtype == 0 {
            if rows == 1 {
                self.ctx
                    .gemv_f32(gate.va, x_f32_va, gate_q_va, nv as i32, gate.k as i32, 0)
                    .map_err(|e| anyhow!("attn gate gemv: {e}"))?;
            } else {
                self.ctx
                    .gemv_f32_b(gate.va, x_f32_va, gate_q_va, nv as i32, gate.k as i32, nv as i32, rows as i32)
                    .map_err(|e| anyhow!("attn gate gemv b: {e}"))?;
            }
        } else {
            // Jalur terkuantisasi membaca aktivasi Q8_1 (xq), BUKAN buffer
            // F32 — pemanggil wajib menyediakan keduanya.
            self.lin_q8(gate.va, xq_va, gate_q_va, gate.qtype, rows, nv, gate.k)?;
        }
        let _ = self.ctx.device_sync();
        let mut logits = vec![0f32; rows * nv];
        self.ctx
            .copy_d2h(as_bytes_mut(&mut logits), gate_q_va)
            .map_err(|e| anyhow!("attn gate d2h: {e}"))?;
        // Ekspansi logit mentah per dimensi; sigmoid diterapkan kernel
        // sigmoid_mul_inplace (JANGAN sigmoid di host — jadi dobel).
        let mut expanded = vec![0f32; rows * q_dim];
        for r in 0..rows {
            for head in 0..nv {
                let g = logits[r * nv + head];
                for d in 0..hd {
                    expanded[r * q_dim + head * hd + d] = g;
                }
            }
        }
        self.ctx
            .copy_h2d(gate_q_va, as_bytes(&expanded))
            .map_err(|e| anyhow!("attn gate h2d: {e}"))?;
        self.ctx
            .sigmoid_mul_inplace(attn_va, gate_q_va, (rows * q_dim) as i32)
            .map_err(|e| anyhow!("attn gate mul: {e}"))?;
        Ok(())
    }

    /// Tambahkan bias expert terpilih per baris hasil GEMV (gpt-oss):
    /// satu copy_h2d gabungan ke bias_buf lalu add_inplace per baris.
    fn add_expert_bias_rows(&self, meta: &BiasMeta, experts: &[usize], dst: u64, n: usize) -> Result<()> {
        let mut bytes: Vec<u8> = Vec::with_capacity(experts.len() * n * 4);
        for &e in experts {
            bytes.extend_from_slice(unsafe { std::slice::from_raw_parts(meta.slice_ptr(e) as *const u8, n * 4) });
        }
        self.ctx.copy_h2d(self.scratch.bias_buf, as_bytes(&bytes)).map_err(|e| anyhow!("upload bias expert: {e}"))?;
        for (i, _) in experts.iter().enumerate() {
            self.ctx.add_inplace(dst + (i * n * 4) as u64, self.scratch.bias_buf + (i * n * 4) as u64, n as i32)
                .map_err(|e| anyhow!("bias expert: {e}"))?;
        }
        Ok(())
    }

    fn ffn_act(&self, gate_va: u64, up_va: u64, out_va: u64, n: i32) -> Result<()> {
        // Toggle diagnostik: nolkan aktivasi FFN (uji isolasi jalur FFN).
        if std::env::var_os("PASCAL_SPARK_NO_FFN").is_some() {
            return self.ctx.memset_d8(out_va, 0, ((n as usize) * 4) as u64).map_err(|e| anyhow!("ffn act noop: {e}"));
        }
        // Toggle diagnostik: paksa SiLU (uji isolasi kernel GELU-erf).
        if std::env::var_os("PASCAL_SPARK_SILU").is_some() {
            return self.ctx.silu_mul(gate_va, up_va, out_va, n).map_err(|e| anyhow!("ffn act: {e}"));
        }
        if self.cfg.ffn_gelu_tanh && std::env::var_os("PASCAL_GEMMA_SILU").is_some() {
            self.ctx.silu_mul(gate_va, up_va, out_va, n)
        } else if self.cfg.ffn_gelu_tanh {
            self.ctx.gelu_tanh_mul(gate_va, up_va, out_va, n)
        } else if self.cfg.ffn_swiglu_oai {
            self.ctx.swiglu_oai_mul(gate_va, up_va, out_va, n)
        } else if self.cfg.ffn_gelu_erf {
            self.ctx.gelu_erf_mul(gate_va, up_va, out_va, n)
        } else {
            self.ctx.silu_mul(gate_va, up_va, out_va, n)
        }
        .map_err(|e| anyhow!("ffn act: {e}"))
    }

    fn layer_rope(cfg: &MoeConfig, li: usize, inv_freq: u64, inv_freq_swa: u64, inv_freq_prop: u64, rope_dim_prop: usize) -> (usize, u64) {
        // Toggle diagnostik: tanpa rope sama sekali (uji isolasi rope).
        if std::env::var_os("PASCAL_SPARK_NO_ROPE").is_some() {
            return (0, inv_freq);
        }
        // Toggle diagnostik: paksa rope penuh semua layer (uji isolasi SWA).
        if std::env::var_os("PASCAL_SPARK_FULLROPE").is_some() {
            return (cfg.n_rot, inv_freq);
        }
        if (cfg.arch == "gemma4" || cfg.arch == "lfm3") && !cfg.layer_swa(li) && inv_freq_prop != 0 {
            if std::env::var_os("PASCAL_GEMMA_ROPE_FULL").is_some() {
                return (cfg.n_rot, inv_freq);
            }
            return (rope_dim_prop, inv_freq_prop);
        }
        if cfg.layer_swa(li) && inv_freq_swa != 0 {
            (cfg.rope_dim_swa, inv_freq_swa)
        } else {
            (cfg.n_rot, inv_freq)
        }
    }

    pub fn decode_batch(&mut self, tokens: &[u32], poss: &[usize], slots: &[usize]) -> Result<Vec<u32>> {
        if self.qsa.is_some() && tokens.len() > 1 {
            let mut nexts = Vec::with_capacity(tokens.len());
            let want_lg = self.want_logits;
            let mut logits_all: Vec<f32> = Vec::new();
            for i in 0..tokens.len() {
                if want_lg {
                    let (n, lg) = self.decode_step(tokens[i], poss[i], true, slots[i])?;
                    nexts.push(n);
                    logits_all.extend_from_slice(&lg);
                } else {
                    let (n, _) = self.decode_step(tokens[i], poss[i], false, slots[i])?;
                    nexts.push(n);
                }
            }
            if want_lg { self.logits_buf = logits_all; }
            return Ok(nexts);
        }
        self.decode_batch_impl(tokens, poss, slots, false)
    }

    /// Prefill chunked/batched untuk SATU slot: proses token [start..)
    /// dalam potongan <= MOE_PREFILL_CHUNK memakai jalur batch (matmul
    /// m_rows>1) dengan slot diulang untuk tiap baris; SSM/PLE/attention
    /// ditangani berurutan per token agar state/posisi benar. Head/logits
    /// dilewati (pemanggil memproses token terakhir lewat decode_batch).
    pub fn prefill(&mut self, slot: usize, tokens: &[u32], start: usize) -> Result<()> {
        if tokens.is_empty() { return Ok(()); }
        if slot >= self.sessions.len() {
            bail!("prefill slot {slot} di luar jangkauan ({})", self.sessions.len());
        }
        if self.qsa.is_some() || std::env::var_os("PASCAL_DECODE_STEP_PREFILL").is_some() {
            for (i, &t) in tokens.iter().enumerate() {
                let _ = self.decode_step(t, start + i, false, slot)?;
            }
            return Ok(());
        }
        let chunk_override: usize = std::env::var("PASCAL_PREFILL_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(MOE_PREFILL_CHUNK);
        let mut off = 0usize;
        while off < tokens.len() {
            let c = (tokens.len() - off).min(chunk_override);
            let toks = &tokens[off..off + c];
            let poss: Vec<usize> = (0..c).map(|i| start + off + i).collect();
            let slots = vec![slot; c];
            self.decode_batch_impl(toks, &poss, &slots, true)?;
            off += c;
        }
        Ok(())
    }

    fn decode_batch_impl(&mut self, tokens: &[u32], poss: &[usize], slots: &[usize], prefill_only: bool) -> Result<Vec<u32>> {
        let m = tokens.len();
        if poss.len() != m || slots.len() != m {
            bail!("decode_batch: panjang tokens/poss/slots tidak sama");
        }
        if m == 0 {
            return Ok(Vec::new());
        }
        if m == 1 && !prefill_only {
            if self.want_logits {
                let (n, logits) = self.decode_step(tokens[0], poss[0], true, slots[0])?;
                self.logits_buf = logits;
                return Ok(vec![n]);
            }
            let (n, _) = self.decode_step(tokens[0], poss[0], false, slots[0])?;
            return Ok(vec![n]);
        }
        let b = self.batch.ok_or_else(|| anyhow!("decode_batch tanpa BatchScratch"))?;
        if m > self.batch_cap {
            bail!("batch {m} melebihi kapasitas batch {}", self.batch_cap);
        }
        for &slot in slots {
            if slot >= self.sessions.len() {
                bail!("slot sesi {slot} di luar jangkauan ({})", self.sessions.len());
            }
        }
        let s = self.scratch;
        let hc_cfg = self.cfg.hc;
        let (hc_count, hc_lr) = hc_cfg.map(|c| (c.count, c.low_rank)).unwrap_or((0, 0));
        let wide = hc_count * self.cfg.n_embd;
        let h = self.cfg.n_embd;
        let nv = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim;
        let q_dim = self.cfg.q_dim();
        let kv_dim = self.cfg.kv_dim();
        let qkv_n_out = q_dim + 2 * kv_dim;
        let ktop = self.cfg.n_expert_used;
        let mi = m as i32;
        let prof_on = self.profile;
        let use_gemv_b = std::env::var("PASCAL_BATCH_GEMV").ok().as_deref() != Some("0");

        // embedding per slot -> bx (+ bxhc bila HC)
        for (i, &tok) in tokens.iter().enumerate() {
            let f = self.embed_host(tok)?;
            self.ctx.copy_h2d(b.bx + (i * h * 4) as u64, as_bytes(&f))
                .map_err(|e| anyhow!("upload embed batch: {e}"))?;
            if hc_cfg.is_some() {
                let mut wv = Vec::with_capacity(f.len() * hc_count);
                for _ in 0..hc_count {
                    wv.extend_from_slice(&f);
                }
                self.ctx.copy_h2d(b.bxhc + (i * wide * 4) as u64, as_bytes(&wv))
                    .map_err(|e| anyhow!("upload embed xhc batch: {e}"))?;
            }
        }

        let mut rec_ord = 0usize;
        for li in 0..self.layers.len() {
            if spark_skip_layer(li) { continue; }
            if self.layers[li].ple.is_some() {
                for (i, &slot) in slots.iter().enumerate() {
                    self.ple_apply(li, tokens[i], slot, b.bxhc + (i * wide * 4) as u64)?;
                }
            }
            let has_hc = self.layers[li].hc.is_some();
            let t_sec = if prof_on { Some(std::time::Instant::now()) } else { None };
            // ---- input prep batched ----
            if has_hc {
                let mix0 = &self.layers[li].hc.as_ref().unwrap()[0];
                self.hc_mix_batch(mix0, m)?;
            } else {
                let naw = self.layers[li].attn_norm.va;
                self.ctx.rmsnorm(b.bx, naw, b.bxnorm, mi, h as i32, self.cfg.rms_eps)
                    .map_err(|e| anyhow!("rmsnorm attn batch: {e}"))?;
            }
            self.ctx.quantize_act_q8_1(b.bxnorm, b.bxq, mi, h as i32)
                .map_err(|e| anyhow!("q8 batch: {e}"))?;
            if let Some(t0) = t_sec { { let _ = self.ctx.device_sync(); self.prof_b[0] += t0.elapsed().as_secs_f64(); } }

            if self.layers[li].shortconv.is_some() {
                let conv = self.layers[li].shortconv.as_ref().unwrap();
                let cord = self.conv_ord[li].unwrap();
                if prefill_only && std::env::var_os("PASCAL_DUMP_ALL").is_some() {
                    self.ctx.stream_sync(0).ok();
                    self.dump_stats(&format!("batch_xn_L{li}"), b.bxnorm + ((m - 1) * h * 4) as u64, h)?;
                    self.dump_stats(&format!("batch_bx_L{li}"), b.bx + ((m - 1) * h * 4) as u64, h)?;
                    self.dump_stats(&format!("batch_bx0_L{li}"), b.bx, h)?;
                    if m > 1 {
                        self.dump_stats(&format!("batch_bx1_L{li}"), b.bx + (h * 4) as u64, h)?;
                    }
                }
                self.lin_q8(conv.in_proj.va, b.bxq, b.conv_in, conv.in_proj.qtype, m, 3 * h, h)
                    .map_err(|e| anyhow!("shortconv in batch: {e}"))?;
                let mut start = 0usize;
                while start < m {
                    let sl = slots[start];
                    let mut end = start + 1;
                    while end < m && slots[end] == sl { end += 1; }
                    self.ctx.shortconv(
                        b.conv_in + (start * 3 * h * 4) as u64,
                        conv.conv_w,
                        self.sessions[sl].conv_state[cord],
                        b.conv_y + (start * h * 4) as u64,
                        (end - start) as i32, h as i32, conv.kernel as i32,
                    ).map_err(|e| anyhow!("shortconv batch: {e}"))?;
                    start = end;
                }
                if prefill_only && std::env::var_os("PASCAL_DUMP_ALL").is_some() {
                    self.ctx.stream_sync(0).ok();
                    self.dump_stats(&format!("batch_convy_L{li}"), b.conv_y + ((m - 1) * h * 4) as u64, h)?;
                    self.dump_stats(&format!("batch_convin_L{li}"), b.conv_in + ((m - 1) * 3 * h * 4) as u64, 3 * h)?;
                }
                self.ctx.quantize_act_q8_1(b.conv_y, b.conv_y_q8, mi, h as i32)
                    .map_err(|e| anyhow!("q8 conv y batch: {e}"))?;
                self.lin_q8(conv.out_proj.va, b.conv_y_q8, b.bproj, conv.out_proj.qtype, m, h, h)
                    .map_err(|e| anyhow!("shortconv out batch: {e}"))?;
                // PENTING: cabang conv TIDAK menambahkan residual / post-norm
                // di sini — seksi bersama "gabung keluaran" sesudah cabang
                // (attn/rec/conv) yang melakukannya. Dulu blok ini
                // menduplikasi post_attn_norm + add -> residual konvolusi
                // ditambah dua kali (nomor L0..Ln divergen sejak L0).
                if std::env::var_os("PASCAL_DUMP_ALL").is_some() {
                    self.ctx.stream_sync(0).ok();
                    self.dump_stats(&format!("batch_convproj_L{li}"), b.bproj + ((m - 1) * h * 4) as u64, h)?;
                }
} else if self.layers[li].recurrent.is_some() {
                let sc = self.cfg.ssm.ok_or_else(|| anyhow!("ssm config hilang"))?;
                let (conv_ch, inner, key_dim, nk, nvv, sdim, kk) = (
                    sc.conv_channels(), sc.inner_size, sc.key_dim(), sc.n_k_heads(),
                    sc.n_v_heads(), sc.state_size, sc.conv_kernel);
                let (qkv_va, qkv_qt, gate_va, gate_qt, beta_va, alpha_va, convw_va, dtb_va, a_va, norm_va, out_va, out_qt, fused_qkv, fused_ba) = {
                    let sw = self.layers[li].recurrent.as_ref().unwrap();
                    (sw.qkv.va, sw.qkv.qtype, sw.gate.va, sw.gate.qtype, sw.beta.va, sw.alpha.va,
                     sw.conv1d.va, sw.dt_bias.va, sw.a.va, sw.norm.va, sw.out.va, sw.out.qtype, sw.fused_qkv, sw.fused_ba)
                };
                let t_sec = if prof_on { Some(std::time::Instant::now()) } else { None };
                if fused_qkv {
                    self.lin_q8(qkv_va, b.bxq, b.bqkv, qkv_qt, m, conv_ch + inner, h)
                        .map_err(|e| anyhow!("ssm qkv+gate batch: {e}"))?;
                } else {
                    self.lin_q8(qkv_va, b.bxq, b.bqkv, qkv_qt, m, conv_ch, h)
                        .map_err(|e| anyhow!("ssm qkv batch: {e}"))?;
                    self.lin_q8(gate_va, b.bxq, b.bz, gate_qt, m, inner, h)
                        .map_err(|e| anyhow!("ssm gate batch: {e}"))?;
                }
                if let Some(t0) = t_sec { { let _ = self.ctx.device_sync(); self.prof_b[1] += t0.elapsed().as_secs_f64(); } }
                let t_sec = if prof_on { Some(std::time::Instant::now()) } else { None };
                let use_ssm_b = !prefill_only && std::env::var("PASCAL_BATCH_SSM").ok().as_deref() != Some("0") && rec_ord < self.ssm_ptrs.len();
                if use_ssm_b {
                    if fused_ba {
                        self.ctx.gemv_f32_b(beta_va, b.bxnorm, b.bbeta, (2 * nvv) as i32, h as i32, (2 * nvv) as i32, mi)
                            .map_err(|e| anyhow!("ssm beta+alpha batched: {e}"))?;
                    } else {
                        self.ctx.gemv_f32_b(beta_va, b.bxnorm, b.bbeta, nvv as i32, h as i32, nvv as i32, mi)
                            .map_err(|e| anyhow!("ssm beta batched: {e}"))?;
                        self.ctx.gemv_f32_b(alpha_va, b.bxnorm, b.balpha, nvv as i32, h as i32, nvv as i32, mi)
                            .map_err(|e| anyhow!("ssm alpha batched: {e}"))?;
                    }
                } else {
                for i in 0..m {
                    if fused_ba {
                        self.ctx.gemv_f32(beta_va, b.bxnorm + (i * h * 4) as u64, b.bbeta + (i * 2 * nvv * 4) as u64, (2 * nvv) as i32, h as i32, 0)
                            .map_err(|e| anyhow!("ssm beta+alpha batch: {e}"))?;
                    } else {
                        self.ctx.gemv_f32(beta_va, b.bxnorm + (i * h * 4) as u64, b.bbeta + (i * nvv * 4) as u64, nvv as i32, h as i32, 0)
                            .map_err(|e| anyhow!("ssm beta batch: {e}"))?;
                        self.ctx.gemv_f32(alpha_va, b.bxnorm + (i * h * 4) as u64, b.balpha + (i * nvv * 4) as u64, nvv as i32, h as i32, 0)
                            .map_err(|e| anyhow!("ssm alpha batch: {e}"))?;
                    }
                }
                }
                if let Some(t0) = t_sec { { let _ = self.ctx.device_sync(); self.prof_b[2] += t0.elapsed().as_secs_f64(); } }
                let t_sec = if prof_on { Some(std::time::Instant::now()) } else { None };
                if use_ssm_b {
                    let (conv_ptrs_va, rec_ptrs_va) = self.ssm_ptrs[rec_ord];
                    let qkv_rs = if fused_qkv { conv_ch + inner } else { conv_ch };
                    let z_rs = if fused_qkv { conv_ch + inner } else { inner };
                    let beta_rs = if fused_ba { 2 * nvv } else { nvv };
                    let mut off = 0usize;
                    while off < m {
                        let cm = (m - off).min(16);
                        let mut slot_ids = [0i32; 16];
                        for j in 0..cm { slot_ids[j] = slots[off + j] as i32; }
                        let p = SsmBatchParamsRaw {
                            qkv_va: b.bqkv + (off * qkv_rs * 4) as u64,
                            qkv_row_stride: qkv_rs as i32,
                            z_va: (if fused_qkv { b.bqkv + (conv_ch * 4) as u64 } else { b.bz }) + (off * z_rs * 4) as u64,
                            z_row_stride: z_rs as i32,
                            beta_va: b.bbeta + (off * beta_rs * 4) as u64,
                            beta_row_stride: beta_rs as i32,
                            alpha_va: (if fused_ba { b.bbeta } else { b.balpha }) + (off * beta_rs * 4) as u64,
                            alpha_off: if fused_ba { nvv as i32 } else { 0 },
                            conv_w_va: convw_va,
                            conv_ptrs_va,
                            a_va, dt_bias_va: dtb_va, norm_va,
                            rec_ptrs_va,
                            out_va: b.by + (off * inner * 4) as u64,
                            out_row_stride: inner as i32,
                            conv_channels: conv_ch as i32, key_dim: key_dim as i32,
                            n_k_heads: nk as i32, n_v_heads: nvv as i32, state_dim: sdim as i32,
                            conv_k: kk as i32, eps: self.cfg.rms_eps,
                            gate_sigmoid: if self.cfg.ssm_gate_sigmoid { 1 } else { 0 },
                            batch_m: cm as i32, slot_ids, stream_id: 0,
                        };
                        self.ctx.ssm_decode_b(&p).map_err(|e| anyhow!("ssm delta batched: {e}"))?;
                        off += cm;
                    }
                } else {
                for (i, &slot) in slots.iter().enumerate() {
                    let (z_off, beta_off, alpha_off) = if fused_qkv {
                        ((i * (conv_ch + inner) * 4 + conv_ch * 4) as u64, (i * 2 * nvv * 4) as u64, (i * 2 * nvv * 4 + nvv * 4) as u64)
                    } else if fused_ba {
                        ((i * inner * 4) as u64, (i * 2 * nvv * 4) as u64, (i * 2 * nvv * 4 + nvv * 4) as u64)
                    } else {
                        ((i * inner * 4) as u64, (i * nvv * 4) as u64, (i * nvv * 4) as u64)
                    };
                    let params = SsmParamsRaw {
                        qkv_va: b.bqkv + (i * (if fused_qkv { conv_ch + inner } else { conv_ch }) * 4) as u64,
                        z_gate_va: (if fused_qkv { b.bqkv } else { b.bz }) + z_off,
                        beta_va: (if fused_ba { b.bbeta } else { b.bbeta }) + beta_off,
                        alpha_va: (if fused_ba { b.bbeta } else { b.balpha }) + alpha_off,
                        conv_w_va: convw_va,
                        conv_state_va: self.sessions[slot].ssm_conv[rec_ord],
                        a_va, dt_bias_va: dtb_va, norm_va,
                        rec_state_va: self.sessions[slot].ssm_rec[rec_ord],
                        out_va: b.by + (i * inner * 4) as u64,
                        conv_channels: conv_ch as i32, key_dim: key_dim as i32,
                        n_k_heads: nk as i32, n_v_heads: nvv as i32, state_dim: sdim as i32,
                        conv_k: kk as i32, eps: self.cfg.rms_eps,
                        gate_sigmoid: if self.cfg.ssm_gate_sigmoid { 1 } else { 0 },
                        stream_id: 0,
                    };
                    self.ctx.ssm_decode(&params).map_err(|e| anyhow!("ssm delta batch: {e}"))?;
                }
                }
                if let Some(t0) = t_sec { { let _ = self.ctx.device_sync(); self.prof_b[3] += t0.elapsed().as_secs_f64(); } }
                let t_sec = if prof_on { Some(std::time::Instant::now()) } else { None };
                rec_ord += 1;
                self.ctx.quantize_act_q8_1(b.by, b.by_q8, mi, inner as i32)
                    .map_err(|e| anyhow!("q8 ssm out batch: {e}"))?;
                self.lin_q8(out_va, b.by_q8, b.bproj, out_qt, m, h, inner)
                    .map_err(|e| anyhow!("ssm out batch: {e}"))?;
                if let Some(t0) = t_sec { { let _ = self.ctx.device_sync(); self.prof_b[4] += t0.elapsed().as_secs_f64(); } }
            } else {
                let (wq_va, wq_qt, wk_va, wk_qt, wv_va, wv_qt, wo_va, wo_qt, qkv_single, qn_va, kn_va, qb_va, kb_va, vb_va, ob_va, sink_va) = {
                    let l = &self.layers[li];
                    (l.wq.va, l.wq.qtype, l.wk.va, l.wk.qtype, l.wv.va, l.wv.qtype, l.wo.va, l.wo.qtype,
                     l.qkv_single, l.q_norm.as_ref().map(|v| v.va), l.k_norm.as_ref().map(|v| v.va),
                     l.q_bias.as_ref().map(|v| v.va), l.k_bias.as_ref().map(|v| v.va),
                     l.v_bias.as_ref().map(|v| v.va), l.o_bias.as_ref().map(|v| v.va),
                     l.attn_sinks.as_ref().map(|v| v.va).unwrap_or(0))
                };
                let t_sec = if prof_on { Some(std::time::Instant::now()) } else { None };
                let hd_l = self.cfg.layer_head_dim(li);
                let nkv_l = self.cfg.layer_kv_heads(li);
                let q_dim_l = nv * hd_l;
                let kv_dim_l = nkv_l * hd_l;
                let use_attn_b = !prefill_only && std::env::var("PASCAL_BATCH_ATTN").ok().as_deref() != Some("0") && self.kv_ptrs[li].0 != 0;
                let q_gate = self.cfg.attn_q_gate();
                if qkv_single != 0 {
                    self.lin_q8(qkv_single, b.bxq, b.bqfull, wq_qt, m, q_dim_l + 2 * kv_dim_l, h)
                        .map_err(|e| anyhow!("qkv batch: {e}"))?;
                } else {
                    if q_gate {
                        self.lin_q8(wq_va, b.bxq, b.bqfull, wq_qt, m, 2 * q_dim_l, h)
                            .map_err(|e| anyhow!("qproj gated batch: {e}"))?;
                    } else {
                        self.lin_q8(wq_va, b.bxq, b.bq, wq_qt, m, q_dim_l, h)
                            .map_err(|e| anyhow!("qproj batch: {e}"))?;
                    }
                    if wk_qt == 0 {
                        if use_attn_b {
                            self.ctx.gemv_f32_b(wk_va, b.bxnorm, b.bk, kv_dim_l as i32, h as i32, kv_dim_l as i32, mi)
                                .map_err(|e| anyhow!("kproj f32 batched: {e}"))?;
                        } else {
                        for i in 0..m {
                            self.ctx.gemv_f32(wk_va, b.bxnorm + (i * h * 4) as u64, b.bk + (i * kv_dim * 4) as u64, kv_dim_l as i32, h as i32, 0)
                                .map_err(|e| anyhow!("kproj f32 batch: {e}"))?;
                        }
                        }
                    } else {
                        self.lin_q8(wk_va, b.bxq, b.bk, wk_qt, m, kv_dim_l, h)
                            .map_err(|e| anyhow!("kproj batch: {e}"))?;
                    }
                    if wv_qt == 0 {
                        if use_attn_b {
                            self.ctx.gemv_f32_b(wv_va, b.bxnorm, b.bv, kv_dim_l as i32, h as i32, kv_dim_l as i32, mi)
                                .map_err(|e| anyhow!("vproj f32 batched: {e}"))?;
                        } else {
                        for i in 0..m {
                            self.ctx.gemv_f32(wv_va, b.bxnorm + (i * h * 4) as u64, b.bv + (i * kv_dim_l * 4) as u64, kv_dim_l as i32, h as i32, 0)
                                .map_err(|e| anyhow!("vproj f32 batch: {e}"))?;
                        }
                        }
                    } else {
                        self.lin_q8(wv_va, b.bxq, b.bv, wv_qt, m, kv_dim_l, h)
                            .map_err(|e| anyhow!("vproj batch: {e}"))?;
                    }
                }
                if let Some(t0) = t_sec { { let _ = self.ctx.device_sync(); self.prof_b[5] += t0.elapsed().as_secs_f64(); } }
                let t_sec = if prof_on { Some(std::time::Instant::now()) } else { None };
                if qkv_single == 0 {
                    if let Some(bv) = qb_va {
                        for i in 0..m {
                            self.ctx.add_inplace(b.bq + (i * q_dim_l * 4) as u64, bv, q_dim_l as i32)
                                .map_err(|e| anyhow!("q bias batched: {e}"))?;
                        }
                    }
                    if let Some(bv) = kb_va {
                        for i in 0..m {
                            self.ctx.add_inplace(b.bk + (i * kv_dim_l * 4) as u64, bv, kv_dim_l as i32)
                                .map_err(|e| anyhow!("k bias batched: {e}"))?;
                        }
                    }
                    if let Some(bv) = vb_va {
                        for i in 0..m {
                            self.ctx.add_inplace(b.bv + (i * kv_dim_l * 4) as u64, bv, kv_dim_l as i32)
                                .map_err(|e| anyhow!("v bias batched: {e}"))?;
                        }
                    }
                }
                if use_attn_b && qkv_single == 0 {
                    if q_gate {
                        self.ctx.qgate_split_b(b.bqfull, b.bq, b.bgate_q, nv as i32, hd_l as i32, mi)
                            .map_err(|e| anyhow!("qgate split batched: {e}"))?;
                    }
                    if let Some(qva) = qn_va {
                        self.ctx.rmsnorm(b.bq, qva, b.bq, (m * nv) as i32, hd_l as i32, self.cfg.rms_eps)
                            .map_err(|e| anyhow!("qnorm batched: {e}"))?;
                    }
                    if let Some(kva) = kn_va {
                        self.ctx.rmsnorm(b.bk, kva, b.bk, (m * nkv_l) as i32, hd_l as i32, self.cfg.rms_eps)
                            .map_err(|e| anyhow!("knorm batched: {e}"))?;
                    }
                    if self.layers[li].v_norm && !self.cfg.gemma_no_vnorm {
                        self.ctx.rmsnorm(b.bv, s.ones, b.bv, (m * nkv_l) as i32, hd_l as i32, self.cfg.rms_eps)
                            .map_err(|e| anyhow!("vnorm batched: {e}"))?;
                    }
                    let (kptrs, vptrs) = self.kv_ptrs[li];
                    let mut off = 0usize;
                    while off < m {
                        let cm = (m - off).min(16);
                        let mut slot_ids = [0i32; 16];
                        let mut poss16 = [0i32; 16];
                        let mut kv_lens = [0i32; 16];
                        for j in 0..cm {
                            slot_ids[j] = slots[off + j] as i32;
                            poss16[j] = poss[off + j] as i32;
                            kv_lens[j] = (poss[off + j] + 1) as i32;
                        }
                        let (rdim, ifreq) = Self::layer_rope(&self.cfg, li, s.inv_freq, s.inv_freq_swa, s.inv_freq_prop, self.rope_dim_prop);
                        let rq = RopeBatchParamsRaw { n_heads: nv as i32, head_dim: hd_l as i32, rope_dim: rdim as i32, style: 0, batch_m: cm as i32, poss: poss16, stream_id: 0 };
                        if rdim > 0 {
                            self.ctx.rope_b(b.bq + (off * q_dim_l * 4) as u64, ifreq, &rq)
                                .map_err(|e| anyhow!("rope q batched: {e}"))?;
                            let rk = RopeBatchParamsRaw { n_heads: nkv_l as i32, ..rq };
                            self.ctx.rope_b(b.bk + (off * kv_dim_l * 4) as u64, ifreq, &rk)
                                .map_err(|e| anyhow!("rope k batched: {e}"))?;
                        }
                        let kq = KvQBatchParamsRaw { table_ptrs_va: kptrs, n_kv_heads: nkv_l as i32, head_dim: hd_l as i32, page_tokens: PAGE_TOKENS as i32, q8_0: 1, batch_m: cm as i32, slot_ids, poss: poss16, stream_id: 0 };
                        self.ctx.kv_quantize_b(b.bk + (off * kv_dim_l * 4) as u64, &kq)
                            .map_err(|e| anyhow!("kvq k batched: {e}"))?;
                        let vq = KvQBatchParamsRaw { table_ptrs_va: vptrs, ..kq };
                        self.ctx.kv_quantize_b(b.bv + (off * kv_dim_l * 4) as u64, &vq)
                            .map_err(|e| anyhow!("kvq v batched: {e}"))?;
                        let ap = AttnBatchParamsRaw { k_ptrs_va: kptrs, v_ptrs_va: vptrs, n_heads: nv as i32, n_kv_heads: nkv_l as i32, head_dim: hd_l as i32, page_tokens: PAGE_TOKENS as i32, q8_0: 1, scale: self.cfg.attn_scale(li), batch_m: cm as i32, slot_ids, kv_lens, stream_id: 0, window: self.cfg.layer_window(li), sink_va };
                        self.ctx.attn_decode_b(b.bq + (off * q_dim_l * 4) as u64, b.battn + (off * q_dim_l * 4) as u64, &ap)
                            .map_err(|e| anyhow!("attn batched: {e}"))?;
                        off += cm;
                    }
                    if q_gate {
                        self.ctx.sigmoid_mul_inplace(b.battn, b.bgate_q, (m * q_dim_l) as i32)
                            .map_err(|e| anyhow!("attn gate batched: {e}"))?;
                    }
                } else {
                // per-slot: split qgate, q/k norm, rope, KV, attention, gate
                for (i, &slot) in slots.iter().enumerate() {
                    let (qi, ki, vi) = if qkv_single != 0 {
                        let base = b.bqfull + (i * qkv_n_out * 4) as u64;
                        (base, base + (q_dim * 4) as u64, base + ((q_dim + kv_dim) * 4) as u64)
                    } else {
                        (b.bq + (i * q_dim_l * 4) as u64, b.bk + (i * kv_dim_l * 4) as u64, b.bv + (i * kv_dim_l * 4) as u64)
                    };
                    if qkv_single == 0 && q_gate {
                        self.ctx.qgate_split(b.bqfull + (i * 2 * q_dim_l * 4) as u64, qi, b.bgate_q + (i * q_dim_l * 4) as u64, nv as i32, hd_l as i32)
                            .map_err(|e| anyhow!("qgate split batch: {e}"))?;
                    }
                    if let Some(bv) = qb_va {
                        self.ctx.add_inplace(qi, bv, q_dim_l as i32)
                            .map_err(|e| anyhow!("q bias batch: {e}"))?;
                    }
                    if let Some(bv) = kb_va {
                        self.ctx.add_inplace(ki, bv, kv_dim_l as i32)
                            .map_err(|e| anyhow!("k bias batch: {e}"))?;
                    }
                    if let Some(bv) = vb_va {
                        self.ctx.add_inplace(vi, bv, kv_dim_l as i32)
                            .map_err(|e| anyhow!("v bias batch: {e}"))?;
                    }
                    if let Some(qva) = qn_va {
                        self.ctx.rmsnorm(qi, qva, qi, nv as i32, hd_l as i32, self.cfg.rms_eps)
                            .map_err(|e| anyhow!("qnorm batch: {e}"))?;
                    }
                    if let Some(kva) = kn_va {
                        self.ctx.rmsnorm(ki, kva, ki, nkv_l as i32, hd_l as i32, self.cfg.rms_eps)
                            .map_err(|e| anyhow!("knorm batch: {e}"))?;
                    }
                    if self.layers[li].v_norm && !self.cfg.gemma_no_vnorm {
                        self.ctx.rmsnorm(vi, s.ones, vi, nkv_l as i32, hd_l as i32, self.cfg.rms_eps)
                            .map_err(|e| anyhow!("vnorm batch: {e}"))?;
                    }
                    let (rdim, ifreq) = Self::layer_rope(&self.cfg, li, s.inv_freq, s.inv_freq_swa, s.inv_freq_prop, self.rope_dim_prop);
                    let rp_q = RopeParamsRaw { n_heads: nv as i32, head_dim: hd_l as i32, rope_dim: rdim as i32, style: 0, pos_offset: poss[i] as i32 };
                    if rdim > 0 {
                        self.ctx.rope(qi, ifreq, &rp_q, 1).map_err(|e| anyhow!("rope q batch: {e}"))?;
                        let rp_k = RopeParamsRaw { n_heads: nkv_l as i32, ..rp_q };
                        self.ctx.rope(ki, ifreq, &rp_k, 1).map_err(|e| anyhow!("rope k batch: {e}"))?;
                    }
                    self.ctx.kv_quantize_at(ki, self.sessions[slot].kv_k_tab[li], 1, poss[i] as i32, nkv_l as i32, hd_l as i32, PAGE_TOKENS as i32, true)
                        .map_err(|e| anyhow!("kvq k batch: {e}"))?;
                    self.ctx.kv_quantize_at(vi, self.sessions[slot].kv_v_tab[li], 1, poss[i] as i32, nkv_l as i32, hd_l as i32, PAGE_TOKENS as i32, true)
                        .map_err(|e| anyhow!("kvq v batch: {e}"))?;
                    let view = KvViewRaw {
                        k_page_table_va: self.sessions[slot].kv_k_tab[li],
                        v_page_table_va: self.sessions[slot].kv_v_tab[li],
                        n_pages: self.layers[li].n_pages as i32,
                        page_tokens: PAGE_TOKENS as i32, n_kv_heads: nkv_l as i32, n_heads: nv as i32,
                        head_dim: hd_l as i32, kv_len: (poss[i] + 1) as i32, q8_0: 1, window: self.cfg.layer_window(li),
                        sink_va,
                    };
                    let scale = self.cfg.attn_scale(li);
                    self.ctx.attn_decode(qi, &view, b.battn + (i * q_dim_l * 4) as u64, scale)
                        .map_err(|e| anyhow!("attn batch: {e}"))?;
                    if qkv_single == 0 && q_gate {
                        self.ctx.sigmoid_mul_inplace(b.battn + (i * q_dim_l * 4) as u64, b.bgate_q + (i * q_dim_l * 4) as u64, q_dim_l as i32)
                            .map_err(|e| anyhow!("attn gate batch: {e}"))?;
                    }
                }
                }
                if let Some(t0) = t_sec { { let _ = self.ctx.device_sync(); self.prof_b[6] += t0.elapsed().as_secs_f64(); } }
                let t_sec = if prof_on { Some(std::time::Instant::now()) } else { None };
                if let Some(gate) = &self.layers[li].attn_gate {
                    self.apply_attn_gate(gate, b.bxnorm, b.bxq, b.battn, b.bgate_q, m, nv, hd_l, q_dim_l)?;
                }
                self.ctx.quantize_act_q8_1(b.battn, b.battn_q8, mi, q_dim_l as i32)
                    .map_err(|e| anyhow!("q8 attn batch: {e}"))?;
                self.lin_q8(wo_va, b.battn_q8, b.bproj, wo_qt, m, h, q_dim_l)
                    .map_err(|e| anyhow!("oproj batch: {e}"))?;
                if let Some(bv) = ob_va {
                    for i in 0..m {
                        self.ctx.add_inplace(b.bproj + (i * h * 4) as u64, bv, h as i32)
                            .map_err(|e| anyhow!("o bias batch: {e}"))?;
                    }
                }
                if let Some(t0) = t_sec { { let _ = self.ctx.device_sync(); self.prof_b[7] += t0.elapsed().as_secs_f64(); } }
            }
            // gabung keluaran blok
            if has_hc {
                self.ctx.hc_combine_b(b.bxhc, b.bproj, b.bhc_inj, hc_count as i32, h as i32, mi)
                    .map_err(|e| anyhow!("hc_combine batch: {e}"))?;
            } else {
                if let Some(pn) = &self.layers[li].post_attn_norm {
                    self.ctx.rmsnorm(b.bproj, pn.va, b.bproj, mi, h as i32, self.cfg.rms_eps).map_err(|e| anyhow!("post attn norm batch: {e}"))?;
                }
                self.ctx.add_inplace(b.bx, b.bproj, (m * h) as i32)
                    .map_err(|e| anyhow!("add batch: {e}"))?;
            }

            let t_sec = if prof_on { Some(std::time::Instant::now()) } else { None };
            // ---- FFN: input batched, router batched, expert per slot ----
            let gemma_ffn_b = self.layers[li].dense_branch.is_some() || self.layers[li].router_scale.is_some();
            if gemma_ffn_b {
                if self.layers[li].dense_branch.is_some() && !self.cfg.gemma_no_dense {
                    let nff_d = self.cfg.n_ff;
                    let (dg_va, dg_qt, du_va, du_qt, dd_va, dd_qt, dpn) = {
                        let d = self.layers[li].dense_branch.as_ref().unwrap();
                        (d.gate.va, d.gate.qtype, d.up.va, d.up.qtype, d.down.va, d.down.qtype, d.post_norm_1.va)
                    };
                    self.ctx.rmsnorm(b.bx, self.layers[li].ffn_norm.va, b.bdnorm, mi, h as i32, self.cfg.rms_eps)
                        .map_err(|e| anyhow!("rmsnorm dense branch batch: {e}"))?;
                    self.ctx.quantize_act_q8_1(b.bdnorm, b.bxq, mi, h as i32)
                        .map_err(|e| anyhow!("q8 dense branch batch: {e}"))?;
                    self.lin_q8(dg_va, b.bxq, b.bd_gate, dg_qt, m, nff_d, h)
                        .map_err(|e| anyhow!("dense gate batch: {e}"))?;
                    self.lin_q8(du_va, b.bxq, b.bd_up, du_qt, m, nff_d, h)
                        .map_err(|e| anyhow!("dense up batch: {e}"))?;
                    self.ffn_act(b.bd_gate, b.bd_up, b.bd_gated, (m * nff_d) as i32)?;
                    self.ctx.quantize_act_q8_1(b.bd_gated, b.bd_gated_q8, mi, nff_d as i32)
                        .map_err(|e| anyhow!("q8 dgated batch: {e}"))?;
                    self.lin_q8(dd_va, b.bd_gated_q8, b.bdense, dd_qt, m, h, nff_d)
                        .map_err(|e| anyhow!("dense down batch: {e}"))?;
                    self.ctx.rmsnorm(b.bdense, dpn, b.bdense, mi, h as i32, self.cfg.rms_eps)
                        .map_err(|e| anyhow!("dense post norm batch: {e}"))?;
                }
                if let Some(rs_va) = self.layers[li].router_scale.as_ref().map(|v| v.va) {
                    self.ctx.rmsnorm(b.bx, s.ones, b.brx, mi, h as i32, self.cfg.rms_eps)
                        .map_err(|e| anyhow!("router norm batch: {e}"))?;
                    for i in 0..m {
                        self.ctx.mul_vec_inplace(b.brx + (i * h * 4) as u64, rs_va, h as i32)
                            .map_err(|e| anyhow!("router scale vec batch: {e}"))?;
                    }
                    self.ctx.scale_inplace(b.brx, 1.0 / (h as f32).sqrt(), (m * h) as i32)
                        .map_err(|e| anyhow!("router scale batch: {e}"))?;
                }
                let prew = self.layers[li].moe_pre_norm.as_ref().map(|v| v.va).unwrap_or(self.layers[li].ffn_norm.va);
                self.ctx.rmsnorm(b.bx, prew, b.bxnorm, mi, h as i32, self.cfg.rms_eps)
                    .map_err(|e| anyhow!("rmsnorm ffn moe batch: {e}"))?;
            } else if has_hc {
                let mix1 = &self.layers[li].hc.as_ref().unwrap()[1];
                self.hc_mix_batch(mix1, m)?;
            } else {
                let fnw = self.layers[li].ffn_norm.va;
                if prefill_only && std::env::var_os("PASCAL_DUMP_ALL").is_some() {
                    self.ctx.stream_sync(0).ok();
                    eprintln!("FFNINPDBG li={li} bx={:#x} fnw={:#x} bxnorm={:#x} mi={mi}", b.bx, fnw, b.bxnorm);
                    self.dump_stats(&format!("batch_bxin_L{li}"), b.bx + ((m - 1) * h * 4) as u64, h)?;
                }
                self.ctx.rmsnorm(b.bx, fnw, b.bxnorm, mi, h as i32, self.cfg.rms_eps)
                    .map_err(|e| anyhow!("rmsnorm ffn batch: {e}"))?;
            }
            let router_va = self.layers[li].router.va;
            let (rmode, rnorm, rbias) = self.router_mode(li);
            if prefill_only && std::env::var_os("PASCAL_DUMP_ALL").is_some() {
                self.ctx.stream_sync(0).ok();
                self.dump_stats(&format!("batch_ffnxn_L{li}"), b.bxnorm + ((m - 1) * h * 4) as u64, h)?;
            }
            let router_src_b = if gemma_ffn_b && self.layers[li].router_scale.is_some() { b.brx } else { b.bxnorm };
            if use_gemv_b {
                self.ctx.gemv_f32_b(router_va, router_src_b, b.brouter_logits,
                    self.cfg.n_expert as i32, h as i32, self.cfg.n_expert as i32, mi)
                    .map_err(|e| anyhow!("router batched: {e}"))?;
            } else {
            for i in 0..m {
                self.ctx.gemv_f32(router_va, router_src_b + (i * h * 4) as u64,
                    b.brouter_logits + (i * self.cfg.n_expert * 4) as u64,
                    self.cfg.n_expert as i32, h as i32, 0)
                    .map_err(|e| anyhow!("router batch: {e}"))?;
            }
            }
            self.ctx.router_topk_mode(b.brouter_logits, b.bidx, b.brw, mi, self.cfg.n_expert as i32, ktop as i32, rmode, rnorm, rbias)
                .map_err(|e| anyhow!("topk batch: {e}"))?;
            if prefill_only && li == 0 && std::env::var_os("PASCAL_DUMP_ALL").is_some() {
                let mut lg = vec![0f32; m * self.cfg.n_expert];
                self.ctx.copy_d2h(as_bytes_mut(&mut lg), b.brouter_logits).map_err(|e| anyhow!("d2h brlogits: {e}"))?;
                let mut idx = vec![0i32; m * ktop];
                let mut rw = vec![0f32; m * ktop];
                self.ctx.copy_d2h(as_bytes_mut(&mut idx), b.bidx).map_err(|e| anyhow!("d2h bidx: {e}"))?;
                self.ctx.copy_d2h(as_bytes_mut(&mut rw), b.brw).map_err(|e| anyhow!("d2h brw: {e}"))?;
                let r = m - 1;
                eprintln!("RTDBG batch m={m} logits0..8={:?} experts={:?} rw={:?}",
                    &lg[r * self.cfg.n_expert..r * self.cfg.n_expert + 8.min(self.cfg.n_expert)],
                    &idx[r * ktop..(r + 1) * ktop], &rw[r * ktop..(r + 1) * ktop]);
            }
            // Layout bd2h dialokasikan dengan kapasitas slot (bukan m runtime):
            // [bxnorm cap*h][bidx cap*ktop][brw cap*ktop].
            let cap = self.batch_cap;
            let mut d2h = vec![0u8; (cap * h + 2 * cap * ktop) * 4];
            self.ctx.copy_d2h(&mut d2h, b.bxnorm).map_err(|e| anyhow!("d2h fused batch: {e}"))?;
            if let Some(t0) = t_sec { { let _ = self.ctx.device_sync(); self.prof_b[8] += t0.elapsed().as_secs_f64(); } }
            let t_sec = if prof_on { Some(std::time::Instant::now()) } else { None };
            if self.cfg.gemma_no_moe {
                self.ctx.memset_d8(b.bproj, 0, (m * h * 4) as u64).map_err(|e| anyhow!("no-moe zero batch: {e}"))?;
            } else if std::env::var("PASCAL_GROUPED").ok().as_deref() != Some("0") && !self.layers[li].dense_ffn_only {
                self.ctx.quantize_act_q8_1(b.bxnorm, b.bxq, mi, h as i32)
                    .map_err(|e| anyhow!("q8 ffn grouped: {e}"))?;
                self.ffn_grouped(li, slots, &d2h)?;
            } else {
            let mut pendings = Vec::with_capacity(m);
            for i in 0..m {
                let xnorm_h: Vec<f32> = unsafe {
                    std::slice::from_raw_parts(d2h[i * h * 4..(i + 1) * h * 4].as_ptr() as *const f32, h).to_vec()
                };
                let idx_off = (cap * h + i * ktop) * 4;
                let experts: Vec<usize> = unsafe {
                    std::slice::from_raw_parts(d2h[idx_off..idx_off + ktop * 4].as_ptr() as *const i32, ktop)
                        .iter().map(|&x| x as usize).collect()
                };
                let rw_off = (cap * h + cap * ktop + i * ktop) * 4;
                let mut rw: Vec<f32> = unsafe {
                    std::slice::from_raw_parts(d2h[rw_off..rw_off + ktop * 4].as_ptr() as *const f32, ktop).to_vec()
                };
                if let Some(ds) = &self.layers[li].down_scale {
                    for (j, &e) in experts.iter().enumerate() { rw[j] *= ds[e]; }
                }
                let experts: Vec<usize> = if self.layers[li].dense_ffn_only { vec![0; ktop] } else { experts };
                if self.layers[li].dense_ffn_only { for w in rw.iter_mut() { *w = 1.0; } }
                for &e in &experts {
                    *self.counts.entry((li as u16, e as u16)).or_insert(0u32) += 1;
                }
                self.ctx.quantize_act_q8_1(b.bxnorm + (i * h * 4) as u64, s.xq, 1, h as i32)
                    .map_err(|e| anyhow!("q8 ffn batch: {e}"))?;
                // Hasil langsung ke baris bproj slot ini (tanpa roundtrip host).
                pendings.push(self.ffn_launch(li, &experts, &rw, &xnorm_h, b.bproj + (i * h * 4) as u64)?);
            }
            for pend in pendings {
                self.ffn_finish(pend)?;
            }
            }
            if let Some(t0) = t_sec { { let _ = self.ctx.device_sync(); self.prof_b[9] += t0.elapsed().as_secs_f64(); } }
            if has_hc {
                self.ctx.hc_combine_b(b.bxhc, b.bproj, b.bhc_inj, hc_count as i32, h as i32, mi)
                    .map_err(|e| anyhow!("hc_combine ffn batch: {e}"))?;
            } else {
                if prefill_only && std::env::var_os("PASCAL_DUMP_ALL").is_some() {
                    self.ctx.stream_sync(0).ok();
                    self.dump_stats(&format!("batch_ffnout_L{li}"), b.bproj + ((m - 1) * h * 4) as u64, h)?;
                }
                if let Some(pn) = &self.layers[li].moe_post_norm {
                    self.ctx.rmsnorm(b.bproj, pn.va, b.bproj, mi, h as i32, self.cfg.rms_eps).map_err(|e| anyhow!("post moe norm batch: {e}"))?;
                }
                if self.layers[li].dense_branch.is_some() && !self.cfg.gemma_no_dense {
                    self.ctx.add_inplace(b.bproj, b.bdense, (m * h) as i32).map_err(|e| anyhow!("add dense branch batch: {e}"))?;
                }
                if let Some(pn) = &self.layers[li].post_ffn_norm {
                    self.ctx.rmsnorm(b.bproj, pn.va, b.bproj, mi, h as i32, self.cfg.rms_eps).map_err(|e| anyhow!("post ffn norm batch: {e}"))?;
                }
                self.ctx.add_inplace(b.bx, b.bproj, (m * h) as i32)
                    .map_err(|e| anyhow!("add ffn batch: {e}"))?;
                let out_os = self.layers[li].out_scale;
                if out_os != 1.0 {
                    self.ctx.scale_inplace(b.bx, out_os, (m * h) as i32).map_err(|e| anyhow!("layer out scale batch: {e}"))?;
                }
            }
            if prefill_only && std::env::var_os("PASCAL_DUMP_ALL").is_some() {
                self.ctx.stream_sync(0).ok();
                self.dump_stats(&format!("batch_layer_L{li}"), b.bx + ((m - 1) * h * 4) as u64, h)?;
            }
        }

        if prefill_only {
            return Ok(Vec::new());
        }
        let t_sec = if prof_on { Some(std::time::Instant::now()) } else { None };
        // head batched
        if let Some(head_mix) = &self.hc_head {
            self.hc_mix_batch(head_mix, m)?;
        } else {
            self.ctx.rmsnorm(b.bx, self.output_norm.va, b.bxnorm, mi, h as i32, self.cfg.rms_eps)
                .map_err(|e| anyhow!("rmsnorm out batch: {e}"))?;
        }
        self.ctx.quantize_act_q8_1(b.bxnorm, b.bxq, mi, h as i32)
            .map_err(|e| anyhow!("q8 out batch: {e}"))?;
        self.lin_q8(self.head.va, b.bxq, b.blogits, self.head.qtype, m, self.vocab, h)
            .map_err(|e| anyhow!("head batch: {e}"))?;
        if self.want_logits {
            let n = m * self.vocab;
            self.logits_buf.resize(n, 0.0);
            self.ctx.copy_d2h(as_bytes_mut(&mut self.logits_buf), b.blogits)
                .map_err(|e| anyhow!("d2h logits batch: {e}"))?;
        }
        let mut nexts = Vec::with_capacity(m);
        for i in 0..m {
            self.ctx.argmax(b.blogits + (i * self.vocab * 4) as u64, s.exp_table, self.vocab as i32)
                .map_err(|e| anyhow!("argmax batch: {e}"))?;
            let mut tok = [0i32; 1];
            self.ctx.copy_d2h(as_bytes_mut(&mut tok), s.exp_table)
                .map_err(|e| anyhow!("d2h argmax batch: {e}"))?;
            nexts.push(tok[0] as u32);
        }
        if let Some(t0) = t_sec { { let _ = self.ctx.device_sync(); self.prof_b[10] += t0.elapsed().as_secs_f64(); } }
        Ok(nexts)
    }

    /// FFN grouped untuk batch: expert yang sama dipakai beberapa slot
    /// dihitung sekali (matvec m=jumlah slot), CPU tail semua slot
    /// disubmit di muka lalu digabung. Hasil di b.bproj per slot.
    #[allow(clippy::too_many_arguments)]
    /// Jalankan gate/up/silu/q8/down per segmen expert (urutan grouped).
    /// `segs` = (pair_start, pair_end, va[gate,up,down]).
    fn run_grouped_segs(&mut self, li: usize, segs: &[(usize, usize, [u64; 3], usize)], gqt: i32, uqt: i32, dqt: i32, h: usize, n_ff: usize) -> Result<()> {
        let b = self.batch.ok_or_else(|| anyhow!("run_grouped_segs tanpa BatchScratch"))?;
        let q8_row = (h / 32 * 40) as u64;
        let q8_row_ff = (n_ff / 32 * 40) as u64;
        for &(seg, seg_end, va, exp) in segs {
            let cnt = (seg_end - seg) as i32;
            let act_off = seg as u64 * q8_row;
            let g_off = seg as u64 * n_ff as u64 * 4;
            let gq_off = seg as u64 * q8_row_ff;
            let d_off = seg as u64 * h as u64 * 4;
            self.lin_q8(va[0], b.gact + act_off, b.gout + g_off, gqt, cnt as usize, n_ff, h)
                .map_err(|e| anyhow!("grouped gate: {e}"))?;
            self.lin_q8(va[1], b.gact + act_off, b.gup + g_off, uqt, cnt as usize, n_ff, h)
                .map_err(|e| anyhow!("grouped up: {e}"))?;
            if let Some(gb) = &self.layers[li].gate_bias {
                self.ctx.copy_h2d(self.scratch.bias_buf, unsafe { std::slice::from_raw_parts(gb.slice_ptr(exp) as *const u8, n_ff * 4) })
                    .map_err(|e| anyhow!("upload gate bias grouped: {e}"))?;
                for r in seg..seg_end {
                    self.ctx.add_inplace(b.gout + (r * n_ff * 4) as u64, self.scratch.bias_buf, n_ff as i32)
                        .map_err(|e| anyhow!("gate bias grouped: {e}"))?;
                }
            }
            if let Some(ub) = &self.layers[li].up_bias {
                self.ctx.copy_h2d(self.scratch.bias_buf, unsafe { std::slice::from_raw_parts(ub.slice_ptr(exp) as *const u8, n_ff * 4) })
                    .map_err(|e| anyhow!("upload up bias grouped: {e}"))?;
                for r in seg..seg_end {
                    self.ctx.add_inplace(b.gup + (r * n_ff * 4) as u64, self.scratch.bias_buf, n_ff as i32)
                        .map_err(|e| anyhow!("up bias grouped: {e}"))?;
                }
            }
            self.ffn_act(b.gout + g_off, b.gup + g_off, b.ggated + g_off, cnt * n_ff as i32)?;
            self.ctx.quantize_act_q8_1(b.ggated + g_off, b.ggated_q8 + gq_off, cnt, n_ff as i32)
                .map_err(|e| anyhow!("grouped q8: {e}"))?;
            self.lin_q8(va[2], b.ggated_q8 + gq_off, b.gdown + d_off, dqt, cnt as usize, h, n_ff)
                .map_err(|e| anyhow!("grouped down: {e}"))?;
            if let Some(db) = &self.layers[li].down_bias {
                self.ctx.copy_h2d(self.scratch.bias_buf, unsafe { std::slice::from_raw_parts(db.slice_ptr(exp) as *const u8, h * 4) })
                    .map_err(|e| anyhow!("upload down bias grouped: {e}"))?;
                for r in seg..seg_end {
                    self.ctx.add_inplace(b.gdown + (r * h * 4) as u64, self.scratch.bias_buf, h as i32)
                        .map_err(|e| anyhow!("down bias grouped: {e}"))?;
                }
            }
        }
        Ok(())
    }

    fn ffn_grouped(&mut self, li: usize, slots: &[usize], d2h: &[u8]) -> Result<()> {
        let b = self.batch.ok_or_else(|| anyhow!("ffn_grouped tanpa BatchScratch"))?;
        let s = self.scratch;
        let h = self.cfg.n_embd;
        let n_ff = self.cfg.n_ff_expert;
        let ktop = self.cfg.n_expert_used;
        let m = slots.len();
        let cap = self.batch_cap;
        let ns = self.cfg.n_ff_shexp.unwrap_or(0);
        let scale = self.cfg.expert_weights_scale;
        // Di jalur grouped, CPU tail terukur lebih lambat daripada GPU utk
        // batch >=2 (worker tunggal jadi bottleneck); aktifkan lagi hanya
        // bila PASCAL_CPU_TAIL_BATCH dipasang.
        let layer_gpu_all = std::env::var_os("PASCAL_CPU_TAIL_BATCH").is_none() || !self.can_cpu_q3k(li);
        let (gqt, uqt, dqt) = {
            let l = &self.layers[li];
            (l.gate.qtype, l.up.qtype, l.down.qtype)
        };

        struct SlotInfo {
            experts: Vec<usize>,
            rw: Vec<f32>,
            xnorm_h: Vec<f32>,
            gpu_pos: Vec<(usize, usize)>,
            cpu_pos: Vec<(usize, usize)>,
        }
        let mut sinfos: Vec<SlotInfo> = Vec::with_capacity(m);
        for i in 0..m {
            let xnorm_h: Vec<f32> = unsafe {
                std::slice::from_raw_parts(d2h[i * h * 4..(i + 1) * h * 4].as_ptr() as *const f32, h).to_vec()
            };
            let idx_off = (cap * h + i * ktop) * 4;
            let experts: Vec<usize> = unsafe {
                std::slice::from_raw_parts(d2h[idx_off..idx_off + ktop * 4].as_ptr() as *const i32, ktop)
                    .iter().map(|&x| x as usize).collect()
            };
            let rw_off = (cap * h + cap * ktop + i * ktop) * 4;
            let mut rw: Vec<f32> = unsafe {
                std::slice::from_raw_parts(d2h[rw_off..rw_off + ktop * 4].as_ptr() as *const f32, ktop).to_vec()
            };
            if let Some(ds) = &self.layers[li].down_scale {
                for (j, &e) in experts.iter().enumerate() { rw[j] *= ds[e]; }
            };
            for &e in &experts {
                *self.counts.entry((li as u16, e as u16)).or_insert(0u32) += 1;
            }
            let mut gpu_pos = Vec::new();
            let mut cpu_pos = Vec::new();
            for (pos, &e) in experts.iter().enumerate() {
                if layer_gpu_all || self.is_cached(li, e) {
                    gpu_pos.push((pos, e));
                } else {
                    cpu_pos.push((pos, e));
                }
            }
            self.cache.misses += cpu_pos.len() as u64;
            sinfos.push(SlotInfo { experts, rw, xnorm_h, gpu_pos, cpu_pos });
        }

        // Submit semua job CPU tail di muka (overlap dengan kerja GPU).
        let mut cpu_rxs: Vec<Option<std::sync::mpsc::Receiver<Vec<f32>>>> = Vec::with_capacity(m);
        for si in &sinfos {
            if si.cpu_pos.is_empty() {
                cpu_rxs.push(None);
            } else {
                let l = &self.layers[li];
                let job = CpuTailJob {
                    h, n_ff, scale: self.cfg.expert_weights_scale,
                    qgate: l.gate.qtype, qup: l.up.qtype, qdown: l.down.qtype,
                    slices: si.cpu_pos.iter().map(|&(_, e)| [
                        l.gate.slice_ptr(e) as usize,
                        l.up.slice_ptr(e) as usize,
                        l.down.slice_ptr(e) as usize]).collect(),
                    weights: si.cpu_pos.iter().map(|&(pos, _)| si.rw[pos]).collect(),
                    x: si.xnorm_h.clone(),
                };
                cpu_rxs.push(Some(self.cpu_pool.submit(job)));
            }
        }

        // Shexp batched (stream0) diluncurkan lebih dulu agar berjalan
        // paralel dengan pread/DMA expert miss.
        let mut w_sx = vec![0f32; m];
        let ns = if std::env::var_os("PASCAL_GROUPED_NOSX").is_some() { 0 } else { ns };
        if ns > 0 {
            if let Some(sx) = &self.layers[li].shexp {
                for i in 0..m {
                    let dot: f32 = sinfos[i].xnorm_h.iter().zip(&sx.gate_inp_host).map(|(a, b)| a * b).sum();
                    w_sx[i] = (1.0 / (1.0 + (-dot as f64).exp())) as f32;
                }
                self.lin_q8(sx.gate.va, b.bxq, b.bsx_gate, sx.gate.qtype, m, ns, h)
                    .map_err(|e| anyhow!("sx gate grouped: {e}"))?;
                self.lin_q8(sx.up.va, b.bxq, b.bsx_up, sx.up.qtype, m, ns, h)
                    .map_err(|e| anyhow!("sx up grouped: {e}"))?;
                self.ffn_act(b.bsx_gate, b.bsx_up, b.bsx_gated, (m * ns) as i32)?;
                self.ctx.quantize_act_q8_1(b.bsx_gated, b.bsx_gated_q8, m as i32, ns as i32)
                    .map_err(|e| anyhow!("sx q8 grouped: {e}"))?;
                self.lin_q8(sx.down.va, b.bsx_gated_q8, b.bsx_down, sx.down.qtype, m, h, ns)
                    .map_err(|e| anyhow!("sx down grouped: {e}"))?;
            }
        }

        // Pasangan (slot, expert) terurut per expert.
        struct Pair { slot_i: usize, gpu_idx: usize, expert: usize }
        let mut pairs: Vec<Pair> = Vec::new();
        for (i, si) in sinfos.iter().enumerate() {
            for (gj, &(pos, e)) in si.gpu_pos.iter().enumerate() {
                let _ = pos;
                pairs.push(Pair { slot_i: i, gpu_idx: gj, expert: e });
            }
        }
        pairs.sort_by_key(|pr| pr.expert);
        let npairs = pairs.len();
        let q8_row = (h / 32 * 40) as i32;
        let overlap = std::env::var("PASCAL_OVERLAP_LOAD").ok().as_deref() != Some("0");

        // Segmen per expert unik (pairs terurut per expert).
        let mut segs: Vec<(usize, usize, usize)> = Vec::new();
        let mut uexps: Vec<usize> = Vec::new();
        let mut ucnts: Vec<u64> = Vec::new();
        {
            let mut seg = 0usize;
            while seg < npairs {
                let e = pairs[seg].expert;
                let mut seg_end = seg + 1;
                while seg_end < npairs && pairs[seg_end].expert == e {
                    seg_end += 1;
                }
                uexps.push(e);
                ucnts.push((seg_end - seg) as u64);
                segs.push((seg, seg_end, uexps.len() - 1));
                seg = seg_end;
            }
        }

        // Klasifikasi expert unik: hit dapat VA langsung; miss dialokasikan
        // (belum dimuat) lalu di-pread/DMA di sela komputasi segmen hit.
        let protect_all: std::collections::HashSet<(u16, u16)> =
            uexps.iter().map(|&e| (li as u16, e as u16)).collect();
        let (eb0, eb1, eslot) = {
            let l = &self.layers[li];
            let b0 = align256(l.gate.slice_bytes);
            let b1 = align256(l.up.slice_bytes);
            (b0, b1, b0 + b1 + align256(l.down.slice_bytes))
        };
        let base_cache = self.cache.base;
        let mut uvas = vec![[0u64; 3]; uexps.len()];
        let mut miss_idx: Vec<usize> = Vec::new();
        for (ui, &e) in uexps.iter().enumerate() {
            let key = (li as u16, e as u16);
            let dst_of = |off: usize| {
                [base_cache + off as u64, base_cache + (off + eb0) as u64, base_cache + (off + eb0 + eb1) as u64]
            };
            if let Some(off) = self.cache.touch(key) {
                self.cache.hits += ucnts[ui];
                uvas[ui] = dst_of(off);
            } else {
                self.cache.misses += 1;
                self.cache.hits += ucnts[ui] - 1;
                let off = self.cache.allocate(key, eslot, &protect_all)
                    .map_err(|e| anyhow!("alokasi slot expert {key:?}: {e}"))?;
                uvas[ui] = dst_of(off);
                miss_idx.push(ui);
            }
        }

        // Nolkan buffer gabungan per slot (baris expert absen utk slot tertentu).
        self.ctx.memset_d8(b.gdown_b, 0, (m * (ktop + 1) * h * 4) as u64)
            .map_err(|e| anyhow!("memset gdown_b: {e}"))?;

        if npairs > 0 {
            // Gather aktivasi per pasangan (urutan grouped).
            let src_idx: Vec<i32> = pairs.iter().map(|pr| pr.slot_i as i32).collect();
            let dst_idx: Vec<i32> = (0..npairs as i32).collect();
            self.ctx.copy_h2d(b.gidx_src, as_bytes(&src_idx)).map_err(|e| anyhow!("upload gidx_src: {e}"))?;
            self.ctx.copy_h2d(b.gidx_dst, as_bytes(&dst_idx)).map_err(|e| anyhow!("upload gidx_dst: {e}"))?;
            self.ctx.rows_copy(b.bxq, q8_row, b.gact, q8_row, b.gidx_src, b.gidx_dst, npairs as i32, q8_row)
                .map_err(|e| anyhow!("gather act grouped: {e}"))?;

            let load_misses = |this: &mut Self| -> Result<()> {
                if miss_idx.is_empty() { return Ok(()); }
                let items: Vec<(usize, u64)> = miss_idx.iter().map(|&ui| (uexps[ui], uvas[ui][0])).collect();
                this.load_expert_slots_async(li, &items)?;
                let t = Instant::now();
                this.ctx.stream_sync(1).map_err(|e| anyhow!("sync stream1 grouped: {e}"))?;
                this.t_dma += t.elapsed().as_secs_f64();
                Ok(())
            };

            if overlap {
                let hit_segs: Vec<(usize, usize, [u64; 3], usize)> = segs.iter()
                    .filter(|&&(_, _, ui)| !miss_idx.contains(&ui))
                    .map(|&(a, b2, ui)| (a, b2, uvas[ui], uexps[ui])).collect();
                let miss_segs: Vec<(usize, usize, [u64; 3], usize)> = segs.iter()
                    .filter(|&&(_, _, ui)| miss_idx.contains(&ui))
                    .map(|&(a, b2, ui)| (a, b2, uvas[ui], uexps[ui])).collect();
                // Hit dulu di stream0, sementara CPU melakukan pread miss dan
                // stream1 melakukan DMA-nya.
                self.run_grouped_segs(li, &hit_segs, gqt, uqt, dqt, h, n_ff)?;
                load_misses(self)?;
                self.run_grouped_segs(li, &miss_segs, gqt, uqt, dqt, h, n_ff)?;
            } else {
                load_misses(self)?;
                let all_segs: Vec<(usize, usize, [u64; 3], usize)> = segs.iter()
                    .map(|&(a, b2, ui)| (a, b2, uvas[ui], uexps[ui])).collect();
                self.run_grouped_segs(li, &all_segs, gqt, uqt, dqt, h, n_ff)?;
            }
            // Scatter balik ke layout per-slot [slot][ktop+1][h].
            let dst_idx2: Vec<i32> = pairs.iter().map(|pr| (pr.slot_i * (ktop + 1) + pr.gpu_idx) as i32).collect();
            let src_idx2: Vec<i32> = (0..npairs as i32).collect();
            self.ctx.copy_h2d(b.gidx_src, as_bytes(&src_idx2)).map_err(|e| anyhow!("upload gidx_src2: {e}"))?;
            self.ctx.copy_h2d(b.gidx_dst, as_bytes(&dst_idx2)).map_err(|e| anyhow!("upload gidx_dst2: {e}"))?;
            self.ctx.rows_copy(b.gdown, (h * 4) as i32, b.gdown_b, (h * 4) as i32, b.gidx_src, b.gidx_dst, npairs as i32, (h * 4) as i32)
                .map_err(|e| anyhow!("scatter down grouped: {e}"))?;
        }
        if ns > 0 && self.layers[li].shexp.is_some() {
            // Baris shexp per slot di indeks gpu_n slot itu.
            let src_idx3: Vec<i32> = (0..m as i32).collect();
            let dst_idx3: Vec<i32> = (0..m).map(|i| (i * (ktop + 1) + sinfos[i].gpu_pos.len()) as i32).collect();
            self.ctx.copy_h2d(b.gidx_src, as_bytes(&src_idx3)).map_err(|e| anyhow!("upload gidx_src3: {e}"))?;
            self.ctx.copy_h2d(b.gidx_dst, as_bytes(&dst_idx3)).map_err(|e| anyhow!("upload gidx_dst3: {e}"))?;
            self.ctx.rows_copy(b.bsx_down, (h * 4) as i32, b.gdown_b, (h * 4) as i32, b.gidx_src, b.gidx_dst, m as i32, (h * 4) as i32)
                .map_err(|e| anyhow!("scatter shexp grouped: {e}"))?;
        }
        // Bobot combine per slot [M][ktop+1] (shexp di indeks gpu_n, kompensasi scale).
        let mut gw = vec![0f32; m * (ktop + 1)];
        for (i, si) in sinfos.iter().enumerate() {
            for (gj, &(pos, _)) in si.gpu_pos.iter().enumerate() {
                gw[i * (ktop + 1) + gj] = si.rw[pos];
            }
            if ns > 0 && self.layers[li].shexp.is_some() {
                let idx = i * (ktop + 1) + si.gpu_pos.len();
                gw[idx] = if scale != 1.0 { w_sx[i] / scale } else { w_sx[i] };
            }
        }
        self.ctx.copy_h2d(b.gw, as_bytes(&gw)).map_err(|e| anyhow!("upload gw grouped: {e}"))?;
        self.ctx.moe_combine_b(b.bproj, b.gdown_b, b.gw, m as i32, (ktop + 1) as i32, h as i32, scale)
            .map_err(|e| anyhow!("combine grouped: {e}"))?;
        // Gabung hasil CPU tail per slot.
        for (i, rx) in cpu_rxs.into_iter().enumerate() {
            if let Some(rx) = rx {
                let cv = rx.recv().expect("cpu tail worker panic");
                self.ctx.copy_h2d(s.ffn_cpu, as_bytes(&cv)).map_err(|e| anyhow!("upload ffn_cpu grouped: {e}"))?;
                self.ctx.add_inplace(b.bproj + (i * h * 4) as u64, s.ffn_cpu, h as i32)
                    .map_err(|e| anyhow!("add cpu ffn grouped: {e}"))?;
            }
        }
        Ok(())
    }

    fn alloc_argmax(&self) -> Result<u64> {
        // pakai slot tabel expert (cukup 4 byte) agar tidak alokasi per langkah; tabel ditimpa sebelum dipakai lagi
        Ok(self.scratch.exp_table)
    }
}

fn as_bytes_mut<T>(v: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) }
}
