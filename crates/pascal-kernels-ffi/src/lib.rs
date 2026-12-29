//! pascal-kernels-ffi — jembatan aman (tipis) ke `libpascal_sm61.so`.
//!
//! Kontrak ada di `kernels/include/pascal_sm61.h` (docs/02). Semua alamat device
//! adalah `u64` VA sehingga mode VMM dan fallback slab identik bagi kernel.
//!
//! T0.3/T1.1 — belum lengkap: baru konteks, kapabilitas, dan VMM. Tambahkan
//! wrapper baru setiap kali fungsi C ditambahkan, jangan pakai `extern` mentah
//! di crate lain.

use std::ffi::{c_char, c_int, CStr};
use std::fmt;
use std::sync::Arc;

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Ok = 0,
    Invalid = 1,
    Cuda = 2,
    Oom = 3,
    Unsupported = 4,
    Internal = 5,
}

impl Status {
    fn from_i32(v: i32) -> Self {
        match v {
            0 => Status::Ok,
            1 => Status::Invalid,
            2 => Status::Cuda,
            3 => Status::Oom,
            4 => Status::Unsupported,
            _ => Status::Internal,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct DeviceCaps {
    pub vmm_supported: i32,
    pub granularity_bytes: u64,
    pub vram_free_bytes: u64,
    pub vram_total_bytes: u64,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub max_shared_mem_optin: i32,
    pub concurrent_kernels: i32,
}

impl DeviceCaps {
    /// Pascal compute capability 6.1 (GP104 / Quadro P4000).
    pub fn is_sm61(&self) -> bool {
        self.sm_major == 6 && self.sm_minor == 1
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DevRef {
    pub va: u64,
    pub bytes: u32,
    pub flags: u32,
}

impl DevRef {
    pub const ALIASED: u32 = 1;
    pub const SCRATCH: u32 = 2;
}

#[derive(Debug)]
pub struct Error(pub Status, pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.0, self.1)
    }
}
impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

#[repr(C)]
pub struct RawContext {
    _private: [u8; 0],
}

extern "C" {
    fn pascal_ctx_create(out: *mut *mut RawContext) -> c_int;
    fn pascal_ctx_destroy(ctx: *mut RawContext) -> c_int;
    fn pascal_query_device_caps(ctx: *mut RawContext, out: *mut DeviceCaps) -> c_int;
    fn pascal_last_error(ctx: *mut RawContext) -> *const c_char;
    fn pascal_version_string() -> *const c_char;

    fn pascal_vmm_reserve_va(ctx: *mut RawContext, bytes: u64, out_va: *mut u64) -> c_int;
    fn pascal_vmm_create_and_map(
        ctx: *mut RawContext,
        va: u64,
        bytes: u64,
        out_handle: *mut u64,
    ) -> c_int;
    fn pascal_vmm_map_existing(ctx: *mut RawContext, va: u64, bytes: u64, handle: u64) -> c_int;
    fn pascal_vmm_unmap(ctx: *mut RawContext, va: u64, bytes: u64) -> c_int;
    fn pascal_vmm_release(ctx: *mut RawContext, handle: u64) -> c_int;
    fn pascal_vmm_free_va(ctx: *mut RawContext, va: u64, bytes: u64) -> c_int;

    fn pascal_malloc(ctx: *mut RawContext, bytes: u64, out_va: *mut u64) -> c_int;
    fn pascal_free(ctx: *mut RawContext, va: u64) -> c_int;

    fn pascal_stream_sync(ctx: *mut RawContext, stream_id: c_int) -> c_int;
    fn pascal_device_sync(ctx: *mut RawContext) -> c_int;
    fn pascal_host_alloc(ctx: *mut RawContext, bytes: u64, out: *mut *mut std::ffi::c_void) -> c_int;
    fn pascal_host_free(ctx: *mut RawContext, ptr: *mut std::ffi::c_void) -> c_int;
    fn pascal_copy_h2d_sync(ctx: *mut RawContext, dst: u64, src: *const u8, n: u64) -> c_int;
    fn pascal_memcpy_h2d_async(
        ctx: *mut RawContext,
        stream_id: c_int,
        dst: u64,
        src: *const u8,
        n: u64,
    ) -> c_int;
    fn pascal_copy_d2h_sync(ctx: *mut RawContext, dst: *mut u8, src: u64, n: u64) -> c_int;

    // ---- VMM tambahan (T3.2) ----
    fn pascal_vmm_set_access(ctx: *mut RawContext, va: u64, bytes: u64) -> c_int;
    fn pascal_mem_get_info(ctx: *mut RawContext, out_free: *mut u64, out_total: *mut u64) -> c_int;
    fn pascal_memset_d8(ctx: *mut RawContext, va: u64, value: u32, bytes: u64) -> c_int;

    fn pascal_quantize_act_q8_1(
        ctx: *mut RawContext,
        x: u64,
        y: u64,
        n_tokens: c_int,
        k: c_int,
    ) -> c_int;
    fn pascal_linear_q8_0_dp4a(
        ctx: *mut RawContext,
        w: u64,
        x: u64,
        y: u64,
        m: c_int,
        n_out: c_int,
        k: c_int,
        stream: c_int,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn pascal_linear_quant_f32(
        ctx: *mut RawContext,
        w_va: u64,
        x_va: u64,
        y_f32_va: u64,
        qtype: c_int,
        n_slices: c_int,
        m_rows: c_int,
        n_out: c_int,
        k_dim: c_int,
        w_is_table: c_int,
        x_is_table: c_int,
        stream_id: c_int,
    ) -> c_int;

    #[allow(clippy::too_many_arguments)]
    fn pascal_linear_quant_q8_1(
        ctx: *mut RawContext,
        w_va: u64,
        x_q8_1_va: u64,
        y_f32_va: u64,
        qtype: c_int,
        n_slices: c_int,
        m_rows: c_int,
        n_out: c_int,
        k_dim: c_int,
        w_is_table: c_int,
        x_is_table: c_int,
        stream_id: c_int,
    ) -> c_int;

    fn pascal_dequant_q8_0_f32(
        ctx: *mut RawContext,
        w: u64,
        out: u64,
        n: i64,
        stream: c_int,
    ) -> c_int;
    fn pascal_linear_prefill_f32(
        ctx: *mut RawContext,
        w: u64,
        x: u64,
        y: u64,
        scratch: u64,
        scratch_bytes: u64,
        m: c_int,
        n_out: c_int,
        k: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_rmsnorm(
        ctx: *mut RawContext,
        x: u64,
        w: u64,
        y: u64,
        n_rows: c_int,
        n_dim: c_int,
        eps: f32,
        stream: c_int,
    ) -> c_int;
    fn pascal_add_inplace(ctx: *mut RawContext, a: u64, b: u64, n: c_int, stream: c_int) -> c_int;
    fn pascal_scale_inplace(ctx: *mut RawContext, a: u64, scale: f32, n: c_int, stream: c_int) -> c_int;
    fn pascal_mul_vec_inplace(ctx: *mut RawContext, a: u64, w: u64, n: c_int, stream: c_int) -> c_int;
    fn pascal_gemv_f32(
        ctx: *mut RawContext,
        w: u64,
        x: u64,
        y: u64,
        n_out: c_int,
        k_dim: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_router_topk(
        ctx: *mut RawContext,
        logits: u64,
        out_idx: u64,
        out_w: u64,
        n_tokens: c_int,
        n_experts: c_int,
        k: c_int,
        mode: c_int,
        normalize: c_int,
        bias_va: u64,
        stream: c_int,
    ) -> c_int;
    fn pascal_router_softmax_experts(
        ctx: *mut RawContext,
        x: u64,
        n_tokens: c_int,
        n_experts: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_rope_f32(
        ctx: *mut RawContext,
        x: u64,
        inv_freq: u64,
        p: *const RopeParamsRaw,
        n_tokens: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_attn_decode_f32(
        ctx: *mut RawContext,
        q: u64,
        view: *const KvViewRaw,
        out: u64,
        scale: f32,
        stream: c_int,
    ) -> c_int;
    fn pascal_qsa_attn_decode_f32(
        ctx: *mut RawContext,
        q_f32: u64,
        k_table: u64,
        v_table: u64,
        sel_ids_va: u64,
        n_ids: c_int,
        out_f32: u64,
        n_kv_heads: c_int,
        n_heads: c_int,
        head_dim: c_int,
        page_tokens: c_int,
        q8_0: c_int,
        scale: f32,
        stream_id: c_int,
    ) -> c_int;
    fn pascal_kv_quantize(
        ctx: *mut RawContext,
        src: u64,
        page_table: u64,
        n_tokens: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        page_tokens: c_int,
        q8_0: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_kv_dequant(
        ctx: *mut RawContext,
        page_table: u64,
        dst: u64,
        n_tokens: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        page_tokens: c_int,
        q8_0: c_int,
        stream: c_int,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn pascal_kv_quantize_at(
        ctx: *mut RawContext,
        src: u64,
        page_table: u64,
        n_tokens: c_int,
        tok_start: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        page_tokens: c_int,
        q8_0: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_silu_mul(
        ctx: *mut RawContext,
        a: u64,
        b: u64,
        y: u64,
        n: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_gelu_erf_mul(
        ctx: *mut RawContext,
        a: u64,
        b: u64,
        y: u64,
        n: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_gelu_tanh_mul(
        ctx: *mut RawContext,
        a: u64,
        b: u64,
        y: u64,
        n: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_swiglu_oai_mul(
        ctx: *mut RawContext,
        a: u64,
        b: u64,
        y: u64,
        n: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_shortconv(
        ctx: *mut RawContext,
        inproj_va: u64,
        convw_va: u64,
        state_va: u64,
        y_va: u64,
        n_tokens: c_int,
        h: c_int,
        k: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_moe_combine(
        ctx: *mut RawContext,
        out: u64,
        partial: u64,
        weights: u64,
        k: c_int,
        dim: c_int,
        scale: f32,
        stream: c_int,
    ) -> c_int;
    fn pascal_linear_f32(
        ctx: *mut RawContext,
        w: u64,
        x: u64,
        y: u64,
        m: c_int,
        n_out: c_int,
        k_dim: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_ssm_decode(ctx: *mut RawContext, p: *const SsmParamsRaw) -> c_int;
    fn pascal_ssm_decode_b(ctx: *mut RawContext, p: *const SsmBatchParamsRaw) -> c_int;
    fn pascal_attn_decode_b(ctx: *mut RawContext, q: u64, out: u64, p: *const AttnBatchParamsRaw) -> c_int;
    fn pascal_kv_quantize_b(ctx: *mut RawContext, src: u64, p: *const KvQBatchParamsRaw) -> c_int;
    fn pascal_rope_f32_b(ctx: *mut RawContext, x: u64, inv_freq: u64, p: *const RopeBatchParamsRaw) -> c_int;
    fn pascal_qgate_split_b(
        ctx: *mut RawContext,
        src: u64,
        q: u64,
        gate: u64,
        n_heads: c_int,
        head_dim: c_int,
        batch_m: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_gemv_f32_b(
        ctx: *mut RawContext,
        w: u64,
        x: u64,
        y: u64,
        n_out: c_int,
        k_dim: c_int,
        y_stride: c_int,
        batch_m: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_qgate_split(
        ctx: *mut RawContext,
        src: u64,
        q: u64,
        gate: u64,
        n_heads: c_int,
        head_dim: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_sigmoid_mul_inplace(
        ctx: *mut RawContext,
        a: u64,
        g: u64,
        n: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_hc_norm(
        ctx: *mut RawContext,
        xhc: u64,
        norm: u64,
        out: u64,
        n_tokens: c_int,
        hc: c_int,
        dim: c_int,
        eps: f32,
        stream: c_int,
    ) -> c_int;
    fn pascal_hc_lo_inj(
        ctx: *mut RawContext,
        li: u64,
        lo: u64,
        inj: u64,
        lr: c_int,
        hc: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_hc_gate_mean(
        ctx: *mut RawContext,
        xn: u64,
        gate: u64,
        out: u64,
        hc: c_int,
        dim: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_rows_copy(
        ctx: *mut RawContext,
        src: u64,
        src_stride: c_int,
        dst: u64,
        dst_stride: c_int,
        src_idx: u64,
        dst_idx: u64,
        n_rows: c_int,
        row_bytes: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_moe_combine_b(
        ctx: *mut RawContext,
        out: u64,
        partial: u64,
        weights: u64,
        n_tokens: c_int,
        k: c_int,
        dim: c_int,
        scale: f32,
        stream: c_int,
    ) -> c_int;
    fn pascal_hc_norm_q(
        ctx: *mut RawContext,
        xhc: u64,
        norm: u64,
        xn: u64,
        xq: u64,
        n_tokens: c_int,
        hc: c_int,
        dim: c_int,
        eps: f32,
        stream: c_int,
    ) -> c_int;
    fn pascal_hc_lo_inj_q(
        ctx: *mut RawContext,
        li: u64,
        lo: u64,
        xq: u64,
        inj: u64,
        lr: c_int,
        hc: c_int,
        n_tokens: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_hc_lo_inj_b(
        ctx: *mut RawContext,
        li: u64,
        lo: u64,
        inj: u64,
        lr: c_int,
        hc: c_int,
        n_tokens: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_hc_gate_mean_b(
        ctx: *mut RawContext,
        xn: u64,
        gate: u64,
        out: u64,
        hc: c_int,
        dim: c_int,
        n_tokens: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_hc_combine_b(
        ctx: *mut RawContext,
        xhc: u64,
        y: u64,
        inj: u64,
        hc: c_int,
        dim: c_int,
        n_tokens: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_hc_combine(
        ctx: *mut RawContext,
        xhc: u64,
        y: u64,
        inj: u64,
        hc: c_int,
        dim: c_int,
        stream: c_int,
    ) -> c_int;
    fn pascal_sample_host(
        ctx: *mut RawContext,
        logits: u64,
        p: *const SampleParamsRaw,
        n_vocab: c_int,
        out_token: *mut c_int,
    ) -> c_int;
    fn pascal_argmax_f32(
        ctx: *mut RawContext,
        logits: u64,
        out_i32: u64,
        n_vocab: c_int,
        stream: c_int,
    ) -> c_int;
}

/// Cermin `PascalSsmParams`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SsmParamsRaw {
    pub qkv_va: u64,
    pub z_gate_va: u64,
    pub beta_va: u64,
    pub alpha_va: u64,
    pub conv_w_va: u64,
    pub conv_state_va: u64,
    pub a_va: u64,
    pub dt_bias_va: u64,
    pub norm_va: u64,
    pub rec_state_va: u64,
    pub out_va: u64,
    pub conv_channels: i32,
    pub key_dim: i32,
    pub n_k_heads: i32,
    pub n_v_heads: i32,
    pub state_dim: i32,
    pub conv_k: i32,
    pub eps: f32,
    pub gate_sigmoid: i32,
    pub stream_id: i32,
}

/// Cermin `PascalSsmBatchParams`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SsmBatchParamsRaw {
    pub qkv_va: u64,
    pub qkv_row_stride: i32,
    pub z_va: u64,
    pub z_row_stride: i32,
    pub beta_va: u64,
    pub beta_row_stride: i32,
    pub alpha_va: u64,
    pub alpha_off: i32,
    pub conv_w_va: u64,
    pub conv_ptrs_va: u64,
    pub a_va: u64,
    pub dt_bias_va: u64,
    pub norm_va: u64,
    pub rec_ptrs_va: u64,
    pub out_va: u64,
    pub out_row_stride: i32,
    pub conv_channels: i32,
    pub key_dim: i32,
    pub n_k_heads: i32,
    pub n_v_heads: i32,
    pub state_dim: i32,
    pub conv_k: i32,
    pub eps: f32,
    pub gate_sigmoid: i32,
    pub batch_m: i32,
    pub slot_ids: [i32; 16],
    pub stream_id: i32,
}

/// Cermin `PascalAttnBatchParams`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AttnBatchParamsRaw {
    pub k_ptrs_va: u64,
    pub v_ptrs_va: u64,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub page_tokens: i32,
    pub q8_0: i32,
    pub scale: f32,
    pub batch_m: i32,
    pub slot_ids: [i32; 16],
    pub kv_lens: [i32; 16],
    pub stream_id: i32,
    pub window: i32,
    pub sink_va: u64,
}

/// Cermin `PascalKvQBatchParams`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct KvQBatchParamsRaw {
    pub table_ptrs_va: u64,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub page_tokens: i32,
    pub q8_0: i32,
    pub batch_m: i32,
    pub slot_ids: [i32; 16],
    pub poss: [i32; 16],
    pub stream_id: i32,
}

/// Cermin `PascalRopeBatchParams`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RopeBatchParamsRaw {
    pub n_heads: i32,
    pub head_dim: i32,
    pub rope_dim: i32,
    pub style: i32,
    pub batch_m: i32,
    pub poss: [i32; 16],
    pub stream_id: i32,
}

/// Cermin `PascalRopeParams` (docs/02 §6c).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RopeParamsRaw {
    pub n_heads: i32,
    pub head_dim: i32,
    pub rope_dim: i32,
    pub style: i32,
    pub pos_offset: i32,
}

/// Cermin `PascalKvView`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct KvViewRaw {
    pub k_page_table_va: u64,
    pub v_page_table_va: u64,
    pub n_pages: i32,
    pub page_tokens: i32,
    pub n_kv_heads: i32,
    pub n_heads: i32,
    pub head_dim: i32,
    pub kv_len: i32,
    pub q8_0: i32,
    pub window: i32,
    pub sink_va: u64,
}

/// Cermin `PascalSampleParams`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SampleParamsRaw {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u32,
    pub step: u64,
}

impl Default for SampleParamsRaw {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 0,
            top_p: 0.95,
            min_p: 0.0,
            seed: 0,
            step: 0,
        }
    }
}

/// Konteks CUDA + 3 stream + cuBLAS. Dipakai lintas-crate lewat `Arc<Context>`.
pub struct Context {
    raw: *mut RawContext,
    caps: DeviceCaps,
}

// Kernel library hanya diakses dari satu thread pemilik scheduler; bila nanti
// dipakai multi-thread, bungkus dengan Mutex di pemanggil.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl Context {
    pub fn new() -> Result<Arc<Self>> {
        let mut raw = std::ptr::null_mut();
        let st = Status::from_i32(unsafe { pascal_ctx_create(&mut raw) });
        if st != Status::Ok || raw.is_null() {
            return Err(Error(st, format!("pascal_ctx_create gagal ({st:?})")));
        }
        let mut caps = DeviceCaps::default();
        let st2 = Status::from_i32(unsafe { pascal_query_device_caps(raw, &mut caps) });
        if st2 != Status::Ok {
            return Err(Error(st2, "pascal_query_device_caps gagal".into()));
        }
        Ok(Arc::new(Self { raw, caps }))
    }

    pub fn caps(&self) -> DeviceCaps {
        self.caps
    }

    pub fn last_error(&self) -> String {
        unsafe {
            let p = pascal_last_error(self.raw);
            if p.is_null() {
                return String::new();
            }
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }

    pub fn version() -> String {
        unsafe {
            let p = pascal_version_string();
            if p.is_null() {
                return "?".into();
            }
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }

    fn check(&self, st: i32, what: &str) -> Result<()> {
        let s = Status::from_i32(st);
        if s == Status::Ok {
            Ok(())
        } else {
            Err(Error(s, format!("{what}: {}", self.last_error())))
        }
    }

    // ---- VMM ----

    pub fn vmm_reserve_va(&self, bytes: u64) -> Result<u64> {
        let mut va = 0u64;
        let st = unsafe { pascal_vmm_reserve_va(self.raw, bytes, &mut va) };
        self.check(st, "vmm_reserve_va")?;
        Ok(va)
    }

    /// Membuat chunk fisik + memetakannya ke `va`. Mengembalikan handle (refcount=1 untuk map ini).
    pub fn vmm_create_and_map(&self, va: u64, bytes: u64) -> Result<u64> {
        let mut h = 0u64;
        let st = unsafe { pascal_vmm_create_and_map(self.raw, va, bytes, &mut h) };
        self.check(st, "vmm_create_and_map")?;
        Ok(h)
    }

    /// Aliasing: handle yang sama dipetakan ke VA lain (shared prefix KV, 0 byte tambahan).
    pub fn vmm_map_existing(&self, va: u64, bytes: u64, handle: u64) -> Result<()> {
        let st = unsafe { pascal_vmm_map_existing(self.raw, va, bytes, handle) };
        self.check(st, "vmm_map_existing")
    }

    pub fn vmm_unmap(&self, va: u64, bytes: u64) -> Result<()> {
        let st = unsafe { pascal_vmm_unmap(self.raw, va, bytes) };
        self.check(st, "vmm_unmap")
    }

    pub fn vmm_release(&self, handle: u64) -> Result<()> {
        let st = unsafe { pascal_vmm_release(self.raw, handle) };
        self.check(st, "vmm_release")
    }

    pub fn vmm_free_va(&self, va: u64, bytes: u64) -> Result<()> {
        let st = unsafe { pascal_vmm_free_va(self.raw, va, bytes) };
        self.check(st, "vmm_free_va")
    }

    // ---- alokasi biasa ----

    pub fn malloc(&self, bytes: u64) -> Result<u64> {
        let mut va = 0u64;
        let st = unsafe { pascal_malloc(self.raw, bytes, &mut va) };
        self.check(st, "malloc")?;
        Ok(va)
    }

    pub fn free(&self, va: u64) -> Result<()> {
        let st = unsafe { pascal_free(self.raw, va) };
        self.check(st, "free")
    }

    pub fn ssm_decode(&self, p: &SsmParamsRaw) -> Result<()> {
        let st = unsafe { pascal_ssm_decode(self.raw, p) };
        self.check(st, "ssm_decode")
    }

    pub fn ssm_decode_b(&self, p: &SsmBatchParamsRaw) -> Result<()> {
        let st = unsafe { pascal_ssm_decode_b(self.raw, p) };
        self.check(st, "ssm_decode_b")
    }

    pub fn attn_decode_b(&self, q_va: u64, out_va: u64, p: &AttnBatchParamsRaw) -> Result<()> {
        let st = unsafe { pascal_attn_decode_b(self.raw, q_va, out_va, p) };
        self.check(st, "attn_decode_b")
    }

    pub fn kv_quantize_b(&self, src_va: u64, p: &KvQBatchParamsRaw) -> Result<()> {
        let st = unsafe { pascal_kv_quantize_b(self.raw, src_va, p) };
        self.check(st, "kv_quantize_b")
    }

    pub fn rope_b(&self, x_va: u64, inv_freq_va: u64, p: &RopeBatchParamsRaw) -> Result<()> {
        let st = unsafe { pascal_rope_f32_b(self.raw, x_va, inv_freq_va, p) };
        self.check(st, "rope_b")
    }

    pub fn qgate_split_b(&self, src_va: u64, q_va: u64, gate_va: u64, n_heads: i32, head_dim: i32, batch_m: i32) -> Result<()> {
        let st = unsafe { pascal_qgate_split_b(self.raw, src_va, q_va, gate_va, n_heads, head_dim, batch_m, 0) };
        self.check(st, "qgate_split_b")
    }

    pub fn gemv_f32_b(&self, w_va: u64, x_va: u64, y_va: u64, n_out: i32, k_dim: i32, y_stride: i32, batch_m: i32) -> Result<()> {
        let st = unsafe { pascal_gemv_f32_b(self.raw, w_va, x_va, y_va, n_out, k_dim, y_stride, batch_m, 0) };
        self.check(st, "gemv_f32_b")
    }

    pub fn qgate_split(
        &self,
        src_va: u64,
        q_va: u64,
        gate_va: u64,
        n_heads: i32,
        head_dim: i32,
    ) -> Result<()> {
        let st = unsafe {
            pascal_qgate_split(self.raw, src_va, q_va, gate_va, n_heads, head_dim, 0)
        };
        self.check(st, "qgate_split")
    }

    pub fn sigmoid_mul_inplace(&self, a_va: u64, g_va: u64, n: i32) -> Result<()> {
        let st = unsafe { pascal_sigmoid_mul_inplace(self.raw, a_va, g_va, n, 0) };
        self.check(st, "sigmoid_mul_inplace")
    }

    pub fn hc_norm(&self, xhc_va: u64, norm_va: u64, out_va: u64, n_tokens: i32, hc: i32, dim: i32, eps: f32) -> Result<()> {
        let st = unsafe { pascal_hc_norm(self.raw, xhc_va, norm_va, out_va, n_tokens, hc, dim, eps, 0) };
        self.check(st, "hc_norm")
    }

    pub fn hc_lo_inj(&self, li_va: u64, lo_va: u64, inj_va: u64, lr: i32, hc: i32) -> Result<()> {
        let st = unsafe { pascal_hc_lo_inj(self.raw, li_va, lo_va, inj_va, lr, hc, 0) };
        self.check(st, "hc_lo_inj")
    }

    pub fn hc_gate_mean(&self, xn_va: u64, gate_va: u64, out_va: u64, hc: i32, dim: i32) -> Result<()> {
        let st = unsafe { pascal_hc_gate_mean(self.raw, xn_va, gate_va, out_va, hc, dim, 0) };
        self.check(st, "hc_gate_mean")
    }

    pub fn hc_combine(&self, xhc_va: u64, y_va: u64, inj_va: u64, hc: i32, dim: i32) -> Result<()> {
        let st = unsafe { pascal_hc_combine(self.raw, xhc_va, y_va, inj_va, hc, dim, 0) };
        self.check(st, "hc_combine")
    }

    pub fn rows_copy(&self, src_va: u64, src_stride: i32, dst_va: u64, dst_stride: i32, src_idx_va: u64, dst_idx_va: u64, n_rows: i32, row_bytes: i32) -> Result<()> {
        let st = unsafe { pascal_rows_copy(self.raw, src_va, src_stride, dst_va, dst_stride, src_idx_va, dst_idx_va, n_rows, row_bytes, 0) };
        self.check(st, "rows_copy")
    }

    pub fn moe_combine_b(&self, out_va: u64, partial_va: u64, weights_va: u64, n_tokens: i32, k: i32, dim: i32, scale: f32) -> Result<()> {
        let st = unsafe { pascal_moe_combine_b(self.raw, out_va, partial_va, weights_va, n_tokens, k, dim, scale, 0) };
        self.check(st, "moe_combine_b")
    }

    pub fn hc_norm_q(&self, xhc_va: u64, norm_va: u64, xn_va: u64, xq_va: u64, n_tokens: i32, hc: i32, dim: i32, eps: f32) -> Result<()> {
        let st = unsafe { pascal_hc_norm_q(self.raw, xhc_va, norm_va, xn_va, xq_va, n_tokens, hc, dim, eps, 0) };
        self.check(st, "hc_norm_q")
    }

    pub fn hc_lo_inj_q(&self, li_va: u64, lo_va: u64, xq_va: u64, inj_va: u64, lr: i32, hc: i32, n_tokens: i32) -> Result<()> {
        let st = unsafe { pascal_hc_lo_inj_q(self.raw, li_va, lo_va, xq_va, inj_va, lr, hc, n_tokens, 0) };
        self.check(st, "hc_lo_inj_q")
    }

    pub fn hc_lo_inj_b(&self, li_va: u64, lo_va: u64, inj_va: u64, lr: i32, hc: i32, n_tokens: i32) -> Result<()> {
        let st = unsafe { pascal_hc_lo_inj_b(self.raw, li_va, lo_va, inj_va, lr, hc, n_tokens, 0) };
        self.check(st, "hc_lo_inj_b")
    }

    pub fn hc_gate_mean_b(&self, xn_va: u64, gate_va: u64, out_va: u64, hc: i32, dim: i32, n_tokens: i32) -> Result<()> {
        let st = unsafe { pascal_hc_gate_mean_b(self.raw, xn_va, gate_va, out_va, hc, dim, n_tokens, 0) };
        self.check(st, "hc_gate_mean_b")
    }

    pub fn hc_combine_b(&self, xhc_va: u64, y_va: u64, inj_va: u64, hc: i32, dim: i32, n_tokens: i32) -> Result<()> {
        let st = unsafe { pascal_hc_combine_b(self.raw, xhc_va, y_va, inj_va, hc, dim, n_tokens, 0) };
        self.check(st, "hc_combine_b")
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            pascal_ctx_destroy(self.raw);
        }
    }
}

impl Context {
    // ---- transfer & sinkronisasi ----

    pub fn host_alloc(&self, bytes: usize) -> Result<PinnedHost> {
        let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
        let st = unsafe { pascal_host_alloc(self.raw, bytes as u64, &mut p) };
        self.check(st, "host_alloc")?;
        Ok(PinnedHost { ctx: self.raw, ptr: p as *mut u8, len: bytes })
    }

    pub fn copy_h2d(&self, dst_va: u64, src: &[u8]) -> Result<()> {
        let st = unsafe { pascal_copy_h2d_sync(self.raw, dst_va, src.as_ptr(), src.len() as u64) };
        self.check(st, "copy_h2d")
    }

    /// H2D asinkron pada stream compute konteks (`stream_sync(id)` menunggu).
    pub fn copy_h2d_async(&self, dst_va: u64, src: &[u8], stream_id: i32) -> Result<()> {
        let st = unsafe {
            pascal_memcpy_h2d_async(
                self.raw,
                stream_id,
                dst_va,
                src.as_ptr(),
                src.len() as u64,
            )
        };
        self.check(st, "copy_h2d_async")
    }

    pub fn copy_d2h(&self, dst: &mut [u8], src_va: u64) -> Result<()> {
        let st =
            unsafe { pascal_copy_d2h_sync(self.raw, dst.as_mut_ptr(), src_va, dst.len() as u64) };
        self.check(st, "copy_d2h")
    }

    /// Tulis satu byte berulang ke rentang VA device (`cuMemsetD8`).
    pub fn memset_d8(&self, va: u64, value: u8, bytes: u64) -> Result<()> {
        let st = unsafe { pascal_memset_d8(self.raw, va, value as u32, bytes) };
        self.check(st, "memset_d8")
    }

    /// Sisa dan total VRAM fisik saat ini (byte) — dipakai pagar anti-OOM.
    pub fn mem_get_info(&self) -> Result<(u64, u64)> {
        let mut free = 0u64;
        let mut total = 0u64;
        let st = unsafe { pascal_mem_get_info(self.raw, &mut free, &mut total) };
        self.check(st, "mem_get_info")?;
        Ok((free, total))
    }

    /// Set hak akses baca-tulis untuk rentang VA yang sudah dipetakan.
    pub fn vmm_set_access(&self, va: u64, bytes: u64) -> Result<()> {
        let st = unsafe { pascal_vmm_set_access(self.raw, va, bytes) };
        self.check(st, "vmm_set_access")
    }

    pub fn stream_sync(&self, stream: i32) -> Result<()> {
        let st = unsafe { pascal_stream_sync(self.raw, stream) };
        self.check(st, "stream_sync")
    }

    /// Wajib dipakai untuk mengukur waktu: kernel berjalan di legacy default stream.
    pub fn device_sync(&self) -> Result<()> {
        let st = unsafe { pascal_device_sync(self.raw) };
        self.check(st, "device_sync")
    }

    // ---- kernel dense ----

    pub fn quantize_act_q8_1(&self, x_va: u64, y_va: u64, n_tokens: i32, k: i32) -> Result<()> {
        let st = unsafe { pascal_quantize_act_q8_1(self.raw, x_va, y_va, n_tokens, k) };
        self.check(st, "quantize_act_q8_1")
    }

    pub fn linear_q8_0_dp4a(
        &self,
        w_va: u64,
        x_va: u64,
        y_va: u64,
        m: i32,
        n_out: i32,
        k: i32,
        stream: i32,
    ) -> Result<()> {
        let st =
            unsafe { pascal_linear_q8_0_dp4a(self.raw, w_va, x_va, y_va, m, n_out, k, stream) };
        self.check(st, "linear_q8_0_dp4a")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_quant_f32(
        &self,
        w_va: u64,
        x_va: u64,
        y_va: u64,
        qtype: i32,
        n_slices: i32,
        m_rows: i32,
        n_out: i32,
        k_dim: i32,
        w_is_table: bool,
        x_is_table: bool,
        stream: i32,
    ) -> Result<()> {
        let st = unsafe {
            pascal_linear_quant_f32(
                self.raw, w_va, x_va, y_va, qtype, n_slices, m_rows, n_out, k_dim,
                w_is_table as c_int, x_is_table as c_int, stream,
            )
        };
        self.check(st, "linear_quant_f32")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_quant_q8_1(
        &self,
        w_va: u64,
        x_q8_1_va: u64,
        y_va: u64,
        qtype: i32,
        n_slices: i32,
        m_rows: i32,
        n_out: i32,
        k_dim: i32,
        w_is_table: bool,
        x_is_table: bool,
        stream: i32,
    ) -> Result<()> {
        let st = unsafe {
            pascal_linear_quant_q8_1(
                self.raw, w_va, x_q8_1_va, y_va, qtype, n_slices, m_rows, n_out, k_dim,
                w_is_table as c_int, x_is_table as c_int, stream,
            )
        };
        self.check(st, "linear_quant_q8_1")
    }

    pub fn dequant_q8_0_f32(
        &self,
        w_va: u64,
        out_va: u64,
        n_elems: i64,
        stream: i32,
    ) -> Result<()> {
        let st = unsafe { pascal_dequant_q8_0_f32(self.raw, w_va, out_va, n_elems, stream) };
        self.check(st, "dequant_q8_0_f32")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_prefill_f32(
        &self,
        w_va: u64,
        x_va: u64,
        y_va: u64,
        scratch_va: u64,
        scratch_bytes: u64,
        m: i32,
        n_out: i32,
        k: i32,
        stream: i32,
    ) -> Result<()> {
        let st = unsafe {
            pascal_linear_prefill_f32(
                self.raw,
                w_va,
                x_va,
                y_va,
                scratch_va,
                scratch_bytes,
                m,
                n_out,
                k,
                stream,
            )
        };
        self.check(st, "linear_prefill_f32")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm(
        &self,
        x_va: u64,
        w_va: u64,
        y_va: u64,
        n_rows: i32,
        n_dim: i32,
        eps: f32,
    ) -> Result<()> {
        let st = unsafe { pascal_rmsnorm(self.raw, x_va, w_va, y_va, n_rows, n_dim, eps, 0) };
        self.check(st, "rmsnorm")
    }

    pub fn add_inplace(&self, a_va: u64, b_va: u64, n: i32) -> Result<()> {
        let st = unsafe { pascal_add_inplace(self.raw, a_va, b_va, n, 0) };
        self.check(st, "add_inplace")
    }

    pub fn scale_inplace(&self, a_va: u64, scale: f32, n: i32) -> Result<()> {
        let st = unsafe { pascal_scale_inplace(self.raw, a_va, scale, n, 0) };
        self.check(st, "scale_inplace")
    }

    pub fn mul_vec_inplace(&self, a_va: u64, w_va: u64, n: i32) -> Result<()> {
        let st = unsafe { pascal_mul_vec_inplace(self.raw, a_va, w_va, n, 0) };
        self.check(st, "mul_vec_inplace")
    }

    // ---- MoE router ----

    #[allow(clippy::too_many_arguments)]
    pub fn router_topk(
        &self,
        logits_va: u64,
        out_idx_va: u64,
        out_w_va: u64,
        n_tokens: i32,
        n_experts: i32,
        k: i32,
        sigmoid: bool,
        normalize: bool,
        bias_va: u64,
    ) -> Result<()> {
        // mode 0 = softmax (bias = gate_inp_b pada logit), mode 1 = sigmoid polos.
        self.router_topk_mode(logits_va, out_idx_va, out_w_va, n_tokens, n_experts, k,
            if sigmoid { 1 } else { 0 }, normalize, bias_va)
    }

    /// Mode kernel router eksplisit: 0 softmax, 1 sigmoid, 2 sigmoid +
    /// exp_probs_b (bias hanya untuk seleksi top-k, bobot sigmoid murni).
    #[allow(clippy::too_many_arguments)]
    pub fn router_topk_mode(
        &self,
        logits_va: u64,
        out_idx_va: u64,
        out_w_va: u64,
        n_tokens: i32,
        n_experts: i32,
        k: i32,
        mode: i32,
        normalize: bool,
        bias_va: u64,
    ) -> Result<()> {
        let st = unsafe {
            pascal_router_topk(
                self.raw,
                logits_va,
                out_idx_va,
                out_w_va,
                n_tokens,
                n_experts,
                k,
                mode,
                normalize as i32,
                bias_va,
                0,
            )
        };
        self.check(st, "router_topk")
    }

    pub fn router_softmax_experts(&self, x_va: u64, n_tokens: i32, n_experts: i32) -> Result<()> {
        let st = unsafe { pascal_router_softmax_experts(self.raw, x_va, n_tokens, n_experts, 0) };
        self.check(st, "router_softmax_experts")
    }

    // ---- RoPE ----

    pub fn rope(
        &self,
        x_va: u64,
        inv_freq_va: u64,
        p: &RopeParamsRaw,
        n_tokens: i32,
    ) -> Result<()> {
        let st = unsafe { pascal_rope_f32(self.raw, x_va, inv_freq_va, p, n_tokens, 0) };
        self.check(st, "rope")
    }

    // ---- attention & KV ----

    pub fn attn_decode(&self, q_va: u64, view: &KvViewRaw, out_va: u64, scale: f32) -> Result<()> {
        let st = unsafe { pascal_attn_decode_f32(self.raw, q_va, view, out_va, scale, 0) };
        self.check(st, "attn_decode")
    }
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_attn_decode_f32(
        &self,
        q_va: u64,
        k_table_va: u64,
        v_table_va: u64,
        sel_ids_va: u64,
        n_ids: i32,
        out_va: u64,
        n_kv_heads: i32,
        n_heads: i32,
        head_dim: i32,
        page_tokens: i32,
        q8_0: bool,
        scale: f32,
        stream_id: i32,
    ) -> Result<()> {
        let st = unsafe {
            pascal_qsa_attn_decode_f32(
                self.raw, q_va, k_table_va, v_table_va, sel_ids_va, n_ids, out_va,
                n_kv_heads, n_heads, head_dim, page_tokens, q8_0 as c_int, scale, stream_id,
            )
        };
        self.check(st, "qsa_attn_decode_f32")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_quantize(
        &self,
        src_va: u64,
        page_table_va: u64,
        n_tokens: i32,
        n_kv_heads: i32,
        head_dim: i32,
        page_tokens: i32,
        q8_0: bool,
    ) -> Result<()> {
        let st = unsafe {
            pascal_kv_quantize(
                self.raw,
                src_va,
                page_table_va,
                n_tokens,
                n_kv_heads,
                head_dim,
                page_tokens,
                q8_0 as i32,
                0,
            )
        };
        self.check(st, "kv_quantize")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_quantize_at(
        &self,
        src_va: u64,
        page_table_va: u64,
        n_tokens: i32,
        tok_start: i32,
        n_kv_heads: i32,
        head_dim: i32,
        page_tokens: i32,
        q8_0: bool,
    ) -> Result<()> {
        let st = unsafe {
            pascal_kv_quantize_at(
                self.raw,
                src_va,
                page_table_va,
                n_tokens,
                tok_start,
                n_kv_heads,
                head_dim,
                page_tokens,
                q8_0 as i32,
                0,
            )
        };
        self.check(st, "kv_quantize_at")
    }

    pub fn silu_mul(&self, a_va: u64, b_va: u64, y_va: u64, n: i32) -> Result<()> {
        let st = unsafe { pascal_silu_mul(self.raw, a_va, b_va, y_va, n, 0) };
        self.check(st, "silu_mul")
    }

    pub fn gelu_erf_mul(&self, a_va: u64, b_va: u64, y_va: u64, n: i32) -> Result<()> {
        let st = unsafe { pascal_gelu_erf_mul(self.raw, a_va, b_va, y_va, n, 0) };
        self.check(st, "gelu_erf_mul")
    }

    pub fn gelu_tanh_mul(&self, a_va: u64, b_va: u64, y_va: u64, n: i32) -> Result<()> {
        let st = unsafe { pascal_gelu_tanh_mul(self.raw, a_va, b_va, y_va, n, 0) };
        self.check(st, "gelu_tanh_mul")
    }

    pub fn swiglu_oai_mul(&self, a_va: u64, b_va: u64, y_va: u64, n: i32) -> Result<()> {
        let st = unsafe { pascal_swiglu_oai_mul(self.raw, a_va, b_va, y_va, n, 0) };
        self.check(st, "swiglu_oai_mul")
    }

    pub fn shortconv(
        &self,
        inproj_va: u64,
        convw_va: u64,
        state_va: u64,
        y_va: u64,
        n_tokens: i32,
        h: i32,
        k: i32,
    ) -> Result<()> {
        let st = unsafe { pascal_shortconv(self.raw, inproj_va, convw_va, state_va, y_va, n_tokens, h, k, 0) };
        self.check(st, "shortconv")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine(
        &self,
        out_va: u64,
        partial_va: u64,
        weights_va: u64,
        k: i32,
        dim: i32,
        scale: f32,
    ) -> Result<()> {
        let st = unsafe { pascal_moe_combine(self.raw, out_va, partial_va, weights_va, k, dim, scale, 0) };
        self.check(st, "moe_combine")
    }

    pub fn gemv_f32(
        &self,
        w_va: u64,
        x_va: u64,
        y_va: u64,
        n_out: i32,
        k_dim: i32,
        stream: i32,
    ) -> Result<()> {
        let st = unsafe {
            pascal_gemv_f32(self.raw, w_va, x_va, y_va, n_out, k_dim, stream)
        };
        self.check(st, "gemv_f32")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_f32(
        &self,
        w_va: u64,
        x_va: u64,
        y_va: u64,
        m: i32,
        n_out: i32,
        k_dim: i32,
        stream: i32,
    ) -> Result<()> {
        let st = unsafe { pascal_linear_f32(self.raw, w_va, x_va, y_va, m, n_out, k_dim, stream) };
        self.check(st, "linear_f32")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_dequant(
        &self,
        page_table_va: u64,
        dst_va: u64,
        n_tokens: i32,
        n_kv_heads: i32,
        head_dim: i32,
        page_tokens: i32,
        q8_0: bool,
    ) -> Result<()> {
        let st = unsafe {
            pascal_kv_dequant(
                self.raw,
                page_table_va,
                dst_va,
                n_tokens,
                n_kv_heads,
                head_dim,
                page_tokens,
                q8_0 as i32,
                0,
            )
        };
        self.check(st, "kv_dequant")
    }

    // ---- sampling ----

    pub fn sample(&self, logits_va: u64, p: &SampleParamsRaw, n_vocab: i32) -> Result<i32> {
        let mut tok: c_int = -1;
        let st = unsafe { pascal_sample_host(self.raw, logits_va, p, n_vocab, &mut tok) };
        self.check(st, "sample")?;
        Ok(tok)
    }

    pub fn argmax(&self, logits_va: u64, out_i32_va: u64, n_vocab: i32) -> Result<()> {
        let st = unsafe { pascal_argmax_f32(self.raw, logits_va, out_i32_va, n_vocab, 0) };
        self.check(st, "argmax")
    }
}


/// Pinned host buffer (cudaHostAllocPortable). Tidak di-`Send` agar tidak dipakai lintas thread tanpa sinkronisasi.
pub struct PinnedHost {
    ctx: *mut RawContext,
    ptr: *mut u8,
    len: usize,
}
impl PinnedHost {
    pub fn len(&self) -> usize { self.len }
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}
impl Drop for PinnedHost {
    fn drop(&mut self) {
        unsafe { pascal_host_free(self.ctx, self.ptr as *mut std::ffi::c_void); }
    }
}
