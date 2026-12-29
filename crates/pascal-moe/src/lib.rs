//! Graph MoE (Mixture-of-Experts) generik untuk keluarga Qwen3-MoE / Qwen3.5-MoE /
//! Qwen3-VL-MoE dan turunannya.
//!
//! Crate ini melengkapi `pascal-models` (graph Dense) dengan jalur feed-forward
//! MoE: router `ffn_gate_inp` → softmax → top-k → normalisasi bobot → FFN per
//! expert terpilih → penjumlahan berbobot → shared expert (opsional).
//!
//! Catatan desain penting:
//! - Router diimplementasikan sendiri di Rust murni (f32, deterministik, bisa
//!   diuji tanpa berkas model). `pascal-kernels-ffi` sengaja tidak dipakai pada
//!   jalur CPU.
//! - Bobot expert dibaca *lazy per layer* (`ExpertTensor::expert_into`) supaya
//!   model 13 GiB tidak perlu didequant penuh ke f32 (yang akan butuh >100 GiB).
//! - Tensor expert boleh berbentuk 3D `[k][n_out][n_expert]` (indeks expert =
//!   dimensi terakhir, tiap expert kontigu) atau sudah tergabung per-expert.

pub mod config;
pub mod dense_gpu;
pub mod gpu_engine;
pub mod layer;
pub mod router;

pub use config::{GatingFunc, HcConfig, MoeConfig, PleConfig};
pub use layer::{
    DeskripsiExps, ExpertTensor, MoeLayer, PeranTensor, Qwen2Moe, SharedExpert, deskripsi_moe,
    peran_tensor,
};
pub use router::{RouterPilihan, router_topk, router_topk_exp_probs_b};

pub type Result<T> = anyhow::Result<T>;
