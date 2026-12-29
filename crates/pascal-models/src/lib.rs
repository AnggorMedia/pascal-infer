//! Model Dense (Llama-like) untuk pascal-infer.
//!
//! Fase ini (T3.1) fokus **kebenaran numerik**: graph Qwen2/Qwen2.5 dense
//! dijalankan penuh di CPU host dengan bobot yang sudah didequant ke f32.
//! Bobot dibaca langsung dari `GgufSet` (mmap GGUF) dan didequant memakai
//! `pascal_quant::dequant_to_f32`, jadi tidak ada duplikasi logika dequant.
//!
//! Catatan desain:
//! * Layer dimuat *satu per satu* (satu slot cache) supaya model 7B q4_k_m
//!   (≈26 GB bila didequant seluruhnya) tetap muat di RAM host 23 GB.
//! * Jalur GPU (VmmArena + kernel dp4a) sengaja belum dipakai di task ini;
//!   lihat `docs/` dan `bench/RESULTS.md` bagian Fase 3 untuk rencana T3.2.

pub mod cpu;
pub mod decode;
pub mod dense;
pub mod kv_page;

pub use dense::{DenseLayer, DenseTensor, Qwen2Config, Qwen2Dense};

/// Error crate ini memakai `anyhow` agar pesan konteks (nama tensor, dimensi)
/// mudah ditelusuri saat debugging numerik.
pub type Result<T> = anyhow::Result<T>;
