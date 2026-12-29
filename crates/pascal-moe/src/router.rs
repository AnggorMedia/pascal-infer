//! Router top-k MoE dalam Rust murni (f32, deterministik).
//!
//! Implementasi sendiri (bukan lewat `pascal-kernels-ffi`) supaya bobot expert
//! dapat diuji tanpa GPU maupun berkas model, dan supaya hasilnya bit-identik
//! di setiap mesin.
//!
//! Urutan operasi mengikuti `build_moe_ffn` di llama.cpp: skor router dihitung
//! untuk semua expert, dipotong ke top-k, lalu (opsional) dinormalisasi agar
//! jumlah bobot terpilih = 1.0.

use crate::config::GatingFunc;

/// Hasil pemilihan expert untuk satu token.
#[derive(Debug, Clone, PartialEq)]
pub struct RouterPilihan {
    /// Indeks expert terpilih, terurut bobot menurun.
    pub idx: Vec<usize>,
    /// Bobot untuk tiap expert pada `idx` (sama panjang).
    pub bobot: Vec<f32>,
}

/// Softplus numerik stabil: `ln(1 + e^x)`.
fn softplus(x: f32) -> f32 {
    // Untuk x besar, e^x meluap; gunakan bentuk setara ln1p(e^-x) + x.
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn skor_router(logits: &[f32], gating: GatingFunc) -> Vec<f32> {
    match gating {
        GatingFunc::Softmax | GatingFunc::SoftmaxWeight => {
            // Satu NaN pada logits akan meracuni seluruh softmax (maks ikut NaN)
            // sehingga semua expert berbobot NaN dan token kehilangan FFN.
            // NaN dibersihkan menjadi -inf: peluangnya nol, expert lain tetap utuh.
            let mut s: Vec<f32> = logits
                .iter()
                .map(|v| if v.is_nan() { f32::NEG_INFINITY } else { *v })
                .collect();
            pascal_models::cpu::softmax_inplace(&mut s);
            s
        }
        GatingFunc::Sigmoid => logits.iter().map(|v| sigmoid(*v)).collect(),
        GatingFunc::SqrtSoftplus => logits.iter().map(|v| softplus(*v).sqrt()).collect(),
    }
}

/// Hitung top-k expert untuk satu token.
///
/// `logits` adalah keluaran router (`x · ffn_gate_inp`) sepanjang `n_expert`.
/// `k` dipotong ke `logits.len()` bila lebih besar. Bila `normalize` benar,
/// bobot terpilih dinormalisasi sehingga jumlahnya 1.0 (perilaku
/// `build_moe_ffn(norm_w = true)`).
///
/// Seri nilai diputus secara deterministik: indeks expert lebih kecil menang.
pub fn router_topk(
    logits: &[f32],
    k: usize,
    gating: GatingFunc,
    normalize: bool,
) -> RouterPilihan {
    router_topk_inner(logits, k, gating, normalize, None)
}

/// Seperti `router_topk`, tetapi seleksi top-k memakai
/// `skor_router(logit) + sel_bias[i]` (gaya `exp_probs_b` llama.cpp:
/// `selection_probs = probs + exp_probs_b`), sedangkan bobot expert tetap
/// `skor_router` tak berbias. Untuk gating sigmoid (LFM2MoE/DeepSeek).
pub fn router_topk_exp_probs_b(
    logits: &[f32],
    k: usize,
    gating: GatingFunc,
    normalize: bool,
    sel_bias: &[f32],
) -> RouterPilihan {
    router_topk_inner(logits, k, gating, normalize, Some(sel_bias))
}

fn router_topk_inner(
    logits: &[f32],
    k: usize,
    gating: GatingFunc,
    normalize: bool,
    sel_bias: Option<&[f32]>,
) -> RouterPilihan {
    let n = logits.len();
    if n == 0 || k == 0 {
        return RouterPilihan {
            idx: Vec::new(),
            bobot: Vec::new(),
        };
    }
    let k = k.min(n);
    let skor = skor_router(logits, gating);
    // Skor SELEKSI (boleh berbias); bobot di bawah tetap dari `skor`.
    let sel: Vec<f32> = match sel_bias {
        Some(b) => skor
            .iter()
            .enumerate()
            .map(|(i, v)| v + b.get(i).copied().unwrap_or(0.0))
            .collect(),
        None => skor.clone(),
    };

    // Pemilihan top-k O(n·k) — n kecil (<= 256) sehingga tidak perlu heap.
    let mut idx: Vec<usize> = Vec::with_capacity(k);
    for _ in 0..k {
        let mut best: Option<usize> = None;
        for (i, v) in skor.iter().enumerate() {
            // NaN tidak pernah dipilih; +inf tetap boleh menang.
            // (v di sini adalah skor seleksi `sel`, bukan bobot.)
            let sv = sel[i];
            if idx.contains(&i) || sv.is_nan() {
                continue;
            }
            match best {
                None => best = Some(i),
                Some(b) => {
                    let vb = sel[b];
                    if sv > vb || (sv == vb && i < b) {
                        best = Some(i);
                    }
                }
            }
        }
        let Some(b) = best else { break };
        idx.push(b);
    }

    let mut bobot: Vec<f32> = idx.iter().map(|i| skor[*i]).collect();
    if normalize {
        let jumlah: f32 = bobot.iter().sum();
        if jumlah.is_finite() && jumlah.abs() > f32::EPSILON {
            for w in bobot.iter_mut() {
                *w /= jumlah;
            }
        }
    }

    // Urutkan menurun berdasarkan bobot agar urutan pemrosesan stabil.
    let mut pasangan: Vec<(usize, f32)> = idx.into_iter().zip(bobot).collect();
    pasangan.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    RouterPilihan {
        idx: pasangan.iter().map(|p| p.0).collect(),
        bobot: pasangan.iter().map(|p| p.1).collect(),
    }
}
