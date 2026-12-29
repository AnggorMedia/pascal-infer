//! Unit test router top-k: deterministik, tanpa berkas model.

use pascal_moe::{router_topk, router_topk_exp_probs_b};
use pascal_moe::GatingFunc;

#[test]
fn memilih_expert_terbesar_secara_urut_bobot() {
    let logits = [0.1f32, 3.0, -1.0, 2.0, 2.5];
    let p = router_topk(&logits, 3, GatingFunc::Softmax, false);
    assert_eq!(p.idx, vec![1, 4, 3], "urut bobot menurun harus 1,4,3");
    assert_eq!(p.bobot.len(), 3);
    assert!(p.bobot.windows(2).all(|w| w[0] >= w[1]));
}

#[test]
fn bobot_topk_dinormalisasi_ke_satu() {
    let logits = [0.5f32, 1.5, -2.0, 0.9];
    let p = router_topk(&logits, 2, GatingFunc::Softmax, true);
    let jumlah: f32 = p.bobot.iter().sum();
    assert!((jumlah - 1.0).abs() < 1e-6, "jumlah bobot = {jumlah}");
}

#[test]
fn tanpa_normalisasi_bobot_sama_dengan_peluang_penuh() {
    // Softmax atas seluruh expert, bukan atas top-k.
    let logits = [0.0f32; 4];
    let p = router_topk(&logits, 2, GatingFunc::Softmax, false);
    for b in &p.bobot {
        assert!((b - 0.25).abs() < 1e-6, "bobot = {b}");
    }
}

#[test]
fn k_lebih_besar_dari_jumlah_expert_dipotong() {
    let logits = [1.0f32, 2.0, 3.0];
    let p = router_topk(&logits, 8, GatingFunc::Softmax, true);
    assert_eq!(p.idx.len(), 3);
    assert_eq!(p.idx, vec![2, 1, 0]);
}

#[test]
fn sigmoid_tidak_menormalkan_seluruh_expert() {
    let logits = [0.0f32, 0.0, 0.0, 0.0];
    let p = router_topk(&logits, 2, GatingFunc::Sigmoid, false);
    for b in &p.bobot {
        assert!((b - 0.5).abs() < 1e-6, "sigmoid(0) = {b}");
    }
    let q = router_topk(&logits, 2, GatingFunc::Sigmoid, true);
    let jumlah: f32 = q.bobot.iter().sum();
    assert!((jumlah - 1.0).abs() < 1e-6);
}

#[test]
fn sigmoid_exp_probs_b_bias_hanya_untuk_seleksi() {
    // Semua logit 0 => probs sigmoid 0.5 semua. Bias seleksi mendorong
    // expert 2 ke urutan pertama, tetapi bobot tetap 0.5 tak berbias
    // (dinormalisasi berjumlah 1).
    let logits = [0.0f32, 0.0, 0.0, 0.0];
    let bias = [-10.0f32, 0.0, 0.4, -10.0];
    let p = router_topk_exp_probs_b(&logits, 2, GatingFunc::Sigmoid, true, &bias);
    assert_eq!(p.idx, vec![2, 1], "seleksi harus memakai bias: {:?}", p.idx);
    for b in &p.bobot {
        assert!((b - 0.5).abs() < 1e-6, "bobot tak berbias ternormalisasi: {b}");
    }
    // Tanpa bias, urutan polos adalah indeks kecil (seri).
    let q = router_topk(&logits, 2, GatingFunc::Sigmoid, false);
    assert_eq!(q.idx, vec![0, 1]);
    // Bias nol: identik dengan sigmoid polos termasuk bobotnya.
    let z = router_topk_exp_probs_b(&logits, 2, GatingFunc::Sigmoid, false, &[0.0; 4]);
    assert_eq!(z.idx, q.idx);
    assert_eq!(z.bobot, q.bobot);
}

#[test]
fn nan_dilewati_dan_seri_dimenangkan_indeks_kecil() {
    let logits = [f32::NAN, 1.0, 1.0, f32::NEG_INFINITY];
    let p = router_topk(&logits, 2, GatingFunc::Softmax, false);
    assert_eq!(p.idx, vec![1, 2], "NaN dan -inf tidak boleh terpilih");
}

#[test]
fn hasil_deterministik_untuk_masukan_sama() {
    let logits: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.37).sin()).collect();
    let a = router_topk(&logits, 4, GatingFunc::Softmax, true);
    let b = router_topk(&logits, 4, GatingFunc::Softmax, true);
    assert_eq!(a.idx, b.idx);
    assert_eq!(a.bobot, b.bobot);
}

#[test]
fn gating_dibaca_dari_kode_metadata() {
    assert_eq!(GatingFunc::from_kode(Some(1)), GatingFunc::Softmax);
    assert_eq!(GatingFunc::from_kode(Some(2)), GatingFunc::Sigmoid);
    assert_eq!(GatingFunc::from_kode(Some(3)), GatingFunc::SoftmaxWeight);
    assert_eq!(GatingFunc::from_kode(Some(4)), GatingFunc::SqrtSoftplus);
    assert_eq!(GatingFunc::from_kode(None), GatingFunc::Softmax);
}
