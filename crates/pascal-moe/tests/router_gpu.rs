//! Paritas kernel router_topk GPU (softmax/sigmoid, top-k, normalisasi, tie-break).

use pascal_kernels_ffi::Context;
use pascal_moe::config::GatingFunc;
use pascal_moe::router_topk;

fn bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
fn bytes_mut<T>(v: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) }
}

fn uji(logits_flat: &[f32], n_tokens: usize, n_experts: usize, k: usize, sigmoid: bool, normalize: bool) {
    let ctx = Context::new().unwrap();
    let lg_va = ctx.malloc((logits_flat.len() * 4) as u64).unwrap();
    ctx.copy_h2d(lg_va, bytes(logits_flat)).unwrap();
    let idx_va = ctx.malloc((n_tokens * k * 4) as u64).unwrap();
    let w_va = ctx.malloc((n_tokens * k * 4) as u64).unwrap();
    ctx.router_topk_mode(lg_va, idx_va, w_va, n_tokens as i32, n_experts as i32, k as i32,
        if sigmoid { 1 } else { 0 }, normalize, 0).unwrap();
    let mut idx = vec![0i32; n_tokens * k];
    let mut w = vec![0f32; n_tokens * k];
    ctx.copy_d2h(bytes_mut(&mut idx), idx_va).unwrap();
    ctx.copy_d2h(bytes_mut(&mut w), w_va).unwrap();
    let gating = if sigmoid { GatingFunc::Sigmoid } else { GatingFunc::Softmax };
    for t in 0..n_tokens {
        let row = &logits_flat[t * n_experts..(t + 1) * n_experts];
        let r = router_topk(row, k, gating, normalize);
        let got_i: Vec<usize> = idx[t * k..(t + 1) * k].iter().map(|&v| v as usize).collect();
        assert_eq!(got_i, r.idx, "token {t} idx beda");
        for j in 0..k {
            let d = (w[t * k + j] - r.bobot[j]).abs();
            assert!(d < 2e-5, "token {t} w[{j}] beda: gpu={} cpu={} d={d}", w[t * k + j], r.bobot[j]);
        }
    }
}

#[test]
fn router_gpu_softmax_256() {
    let mut st = 0x1234_5678u64;
    let mut x = || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; (st >> 40) as f32 / 4096.0 - 2.0 };
    let n = 256usize;
    let mut lg = vec![0f32; 2 * n];
    for v in lg.iter_mut() { *v = x(); }
    uji(&lg, 2, n, 8, false, true);
}

#[test]
fn router_gpu_sigmoid_256() {
    let mut st = 0xdead_beefu64;
    let mut x = || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; (st >> 40) as f32 / 2048.0 - 4.0 };
    let n = 256usize;
    let mut lg = vec![0f32; n];
    for v in lg.iter_mut() { *v = x(); }
    uji(&lg, 1, n, 8, true, true);
}

#[test]
fn router_gpu_sigmoid_exp_probs_b_256() {
    // Mode 2: seleksi memakai sigmoid(logit)+exp_probs_b, bobot tetap sigmoid
    // murni lalu dinormalisasi. Referensi = router_topk_exp_probs_b (host).
    let ctx = Context::new().unwrap();
    let n = 256usize;
    let k = 8usize;
    let mut st = 0x8765_4321u64;
    let mut rnd = || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; (st >> 40) as f32 / 1024.0 - 2.0 };
    let lg: Vec<f32> = (0..n).map(|_| rnd()).collect();
    let bias: Vec<f32> = (0..n).map(|_| rnd() * 0.15).collect();
    let lg_va = ctx.malloc((lg.len() * 4) as u64).unwrap();
    ctx.copy_h2d(lg_va, bytes(&lg)).unwrap();
    let bias_va = ctx.malloc((bias.len() * 4) as u64).unwrap();
    ctx.copy_h2d(bias_va, bytes(&bias)).unwrap();
    let idx_va = ctx.malloc((k * 4) as u64).unwrap();
    let w_va = ctx.malloc((k * 4) as u64).unwrap();
    ctx.router_topk_mode(lg_va, idx_va, w_va, 1, n as i32, k as i32, 2, true, bias_va).unwrap();
    let mut idx = vec![0i32; k];
    let mut w = vec![0f32; k];
    ctx.copy_d2h(bytes_mut(&mut idx), idx_va).unwrap();
    ctx.copy_d2h(bytes_mut(&mut w), w_va).unwrap();
    let r = pascal_moe::router_topk_exp_probs_b(&lg, k, GatingFunc::Sigmoid, true, &bias);
    let got: Vec<usize> = idx.iter().map(|&v| v as usize).collect();
    assert_eq!(got, r.idx, "idx mode2 beda");
    for j in 0..k {
        let d = (w[j] - r.bobot[j]).abs();
        assert!(d < 2e-5, "w[{j}] beda: gpu={} cpu={} d={d}", w[j], r.bobot[j]);
    }
    // Tanpa bias (nol) mode 2 harus setara sigmoid polos.
    let zbias = vec![0f32; n];
    ctx.copy_h2d(bias_va, bytes(&zbias)).unwrap();
    ctx.router_topk_mode(lg_va, idx_va, w_va, 1, n as i32, k as i32, 2, true, bias_va).unwrap();
    ctx.copy_d2h(bytes_mut(&mut idx), idx_va).unwrap();
    ctx.copy_d2h(bytes_mut(&mut w), w_va).unwrap();
    let r0 = router_topk(&lg, k, GatingFunc::Sigmoid, true);
    let got0: Vec<usize> = idx.iter().map(|&v| v as usize).collect();
    assert_eq!(got0, r0.idx, "mode2 bias nol harus = sigmoid polos");
}

#[test]
fn router_gpu_tie_dan_nan() {
    let n = 64usize;
    let k = 8usize;
    let mut lg = vec![0f32; n];
    for i in 0..n { lg[i] = if i == 3 { f32::NAN } else { (i % 5) as f32 }; }
    uji(&lg, 1, n, k, false, true);
    let all = vec![1.25f32; 32];
    uji(&all, 1, 32, 6, true, false);
}
