//! Uji asap jalur Rust -> C ABI: konteks, transfer, rmsnorm, sampler, argmax.
//! Dijalankan di CT 102 (butuh GPU): `cargo test -p pascal-kernels-ffi -- --nocapture`.

use pascal_kernels_ffi::{Context, SampleParamsRaw};

#[test]
fn caps_sm61_dan_vmm() {
    let ctx = Context::new().expect("konteks CUDA gagal dibuat");
    let caps = ctx.caps();
    println!("caps: {:?} versi {}", caps, Context::version());
    assert!(caps.is_sm61(), "bukan sm_61: {:?}", caps);
    assert_eq!(caps.vmm_supported, 1, "VMM harus tersedia di driver 580");
    assert_eq!(
        caps.granularity_bytes,
        2 * 1024 * 1024,
        "granule VMM harus 2 MiB"
    );
}

#[test]
fn rmsnorm_lewat_ffi() {
    let ctx = Context::new().unwrap();
    let dim = 4usize;
    let x: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    let w: Vec<f32> = vec![1.0; dim];
    let eps = 1e-6f32;

    let d_x = ctx.malloc((dim * 4) as u64).unwrap();
    let d_w = ctx.malloc((dim * 4) as u64).unwrap();
    let d_y = ctx.malloc((dim * 4) as u64).unwrap();
    ctx.copy_h2d(d_x, bytemuck_f32(&x)).unwrap();
    ctx.copy_h2d(d_w, bytemuck_f32(&w)).unwrap();
    ctx.rmsnorm(d_x, d_w, d_y, 1, dim as i32, eps).unwrap();
    ctx.device_sync().unwrap();

    let mut out = vec![0f32; dim];
    ctx.copy_d2h(bytemuck_f32_mut(&mut out), d_y).unwrap();

    let ms: f32 = x.iter().map(|v| v * v).sum::<f32>() / dim as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    for i in 0..dim {
        let want = x[i] * inv * w[i];
        assert!(
            (out[i] - want).abs() <= 1e-5 * want.abs().max(1.0),
            "i={i} got {} want {want}",
            out[i]
        );
    }
    ctx.free(d_x).unwrap();
    ctx.free(d_w).unwrap();
    ctx.free(d_y).unwrap();
}

#[test]
fn sampler_dan_argmax_konsisten() {
    let ctx = Context::new().unwrap();
    let vocab = 8usize;
    let mut logits = vec![0.5f32; vocab];
    logits[3] = 9.0; // puncak tunggal

    let d_lg = ctx.malloc((vocab * 4) as u64).unwrap();
    let d_tok = ctx.malloc(4).unwrap();
    ctx.copy_h2d(d_lg, bytemuck_f32(&logits)).unwrap();

    let greedy = SampleParamsRaw {
        temperature: 0.0,
        ..Default::default()
    };
    assert_eq!(
        ctx.sample(d_lg, &greedy, vocab as i32).unwrap(),
        3,
        "greedy harus memilih token 3"
    );

    ctx.argmax(d_lg, d_tok, vocab as i32).unwrap();
    ctx.device_sync().unwrap();
    let mut tok = [0i32; 1];
    ctx.copy_d2h(bytemuck_f32_mut(&mut tok), d_tok).unwrap();
    assert_eq!(tok[0], 3, "argmax device harus token 3");

    // seed yang sama, langkah yang sama -> token yang sama; langkah berbeda harus sah
    let p = SampleParamsRaw {
        temperature: 1.0,
        top_k: 8,
        top_p: 0.9,
        min_p: 0.0,
        seed: 7,
        step: 1,
    };
    let a = ctx.sample(d_lg, &p, vocab as i32).unwrap();
    let b = ctx.sample(d_lg, &p, vocab as i32).unwrap();
    assert_eq!(
        a, b,
        "sampling harus deterministik untuk (seed, step) yang sama"
    );
    assert!((0..vocab as i32).contains(&a));
    ctx.free(d_lg).unwrap();
    ctx.free(d_tok).unwrap();
}

// Helper kecil tanpa menambah dependensi `bytemuck`.
fn bytemuck_f32<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
fn bytemuck_f32_mut<T>(v: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) }
}
