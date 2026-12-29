//! Paritas kernel GPU baru untuk model hibrida/ber-gate:
//! SSM decode (DeltaNet), qgate split, sigmoid-mul, dan gemv f32.

use pascal_kernels_ffi::{Context, SsmParamsRaw};

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}
fn randf(st: &mut u64, lo: f32, hi: f32) -> f32 {
    let u = (xorshift64(st) >> 11) as f32 / ((1u64 << 53) as f32);
    lo + (hi - lo) * u
}
fn bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
fn bytes_mut<T>(v: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) }
}
fn upload_f32(ctx: &Context, v: &[f32]) -> u64 {
    let va = ctx.malloc((v.len().max(1) * 4) as u64).unwrap();
    if !v.is_empty() { ctx.copy_h2d(va, bytes(v)).unwrap(); }
    va
}
fn download_f32(ctx: &Context, va: u64, n: usize) -> Vec<f32> {
    let mut v = vec![0f32; n];
    ctx.copy_d2h(bytes_mut(&mut v), va).unwrap();
    v
}
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { let e = x.exp(); e / (1.0 + e) }
}
fn silu(x: f32) -> f32 { x * sigmoid(x) }
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else if x < -20.0 { x.exp() } else { x.exp().ln_1p() }
}

#[test]
fn ssm_decode_parity() {
    const NK: usize = 2;
    const NV: usize = 4;
    const S: usize = 16;
    const KK: usize = 4;
    let key_dim = NK * S;
    let inner = NV * S;
    let conv_ch = inner + 2 * key_dim;
    let kprev = KK - 1;
    let eps = 1e-6f32;
    let mut st = 0x1234_5678_9abc_def0u64;
    let qkv_in: Vec<f32> = (0..conv_ch).map(|_| randf(&mut st, -1.0, 1.0)).collect();
    let z: Vec<f32> = (0..inner).map(|_| randf(&mut st, -2.0, 2.0)).collect();
    let beta: Vec<f32> = (0..NV).map(|_| randf(&mut st, -1.5, 1.5)).collect();
    let alpha: Vec<f32> = (0..NV).map(|_| randf(&mut st, -1.5, 1.5)).collect();
    let conv_w: Vec<f32> = (0..conv_ch * KK).map(|_| randf(&mut st, -0.5, 0.5)).collect();
    let a_vec: Vec<f32> = (0..NV).map(|_| randf(&mut st, -1.0, -0.1)).collect();
    let dt_bias: Vec<f32> = (0..NV).map(|_| randf(&mut st, -0.5, 0.5)).collect();
    let norm: Vec<f32> = (0..S).map(|_| randf(&mut st, 0.5, 1.5)).collect();
    let rec0: Vec<f32> = (0..NV * S * S).map(|_| randf(&mut st, -0.4, 0.4)).collect();
    let conv0: Vec<f32> = (0..conv_ch * kprev).map(|_| randf(&mut st, -0.3, 0.3)).collect();

    // ---- referensi CPU (mengikuti layer.rs::blok_recurrent) ----
    let mut qkv = qkv_in.clone();
    let mut cstate = conv0.clone();
    for c in 0..conv_ch {
        let off = c * kprev;
        let mut acc = 0f32;
        for i in 0..kprev { acc += cstate[off + i] * conv_w[c * KK + i]; }
        acc += qkv[c] * conv_w[c * KK + KK - 1];
        for i in 0..kprev - 1 { cstate[off + i] = cstate[off + i + 1]; }
        cstate[off + kprev - 1] = qkv[c];
        qkv[c] = silu(acc);
    }
    for h in 0..NK {
        for base in [h * S, key_dim + h * S] {
            let mut sq = 0f32;
            for i in 0..S { sq += qkv[base + i] * qkv[base + i]; }
            let inv = 1.0 / (sq + eps).sqrt();
            for i in 0..S { qkv[base + i] *= inv; }
        }
    }
    let mut rec = rec0.clone();
    let mut out_ref = vec![0f32; inner];
    let mut tmp = vec![0f32; S];
    for vh in 0..NV {
        let kh = vh % NK;
        let qd = &qkv[kh * S..(kh + 1) * S];
        let kd = &qkv[key_dim + kh * S..key_dim + (kh + 1) * S];
        let vd = &qkv[2 * key_dim + vh * S..2 * key_dim + (vh + 1) * S];
        let decay = (softplus(alpha[vh] + dt_bias[vh]) * a_vec[vh]).exp();
        let b = sigmoid(beta[vh]);
        let st_off = vh * S * S;
        let srec = &mut rec[st_off..st_off + S * S];
        for x in srec.iter_mut() { *x *= decay; }
        let mut delta = vec![0f32; S];
        for j in 0..S {
            let row = &srec[j * S..(j + 1) * S];
            let dot: f32 = row.iter().zip(kd).map(|(a, b)| a * b).sum();
            delta[j] = (vd[j] - dot) * b;
        }
        for j in 0..S {
            for i in 0..S { srec[j * S + i] += delta[j] * kd[i]; }
        }
        for j in 0..S {
            let row = &srec[j * S..(j + 1) * S];
            tmp[j] = row.iter().zip(qd).map(|(a, b)| a * b).sum::<f32>() / (S as f32).sqrt();
        }
        let rms = (tmp.iter().map(|v| v * v).sum::<f32>() / S as f32 + eps).sqrt();
        for i in 0..S {
            out_ref[vh * S + i] = tmp[i] / rms * norm[i] * silu(z[vh * S + i]);
        }
    }

    // ---- GPU ----
    let ctx = Context::new().unwrap();
    let qkv_va = upload_f32(&ctx, &qkv_in);
    let z_va = upload_f32(&ctx, &z);
    let beta_va = upload_f32(&ctx, &beta);
    let alpha_va = upload_f32(&ctx, &alpha);
    let conv_w_va = upload_f32(&ctx, &conv_w);
    let conv_state_va = upload_f32(&ctx, &conv0);
    let a_va = upload_f32(&ctx, &a_vec);
    let dt_va = upload_f32(&ctx, &dt_bias);
    let norm_va = upload_f32(&ctx, &norm);
    let rec_va = upload_f32(&ctx, &rec0);
    let out_va = ctx.malloc((inner * 4) as u64).unwrap();
    let p = SsmParamsRaw {
        qkv_va, z_gate_va: z_va, beta_va, alpha_va, conv_w_va, conv_state_va,
        a_va, dt_bias_va: dt_va, norm_va, rec_state_va: rec_va, out_va,
        conv_channels: conv_ch as i32, key_dim: key_dim as i32, n_k_heads: NK as i32,
        n_v_heads: NV as i32, state_dim: S as i32, conv_k: KK as i32, eps, gate_sigmoid: 0, stream_id: 0,
    };
    ctx.ssm_decode(&p).unwrap();
    let out_gpu = download_f32(&ctx, out_va, inner);
    let rec_gpu = download_f32(&ctx, rec_va, NV * S * S);
    let conv_gpu = download_f32(&ctx, conv_state_va, conv_ch * kprev);

    fn rel(a: &[f32], b: &[f32]) -> f32 {
        let nrm = b.iter().map(|v| v * v).sum::<f32>().sqrt();
        let max = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        max / (nrm + 1e-30)
    }
    let r_out = rel(&out_gpu, &out_ref);
    let r_rec = rel(&rec_gpu, &rec);
    let r_conv = rel(&conv_gpu, &cstate);
    assert!(r_out < 2e-4, "out rel={r_out:.3e}");
    assert!(r_rec < 2e-4, "rec rel={r_rec:.3e}");
    assert!(r_conv < 2e-4, "conv rel={r_conv:.3e}");
    println!("SSM parity: out={r_out:.3e} rec={r_rec:.3e} conv={r_conv:.3e}");
}

#[test]
fn qgate_split_dan_sigmoid_mul_parity() {
    let n_heads = 16usize;
    let hd = 32usize;
    let mut st = 0xdeaf_beefu64;
    let src: Vec<f32> = (0..n_heads * 2 * hd).map(|_| randf(&mut st, -2.0, 2.0)).collect();
    let ctx = Context::new().unwrap();
    let src_va = upload_f32(&ctx, &src);
    let q_va = ctx.malloc((n_heads * hd * 4) as u64).unwrap();
    let g_va = ctx.malloc((n_heads * hd * 4) as u64).unwrap();
    ctx.qgate_split(src_va, q_va, g_va, n_heads as i32, hd as i32).unwrap();
    let q = download_f32(&ctx, q_va, n_heads * hd);
    let gate = download_f32(&ctx, g_va, n_heads * hd);
    for h in 0..n_heads {
        for d in 0..hd {
            assert_eq!(q[h * hd + d], src[(h * 2) * hd + d]);
            assert_eq!(gate[h * hd + d], src[(h * 2) * hd + hd + d]);
        }
    }
    // a *= sigmoid(g)
    let a0: Vec<f32> = (0..n_heads * hd).map(|_| randf(&mut st, -1.5, 1.5)).collect();
    let a_va = upload_f32(&ctx, &a0);
    ctx.sigmoid_mul_inplace(a_va, g_va, (n_heads * hd) as i32).unwrap();
    let got = download_f32(&ctx, a_va, n_heads * hd);
    let mut max_err = 0f32;
    for i in 0..a0.len() {
        max_err = max_err.max((got[i] - a0[i] * sigmoid(gate[i])).abs());
    }
    assert!(max_err < 1e-5, "sigmoid_mul max_err={max_err:.3e}");
}

#[test]
fn gemv_f32_parity() {
    let mut st = 0x0bad_f00du64;
    let ctx = Context::new().unwrap();
    for (n_out, k) in [(17usize, 65usize), (32, 128), (5, 8)] {
        let w: Vec<f32> = (0..n_out * k).map(|_| randf(&mut st, -1.0, 1.0)).collect();
        let x: Vec<f32> = (0..k).map(|_| randf(&mut st, -1.0, 1.0)).collect();
        let w_va = upload_f32(&ctx, &w);
        let x_va = upload_f32(&ctx, &x);
        let y_va = ctx.malloc((n_out * 4) as u64).unwrap();
        ctx.gemv_f32(w_va, x_va, y_va, n_out as i32, k as i32, 0).unwrap();
        let y = download_f32(&ctx, y_va, n_out);
        let want: Vec<f32> = (0..n_out)
            .map(|r| w[r * k..(r + 1) * k].iter().zip(&x).map(|(a, b)| a * b).sum())
            .collect();
        let max_err = y.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let nrm = want.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(max_err / (nrm + 1e-30) < 1e-4, "gemv {n_out}x{k} rel={}", max_err / nrm);
    }
}
