//! Paritas kernel hyper-connection GPU (qwen4exp) vs formula CPU acuan
//! (ghost-infer `qwen4.rs::HcMix::mix` + `combine`, MIT/Apache-2.0), dan
//! varian SSM gate_sigmoid=1 (gerbang sigmoid(z), bukan silu(z)).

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
fn upload(ctx: &Context, v: &[f32]) -> u64 {
    let va = ctx.malloc((v.len().max(1) * 4) as u64).unwrap();
    if !v.is_empty() { ctx.copy_h2d(va, bytes(v)).unwrap(); }
    va
}
fn download(ctx: &Context, va: u64, n: usize) -> Vec<f32> {
    let mut v = vec![0f32; n];
    ctx.copy_d2h(bytes_mut(&mut v), va).unwrap();
    v
}
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { let e = x.exp(); e / (1.0 + e) }
}
fn relerr(a: &[f32], b: &[f32]) -> f32 {
    let nrm = b.iter().map(|v| v * v).sum::<f32>().sqrt();
    let mx = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    mx / (nrm + 1e-30)
}
fn matvec(w: &[f32], n_out: usize, k: usize, x: &[f32]) -> Vec<f32> {
    (0..n_out).map(|r| w[r * k..(r + 1) * k].iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}

#[test]
fn hc_mix_dan_combine_parity() {
    const HC: usize = 4;
    const DIM: usize = 32;
    const LR: usize = 8;
    const WIDE: usize = HC * DIM;
    const EPS: f32 = 1e-6;
    let mut st = 0x1234abcd_u64;
    let xhc: Vec<f32> = (0..WIDE).map(|_| randf(&mut st, -2.0, 2.0)).collect();
    let normw: Vec<f32> = (0..WIDE).map(|_| randf(&mut st, 0.5, 1.5)).collect();
    let down: Vec<f32> = (0..(LR + HC) * WIDE).map(|_| randf(&mut st, -0.3, 0.3)).collect();
    let up: Vec<f32> = (0..WIDE * LR).map(|_| randf(&mut st, -0.3, 0.3)).collect();
    let y: Vec<f32> = (0..DIM).map(|_| randf(&mut st, -1.0, 1.0)).collect();

    // ---- referensi CPU (formula ghost qwen4.rs) ----
    let mut xn = vec![0f32; WIDE];
    for s in 0..HC {
        let row = &xhc[s * DIM..(s + 1) * DIM];
        let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / DIM as f32;
        let sc = 1.0 / (ms + EPS).sqrt();
        for d in 0..DIM { xn[s * DIM + d] = row[d] * sc * normw[s * DIM + d]; }
    }
    let li = matvec(&down, LR + HC, WIDE, &xn);
    let lo: Vec<f32> = li[..LR].iter().map(|&v| { let v = v / HC as f32; v * sigmoid(v) }).collect();
    let inj: Vec<f32> = li[LR..].iter().map(|&v| v / HC as f32).collect();
    let gate = matvec(&up, WIDE, LR, &lo);
    let mut mix_ref = vec![0f32; DIM];
    for d in 0..DIM {
        let mut acc = 0f32;
        for s in 0..HC { acc += xn[s * DIM + d] * sigmoid(gate[s * DIM + d]); }
        mix_ref[d] = acc / HC as f32;
    }
    let mut xhc_ref = xhc.clone();
    for s in 0..HC {
        let w = 2.0 * sigmoid(inj[s]);
        for d in 0..DIM { xhc_ref[s * DIM + d] += w * y[d]; }
    }

    // ---- GPU ----
    let ctx = Context::new().unwrap();
    let xhc_va = upload(&ctx, &xhc);
    let nw_va = upload(&ctx, &normw);
    let xn_va = ctx.malloc((WIDE * 4) as u64).unwrap();
    ctx.hc_norm(xhc_va, nw_va, xn_va, 1, HC as i32, DIM as i32, EPS).unwrap();
    assert!(relerr(&download(&ctx, xn_va, WIDE), &xn) < 1e-4, "hc_norm");
    let down_va = upload(&ctx, &down);
    let li_va = ctx.malloc(((LR + HC) * 4) as u64).unwrap();
    ctx.gemv_f32(down_va, xn_va, li_va, (LR + HC) as i32, WIDE as i32, 0).unwrap();
    let lo_va = ctx.malloc((LR * 4) as u64).unwrap();
    let inj_va = ctx.malloc((HC * 4) as u64).unwrap();
    ctx.hc_lo_inj(li_va, lo_va, inj_va, LR as i32, HC as i32).unwrap();
    assert!(relerr(&download(&ctx, lo_va, LR), &lo) < 1e-4, "hc_lo_inj lo");
    assert!(relerr(&download(&ctx, inj_va, HC), &inj) < 1e-4, "hc_lo_inj inj");
    let up_va = upload(&ctx, &up);
    let gate_va = ctx.malloc((WIDE * 4) as u64).unwrap();
    ctx.gemv_f32(up_va, lo_va, gate_va, WIDE as i32, LR as i32, 0).unwrap();
    let out_va = ctx.malloc((DIM * 4) as u64).unwrap();
    ctx.hc_gate_mean(xn_va, gate_va, out_va, HC as i32, DIM as i32).unwrap();
    assert!(relerr(&download(&ctx, out_va, DIM), &mix_ref) < 1e-4, "hc_gate_mean");
    // jalur penuh: combine pada salinan xhc di GPU
    let xhc2_va = upload(&ctx, &xhc);
    let y_va = upload(&ctx, &y);
    ctx.hc_combine(xhc2_va, y_va, inj_va, HC as i32, DIM as i32).unwrap();
    assert!(relerr(&download(&ctx, xhc2_va, WIDE), &xhc_ref) < 1e-4, "hc_combine");
}

#[test]
fn ssm_gate_sigmoid_parity() {
    const NK: usize = 2;
    const NV: usize = 4;
    const S: usize = 16;
    const KK: usize = 4;
    let key_dim = NK * S;
    let inner = NV * S;
    let conv_ch = inner + 2 * key_dim;
    let kprev = KK - 1;
    let eps = 1e-6f32;
    let mut st = 0x5eed_1234u64;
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

    let softplus = |x: f32| if x > 20.0 { x } else if x < -20.0 { x.exp() } else { x.exp().ln_1p() };
    let silu = |x: f32| x * sigmoid(x);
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
            let sq: f32 = qkv[base..base + S].iter().map(|v| v * v).sum();
            let inv = 1.0 / (sq + eps).sqrt();
            for i in 0..S { qkv[base + i] *= inv; }
        }
    }
    let mut rec = rec0.clone();
    let mut out_ref = vec![0f32; inner];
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
            let dot: f32 = srec[j * S..(j + 1) * S].iter().zip(kd).map(|(a, bb)| a * bb).sum();
            delta[j] = (vd[j] - dot) * b;
        }
        for j in 0..S { for i in 0..S { srec[j * S + i] += delta[j] * kd[i]; } }
        let mut tmp = vec![0f32; S];
        for j in 0..S {
            tmp[j] = srec[j * S..(j + 1) * S].iter().zip(qd).map(|(a, bb)| a * bb).sum::<f32>() / (S as f32).sqrt();
        }
        let rms = (tmp.iter().map(|v| v * v).sum::<f32>() / S as f32 + eps).sqrt();
        for i in 0..S {
            out_ref[vh * S + i] = tmp[i] / rms * norm[i] * sigmoid(z[vh * S + i]);
        }
    }

    let ctx = Context::new().unwrap();
    let p = SsmParamsRaw {
        qkv_va: upload(&ctx, &qkv_in), z_gate_va: upload(&ctx, &z),
        beta_va: upload(&ctx, &beta), alpha_va: upload(&ctx, &alpha),
        conv_w_va: upload(&ctx, &conv_w), conv_state_va: upload(&ctx, &conv0),
        a_va: upload(&ctx, &a_vec), dt_bias_va: upload(&ctx, &dt_bias),
        norm_va: upload(&ctx, &norm), rec_state_va: upload(&ctx, &rec0),
        out_va: ctx.malloc((inner * 4) as u64).unwrap(),
        conv_channels: conv_ch as i32, key_dim: key_dim as i32, n_k_heads: NK as i32,
        n_v_heads: NV as i32, state_dim: S as i32, conv_k: KK as i32, eps,
        gate_sigmoid: 1, stream_id: 0,
    };
    ctx.ssm_decode(&p).unwrap();
    let out_gpu = download(&ctx, p.out_va, inner);
    let r = relerr(&out_gpu, &out_ref);
    assert!(r < 2e-4, "ssm gate_sigmoid rel={r:.3e}");
    println!("SSM gate_sigmoid parity rel={r:.3e}");
}

#[test]
fn hc_fused_parity() {
    // hc_norm_q: xn harus sama dgn rmsnorm CPU; blok Q8_1 harus mendekode balik
    // xn dalam toleransi setengah langkah kuantisasi.
    const HC: usize = 4;
    const DIM: usize = 64;
    const LR: usize = 32;
    const EPS: f32 = 1e-6;
    let mut st = 0xfeed1234u64;
    let xhc: Vec<f32> = (0..HC * DIM).map(|_| randf(&mut st, -2.0, 2.0)).collect();
    let normw: Vec<f32> = (0..HC * DIM).map(|_| randf(&mut st, 0.5, 1.5)).collect();
    let ctx = Context::new().unwrap();
    let xhc_va = upload(&ctx, &xhc);
    let nw_va = upload(&ctx, &normw);
    let xn_va = ctx.malloc((HC * DIM * 4) as u64).unwrap();
    let xq_va = ctx.malloc((HC * (DIM / 32) * 40) as u64).unwrap();
    ctx.hc_norm_q(xhc_va, nw_va, xn_va, xq_va, 1, HC as i32, DIM as i32, EPS).unwrap();
    let xn = download(&ctx, xn_va, HC * DIM);
    let mut xn_ref = vec![0f32; HC * DIM];
    for s in 0..HC {
        let row = &xhc[s * DIM..(s + 1) * DIM];
        let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / DIM as f32;
        let sc = 1.0 / (ms + EPS).sqrt();
        for d in 0..DIM {
            xn_ref[s * DIM + d] = row[d] * sc * normw[s * DIM + d];
        }
    }
    assert!(relerr(&xn, &xn_ref) < 1e-4, "hc_norm_q xn");
    // dekode xq dan bandingkan d per blok + nilai diskretisasi
    let mut xq = vec![0u8; HC * (DIM / 32) * 40];
    ctx.copy_d2h(bytes_mut(&mut xq), xq_va).unwrap();
    let mut max_dev = 0f32;
    for s in 0..HC {
        for b in 0..DIM / 32 {
            let off = (s * (DIM / 32) + b) * 40;
            let d = f32::from_le_bytes(xq[off..off + 4].try_into().unwrap());
            let sm = f32::from_le_bytes(xq[off + 4..off + 8].try_into().unwrap());
            let mut sum = 0i32;
            for j in 0..32 {
                let q = xq[off + 8 + j] as i8 as i32;
                sum += q;
                let deq = d * q as f32;
                max_dev = max_dev.max((deq - xn_ref[s * DIM + b * 32 + j]).abs());
            }
            assert!((sm - d * sum as f32).abs() < 1e-3, "sums block");
            let _ = d;
        }
    }
    assert!(max_dev < 0.05, "hc_norm_q quantize max_dev={max_dev}");

    // hc_lo_inj_q: lo f32 = silu(li/hc), inj = li[lr..]/hc
    let li: Vec<f32> = (0..LR + HC).map(|_| randf(&mut st, -3.0, 3.0)).collect();
    let li_va = upload(&ctx, &li);
    let lo_va = ctx.malloc((LR * 4) as u64).unwrap();
    let inj_va = ctx.malloc((HC * 4) as u64).unwrap();
    let lxq_va = ctx.malloc(((LR / 32) * 40) as u64).unwrap();
    ctx.hc_lo_inj_q(li_va, lo_va, lxq_va, inj_va, LR as i32, HC as i32, 1).unwrap();
    let lo = download(&ctx, lo_va, LR);
    let lo_ref: Vec<f32> = li[..LR].iter().map(|&v| { let v = v / HC as f32; v * sigmoid(v) }).collect();
    assert!(relerr(&lo, &lo_ref) < 1e-4, "hc_lo_inj_q lo");
    let inj = download(&ctx, inj_va, HC);
    let inj_ref: Vec<f32> = li[LR..].iter().map(|&v| v / HC as f32).collect();
    assert!(relerr(&inj, &inj_ref) < 1e-5, "hc_lo_inj_q inj");
}
