//! Uji paritas GPU untuk rangkaian shared expert (T4.1).
//!
//! Rangkaian yang diuji (persis seperti `gpu_decode::decode_step`):
//!   x (f32) -> quantize_act_q8_1 -> [linear gate | linear up] -> silu_mul
//!   -> quantize_act_q8_1 -> linear down -> moe_combine (bobot shexp = sigmoid dot)
//!
//! Referensi CPU memakai input hasil dekuantisasi buffer GPU yang sama, sehingga
//! yang dibandingkan adalah KOMPOSISI kernel, bukan noise kuantisasi.

use pascal_gguf::GgmlType;
use pascal_kernels_ffi::Context;
use pascal_quant::dequant_to_f32;

const H: usize = 256;
const NS: usize = 256; // kernel dp4a butuh k_dim % 256 == 0
const NROWS: usize = 3; // 2 baris "routed" (isi acak) + 1 baris shexp

// ---------- konversi half ----------

fn f32_to_f16(x: f32) -> [u8; 2] {
    let b = x.to_bits();
    let sign = (b >> 16) & 0x8000;
    let mut val = (b & 0x7FFF_FFFF) as i32;
    if val >= 0x7F80_0000 {
        // inf/nan -> nan
        return ((sign | 0x7E00) as u16).to_le_bytes();
    }
    if val >= 0x4780_0000 {
        return ((sign | 0x7C00) as u16).to_le_bytes(); // overflow -> inf
    }
    if val < 0x3880_0000 {
        // subnormal kecil -> nol
        return (sign as u16).to_le_bytes();
    }
    val -= 0x3800_0000;
    val >>= 13;
    let out = (sign | val as u32) as u16;
    out.to_le_bytes()
}

fn f16_to_f32(lo: u8, hi: u8) -> f32 {
    let h = u16::from_le_bytes([lo, hi]);
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = (h >> 10) & 0x1F;
    let man = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // subnormal
            let mut e = 0u32;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e += 1;
            }
            let exp2 = 127 - 15 - e + 1;
            sign | (exp2 << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (man << 13)
    } else {
        sign | ((exp as u32 + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

// ---------- kuantisasi uji ----------

/// f32 -> Q8_0 (blok 32: f16 scale + 32 i8).
fn quant_q8_0(x: &[f32]) -> Vec<u8> {
    let nblocks = x.len() / 32;
    assert_eq!(nblocks * 32, x.len());
    let mut out = Vec::with_capacity(nblocks * 34);
    for b in 0..nblocks {
        let blk = &x[b * 32..b * 32 + 32];
        let amax = blk.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let scale = amax / 127.0;
        out.extend_from_slice(&f32_to_f16(scale));
        if scale == 0.0 {
            out.extend(std::iter::repeat(0u8).take(32));
        } else {
            for &v in blk {
                let q = (v / scale).round().clamp(-128.0, 127.0) as i8;
                out.push(q as u8);
            }
        }
    }
    out
}

fn deq_q8_0(bytes: &[u8]) -> Vec<f32> {
    let n = bytes.len() / 34 * 32;
    let mut out = vec![0f32; n];
    dequant_to_f32(GgmlType::Q8_0, bytes, n, &mut out).expect("dequant q8_0");
    out
}

/// Dekuantisasi Q8_1 format internal engine (blok 40B: f32 d, f32 s, 32 i8).
fn deq_q8_1(bytes: &[u8]) -> Vec<f32> {
    let nblocks = bytes.len() / 40;
    let mut out = Vec::with_capacity(nblocks * 32);
    for b in 0..nblocks {
        let o = b * 40;
        let d = f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        for j in 0..32 {
            out.push(bytes[o + 8 + j] as i8 as f32 * d);
        }
    }
    out
}

fn lcg(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
    (((*state >> 33) as u32 as f64) / ((u32::MAX >> 1) as f64) - 1.0) as f32
}

fn upload_bytes(ctx: &Context, v: &[u8]) -> u64 {
    let va = ctx.malloc(v.len() as u64).expect("malloc");
    ctx.copy_h2d(va, v).expect("h2d");
    va
}

fn upload_f32(ctx: &Context, v: &[f32]) -> u64 {
    let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
    let va = ctx.malloc(bytes.len() as u64).expect("malloc");
    ctx.copy_h2d(va, &bytes).expect("h2d");
    va
}

fn d2h_f32(ctx: &Context, va: u64, n: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; n * 4];
    ctx.copy_d2h(&mut bytes, va).expect("d2h");
    bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn matmul(w: &[f32], n_out: usize, k: usize, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0f32; n_out];
    for r in 0..n_out {
        let mut acc = 0f32;
        for j in 0..k {
            acc += w[r * k + j] * x[j];
        }
        y[r] = acc;
    }
    y
}

#[test]
fn shexp_gpu_parity() {
    let ctx = match Context::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("LOMPAT: tanpa GPU: {e}");
            return;
        }
    };

    // --- data acak ---
    let mut rng: u64 = 0xDEADBEEF_CAFE_F00D;
    let x: Vec<f32> = (0..H).map(|_| lcg(&mut rng) * 1.5).collect();
    let x_va = upload_f32(&ctx, &x);

    // bobot shexp Q8_0: gate/up [H,NS], down [NS,H]
    let sg: Vec<f32> = (0..H * NS).map(|_| lcg(&mut rng) * 0.3).collect();
    let su: Vec<f32> = (0..H * NS).map(|_| lcg(&mut rng) * 0.3).collect();
    let sd: Vec<f32> = (0..NS * H).map(|_| lcg(&mut rng) * 0.3).collect();
    let gate_inp: Vec<f32> = (0..H).map(|_| lcg(&mut rng) * 0.5).collect();
    let sg_va = upload_bytes(&ctx, &quant_q8_0(&sg));
    let su_va = upload_bytes(&ctx, &quant_q8_0(&su));
    let sd_va = upload_bytes(&ctx, &quant_q8_0(&sd));

    // buffer GPU
    let xq_va = ctx.malloc((H / 32 * 40) as u64).unwrap();
    let g_out = ctx.malloc((NS * 4) as u64).unwrap();
    let u_out = ctx.malloc((NS * 4) as u64).unwrap();
    let gated = ctx.malloc((NS * 4) as u64).unwrap();
    let gated_q8 = ctx.malloc((NS / 32 * 40) as u64).unwrap();
    let down_partial = ctx.malloc((NROWS * H * 4) as u64).unwrap();
    let ffn_out = ctx.malloc((H * 4) as u64).unwrap();
    let router_w = ctx.malloc(((NROWS) * 4) as u64).unwrap();

    // --- rangkaian shexp di GPU ---
    ctx.quantize_act_q8_1(x_va, xq_va, 1, H as i32).unwrap();
    ctx.linear_quant_q8_1(sg_va, xq_va, g_out, 8, 1, 1, NS as i32, H as i32, false, false, 0).unwrap();
    ctx.linear_quant_q8_1(su_va, xq_va, u_out, 8, 1, 1, NS as i32, H as i32, false, false, 0).unwrap();
    ctx.silu_mul(g_out, u_out, gated, NS as i32).unwrap();
    ctx.quantize_act_q8_1(gated, gated_q8, 1, NS as i32).unwrap();
    // shexp down -> baris ke-2 (persis posisi shexp di gpu_decode)
    ctx.linear_quant_q8_1(sd_va, gated_q8, down_partial + (2 * H * 4) as u64, 8, 1, 1, H as i32, NS as i32, false, false, 0).unwrap();

    // baris 0,1 "routed" diisi acak; bobot router acak
    let p0: Vec<f32> = (0..H).map(|_| lcg(&mut rng) * 2.0).collect();
    let p1: Vec<f32> = (0..H).map(|_| lcg(&mut rng) * 2.0).collect();
    let w0 = lcg(&mut rng) * 0.8;
    let w1 = lcg(&mut rng) * 0.8;
    ctx.copy_h2d(down_partial, &p0.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    ctx.copy_h2d(down_partial + (H * 4) as u64, &p1.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let dot: f32 = x.iter().zip(&gate_inp).map(|(a, b)| a * b).sum();
    let w_sx = (1.0 / (1.0 + (-dot as f64).exp())) as f32;
    ctx.copy_h2d(router_w, &[w0, w1, w_sx].iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>()).unwrap();

    ctx.moe_combine(ffn_out, down_partial, router_w, 3, H as i32, 1.0).unwrap();

    // --- debug norm ---
    // --- referensi CPU dari buffer GPU yang sama ---
    let mut xq_bytes = vec![0u8; H / 32 * 40];
    ctx.copy_d2h(&mut xq_bytes, xq_va).unwrap();
    let x_q = deq_q8_1(&xq_bytes);
    let mut gq_bytes = vec![0u8; NS / 32 * 40];
    ctx.copy_d2h(&mut gq_bytes, gated_q8).unwrap();
    let g_sx = deq_q8_1(&gq_bytes);

    let w_sd = deq_q8_0(&quant_q8_0(&sd)); // identik dengan yang diupload
    let out_sx_ref = matmul(&w_sd, H, NS, &g_sx);
    let ffn_ref: Vec<f32> = (0..H)
        .map(|j| w0 * p0[j] + w1 * p1[j] + w_sx * out_sx_ref[j])
        .collect();

    // --- bandingkan ---
    let out_sx_gpu = d2h_f32(&ctx, down_partial + (2 * H * 4) as u64, H);
    let ffn_gpu = d2h_f32(&ctx, ffn_out, H);

    let cmp = |a: &[f32], b: &[f32], tag: &str| {
        let mut dot = 0f64;
        let mut na = 0f64;
        let mut nb = 0f64;
        let mut mx = 0f64;
        for i in 0..a.len() {
            dot += a[i] as f64 * b[i] as f64;
            na += a[i] as f64 * a[i] as f64;
            nb += b[i] as f64 * b[i] as f64;
            mx = mx.max((a[i] as f64 - b[i] as f64).abs());
        }
        let cos = dot / (na.sqrt() * nb.sqrt() + 1e-30);
        println!("{tag}: cos={cos:.8} max_abs={mx:.3e}");
        assert!(cos > 0.99999, "{tag}: cos {cos}");
        let scale = na.sqrt().max(1e-9);
        assert!(mx <= 1e-3 * scale, "{tag}: max_abs {mx} > 1e-3*|ref|");
    };
    cmp(&out_sx_gpu, &out_sx_ref, "shexp_down");
    cmp(&ffn_gpu, &ffn_ref, "moe_combine+shexp");
}
