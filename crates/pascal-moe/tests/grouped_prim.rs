//! Diag sementara: primitif grouped-FFN (gather + matvec m>1 + scatter + combine_b)
//! vs komputasi sekuensial per-slot dengan kernel yang sama.

use pascal_kernels_ffi::Context;

fn xs(st: &mut u64) -> u64 {
    let mut x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    x
}
fn rf(st: &mut u64) -> f32 {
    ((xs(st) % 2001) as f32 - 1000.0) / 1000.0
}
fn bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
fn bytes_mut<T>(v: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) }
}
fn upload(ctx: &Context, v: &[u8]) -> u64 {
    let va = ctx.malloc(v.len().max(1) as u64).unwrap();
    ctx.copy_h2d(va, v).unwrap();
    va
}
fn upload_f(ctx: &Context, v: &[f32]) -> u64 {
    upload(ctx, bytes(v))
}
fn download_f(ctx: &Context, va: u64, n: usize) -> Vec<f32> {
    let mut v = vec![0f32; n];
    ctx.copy_d2h(bytes_mut(&mut v), va).unwrap();
    v
}
// Bobot Q8_0 acak: per blok 32: d=0.01 f16 (0x2400?) pakai bytes d dari f16 0.01 = 0x211F LE
fn buat_q8_0(n_out: usize, k: usize, st: &mut u64) -> Vec<u8> {
    let nb = k / 32;
    let mut w = vec![0u8; n_out * nb * 34];
    for blk in w.chunks_exact_mut(34) {
        blk[0] = 0x1F;
        blk[1] = 0x21;
        for x in blk[2..].iter_mut() {
            *x = (xs(st) % 255) as u8;
        }
    }
    w
}

#[test]
fn grouped_primitives() {
    const H: usize = 256;
    const NF: usize = 256;
    let ctx = Context::new().unwrap();
    let mut st = 0xabcd1234u64;
    // dua slot, aktivasi f32
    let x0: Vec<f32> = (0..H).map(|_| rf(&mut st)).collect();
    let x1: Vec<f32> = (0..H).map(|_| rf(&mut st)).collect();
    let mut bx = Vec::new();
    bx.extend_from_slice(&x0);
    bx.extend_from_slice(&x1);
    let bx_va = upload_f(&ctx, &bx);
    let q8_row = (H / 32) * 40;
    let bxq_va = ctx.malloc((2 * q8_row) as u64).unwrap();
    ctx.quantize_act_q8_1(bx_va, bxq_va, 2, H as i32).unwrap();

    // expert E1 (dipakai kedua slot), E2 (hanya slot0)
    let e1g = upload(&ctx, &buat_q8_0(NF, H, &mut st));
    let e1u = upload(&ctx, &buat_q8_0(NF, H, &mut st));
    let e1d = upload(&ctx, &buat_q8_0(H, NF, &mut st));
    let e2g = upload(&ctx, &buat_q8_0(NF, H, &mut st));
    let e2u = upload(&ctx, &buat_q8_0(NF, H, &mut st));
    let e2d = upload(&ctx, &buat_q8_0(H, NF, &mut st));

    // ---- jalur grouped (tiruan ffn_grouped) ----
    // pairs terurut expert: (slot0,E1),(slot1,E1),(slot0,E2)
    let gact = ctx.malloc((3 * q8_row) as u64).unwrap();
    let gout = ctx.malloc((3 * NF * 4) as u64).unwrap();
    let gup = ctx.malloc((3 * NF * 4) as u64).unwrap();
    let ggated = ctx.malloc((3 * NF * 4) as u64).unwrap();
    let ggq8 = ctx.malloc((3 * (NF / 32) * 40) as u64).unwrap();
    let gdown = ctx.malloc((3 * H * 4) as u64).unwrap();
    let gdown_b = ctx.malloc((2 * 3 * H * 4) as u64).unwrap();
    let gw_va = ctx.malloc((2 * 3 * 4) as u64).unwrap();
    let gi_src = ctx.malloc((3 * 4) as u64).unwrap();
    let gi_dst = ctx.malloc((3 * 4) as u64).unwrap();
    ctx.memset_d8(gdown_b, 0, (2 * 3 * H * 4) as u64).unwrap();

    let src_idx: Vec<i32> = vec![0, 1, 0];
    let dst_idx: Vec<i32> = vec![0, 1, 2];
    ctx.copy_h2d(gi_src, bytes(&src_idx)).unwrap();
    ctx.copy_h2d(gi_dst, bytes(&dst_idx)).unwrap();
    ctx.rows_copy(bxq_va, q8_row as i32, gact, q8_row as i32, gi_src, gi_dst, 3, q8_row as i32).unwrap();
    // E1: m=2
    ctx.linear_quant_q8_1(e1g, gact, gout, 8, 1, 2, NF as i32, H as i32, false, false, 0).unwrap();
    ctx.linear_quant_q8_1(e1u, gact, gup, 8, 1, 2, NF as i32, H as i32, false, false, 0).unwrap();
    // E2: m=1, baris ke-2 gact
    ctx.linear_quant_q8_1(e2g, gact + (2 * q8_row) as u64, gout + (2 * NF * 4) as u64, 8, 1, 1, NF as i32, H as i32, false, false, 0).unwrap();
    ctx.linear_quant_q8_1(e2u, gact + (2 * q8_row) as u64, gup + (2 * NF * 4) as u64, 8, 1, 1, NF as i32, H as i32, false, false, 0).unwrap();
    ctx.silu_mul(gout, gup, ggated, (3 * NF) as i32).unwrap();
    ctx.quantize_act_q8_1(ggated, ggq8, 3, NF as i32).unwrap();
    ctx.linear_quant_q8_1(e1d, ggq8, gdown, 8, 1, 2, H as i32, NF as i32, false, false, 0).unwrap();
    ctx.linear_quant_q8_1(e2d, ggq8 + (2 * (NF / 32) * 40) as u64, gdown + (2 * H * 4) as u64, 8, 1, 1, H as i32, NF as i32, false, false, 0).unwrap();
    // scatter balik: dst row = slot*3+gpu_idx  [(0,0),(1,0),(0,1)] -> [0,3,1]
    let src2: Vec<i32> = vec![0, 1, 2];
    let dst2: Vec<i32> = vec![0, 3, 1];
    ctx.copy_h2d(gi_src, bytes(&src2)).unwrap();
    ctx.copy_h2d(gi_dst, bytes(&dst2)).unwrap();
    ctx.rows_copy(gdown, (H * 4) as i32, gdown_b, (H * 4) as i32, gi_src, gi_dst, 3, (H * 4) as i32).unwrap();
    let gw: Vec<f32> = vec![0.6, 0.4, 0.0, 0.7, 0.0, 0.0];
    ctx.copy_h2d(gw_va, bytes(&gw)).unwrap();
    let out_va = ctx.malloc((2 * H * 4) as u64).unwrap();
    ctx.moe_combine_b(out_va, gdown_b, gw_va, 2, 3, H as i32, 1.0).unwrap();
    let grouped = download_f(&ctx, out_va, 2 * H);

    // ---- referensi sekuensial per slot (m=1) ----
    let seq_slot = |slot_x: &[f32], xq_row_va: u64, experts: &[(u64, u64, u64, f32)]| -> Vec<f32> {
        let _ = slot_x;
        let mut acc = vec![0f32; H];
        let go = ctx.malloc((NF * 4) as u64).unwrap();
        let uo = ctx.malloc((NF * 4) as u64).unwrap();
        let ga = ctx.malloc((NF * 4) as u64).unwrap();
        let gq = ctx.malloc(((NF / 32) * 40) as u64).unwrap();
        let dn = ctx.malloc((H * 4) as u64).unwrap();
        for &(g, u, d, wgt) in experts {
            ctx.linear_quant_q8_1(g, xq_row_va, go, 8, 1, 1, NF as i32, H as i32, false, false, 0).unwrap();
            ctx.linear_quant_q8_1(u, xq_row_va, uo, 8, 1, 1, NF as i32, H as i32, false, false, 0).unwrap();
            ctx.silu_mul(go, uo, ga, NF as i32).unwrap();
            ctx.quantize_act_q8_1(ga, gq, 1, NF as i32).unwrap();
            ctx.linear_quant_q8_1(d, gq, dn, 8, 1, 1, H as i32, NF as i32, false, false, 0).unwrap();
            let dv = download_f(&ctx, dn, H);
            for i in 0..H {
                acc[i] += wgt * dv[i];
            }
        }
        acc
    };
    let ref0 = seq_slot(&x0, bxq_va, &[(e1g, e1u, e1d, 0.6), (e2g, e2u, e2d, 0.4)]);
    let ref1 = seq_slot(&x1, bxq_va + q8_row as u64, &[(e1g, e1u, e1d, 0.7)]);
    for (name, got, want) in [("slot0", &grouped[..H], &ref0), ("slot1", &grouped[H..], &ref1)] {
        let nrm = want.iter().map(|v| v * v).sum::<f32>().sqrt();
        let mx = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("{name}: rel={:.3e} max={mx:.3e}", mx / nrm);
        assert!(mx / nrm < 1e-3, "{name} grouped mismatch");
    }
}
