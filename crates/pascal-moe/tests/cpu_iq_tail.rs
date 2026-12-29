//! Paritas CPU tail IQ (AVX2, Q8_K) terhadap dekuantisasi f32 penuh.
//! Memanggil simbol native `pascal_cpu_iq_ffn_tail` (build.rs package).

use pascal_moe as _;
use pascal_gguf::GgmlType;
use pascal_quant::dequant_to_f32;

extern "C" {
    fn pascal_cpu_iq_ffn_tail(
        qgate: i32, qup: i32, qdown: i32,
        n_experts: i32, h: i32, n_ff: i32,
        gate_p: *const *const u8, up_p: *const *const u8, down_p: *const *const u8,
        x: *const f32, weights: *const f32, out: *mut f32,
    );
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn block_bytes(dtype: GgmlType) -> usize {
    match dtype {
        GgmlType::IQ2S => 82,
        GgmlType::IQ3S => 110,
        GgmlType::IQ4XS => 136,
        GgmlType::IQ2XXS => 66,
        GgmlType::IQ2XS => 74,
        GgmlType::IQ3XXS => 98,
        _ => panic!("bukan IQ"),
    }
}
fn qcode(dtype: GgmlType) -> i32 {
    match dtype {
        GgmlType::IQ2S => 22,
        GgmlType::IQ3S => 21,
        GgmlType::IQ4XS => 23,
        GgmlType::IQ2XXS => 16,
        GgmlType::IQ2XS => 17,
        GgmlType::IQ3XXS => 18,
        _ => panic!("bukan IQ"),
    }
}

fn f16_bytes(x: f32) -> [u8; 2] {
    let b = x.to_bits();
    let sign = (b >> 16) & 0x8000;
    let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
    let man = (b >> 13) & 0x3FF;
    let h: u16 = if exp <= 0 { 0 } else if exp >= 31 { 0x7C00 } else { (((exp as u32) << 10) | man) as u16 };
    ((sign as u16) | h).to_le_bytes()
}

/// Bobot acak valid: tiap blok 256 elemen berisi d=0.005..0.02 f16, sisanya acak.
fn buat(dtype: GgmlType, n_rows: usize, k: usize, seed: u64) -> Vec<u8> {
    let nb = k / 256;
    let bb = block_bytes(dtype);
    let mut st = seed;
    let mut out = vec![0u8; n_rows * nb * bb];
    for b in out.chunks_exact_mut(bb) {
        for x in b.iter_mut() { *x = xorshift64(&mut st) as u8; }
        let d = 0.005f32 * (1.0 + (xorshift64(&mut st) % 3) as f32);
        b[0..2].copy_from_slice(&f16_bytes(d));
    }
    out
}

fn deq(dtype: GgmlType, raw: &[u8], n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    dequant_to_f32(dtype, raw, n, &mut out).expect("dequant");
    out
}

fn matvec(w: &[f32], n_out: usize, k: usize, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0f32; n_out];
    for r in 0..n_out {
        let row = &w[r * k..(r + 1) * k];
        y[r] = row.iter().zip(x).map(|(a, b)| a * b).sum();
    }
    y
}

fn jalankan(types: [GgmlType; 3], seed: u64) {
    let h = 2048usize;
    let n_ff = 512usize;
    let n_experts = 2usize;
    let q = [qcode(types[0]), qcode(types[1]), qcode(types[2])];
    let gate: Vec<Vec<u8>> = (0..n_experts).map(|e| buat(types[0], n_ff, h, 100 + seed + e as u64)).collect();
    let up: Vec<Vec<u8>> = (0..n_experts).map(|e| buat(types[1], n_ff, h, 200 + seed + e as u64)).collect();
    let down: Vec<Vec<u8>> = (0..n_experts).map(|e| buat(types[2], h, n_ff, 300 + seed + e as u64)).collect();

    let mut st = 0xABCE1234u64;
    let x: Vec<f32> = (0..h).map(|_| ((xorshift64(&mut st) % 2001) as f32 - 1000.0) / 1000.0).collect();
    let weights = [0.6f32, 0.4];

    // Referensi f32 penuh.
    let mut want = vec![0f32; h];
    for e in 0..n_experts {
        let wg = deq(types[0], &gate[e], n_ff * h);
        let wu = deq(types[1], &up[e], n_ff * h);
        let wd = deq(types[2], &down[e], h * n_ff);
        let g = matvec(&wg, n_ff, h, &x);
        let u = matvec(&wu, n_ff, h, &x);
        let act: Vec<f32> = g.iter().zip(&u).map(|(g, u)| (g / (1.0 + (-g).exp())) * u).collect();
        let y = matvec(&wd, h, n_ff, &act);
        for j in 0..h { want[j] += weights[e] * y[j]; }
    }

    let gp: Vec<*const u8> = gate.iter().map(|v| v.as_ptr()).collect();
    let up_p: Vec<*const u8> = up.iter().map(|v| v.as_ptr()).collect();
    let dp: Vec<*const u8> = down.iter().map(|v| v.as_ptr()).collect();
    let mut got = vec![0f32; h];
    unsafe {
        pascal_cpu_iq_ffn_tail(q[0], q[1], q[2], n_experts as i32, h as i32, n_ff as i32,
            gp.as_ptr(), up_p.as_ptr(), dp.as_ptr(), x.as_ptr(), weights.as_ptr(), got.as_mut_ptr());
    }
    let nrm = want.iter().map(|v| v * v).sum::<f32>().sqrt();
    let mut max_err = 0f32;
    for (g, w) in got.iter().zip(&want) { max_err = max_err.max((g - w).abs()); }
    let rel = max_err / (nrm + 1e-30);
    assert!(rel < 2e-2, "rel={rel:.3e} max_err={max_err:.3e} nrm={nrm:.3e}");
    println!("CPU IQ tail {:?}: rel={rel:.3e}", types);
}

#[test]
fn cpu_iq_tail_mixed_types() {
    jalankan([GgmlType::IQ2S, GgmlType::IQ2S, GgmlType::IQ3S], 0);
}

#[test]
fn cpu_iq_tail_tipe_qwen4() {
    jalankan([GgmlType::IQ2XXS, GgmlType::IQ2XXS, GgmlType::IQ3XXS], 1000);
    jalankan([GgmlType::IQ2XS, GgmlType::IQ3XXS, GgmlType::IQ2XXS], 2000);
    jalankan([GgmlType::IQ3XXS, GgmlType::IQ2XS, GgmlType::IQ3S], 3000);
    jalankan([GgmlType::IQ4XS, GgmlType::IQ2XS, GgmlType::IQ2S], 4000);
}
