//! Uji paritas matvec_quant_q8_1 GPU vs CPU (regresi commit RPP).
//!
//! Bandingkan hasil `linear_quant_q8_1` (path decode m_rows=1, RPP=4 dan
//! path umum RPP=1) terhadap referensi CPU dekuantisasi penuh, untuk tipe
//! kuantisasi yang dipakai model produksi (Q4K/Q5K/Q6K/Q8_0/Q2K/Q3K).

use pascal_gguf::GgmlType;
use pascal_kernels_ffi::Context;
use pascal_quant::dequant_to_f32;

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// Bobot acak realistis: qs acak, skala nibble acak, d/dmin kecil.
fn buat_bobot(dtype: GgmlType, n_out: usize, k_dim: usize, seed: u64) -> Vec<u8> {
    assert!(matches!(dtype, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q2K | GgmlType::Q3K | GgmlType::Q8_0 | GgmlType::IQ2S | GgmlType::IQ3S | GgmlType::IQ4XS | GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ3XXS | GgmlType::IQ1M), "bobot K-quant/Q8_0/IQ saja");
    let nblk_row = (k_dim / 256).max(1);
    let row_bytes = match dtype {
        GgmlType::Q4K => 144 * nblk_row,
        GgmlType::Q5K => 176 * nblk_row,
        GgmlType::Q6K => 210 * nblk_row,
        GgmlType::Q2K => 84 * nblk_row,
        GgmlType::Q3K => 110 * nblk_row,
        GgmlType::Q8_0 => 34 * (k_dim / 32),
        GgmlType::IQ2S => 82 * nblk_row,
        GgmlType::IQ3S => 110 * nblk_row,
        GgmlType::IQ4XS => 136 * nblk_row,
        GgmlType::IQ2XXS => 66 * nblk_row,
        GgmlType::IQ2XS => 74 * nblk_row,
        GgmlType::IQ3XXS => 98 * nblk_row,
        GgmlType::IQ1M => 56 * nblk_row,
        _ => panic!("tipe tidak diuji"),
    };
    let mut st = seed;
    let mut out = vec![0u8; row_bytes * n_out];
    for r in 0..n_out {
        let row = &mut out[r * row_bytes..(r + 1) * row_bytes];
        match dtype {
            GgmlType::Q8_0 => {
                // tiap blok 32: f16 d + 32 i8 (bytes 34)
                for b in 0..(k_dim / 32) {
                    let off = b * 34;
                    let d = 0.005f32 * (1f32 + (xorshift64(&mut st) % 200) as i32 as f32);
                    row[off..off + 2]
                        .copy_from_slice(&f16_bytes(d));
                    for i in 0..32 {
                        let q = (xorshift64(&mut st) & 0xFF) as u8;
                        row[off + 2 + i] = q;
                    }
                }
            }
            _ => {
                // qs acak di seluruh blok 256-elemen, lalu byte skala f16/int8
                // disanitasi agar dekuantisasi finite (ref & GPU membaca buffer
                // yang sama sehingga nilai apa pun konsisten).
                for (i, b) in row.iter_mut().enumerate() {
                    *b = xorshift64(&mut st) as u8;
                }
                let nb = row.len() / nblk_row; // ukuran satu blok 256 elemen
                for c in 0..nblk_row {
                    let base = c * nb;
                    match dtype {
                        GgmlType::Q4K | GgmlType::Q5K => {
                            row[base] = 0x00; row[base + 1] = 0x3C; // d = 1.0 f16
                            row[base + 2] = 0; row[base + 3] = 0; // dmin = 0
                            for i in 0..12 {
                                row[base + 4 + i] = ((i & 7) + 1) as u8;
                            } // scales u8
                        }
                        GgmlType::Q2K => {
                            // layout: scales u8 0..15, qs 16..79, d f16 di 80, dmin di 82
                            for i in 0..16 {
                                row[base + i] = ((i & 7) + 1) as u8;
                            }
                            row[base + 80] = 0x00; row[base + 81] = 0x3C; // d = 1.0
                            row[base + 82] = 0; row[base + 83] = 0; // dmin = 0
                        }
                        GgmlType::Q3K => {
                            row[base] = 0x00; row[base + 1] = 0x3C;
                            // scales u8 di bytes 98..109 (2+32+64)
                            for i in 0..12 {
                                row[base + 98 + i] = ((i & 7) + 1) as u8;
                            }
                            row[base + nb - 2] = 0x00; row[base + nb - 1] = 0x3C;
                        }
                        GgmlType::Q6K => {
                            row[base] = 0x00; row[base + 1] = 0x3C;
                            // scales int8 di bytes 194..209 (2+128+64)
                            for i in 0..16 {
                                row[base + 194 + i] = ((i & 7) + 1) as u8;
                            }
                            row[base + nb - 2] = 0x00; row[base + nb - 1] = 0x3C;
                        }
                        GgmlType::IQ2S | GgmlType::IQ3S | GgmlType::IQ4XS |
                        GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ3XXS => {
                            // d f16 kecil; byte lain acak tetap valid.
                            row[base] = 0xA4; row[base + 1] = 0x21;
                        }
                        GgmlType::IQ1M => {
                            // scales (byte 48..56) = 0 kecuali sc[3]=0x2000 agar
                            // f16 hasil rakitan = 0x2000 (finite, kecil).
                            for b in row[base + 48..base + 56].iter_mut() { *b = 0; }
                            row[base + 54] = 0x00; row[base + 55] = 0x20;
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    out
}

fn f16_bytes(x: f32) -> [u8; 2] {
    // f32 -> f16 kasar (cukup untuk nilai kecil positif)
    let b = x.to_bits();
    let sign = (b >> 16) & 0x8000;
    let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
    let man = (b >> 13) & 0x3FF;
    let h: u16 = if exp <= 0 {
        0
    } else if exp >= 31 {
        0x7C00
    } else {
        (((exp as u32) << 10) | man) as u16
    };
    ((sign as u16) | h).to_le_bytes()
}

/// Aktivasi acak dalam format Q8_1 internal engine (d f32, s f32, 32 i8).
fn buat_aktivasi(k_dim: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
    let mut st = seed;
    let nblk = k_dim / 32;
    let mut buf = vec![0u8; nblk * 40];
    let mut x_deq = vec![0f32; k_dim];
    for b in 0..nblk {
        let d = 0.01f32 * (1f32 + (xorshift64(&mut st) % 300) as i32 as f32);
        let off = b * 40;
        buf[off..off + 4].copy_from_slice(&d.to_le_bytes());
        let mut sum = 0i32;
        for i in 0..32 {
            let q = ((xorshift64(&mut st) & 0xFE) as i32) - 127; // -127..127 genap
            buf[off + 8 + i] = q as u8;
            sum += q;
            x_deq[b * 32 + i] = q as f32 * d;
        }
        buf[off + 4..off + 8].copy_from_slice(&(d * sum as f32).to_le_bytes());
    }
    (buf, x_deq)
}

fn jalankan_k(dtype: GgmlType, qt: i32, n_out: usize, m_rows: usize, k_dim: usize) {
    let _ = QT_UJI;
    let ctx = Context::new().expect("ctx");
    let w = buat_bobot(dtype, n_out, k_dim, 0x1234 + qt as u64);
    // aktivasi per-baris bisa berbeda
    let mut x_buf = vec![0u8; m_rows * (k_dim / 32) * 40];
    let mut x_ref = vec![0f32; m_rows * k_dim];
    for m in 0..m_rows {
        let (b, d) = buat_aktivasi(k_dim, 0xBEEF + m as u64);
        x_buf[m * b.len()..(m + 1) * b.len()].copy_from_slice(&b);
        x_ref[m * k_dim..(m + 1) * k_dim].copy_from_slice(&d);
    }
    // referensi CPU: dekuantisasi bobot lalu dot
    let mut w_ref = vec![0f32; n_out * k_dim];
    dequant_to_f32(dtype, &w, n_out * k_dim, &mut w_ref).expect("dequant w");
    let mut ref_y = vec![0f32; m_rows * n_out];
    for r in 0..n_out {
        for m in 0..m_rows {
            let mut s = 0f32;
            for j in 0..k_dim {
                s += w_ref[r * k_dim + j] * x_ref[m * k_dim + j];
            }
            ref_y[m * n_out + r] = s;
        }
    }
    // GPU
    let w_va = ctx.malloc(w.len() as u64).expect("malloc w");
    let x_va = ctx.malloc(x_buf.len() as u64).expect("malloc x");
    let y_va = ctx.malloc((m_rows * n_out * 4) as u64).expect("malloc y");
    ctx.copy_h2d(w_va, &w).expect("h2d w");
    ctx.copy_h2d(x_va, &x_buf).expect("h2d x");
    ctx.linear_quant_q8_1(w_va, x_va, y_va, qt, 1, m_rows as i32, n_out as i32, k_dim as i32, false, false, 0)
        .expect("matvec");
    let mut y = vec![0f32; m_rows * n_out];
    ctx.copy_d2h(bytemuck_mut(&mut y), y_va).expect("d2h");
    // bandingkan
    let nrm = ref_y.iter().map(|v| v * v).sum::<f32>().sqrt();
    let mut max_err = 0f32;
    for (g, r) in y.iter().zip(&ref_y) {
        max_err = max_err.max((g - r).abs());
    }
    let rel = max_err / nrm;
    if rel > 2e-3 && dtype == GgmlType::Q5K && m_rows == 1 {
        eprintln!("DUMP Q5K: ref[0..16] = {:?}", &ref_y[0..16]);
        eprintln!("DUMP Q5K: gpu[0..16] = {:?}", &y[0..16]);
        eprintln!("DUMP Q5K: ref[32..40] = {:?}", &ref_y[32..40]);
        eprintln!("DUMP Q5K: gpu[32..40] = {:?}", &y[32..40]);
    }
    assert!(
        rel < 1e-2,
        "{dtype} n_out={n_out} m_rows={m_rows}: rel={rel:.3e} max_err={max_err:.3e} nrm={nrm:.3e}"
    );
    println!("OK {dtype} n_out={n_out} m_rows={m_rows}: rel={rel:.3e}");
}

fn bytemuck_u64(v: &[u64]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) }
}
fn bytemuck_mut(v: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) }
}

#[test]
fn q4k_decode_path() {
    jalankan_k(GgmlType::Q4K, 12, 1024, 1, 2048);
}
#[test]
fn q6k_decode_path() {
    jalankan_k(GgmlType::Q6K, 14, 1024, 1, 2048);
}
#[test]
fn q6k_k4096_n2048() {
    jalankan_k(GgmlType::Q6K, 14, 2048, 1, 4096);
}
#[test]
fn q4k_n5120_k2048() {
    jalankan_k(GgmlType::Q4K, 12, 5120, 1, 2048);
}
#[test]
fn q5k_decode_path() {
    jalankan_k(GgmlType::Q5K, 13, 1024, 1, 2048);
}
#[test]
fn q2k_decode_path() {
    jalankan_k(GgmlType::Q2K, 10, 1024, 1, 2048);
}
#[test]
fn q8_0_decode_path() {
    jalankan_k(GgmlType::Q8_0, 8, 1024, 1, 2048);
}
#[test]
fn q3k_decode_path() {
    jalankan_k(GgmlType::Q3K, 11, 1024, 1, 2048);
}
#[test]
fn q4k_path_umum_rpp1() {
    jalankan_k(GgmlType::Q4K, 12, 768, 1, 2048);
}
#[test]
fn q4k_multi_row() {
    jalankan_k(GgmlType::Q4K, 12, 1024, 3, 2048);
}
#[test]
fn iq2s_decode_path() {
    jalankan_k(GgmlType::IQ2S, 22, 512, 1, 2048);
}
#[test]
fn iq3s_decode_path() {
    jalankan_k(GgmlType::IQ3S, 21, 512, 1, 2048);
}
#[test]
fn iq4xs_decode_path() {
    jalankan_k(GgmlType::IQ4XS, 23, 512, 1, 2048);
}
#[test]
fn iq2xxs_decode_path() {
    jalankan_k(GgmlType::IQ2XXS, 16, 512, 1, 2048);
}
#[test]
fn iq2xs_decode_path() {
    jalankan_k(GgmlType::IQ2XS, 17, 512, 1, 2048);
}
#[test]
fn iq3xxs_decode_path() {
    jalankan_k(GgmlType::IQ3XXS, 18, 512, 1, 2048);
}
#[test]
fn iq1m_decode_path() {
    jalankan_k(GgmlType::IQ1M, 29, 512, 1, 2048);
}

/// Replikasi panggilan expert engine: n_slices=8, w sebagai TABLE ptr,
/// x single, m_rows=1. Mengungkap bug pipe kernel khusus path table.
/// Replikasi panggilan `down` expert: w TABLE + x TABLE (n_slices=8, x beda per slice).
#[test]
fn expert_table_x_pipe() {
    let dtype = GgmlType::Q3K;
    let qt = 11;
    let k_dim = 2048usize;
    let n_out = 768usize;
    let n_slices = 8usize;
    let ctx = Context::new().expect("ctx");
    let w = buat_bobot(dtype, n_slices * n_out, k_dim, 0x5CE as u64);
    let w_va = ctx.malloc(w.len() as u64).expect("malloc w");
    ctx.copy_h2d(w_va, &w).expect("h2d w");
    let row_bytes = 110usize * (k_dim / 256);
    let mut wt = vec![0u64; n_slices];
    for s in 0..n_slices { wt[s] = w_va + (s * n_out * row_bytes) as u64; }
    let wt_va = ctx.malloc((n_slices * 8) as u64).expect("malloc wt");
    ctx.copy_h2d(wt_va, bytemuck_u64(&wt)).expect("h2d wt");
    // x tabel: 8 baris Q8_1 berbeda (bukan satu alokasi kontinu)
    let (bx, dx) = buat_aktivasi(k_dim, 0xFACE);
    let mut xt = vec![0u64; n_slices];
    let mut refs = vec![0f32; n_slices * k_dim];
    let mut x_d2h = vec![0f32; n_slices * k_dim];
    for s in 0..n_slices {
        let (b, d) = buat_aktivasi(k_dim, 0xBEEF000 + s as u64);
        let va = ctx.malloc(b.len() as u64).expect("malloc x");
        ctx.copy_h2d(va, &b).expect("h2d x");
        xt[s] = va;
        refs[s * k_dim..(s + 1) * k_dim].copy_from_slice(&d);
        if s == 0 { x_d2h[s * k_dim..(s + 1) * k_dim].copy_from_slice(&dx); }
    }
    let xt_va = ctx.malloc((n_slices * 8) as u64).expect("malloc xt");
    ctx.copy_h2d(xt_va, bytemuck_u64(&xt)).expect("h2d xt");
    let y_va = ctx.malloc((n_slices * n_out * 4) as u64).expect("malloc y");
    let mut w_ref = vec![0f32; n_slices * n_out * k_dim];
    dequant_to_f32(dtype, &w, n_slices * n_out * k_dim, &mut w_ref).expect("deq");
    let mut ref_y = vec![0f32; n_slices * n_out];
    for s in 0..n_slices {
        for r in 0..n_out {
            let mut acc = 0f32;
            for j in 0..k_dim { acc += w_ref[(s * n_out + r) * k_dim + j] * refs[s * k_dim + j]; }
            ref_y[s * n_out + r] = acc;
        }
    }
    ctx.linear_quant_q8_1(wt_va, xt_va, y_va, qt, n_slices as i32, 1, n_out as i32, k_dim as i32, true, true, 0).expect("matvec");
    let mut y = vec![0f32; n_slices * n_out];
    ctx.copy_d2h(bytemuck_mut(&mut y), y_va).expect("d2h");
    let nrm = ref_y.iter().map(|v| v * v).sum::<f32>().sqrt();
    let mut max_err = 0f32;
    for (g, r) in y.iter().zip(&ref_y) { max_err = max_err.max((g - r).abs()); }
    let rel = max_err / nrm;
    assert!(rel < 2e-3, "expert table-x pipe rel={rel:.3e} max_abs={max_err:.4}");
}

#[test]
fn expert_table_8slice_pipe() {
    let dtype = GgmlType::Q3K;
    let qt = 11;
    let k_dim = 2048;
    let n_out = 768usize;
    let n_slices = 8usize;
    let ctx = Context::new().expect("ctx");
    let w = buat_bobot(dtype, n_slices * n_out, k_dim, 0x5CE as u64);
    let w_va = ctx.malloc(w.len() as u64).expect("malloc w");
    ctx.copy_h2d(w_va, &w).expect("h2d w");
    // tabel slice: tiap slice = offset (slice * n_out * row_bytes)
    let row_bytes = 110usize * (k_dim / 256);
    let mut table = vec![0u64; n_slices];
    for s in 0..n_slices {
        table[s] = w_va + (s * n_out * row_bytes) as u64;
    }
    let table_va = ctx.malloc((n_slices * 8) as u64).expect("malloc table");
    ctx.copy_h2d(table_va, bytemuck_u64(&table)).expect("h2d table");
    let (b, d) = buat_aktivasi(k_dim, 0xFACE);
    let x_va = ctx.malloc(b.len() as u64).expect("malloc x");
    ctx.copy_h2d(x_va, &b).expect("h2d x");
    let y_va = ctx.malloc((n_slices * n_out * 4) as u64).expect("malloc y");
    // referensi CPU per slice
    let mut w_ref = vec![0f32; n_slices * n_out * k_dim];
    dequant_to_f32(dtype, &w, n_slices * n_out * k_dim, &mut w_ref).expect("deq");
    let mut ref_y = vec![0f32; n_slices * n_out];
    for s in 0..n_slices {
        for r in 0..n_out {
            let mut acc = 0f32;
            for j in 0..k_dim {
                acc += w_ref[(s * n_out + r) * k_dim + j] * d[j];
            }
            ref_y[s * n_out + r] = acc;
        }
    }
    ctx.linear_quant_q8_1(table_va, x_va, y_va, qt, n_slices as i32, 1, n_out as i32, k_dim as i32, true, false, 0).expect("matvec");
    let mut y = vec![0f32; n_slices * n_out];
    ctx.copy_d2h(bytemuck_mut(&mut y), y_va).expect("d2h");
    let nrm = ref_y.iter().map(|v| v * v).sum::<f32>().sqrt();
    let mut max_err = 0f32;
    for (g, r) in y.iter().zip(&ref_y) {
        max_err = max_err.max((g - r).abs());
    }
    let rel = max_err / nrm;
    assert!(rel < 2e-3, "expert table pipe rel={rel:.3e} max_abs={max_err:.4}");
}

const QT_UJI: i32 = 13;

#[test]
fn q5k_one_hot_diagnostik() {
    // x satu-panas (127 di elem j, 0 di lain) => y = 127 * w[j]:
    // memetakan dekuantisasi kernel per-elemen langsung.
    let k_dim = 256;
    let n_out = 1024;
    let ctx = Context::new().expect("ctx");
    let w = buat_bobot(GgmlType::Q5K, n_out, k_dim, 0x9999);
    let mut w_ref = vec![0f32; n_out * k_dim];
    dequant_to_f32(GgmlType::Q5K, &w, n_out * k_dim, &mut w_ref).expect("dequant w");
    let w_va = ctx.malloc(w.len() as u64).expect("malloc w");
    ctx.copy_h2d(w_va, &w).expect("h2d w");
    let mut x = vec![0u8; (k_dim / 32) * 40];
    let mut y = vec![0u8; n_out * 4];
    let x_va = ctx.malloc(x.len() as u64).expect("malloc x");
    let y_va = ctx.malloc((n_out * 4) as u64).expect("malloc y");
    for j in 0..k_dim {
        for b in 0..k_dim / 32 {
            let off = b * 40;
            for i in 0..32 {
                x[off + 8 + i] = if b == j / 32 && i == j % 32 { 127 } else { 0 };
            }
            x[off..off + 4].copy_from_slice(&1f32.to_le_bytes());
            x[off + 4..off + 8].copy_from_slice(&127f32.to_le_bytes());
        }
        ctx.copy_h2d(x_va, &x).expect("h2d x");
        ctx.linear_quant_q8_1(w_va, x_va, y_va, QT_UJI, 1, 1, n_out as i32, k_dim as i32, false, false, 0)
            .expect("matvec");
        ctx.copy_d2h(&mut y, y_va).expect("d2h");
        let yv = f32::from_le_bytes([y[0], y[1], y[2], y[3]]);
        let gpu_w = yv / 127.0;
        if (gpu_w - w_ref[j]).abs() > 0.02 {
            eprintln!("j={j}: gpu_w={gpu_w:.3} ref_w={:.3}", w_ref[j]);
            if j > 64 { break; }
        }
    }
    ctx.free(x_va).ok();
    ctx.free(y_va).ok();
    println!("diagnostik selesai");
}

#[test]
fn q5k_one_hot_q4k() {
    // bandingkan dekode qtype 12 (Q4K) pada buffer Q5K-layout
    let k_dim = 256; let n_out = 1024;
    let ctx = Context::new().expect("ctx");
    let w = buat_bobot(GgmlType::Q5K, n_out, k_dim, 0x9999);
    let mut w_ref = vec![0f32; n_out * k_dim];
    dequant_to_f32(GgmlType::Q5K, &w, n_out * k_dim, &mut w_ref).expect("dequant w");
    let w_va = ctx.malloc(w.len() as u64).expect("malloc w");
    ctx.copy_h2d(w_va, &w).expect("h2d w");
    let mut x = vec![0u8; (k_dim / 32) * 40];
    let mut y = vec![0u8; n_out * 4];
    let x_va = ctx.malloc(x.len() as u64).expect("malloc x");
    let y_va = ctx.malloc((n_out * 4) as u64).expect("malloc y");
    let mut beda = 0;
    for j in 0..k_dim {
        for b in 0..k_dim / 32 {
            let off = b * 40;
            for i in 0..32 { x[off + 8 + i] = if b == j / 32 && i == j % 32 { 127 } else { 0 }; }
            x[off..off + 4].copy_from_slice(&1f32.to_le_bytes());
            x[off + 4..off + 8].copy_from_slice(&127f32.to_le_bytes());
        }
        ctx.copy_h2d(x_va, &x).expect("h2d x");
        ctx.linear_quant_q8_1(w_va, x_va, y_va, 12, 1, 1, n_out as i32, k_dim as i32, false, false, 0).expect("matvec");
        ctx.copy_d2h(&mut y, y_va).expect("d2h");
        let yv = f32::from_le_bytes([y[0], y[1], y[2], y[3]]);
        let gpu_w = yv / 127.0;
        if (gpu_w - w_ref[j]).abs() > 0.02 {
            beda += 1;
            if beda < 6 { eprintln!("Q4K j={j}: gpu_w={gpu_w:.3} ref_w={:.3}", w_ref[j]); }
        }
    }
    eprintln!("Q4K beda={beda}/256");
}

#[test]
fn q5k_terstruktur_diagnostik() {
    // bobot Q5K terstruktur: d=1, dmin=0, scales semua 4, qh=0, qs byte l = (l+1)|(l+1)<<4
    // => w[j] = 4 * (1 + j%32) untuk semua j (lo nibble elem j%32).
    let k_dim = 256; let n_out = 8;
    let ctx = Context::new().expect("ctx");
    let mut w = vec![0u8; 176 * n_out];
    for r in 0..n_out {
        let row = &mut w[r * 176..(r + 1) * 176];
        row[0] = 0x00; row[1] = 0x3C; // d = 1.0
        row[2] = 0; row[3] = 0;       // dmin = 0
        for i in 0..12 { row[4 + i] = 4; } // scales
        for l in 0..32 { row[48 + l] = ((l + 1) | ((l + 1) << 4)) as u8; }
        // qh (bytes 16..47) = 0 (sudah)
    }
    let mut w_ref = vec![0f32; n_out * k_dim];
    dequant_to_f32(GgmlType::Q5K, &w, n_out * k_dim, &mut w_ref).expect("dequant w");
    let w_va = ctx.malloc(w.len() as u64).expect("malloc w");
    ctx.copy_h2d(w_va, &w).expect("h2d w");
    let mut x = vec![0u8; (k_dim / 32) * 40];
    let mut y = vec![0u8; n_out * 4];
    let x_va = ctx.malloc(x.len() as u64).expect("malloc x");
    let y_va = ctx.malloc((n_out * 4) as u64).expect("malloc y");
    for j in 0..k_dim {
        for b in 0..k_dim / 32 {
            let off = b * 40;
            for i in 0..32 { x[off + 8 + i] = if b == j / 32 && i == j % 32 { 127 } else { 0 }; }
            x[off..off + 4].copy_from_slice(&1f32.to_le_bytes());
            x[off + 4..off + 8].copy_from_slice(&127f32.to_le_bytes());
        }
        ctx.copy_h2d(x_va, &x).expect("h2d x");
        ctx.linear_quant_q8_1(w_va, x_va, y_va, 13, 1, 1, n_out as i32, k_dim as i32, false, false, 0)
            .expect("matvec");
        ctx.copy_d2h(&mut y, y_va).expect("d2h");
        let yv = f32::from_le_bytes([y[0], y[1], y[2], y[3]]);
        let gpu_w = yv / 127.0;
        let eks = 4.0 * ((j % 32) as f32 + 1.0);
        if (gpu_w - eks).abs() > 0.02 {
            eprintln!("j={j}: gpu_w={gpu_w:.3} eks={eks:.3} ref={:.3}", w_ref[j]);
        }
        if j >= 70 { break; }
    }
    println!("terstruktur selesai");
}

#[test]
fn q5k_dense_diagnostik() {
    // x padat: x[i] = 1+i (255 max), semua 8 blok terisi. bandingkan gpu vs ref utk semua row & elem.
    let k_dim = 256; let n_out = 8;
    let ctx = Context::new().expect("ctx");
    let mut w = vec![0u8; 176 * n_out];
    for r in 0..n_out {
        let row = &mut w[r * 176..(r + 1) * 176];
        row[0] = 0x00; row[1] = 0x3C; row[2] = 0; row[3] = 0;
        for i in 0..12 { row[4 + i] = 4; }
        for l in 0..32 { row[48 + l] = ((l + 1) | ((l + 1) << 4)) as u8; }
    }
    let mut w_ref = vec![0f32; n_out * k_dim];
    dequant_to_f32(GgmlType::Q5K, &w, n_out * k_dim, &mut w_ref).expect("dequant w");
    let w_va = ctx.malloc(w.len() as u64).expect("malloc w");
    ctx.copy_h2d(w_va, &w).expect("h2d w");
    let mut x = vec![0u8; (k_dim / 32) * 40];
    for b in 0..k_dim / 32 {
        let off = b * 40;
        for i in 0..32 { x[off + 8 + i] = (i + 1) as u8; }
        x[off..off + 4].copy_from_slice(&1f32.to_le_bytes());
        let s: i32 = (0..32).map(|i| (i + 1) as i32).sum();
        x[off + 4..off + 8].copy_from_slice(&(s as f32).to_le_bytes());
    }
    let x_va = ctx.malloc(x.len() as u64).expect("malloc x");
    let y_va = ctx.malloc((n_out * 4) as u64).expect("malloc y");
    ctx.copy_h2d(x_va, &x).expect("h2d x");
    ctx.linear_quant_q8_1(w_va, x_va, y_va, 13, 1, 1, n_out as i32, k_dim as i32, false, false, 0)
        .expect("matvec");
    let mut y = vec![0u8; n_out * 4];
    ctx.copy_d2h(&mut y, y_va).expect("d2h");
    let mut refy = vec![0f32; n_out];
    for r in 0..n_out {
        let mut acc = 0f32;
        for j in 0..k_dim { acc += w_ref[r * k_dim + j] * ((j % 32 + 1) as f32); }
        refy[r] = acc;
    }
    for r in 0..n_out {
        let yv = f32::from_le_bytes([y[r*4], y[r*4+1], y[r*4+2], y[r*4+3]]);
        eprintln!("row {r}: gpu={yv:.4} ref={:.4} ratio={:.6}", refy[r], yv / refy[r]);
    }
    // detail elemen 0..31 dari dekode gpu via satu-hot per elemen pada row 0
    let mut y2 = vec![0u8; n_out * 4];
    for j in 0..48 {
        for b in 0..k_dim / 32 {
            let off = b * 40;
            for i in 0..32 { x[off + 8 + i] = 0; }
        }
        let b = j / 32; let i = j % 32;
        x[b * 40 + 8 + i] = 127;
        ctx.copy_h2d(x_va, &x).expect("h2d x");
        ctx.linear_quant_q8_1(w_va, x_va, y_va, 13, 1, 1, n_out as i32, k_dim as i32, false, false, 0)
            .expect("matvec");
        ctx.copy_d2h(&mut y2, y_va).expect("d2h");
        let yv = f32::from_le_bytes([y2[0], y2[1], y2[2], y2[3]]);
        eprintln!("elem {j}: gpu_w={:.4} ref={:.4}", yv / 127.0, w_ref[j]);
    }
}

/// Jalur float (linear_quant_f32): cabang deq_group baru untuk tipe IQ qwen4.
fn jalankan_k_f32(dtype: GgmlType, qt: i32, n_out: usize, k_dim: usize) {
    let ctx = Context::new().expect("ctx");
    let w = buat_bobot(dtype, n_out, k_dim, 0x7777 + qt as u64);
    let (_xb, x_ref) = buat_aktivasi(k_dim, 0xF00D);
    let mut w_ref = vec![0f32; n_out * k_dim];
    dequant_to_f32(dtype, &w, n_out * k_dim, &mut w_ref).expect("dequant w");
    let mut ref_y = vec![0f32; n_out];
    for r in 0..n_out {
        ref_y[r] = w_ref[r * k_dim..(r + 1) * k_dim].iter().zip(&x_ref).map(|(a, b)| a * b).sum();
    }
    let w_va = ctx.malloc(w.len() as u64).expect("malloc w");
    let x_va = ctx.malloc((k_dim * 4) as u64).expect("malloc x");
    let y_va = ctx.malloc((n_out * 4) as u64).expect("malloc y");
    ctx.copy_h2d(w_va, &w).expect("h2d w");
    ctx.copy_h2d(x_va, bytemuck_mut(&mut x_ref.clone())).expect("h2d x");
    ctx.linear_quant_f32(w_va, x_va, y_va, qt, 1, 1, n_out as i32, k_dim as i32, false, false, 0)
        .expect("matvec f32");
    let mut y = vec![0f32; n_out];
    ctx.copy_d2h(bytemuck_mut(&mut y), y_va).expect("d2h");
    let nrm = ref_y.iter().map(|v| v * v).sum::<f32>().sqrt();
    let max_err = y.iter().zip(&ref_y).map(|(g, r)| (g - r).abs()).fold(0f32, f32::max);
    assert!(max_err / nrm < 1e-3, "{dtype} f32 path rel={:.3e}", max_err / nrm);
}

#[test]
fn iq_qwen4_float_paths() {
    jalankan_k_f32(GgmlType::IQ2XXS, 16, 256, 2048);
    jalankan_k_f32(GgmlType::IQ2XS, 17, 256, 2048);
    jalankan_k_f32(GgmlType::IQ3XXS, 18, 256, 2048);
    jalankan_k_f32(GgmlType::IQ1M, 29, 256, 2048);
}
