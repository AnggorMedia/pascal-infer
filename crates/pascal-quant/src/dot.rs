//! Dot product baris K-quant dengan vektor aktivasi Q8_K (jalur skalar).
//!
//! Ini acuan untuk kernel `dp4a` mendatang: akumulasi dilakukan dengan integer
//! per super-blok, persis pola `ggml_vec_dot_*_q8_K_generic` di llama.cpp.
//! Hasil skalar dibandingkan dengan dequantisasi penuh + dot `f32` di
//! `tests/paritas_gguf_py.rs`.

use crate::scalar::{f16_at, get_scale_min_k4, QK_K};
use crate::QuantError;

/// Byte per blok Q4_K.
pub const Q4K_BLOCK_BYTES: usize = 144;
/// Byte per blok Q6_K.
pub const Q6K_BLOCK_BYTES: usize = 210;
/// Byte per blok Q8_K.
pub const Q8K_BLOCK_BYTES: usize = 292;

/// Ukuran blok Q-K dibutuhkan untuk `n` elemen, sebagai `(blok, byte)`.
fn cek(n: usize, blok_byte: usize, a: &[u8], q8: &[u8], out: &[f32]) -> Result<usize, QuantError> {
    let nb = n / QK_K;
    let need_a = nb * blok_byte;
    if a.len() < need_a {
        return Err(QuantError::SrcTooShort {
            need: need_a,
            have: a.len(),
        });
    }
    let need_q8 = nb * Q8K_BLOCK_BYTES;
    if q8.len() < need_q8 {
        return Err(QuantError::SrcTooShort {
            need: need_q8,
            have: q8.len(),
        });
    }
    if out.len() < nb {
        return Err(QuantError::OutTooShort {
            need: nb,
            have: out.len(),
        });
    }
    Ok(nb)
}

/// Baris `out[b]` = dot(Q4_K blok `b`, Q8_K blok `b`) untuk `n` elemen.
///
/// `a` = `n/256` blok Q4_K (144 byte), `q8` = `n/256` blok Q8_K (292 byte),
/// `out` = `n/256` nilai.
pub fn vec_dot_q4k_q8k(a: &[u8], q8: &[u8], out: &mut [f32]) -> Result<(), QuantError> {
    let n = out.len() * QK_K;
    let nb = cek(n, Q4K_BLOCK_BYTES, a, q8, out)?;
    for b in 0..nb {
        let x = &a[b * Q4K_BLOCK_BYTES..(b + 1) * Q4K_BLOCK_BYTES];
        let y = &q8[b * Q8K_BLOCK_BYTES..(b + 1) * Q8K_BLOCK_BYTES];
        let d = f16_at(x, 0);
        let dmin = f16_at(x, 2);
        let scales = &x[4..16];
        let qs = &x[16..144];
        let dy = f32::from_le_bytes([y[0], y[1], y[2], y[3]]);
        let yq = &y[4..260];

        let mut acc: i32 = 0;
        let mut acc_min: i32 = 0;
        for g in 0..4 {
            let q = &qs[g * 32..g * 32 + 32];
            let yq = &yq[g * 64..g * 64 + 64];
            // Nibble rendah dan tinggi punya skala/min sendiri
            // (`get_scale_min_k4(2g)` dan `get_scale_min_k4(2g+1)`).
            let (sc_lo, m_lo) = get_scale_min_k4(g * 2, scales);
            let (sc_hi, m_hi) = get_scale_min_k4(g * 2 + 1, scales);
            let mut dot_lo: i32 = 0;
            let mut dot_hi: i32 = 0;
            let mut sum_lo: i32 = 0;
            let mut sum_hi: i32 = 0;
            for l in 0..32 {
                let byte = q[l];
                let y_lo = yq[l] as i8 as i32;
                let y_hi = yq[l + 32] as i8 as i32;
                dot_lo += (byte & 0x0F) as i32 * y_lo;
                dot_hi += (byte >> 4) as i32 * y_hi;
                sum_lo += y_lo;
                sum_hi += y_hi;
            }
            acc += sc_lo as i32 * dot_lo + sc_hi as i32 * dot_hi;
            acc_min += m_lo as i32 * sum_lo + m_hi as i32 * sum_hi;
        }
        out[b] = d * dy * acc as f32 - dmin * dy * acc_min as f32;
    }
    Ok(())
}

/// Baris `out[b]` = dot(Q6_K blok `b`, Q8_K blok `b`) untuk `n` elemen.
///
/// `a` = `n/256` blok Q6_K (210 byte), `q8` = `n/256` blok Q8_K (292 byte).
pub fn vec_dot_q6k_q8k(a: &[u8], q8: &[u8], out: &mut [f32]) -> Result<(), QuantError> {
    let n = out.len() * QK_K;
    let nb = cek(n, Q6K_BLOCK_BYTES, a, q8, out)?;
    for b in 0..nb {
        let x = &a[b * Q6K_BLOCK_BYTES..(b + 1) * Q6K_BLOCK_BYTES];
        let y = &q8[b * Q8K_BLOCK_BYTES..(b + 1) * Q8K_BLOCK_BYTES];
        let ql = &x[0..128];
        let qh = &x[128..192];
        let scales = &x[192..208];
        let d = f16_at(x, 208);
        let dy = f32::from_le_bytes([y[0], y[1], y[2], y[3]]);
        let yq = &y[4..260];

        let mut acc: i32 = 0;
        for h in 0..2 {
            let ql = &ql[h * 64..h * 64 + 64];
            let qh = &qh[h * 32..h * 32 + 32];
            let sc = &scales[h * 8..h * 8 + 8];
            let yq = &yq[h * 128..h * 128 + 128];
            // Empat kelompok 32 elemen per setengah blok; tiap kelompok dibagi
            // dua lagi karena skala (`scales[l/16 + 2*k]`) berganti di lane 16.
            for (k, offset) in [0usize, 32, 64, 96].iter().copied().enumerate() {
                for hh in 0..2 {
                    let mut dot: i32 = 0;
                    for l in hh * 16..hh * 16 + 16 {
                        let q = match k {
                            0 => ((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32,
                            1 => ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32,
                            2 => ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32,
                            _ => ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32,
                        };
                        dot += q * yq[offset + l] as i8 as i32;
                    }
                    acc += sc[hh + 2 * k] as i8 as i32 * dot;
                }
            }
        }
        out[b] = d * dy * acc as f32;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dequant_to_f32_scalar;
    use pascal_gguf::GgmlType;

    /// Dot acuan: dequantisasi penuh lalu kalikan, tanpa trik integer.
    fn dot_acuan(dtype: GgmlType, a: &[u8], q8: &[u8], nb: usize) -> Vec<f32> {
        let mut wa = vec![0f32; nb * QK_K];
        let mut wy = vec![0f32; nb * QK_K];
        dequant_to_f32_scalar(dtype, a, nb * QK_K, &mut wa).unwrap();
        dequant_to_f32_scalar(GgmlType::Q8K, q8, nb * QK_K, &mut wy).unwrap();
        (0..nb)
            .map(|b| {
                let mut s = 0f32;
                for i in 0..QK_K {
                    s += wa[b * QK_K + i] * wy[b * QK_K + i];
                }
                s
            })
            .collect()
    }

    fn blok_uji(dtype: GgmlType, nb: usize) -> (Vec<u8>, Vec<u8>) {
        let (_, bb) = dtype.block();
        let bb = bb as usize;
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut prng = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as u8
        };
        let mut a: Vec<u8> = (0..bb * nb).map(|_| prng()).collect();
        for b in 0..nb {
            let o = b * bb;
            match dtype {
                GgmlType::Q6K => a[o + 208..o + 210].copy_from_slice(&0x3000u16.to_le_bytes()),
                _ => {
                    a[o..o + 2].copy_from_slice(&0x3000u16.to_le_bytes());
                    a[o + 2..o + 4].copy_from_slice(&0x2800u16.to_le_bytes());
                }
            }
        }
        let mut q8: Vec<u8> = (0..Q8K_BLOCK_BYTES * nb).map(|_| prng()).collect();
        for b in 0..nb {
            q8[b * Q8K_BLOCK_BYTES..b * Q8K_BLOCK_BYTES + 4]
                .copy_from_slice(&0.75f32.to_le_bytes());
        }
        (a, q8)
    }

    #[test]
    fn q4k_setara_dequant_penuh() {
        let nb = 3;
        let (a, q8) = blok_uji(GgmlType::Q4K, nb);
        let mut out = vec![0f32; nb];
        vec_dot_q4k_q8k(&a, &q8, &mut out).unwrap();
        let acuan = dot_acuan(GgmlType::Q4K, &a, &q8, nb);
        for b in 0..nb {
            let skala = acuan[b].abs().max(1.0);
            assert!(
                (out[b] - acuan[b]).abs() <= 2e-3 * skala,
                "blok {b}: {} vs {}",
                out[b],
                acuan[b]
            );
        }
    }

    #[test]
    fn q6k_setara_dequant_penuh() {
        let nb = 3;
        let (a, q8) = blok_uji(GgmlType::Q6K, nb);
        let mut out = vec![0f32; nb];
        vec_dot_q6k_q8k(&a, &q8, &mut out).unwrap();
        let acuan = dot_acuan(GgmlType::Q6K, &a, &q8, nb);
        for b in 0..nb {
            let skala = acuan[b].abs().max(1.0);
            assert!(
                (out[b] - acuan[b]).abs() <= 2e-3 * skala,
                "blok {b}: {} vs {}",
                out[b],
                acuan[b]
            );
        }
    }

    #[test]
    fn toleransi_ukuran() {
        let mut out = vec![0f32; 2];
        let e = vec_dot_q4k_q8k(&[], &[], &mut out).unwrap_err();
        assert_eq!(e, QuantError::SrcTooShort { need: 288, have: 0 });
    }
}
