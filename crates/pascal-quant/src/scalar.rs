//! Jalur skalar — acuan paritas untuk jalur AVX2.

use crate::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
    KVALUES_IQ4NL,
};
use crate::{validate, GgmlType, QuantError};

/// QK_K: elemen per super-blok K-quant.
pub(crate) const QK_K: usize = 256;

/// Konversi `f16` (IEEE binary16, bit mentah) ke `f32`.
///
/// Ditulis manual (bukan lewat crate luar) supaya tidak menambah dependensi;
/// nilai subnormal dan tak-hingga mengikuti IEEE 754.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x3FF) as u32;
    let out = match exp {
        // Nol dan subnormal: subnormal dinormalkan dulu sampai bit 10 menyala.
        0 => {
            if mant == 0 {
                sign << 31
            } else {
                let mut m = mant;
                let mut e = 127 - 15 + 1;
                while m & 0x400 == 0 {
                    m <<= 1;
                    e -= 1;
                }
                (sign << 31) | (e << 23) | ((m & 0x3FF) << 13)
            }
        }
        // Tak-hingga dan NaN.
        0x1F => (sign << 31) | (0xFF << 23) | (mant << 13),
        _ => (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13),
    };
    f32::from_bits(out)
}

/// Ubah bf16 (bfloat16) menjadi f32: cukup geser 16 bit ke atas.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Baca `f16` little-endian dari `src[o..o+2]`.
#[inline]
pub(crate) fn f16_at(src: &[u8], o: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([src[o], src[o + 1]]))
}

/// Pemecahan skala/min 6-bit blok Q4_K/Q5_K (`get_scale_min_k4` llama.cpp).
#[inline]
pub(crate) fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantisasi skalar; prasyarat ukuran sudah diperiksa lewat [`validate`].
pub(crate) fn dequant(
    dtype: GgmlType,
    src: &[u8],
    n: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    let nb = validate(dtype, src, n, out)?;
    let out = &mut out[..n];
    match dtype {
        GgmlType::F32 => f32_row(src, out),
        GgmlType::F16 => f16_row(src, out),
        GgmlType::BF16 => bf16_row(src, out),
        GgmlType::Q4_0 => q4_0_row(src, out, nb),
        GgmlType::Q5_0 => q5_0_row(src, out, nb),
        GgmlType::Q8_0 => q8_0_row(src, out, nb),
        GgmlType::Q4K => q4_k_row(src, out, nb),
        GgmlType::Q5K => q5_k_row(src, out, nb),
        GgmlType::Q6K => q6_k_row(src, out, nb),
        GgmlType::Q8K => q8_k_row(src, out, nb),
        GgmlType::Q2K => q2_k_row(src, out, nb),
        GgmlType::Q3K => q3_k_row(src, out, nb),
        GgmlType::IQ2S => iq2_s_row(src, out, nb),
        GgmlType::IQ3S => iq3_s_row(src, out, nb),
        GgmlType::IQ4XS => iq4_xs_row(src, out, nb),
        GgmlType::IQ2XXS => iq2_xxs_row(src, out, nb),
        GgmlType::IQ2XS => iq2_xs_row(src, out, nb),
        GgmlType::IQ3XXS => iq3_xxs_row(src, out, nb),
        GgmlType::IQ1M => iq1_m_row(src, out, nb),
        // `validate` sudah menolak tipe lain.
        other => return Err(QuantError::Unsupported(other)),
    }
    Ok(())
}

fn f32_row(src: &[u8], out: &mut [f32]) {
    for (i, v) in out.iter_mut().enumerate() {
        let o = i * 4;
        *v = f32::from_le_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]]);
    }
}

fn f16_row(src: &[u8], out: &mut [f32]) {
    for (i, v) in out.iter_mut().enumerate() {
        *v = f16_at(src, i * 2);
    }
}

fn bf16_row(src: &[u8], out: &mut [f32]) {
    for (i, v) in out.iter_mut().enumerate() {
        *v = bf16_to_f32(u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]));
    }
}

fn q4_0_row(src: &[u8], out: &mut [f32], nb: usize) {
    for i in 0..nb {
        let blk = &src[i * 18..i * 18 + 18];
        let d = f16_at(blk, 0);
        let y = &mut out[i * 32..i * 32 + 32];
        for j in 0..16 {
            let byte = blk[2 + j];
            y[j] = ((byte & 0x0F) as i32 - 8) as f32 * d;
            y[j + 16] = ((byte >> 4) as i32 - 8) as f32 * d;
        }
    }
}

fn q5_0_row(src: &[u8], out: &mut [f32], nb: usize) {
    for i in 0..nb {
        let blk = &src[i * 22..i * 22 + 22];
        let d = f16_at(blk, 0);
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let qs = &blk[6..];
        let y = &mut out[i * 32..i * 32 + 32];
        for j in 0..16 {
            let xh0 = (((qh >> j) << 4) & 0x10) as u8;
            let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
            let x0 = ((qs[j] & 0x0F) | xh0) as i32 - 16;
            let x1 = ((qs[j] >> 4) | xh1) as i32 - 16;
            y[j] = x0 as f32 * d;
            y[j + 16] = x1 as f32 * d;
        }
    }
}

fn q8_0_row(src: &[u8], out: &mut [f32], nb: usize) {
    for i in 0..nb {
        let blk = &src[i * 34..i * 34 + 34];
        let d = f16_at(blk, 0);
        let y = &mut out[i * 32..i * 32 + 32];
        for j in 0..32 {
            y[j] = blk[2 + j] as i8 as f32 * d;
        }
    }
}

fn q4_k_row(src: &[u8], out: &mut [f32], nb: usize) {
    const BB: usize = 144;
    for i in 0..nb {
        let blk = &src[i * BB..i * BB + BB];
        let d = f16_at(blk, 0);
        let dmin = f16_at(blk, 2);
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let y = &mut out[i * QK_K..i * QK_K + QK_K];
        for (g, qchunk) in qs.chunks_exact(32).enumerate() {
            let (sc0, m0) = get_scale_min_k4(g * 2, scales);
            let (sc1, m1) = get_scale_min_k4(g * 2 + 1, scales);
            let d1 = d * sc0 as f32;
            let b1 = dmin * m0 as f32;
            let d2 = d * sc1 as f32;
            let b2 = dmin * m1 as f32;
            let y0 = &mut y[g * 64..g * 64 + 64];
            for l in 0..32 {
                let byte = qchunk[l];
                y0[l] = d1 * (byte & 0x0F) as f32 - b1;
                y0[l + 32] = d2 * (byte >> 4) as f32 - b2;
            }
        }
    }
}

fn q5_k_row(src: &[u8], out: &mut [f32], nb: usize) {
    const BB: usize = 176;
    for i in 0..nb {
        let blk = &src[i * BB..i * BB + BB];
        let d = f16_at(blk, 0);
        let dmin = f16_at(blk, 2);
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let y = &mut out[i * QK_K..i * QK_K + QK_K];
        for (g, qchunk) in qs.chunks_exact(32).enumerate() {
            let (sc0, m0) = get_scale_min_k4(g * 2, scales);
            let (sc1, m1) = get_scale_min_k4(g * 2 + 1, scales);
            let d1 = d * sc0 as f32;
            let b1 = dmin * m0 as f32;
            let d2 = d * sc1 as f32;
            let b2 = dmin * m1 as f32;
            let u1 = 1u8 << (2 * g);
            let u2 = 2u8 << (2 * g);
            let y0 = &mut y[g * 64..g * 64 + 64];
            for l in 0..32 {
                let byte = qchunk[l];
                let lo = (byte & 0x0F) + if qh[l] & u1 != 0 { 16 } else { 0 };
                let hi = (byte >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 };
                y0[l] = d1 * lo as f32 - b1;
                y0[l + 32] = d2 * hi as f32 - b2;
            }
        }
    }
}

fn q6_k_row(src: &[u8], out: &mut [f32], nb: usize) {
    const BB: usize = 210;
    for i in 0..nb {
        let blk = &src[i * BB..i * BB + BB];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16_at(blk, 208);
        let y = &mut out[i * QK_K..i * QK_K + QK_K];
        for (h, half) in y.chunks_exact_mut(128).enumerate() {
            let ql = &ql[h * 64..h * 64 + 64];
            let qh = &qh[h * 32..h * 32 + 32];
            let scales = &scales[h * 8..h * 8 + 8];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                half[l] = d * scales[is] as i8 as f32 * q1 as f32;
                half[l + 32] = d * scales[is + 2] as i8 as f32 * q2 as f32;
                half[l + 64] = d * scales[is + 4] as i8 as f32 * q3 as f32;
                half[l + 96] = d * scales[is + 6] as i8 as f32 * q4 as f32;
            }
        }
    }
}

fn q8_k_row(src: &[u8], out: &mut [f32], nb: usize) {
    const BB: usize = 292;
    for i in 0..nb {
        let blk = &src[i * BB..i * BB + BB];
        let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        let y = &mut out[i * QK_K..i * QK_K + QK_K];
        for j in 0..QK_K {
            y[j] = d * blk[4 + j] as i8 as f32;
        }
    }
}

/// Q2_K: super-blok 256 elemen, 84 byte (16 B skala/min 4-bit, 64 B kuant,
/// 2 B `d`, 2 B `dmin`). Tata letak mengikuti `dequantize_row_q2_K` llama.cpp.
pub(crate) fn q2_k_row(src: &[u8], out: &mut [f32], nb: usize) {
    const BB: usize = 84;
    for i in 0..nb {
        let blk = &src[i * BB..i * BB + BB];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_at(blk, 80);
        let dmin = f16_at(blk, 82);
        let y = &mut out[i * QK_K..i * QK_K + QK_K];
        let mut is = 0usize;
        for (half, ys) in y.chunks_exact_mut(128).enumerate() {
            let q = &qs[half * 32..half * 32 + 32];
            let mut shift = 0u32;
            for j in 0..4usize {
                for l in 0..2usize {
                    let sc = scales[is];
                    is += 1;
                    let dl = d * (sc & 0x0F) as f32;
                    let ml = dmin * (sc >> 4) as f32;
                    for m in 0..16usize {
                        let qv = ((q[l * 16 + m] >> shift) & 3) as f32;
                        ys[j * 32 + l * 16 + m] = dl * qv - ml;
                    }
                }
                shift += 2;
            }
        }
    }
}

/// Q3_K: super-blok 256 elemen, 110 byte (32 B hmask, 64 B kuant 2-bit,
/// 12 B skala 6-bit, 2 B `d`). Tata letak mengikuti `dequantize_row_q3_K`
/// llama.cpp (`dequantize_row_q3_K`/`scales` di-unpack dari 12 byte menjadi
/// 16 sub-skala 6-bit, lalu `q = (low2 | highbit) - 4`).
pub(crate) fn q3_k_row(src: &[u8], out: &mut [f32], nb: usize) {
    const BB: usize = 110;
    for i in 0..nb {
        let blk = &src[i * BB..i * BB + BB];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let raw = &blk[96..108];
        let d_all = f16_at(blk, 108);
        let y = &mut out[i * QK_K..i * QK_K + QK_K];

        // Unpack 16 sub-skala 6-bit dari 12 byte mentah (pola llama.cpp).
        let mut aux = [0u32; 4];
        for j in 0..3usize {
            let o = j * 4;
            aux[j] = u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
        }
        const KMASK1: u32 = 0x0303_0303;
        const KMASK2: u32 = 0x0F0F_0F0F;
        let tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
        aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
        aux[0] = (aux[0] & KMASK2) | (((tmp >> 0) & KMASK1) << 4);
        aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
        let mut sb = [0u8; 16];
        for j in 0..4usize {
            sb[j * 4..j * 4 + 4].copy_from_slice(&aux[j].to_le_bytes());
        }
        let scales: [i8; 16] = std::array::from_fn(|j| sb[j] as i8);

        let mut is = 0usize;
        let mut m: u8 = 1;
        for (half, ys) in y.chunks_exact_mut(128).enumerate() {
            let q = &qs[half * 32..half * 32 + 32];
            let hm = &hmask[0..32];
            let mut shift = 0u32;
            for j in 0..4usize {
                let dl = d_all * (scales[is] as f32 - 32.0);
                is += 1;
                for l in 0..16usize {
                    let qv = (((q[l] >> shift) & 3) as i8)
                        - if hm[l] & m != 0 { 0 } else { 4 };
                    ys[j * 32 + l] = dl * qv as f32;
                }
                let dl = d_all * (scales[is] as f32 - 32.0);
                is += 1;
                for l in 0..16usize {
                    let qv = (((q[l + 16] >> shift) & 3) as i8)
                        - if hm[l + 16] & m != 0 { 0 } else { 4 };
                    ys[j * 32 + 16 + l] = dl * qv as f32;
                }
                shift += 2;
                m = m.wrapping_shl(1);
            }
        }
    }
}

/// IQ2_S: super-blok 256 elemen, 82 byte (2 B `d`, 64 B `qs`, 8 B `qh`,
/// 8 B `scales`). Tata letak mengikuti `dequantize_row_iq2_s` llama.cpp.
pub(crate) fn iq2_s_row(src: &[u8], out: &mut [f32], nb: usize) {
    const BB: usize = 82;
    for i in 0..nb {
        let blk = &src[i * BB..i * BB + BB];
        let d = f16_at(blk, 0);
        let qs = &blk[2..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        let signs = &blk[34..66];
        let y = &mut out[i * QK_K..i * QK_K + QK_K];
        for ib32 in 0..8usize {
            let db = [
                d * (0.5 + (scales[ib32] & 0x0F) as f32) * 0.25,
                d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25,
            ];
            for l in 0..4usize {
                let dl = db[l / 2];
                let idx = qs[4 * ib32 + l] as usize
                    | (((q_h_iq(qh[ib32], 8 - 2 * l)) & 0x300) as usize);
                let grid = IQ2S_GRID[idx].to_le_bytes();
                let sg = signs[4 * ib32 + l];
                for j in 0..8usize {
                    let tanda = if sg & (1 << j) != 0 { -1.0 } else { 1.0 };
                    y[ib32 * 32 + l * 8 + j] = dl * grid[j] as f32 * tanda;
                }
            }
        }
    }
}

/// Geser `v` ke kiri sebanyak `s` dalam mode C (int 32-bit, tidak overflow-panic).
#[inline]
fn q_h_iq(v: u8, s: usize) -> u32 {
    ((v as u32) << (s & 31)) & 0xFFFF_FFFF
}

/// IQ3_S: super-blok 256 elemen, 110 byte (2 B `d`, 64 B `qs`, 8 B `qh`,
/// 32 B `signs`, 4 B `scales`). Tata letak mengikuti `dequantize_row_iq3_s`.
pub(crate) fn iq3_s_row(src: &[u8], out: &mut [f32], nb: usize) {
    const BB: usize = 110;
    for i in 0..nb {
        let blk = &src[i * BB..i * BB + BB];
        let d = f16_at(blk, 0);
        let qs = &blk[2..66];
        let qh = &blk[66..74];
        let signs = &blk[74..106];
        let scales = &blk[106..110];
        let y = &mut out[i * QK_K..i * QK_K + QK_K];
        for ib32 in (0..8usize).step_by(2) {
            let db1 = d * (1.0 + 2.0 * (scales[ib32 / 2] & 0x0F) as f32);
            let db2 = d * (1.0 + 2.0 * (scales[ib32 / 2] >> 4) as f32);
            let g = ib32 / 2;
            let mut off_el = ib32 * 32;
            let mut off_qs = g * 16;
            let mut off_sg = g * 8;
            for (half, db) in [(0usize, db1), (1usize, db2)] {
                let qh_byte = qh[g * 2 + half];
                for l in 0..4usize {
                    let idx1 = qs[off_qs + 2 * l] as usize
                        | ((q_h_iq(qh_byte, 8 - 2 * l) & 0x100) as usize);
                    let idx2 = qs[off_qs + 2 * l + 1] as usize
                        | ((q_h_iq(qh_byte, 7 - 2 * l) & 0x100) as usize);
                    let grid1 = IQ3S_GRID[idx1].to_le_bytes();
                    let grid2 = IQ3S_GRID[idx2].to_le_bytes();
                    let sg = signs[off_sg + l];
                    for j in 0..4usize {
                        let t0 = if sg & (1 << j) != 0 { -1.0 } else { 1.0 };
                        let t1 = if sg & (1 << (j + 4)) != 0 { -1.0 } else { 1.0 };
                        y[off_el + j] = db * grid1[j] as f32 * t0;
                        y[off_el + j + 4] = db * grid2[j] as f32 * t1;
                    }
                    off_el += 8;
                }
                off_qs += 8;
                off_sg += 4;
            }
        }
    }
}

/// IQ4_XS: super-blok 256 elemen, 136 byte (2 B `d`, 2 B `scales_h`,
/// 4 B `scales_l`, 128 B `qs`). Tata letak mengikuti `dequantize_row_iq4_xs`.
pub(crate) fn iq4_xs_row(src: &[u8], out: &mut [f32], nb: usize) {
    const BB: usize = 136;
    for i in 0..nb {
        let blk = &src[i * BB..i * BB + BB];
        let d = f16_at(blk, 0);
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let y = &mut out[i * QK_K..i * QK_K + QK_K];
        for ib in 0..8usize {
            let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as u32)
                | ((((scales_h >> (2 * ib)) & 3) as u32) << 4);
            let dl = d * (ls as i32 - 32) as f32;
            for j in 0..16usize {
                let b = qs[ib * 16 + j];
                y[ib * 32 + j] = dl * KVALUES_IQ4NL[(b & 0x0F) as usize] as f32;
                y[ib * 32 + 16 + j] = dl * KVALUES_IQ4NL[(b >> 4) as usize] as f32;
            }
        }
    }
}

/// IQ2_XXS: super-blok 256 elemen, 66 byte (2 B `d`, 32 u16 `qs`).
/// Transkripsi `dequantize_row_iq2_xxs` (ggml-quants.c, llama.cpp MIT).
pub(crate) fn iq2_xxs_row(src: &[u8], out: &mut [f32], nb: usize) {
    const BB: usize = 66;
    for i in 0..nb {
        let blk = &src[i * BB..i * BB + BB];
        let d = f16_at(blk, 0);
        let qs = &blk[2..66];
        let y = &mut out[i * QK_K..i * QK_K + QK_K];
        for ib32 in 0..8usize {
            let aux = u64::from_le_bytes(qs[8 * ib32..8 * ib32 + 8].try_into().unwrap());
            let (aux_lo, aux_hi) = (aux as u32, (aux >> 32) as u32);
            let db = d * (0.5 + ((aux_hi >> 28) & 15) as f32) * 0.25;
            for l in 0..4usize {
                let idx = ((aux_lo >> (8 * l)) & 0xFF) as usize;
                let sg = KSIGNS_IQ2XS[((aux_hi >> (7 * l)) & 127) as usize];
                let grid = IQ2XXS_GRID[idx].to_le_bytes();
                for j in 0..8usize {
                    let t = if sg & (1 << j) != 0 { -1.0 } else { 1.0 };
                    y[ib32 * 32 + l * 8 + j] = db * grid[j] as f32 * t;
                }
            }
        }
    }
}

/// IQ2_XS: super-blok 256 elemen, 74 byte (2 B `d`, 32 u16 `qs`, 8 B `scales`).
/// Transkripsi `dequantize_row_iq2_xs` (ggml-quants.c, llama.cpp MIT).
pub(crate) fn iq2_xs_row(src: &[u8], out: &mut [f32], nb: usize) {
    const BB: usize = 74;
    for i in 0..nb {
        let blk = &src[i * BB..i * BB + BB];
        let d = f16_at(blk, 0);
        let qs = &blk[2..66];
        let scales = &blk[66..74];
        let y = &mut out[i * QK_K..i * QK_K + QK_K];
        for ib32 in 0..8usize {
            let db = [
                d * (0.5 + (scales[ib32] & 0x0F) as f32) * 0.25,
                d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25,
            ];
            for l in 0..4usize {
                let v = u16::from_le_bytes([qs[8 * ib32 + 2 * l], qs[8 * ib32 + 2 * l + 1]]) as usize;
                let grid = IQ2XS_GRID[v & 511].to_le_bytes();
                let sg = KSIGNS_IQ2XS[v >> 9];
                for j in 0..8usize {
                    let t = if sg & (1 << j) != 0 { -1.0 } else { 1.0 };
                    y[ib32 * 32 + l * 8 + j] = db[l / 2] * grid[j] as f32 * t;
                }
            }
        }
    }
}

/// IQ3_XXS: super-blok 256 elemen, 98 byte (2 B `d`, 64 B `qs`, 32 B scales/signs).
/// Transkripsi `dequantize_row_iq3_xxs` (ggml-quants.c, llama.cpp MIT).
pub(crate) fn iq3_xxs_row(src: &[u8], out: &mut [f32], nb: usize) {
    const BB: usize = 98;
    for i in 0..nb {
        let blk = &src[i * BB..i * BB + BB];
        let d = f16_at(blk, 0);
        let qs = &blk[2..66];
        let sas = &blk[66..98];
        let y = &mut out[i * QK_K..i * QK_K + QK_K];
        for ib32 in 0..8usize {
            let aux = u32::from_le_bytes(sas[4 * ib32..4 * ib32 + 4].try_into().unwrap());
            let db = d * (0.5 + ((aux >> 28) & 15) as f32) * 0.5;
            for l in 0..4usize {
                let sg = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                let g1 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l] as usize].to_le_bytes();
                let g2 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l + 1] as usize].to_le_bytes();
                for j in 0..4usize {
                    let t0 = if sg & (1 << j) != 0 { -1.0 } else { 1.0 };
                    let t1 = if sg & (1 << (j + 4)) != 0 { -1.0 } else { 1.0 };
                    y[ib32 * 32 + l * 8 + j] = db * g1[j] as f32 * t0;
                    y[ib32 * 32 + l * 8 + j + 4] = db * g2[j] as f32 * t1;
                }
            }
        }
    }
}

/// IQ1_M: super-blok 256 elemen, 56 byte (32 B `qs`, 16 B `qh`, 8 B `scales`).
/// Transkripsi `dequantize_row_iq1_m` (ggml-quants.c, llama.cpp MIT);
/// delta = ±IQ1S_DELTA (0.125).
pub(crate) fn iq1_m_row(src: &[u8], out: &mut [f32], nb: usize) {
    const BB: usize = 56;
    const DELTA: f32 = 0.125;
    for i in 0..nb {
        let blk = &src[i * BB..i * BB + BB];
        let qs = &blk[0..32];
        let qh = &blk[32..48];
        let scb = &blk[48..56];
        let sc: [u16; 4] = [
            u16::from_le_bytes([scb[0], scb[1]]),
            u16::from_le_bytes([scb[2], scb[3]]),
            u16::from_le_bytes([scb[4], scb[5]]),
            u16::from_le_bytes([scb[6], scb[7]]),
        ];
        let d_bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        let d = f16_to_f32(d_bits);
        let y = &mut out[i * QK_K..i * QK_K + QK_K];
        for ib in 0..8usize {
            let s = sc[ib / 2];
            let dl1 = d * (2.0 * ((s >> (6 * (ib % 2))) & 7) as f32 + 1.0);
            let dl2 = d * (2.0 * ((s >> (6 * (ib % 2) + 3)) & 7) as f32 + 1.0);
            let (q0, q1) = (qh[2 * ib] as usize, qh[2 * ib + 1] as usize);
            let idx = [
                qs[4 * ib] as usize | ((q0 << 8) & 0x700),
                qs[4 * ib + 1] as usize | ((q0 << 4) & 0x700),
                qs[4 * ib + 2] as usize | ((q1 << 8) & 0x700),
                qs[4 * ib + 3] as usize | ((q1 << 4) & 0x700),
            ];
            let delta = [
                if q0 & 0x08 != 0 { -DELTA } else { DELTA },
                if q0 & 0x80 != 0 { -DELTA } else { DELTA },
                if q1 & 0x08 != 0 { -DELTA } else { DELTA },
                if q1 & 0x80 != 0 { -DELTA } else { DELTA },
            ];
            for l in 0..4usize {
                let dl = if l < 2 { dl1 } else { dl2 };
                let grid = IQ1S_GRID[idx[l]].to_le_bytes();
                for j in 0..8usize {
                    y[ib * 32 + l * 8 + j] = dl * ((grid[j] as i8) as f32 + delta[l]);
                }
            }
        }
    }
}
