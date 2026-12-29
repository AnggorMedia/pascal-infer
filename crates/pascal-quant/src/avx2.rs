//! Jalur AVX2 (`avx2`+`fma`+`f16c`) untuk dequantisasi.
//!
//! Semua urutan operasi disamakan dengan [`crate::scalar`] — kali dulu, baru
//! kurangi bias — sehingga hasilnya identik bit-per-bit dengan jalur skalar.
//! `fma` diaktifkan sebagai bagian dari target feature (syarat CPU), tapi tidak
//! dipakai untuk menggabungkan `d*x - min*sc` karena itu mengubah pembulatan.

use crate::scalar::f16_at;
use crate::{validate, GgmlType};
use std::arch::x86_64::*;
use std::sync::OnceLock;

/// Apakah CPU ini punya avx2 + fma + f16c.
pub(crate) fn tersedia() -> bool {
    static CACHE: OnceLock<bool> = OnceLock::new();
    *CACHE.get_or_init(|| {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
    })
}

/// Pintu masuk jalur vektor; hanya boleh dipanggil bila [`tersedia`] benar.
///
/// # Safety
/// CPU wajib mendukung avx2, fma, dan f16c.
pub(crate) unsafe fn dequant(dtype: GgmlType, src: &[u8], n: usize, out: &mut [f32]) {
    let nb = validate(dtype, src, n, out).expect("ukuran sudah diperiksa pemanggil");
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
        GgmlType::Q2K => crate::scalar::q2_k_row(src, out, nb),
        GgmlType::Q3K => crate::scalar::q3_k_row(src, out, nb),
        GgmlType::IQ2S => crate::scalar::iq2_s_row(src, out, nb),
        GgmlType::IQ3S => crate::scalar::iq3_s_row(src, out, nb),
        GgmlType::IQ4XS => crate::scalar::iq4_xs_row(src, out, nb),
        GgmlType::IQ2XXS => crate::scalar::iq2_xxs_row(src, out, nb),
        GgmlType::IQ2XS => crate::scalar::iq2_xs_row(src, out, nb),
        GgmlType::IQ3XXS => crate::scalar::iq3_xxs_row(src, out, nb),
        GgmlType::IQ1M => crate::scalar::iq1_m_row(src, out, nb),
        other => unreachable!("tipe {other:?} sudah ditolak validate"),
    }
}

/// Ambil 128-bit lane `SEG/2` lalu geser 8 byte bila `SEG` ganjil.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn lane8<const SEG: usize>(v: __m256i) -> __m128i {
    let x = match SEG / 2 {
        0 => _mm256_castsi256_si128(v),
        _ => _mm256_extracti128_si256::<1>(v),
    };
    if SEG % 2 == 1 {
        _mm_srli_si128::<8>(x)
    } else {
        x
    }
}

/// Delapan byte unsigned pada segmen `SEG` (0..3) → 8 × i32.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn seg_u8<const SEG: usize>(v: __m256i) -> __m256i {
    _mm256_cvtepu8_epi32(lane8::<SEG>(v))
}

/// Delapan byte signed pada segmen `SEG` (0..3) → 8 × i32.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn seg_i8<const SEG: usize>(v: __m256i) -> __m256i {
    _mm256_cvtepi8_epi32(lane8::<SEG>(v))
}

/// Pecah vektor 32 byte jadi empat kelompok 8 × i32.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn empat_u8(v: __m256i) -> [__m256i; 4] {
    [
        seg_u8::<0>(v),
        seg_u8::<1>(v),
        seg_u8::<2>(v),
        seg_u8::<3>(v),
    ]
}

/// Pecah vektor 32 byte jadi empat kelompok 8 × i32 (signed).
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn empat_i8(v: __m256i) -> [__m256i; 4] {
    [
        seg_i8::<0>(v),
        seg_i8::<1>(v),
        seg_i8::<2>(v),
        seg_i8::<3>(v),
    ]
}

/// Delapan byte di `__m128i` (low 8 byte) → 8 × i32 unsigned.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn x8_u8(x: __m128i) -> __m256i {
    _mm256_cvtepu8_epi32(x)
}

/// Nibble rendah tiap byte dari vektor 32 byte.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn nibble_lo(v: __m256i) -> __m256i {
    _mm256_and_si256(v, _mm256_set1_epi8(0x0F))
}

/// Nibble tinggi tiap byte dari vektor 32 byte.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn nibble_hi(v: __m256i) -> __m256i {
    _mm256_and_si256(_mm256_srli_epi16(v, 4), _mm256_set1_epi8(0x0F))
}

/// Tulis 64 elemen: dua kelompok 32 (nibble rendah lalu tinggi) dengan
/// `d*sc` per kelompok, mengikuti `dequantize_row_q4_K`/`q5_K`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn simpan_64(
    y: *mut f32,
    lo: __m256i,
    hi: __m256i,
    dv1: __m256,
    bv1: __m256,
    dv2: __m256,
    bv2: __m256,
) {
    for (c, (lane_lo, lane_hi)) in empat_u8(lo).into_iter().zip(empat_u8(hi)).enumerate() {
        _mm256_storeu_ps(
            y.add(c * 8),
            _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(lane_lo), dv1), bv1),
        );
        _mm256_storeu_ps(
            y.add(32 + c * 8),
            _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(lane_hi), dv2), bv2),
        );
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn f32_row(src: &[u8], out: &mut [f32]) {
    let n = out.len();
    let mut i = 0;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(src.as_ptr().add(i * 4) as *const f32);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), v);
        i += 8;
    }
    for (k, slot) in out.iter_mut().enumerate().skip(i) {
        let o = k * 4;
        *slot = f32::from_le_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]]);
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn f16_row(src: &[u8], out: &mut [f32]) {
    let n = out.len();
    let mut i = 0;
    while i + 8 <= n {
        let h = _mm_loadu_si128(src.as_ptr().add(i * 2) as *const __m128i);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_cvtph_ps(h));
        i += 8;
    }
    for (k, slot) in out.iter_mut().enumerate().skip(i) {
        *slot = f16_at(src, k * 2);
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn bf16_row(src: &[u8], out: &mut [f32]) {
    let n = out.len();
    let mut i = 0;
    while i + 8 <= n {
        let h = _mm_loadu_si128(src.as_ptr().add(i * 2) as *const __m128i);
        let wide = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_castsi256_ps(wide));
        i += 8;
    }
    for (k, slot) in out.iter_mut().enumerate().skip(i) {
        *slot = crate::bf16_to_f32(u16::from_le_bytes([src[k * 2], src[k * 2 + 1]]));
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4_0_row(src: &[u8], out: &mut [f32], nb: usize) {
    for b in 0..nb {
        let blk = src.as_ptr().add(b * 18);
        let d = _mm256_set1_ps(f16_at(src, b * 18));
        let q = _mm_loadu_si128(blk.add(2) as *const __m128i);
        let lo = _mm_and_si128(q, _mm_set1_epi8(0x0F));
        let hi = _mm_and_si128(_mm_srli_epi16(q, 4), _mm_set1_epi8(0x0F));
        let y = out.as_mut_ptr().add(b * 32);
        for c in 0..2 {
            let l8 = if c == 0 { lo } else { _mm_srli_si128(lo, 8) };
            let h8 = if c == 0 { hi } else { _mm_srli_si128(hi, 8) };
            let fl = _mm256_cvtepi32_ps(_mm256_sub_epi32(x8_u8(l8), _mm256_set1_epi32(8)));
            let fh = _mm256_cvtepi32_ps(_mm256_sub_epi32(x8_u8(h8), _mm256_set1_epi32(8)));
            _mm256_storeu_ps(y.add(c * 8), _mm256_mul_ps(fl, d));
            _mm256_storeu_ps(y.add(16 + c * 8), _mm256_mul_ps(fh, d));
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q5_0_row(src: &[u8], out: &mut [f32], nb: usize) {
    const BB: usize = 22;
    for b in 0..nb {
        let blk = src.as_ptr().add(b * BB);
        let dv = _mm256_set1_ps(f16_at(src, b * BB));
        // Bit ke-5 tiap kuant dibaca dari `qh` (u32 LE di offset 2..6),
        // persis seperti dequantize_row_q5_0 di llama.cpp.
        let qh = u32::from_le_bytes([*blk.add(2), *blk.add(3), *blk.add(4), *blk.add(5)]);
        let y = out.as_mut_ptr().add(b * 32);
        let mut x = [0i32; 32];
        for j in 0..16 {
            let xh0 = (((qh >> j) << 4) & 0x10) as i32;
            let xh1 = ((qh >> (j + 12)) & 0x10) as i32;
            let byte = *blk.add(6 + j) as i32;
            x[j] = ((byte & 0x0F) | xh0) - 16;
            x[j + 16] = ((byte >> 4) | xh1) - 16;
        }
        for g in 0..4 {
            let v = _mm256_loadu_si256(x.as_ptr().add(g * 8) as *const __m256i);
            _mm256_storeu_ps(y.add(g * 8), _mm256_mul_ps(_mm256_cvtepi32_ps(v), dv));
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q8_0_row(src: &[u8], out: &mut [f32], nb: usize) {
    for b in 0..nb {
        let blk = src.as_ptr().add(b * 34);
        let d = _mm256_set1_ps(f16_at(src, b * 34));
        let q = _mm256_loadu_si256(blk.add(2) as *const __m256i);
        let y = out.as_mut_ptr().add(b * 32);
        for (c, lane) in empat_i8(q).into_iter().enumerate() {
            let f = _mm256_cvtepi32_ps(lane);
            _mm256_storeu_ps(y.add(c * 8), _mm256_mul_ps(f, d));
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4_k_row(src: &[u8], out: &mut [f32], nb: usize) {
    const BB: usize = 144;
    for b in 0..nb {
        let blk = src.as_ptr().add(b * BB);
        let d = f16_at(src, b * BB);
        let dmin = f16_at(src, b * BB + 2);
        let y = out.as_mut_ptr().add(b * 256);
        for g in 0..4 {
            let (sc0, m0) =
                crate::scalar::get_scale_min_k4(g * 2, std::slice::from_raw_parts(blk.add(4), 12));
            let (sc1, m1) = crate::scalar::get_scale_min_k4(
                g * 2 + 1,
                std::slice::from_raw_parts(blk.add(4), 12),
            );
            let dv1 = _mm256_set1_ps(d * sc0 as f32);
            let bv1 = _mm256_set1_ps(dmin * m0 as f32);
            let dv2 = _mm256_set1_ps(d * sc1 as f32);
            let bv2 = _mm256_set1_ps(dmin * m1 as f32);
            let q = _mm256_loadu_si256(blk.add(16 + g * 32) as *const __m256i);
            simpan_64(
                y.add(g * 64),
                nibble_lo(q),
                nibble_hi(q),
                dv1,
                bv1,
                dv2,
                bv2,
            );
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q5_k_row(src: &[u8], out: &mut [f32], nb: usize) {
    const BB: usize = 176;
    for b in 0..nb {
        let blk = src.as_ptr().add(b * BB);
        let d = f16_at(src, b * BB);
        let dmin = f16_at(src, b * BB + 2);
        let y = out.as_mut_ptr().add(b * 256);
        for g in 0..4 {
            let (sc_lo, m_lo) =
                crate::scalar::get_scale_min_k4(g * 2, std::slice::from_raw_parts(blk.add(4), 12));
            let (sc_hi, m_hi) = crate::scalar::get_scale_min_k4(
                g * 2 + 1,
                std::slice::from_raw_parts(blk.add(4), 12),
            );
            let dv1 = _mm256_set1_ps(d * sc_lo as f32);
            let bv1 = _mm256_set1_ps(dmin * m_lo as f32);
            let dv2 = _mm256_set1_ps(d * sc_hi as f32);
            let bv2 = _mm256_set1_ps(dmin * m_hi as f32);
            // `qh` hanya 32 byte untuk 4 grup; bit `u1`/`u2` bergeser 2 tiap grup.
            let qhv = _mm256_loadu_si256(blk.add(16) as *const __m256i);
            let q = _mm256_loadu_si256(blk.add(48 + g * 32) as *const __m256i);
            // Bit `u1`/`u2` tiap byte `qh` menandai +16; mask dipilih per grup
            // karena `u1 <<= 2`, `u2 <<= 2` di llama.cpp.
            let m0 = _mm256_set1_epi8((1u8 << (2 * g)) as i8);
            let m1 = _mm256_set1_epi8((2u8 << (2 * g)) as i8);
            let nyala0 = _mm256_cmpeq_epi8(_mm256_and_si256(qhv, m0), m0);
            let nyala1 = _mm256_cmpeq_epi8(_mm256_and_si256(qhv, m1), m1);
            let add0 = _mm256_and_si256(nyala0, _mm256_set1_epi8(16));
            let add1 = _mm256_and_si256(nyala1, _mm256_set1_epi8(16));
            let lo = _mm256_add_epi8(nibble_lo(q), add0);
            let hi = _mm256_add_epi8(nibble_hi(q), add1);
            simpan_64(y.add(g * 64), lo, hi, dv1, bv1, dv2, bv2);
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q6_k_row(src: &[u8], out: &mut [f32], nb: usize) {
    const BB: usize = 210;
    let mask3 = _mm_set1_epi8(0x03);
    let maskf = _mm_set1_epi8(0x0F);
    for b in 0..nb {
        let blk = src.as_ptr().add(b * BB);
        let d = f16_at(src, b * BB + 208);
        let y = out.as_mut_ptr().add(b * 256);
        for h in 0..2 {
            let ql = blk.add(h * 64);
            let qh = blk.add(128 + h * 32);
            let sc = blk.add(192 + h * 8);
            for c in 0..4 {
                let o = c * 8;
                let ql_lo = _mm_loadl_epi64(ql.add(o) as *const __m128i);
                let ql_hi = _mm_loadl_epi64(ql.add(32 + o) as *const __m128i);
                let qh8 = _mm_loadl_epi64(qh.add(o) as *const __m128i);
                let lo_a = _mm_and_si128(ql_lo, maskf);
                let lo_b = _mm_and_si128(ql_hi, maskf);
                let hi_a = _mm_and_si128(_mm_srli_epi16(ql_lo, 4), maskf);
                let hi_b = _mm_and_si128(_mm_srli_epi16(ql_hi, 4), maskf);
                let q1 = _mm_or_si128(lo_a, _mm_slli_epi16(_mm_and_si128(qh8, mask3), 4));
                let q2 = _mm_or_si128(
                    lo_b,
                    _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh8, 2), mask3), 4),
                );
                let q3 = _mm_or_si128(
                    hi_a,
                    _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh8, 4), mask3), 4),
                );
                let q4 = _mm_or_si128(
                    hi_b,
                    _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh8, 6), mask3), 4),
                );
                let is = o / 16; // konstan untuk 8 lane
                let ds0 = d * *sc.add(is) as i8 as f32;
                let ds1 = d * *sc.add(is + 2) as i8 as f32;
                let ds2 = d * *sc.add(is + 4) as i8 as f32;
                let ds3 = d * *sc.add(is + 6) as i8 as f32;
                for (q, ds, off) in [
                    (q1, ds0, 0usize),
                    (q2, ds1, 32),
                    (q3, ds2, 64),
                    (q4, ds3, 96),
                ] {
                    let v = _mm256_sub_epi32(x8_u8(q), _mm256_set1_epi32(32));
                    let f = _mm256_mul_ps(_mm256_cvtepi32_ps(v), _mm256_set1_ps(ds));
                    _mm256_storeu_ps(y.add(h * 128 + off + o), f);
                }
            }
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q8_k_row(src: &[u8], out: &mut [f32], nb: usize) {
    const BB: usize = 292;
    for b in 0..nb {
        let blk = src.as_ptr().add(b * BB);
        let d = _mm256_set1_ps(f32::from_le_bytes([
            *blk,
            *blk.add(1),
            *blk.add(2),
            *blk.add(3),
        ]));
        let y = out.as_mut_ptr().add(b * 256);
        for c in 0..8 {
            let q = _mm256_loadu_si256(blk.add(4 + c * 32) as *const __m256i);
            for (k, lane) in empat_i8(q).into_iter().enumerate() {
                let f = _mm256_cvtepi32_ps(lane);
                _mm256_storeu_ps(y.add(c * 32 + k * 8), _mm256_mul_ps(f, d));
            }
        }
    }
}
