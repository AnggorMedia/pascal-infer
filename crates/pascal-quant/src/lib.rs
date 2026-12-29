//! Dequantisasi bobot kuantisasi GGUF ke `f32`, plus dot-product K-quant × Q8_K.
//!
//! Rumus diambil apa adanya dari `ggml-quants.c` llama.cpp supaya hasilnya
//! identik dengan referensi: offset -8 pada Q4_0, offset -16 pada Q5_0,
//! offset -32 pada Q6_K, skala `d`/`dmin` pada K-quant, dan pemecahan
//! skala/min 6-bit lewat `get_scale_min_k4`.
//!
//! Dua jalur tersedia:
//!
//! * [`dequant_to_f32_scalar`] — acuan; hasil sama di semua arsitektur.
//! * [`dequant_to_f32`] — memakai AVX2 (`avx2`+`fma`+`f16c`) bila CPU
//!   mendukung (dideteksi saat runtime), selain itu jatuh ke jalur skalar.

#[cfg(target_arch = "x86_64")]
mod avx2;
mod dot;
mod scalar;
mod tables;

pub use dot::{
    vec_dot_q4k_q8k, vec_dot_q6k_q8k, Q4K_BLOCK_BYTES, Q6K_BLOCK_BYTES, Q8K_BLOCK_BYTES,
};
pub use pascal_gguf::GgmlType;
pub use scalar::{bf16_to_f32, f16_to_f32};

/// Kegagalan dequantisasi.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantError {
    /// Tipe ggml ini belum punya kernel (lihat [`didukung`]).
    Unsupported(GgmlType),
    /// `n` bukan kelipatan jumlah elemen per blok tipe ini.
    NotBlockAligned { n: usize, elem_per_block: usize },
    /// Buffer sumber lebih pendek dari jumlah byte blok yang dibutuhkan.
    SrcTooShort { need: usize, have: usize },
    /// Buffer tujuan lebih pendek dari `n` elemen.
    OutTooShort { need: usize, have: usize },
}

impl std::fmt::Display for QuantError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported(t) => write!(f, "tipe {t:?} belum didukung kernel dequant"),
            Self::NotBlockAligned { n, elem_per_block } => write!(
                f,
                "jumlah elemen {n} bukan kelipatan {elem_per_block} (ukuran blok)"
            ),
            Self::SrcTooShort { need, have } => {
                write!(f, "sumber kurang: butuh {need} byte, tersedia {have}")
            }
            Self::OutTooShort { need, have } => {
                write!(f, "tujuan kurang: butuh {need} elemen, tersedia {have}")
            }
        }
    }
}

impl std::error::Error for QuantError {}

/// Tipe yang sudah punya kernel dequant.
pub fn didukung(dtype: GgmlType) -> bool {
    matches!(
        dtype,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::BF16
            | GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Q8_0
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Q8K
            | GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::IQ2S
            | GgmlType::IQ3S
            | GgmlType::IQ4XS
            | GgmlType::IQ2XXS
            | GgmlType::IQ2XS
            | GgmlType::IQ3XXS
            | GgmlType::IQ1M
    )
}

/// Periksa kesesuaian tipe, ukuran sumber, dan ukuran tujuan.
///
/// Mengembalikan jumlah blok yang akan diproses.
pub(crate) fn validate(
    dtype: GgmlType,
    src: &[u8],
    n: usize,
    out: &[f32],
) -> Result<usize, QuantError> {
    if !didukung(dtype) {
        return Err(QuantError::Unsupported(dtype));
    }
    let (be, bb) = dtype.block();
    let (be, bb) = (be as usize, bb as usize);
    if n % be != 0 {
        return Err(QuantError::NotBlockAligned {
            n,
            elem_per_block: be,
        });
    }
    let nb = n / be;
    let need = nb * bb;
    if src.len() < need {
        return Err(QuantError::SrcTooShort {
            need,
            have: src.len(),
        });
    }
    if out.len() < n {
        return Err(QuantError::OutTooShort {
            need: n,
            have: out.len(),
        });
    }
    Ok(nb)
}

/// Dequantisasi `n` elemen dari `src` ke `out`, memakai jalur tercepat yang
/// tersedia di CPU ini (AVX2 bila ada, selain itu skalar).
pub fn dequant_to_f32(
    dtype: GgmlType,
    src: &[u8],
    n: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    validate(dtype, src, n, out)?;
    #[cfg(target_arch = "x86_64")]
    {
        if avx2::tersedia() {
            // SAFETY: `avx2::tersedia` memastikan avx2+fma+f16c ada di CPU ini.
            unsafe { avx2::dequant(dtype, src, n, out) };
            return Ok(());
        }
    }
    scalar::dequant(dtype, src, n, out)
}

/// Dequantisasi jalur skalar — acuan pembanding untuk jalur AVX2.
pub fn dequant_to_f32_scalar(
    dtype: GgmlType,
    src: &[u8],
    n: usize,
    out: &mut [f32],
) -> Result<(), QuantError> {
    scalar::dequant(dtype, src, n, out)
}

/// Apakah CPU ini punya avx2+fma+f16c sehingga jalur vektor dipakai.
pub fn cpu_has_simd() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        avx2::tersedia()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blok_kosong(dtype: GgmlType, nblok: usize) -> (Vec<u8>, usize) {
        let (be, bb) = dtype.block();
        (vec![0u8; bb as usize * nblok], be as usize * nblok)
    }

    #[test]
    fn f16_dan_bf16_dasar() {
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert_eq!(bf16_to_f32(0x4000), 2.0);
    }

    #[test]
    fn q8_0_tepat() {
        let (mut src, n) = blok_kosong(GgmlType::Q8_0, 1);
        src[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        for j in 0..32 {
            src[2 + j] = j as u8;
        }
        let mut out = vec![0f32; n];
        dequant_to_f32(GgmlType::Q8_0, &src, n, &mut out).unwrap();
        for j in 0..32 {
            assert_eq!(out[j], j as i8 as f32);
        }
    }

    #[test]
    fn q4_0_offset_delapan() {
        let (mut src, n) = blok_kosong(GgmlType::Q4_0, 1);
        src[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        src[2] = 0xF0; // low nibble 0 -> -8, high nibble 15 -> +7
        let mut out = vec![0f32; n];
        dequant_to_f32(GgmlType::Q4_0, &src, n, &mut out).unwrap();
        assert_eq!(out[0], -8.0);
        assert_eq!(out[16], 7.0);
    }

    #[test]
    fn toleransi_ukuran() {
        let src = vec![0u8; 8];
        let mut out = vec![0f32; 4];
        let e = dequant_to_f32(GgmlType::Q4K, &src, 256, &mut out).unwrap_err();
        assert_eq!(e, QuantError::SrcTooShort { need: 144, have: 8 });
        let e = dequant_to_f32(GgmlType::F32, &src[..4], 2, &mut out).unwrap_err();
        assert_eq!(e, QuantError::SrcTooShort { need: 8, have: 4 });
        let e = dequant_to_f32(GgmlType::Q4K, &src, 200, &mut out).unwrap_err();
        assert_eq!(
            e,
            QuantError::NotBlockAligned {
                n: 200,
                elem_per_block: 256
            }
        );
    }

    #[test]
    fn avx2_sama_dengan_skalar() {
        // Byte acak deterministik; `d`/`dmin` diisi f16 terbatas supaya tidak inf/nan.
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut prng = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as u8
        };
        for dtype in [
            GgmlType::Q4_0,
            GgmlType::Q5_0,
            GgmlType::Q8_0,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::Q8K,
            GgmlType::Q2K,
            GgmlType::Q3K,
            GgmlType::IQ2S,
            GgmlType::IQ3S,
            GgmlType::IQ4XS,
        ] {
            let (be, bb) = dtype.block();
            let (be, bb) = (be as usize, bb as usize);
            let nblok = 5;
            let mut src: Vec<u8> = (0..bb * nblok).map(|_| prng()).collect();
            for b in 0..nblok {
                let o = b * bb;
                match dtype {
                    GgmlType::Q6K => {
                        src[o + 208..o + 210].copy_from_slice(&0x3400u16.to_le_bytes())
                    }
                    GgmlType::Q8K => src[o..o + 4].copy_from_slice(&1.5f32.to_le_bytes()),
                    GgmlType::Q4K | GgmlType::Q5K => {
                        src[o..o + 2].copy_from_slice(&0x3000u16.to_le_bytes());
                        src[o + 2..o + 4].copy_from_slice(&0x2C00u16.to_le_bytes());
                    }
                    _ => src[o..o + 2].copy_from_slice(&0x3400u16.to_le_bytes()),
                }
            }
            let n = be * nblok;
            let mut a = vec![0f32; n];
            let mut b = vec![0f32; n];
            dequant_to_f32_scalar(dtype, &src, n, &mut a).unwrap();
            dequant_to_f32(dtype, &src, n, &mut b).unwrap();
            for i in 0..n {
                let skala = a[i].abs().max(1.0);
                assert!(
                    (a[i] - b[i]).abs() <= 1e-6 * skala,
                    "{dtype:?} elemen {i}: skalar {} vs vektor {}",
                    a[i],
                    b[i]
                );
            }
        }
    }
}
