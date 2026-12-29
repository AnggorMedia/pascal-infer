//! Kesalahan `ExpertStore`.

use crate::Lokasi;
use std::fmt;

/// Kesalahan yang bisa muncul dari `ExpertStore`.
#[derive(Debug)]
pub enum StoreError {
    /// Expert belum pernah didaftarkan.
    TidakTerdaftar,
    /// Expert sudah terdaftar sebelumnya.
    SudahTerdaftar,
    /// Ukuran 0 byte ditolak.
    UkuranNol,
    /// Tier tujuan tidak punya ruang untuk blok sebesar ini.
    KapasitasPenuh {
        /// Tier yang penuh.
        lokasi: Lokasi,
        /// Byte yang diminta.
        diminta: u64,
        /// Byte yang masih bebas.
        tersisa: u64,
    },
    /// Kapasitas `ExpertStore` (jumlah expert) habis.
    KapasitasTerlampaui {
        /// Batas jumlah expert dari konfigurasi.
        kapasitas: usize,
    },
    /// Gagal menyiapkan file `.pskv`.
    Nvme {
        /// Pesan kesalahan sistem.
        pesan: String,
    },
    /// Gagal menyiapkan buffer host / `mlock`.
    Memori {
        /// Pesan kesalahan sistem.
        pesan: String,
    },
    /// Codec kompresi gagal.
    Kompresi {
        /// Pesan kesalahan.
        pesan: String,
    },
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StoreError::TidakTerdaftar => write!(f, "expert belum terdaftar di store"),
            StoreError::SudahTerdaftar => write!(f, "expert sudah terdaftar di store"),
            StoreError::UkuranNol => write!(f, "ukuran expert tidak boleh 0 byte"),
            StoreError::KapasitasPenuh {
                lokasi,
                diminta,
                tersisa,
            } => write!(
                f,
                "tier {} penuh: butuh {} byte, tersisa {} byte",
                lokasi.as_str(),
                diminta,
                tersisa
            ),
            StoreError::KapasitasTerlampaui { kapasitas } => {
                write!(f, "kapasitas store terlampaui: batas {} expert", kapasitas)
            }
            StoreError::Nvme { pesan } => write!(f, "gagal menyiapkan cache NVMe: {pesan}"),
            StoreError::Memori { pesan } => write!(f, "gagal menyiapkan buffer host: {pesan}"),
            StoreError::Kompresi { pesan } => write!(f, "kompresi zram gagal: {pesan}"),
        }
    }
}

impl std::error::Error for StoreError {}
