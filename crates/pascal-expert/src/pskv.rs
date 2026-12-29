//! Format file cache expert `.pskv` (Tier 3, NVMe).
//!
//! Tata letak:
//!
//! ```text
//! offset 0        : header 4096 byte
//!                   [0..4)   magic "PSKV"
//!                   [4..8)   versi u32 (= 1)
//!                   [8..12)  jumlah entri u32
//!                   [12..16) ukuran entri u32 (= 32)
//!                   [16..24) offset tabel u64 (= 4096)
//!                   [24..32) alignment data u64 (= 2 MiB)
//!                   [32..36) crc32 header[0..32)
//! offset 4096     : tabel entri, 32 byte per expert:
//!                   layer u16 | expert u16 | ukuran u64 | offset data u64
//!                   | crc32 data u32 | 8 byte cadangan
//! offset 2 MiB    : data expert, setiap blok disejajarkan 2 MiB
//! ```
//!
//! Alignment 2 MiB = granule VMM P4000, sehingga blok bisa dipetakan langsung
//! ke VRAM tanpa copy parsial. `crc32` per expert adalah CRC-32 IEEE atas isi
//! blok; dipakai saat promosi dari NVMe untuk mendeteksi file rusak.

use std::io::{Seek, SeekFrom, Write};

/// Magic header `.pskv`.
pub const MAGIC: [u8; 4] = *b"PSKV";
/// Versi format yang ditulis.
pub const VERSI: u32 = 1;
/// Ukuran header (byte).
pub const UKURAN_HEADER: u64 = 4096;
/// Ukuran satu entri tabel (byte).
pub const UKURAN_ENTRI: u64 = 32;
/// Offset awal area data; sama dengan alignment blok (2 MiB).
pub const MULAI_DATA: u64 = 2 * 1024 * 1024;
/// Alignment setiap blok data di dalam file.
pub const ALIGN_DATA: u64 = 2 * 1024 * 1024;

const TBL_CRC32: [u32; 256] = tabel_crc32();

const fn tabel_crc32() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}

/// CRC-32 IEEE (polinomial 0xEDB88320) — dipakai untuk checksum header dan data.
pub fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c = TBL_CRC32[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    c ^ 0xFFFF_FFFF
}

/// Header `.pskv`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeaderPskv {
    /// Versi format.
    pub versi: u32,
    /// Jumlah entri valid di tabel.
    pub jumlah_entri: u32,
}

impl HeaderPskv {
    /// Serialisasi header 4096 byte (sisa byte diisi nol).
    pub fn ke_bytes(&self) -> [u8; UKURAN_HEADER as usize] {
        let mut b = [0u8; UKURAN_HEADER as usize];
        b[0..4].copy_from_slice(&MAGIC);
        b[4..8].copy_from_slice(&self.versi.to_le_bytes());
        b[8..12].copy_from_slice(&self.jumlah_entri.to_le_bytes());
        b[12..16].copy_from_slice(&(UKURAN_ENTRI as u32).to_le_bytes());
        b[16..24].copy_from_slice(&UKURAN_HEADER.to_le_bytes());
        b[24..32].copy_from_slice(&ALIGN_DATA.to_le_bytes());
        let crc = crc32(&b[0..32]);
        b[32..36].copy_from_slice(&crc.to_le_bytes());
        b
    }

    /// Tulis header ke file pada offset 0.
    pub fn tulis<W: Write + Seek>(&self, f: &mut W) -> std::io::Result<()> {
        f.seek(SeekFrom::Start(0))?;
        f.write_all(&self.ke_bytes())
    }
}

/// Satu entri tabel `.pskv` untuk satu expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntriPskv {
    /// Lapisan tempat expert berada.
    pub layer: u16,
    /// Indeks expert di lapisan.
    pub expert: u16,
    /// Ukuran asli (byte, belum dibulatkan).
    pub ukuran: u64,
    /// Offset blok data di dalam file (selalu kelipatan [`ALIGN_DATA`]).
    pub offset: u64,
    /// CRC-32 isi blok sepanjang `ukuran` byte.
    pub crc32: u32,
}

impl EntriPskv {
    /// Serialisasi 32 byte.
    pub fn ke_bytes(&self) -> [u8; UKURAN_ENTRI as usize] {
        let mut b = [0u8; UKURAN_ENTRI as usize];
        b[0..2].copy_from_slice(&self.layer.to_le_bytes());
        b[2..4].copy_from_slice(&self.expert.to_le_bytes());
        b[4..12].copy_from_slice(&self.ukuran.to_le_bytes());
        b[12..20].copy_from_slice(&self.offset.to_le_bytes());
        b[20..24].copy_from_slice(&self.crc32.to_le_bytes());
        b
    }

    /// Offset tempat entri ini ditulis di dalam tabel.
    pub fn posisi_tabel(indeks: usize) -> u64 {
        UKURAN_HEADER + indeks as u64 * UKURAN_ENTRI
    }
}

#[cfg(test)]
mod uji {
    use super::*;

    #[test]
    fn crc32_nilai_rujukan() {
        // Nilai baku: CRC-32("123456789") = 0xCBF43926.
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn header_bolak_balik() {
        let h = HeaderPskv {
            versi: VERSI,
            jumlah_entri: 42,
        };
        let b = h.ke_bytes();
        assert_eq!(&b[0..4], b"PSKV");
        assert_eq!(u32::from_le_bytes(b[4..8].try_into().unwrap()), VERSI);
        assert_eq!(u32::from_le_bytes(b[8..12].try_into().unwrap()), 42);
        assert_eq!(
            u32::from_le_bytes(b[32..36].try_into().unwrap()),
            crc32(&b[0..32])
        );
    }

    #[test]
    fn entri_32_byte() {
        let e = EntriPskv {
            layer: 3,
            expert: 500,
            ukuran: 1234,
            offset: MULAI_DATA,
            crc32: 0xDEAD_BEEF,
        };
        let b = e.ke_bytes();
        assert_eq!(b.len(), UKURAN_ENTRI as usize);
        assert_eq!(u16::from_le_bytes(b[0..2].try_into().unwrap()), 3);
        assert_eq!(
            u64::from_le_bytes(b[12..20].try_into().unwrap()),
            MULAI_DATA
        );
        assert_eq!(EntriPskv::posisi_tabel(0), UKURAN_HEADER);
    }
}
