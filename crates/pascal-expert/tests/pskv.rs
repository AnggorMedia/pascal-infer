//! Uji format `.pskv` sesuai `docs/08-EXPERT-STORE-SPEC.md` §2: magic, versi,
//! tata letak header, ukuran entri, dan alignment data 2 MiB.

use pascal_expert::pskv::{EntriPskv, HeaderPskv, MAGIC, UKURAN_ENTRI, UKURAN_HEADER, VERSI};

fn u32_pada(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

fn u64_pada(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

/// Header: magic, versi, jumlah, ukuran entri, offset tabel, alignment, crc32.
#[test]
fn tata_letak_header_sesuai_spesifikasi() {
    let h = HeaderPskv {
        versi: VERSI,
        jumlah_entri: 7,
    };
    let b = h.ke_bytes();

    assert_eq!(b.len() as u64, UKURAN_HEADER, "header satu halaman 4096");
    assert_eq!(&b[0..4], &MAGIC, "magic PSKV di offset 0");
    assert_eq!(u32_pada(&b, 4), 1, "versi di offset 4");
    assert_eq!(u32_pada(&b, 8), 7, "jumlah entri di offset 8");
    assert_eq!(
        u32_pada(&b, 12) as u64,
        UKURAN_ENTRI,
        "ukuran entri di offset 12"
    );
    assert_eq!(u64_pada(&b, 16), UKURAN_HEADER, "offset tabel = 4096");
    assert_eq!(u64_pada(&b, 24), 2 * 1024 * 1024, "alignment data 2 MiB");
    assert_eq!(
        u32_pada(&b, 32),
        pascal_expert::crc32(&b[0..32]),
        "crc32 header"
    );
}

/// Entri: 32 byte, layer/expert/ukuran/offset/crc32 pada offset yang didokumentasikan.
#[test]
fn tata_letak_entri_sesuai_spesifikasi() {
    let e = EntriPskv {
        layer: 3,
        expert: 258,
        ukuran: 2 * 1024 * 1024,
        offset: 4 * 1024 * 1024,
        crc32: 0xDEAD_BEEF,
    };
    let b = e.ke_bytes();

    assert_eq!(b.len() as u64, UKURAN_ENTRI, "entri 32 byte");
    assert_eq!(u16::from_le_bytes(b[0..2].try_into().unwrap()), 3, "layer");
    assert_eq!(
        u16::from_le_bytes(b[2..4].try_into().unwrap()),
        258,
        "expert"
    );
    assert_eq!(u64_pada(&b, 4), 2 * 1024 * 1024, "ukuran di offset 4");
    assert_eq!(u64_pada(&b, 12), 4 * 1024 * 1024, "offset di offset 12");
    assert_eq!(u32_pada(&b, 20), 0xDEAD_BEEF, "crc32 entri di offset 20");
    assert_eq!(&b[24..32], &[0u8; 8], "sisa 8 byte cadangan nol");
}

/// Offset data expert pada berkas selalu kelipatan 2 MiB seperti yang
/// dijanjikan ke `VmmArena` (granula 2 MiB).
#[test]
fn offset_data_kelipatan_alignment() {
    let align = 2 * 1024 * 1024u64;
    for i in 0..8u64 {
        let offset = pascal_expert::pskv::MULAI_DATA + i * align;
        assert_eq!(offset % align, 0, "offset {offset} harus kelipatan 2 MiB");
    }
}
