//! Kebijakan eviction: **LRU + LFU dengan peluruhan (aging)**.
//!
//! Skor satu expert:
//!
//! ```text
//! skor = frekuensi * 2^(-umur_detik / detik_half)
//! ```
//!
//! `frekuensi` dinaikkan 1 setiap akses dan diluruhkan secara eksponensial
//! terhadap waktu. Efeknya:
//!
//! * **LFU** — expert yang sering dipakai punya `frekuensi` besar sehingga
//!   bertahan; expert yang jarang dipakai cepat turun skornya.
//! * **LRU** — karena `frekuensi` juga diluruhkan, expert yang lama tidak
//!   disentuh kehilangan skornya walau dulu sangat sering dipakai. Tanpa
//!   peluruhan, LFU murni akan "terkunci" pada expert populer di awal
//!   (cache pollution klasik); peluruhan inilah yang menyelesaikannya.
//! * `detik_half` = 60 detik bawaan: setelah 60 detik tanpa akses, bobot
//!   historisnya tinggal separuh. Untuk beban chat (working set kecil tapi
//!   bergeser cepat) nilai kecil lebih baik; untuk coding agent (working set
//!   besar, pergeseran lambat) nilai besar lebih baik.
//!
//! Pemilihan korban = skor **terkecil**. Seri diputus oleh
//! [`jitter`] yang deterministik terhadap `(seed, expert_id)` sehingga
//! simulasi bisa diulang persis dengan seed yang sama.

/// Half-life bawaan peluruhan frekuensi (detik).
pub const DETIK_HALF_BAWAAN: f64 = 60.0;

/// Keadaan kebijakan satu expert.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EntriKebijakan {
    /// Frekuensi terluruh (bukan hitungan mentah) — inti skor LFU.
    pub frekuensi: f64,
    /// Waktu akses terakhir (milidetik, jam store).
    pub terakhir_akses_ms: u64,
    /// Hitungan akses mentah, hanya untuk diagnostik.
    pub jumlah_akses: u64,
}

impl EntriKebijakan {
    /// Catat satu akses pada `sekarang_ms`.
    ///
    /// Peluruhan dilakukan *saat akses*, bukan tiap tick: dengan begitu tidak
    /// ada biaya O(n) periodik dan hasilnya identik dengan peluruhan kontinu.
    pub fn sentuh(&mut self, sekarang_ms: u64, detik_half: f64) {
        let umur = sekarang_ms.saturating_sub(self.terakhir_akses_ms) as f64 / 1000.0;
        self.frekuensi = self.frekuensi * peluruh(umur, detik_half) + 1.0;
        self.terakhir_akses_ms = sekarang_ms;
        self.jumlah_akses += 1;
    }

    /// Skor kebijakan saat ini; makin kecil makin layak dibuang.
    pub fn skor(&self, sekarang_ms: u64, detik_half: f64) -> f64 {
        let umur = sekarang_ms.saturating_sub(self.terakhir_akses_ms) as f64 / 1000.0;
        self.frekuensi * peluruh(umur, detik_half)
    }
}

/// Faktor luruh `2^(-umur/detik_half)`.
pub fn peluruh(umur_detik: f64, detik_half: f64) -> f64 {
    let half = if detik_half > 1e-9 {
        detik_half
    } else {
        DETIK_HALF_BAWAAN
    };
    (-umur_detik / half * std::f64::consts::LN_2).exp()
}

/// Bilangan deterministik di `[0, 1)` dari `(seed, id)` — hanya pemutus seri.
pub fn jitter(seed: u64, id_mentah: u64) -> f64 {
    let mut x = seed ^ id_mentah.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x >> 11) as f64 / (1u64 << 53) as f64
}

#[cfg(test)]
mod uji {
    use super::*;

    #[test]
    fn frekuensi_tinggi_menang_pada_umur_sama() {
        let mut a = EntriKebijakan::default();
        let mut b = EntriKebijakan::default();
        for _ in 0..10 {
            a.sentuh(0, 60.0);
        }
        b.sentuh(0, 60.0);
        assert!(a.skor(0, 60.0) > b.skor(0, 60.0));
    }

    #[test]
    fn skor_meluruh_menjadi_setengah_setiap_half_life() {
        let mut a = EntriKebijakan::default();
        a.sentuh(0, 60.0);
        let s0 = a.skor(0, 60.0);
        let s1 = a.skor(60_000, 60.0);
        assert!((s1 / s0 - 0.5).abs() < 1e-12, "rasio {}", s1 / s0);
        let s2 = a.skor(120_000, 60.0);
        assert!((s2 / s0 - 0.25).abs() < 1e-12, "rasio {}", s2 / s0);
    }

    #[test]
    fn lfu_murni_akan_terkunci_tetapi_aging_membebaskannya() {
        // Expert lama sangat sering dipakai lalu ditinggalkan; expert baru
        // dipakai sekali. Dengan aging, expert baru menang.
        let mut lama = EntriKebijakan::default();
        for _ in 0..1000 {
            lama.sentuh(0, 60.0);
        }
        let mut baru = EntriKebijakan::default();
        baru.sentuh(600_000, 60.0); // 10 menit kemudian
        assert!(baru.skor(600_000, 60.0) > lama.skor(600_000, 60.0));
    }

    #[test]
    fn jitter_deterministik_per_seed() {
        let a = jitter(7, 42);
        assert_eq!(a, jitter(7, 42));
        assert!(a >= 0.0 && a < 1.0);
        assert_ne!(a, jitter(8, 42));
    }
}
