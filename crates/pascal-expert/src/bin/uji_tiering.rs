//! Simulasi beban kerja dua pola untuk mengukur hit-rate dan latensi per tier
//! `ExpertStore` (DoD T4.2: expert miss < 15 % di chat, < 30 % di coding agent).
//!
//! Pola 1 — **chat**: 64 expert, distribusi Zipf (s = 1,1) → working set kecil,
//! ekor panjang jarang tersentuh. Pola 2 — **coding agent**: 256 expert,
//! distribusi hampir seragam (s = 0,25) → working set besar, skew rendah.
//! Masing-masing 10.000 akses, seed tetap sehingga hasil dapat diulang.
//!
//! Jalankan: `cargo run -p pascal-expert --release --bin uji_tiering`

use pascal_expert::{ExpertId, ExpertStore, KonfigurasiStore, Lokasi};

/// Jumlah akses per pola beban kerja.
const N_AKSES: usize = 10_000;
/// Ukuran satu expert (byte) — kelipatan granularitas 2 MiB `.pskv`, kira-kira
/// satu irisan expert Q4_K pada lapisan lebar (2 MiB = 1 granula).
const UKURAN_EXPERT: u64 = 2 * 1024 * 1024;

/// Satu skenario beban kerja.
struct Skenario {
    nama: &'static str,
    jumlah_expert: u16,
    /// Eksponen Zipf; 1,1 = sangat skewed (chat), 0,25 = hampir seragam.
    eksponen: f64,
}

/// Hitung tabel probabilitas Zipf ternormalisasi untuk `n` expert.
fn distribusi_zipf(n: u16, eksponen: f64) -> Vec<f64> {
    let mut p: Vec<f64> = (1..=n).map(|k| 1.0 / (k as f64).powf(eksponen)).collect();
    let total: f64 = p.iter().sum();
    for v in p.iter_mut() {
        *v /= total;
    }
    p
}

/// Pembangkit acak splitmix64 deterministik — tanpa dependensi eksternal.
struct Acak(u64);

impl Acak {
    fn berikut(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    /// Bilangan pecahan pada [0, 1).
    fn pecahan(&mut self) -> f64 {
        (self.berikut() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Sampel indeks sesuai tabel kumulatif.
    fn sampel(&mut self, kumulatif: &[f64]) -> u16 {
        let x = self.pecahan();
        match kumulatif.binary_search_by(|v| v.partial_cmp(&x).unwrap()) {
            Ok(i) => i as u16,
            Err(i) => i.min(kumulatif.len() - 1) as u16,
        }
    }
}

fn kumulatif(p: &[f64]) -> Vec<f64> {
    let mut acc = 0.0;
    let mut out = Vec::with_capacity(p.len());
    for v in p {
        acc += v;
        out.push(acc);
    }
    out
}

fn jalankan(
    skenario: &Skenario,
    seed: u64,
) -> (
    pascal_expert::Statistik,
    [pascal_expert::LatensiTier; 5],
    String,
) {
    let dir = std::env::temp_dir().join(format!("uji-tiering-{}", skenario.nama.replace(' ', "-")));
    let _ = std::fs::create_dir_all(&dir);
    // Anggaran kecil: Tier 1 = 8 MiB, zram = 16 MiB. Cukup untuk beberapa
    // puluh expert, sehingga eviction benar-benar terjadi pada N=10.000.
    let konf = KonfigurasiStore {
        vram_bytes: 0, // diukur tanpa GPU; lihat mode_vram() di luar
        ram_bytes: 8 * 1024 * 1024,
        zram_bytes: 16 * 1024 * 1024,
        nvme_dir: dir.clone(),
        // 256 expert × 2 MiB = 512 MiB; 768 MiB memberi ruang kepala.
        nvme_bytes: 768 * 1024 * 1024,
        kapasitas: 1024,
        seed,
        gpu: false,
        detik_half: pascal_expert::DETIK_HALF_BAWAAN,
    };
    let mut store = ExpertStore::new(konf).expect("store");

    let p = distribusi_zipf(skenario.jumlah_expert, skenario.eksponen);
    let k = kumulatif(&p);
    for e in 0..skenario.jumlah_expert {
        store
            .daftarkan(ExpertId::baru(0, e), UKURAN_EXPERT, Lokasi::Nvme)
            .expect("daftar expert");
        let isi = vec![(e as u8).wrapping_mul(7); UKURAN_EXPERT as usize];
        store
            .salin_masuk(ExpertId::baru(0, e), &isi)
            .expect("salin expert");
    }

    let mut acak = Acak(seed ^ 0xABCD_1234);
    let total = N_AKSES as u64;
    let mut pemanasan = 0u64;
    for _ in 0..N_AKSES {
        let e = if pemanasan < total / 10 {
            pemanasan += 1;
            // Fase pemanasan: kuartal teratas distribusi saja, meniru prompt
            // chat yang menyentuh spektrum expert paling umum lebih dulu.
            ((pemanasan as u16) % (skenario.jumlah_expert / 4).max(1)) as u16
        } else {
            acak.sampel(&k)
        };
        let _ = store.ambil(ExpertId::baru(0, e));
    }
    store.log_hit_rate();
    let s = store.statistik();
    let tier = store.latensi_per_tier();
    let json = store.to_json();
    let _ = std::fs::remove_dir_all(&dir);
    (s, tier, json)
}

/// Logger minimal agar [`ExpertStore::log_hit_rate`] benar-benar tercetak
/// tanpa menambah dependensi runtime ke crate ini.
struct LoggerSederhana;

impl log::Log for LoggerSederhana {
    fn enabled(&self, _: &log::Metadata) -> bool {
        true
    }

    fn log(&self, record: &log::Record) {
        println!("[{}] {}", record.level(), record.args());
    }

    fn flush(&self) {}
}

static LOGGER: LoggerSederhana = LoggerSederhana;

fn main() {
    let _ = log::set_logger(&LOGGER).map(|()| log::set_max_level(log::LevelFilter::Info));
    let seed = 0x5EED_2026u64;
    println!("# Uji tiering ExpertStore (T4.2)");
    println!();
    println!(
        "N = {} akses per pola, seed = 0x{:X}, ukuran expert = {} KiB, \
         tier VRAM diukur terpisah (tanpa GPU), Tier 1 = 8 MiB, Tier 2 = 16 MiB",
        N_AKSES,
        seed,
        UKURAN_EXPERT / 1024
    );

    let skenario = [
        Skenario {
            nama: "chat (Zipf s=1.1, 64 expert)",
            jumlah_expert: 64,
            eksponen: 1.1,
        },
        Skenario {
            nama: "coding agent (Zipf s=0.25, 256 expert)",
            jumlah_expert: 256,
            eksponen: 0.25,
        },
    ];

    let mut baris = Vec::new();
    for (i, sk) in skenario.iter().enumerate() {
        let (s, tier, json) = jalankan(sk, seed.wrapping_add(i as u64));
        baris.push((sk.nama, s, tier, json));
    }

    println!();
    println!("## Hit-rate per pola");
    println!();
    println!("| Pola | hit_vram | hit_ram | hit_zram | hit_nvme | miss | hit_rate | expert_miss | evict |");
    println!("| --- | --- | --- | --- | --- | --- | --- | --- | --- |");
    for (nama, s, _, _) in &baris {
        println!(
            "| {} | {} | {} | {} | {} | {} | {:.2} % | {:.2} % | {} |",
            nama,
            s.hit_vram,
            s.hit_ram,
            s.hit_zram,
            s.hit_nvme,
            s.miss,
            s.hit_rate() * 100.0,
            s.expert_miss_pct(),
            s.evict
        );
    }

    println!();
    println!("## Latensi per tier (µs)");
    println!();
    println!("| Pola | tier | n | p50 | p95 |");
    println!("| --- | --- | --- | --- | --- |");
    for (nama, _, tier, _) in &baris {
        for t in tier.iter() {
            if t.n == 0 {
                continue;
            }
            println!(
                "| {} | {} | {} | {} | {} |",
                nama, t.nama, t.n, t.p50_us, t.p95_us
            );
        }
    }

    println!();
    println!("## Gabungan");
    println!();
    println!("| Pola | total | p50 | p95 | bytes_ram | bytes_zram | bytes_nvme |");
    println!("| --- | --- | --- | --- | --- | --- | --- |");
    for (nama, s, _, _) in &baris {
        println!(
            "| {} | {} | {} | {} | {} | {} | {} |",
            nama,
            s.total,
            s.latency_us_p50,
            s.latency_us_p95,
            s.bytes_ram,
            s.bytes_zram,
            s.bytes_nvme
        );
    }

    println!();
    println!();
    for (nama, _, _, json) in &baris {
        println!("json {}: {}", nama, json);
    }
    println!();
    for (nama, s, _, _) in &baris {
        let lolos = if nama.contains("chat") {
            s.expert_miss_pct() < 15.0
        } else {
            s.expert_miss_pct() < 30.0
        };
        println!(
            "DoD {}: expert_miss {:.2} % → {}",
            nama,
            s.expert_miss_pct(),
            if lolos { "LULUS" } else { "GAGAL" }
        );
    }
}
