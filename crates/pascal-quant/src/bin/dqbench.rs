//! Bench throughput dequantisasi per tipe (MB/s data terkuantisasi → f32).
//!
//! Pemakaian:
//!     dqbench [iterasi] [--scalar]
//!
//! Tanpa argumen: 3 iterasi, jalur tercepat yang tersedia. `--scalar` memaksa
//! jalur skalar supaya bisa dibandingkan langsung.

use std::hint::black_box;
use std::time::Instant;

use pascal_gguf::GgmlType;
use pascal_quant::{dequant_to_f32, dequant_to_f32_scalar};

/// Tipe yang diukur, urut dari yang paling sering muncul di model Q4_K_M.
const TIPE: [GgmlType; 10] = [
    GgmlType::Q4K,
    GgmlType::Q6K,
    GgmlType::Q5K,
    GgmlType::Q8_0,
    GgmlType::Q4_0,
    GgmlType::Q5_0,
    GgmlType::Q8K,
    GgmlType::BF16,
    GgmlType::F16,
    GgmlType::F32,
];

/// Jumlah blok per percobaan; cukup besar agar biaya timing terabaikan.
const BLOK: usize = 4096;

fn nama(dtype: GgmlType) -> &'static str {
    match dtype {
        GgmlType::F32 => "F32",
        GgmlType::F16 => "F16",
        GgmlType::BF16 => "BF16",
        GgmlType::Q4_0 => "Q4_0",
        GgmlType::Q5_0 => "Q5_0",
        GgmlType::Q8_0 => "Q8_0",
        GgmlType::Q4K => "Q4_K",
        GgmlType::Q5K => "Q5_K",
        GgmlType::Q6K => "Q6_K",
        GgmlType::Q8K => "Q8_K",
        other => panic!("tipe {other:?} tidak diukur"),
    }
}

/// Isi buffer dengan pola deterministik (nilai biner apa pun sah untuk timing).
fn isi_pola(buf: &mut [u8]) {
    let mut state = 0x243F_6A88_85A3_08D3u64;
    for b in buf.iter_mut() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *b = (state >> 40) as u8;
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let skalar = args.iter().any(|a| a == "--scalar");
    let iterasi: usize = args
        .iter()
        .find_map(|a| a.parse::<usize>().ok())
        .unwrap_or(3);

    println!(
        "dqbench — {BLOK} blok/tipe, {iterasi} iterasi, jalur {}",
        if skalar {
            "skalar"
        } else {
            "otomatis (AVX2 bila ada)"
        }
    );
    println!(
        "{:>6} {:>10} {:>12} {:>12} {:>10}",
        "tipe", "byte/blok", "MB/s", "elemen/blok", "ns/blok"
    );

    for dtype in TIPE {
        let (elem, byte) = dtype.block();
        let (elem, byte) = (elem as usize, byte as usize);
        let n = elem * BLOK;
        let mut src = vec![0u8; byte * BLOK];
        isi_pola(&mut src);
        let mut out = vec![0f32; n];

        // Satu pemanasan supaya halaman memori & cache sudah tersentuh.
        let _ = dequant_to_f32(dtype, &src, n, &mut out);

        let mut terbaik = f64::MAX;
        for _ in 0..iterasi {
            let t0 = Instant::now();
            if skalar {
                dequant_to_f32_scalar(dtype, &src, n, &mut out).expect("ukuran sudah benar");
            } else {
                dequant_to_f32(dtype, &src, n, &mut out).expect("ukuran sudah benar");
            }
            let dt = t0.elapsed().as_secs_f64();
            black_box(&out);
            terbaik = terbaik.min(dt);
        }

        let mb = (byte * BLOK) as f64 / (1024.0 * 1024.0);
        println!(
            "{:>6} {:>10} {:>12.1} {:>12} {:>10.1}",
            nama(dtype),
            byte,
            mb / terbaik,
            elem,
            terbaik / BLOK as f64 * 1e9
        );
    }
}
