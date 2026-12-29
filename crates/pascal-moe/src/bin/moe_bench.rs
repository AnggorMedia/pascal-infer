//! Pengukur angka nyata untuk `bench/RESULTS-moe.md`.
//!
//! Mencetak waktu buka model, waktu forward token pertama, dan jumlah RAM yang
//! dipakai proses. Kegagalan forward **tidak** membuat program panik: pesan
//! error dicetak apa adanya supaya keterbatasan dtype terdokumentasi jujur.
//!
//! Pemakaian: `moe_bench <model.gguf> [n_token] [sampai_layer]`

use std::path::Path;
use std::time::Instant;

use pascal_moe::Qwen2Moe;
use pascal_models::dense::KvCache;

fn ram_kb() -> u64 {
    let teks = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for baris in teks.lines() {
        if let Some(sisa) = baris.strip_prefix("VmRSS:") {
            return sisa
                .trim()
                .trim_end_matches(" kB")
                .trim()
                .parse()
                .unwrap_or(0);
        }
    }
    0
}

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next() else {
        eprintln!("pemakaian: moe_bench <model.gguf> [n_token] [sampai_layer]");
        std::process::exit(2);
    };
    let n_token: usize = args.next().map(|v| v.parse().unwrap_or(1)).unwrap_or(1);
    let sampai_layer: Option<usize> = args.next().and_then(|v| v.parse().ok());

    let awal = Instant::now();
    let moe = match Qwen2Moe::open(Path::new(&path)) {
        Ok(m) => m,
        Err(e) => {
            println!("gagal_buka: {e}");
            return;
        }
    };
    let waktu_buka = awal.elapsed().as_secs_f64();
    let cfg = moe.konfigurasi();
    println!("arch            : {}", cfg.arch);
    println!("layer           : {}", cfg.n_layers);
    println!("n_embd          : {}", cfg.n_embd);
    println!("n_expert        : {} (dipakai {})", cfg.n_expert, cfg.n_expert_used);
    println!("n_ff_expert     : {}", cfg.n_ff_expert);
    println!("n_ff_shexp      : {:?}", cfg.n_ff_shexp);
    println!("gating          : {:?}", cfg.gating);
    println!("vocab           : {}", moe.n_vocab());
    println!("buka_detik      : {waktu_buka:.3}");
    println!("ram_setelah_buka: {} MiB", ram_kb() / 1024);

    let tokens: Vec<u32> = (1..=n_token as u32).collect();
    let mut kv = KvCache::new(&cfg.dense_view(), n_token + 2);
    let awal = Instant::now();
    let hasil = match sampai_layer {
        Some(n) => moe.forward_hidden(&tokens, &mut kv, 0, n).map(|v| v.len()),
        None => moe.forward(&tokens, &mut kv, 0, false).map(|v| v.len()),
    };
    let waktu = awal.elapsed().as_secs_f64();
    match hasil {
        Ok(n) => {
            println!("forward_ok      : {n} nilai");
            println!("forward_detik   : {waktu:.3}");
        }
        Err(e) => {
            println!("forward_gagal   : {e}");
            println!("forward_detik   : {waktu:.3}");
        }
    }
    println!("ram_puncak      : {} MiB", ram_kb() / 1024);
}
