//! `gguf-dump` — ringkasan berkas GGUF tanpa memuat data tensor.
//!
//! Pakai: `cargo run -p pascal-gguf --bin gguf_dump -- <berkas.gguf> [--tensors]`

use pascal_gguf::{Gguf, GgmlType};
use std::collections::HashMap;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = match args.next() {
        Some(p) => p,
        None => {
            eprintln!("pakai: gguf_dump <berkas.gguf> [--tensors]");
            std::process::exit(2);
        }
    };
    let show_tensors = args.any(|a| a == "--tensors");

    let t0 = std::time::Instant::now();
    let g = Gguf::open(&path)?;
    let parse_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("berkas          : {} ({:.2} GiB)", g.path().display(), g.file_size as f64 / (1u64 << 30) as f64);
    println!("gguf versi      : {}", g.version);
    println!("alignment       : {}", g.alignment);
    println!("data offset     : {} ({} byte header)", g.tensor_data_offset, g.tensor_data_offset);
    println!("tensor          : {} buah, {:.2} GiB data", g.tensors.len(), g.total_tensor_bytes() as f64 / (1u64 << 30) as f64);
    println!("metadata        : {} kunci", g.metadata.len());
    println!("parse           : {parse_ms:.1} ms");

    if let Some(arch) = g.arch() {
        println!("arsitektur      : {arch}");
        for key in [
            "block_count",
            "attention.head_count",
            "attention.head_count_kv",
            "attention.key_length",
            "attention.value_length",
            "embedding_length",
            "feed_forward_length",
            "expert_count",
            "expert_used_count",
            "context_length",
            "rope.freq_base",
            "attention.layer_norm_rms_epsilon",
        ] {
            let full = format!("{arch}.{key}");
            if let Some(v) = g.get(&full) {
                let s = v
                    .as_u64()
                    .map(|x| x.to_string())
                    .or_else(|| v.as_f32().map(|x| format!("{x}")))
                    .or_else(|| v.as_str().map(|x| x.to_string()))
                    .unwrap_or_else(|| format!("{v:?}"));
                println!("  {key:<28}: {s}");
            }
        }
    }
    if let Some(name) = g.str_of("general.name") {
        println!("nama model      : {name}");
    }

    let mut by_type: HashMap<String, (u64, u64)> = HashMap::new();
    for t in &g.tensors {
        let e = by_type.entry(t.dtype.to_string()).or_default();
        e.0 += 1;
        e.1 += t.nbytes();
    }
    let mut types: Vec<_> = by_type.into_iter().collect();
    types.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
    println!("tipe tensor     :");
    for (name, (count, bytes)) in types {
        println!("  {name:<10} {count:>5} tensor  {:>7.2} GiB", bytes as f64 / (1u64 << 30) as f64);
    }

    let mixed = g.tensors.iter().any(|t| t.dtype != g.tensors[0].dtype);
    println!("campuran tipe   : {}", if mixed { "ya" } else { "tidak" });
    let has_experts = g.tensors.iter().any(|t| t.name.contains("_exps."));
    println!("mixture-of-expert: {}", if has_experts { "ya" } else { "tidak" });

    if show_tensors {
        println!("\n{:<44} {:<7} {:<24} {:>12}", "nama", "tipe", "dims", "byte");
        for t in &g.tensors {
            println!(
                "{:<44} {:<7} {:<24} {:>12}",
                t.name,
                t.dtype,
                t.dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("x"),
                t.nbytes()
            );
        }
    }
    // Pastikan tipe blok yang dipakai bisa dihitung tanpa overflow.
    let _ = GgmlType::Q4K.block();
    Ok(())
}
