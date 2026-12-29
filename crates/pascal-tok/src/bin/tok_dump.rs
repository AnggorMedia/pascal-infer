//! `tok_dump` — pembanding tokenizer: baca satu prompt dari stdin, cetak id token.
//!
//! Format keluaran sengaja identik dengan `llama.cpp`'s `llama-tokenize --ids`:
//! `[1, 2, 3]` sehingga kedua sisi bisa di-`diff` langsung.
//!
//! Pakai:
//! ```text
//! tok_dump -m model.gguf [--ids] [--no-bos] [--parse-special]
//! echo "Halo dunia" | tok_dump -m model.gguf --ids
//! ```

use std::io::Read;

use pascal_gguf::GgufSet;
use pascal_tok::Vocabulary;

fn main() {
    let mut path = None::<String>;
    let mut ids = false;
    let mut no_bos = false;
    let mut parse_special = false;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-m" | "--model" => {
                i += 1;
                path = args.get(i).cloned();
            }
            "--ids" => ids = true,
            "--no-bos" => no_bos = true,
            "--parse-special" => parse_special = true,
            "-h" | "--help" => {
                println!("tok_dump -m MODEL.gguf [--ids] [--no-bos] [--parse-special]");
                return;
            }
            other => {
                eprintln!("argumen tidak dikenal: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    let Some(path) = path else {
        eprintln!("wajib: -m MODEL.gguf");
        std::process::exit(2);
    };

    let set = match GgufSet::open(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("gagal membuka {path}: {e}");
            std::process::exit(1);
        }
    };
    let vocab = match Vocabulary::from_gguf(&set) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("gagal memuat tokenizer: {e}");
            std::process::exit(1);
        }
    };

    let mut prompt = String::new();
    if let Err(e) = std::io::stdin().read_to_string(&mut prompt) {
        eprintln!("gagal membaca stdin: {e}");
        std::process::exit(1);
    }

    let add_bos = vocab.add_bos_token && !no_bos;
    let t0 = std::time::Instant::now();
    let toks = vocab.encode(&prompt, add_bos, parse_special);
    let dt = t0.elapsed();

    if ids {
        let joined: Vec<String> = toks.iter().map(|t| t.to_string()).collect();
        println!("[{}]", joined.join(", "));
    } else {
        for t in &toks {
            println!("{t:6} -> '{}'", vocab.token_text(*t).unwrap_or("<luar vocab>"));
        }
    }
    eprintln!(
        "n_tok={} n_char={} {:.1} char/tok {:.2} ms",
        toks.len(),
        prompt.chars().count(),
        prompt.chars().count() as f32 / toks.len().max(1) as f32,
        dt.as_secs_f64() * 1e3
    );
}
