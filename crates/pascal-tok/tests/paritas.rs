//! Uji tokenizer terhadap model GGUF sungguhan.
//!
//! Dijalankan hanya bila berkas model tersedia (lihat `docs/06-IMPLEMENTATION-WORKPLAN.md` T2.3).
//! Angka paritas penuh terhadap `llama.cpp` dicatat di `bench/RESULTS.md`; uji di sini menjaga
//! agar regresi terdeteksi tanpa perlu menjalankan `llama-tokenize`.

use std::path::{Path, PathBuf};

use pascal_gguf::GgufSet;
use pascal_tok::Vocabulary;

fn model(name: &str) -> Option<PathBuf> {
    let p = Path::new("/root/models").join(name);
    p.exists().then_some(p)
}

fn vocab_of(name: &str) -> Option<Vocabulary> {
    let p = model(name)?;
    let set = GgufSet::open(&p).expect("buka gguf");
    Some(Vocabulary::from_gguf(&set).expect("muat vocabulary"))
}

const SAMPEL: &[&str] = &[
    "Halo dunia",
    "fn main() { println!(\"hi\"); }",
    "SELECT * FROM t WHERE a=1;",
    "    indentasi  ganda   spasi",
    "emoji 🚀 dan héllo ñ 日本語 🧠",
    "baris satu\nbaris dua\r\nbaris tiga",
    "angka 1234567890 dan 3.14159 serta 0xDEADBEEF",
    "it's don't they're we've I'd he'll",
    "<|im_start|>user\nHalo<|im_end|>\n",
    "  \t  whitespace\ttab\ttorture  \n\n  ",
];

#[test]
fn roundtrip_decode_qwen2() {
    let Some(v) = vocab_of("Qwen2.5-Coder-1.5B-Instruct-GGUF.gguf") else {
        eprintln!("lewati: model Qwen2.5 tidak ada");
        return;
    };
    for s in SAMPEL {
        let ids = v.encode(s, false, false);
        let back = v.decode(&ids);
        assert_eq!(&back, s, "roundtrip gagal untuk {s:?} (ids={ids:?})");
    }
}

#[test]
fn id_token_qwen2_cocok_llama_cpp() {
    let Some(v) = vocab_of("Qwen2.5-Coder-1.5B-Instruct-GGUF.gguf") else {
        eprintln!("lewati: model Qwen2.5 tidak ada");
        return;
    };
    // golden dari `llama-tokenize --stdin --ids --no-escape`
    assert_eq!(v.encode("Halo dunia", false, false), vec![39, 12529, 49016, 685]);
    assert_eq!(
        v.encode("fn main() { println!(\"hi\"); }", false, false),
        vec![8822, 1887, 368, 314, 13751, 17223, 6023, 5038, 335]
    );
    assert_eq!(
        v.encode("日本語テキスト", false, false),
        vec![101059, 102819, 56833, 61803, 70534]
    );
}

#[test]
fn token_spesial_qwen2() {
    let Some(v) = vocab_of("Qwen2.5-Coder-1.5B-Instruct-GGUF.gguf") else {
        return;
    };
    let ids = v.encode("<|im_start|>user", false, true);
    assert_eq!(ids.first().copied(), v.special_id("<|im_start|>"));
    assert!(v.is_special(ids[0]), "token pertama harus token kontrol");
    // tanpa parse_special: dipecah sebagai teks biasa
    let plain = v.encode("<|im_start|>user", false, false);
    assert_ne!(plain[0], ids[0]);
}

#[test]
fn logika_pre_qwen35_dan_llama3() {
    if let Some(v) = vocab_of("Qwen3.5-4B-GGUF.gguf") {
        assert_eq!(v.pre, pascal_tok::PreKind::Qwen35);
        // digit tetap satu-satu di qwen35
        assert!(v.encode("12345", false, false).len() >= 5);
    }
    if let Some(v) = vocab_of("lfm3-1.7b.gguf") {
        assert_eq!(v.pre, pascal_tok::PreKind::Llama3);
        assert!(!v.add_bos_token, "metadata lfm3 menyatakan add_bos=false");
    }
}
