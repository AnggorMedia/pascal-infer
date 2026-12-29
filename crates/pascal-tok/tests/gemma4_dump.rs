//! Dump sementara: tokenisasi teks hasil render template llama-server
//! oleh pascal-tok untuk Gemma4, dibandingkan manual dengan /tokenize.
use std::path::Path;

use pascal_gguf::GgufSet;
use pascal_tok::Vocabulary;

#[test]
fn dump_ids_gemma4() {
    let p = Path::new("/root/models/gemma-4-26B-A4B-it-qat-GGUF.gguf");
    if !p.exists() {
        return;
    }
    let set = GgufSet::open(p).expect("buka gguf");
    let v = Vocabulary::from_gguf(&set).expect("muat vocab");
    eprintln!("pre={:?} add_bos_token={}", v.pre, v.add_bos_token);
    let rendered = match std::fs::read_to_string("/tmp/gemma_rendered.txt") {
        Ok(t) => t,
        Err(_) => {
            // fallback: prompt mentah pertanyaan yang sama
            "What is 17 multiplied by 24? Answer with just the number.".to_string()
        }
    };
    let ids = v.encode(&rendered, v.add_bos_token, true);
    eprintln!("n={} ids={:?}", ids.len(), ids);
    let back = v.decode(&ids);
    eprintln!("roundtrip_eq={}", back == rendered);
    if back != rendered {
        eprintln!("back={:?}", back.chars().take(300).collect::<String>());
        eprintln!("orig={:?}", rendered.chars().take(300).collect::<String>());
    }
}
