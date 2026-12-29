//! Dump sementara: tokenisasi teks render llama-server oleh pascal-tok (LFM3).
use std::path::Path;

use pascal_gguf::GgufSet;
use pascal_tok::Vocabulary;

#[test]
fn dump_ids_lfm3() {
    let p = Path::new("/root/models/lfm3-1.7b.gguf");
    if !p.exists() {
        return;
    }
    let set = GgufSet::open(p).expect("buka gguf");
    let v = Vocabulary::from_gguf(&set).expect("muat vocab");
    eprintln!("pre={:?} add_bos_token={}", v.pre, v.add_bos_token);
    let rendered = match std::fs::read_to_string("/tmp/lfm3_rendered.txt") {
        Ok(t) => t,
        Err(_) => return,
    };
    let ids = v.encode(&rendered, false, true);
    eprintln!("n={} ids={:?}", ids.len(), ids);
    let back = v.decode(&ids);
    eprintln!("roundtrip_eq={}", back == rendered);
    if back != rendered {
        eprintln!("back={:?}", back.chars().take(300).collect::<String>());
        eprintln!("orig={:?}", rendered.chars().take(300).collect::<String>());
    }
}
