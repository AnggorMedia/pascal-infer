//! Dump sementara: tokenisasi teks render llama-server oleh pascal-tok (gpt-oss).
use std::path::Path;

use pascal_gguf::GgufSet;
use pascal_tok::Vocabulary;

#[test]
fn dump_ids_gptoss() {
    let p = Path::new("/root/models/gpt-oss-20b-UD-Q4_K_XL.gguf");
    if !p.exists() {
        return;
    }
    let set = GgufSet::open(p).expect("buka gguf");
    let v = Vocabulary::from_gguf(&set).expect("muat vocab");
    eprintln!("pre={:?} add_bos_token={}", v.pre, v.add_bos_token);
    let rendered = match std::fs::read_to_string("/tmp/gptoss_rendered.txt") {
        Ok(t) => t,
        Err(_) => return,
    };
    let ids = v.encode(&rendered, false, true);
    eprintln!("n={} ids={:?}", ids.len(), ids);
    let back = v.decode(&ids);
    eprintln!("roundtrip_eq={}", back == rendered);
}
