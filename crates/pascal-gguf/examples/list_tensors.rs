use pascal_gguf::GgufSet;
fn main() {
    let p = std::env::args().nth(1).unwrap();
    let s = GgufSet::open(&p).unwrap();
    if std::env::var("META").is_ok() {
        for (k, v) in &s.shards[0].metadata {
            let t = format!("{v:?}");
            println!("META\t{k}\t{}", if t.len() > 160 { &t[..160] } else { &t });
        }
    }
    for t in &s.tensors {
        let d: Vec<_> = t.info.dims.iter().map(|x| x.to_string()).collect();
        println!("TENSOR\t{}\t{}\t[{}]\t{}", t.info.name, t.info.dtype, d.join(","), t.info.nbytes());
    }
}
