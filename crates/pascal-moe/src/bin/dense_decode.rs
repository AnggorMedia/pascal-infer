//! Benchmark decode dense GPU (Qwen2/Qwen2.5): 1 token/langkah + opsi teks.
use pascal_gguf::GgufSet;
use pascal_moe::dense_gpu::DenseGpuModel;
use pascal_tok::Vocabulary;
use std::path::Path;
use std::time::Instant;
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("pakai: dense_decode <model.gguf> <steps> [max_ctx] [--logits] [--prompt <teks>] [--text]");
        std::process::exit(2);
    }
    let path = Path::new(&args[0]);
    let steps: usize = args[1].parse()?;
    let max_ctx: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2048);
    let want_logits = args.iter().any(|s| s == "--logits");
    let prompt = args.windows(2).find(|w| w[0] == "--prompt").map(|w| w[1].clone());
    let t0 = Instant::now();
    let mut m = DenseGpuModel::open(path, max_ctx)?;
    let (free, total) = m.vram_info();
    println!("load {:.3}s arch={} layers={} h={} q_dim={} kv_dim={} n_ff={} vocab={} max_ctx={} vram_free={}MiB total={}MiB",
        t0.elapsed().as_secs_f64(), m.cfg.arch, m.cfg.n_layers, m.cfg.n_embd,
        m.cfg.q_dim(), m.cfg.kv_dim(), m.cfg.n_ff, m.vocab(), m.max_ctx(),
        free/1048576, total/1048576);
    let tokizer = if prompt.is_some() || args.iter().any(|s| s == "--text") {
        let set = GgufSet::open(path).map_err(|e| anyhow::anyhow!("buka gguf: {e}"))?;
        Some(Vocabulary::from_gguf(&set).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?)
    } else { None };
    let mut prompt_toks: Vec<u32> = Vec::new();
    if let (Some(pt), Some(tk)) = (&prompt, &tokizer) {
        prompt_toks = tk.encode(pt, false, true);
        println!("prompt {} token: {:?}", prompt_toks.len(), prompt_toks);
    }
    let mut out_ids: Vec<u32> = Vec::new();
    let mut pos = 0usize;
    let tgen = Instant::now();
    if !prompt_toks.is_empty() {
        let mut first_next = 1u32;
        let plen = prompt_toks.len();
        if plen > 1 {
            let tp = Instant::now();
            m.prefill(&prompt_toks[..plen - 1], 0)?;
            println!("prefill {} token dalam {:.3}s", plen - 1, tp.elapsed().as_secs_f64());
            let (nx, _) = m.decode_step(prompt_toks[plen - 1], plen - 1, false)?;
            first_next = nx;
        } else {
            let (nx, _) = m.decode_step(prompt_toks[0], 0, false)?;
            first_next = nx;
        }
        pos = plen;
        out_ids.push(first_next);
        let mut cur = first_next;
        while out_ids.len() < steps && pos < m.max_ctx() {
            let (nx, _) = m.decode_step(cur, pos, want_logits)?;
            pos += 1;
            out_ids.push(nx);
            cur = nx;
        }
    } else {
        let mut cur = 1u32;
        for _ in 0..steps {
            if pos >= m.max_ctx() { break; }
            let (nx, _) = m.decode_step(cur, pos, want_logits)?;
            pos += 1;
            out_ids.push(nx);
            cur = nx;
        }
    }
    let dt = tgen.elapsed().as_secs_f64();
    let n = out_ids.len();
    println!("decode {} token dalam {:.3} s = {:.2} t/s | first={:?}", n, dt, n as f64 / dt.max(1e-9), &out_ids[..n.min(16)]);
    if let Some(tk) = &tokizer {
        if args.iter().any(|s| s == "--text") {
            println!("TEXT: {}", tk.decode(&out_ids));
        }
    }
    Ok(())
}
