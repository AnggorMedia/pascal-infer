//! GPU decode benchmark (bin tipis di atas `pascal_moe::gpu_engine`).
//! Jalur: bobot non-expert resident di VRAM, expert cache di VRAM, decode M=1.
use std::path::Path;
use std::time::Instant;

use anyhow::{Context as _, Result};
use pascal_moe::gpu_engine::{
    GpuModel, P3_D2H_NS, P3_LIN_NS, P3_PRE_NS, P3_SX_NS, P3_TOP_NS,
    P4_ACORE_NS, P4_APROJ_NS, P4_AOUT_NS, P4_ROUT_NS, P4_RPROJ_NS, P4_RSSM_NS,
    P_ATTN_NS, P_LAUNCH_NS, P_RECV_NS, P_ROUTER_NS, P_SYNC_NS, P_UPBUF_NS, TAIL_COMPUTE_NS,
};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("pakai: gpu_decode <model.gguf> <steps> [max_ctx] [cache_mb] [--verify]");
        std::process::exit(2);
    }
    let path = Path::new(&args[0]);
    let steps: usize = args[1].parse()?;
    let max_ctx: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(512);
    let cache_mb: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0);
    let verify = args.iter().any(|s| s == "--verify");
    let t0 = Instant::now();
    let mut m = GpuModel::open(path, max_ctx, cache_mb)?;
    eprintln!("init {:.3} s", t0.elapsed().as_secs_f64());
    if std::env::var("PASCAL_DUMP_QT").is_ok() { m.dump_qtypes(); }
    println!("arch={} layers={} hidden={} q_dim={} kv_dim={} n_ff={} vocab={} ktop={} slots={}",
        m.cfg.arch, m.cfg.n_layers, m.cfg.n_embd, m.cfg.n_heads * m.cfg.head_dim,
        m.cfg.n_kv_heads * m.cfg.head_dim, m.cfg.n_ff_expert, m.vocab, m.cfg.n_expert_used, m.cache.capacity / 1_122_304);

    let mut tok = 1u32;
    let mut ref_logits: Option<Vec<f32>> = None;
    if verify {
        eprintln!("menjalankan referensi CPU 1 token...");
        let cpu = pascal_moe::Qwen2Moe::open(path)?;
        let mut kv = pascal_models::dense::KvCache::new(&cpu.konfigurasi().dense_view(), max_ctx);
        let t = Instant::now();
        let lg = cpu.forward(&[tok], &mut kv, 0, false)?;
        eprintln!("CPU forward {:.2} s, logits {}", t.elapsed().as_secs_f64(), lg.len());
        if let Some(ds) = std::env::var("PASCAL_DUMP_LAYER").ok() {
            if ds == "embed" {
                let mut kv0 = pascal_models::dense::KvCache::new(&cpu.konfigurasi().dense_view(), max_ctx);
                let h = cpu.forward_hidden(&[tok], &mut kv0, 0, 0)?;
                let ss: f64 = h.iter().map(|x| (*x as f64)*(*x as f64)).sum();
                println!("DUMP cpu_embed norm={:.6} v0={:.5} v1={:.5} v2={:.5} v3={:.5}", ss.sqrt(), h[0], h[1], h[2], h[3]);
            } else if let Ok(ly) = ds.parse::<usize>() {
                let mut kv0 = pascal_models::dense::KvCache::new(&cpu.konfigurasi().dense_view(), max_ctx);
                let h = cpu.forward_hidden(&[tok], &mut kv0, 0, ly + 1)?;
                let ss: f64 = h.iter().map(|x| (*x as f64)*(*x as f64)).sum();
                println!("DUMP cpu_layer_L{ly} norm={:.6} v0={:.5} v1={:.5} v2={:.5} v3={:.5}", ss.sqrt(), h[0], h[1], h[2], h[3]);
                let mut kv1 = pascal_models::dense::KvCache::new(&cpu.konfigurasi().dense_view(), max_ctx);
                let h = cpu.forward_hidden(&[tok], &mut kv1, 0, ly)?;
                let ss: f64 = h.iter().map(|x| (*x as f64)*(*x as f64)).sum();
                println!("DUMP cpu_layer_L{} norm={:.6} v0={:.5} v1={:.5} v2={:.5} v3={:.5}", ly.saturating_sub(1), ss.sqrt(), h[0], h[1], h[2], h[3]);
            }
        }
        ref_logits = Some(lg);
    }

    // warmup 1 langkah (pos 0) dengan logits untuk cek numerik (slot 0)
    let n_slots = m.n_slots();
    let slot_ids: Vec<usize> = (0..n_slots).collect();
    let use_batch = std::env::var("PASCAL_BATCH").ok().as_deref() == Some("1") && n_slots > 1 && !verify;
    let (mut next, lg0, batch_warm) = if use_batch {
        let nexts = m.decode_batch(&vec![1u32; n_slots], &vec![0usize; n_slots], &slot_ids)?;
        (nexts[0], Vec::new(), Some(nexts))
    } else {
        let (n0, l0) = m.decode_step(tok, 0, true, 0)?;
        (n0, l0, None)
    };
    if let Some(r) = &ref_logits {
        let mut max_abs = 0f32; let mut sum = 0f64; let mut sr = 0f64; let mut dot = 0f64;
        for (a, b) in lg0.iter().zip(r.iter()) {
            max_abs = max_abs.max((a - b).abs());
            sum += (*a as f64) * (*a as f64); sr += (*b as f64) * (*b as f64); dot += (*a as f64) * (*b as f64);
        }
        let mut bi = 0usize; let mut bi_r = 0usize;
        for i in 0..lg0.len() { if lg0[i] > lg0[bi] { bi = i; } if r[i] > r[bi_r] { bi_r = i; } }
        eprintln!("verify: max_abs={max_abs:.4} cos={:.6} argmax_gpu={bi} argmax_cpu={bi_r} gpu_logit={:.4} cpu_logit={:.4}",
            dot / (sum.sqrt() * sr.sqrt() + 1e-30), lg0[bi], r[bi_r]);
    }
    if lg0.is_empty() {
        println!("step0 tok={} next={} (batch)", tok, next);
    } else {
        println!("step0 tok={} next={} top_logit={:.3}", tok, next, lg0.iter().cloned().fold(f32::NEG_INFINITY, f32::max));
    }
    tok = next;
    // Warmup slot lain (pos 0, token 1) - state sesi lain mulai dari nol.
    let mut slot_toks: Vec<u32> = vec![next; n_slots];
    let mut next_logs: Vec<Vec<u32>> = vec![Vec::new(); n_slots];
    next_logs[0].push(next);
    if let Some(nexts) = &batch_warm {
        for slot in 1..n_slots {
            slot_toks[slot] = nexts[slot];
            next_logs[slot].push(nexts[slot]);
        }
    } else {
        for slot in 1..n_slots {
            let (nx, _) = m.decode_step(1, 0, false, slot)?;
            slot_toks[slot] = nx;
            next_logs[slot].push(nx);
        }
    }
    let next_log_path = std::env::var("PASCAL_NEXT_LOG").ok();

    let t = Instant::now();
    let mut total_tok = 0usize;
    let verify_n = if verify { 4.min(steps + 1) } else { 0 };
    let mut seq_tokens = vec![1u32];
    let mut seq_logits: Vec<Vec<f32>> = vec![lg0.clone()];
    let read_tokens = |path: &str| -> Option<Vec<u32>> {
        std::fs::read_to_string(path).ok().map(|txt| txt.split_whitespace().filter_map(|x| x.parse().ok()).collect())
    };
    // Token paksa per slot: PASCAL_TOKEN_FILES=a.txt,b.txt,... atau satu PASCAL_TOKEN_FILE utk semua slot.
    let mut feed_per_slot: Vec<Option<Vec<u32>>> = vec![None; n_slots];
    if let Ok(list) = std::env::var("PASCAL_TOKEN_FILES") {
        for (i, part) in list.split(',').enumerate() {
            if i < n_slots { feed_per_slot[i] = read_tokens(part.trim()); }
        }
    }
    if let Ok(single) = std::env::var("PASCAL_TOKEN_FILE") {
        let one = read_tokens(&single);
        for f in feed_per_slot.iter_mut() { if f.is_none() { *f = one.clone(); } }
    }
    let mut recorded_inputs: Vec<u32> = Vec::with_capacity(steps);
    let mut recorded_all: Vec<Vec<u32>> = vec![Vec::new(); n_slots];
    for pos in 1..=steps {
        if use_batch {
            let mut toks_v: Vec<u32> = Vec::with_capacity(n_slots);
            for slot in 0..n_slots {
                let mut tk = slot_toks[slot];
                if let Some(feed) = &feed_per_slot[slot] {
                    if let Some(&t) = feed.get(pos - 1) { tk = t; }
                }
                toks_v.push(tk);
                recorded_all[slot].push(tk);
                if slot == 0 {
                    recorded_inputs.push(tk);
                    seq_tokens.push(tk);
                }
            }
            let nexts = m.decode_batch(&toks_v, &vec![pos; n_slots], &slot_ids)?;
            for (slot, &nx) in nexts.iter().enumerate() {
                slot_toks[slot] = nx;
                next_logs[slot].push(nx);
                if slot == 0 { tok = nx; }
                if let Some(p) = &next_log_path {
                    if next_logs[slot].len() % 16 == 0 {
                        let path = if slot == 0 { p.clone() } else { format!("{p}.s{slot}") };
                        let txt: String = next_logs[slot].iter().map(|v| format!("{v}\n")).collect();
                        let _ = std::fs::write(&path, txt);
                    }
                }
                total_tok += 1;
            }
            if pos % 8 == 0 && std::env::var("PASCAL_NOFILL").is_err() {
                // Default 0 = skip fill_hot saat decode (RESULTS lanjutan 33).
                let budget: usize = std::env::var("PASCAL_FILL_BUDGET").ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0);
                let tfill = Instant::now();
                m.fill_hot(budget)?;
                m.t_fill += tfill.elapsed().as_secs_f64();
            }
            continue;
        }
        for slot in 0..n_slots {
            let mut tok_s = slot_toks[slot];
            if let Some(feed) = &feed_per_slot[slot] {
                if let Some(&t) = feed.get(pos - 1) { tok_s = t; }
            }
            recorded_all[slot].push(tok_s);
            if slot == 0 {
                recorded_inputs.push(tok_s);
                if let Some(p) = std::env::var("PASCAL_TOKEN_LOG").ok() {
                    if recorded_inputs.len() % 16 == 0 {
                        let txt: String = recorded_inputs.iter().map(|v| format!("{v}\n")).collect();
                        let _ = std::fs::write(&p, txt);
                    }
                }
                seq_tokens.push(tok_s);
            }
            let want_lg = verify && slot == 0 && pos < verify_n;
            let (n, lg) = m.decode_step(tok_s, pos, want_lg, slot)?;
            if slot == 0 && pos % 8 == 0 && std::env::var("PASCAL_NOFILL").is_err() {
                // Default 0 = skip fill_hot saat decode (A/B: fill_hot menurunkan
                // throughput dan hit rate; RESULTS lanjutan 33).
                let budget: usize = std::env::var("PASCAL_FILL_BUDGET").ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0);
                let tfill = Instant::now();
                m.fill_hot(budget)?;
                m.t_fill += tfill.elapsed().as_secs_f64();
            }
            if want_lg { seq_logits.push(lg); }
            if slot == 0 { tok = n; }
            slot_toks[slot] = n;
            next_logs[slot].push(n);
            if let Some(p) = &next_log_path {
                if next_logs[slot].len() % 16 == 0 {
                    let path = if slot == 0 { p.clone() } else { format!("{p}.s{slot}") };
                    let txt: String = next_logs[slot].iter().map(|v| format!("{v}\n")).collect();
                    let _ = std::fs::write(&path, txt);
                }
            }
            total_tok += 1;
        }
    }
    if let Some(p) = &next_log_path {
        for slot in 0..n_slots {
            let path = if slot == 0 { p.clone() } else { format!("{p}.s{slot}") };
            let txt: String = next_logs[slot].iter().map(|v| format!("{v}\n")).collect();
            let _ = std::fs::write(&path, txt);
        }
    }
    if n_slots > 1 {
        if let Some(p) = std::env::var("PASCAL_TOKEN_LOG").ok() {
            for slot in 1..n_slots {
                let txt: String = recorded_all[slot].iter().map(|v| format!("{v}\n")).collect();
                let _ = std::fs::write(format!("{p}.s{slot}"), txt);
            }
        }
    }
    let dt = t.elapsed().as_secs_f64();
    if let Some(p) = std::env::var("PASCAL_TOKEN_LOG").ok() {
        let txt: String = recorded_inputs.iter().map(|v| format!("{v}\n")).collect();
        let _ = std::fs::write(p, txt);
    }
    if verify && verify_n > 1 {
        eprintln!("verify-seq {} token...", verify_n);
        let cpu = pascal_moe::Qwen2Moe::open(path)?;
        let mut kv2 = pascal_models::dense::KvCache::new(&cpu.konfigurasi().dense_view(), max_ctx);
        let lg = cpu.forward(&seq_tokens[..verify_n], &mut kv2, 0, true)?;
        let v = cpu.n_vocab();
        for p in 0..verify_n {
            let g = &seq_logits[p];
            let c = &lg[p * v..(p + 1) * v];
            let mut max_abs = 0f32; let mut sum = 0f64; let mut sr = 0f64; let mut dot = 0f64;
            let mut bgi = 0usize; let mut bci = 0usize;
            for i in 0..v {
                max_abs = max_abs.max((g[i] - c[i]).abs());
                sum += (g[i] as f64).powi(2); sr += (c[i] as f64).powi(2); dot += g[i] as f64 * c[i] as f64;
                if g[i] > g[bgi] { bgi = i; }
                if c[i] > c[bci] { bci = i; }
            }
            eprintln!("verify-seq pos={p} max_abs={max_abs:.4} cos={:.6} argmax_gpu={bgi} argmax_cpu={bci}", dot / (sum.sqrt() * sr.sqrt() + 1e-30));
            if std::env::var_os("PASCAL_VERIFY_TOPK").is_some() {
                let top5 = |lgv: &[f32]| -> Vec<(usize, f32)> {
                    let mut ix: Vec<usize> = (0..v).collect();
                    ix.select_nth_unstable_by(4, |&a, &b| lgv[b].partial_cmp(&lgv[a]).unwrap_or(std::cmp::Ordering::Equal));
                    ix[..5].iter().map(|&i| (i, lgv[i])).collect()
                };
                eprintln!("  top5_gpu={:?}", top5(g));
                eprintln!("  top5_cpu={:?}", top5(c));
                eprintln!("  logit_gpu[cpu_argmax]={:.4} logit_cpu[gpu_argmax]={:.4}", g[bci], c[bgi]);
            }
        }
    }
    println!("decode {} token dalam {:.3} s = {:.2} t/s | hit={} miss={} ratio={:.2}%",
        total_tok, dt, total_tok as f64 / dt, m.cache.hits, m.cache.misses,
        100.0 * m.cache.hits as f64 / ((m.cache.hits + m.cache.misses) as f64 + 1e-9));
    if n_slots > 1 {
        println!("multi-session: {} slot x {} langkah | agregat {:.2} tok/s | per-slot {:.2} tok/s",
            n_slots, steps, total_tok as f64 / dt, total_tok as f64 / dt / n_slots as f64);
    }
    if std::env::var("PASCAL_DUMP_COUNTS").is_ok() {
        let mut rows: Vec<(u16, u16, u32)> = m.counts.iter().map(|(k, v)| (k.0, k.1, *v)).collect();
        rows.sort_unstable();
        for (li, e, n) in rows { eprintln!("COUNTS {} {} {}", li, e, n); }
        eprintln!("CACHE_SLOTS {}", m.cache.len());
    }
    if m.profile {
        let p = m.prof;
        let tc_ns = TAIL_COMPUTE_NS.load(std::sync::atomic::Ordering::Relaxed);
        println!("PROFILE embed={:.3}s attn+router={:.3}s expert_load={:.3}s (pread={:.3}s dma+sync={:.3}s) ffn_compute={:.3}s (cpu_tail={:.3}s compute={:.3}s) fill={:.3}s host={:.3}s (cls={:.3} sx={:.3} job={:.3}) output={:.3}s", p[0], p[1], p[2], m.t_read, m.t_dma, p[3], m.t_cpu, tc_ns as f64 / 1e9, m.t_fill, p[5], p[6], p[7], p[8], p[4]);
        println!("PROF4 rproj={:.3}s rssm={:.3}s rout={:.3}s aproj={:.3}s acore={:.3}s aout={:.3}s", P4_RPROJ_NS.load(std::sync::atomic::Ordering::Relaxed) as f64/1e9, P4_RSSM_NS.load(std::sync::atomic::Ordering::Relaxed) as f64/1e9, P4_ROUT_NS.load(std::sync::atomic::Ordering::Relaxed) as f64/1e9, P4_APROJ_NS.load(std::sync::atomic::Ordering::Relaxed) as f64/1e9, P4_ACORE_NS.load(std::sync::atomic::Ordering::Relaxed) as f64/1e9, P4_AOUT_NS.load(std::sync::atomic::Ordering::Relaxed) as f64/1e9);
        println!("PROF3 pre={:.3}s lin={:.3}s top={:.3}s d2h={:.3}s sx={:.3}s", P3_PRE_NS.load(std::sync::atomic::Ordering::Relaxed) as f64/1e9, P3_LIN_NS.load(std::sync::atomic::Ordering::Relaxed) as f64/1e9, P3_TOP_NS.load(std::sync::atomic::Ordering::Relaxed) as f64/1e9, P3_D2H_NS.load(std::sync::atomic::Ordering::Relaxed) as f64/1e9, P3_SX_NS.load(std::sync::atomic::Ordering::Relaxed) as f64/1e9);
        println!("PROF2 attn={:.3}s router={:.3}s launch={:.3}s recv={:.3}s sync={:.3}s upbuf={:.3}s", P_ATTN_NS.load(std::sync::atomic::Ordering::Relaxed) as f64/1e9, P_ROUTER_NS.load(std::sync::atomic::Ordering::Relaxed) as f64/1e9, P_LAUNCH_NS.load(std::sync::atomic::Ordering::Relaxed) as f64/1e9, P_RECV_NS.load(std::sync::atomic::Ordering::Relaxed) as f64/1e9, P_SYNC_NS.load(std::sync::atomic::Ordering::Relaxed) as f64/1e9, P_UPBUF_NS.load(std::sync::atomic::Ordering::Relaxed) as f64/1e9);
        let pb = m.prof_b;
        println!("PROFB inprep={:.3}s recproj={:.3}s beta={:.3}s ssmcore={:.3}s recout={:.3}s attnproj={:.3}s attncore={:.3}s attnprobe={:.3}s router={:.3}s ffn={:.3}s head={:.3}s", pb[0], pb[1], pb[2], pb[3], pb[4], pb[5], pb[6], pb[7], pb[8], pb[9], pb[10]);
    }
    Ok(())
}
