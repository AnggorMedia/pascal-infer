//! Paritas park/restore sesi (inti warm-hibernate Mode B): token setelah
//! restore harus identik dengan run tanpa park, termasuk setelah slot
//! diganggu token lain di antara park dan restore.

use pascal_moe::gpu_engine::GpuModel;
use std::path::Path;

const MODEL: &str = "/root/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";

#[test]
#[ignore = "butuh model Qwen4-35B di disk + GPU"]
fn park_restore_parity() {
    if !Path::new(MODEL).exists() {
        eprintln!("lewati: model tidak ada");
        return;
    }
    let mut m = GpuModel::open_with_slots(Path::new(MODEL), 512, 0, 2).unwrap();
    let toks: Vec<u32> = (0..32u32).map(|i| 1000 + (i * 7919) % 60000).collect();
    let junk: Vec<u32> = (0..16u32).map(|i| 50000 + (i * 104729) % 90000).collect();

    // Run referensi tanpa park.
    m.reset_session(0).unwrap();
    let mut expect = Vec::new();
    for (pos, &t) in toks.iter().enumerate() {
        expect.push(m.decode_step(t, pos, false, 0).unwrap().0);
    }

    // Run dengan park di pos 8, gangguan, restore, lalu file save/load di pos 24.
    m.reset_session(0).unwrap();
    for pos in 0..8 {
        let n = m.decode_step(toks[pos], pos, false, 0).unwrap().0;
        assert_eq!(n, expect[pos], "pra-park pos {pos}");
    }
    let parked = m.park_session(0).unwrap();
    assert!(parked.len() > 1_000_000, "blob park mencurigakan kecil: {}", parked.len());
    for pos in 8..16 {
        let _ = m.decode_step(junk[pos - 8], pos, false, 0).unwrap();
    }
    m.restore_session(0, &parked).unwrap();
    for pos in 8..24 {
        let n = m.decode_step(toks[pos], pos, false, 0).unwrap().0;
        assert_eq!(n, expect[pos], "pasca-restore pos {pos}");
    }
    // Putaran file: park -> simpan -> ganggu -> muat -> restore.
    let parked2 = m.park_session(0).unwrap();
    let fpath = std::path::Path::new("/tmp/park_test.pskp");
    parked2.save(fpath).unwrap();
    for pos in 24..32 {
        let _ = m.decode_step(junk[pos - 16], pos, false, 0).unwrap();
    }
    let loaded = pascal_moe::gpu_engine::ParkedSession::load(fpath).unwrap();
    m.restore_session(0, &loaded).unwrap();
    for pos in 24..32 {
        let n = m.decode_step(toks[pos], pos, false, 0).unwrap().0;
        assert_eq!(n, expect[pos], "pasca-restore-file pos {pos}");
    }
    let _ = std::fs::remove_file(fpath);
}

#[test]
#[ignore = "butuh model Qwen4-35B di disk + GPU"]
fn park_restore_upto_parity() {
    if !Path::new(MODEL).exists() {
        eprintln!("lewati: model tidak ada");
        return;
    }
    let mut m = GpuModel::open_with_slots(Path::new(MODEL), 512, 0, 2).unwrap();
    let toks: Vec<u32> = (0..48u32).map(|i| 1000 + (i * 7919) % 60000).collect();
    let junk: Vec<u32> = (0..16u32).map(|i| 50000 + (i * 104729) % 90000).collect();
    let mut expect = Vec::new();
    m.reset_session(0).unwrap();
    for (pos, &t) in toks.iter().enumerate() {
        expect.push(m.decode_step(t, pos, false, 0).unwrap().0);
    }
    m.reset_session(0).unwrap();
    for pos in 0..20 {
        let n = m.decode_step(toks[pos], pos, false, 0).unwrap().0;
        assert_eq!(n, expect[pos], "pra-park pos {pos}");
    }
    let parked = m.park_session_upto(0, 20).unwrap();
    let full_len = m.park_session(0).unwrap().len();
    assert!(parked.len() < full_len, "PSKP2 {} tidak lebih kecil dari PSKP1 {}", parked.len(), full_len);
    assert!(parked.len() > 1000, "blob park terlalu kecil: {}", parked.len());
    for pos in 20..36 {
        let _ = m.decode_step(junk[pos - 20], pos, false, 0).unwrap();
    }
    m.restore_session(0, &parked).unwrap();
    for pos in 20..48 {
        let n = m.decode_step(toks[pos], pos, false, 0).unwrap().0;
        assert_eq!(n, expect[pos], "pasca-restore PSKP2 pos {pos}");
    }
    // Putaran file PSKP2 + restore ke slot lain.
    let parked2 = m.park_session_upto(0, 48).unwrap();
    let fpath = std::path::Path::new("/tmp/park_upto_test.pskp");
    parked2.save(fpath).unwrap();
    let loaded = pascal_moe::gpu_engine::ParkedSession::load(fpath).unwrap();
    assert_eq!(m.park_session_upto(0, 48).unwrap().len(), loaded.len());
    let _ = std::fs::remove_file(fpath);
}
