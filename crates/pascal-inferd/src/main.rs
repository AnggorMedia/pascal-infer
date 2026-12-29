//! pascal-inferd — server OpenAI-compatible untuk Quadro P4000 (sm_61).
//!
//! Tanpa `--model`, binary menjalankan probe T0.3 (versi + smoke-test
//! VmmArena) seperti sebelumnya. Dengan `--model` (+ opsional
//! `--registry models.json`), binary menyajikan HTTP di `--bind`
//! (default `127.0.0.1:18100`):
//!   GET  /healthz, GET /v1/models, GET /v1/stats, GET /metrics
//!   POST /v1/completions, POST /v1/chat/completions (non-stream + SSE)
//!   POST /admin/unload {model}  (bebaskan VRAM model; muat ulang otomatis saat dipakai)
//!
//! Arsitektur: setiap model dimiliki satu thread engine khusus (konteks
//! CUDA driver tidak boleh pindah thread); handler mengirim perintah
//! generasi lewat channel dan satu generasi berjalan dalam satu waktu
//! per model. Registry boleh memuat banyak model yang dimuat malas
//! (lazy) saat pertama dipakai; authed penuh oleh `PASCAL_INFERD_API_KEY`
//! bila dipasang (kecuali /healthz dan /metrics).
//!
//! Batasan v1: decoding greedy (sampling diabaikan), prompt chat
//! dibangun sebagai ChatML (keluarga Qwen), tools/function-calling
//! bersifat best-effort (instruksi tools disuntikkan ke prompt dan
//! keluaran JSON {\"tool_calls\":[...]} diparsing balik bila ada),
//! prefill token demi token lewat jalur decode. `stop` dan
//! `response_format: json_object` didukung (JSON diekstrak dari teks
//! mode non-stream); admission dibatasi PASCAL_INFERD_MAX_INFLIGHT
//! (kelebihan ditolak 429 + Retry-After). Registry: switch model
//! otomatis meng-unload model resident lain. Putus klien SSE
//! membebaskan slot engine.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Context as _, Result};
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use pascal_gguf::GgufSet;
use pascal_mem::{ArenaRole, VmmArena};
use pascal_moe::dense_gpu::DenseGpuModel;
use pascal_moe::gpu_engine::{GpuModel, ParkedSession};
use pascal_tok::Vocabulary;
use serde::Deserialize;
use serde_json::{json, Value};

enum GenEvent {
    Delta(String),
    Done { ids: Vec<u32>, prompt_len: usize, finish: String, final_text: Option<String> },
    Err(String),
}

#[derive(Clone, Copy, Default)]
struct StatsSnapshot {
    hits: u64,
    misses: u64,
    free_bytes: u64,
    total_bytes: u64,
    loaded: bool,
    active: usize,
    queued: usize,
    kv_used: u64,
    kv_capacity: u64,
    pc_entries: u64,
    pc_bytes: u64,
    pc_hits: u64,
    pc_misses: u64,
    pc_stores: u64,
}

#[derive(Clone)]
struct SessionReq {
    id: String,
    dir: PathBuf,
    model: String,
    ctx: usize,
    resume: bool,
    prefix: Vec<u32>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct SessionMetaFile {
    version: u32,
    model: String,
    ctx: usize,
    processed: Vec<u32>,
    updated: u64,
}

struct SessionBusyGuard {
    set: Arc<Mutex<HashSet<String>>>,
    id: String,
}

impl Drop for SessionBusyGuard {
    fn drop(&mut self) {
        if let Ok(mut s) = self.set.lock() {
            s.remove(&self.id);
        }
    }
}

enum EngineCmd {
    Generate {
        prompt: Vec<u32>,
        max_tokens: usize,
        stop: Vec<String>,
        sample: SampleParams,
        tx: mpsc::Sender<GenEvent>,
        session: Option<SessionReq>,
        reasoning_budget: Option<usize>,
        starts_think: bool,
    },
    Stats {
        tx: mpsc::Sender<StatsSnapshot>,
    },
    Unload {
        tx: mpsc::Sender<Result<(), String>>,
    },
    SetCacheBudget {
        reserve_mb: u64,
        wait_idle: bool,
        tx: mpsc::Sender<std::result::Result<u64, String>>,
    },
}

#[derive(Clone)]
struct ModelEntry {
    cmd_tx: mpsc::Sender<EngineCmd>,
    tok: Arc<Vocabulary>,
    eos_ids: Vec<u32>,
    ctx_len: usize,
    n_slots: usize,
    model_id: String,
    is_dense: bool,
    chat_env: Option<Arc<minijinja::Environment<'static>>>,
    def_temp: Option<f64>,
    def_top_p: Option<f64>,
    def_top_k: Option<i64>,
    reasoning_budget: Option<usize>,
    def_repeat_penalty: Option<f64>,
}

#[derive(Clone, Debug)]
struct ModelSpec {
    path: String,
    ctx: usize,
    slots: usize,
    def_temp: Option<f64>,
    def_top_p: Option<f64>,
    def_top_k: Option<i64>,
    reasoning_budget: Option<usize>,
    def_repeat_penalty: Option<f64>,
}

struct Metrics {
    requests: AtomicU64,
    errors: AtomicU64,
    generated_tokens: AtomicU64,
    prompt_tokens: AtomicU64,
    inflight: Arc<AtomicU64>,
    switch_rejected: AtomicU64,
}

impl Default for Metrics {
    fn default() -> Self {
        Self {
            requests: AtomicU64::new(0),
            errors: AtomicU64::new(0),
            generated_tokens: AtomicU64::new(0),
            prompt_tokens: AtomicU64::new(0),
            inflight: Arc::new(AtomicU64::new(0)),
            switch_rejected: AtomicU64::new(0),
        }
    }
}

/// Penjaga admission (rate-limit): menaikkan inflight saat dibuat,
/// menurun saat drop — termasuk saat klien SSE putus di tengah jalan.
struct InflightGuard(Arc<AtomicU64>);
impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

#[derive(Clone)]
struct AppState {
    models: Arc<Mutex<HashMap<String, Arc<ModelEntry>>>>,
    specs: HashMap<String, ModelSpec>,
    default_model: String,
    api_key: Option<String>,
    metrics: Arc<Metrics>,
    max_inflight: u64,
    started: std::time::Instant,
    last_switch_ms: Arc<Mutex<Option<std::time::Instant>>>,
    min_dwell: std::time::Duration,
    sessions_dir: PathBuf,
    session_busy: Arc<Mutex<HashSet<String>>>,
    dense_ids: HashSet<String>,
    sidecar_ids: HashSet<String>,
    sidecar_reserve_mb: u64,
}

#[derive(Deserialize, Default)]
struct ChatRequest {
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    tools: Option<Value>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    response_format: Option<Value>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    top_k: Option<i64>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default, alias = "repeat_penalty")]
    repetition_penalty: Option<f64>,
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
}

#[derive(Deserialize)]
struct ChatMessage {
    role: String,
    content: Value,
}

#[derive(Deserialize)]
struct CompletionRequest {
    prompt: Value,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    response_format: Option<Value>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    top_k: Option<i64>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default, alias = "repeat_penalty")]
    repetition_penalty: Option<f64>,
    #[serde(default)]
    session_id: Option<String>,
}

#[derive(Deserialize)]
struct UnloadRequest {
    #[serde(default)]
    model: Option<String>,
}

#[derive(Deserialize)]
struct VramRequest {
    /// `release`: bebaskan pool expert model MoE target kembali ke reserve
    /// penuh (sidecar mode). `grow`: pulihkan pool ke pagar 7408 MiB.
    /// Aksi menunggu engine idle bila `wait_idle` (default true).
    action: String,
    #[serde(default)]
    model: Option<String>,
    #[serde(default = "default_true")]
    wait_idle: bool,
}

fn default_true() -> bool { true }

fn err_response(status: StatusCode, msg: &str) -> Response {
    (
        status,
        Json(json!({"error": {"message": msg, "type": "invalid_request_error", "code": status.as_u16()}})),
    )
        .into_response()
}

fn err_response_retry(status: StatusCode, msg: &str, retry_after_secs: u64) -> Response {
    (
        status,
        [("retry-after", retry_after_secs.to_string())],
        Json(json!({"error": {"message": msg, "type": "server_error", "code": status.as_u16(), "retry_after": retry_after_secs}})),
    )
        .into_response()
}

/// Anti-thrash Fase 7 (T7.3): tolak switch model bila dwell minimum sejak
/// switch terakhir belum lewat. Mengembalikan respons 429+Retry-After.
fn dwell_reject(st: &AppState) -> Option<Response> {
    let last = st.last_switch_ms.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(t) = *last {
        let elapsed = t.elapsed();
        if elapsed < st.min_dwell {
            let wait = (st.min_dwell - elapsed).as_secs().max(1);
            st.metrics.switch_rejected.fetch_add(1, Ordering::Relaxed);
            eprintln!("switch model ditolak anti-thrash: tersisa {wait}s dari dwell minimum {} ms", st.min_dwell.as_millis());
            return Some(err_response_retry(
                StatusCode::TOO_MANY_REQUESTS,
                "switch model terlalu cepat (anti-thrash min-dwell), coba lagi sebentar",
                wait,
            ));
        }
    }
    None
}

fn mark_switch(st: &AppState) {
    *st.last_switch_ms.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::time::Instant::now());
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn session_paths(dir: &Path, id: &str) -> (PathBuf, PathBuf) {
    (dir.join(format!("{id}.json")), dir.join(format!("{id}.pskp")))
}

fn valid_session_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn try_acquire_session(st: &AppState, id: &str) -> Option<SessionBusyGuard> {
    let mut set = st.session_busy.lock().unwrap_or_else(|e| e.into_inner());
    if !set.insert(id.to_string()) {
        return None;
    }
    Some(SessionBusyGuard { set: st.session_busy.clone(), id: id.to_string() })
}

fn read_session_processed(dir: &Path, id: &str, model: &str, ctx: usize) -> Option<Vec<u32>> {
    let (mp, bp) = session_paths(dir, id);
    if !bp.is_file() { return None; }
    let txt = std::fs::read_to_string(&mp).ok()?;
    let meta: SessionMetaFile = serde_json::from_str(&txt).ok()?;
    if meta.version != 1 || meta.model != model || meta.ctx != ctx { return None; }
    if meta.processed.is_empty() || meta.processed.len() >= ctx { return None; }
    Some(meta.processed)
}

fn persist_session(
    eng: &mut Backend,
    slot: usize,
    sess: &SessionReq,
    processed: &[u32],
) -> Result<(), String> {
    let parked = eng.park_session_upto(slot, processed.len()).map_err(|e| format!("park: {e:#}"))?;
    let dir = &sess.dir;
    std::fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    let (mp, bp) = session_paths(dir, &sess.id);
    let pid = std::process::id();
    let tmp_b = dir.join(format!("{}.pskp.tmp.{pid}", sess.id));
    let tmp_m = dir.join(format!("{}.json.tmp.{pid}", sess.id));
    parked.save(&tmp_b).map_err(|e| format!("tulis blob: {e:#}"))?;
    let meta = SessionMetaFile {
        version: 1,
        model: sess.model.clone(),
        ctx: sess.ctx,
        processed: processed.to_vec(),
        updated: now_secs(),
    };
    let js = serde_json::to_string(&meta).map_err(|e| format!("json meta: {e}"))?;
    std::fs::write(&tmp_m, js).map_err(|e| format!("tulis meta: {e}"))?;
    std::fs::rename(&tmp_b, &bp).map_err(|e| format!("rename blob: {e}"))?;
    std::fs::rename(&tmp_m, &mp).map_err(|e| format!("rename meta: {e}"))?;
    Ok(())
}

struct PrefixEntry {
    tokens: Vec<u32>,
    blob: ParkedSession,
}

struct PrefixCache {
    entries: Vec<PrefixEntry>,
    bytes: usize,
    max_bytes: usize,
    min_tokens: usize,
    hits: u64,
    misses: u64,
    stores: u64,
}

impl PrefixCache {
    fn from_env() -> Self {
        let mb: usize = std::env::var("PASCAL_PREFIX_CACHE_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(256);
        let min_tokens: usize = std::env::var("PASCAL_PREFIX_CACHE_MIN_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8);
        Self {
            entries: Vec::new(),
            bytes: 0,
            max_bytes: mb.saturating_mul(1024 * 1024),
            min_tokens,
            hits: 0,
            misses: 0,
            stores: 0,
        }
    }
    fn lookup(&self, prompt: &[u32]) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None;
        for (i, e) in self.entries.iter().enumerate() {
            let n = e.tokens.len();
            if n < self.min_tokens || n >= prompt.len() {
                continue;
            }
            if prompt[..n] == e.tokens[..] && best.map_or(true, |(_, bn)| n > bn) {
                best = Some((i, n));
            }
        }
        best.map(|(i, _)| i)
    }
    fn insert(&mut self, tokens: Vec<u32>, blob: ParkedSession) {
        if self.max_bytes == 0 || tokens.len() < self.min_tokens {
            return;
        }
        let sz = blob.len();
        if sz == 0 || sz > self.max_bytes {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.tokens == tokens) {
            let old = self.entries.remove(pos);
            self.bytes = self.bytes.saturating_sub(old.blob.len());
        }
        while self.bytes + sz > self.max_bytes && !self.entries.is_empty() {
            let old = self.entries.remove(0);
            self.bytes = self.bytes.saturating_sub(old.blob.len());
        }
        self.bytes += sz;
        self.entries.push(PrefixEntry { tokens, blob });
        self.stores += 1;
    }
    fn remove(&mut self, idx: usize) {
        if idx < self.entries.len() {
            let old = self.entries.remove(idx);
            self.bytes = self.bytes.saturating_sub(old.blob.len());
        }
    }
}

struct PreparedPrompt {
    effective: Vec<u32>,
    session: Option<SessionReq>,
}

/// Tentukan prompt efektif untuk request: tanpa session_id -> prompt penuh;
/// dengan session_id yang state-nya ada di disk dan `processed` adalah
/// prefix token prompt penuh -> restore KV dan kirim hanya delta token.
/// Selain itu mulai sesi baru (prompt penuh).
fn prepare_session_prompt(
    st: &AppState,
    entry: &Arc<ModelEntry>,
    full_tokens: Vec<u32>,
    session_id: Option<&str>,
) -> Result<(PreparedPrompt, Option<SessionBusyGuard>), Response> {
    let Some(sid) = session_id else {
        return Ok((PreparedPrompt { effective: full_tokens, session: None }, None));
    };
    if !valid_session_id(sid) {
        return Err(err_response(
            StatusCode::BAD_REQUEST,
            "session_id tidak valid (1-128 karakter: A-Z a-z 0-9 _ -)",
        ));
    }
    let Some(guard) = try_acquire_session(st, sid) else {
        return Err(err_response_retry(
            StatusCode::CONFLICT,
            "session_id sedang dipakai request lain",
            1,
        ));
    };
    let prefix_opt = read_session_processed(&st.sessions_dir, sid, &entry.model_id, entry.ctx_len);
    let (effective, resume, prefix) = if let Some(prefix) = prefix_opt {
        if full_tokens.starts_with(&prefix) && full_tokens.len() > prefix.len() {
            let delta = full_tokens[prefix.len()..].to_vec();
            if std::env::var_os("PASCAL_SESSIONS_LOG").is_some() {
                eprintln!(
                    "sesi '{sid}' resume pada posisi {} (delta {} token)",
                    prefix.len(),
                    delta.len()
                );
            }
            (delta, true, prefix)
        } else {
            (full_tokens.clone(), false, Vec::new())
        }
    } else {
        (full_tokens.clone(), false, Vec::new())
    };
    let sess = SessionReq {
        id: sid.to_string(),
        dir: st.sessions_dir.clone(),
        model: entry.model_id.clone(),
        ctx: entry.ctx_len,
        resume,
        prefix,
    };
    Ok((PreparedPrompt { effective, session: Some(sess) }, Some(guard)))
}

/// Satu generasi aktif dalam scheduler batching engine thread.

/// Pembatas token reasoning (cermin `--reasoning-budget` llama.cpp):
/// setelah `budget` token di dalam <think>, token berikutnya dipaksa
/// menjadi </think> agar model segera beralih ke jawaban.
#[derive(Clone, Copy)]
struct ThinkBudget {
    budget: Option<usize>,
    open_id: Option<u32>,
    close_id: Option<u32>,
    in_think: bool,
    count: usize,
}

impl ThinkBudget {
    fn new(
        budget: Option<usize>,
        open_id: Option<u32>,
        close_id: Option<u32>,
        starts_think: bool,
    ) -> Self {
        Self {
            budget,
            open_id,
            close_id,
            in_think: starts_think && budget.is_some() && close_id.is_some(),
            count: 0,
        }
    }

    /// Terapkan pada token hasil sampling/argmax yang akan digenerasikan;
    /// kembalikan token yang benar-benar diteruskan.
    fn apply(&mut self, tok: u32) -> u32 {
        let Some(budget) = self.budget else { return tok };
        let Some(close_id) = self.close_id else { return tok };
        if !self.in_think {
            if self.open_id == Some(tok) {
                self.in_think = true;
                self.count = 0;
            }
            return tok;
        }
        if tok == close_id {
            self.in_think = false;
            return tok;
        }
        if self.count >= budget {
            self.in_think = false;
            return close_id;
        }
        self.count += 1;
        tok
    }
}

struct ActiveGen {
    slot: usize,
    prompt: Vec<u32>,
    prompt_idx: usize,
    gen: Vec<u32>,
    max_tokens: usize,
    pos: usize,
    prefix: Vec<u32>,
    prompt_len_total: usize,
    session: Option<SessionReq>,
    prev_text: String,
    stop: Vec<String>,
    sampling: bool,
    temp: f32,
    top_p: f32,
    top_k: i32,
    repeat_penalty: f32,
    repeat_last_n: i32,
    starts_think: bool,
    rng: u64,
    tx: mpsc::Sender<GenEvent>,
    tb: ThinkBudget,
}

fn parse_stop(v: &Option<Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(|x| x.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect(),
        _ => Vec::new(),
    }
}

fn try_admit(st: &AppState) -> Option<InflightGuard> {
    let n = st.metrics.inflight.fetch_add(1, Ordering::Relaxed) + 1;
    if st.max_inflight > 0 && n > st.max_inflight {
        st.metrics.inflight.fetch_sub(1, Ordering::Relaxed);
        return None;
    }
    Some(InflightGuard(st.metrics.inflight.clone()))
}

#[derive(Clone, Copy)]
struct SampleParams {
    sampling: bool,
    temp: f32,
    top_p: f32,
    top_k: i32,
    seed: u64,
    /// Repetition penalty (gaya llama.cpp): default 1.1 bila klien &
    /// registry tidak menyetel. Diterapkan ke `repeat_last_n` token
    /// terakhir yang dihasilkan sebelum sampling/argmax.
    repeat_penalty: f32,
    repeat_last_n: i32,
}

impl Default for SampleParams {
    fn default() -> Self {
        Self { sampling: false, temp: 0.0, top_p: 1.0, top_k: 0, seed: 0, repeat_penalty: 1.1, repeat_last_n: 64 }
    }
}

fn sample_params_of(temp: Option<f64>, top_p: Option<f64>, top_k: Option<i64>, seed: Option<u64>, repeat_penalty: Option<f64>) -> SampleParams {
    let t = temp.unwrap_or(1.0);
    let sampling = (temp.is_some() || top_p.is_some() || top_k.is_some()) && t > 0.0;
    SampleParams {
        sampling,
        temp: t as f32,
        top_p: top_p.unwrap_or(1.0) as f32,
        top_k: top_k.unwrap_or(0) as i32,
        seed: seed.unwrap_or(0),
        // Default 1.1 meniru llama-server (tanpa ini model mudah loop).
        repeat_penalty: repeat_penalty.unwrap_or(1.1) as f32,
        repeat_last_n: 64,
    }
}

/// Sampling efektif: parameter klien yang absen diisi default registry
/// per model (meniru `--temp/--top-p` yang di-hardcode llama-swap pada
/// profil incumbent). Eksplisit klien (termasuk temp=0 greedy) menang.
fn effective_sample_params(
    entry: &ModelEntry,
    temp: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<i64>,
    seed: Option<u64>,
    repeat_penalty: Option<f64>,
) -> SampleParams {
    sample_params_of(
        temp.or(entry.def_temp),
        top_p.or(entry.def_top_p),
        top_k.or(entry.def_top_k),
        seed,
        repeat_penalty.or(entry.def_repeat_penalty),
    )
}

fn rng_next(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 { x = 0x9E3779B97F4A7C15; }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x.wrapping_mul(0x2545F4914F6CDD1D)
}

fn rng_f64(state: &mut u64) -> f64 {
    (rng_next(state) >> 11) as f64 / (1u64 << 53) as f64
}

/// Repetition penalty gaya llama.cpp: token unik pada `last_n` token
/// terakhir yang dihasilkan didiskon — logit positif dibagi `penalty`,
/// logit negatif dikali `penalty`. Mengembalikan salinan logits termodifikasi.
fn apply_repeat_penalty(logits: &[f32], history: &[u32], last_n: usize, penalty: f32) -> Vec<f32> {
    let mut out = logits.to_vec();
    if penalty <= 1.0 || last_n == 0 || history.is_empty() {
        return out;
    }
    let start = history.len().saturating_sub(last_n);
    let mut seen: Vec<u32> = Vec::new();
    for &t in &history[start..] {
        if !seen.contains(&t) {
            seen.push(t);
        }
    }
    for t in seen {
        if let Some(v) = out.get_mut(t as usize) {
            if *v > 0.0 { *v /= penalty; } else { *v *= penalty; }
        }
    }
    out
}

/// Sampling token dari logits (OpenAI semantics): temperature scaling,
/// top-k filter, top-p (nucleus) filter, lalu undian ter-seed.
/// temp<=0 atau top_k==1 -> argmax deterministik.
fn sample_token(logits: &[f32], temp: f32, top_p: f32, top_k: i32, rng: &mut u64) -> u32 {
    let n = logits.len();
    if n == 0 { return 0; }
    let argmax = logits.iter().enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i).unwrap_or(0);
    if !(temp > 0.0) || top_k == 1 { return argmax as u32; }
    let maxl = logits[argmax];
    let mut probs: Vec<f32> = logits.iter().map(|&l| ((l - maxl) / temp).exp()).collect();
    for p in probs.iter_mut() { if !p.is_finite() { *p = 0.0; } }
    if top_k > 0 && (top_k as usize) < n {
        let mut sorted = probs.clone();
        let kth = n - top_k as usize;
        sorted.select_nth_unstable_by(kth, |a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let thr = sorted[kth];
        for p in probs.iter_mut() { if *p < thr { *p = 0.0; } }
    }
    if top_p < 1.0 {
        let total: f64 = probs.iter().map(|&p| p as f64).sum();
        if total > 0.0 {
            let mut idx: Vec<u32> = (0..n as u32).collect();
            idx.sort_unstable_by(|&a, &b| probs[b as usize].partial_cmp(&probs[a as usize]).unwrap_or(std::cmp::Ordering::Equal));
            let mut keep = vec![false; n];
            let mut cum = 0.0f64;
            for &i in &idx {
                cum += probs[i as usize] as f64 / total;
                keep[i as usize] = true;
                if cum >= top_p as f64 { break; }
            }
            for i in 0..n { if !keep[i] { probs[i] = 0.0; } }
        }
    }
    let total: f64 = probs.iter().map(|&p| p as f64).sum();
    if !(total > 0.0) { return argmax as u32; }
    let mut r = rng_f64(rng) * total;
    for (i, &p) in probs.iter().enumerate() {
        r -= p as f64;
        if r <= 0.0 { return i as u32; }
    }
    argmax as u32
}

fn rate_limited_response() -> Response {
    (
        StatusCode::TOO_MANY_REQUESTS,
        [("retry-after", "1")],
        Json(json!({"error": {"message": "server sibuk: antrean penuh, coba lagi sebentar", "type": "rate_limit_error", "code": 429}})),
    )
        .into_response()
}

struct DenseBackend {
    model: DenseGpuModel,
    want_logits: bool,
    last_logits: Vec<f32>,
}

enum Backend {
    Moe(GpuModel),
    Dense(DenseBackend),
}

impl Backend {
    fn is_dense(&self) -> bool { matches!(self, Backend::Dense(_)) }
    fn reset_session(&mut self, slot: usize) -> Result<()> {
        match self {
            Backend::Moe(m) => m.reset_session(slot),
            Backend::Dense(_) => Ok(()),
        }
    }
    fn decode_batch(&mut self, tokens: &[u32], poss: &[usize], slots: &[usize]) -> Result<Vec<u32>> {
        match self {
            Backend::Moe(m) => m.decode_batch(tokens, poss, slots),
            Backend::Dense(d) => {
                let (nx, lgs) = d.model.decode_batch_slots(tokens, poss, slots, d.want_logits)?;
                if d.want_logits { d.last_logits = lgs; }
                Ok(nx)
            }
        }
    }
    fn set_want_logits(&mut self, want: bool) {
        match self {
            Backend::Moe(m) => m.set_want_logits(want),
            Backend::Dense(d) => d.want_logits = want,
        }
    }
    fn take_logits(&mut self) -> Vec<f32> {
        match self {
            Backend::Moe(m) => m.take_logits(),
            Backend::Dense(d) => std::mem::take(&mut d.last_logits),
        }
    }
    fn fill_hot(&mut self, budget: usize) -> Result<()> {
        match self {
            Backend::Moe(m) => m.fill_hot(budget),
            Backend::Dense(_) => Ok(()),
        }
    }
    fn kv_pages_used(&self, poss: &[usize]) -> (u64, u64) {
        match self {
            Backend::Moe(m) => m.kv_pages_used(poss),
            Backend::Dense(d) => d.model.kv_pages_used(poss),
        }
    }
    fn ctx_mem_info(&self) -> (u64, u64) {
        match self {
            Backend::Moe(m) => m.ctx_mem_info(),
            Backend::Dense(d) => d.model.vram_info(),
        }
    }
    fn vocab(&self) -> usize {
        match self {
            Backend::Moe(m) => m.vocab,
            Backend::Dense(d) => d.model.vocab(),
        }
    }
    fn cache_stats(&self) -> (u64, u64) {
        match self {
            Backend::Moe(m) => (m.cache.hits, m.cache.misses),
            Backend::Dense(_) => (0, 0),
        }
    }
    fn restore_session(&mut self, slot: usize, blob: &ParkedSession) -> Result<()> {
        match self {
            Backend::Moe(m) => m.restore_session(slot, blob),
            Backend::Dense(d) => d.model.restore_blob_slot(slot, blob.as_slice()),
        }
    }
    fn park_session_upto(&mut self, slot: usize, n: usize) -> Result<ParkedSession> {
        match self {
            Backend::Moe(m) => m.park_session_upto(slot, n),
            Backend::Dense(d) => d.model.park_blob_slot(slot, n).map(ParkedSession::from_data),
        }
    }
    fn prefill(&mut self, tokens: &[u32], start: usize, slot: usize) -> Result<()> {
        match self {
            Backend::Dense(d) => d.model.prefill_slot(tokens, start, slot),
            Backend::Moe(m) => m.prefill(slot, tokens, start),
        }
    }
    fn resize_cache_reserve(&mut self, reserve_mb: u64, allow_resize: bool) -> Result<u64> {
        match self {
            Backend::Moe(m) => m.resize_cache_reserve(reserve_mb, allow_resize),
            Backend::Dense(_) => Ok(0),
        }
    }
}

/// HTTP/1.0 satu permintaan singkat ke llama-swap untuk arbiter (docs/12
/// Fase 1). Best-effort: None bila gagal — pemanggil melanjutkan apa adanya.
fn arbiter_http(hostport: &str, request: &str) -> Option<String> {
    use std::io::{Read, Write};
    use std::net::{TcpStream, ToSocketAddrs};
    let addr = hostport.to_socket_addrs().ok()?.next()?;
    let mut stream = TcpStream::connect_timeout(&addr, std::time::Duration::from_secs(3)).ok()?;
    stream.set_read_timeout(Some(std::time::Duration::from_secs(5))).ok()?;
    stream.write_all(request.as_bytes()).ok()?;
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    loop {
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                if buf.len() > 1 << 20 { break; }
            }
            Err(_) => break,
        }
    }
    Some(String::from_utf8_lossy(&buf).into_owned())
}

/// Arbiter lintas-engine (docs/12 Fase 1): sebelum pascal memuat model,
/// kosongkan GPU dari llama-swap agar tidak tabrakan VRAM (insiden F5b:
/// engine yang kalah muat gagal HTTP 500). URL dari
/// `PASCAL_ARBITER_LLAMA_SWAP_URL` (default `http://127.0.0.1:8080`;
/// `off`/kosong mematikan). Best-effort dengan batas waktu: kegagalan
/// hanya dicatat — pagar VRAM GpuModel tetap pengaman terakhir.
fn arbiter_unload_llama_swap() {
    let url = std::env::var("PASCAL_ARBITER_LLAMA_SWAP_URL")
        .unwrap_or_else(|_| "http://127.0.0.1:8080".to_string());
    let hostport = url.trim().trim_start_matches("http://").trim_start_matches("https://")
        .split('/').next().unwrap_or("");
    if hostport.is_empty() || hostport.eq_ignore_ascii_case("off") {
        return;
    }
    let post = format!("POST /api/models/unload HTTP/1.0\r\nHost: {hostport}\r\nContent-Length: 0\r\n\r\n");
    match arbiter_http(hostport, &post) {
        Some(r) if r.starts_with("HTTP/") => {
            eprintln!("arbiter: POST llama-swap /api/models/unload -> {}", r.lines().next().unwrap_or("?"));
        }
        _ => {
            eprintln!("arbiter: llama-swap tidak terjangkau di {hostport}; lanjut tanpa unload");
            return;
        }
    }
    // Tunggu sampai tidak ada model llama-swap berstatus loaded/loading.
    let get = format!("GET /v1/models HTTP/1.0\r\nHost: {hostport}\r\n\r\n");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        match arbiter_http(hostport, &get) {
            Some(body) if !body.contains("\"value\":\"loaded\"") && !body.contains("\"value\":\"loading\"") => break,
            _ => {
                if std::time::Instant::now() >= deadline {
                    eprintln!("arbiter: timeout menunggu llama-swap kosong; lanjut apa adanya");
                    break;
                }
                std::thread::sleep(std::time::Duration::from_secs(1));
            }
        }
    }
}

/// Thread engine: memiliki GpuModel/DenseGpuModel dan menjalankan generasi
/// (lockstep batching antar-request konkuren via `decode_batch`).
/// Perintah Stats/Unload disela di antara langkah batch.
fn engine_thread(
    spec: ModelSpec,
    tok: Arc<Vocabulary>,
    eos_ids: Vec<u32>,
    rx: mpsc::Receiver<EngineCmd>,
    ready: mpsc::Sender<Result<(), String>>,
) {
    let load = |spec: &ModelSpec| -> Result<Backend, String> {
        // Arbiter: bebaskan GPU dari llama-swap sebelum memuat (docs/12).
        arbiter_unload_llama_swap();
        let path = Path::new(&spec.path);
        let arch = GgufSet::open(path).ok()
            .and_then(|set| set.arch().map(|a| a.to_string()))
            .unwrap_or_default();
        if arch == "qwen2" {
            DenseGpuModel::open_with_slots(path, spec.ctx, spec.slots.max(1))
                .map(|model| Backend::Dense(DenseBackend { model, want_logits: false, last_logits: Vec::new() }))
                .map_err(|e| format!("{e:#}"))
        } else {
            GpuModel::open_with_slots(path, spec.ctx, 0, spec.slots.max(1))
                .map(Backend::Moe)
                .map_err(|e| format!("{e:#}"))
        }
    };
    let mut eng: Option<Backend> = match load(&spec) {
        Ok(e) => Some(e),
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    if ready.send(Ok(())).is_err() {
        return;
    }
    let n_slots = spec.slots.max(1);
    let mut needs_warmup = true;
    let mut free_slots: Vec<usize> = (0..n_slots).rev().collect();
    let mut active: Vec<ActiveGen> = Vec::new();
    let mut queue: std::collections::VecDeque<EngineCmd> = std::collections::VecDeque::new();
    let mut deferred_unload: Option<mpsc::Sender<Result<(), String>>> = None;
    let mut deferred_budget: Option<(u64, mpsc::Sender<std::result::Result<u64, String>>)> = None;
    let mut prefix_cache = PrefixCache::from_env();
    // Arbiter idle-unload (docs/12 Fase 1): 0 = mati. Diperbarui setiap
    // putaran loop yang masih ada generasi aktif.
    let idle_unload_secs: u64 = std::env::var("PASCAL_IDLE_UNLOAD_SECS")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut last_activity = std::time::Instant::now();

    // Proses satu perintah non-Generate segera; Generate masuk antrean.
    fn handle_control(
        cmd: EngineCmd,
        eng: &mut Option<Backend>,
        spec: &ModelSpec,
        queue: &mut std::collections::VecDeque<EngineCmd>,
        active: &[ActiveGen],
        pc: &PrefixCache,
        deferred_budget: &mut Option<(u64, mpsc::Sender<std::result::Result<u64, String>>)>,
    ) -> bool {
        match cmd {
            EngineCmd::Generate { .. } => {
                queue.push_back(cmd);
                false
            }
            EngineCmd::Stats { tx } => {
                let poss: Vec<usize> = active.iter().map(|a| a.pos).collect();
                let snap = match eng.as_ref() {
                    Some(e) => {
                        let (free, total) = e.ctx_mem_info();
                        let (kv_used, kv_capacity) = e.kv_pages_used(&poss);
                        let (hits, misses) = e.cache_stats();
                        StatsSnapshot {
                            hits,
                            misses,
                            free_bytes: free,
                            total_bytes: total,
                            loaded: true,
                            active: active.len(),
                            queued: queue.len(),
                            kv_used,
                            kv_capacity,
                            pc_entries: pc.entries.len() as u64,
                            pc_bytes: pc.bytes as u64,
                            pc_hits: pc.hits,
                            pc_misses: pc.misses,
                            pc_stores: pc.stores,
                        }
                    }
                    None => StatsSnapshot {
                        active: active.len(),
                        queued: queue.len(),
                        ..Default::default()
                    },
                };
                let _ = tx.send(snap);
                let _ = spec;
                false
            }
            EngineCmd::SetCacheBudget { reserve_mb, wait_idle, tx } => {
                if let Some((_, old_tx)) = deferred_budget.take() {
                    let _ = old_tx.send(Err("dibatalkan permintaan budget baru".to_string()));
                }
                let busy = !active.is_empty();
                let r = match eng.as_mut() {
                    Some(e) => {
                        if busy && wait_idle {
                            match e.resize_cache_reserve(reserve_mb, false) {
                                Ok(cap) => Ok(cap),
                                Err(_) => {
                                    *deferred_budget = Some((reserve_mb, tx));
                                    return false;
                                }
                            }
                        } else {
                            e.resize_cache_reserve(reserve_mb, !busy)
                                .map_err(|e| format!("{e:#}"))
                        }
                    }
                    None => Err("model tidak termuat".to_string()),
                };
                let _ = tx.send(r);
                false
            }
            EngineCmd::Unload { tx } => {
                *eng = None;
                let _ = tx.send(Ok(()));
                false
            }
        }
    }

    loop {
        if !active.is_empty() {
            last_activity = std::time::Instant::now();
        }
        if active.is_empty() {
            if let Some((res, tx)) = deferred_budget.take() {
                let r = match eng.as_mut() {
                    Some(e) => e.resize_cache_reserve(res, true).map_err(|e| format!("{e:#}")),
                    None => Err("model tidak termuat".to_string()),
                };
                let _ = tx.send(r);
            }
            if let Some(tx) = deferred_unload.take() {
                eng = None;
                let _ = tx.send(Ok(()));
            }
        }
        if active.is_empty() && queue.is_empty() {
            // Idle: isi cache expert panas agar request berikut lebih cepat.
            if let Some(e) = eng.as_mut() {
                let _ = e.fill_hot(128);
            }
            // Arbiter idle-unload: bila model termuat dan sudah idle
            // >= PASCAL_IDLE_UNLOAD_SECS, bebaskan VRAM untuk engine lain
            // (llama-swap memuat sendiri pada request berikutnya).
            let wait = if eng.is_some() && idle_unload_secs > 0 {
                let elapsed = last_activity.elapsed().as_secs();
                if elapsed >= idle_unload_secs {
                    eng = None;
                    eprintln!("arbiter: idle {}s tanpa request — model di-unload (VRAM bebas untuk engine lain)", idle_unload_secs);
                    continue;
                }
                std::time::Duration::from_secs(idle_unload_secs - elapsed)
            } else {
                std::time::Duration::from_secs(3600)
            };
            match rx.recv_timeout(wait) {
                Ok(cmd) => {
                    if handle_control(cmd, &mut eng, &spec, &mut queue, &active, &prefix_cache, &mut deferred_budget) {
                        break;
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        // Drain perintah yang menunggu tanpa memblokir.
        while let Ok(cmd) = rx.try_recv() {
            match cmd {
                EngineCmd::Unload { tx } if !active.is_empty() => {
                    deferred_unload = Some(tx);
                }
                other => {
                    if handle_control(other, &mut eng, &spec, &mut queue, &active, &prefix_cache, &mut deferred_budget) {
                        break;
                    }
                }
            }
        }
        // Admit antrean ke slot kosong.
        while active.len() < n_slots {
            let Some(slot) = free_slots.pop() else { break };
            let Some(cmd) = queue.pop_front() else {
                free_slots.push(slot);
                break;
            };
            match cmd {
                EngineCmd::Generate { prompt, max_tokens, stop, sample, tx, session, reasoning_budget, starts_think } => {
                    if eng.is_none() {
                        match load(&spec) {
                            Ok(e) => {
                                eng = Some(e);
                                needs_warmup = true;
                            }
                            Err(e) => {
                                let _ = tx.send(GenEvent::Err(format!("muat ulang model: {e}")));
                                free_slots.push(slot);
                                continue;
                            }
                        }
                    }
                    if needs_warmup {
                        // Warmup pasca-load: langkah decode pertama setelah konteks
                        // CUDA dibuat/dibuat-ulang di thread ini kadang gagal launch
                        // (rmsnorm, pesan error kosong) sekali lalu pulih. Satu
                        // langkah dummy + retry di sini menyerapnya.
                        let bos = tok.default_bos.unwrap_or(1);
                        let mut warmed = false;
                        for _ in 0..3 {
                            let e = eng.as_mut().unwrap();
                            let _ = e.reset_session(slot);
                            match e.decode_batch(&[bos], &[0], &[slot]) {
                                Ok(_) => {
                                    warmed = true;
                                    break;
                                }
                                Err(err) => {
                                    eprintln!("warmup decode gagal (slot {slot}): {err:#}");
                                }
                            }
                        }
                        if !warmed {
                            let _ = tx.send(GenEvent::Err("warmup decode pasca-load gagal".to_string()));
                            free_slots.push(slot);
                            continue;
                        }
                        needs_warmup = false;
                    }
                    let e = eng.as_mut().unwrap();
                    if e.reset_session(slot).is_err() {
                        free_slots.push(slot);
                        continue;
                    }
                    let mut prefix: Vec<u32> = Vec::new();
                    let mut start_pos = 0usize;
                    if let Some(sess) = &session {
                        if sess.resume {
                            let (_, bp) = session_paths(&sess.dir, &sess.id);
                            let blob = match ParkedSession::load(&bp) {
                                Ok(b) => b,
                                Err(err) => {
                                    let _ = tx.send(GenEvent::Err(format!("task gagal memuat sesi: {err:#}")));
                                    free_slots.push(slot);
                                    continue;
                                }
                            };
                            if let Err(err) = e.restore_session(slot, &blob) {
                                let _ = tx.send(GenEvent::Err(format!("task gagal restore sesi: {err:#}")));
                                free_slots.push(slot);
                                continue;
                            }
                            prefix = sess.prefix.clone();
                            start_pos = prefix.len();
                        }
                    }
                    let mut prompt = if prompt.is_empty() {
                        vec![tok.default_bos.unwrap_or(1)]
                    } else {
                        prompt
                    };
                    if session.is_none() && prefix_cache.max_bytes > 0 {
                        if let Some(ei) = prefix_cache.lookup(&prompt) {
                            let plen = prefix_cache.entries[ei].tokens.len();
                            match e.restore_session(slot, &prefix_cache.entries[ei].blob) {
                                Ok(()) => {
                                    prefix_cache.hits += 1;
                                    prefix = prefix_cache.entries[ei].tokens.clone();
                                    start_pos = plen;
                                    prompt = prompt[plen..].to_vec();
                                    if std::env::var_os("PASCAL_SESSIONS_LOG").is_some() {
                                        eprintln!(
                                            "prefix cache hit {} token (delta {} token)",
                                            plen,
                                            prompt.len()
                                        );
                                    }
                                }
                                Err(err) => {
                                    eprintln!("prefix cache restore gagal: {err:#}");
                                    prefix_cache.remove(ei);
                                    let _ = e.reset_session(slot);
                                    prefix_cache.misses += 1;
                                }
                            }
                        } else {
                            prefix_cache.misses += 1;
                        }
                    }
                    let prompt_len_total = start_pos + prompt.len();
                    if prompt_len_total >= spec.ctx {
                        let _ = tx.send(GenEvent::Err(format!("prompt {} token melebihi konteks {} token", prompt_len_total, spec.ctx)));
                        free_slots.push(slot);
                        continue;
                    }
                    let rng_init = if sample.seed != 0 {
                        sample.seed
                    } else {
                        0x9E3779B97F4A7C15u64
                            ^ ((slot as u64 + 1).wrapping_mul(0xBF58476D1CE4E5B9))
                            ^ now_secs().wrapping_mul(1_000_003)
                    };
                    // Dense: prefill chunked/batched untuk semua token prompt
                    // kecuali token terakhir; token terakhir diproses di loop
                    // biasa untuk menghasilkan token pertama (logits/sampling).
                    let mut prompt_idx_init = 0usize;
                    let mut pos_init = start_pos;
                    if prompt.len() > 1 {
                        if let Err(err) = e.prefill(&prompt[..prompt.len() - 1], start_pos, slot) {
                            let _ = tx.send(GenEvent::Err(format!("prefill dense gagal: {err:#}")));
                            free_slots.push(slot);
                            continue;
                        }
                        prompt_idx_init = prompt.len() - 1;
                        pos_init = start_pos + prompt.len() - 1;
                    }
                    active.push(ActiveGen {
                        slot,
                        prompt,
                        prompt_idx: prompt_idx_init,
                        gen: Vec::new(),
                        max_tokens,
                        pos: pos_init,
                        prefix,
                        prompt_len_total,
                        session,
                        prev_text: String::new(),
                        stop,
                        sampling: sample.sampling,
                        temp: sample.temp,
                        top_p: sample.top_p,
                        top_k: sample.top_k,
                        repeat_penalty: sample.repeat_penalty,
                        repeat_last_n: sample.repeat_last_n,
                        starts_think,
                        rng: rng_init,
                        tx,
                        tb: ThinkBudget::new(
                            reasoning_budget,
                            tok.special_id("<think>"),
                            tok.special_id("</think>"),
                            starts_think,
                        ),
                    });
                }
                other => {
                    // Stats/Unload yang terlewat boleh diproses belakangan:
                    // kembalikan ke belakang antrean lalu berhenti admit.
                    queue.push_back(other);
                    free_slots.push(slot);
                    break;
                }
            }
        }
        if active.is_empty() {
            continue;
        }
        // Satu langkah lockstep untuk semua generasi aktif.
        let e = eng.as_mut().unwrap();
        let tokens: Vec<u32> = active
            .iter()
            .map(|a| {
                if a.prompt_idx < a.prompt.len() {
                    a.prompt[a.prompt_idx]
                } else {
                    *a.gen.last().unwrap_or(&a.prompt[a.prompt_idx - 1])
                }
            })
            .collect();
        let poss: Vec<usize> = active.iter().map(|a| a.pos).collect();
        let slots: Vec<usize> = active.iter().map(|a| a.slot).collect();
        let any_sampling = active.iter().any(|a| a.sampling || a.repeat_penalty > 1.0 || (a.starts_think && a.gen.is_empty()));
        e.set_want_logits(any_sampling);
        let step_res = e.decode_batch(&tokens, &poss, &slots);
        let mut overrides: Vec<Option<u32>> = vec![None; active.len()];
        if any_sampling && step_res.is_ok() {
            let logits_all = e.take_logits();
            let vocab = e.vocab();
            if vocab > 0 && logits_all.len() >= active.len() * vocab {
                for (idx, a) in active.iter_mut().enumerate() {
                    if a.sampling || a.repeat_penalty > 1.0 || (a.starts_think && a.gen.is_empty()) {
                        let row = &logits_all[idx * vocab..(idx + 1) * vocab];
                        let mut owned = apply_repeat_penalty(row, &a.gen, a.repeat_last_n.max(0) as usize, a.repeat_penalty);
                        // Think-persistence guard: prompt dibuka <think>
                        // (enable_thinking) tetapi model menutup think di
                        // token pertama (`</think>` instan) lalu merencanakan
                        // di channel konten — terukur di LFM3 (incumbent
                        // pada prompt identik tetap berpikir). Token pertama
                        // dilarang menjadi penutup; matikan dengan
                        // PASCAL_NO_THINK_PERSIST_GUARD=1.
                        if a.starts_think && a.gen.is_empty()
                            && std::env::var_os("PASCAL_NO_THINK_PERSIST_GUARD").is_none() {
                            if let Some(cid) = a.tb.close_id {
                                if let Some(v) = owned.get_mut(cid as usize) {
                                    *v = f32::NEG_INFINITY;
                                }
                            }
                        }
                        // Jalur greedy: paksa argmax (temp=0) atas logits
                        // terpenalti — sample_token menanganinya.
                        let t = if a.sampling { a.temp } else { 0.0 };
                        overrides[idx] = Some(sample_token(&owned, t, a.top_p, a.top_k, &mut a.rng));
                    }
                }
            }
        }
        let mut nexts = match step_res {
            Ok(n) => n,
            Err(err) => {
                for a in active.drain(..) {
                    let _ = a.tx.send(GenEvent::Err(err.to_string()));
                    free_slots.push(a.slot);
                }
                continue;
            }
        };
        let mut i = 0usize;
        while i < active.len() {
            let was_prompt = active[i].prompt_idx < active[i].prompt.len();
            active[i].pos += 1;
            if was_prompt {
                active[i].prompt_idx += 1;
            }
            let produced_raw = overrides[i].unwrap_or(nexts[i]);
            let produced = if active[i].prompt_idx >= active[i].prompt.len() {
                active[i].tb.apply(produced_raw)
            } else {
                produced_raw
            };
            // Token hasil langkah ini menjadi kandidat generasi bila
            // prompt sudah habis (termasuk tepat di akhir prefill).
            let mut finished: Option<(bool, String)> = None; // (ok, finish_reason)
            let mut final_text: Option<String> = None;
            if active[i].prompt_idx >= active[i].prompt.len() {
                if eos_ids.contains(&produced) {
                    finished = Some((true, "stop".to_string()));
                } else {
                    active[i].gen.push(produced);
                    let text = tok.decode(&active[i].gen);
                    // Urutan stop klien: potong teks pada kemunculan pertama.
                    let mut stop_at: Option<usize> = None;
                    for s in &active[i].stop {
                        if let Some(idx) = text.find(s.as_str()) {
                            stop_at = Some(stop_at.map_or(idx, |m: usize| m.min(idx)));
                        }
                    }
                    if let Some(idx) = stop_at {
                        let truncated = text[..idx].to_string();
                        let delta = truncated
                            .strip_prefix(&active[i].prev_text)
                            .unwrap_or("")
                            .to_string();
                        if !delta.is_empty() {
                            let _ = active[i].tx.send(GenEvent::Delta(delta));
                        }
                        active[i].prev_text = truncated.clone();
                        final_text = Some(truncated);
                        finished = Some((true, "stop".to_string()));
                    } else {
                        // Streaming: emit hanya sampai batas UTF-8 lengkap;
                        // ekor tak lengkap ditahan untuk token berikutnya
                        // (emoji multi-byte tidak lagi jadi �/hilang).
                        let safe = tok.decode_partial(&active[i].gen);
                        let delta = safe.strip_prefix(&active[i].prev_text).unwrap_or("").to_string();
                        active[i].prev_text = safe;
                        if active[i].tx.send(GenEvent::Delta(delta)).is_err() {
                            // Klien putus (SSE): slot dibebaskan di bawah; jangan simpan sesi.
                            finished = Some((false, "stop".to_string()));
                        } else if active[i].gen.len() >= active[i].max_tokens.max(1) || active[i].pos >= spec.ctx {
                            finished = Some((true, "length".to_string()));
                        }
                    }
                }
            }
            if let Some((normal_done, reason)) = finished {
                if normal_done {
                    // Flush ekor yang tertahan decode_partial agar
                    // rakitan streaming==teks final (non-stream).
                    let full = tok.decode(&active[i].gen);
                    if let Some(rest) = full.strip_prefix(&active[i].prev_text) {
                        if !rest.is_empty() {
                            let _ = active[i].tx.send(GenEvent::Delta(rest.to_string()));
                        }
                    }
                }
                let a = active.remove(i);
                nexts.remove(i);
                overrides.remove(i);
                if normal_done {
                    let mut processed = Vec::with_capacity(
                        a.prefix.len() + a.prompt.len() + a.gen.len(),
                    );
                    processed.extend_from_slice(&a.prefix);
                    processed.extend_from_slice(&a.prompt);
                    processed.extend_from_slice(&a.gen);
                    processed.truncate(a.pos.min(processed.len()));
                    if let Some(sess) = &a.session {
                        if let Err(err) = persist_session(e, a.slot, sess, &processed) {
                            eprintln!("simpan sesi '{}' gagal: {err}", sess.id);
                        }
                    } else if prefix_cache.max_bytes > 0 && processed.len() >= prefix_cache.min_tokens {
                        match e.park_session_upto(a.slot, processed.len()) {
                            Ok(blob) => prefix_cache.insert(processed, blob),
                            Err(err) => eprintln!("simpan prefix cache gagal: {err:#}"),
                        }
                    }
                }
                let prompt_len = a.prompt_len_total;
                free_slots.push(a.slot);
                let _ = a.tx.send(GenEvent::Done {
                    ids: a.gen.clone(),
                    prompt_len,
                    finish: reason,
                    final_text,
                });
                continue;
            }
            i += 1;
        }
    }
}

/// Unload satu entry; menunggu sampai thread engine benar-benar melepas
/// VRAM (ditunda otomatis bila masih ada generasi aktif). False = timeout.
async fn unload_entry(entry: Arc<ModelEntry>) -> bool {
    let (tx, rx) = mpsc::channel::<Result<(), String>>();
    if entry.cmd_tx.send(EngineCmd::Unload { tx }).is_err() {
        return false;
    }
    let waited = tokio::time::timeout(
        std::time::Duration::from_secs(300),
        tokio::task::spawn_blocking(move || rx.recv()),
    )
    .await;
    matches!(waited, Ok(Ok(Ok(Ok(())))))
}

/// Bebaskan semua model lain yang sedang resident (pagar VRAM global hanya
/// cukup untuk satu model): dipakai saat switch model lewat registry (T6.5).
async fn unload_other_loaded(st: &AppState, keep_id: &str) {
    let others: Vec<Arc<ModelEntry>> = st
        .models
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .filter(|e| e.model_id != keep_id)
        .cloned()
        .collect();
    for e in others {
        if query_stats(e.clone()).await.loaded {
            let _ = unload_entry(e).await;
        }
    }
}

/// Mode A: bebaskan model dense lain yang resident, tetapi JANGAN
/// meng-unload model MoE pendamping (sidecar co-resident).
async fn unload_other_dense(st: &AppState, keep_id: &str) {
    let others: Vec<Arc<ModelEntry>> = st
        .models
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .filter(|e| e.model_id != keep_id && st.dense_ids.contains(&e.model_id))
        .cloned()
        .collect();
    for e in others {
        if query_stats(e.clone()).await.loaded {
            let _ = unload_entry(e).await;
        }
    }
}

/// Muat (atau ambil) entry model dari registry. Pemuatan pertama terjadi
/// di thread engine baru; pemanggil async menunggu kesiapan.
async fn get_entry(st: &AppState, model: Option<&str>) -> Result<Arc<ModelEntry>, Response> {
    let id = model.unwrap_or(&st.default_model).to_string();
    let is_sidecar = st.sidecar_ids.contains(&id);
    let existing = {
        st.models.lock().unwrap_or_else(|e| e.into_inner()).get(&id).cloned()
    };
    if let Some(e) = existing {
        // Entry ada tetapi engine-nya unloaded sementara model lain resident:
        // bebaskan model lain dulu agar muat ulang tidak OOM.
        if !query_stats(e.clone()).await.loaded {
            if let Some(r) = dwell_reject(st) {
                return Err(r);
            }
            if is_sidecar {
                unload_other_dense(st, &id).await;
                if let Err(r) = shrink_moe_for_sidecar(st).await {
                    return Err(r);
                }
            } else {
                unload_other_loaded(st, &id).await;
            }
            mark_switch(st);
        }
        return Ok(e);
    }
    let Some(spec) = st.specs.get(&id).cloned() else {
        let known: Vec<&String> = st.specs.keys().collect();
        return Err(err_response(
            StatusCode::NOT_FOUND,
            &format!("model '{id}' tidak terdaftar; yang tersedia: {known:?}"),
        ));
    };
    // Model baru yang valid: bebaskan model resident lain sebelum memuat
    // (T6.5). Validasi registry harus lebih dulu agar id salah tidak
    // meng-unload model yang sedang resident.
    if let Some(r) = dwell_reject(st) {
        return Err(r);
    }
    if is_sidecar {
        unload_other_dense(st, &id).await;
        if let Err(r) = shrink_moe_for_sidecar(st).await {
            return Err(r);
        }
    } else {
        unload_other_loaded(st, &id).await;
    }
    let id2 = id.clone();
    let entry = tokio::task::spawn_blocking(move || load_entry(spec, id2)).await;
    match entry {
        Ok(Ok(e)) => {
            let arc = Arc::new(e);
            st.models
                .lock()
                .unwrap_or_else(|x| x.into_inner())
                .insert(id, arc.clone());
            mark_switch(st);
            Ok(arc)
        }
        // Fase 7 (T7.4): kegagalan muat (termasuk VRAM tidak cukup) adalah
        // kondisi tidak-siap sementara -> 503 + Retry-After, bukan 500/OOM mentah.
        Ok(Err(msg)) => {
            eprintln!("muat model {id} gagal: {msg}");
            Err(err_response_retry(
                StatusCode::SERVICE_UNAVAILABLE,
                &format!("model gagal dimuat (VRAM tidak cukup?): {msg}"),
                5,
            ))
        }
        Err(join_err) => Err(err_response_retry(
            StatusCode::SERVICE_UNAVAILABLE,
            &format!("gagal memuat model: {join_err}"),
            5,
        )),
    }
}


fn load_entry(spec: ModelSpec, registry_id: String) -> Result<ModelEntry, String> {
    let set = GgufSet::open(&spec.path).map_err(|e| format!("buka gguf: {e}"))?;
    let is_dense = set.arch() == Some("qwen2");
    let tok = Vocabulary::from_gguf(&set).map_err(|e| format!("tokenizer: {e}"))?;
    let mut eos_ids: Vec<u32> = Vec::new();
    if let Some(e) = tok.default_eos {
        eos_ids.push(e);
    }
    for name in ["<|im_end|>", "<|endoftext|>"] {
        if let Some(id) = tok.special_id(name) {
            if !eos_ids.contains(&id) {
                eos_ids.push(id);
            }
        }
    }
    let model_id = registry_id;
    let (cmd_tx, cmd_rx) = mpsc::channel::<EngineCmd>();
    let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
    let tok_arc = Arc::new(tok);
    let tok_thread = tok_arc.clone();
    let eos_entry = eos_ids.clone();
    let spec_thread = spec.clone();
    std::thread::Builder::new()
        .name("pascal-engine".to_string())
        .spawn(move || engine_thread(spec_thread, tok_thread, eos_ids, cmd_rx, ready_tx))
        .map_err(|e| format!("spawn engine thread: {e}"))?;
    match ready_rx.recv() {
        Ok(Ok(())) => Ok({
            let chat_env = build_chat_env(tok_arc.as_ref());
            ModelEntry {
            cmd_tx,
            tok: tok_arc,
            eos_ids: eos_entry,

            ctx_len: spec.ctx,
            n_slots: spec.slots.max(1),
            model_id,
            is_dense,
            chat_env,
            def_temp: spec.def_temp,
            def_top_p: spec.def_top_p,
            def_top_k: spec.def_top_k,
            reasoning_budget: spec.reasoning_budget,
            def_repeat_penalty: spec.def_repeat_penalty,
        }}),
        Ok(Err(e)) => Err(e),
        Err(_) => Err("engine thread mati saat muat model".to_string()),
    }
}

fn content_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| {
                if p.get("type").and_then(|t| t.as_str()) == Some("text") {
                    p.get("text").and_then(|t| t.as_str()).map(|s| s.to_string())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

fn json_mode_of(response_format: &Option<Value>) -> bool {
    matches!(
        response_format.as_ref().and_then(|v| v.get("type")).and_then(|v| v.as_str()),
        Some("json_object") | Some("json_schema")
    )
}

/// Ambil objek/array JSON pertama yang valid dari teks model (best-effort
/// untuk response_format; stream tidak diproses begitu).
fn extract_json(text: &str) -> Option<String> {
    for (i, _) in text.match_indices(['{', '[']) {
        let cand = &text[i..];
        let mut de = serde_json::Deserializer::from_str(cand).into_iter::<Value>();
        if let Some(Ok(_)) = de.next() {
            let end = de.byte_offset();
            if end > 0 && end <= cand.len() {
                return Some(cand[..end].trim().to_string());
            }
        }
    }
    None
}

/// Validasi subset JSON Schema (draft riset ringan): type, properties,
/// required, additionalProperties(false), items, enum, minimum/maximum,
/// minLength/maxLength, minItems/maxItems. Cukup untuk penegakan
/// `response_format: json_schema` skema umum; subset lain diabaikan.
fn validate_schema_subset(value: &Value, schema: &Value, path: &str, errs: &mut Vec<String>) {
    let Some(obj) = schema.as_object() else { return };
    if let Some(t) = obj.get("type").and_then(|v| v.as_str()) {
        let ok = match (t, value) {
            ("object", Value::Object(_)) | ("array", Value::Array(_)) | ("string", Value::String(_))
            | ("number", Value::Number(_)) | ("integer", Value::Number(_))
            | ("boolean", Value::Bool(_)) | ("null", Value::Null) => true,
            _ => false,
        };
        let ok = if t == "integer" {
            value.as_i64().is_some() || value.as_u64().is_some()
        } else { ok };
        if !ok { errs.push(format!("{path}: tipe diharapkan {t}")); }
    }
    if let Some(e) = obj.get("enum").and_then(|v| v.as_array()) {
        if !e.contains(value) { errs.push(format!("{path}: nilai tidak ada di enum")); }
    }
    match value {
        Value::Number(n) => {
            if let Some(min) = obj.get("minimum").and_then(|v| v.as_f64()) {
                if n.as_f64().map(|x| x < min).unwrap_or(false) { errs.push(format!("{path}: < minimum {min}")); }
            }
            if let Some(max) = obj.get("maximum").and_then(|v| v.as_f64()) {
                if n.as_f64().map(|x| x > max).unwrap_or(false) { errs.push(format!("{path}: > maximum {max}")); }
            }
        }
        Value::String(sv) => {
            if let Some(min) = obj.get("minLength").and_then(|v| v.as_u64()) {
                if (sv.len() as u64) < min { errs.push(format!("{path}: panjang < {min}")); }
            }
            if let Some(max) = obj.get("maxLength").and_then(|v| v.as_u64()) {
                if (sv.len() as u64) > max { errs.push(format!("{path}: panjang > {max}")); }
            }
        }
        Value::Array(arr) => {
            if let Some(min) = obj.get("minItems").and_then(|v| v.as_u64()) {
                if (arr.len() as u64) < min { errs.push(format!("{path}: item < {min}")); }
            }
            if let Some(max) = obj.get("maxItems").and_then(|v| v.as_u64()) {
                if (arr.len() as u64) > max { errs.push(format!("{path}: item > {max}")); }
            }
            if let Some(items) = obj.get("items") {
                for (i, it) in arr.iter().enumerate() {
                    validate_schema_subset(it, items, &format!("{path}[{i}]"), errs);
                }
            }
        }
        Value::Object(map) => {
            if let Some(req) = obj.get("required").and_then(|v| v.as_array()) {
                for r in req {
                    if let Some(name) = r.as_str() {
                        if !map.contains_key(name) { errs.push(format!("{path}: field '{name}' hilang")); }
                    }
                }
            }
            if let Some(props) = obj.get("properties").and_then(|v| v.as_object()) {
                for (k, vs) in map {
                    if let Some(ps) = props.get(k) {
                        validate_schema_subset(vs, ps, &format!("{path}.{k}"), errs);
                    } else if obj.get("additionalProperties").and_then(|v| v.as_bool()) == Some(false) {
                        errs.push(format!("{path}: field '{k}' tidak diizinkan"));
                    }
                }
            }
        }
        _ => {}
    }
}

/// Ekstrak schema dari response_format json_schema (OpenAI: nested
/// `json_schema.schema`, atau langsung `schema` bila format lama).
fn schema_of(response_format: &Option<Value>) -> Option<Value> {
    let rf = response_format.as_ref()?;
    if rf.get("type").and_then(|v| v.as_str()) != Some("json_schema") { return None; }
    let inner = rf.get("json_schema").and_then(|v| v.get("schema")).or_else(|| rf.get("schema"))?;
    if !inner.is_object() { return None; }
    Some(inner.clone())
}


/// Template gemma4 memakai panggilan method dict ala Python
/// (`message.get('role')`) yang tidak didukung minijinja. Ubah bentuk
/// `.get('key')` satu-argumen menjadi akses indeks `['key']` — dengan
/// UndefinedBehavior::Lenient semantiknya sama untuk konteks boolean
/// dan `or`/`default` yang dipakai template tersebut. Template lain
/// tidak memakai pola ini sehingga tidak berubah.
fn rewrite_dict_get(tpl: &str) -> String {
    // Blok penanda `{% generation %}...{% endgeneration %}` (ekstensi
    // minijinja llama.cpp) tidak dikenal minijinja standar — buang
    // kedua tag-nya, isi tetap dirender normal.
    let tpl_nogen = strip_generation_tags(tpl);
    let tpl = tpl_nogen.as_str();
    let mut out = String::with_capacity(tpl.len());
    let mut rest = tpl;
    loop {
        let a = rest.find(".get('").map(|i| (i, '\''));
        let b = rest.find(".get(\"").map(|i| (i, '"'));
        let (i, q) = match (a, b) {
            (Some(x), Some(y)) => if x.0 < y.0 { x } else { y },
            (Some(x), None) => x,
            (None, Some(y)) => y,
            (None, None) => break,
        };
        out.push_str(&rest[..i]);
        let after = &rest[i + 6..];
        let closer = if q == '\'' { "')" } else { "\")" };
        match after.find(closer) {
            Some(j) => {
                out.push_str("['");
                out.push_str(&after[..j]);
                out.push_str("']");
                rest = &after[j + closer.len()..];
            }
            None => {
                out.push_str(".get('");
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

fn strip_generation_tags(tpl: &str) -> String {
    let mut out = String::with_capacity(tpl.len());
    let mut rest = tpl;
    while let Some(i) = rest.find("{%") {
        out.push_str(&rest[..i]);
        let after = &rest[i + 2..];
        let body = after.trim_start_matches('-').trim_start();
        let is_gen = body.starts_with("generation") && body[10..].starts_with([' ', '-', '%']);
        let is_endgen = body.starts_with("endgeneration") && body[13..].starts_with([' ', '-', '%']);
        if is_gen || is_endgen {
            match after.find("%}") {
                Some(j) => {
                    rest = &after[j + 2..];
                    continue;
                }
                None => break,
            }
        }
        out.push_str("{%");
        rest = after;
    }
    out.push_str(rest);
    out
}

fn build_chat_env(tok: &Vocabulary) -> Option<Arc<minijinja::Environment<'static>>> {
    let tpl_owned = rewrite_dict_get(tok.chat_template()?);
    let tpl = tpl_owned.as_str();
    let mut env = minijinja::Environment::new();
    env.set_undefined_behavior(minijinja::UndefinedBehavior::Lenient);
    env.add_function("strftime_now", |fmt: String| -> String {
        // Kalender sipil dari hari-sejak-epoch (Hinnant), format %Y/%m/%d.
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let z = secs.div_euclid(86400) + 719468;
        let era = if z >= 0 { z } else { z - 146096 } / 146097;
        let doe = (z - era * 146097) as u64;
        let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
        let y = yoe as i64 + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = if mp < 10 { mp + 3 } else { mp - 9 };
        let y = if m <= 2 { y + 1 } else { y };
        fmt.replace("%Y", &format!("{y:04}"))
            .replace("%m", &format!("{m:02}"))
            .replace("%d", &format!("{d:02}"))
    });
    env.add_function(
        "raise_exception",
        |msg: String| -> Result<String, minijinja::Error> {
            Err(minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, msg))
        },
    );
    if let Err(e) = env.add_template_owned("chat", tpl.to_owned()) {
        if std::env::var_os("PASCAL_DUMP_PROMPT").is_some() {
            eprintln!("chat template parse gagal: {e:?}");
        }
        return None;
    }
    drop(tpl_owned);
    Some(Arc::new(env))
}

fn render_chat_template(
    entry: &ModelEntry,
    messages: &[ChatMessage],
    tools: Option<&Value>,
    chat_template_kwargs: Option<&Value>,
) -> Option<String> {
    let env = entry.chat_env.as_ref()?;
    let tmpl = env.get_template("chat").ok()?;
    let msgs: Vec<Value> = messages
        .iter()
        .map(|m| json!({"role": m.role, "content": content_text(&m.content)}))
        .collect();
    let bos = entry
        .tok
        .default_bos
        .and_then(|id| entry.tok.token_text(id))
        .unwrap_or("");
    let eos = entry
        .tok
        .default_eos
        .and_then(|id| entry.tok.token_text(id))
        .unwrap_or("");
    // Template gaya-gemma4 bercabang pada enable_thinking (llama.cpp
    // menyetelnya true: memunculkan blok system+<|think|> dan menekan
    // prefill channel thought kosong). bos_token dikosongkan untuk gaya
    // ini karena encode() sudah me-prepend id BOS khusus gemma4.
    let gemma_style = entry
        .tok
        .chat_template()
        .map(|t| t.contains("<|channel>thought"))
        .unwrap_or(false);
    let mut ctx = json!({
        "messages": msgs,
        "tools": tools.cloned().unwrap_or(Value::Null),
        "add_generation_prompt": true,
        "bos_token": if gemma_style { "" } else { bos },
        "eos_token": eos,
    });
    // llama.cpp menyetel enable_thinking=true secara default untuk
    // template yang mendukungnya (server-context: enable_reasoning &&
    // template_supports_thinking) — meniru di sini: template yang
    // menyebut enable_thinking dirender dengan thinking AKTIF (prompt
    // berakhir <think>, planning masuk channel reasoning), kecuali
    // klien menimpa lewat chat_template_kwargs.enable_thinking.
    // Tanpa ini, model LFM/Spark kerap merencanakan dalam teks polos
    // Bahasa Inggris di channel konten dan tidak pernah menjawab.
    let supports_thinking = entry
        .tok
        .chat_template()
        .map(|t| t.contains("enable_thinking"))
        .unwrap_or(false);
    if gemma_style || supports_thinking {
        // Pengecualian Omni: model non-thinking yang template-nya berbagi
        // cabang enable_thinking LFM — memaksakan <think> membuat jawaban
        // langsungnya terklasifikasi reasoning dan content kosong
        // (terukur: incumbent menjawab langsung di content). Default
        // untuk model Omni adalah false (<think></think>) kecuali klien
        // menimpa lewat chat_template_kwargs.
        let omni = entry.model_id.contains("Omni");
        let et = chat_template_kwargs
            .and_then(|k| k.get("enable_thinking"))
            .and_then(|v| v.as_bool())
            .unwrap_or(!omni);
        ctx["enable_thinking"] = json!(et);
    }
    match tmpl.render(ctx) {
        Ok(v) => Some(v),
        Err(e) => {
            if std::env::var_os("PASCAL_DUMP_PROMPT").is_some() {
                eprintln!("chat template render gagal: {e:?}");
            }
            None
        }
    }
}

fn build_chat_prompt(messages: &[ChatMessage], tools: Option<&Value>, json_mode: bool, schema: Option<&Value>) -> String {
    let mut s = String::new();
    if json_mode {
        match schema {
            Some(sc) => {
                let compact = serde_json::to_string(sc).unwrap_or_default();
                s.push_str(&format!("<|im_start|>system\nYou must reply with ONLY a valid JSON object matching this JSON Schema exactly (no prose, no code fences): {compact}<|im_end|>\n"));
            }
            None => {
                s.push_str("<|im_start|>system\nYou must reply with ONLY a valid JSON object, no prose and no code fences.<|im_end|>\n");
            }
        }
    }
    if let Some(tools) = tools {
        s.push_str(&format!(
            "<|im_start|>system\nYou can call the following tools to answer if needed. If you need a tool, reply with ONLY a JSON object like {{\"tool_calls\": [{{\"id\": \"call_0\", \"type\": \"function\", \"function\": {{\"name\": \"<name>\", \"arguments\": \"<json args>\"}}}}]}}. Tools: {tools}<|im_end|>\n"
        ));
    }
    for m in messages {
        s.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, content_text(&m.content)));
    }
    s.push_str("<|im_start|>assistant\n");
    s
}


fn make_tool_call(idx: usize, name: String, args: Value) -> Value {
    json!({
        "id": format!("call_{idx}"),
        "type": "function",
        "function": {
            "name": name,
            "arguments": serde_json::to_string(&args).unwrap_or_default(),
        },
    })
}

fn tool_schema_for(tools: Option<&Value>, name: &str) -> Option<Value> {
    let arr = tools?.as_array()?;
    for t in arr {
        let f = t.get("function").unwrap_or(t);
        if f.get("name").and_then(|v| v.as_str()) == Some(name) {
            return f.get("parameters").cloned();
        }
    }
    None
}

fn coerce_arg(raw: &str, schema: Option<&Value>, key: &str) -> Value {
    let ty = schema
        .and_then(|sc| sc.get("properties"))
        .and_then(|pr| pr.get(key))
        .and_then(|p| p.get("type"))
        .and_then(|t| t.as_str())
        .unwrap_or("");
    match ty {
        "integer" => raw
            .trim()
            .parse::<i64>()
            .map(Value::from)
            .unwrap_or_else(|_| Value::String(raw.to_string())),
        "number" => raw
            .trim()
            .parse::<f64>()
            .ok()
            .and_then(serde_json::Number::from_f64)
            .map(Value::Number)
            .unwrap_or_else(|| Value::String(raw.to_string())),
        "boolean" => match raw.trim() {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            _ => Value::String(raw.to_string()),
        },
        "object" | "array" => {
            serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
        }
        _ => Value::String(raw.to_string()),
    }
}

fn parse_tool_block(block: &str, tools: Option<&Value>, idx: usize) -> Option<Value> {
    let block = block.trim();
    // Bentuk JSON (Qwen2): {"name": ..., "arguments": {...}}
    if block.starts_with('{') {
        let v: Value = serde_json::from_str(block).ok()?;
        let name = v.get("name")?.as_str()?.to_string();
        let args = v.get("arguments").cloned().unwrap_or(Value::Object(Default::default()));
        let args = match &args {
            Value::String(s) => serde_json::from_str(s).unwrap_or(Value::String(s.clone())),
            other => other.clone(),
        };
        return Some(make_tool_call(idx, name, args));
    }
    // Bentuk XML (Qwen3.x): <function=name><parameter=k>v</parameter>...</function>
    let after = block.strip_prefix("<function=")?;
    let name = after.split('>').next()?.trim().to_string();
    if name.is_empty() {
        return None;
    }
    let schema = tool_schema_for(tools, &name);
    let mut params = serde_json::Map::new();
    let mut rest = after;
    while let Some(ps) = rest.find("<parameter=") {
        let a2 = &rest[ps + "<parameter=".len()..];
        let Some(gt) = a2.find('>') else { break };
        let key = a2[..gt].trim().to_string();
        let val_start = &a2[gt + 1..];
        let Some(pe) = val_start.find("</parameter>") else { break };
        let raw = val_start[..pe].trim();
        params.insert(key.clone(), coerce_arg(raw, schema.as_ref(), &key));
        rest = &val_start[pe + "</parameter>".len()..];
    }
    Some(make_tool_call(idx, name, Value::Object(params)))
}

/// Parse blok `<tool_call>...</tool_call>` native dari output model.
/// Mengembalikan (tool_calls OpenAI-format, sisa konten di luar blok).
fn parse_native_tool_calls(content: &str, tools: Option<&Value>) -> Option<(Vec<Value>, String)> {
    let mut calls: Vec<Value> = Vec::new();
    let mut remaining = String::new();
    let mut rest = content;
    while let Some(start) = rest.find("<tool_call>") {
        remaining.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        let Some(end) = after.find("</tool_call>") else {
            remaining.push_str("<tool_call>");
            remaining.push_str(after);
            rest = "";
            break;
        };
        let block = &after[..end];
        match parse_tool_block(block, tools, calls.len()) {
            Some(tc) => calls.push(tc),
            None => {
                remaining.push_str("<tool_call>");
                remaining.push_str(block);
                remaining.push_str("</tool_call>");
            }
        }
        rest = &after[end + "</tool_call>".len()..];
    }
    remaining.push_str(rest);
    if calls.is_empty() {
        // Model kadang mengeluarkan JSON telanjang {"name":...,"arguments":...}
        // tanpa wrapper <tool_call> (terukur di staging Qwen3.6).
        let t = content.trim();
        if t.starts_with("{") {
            if let Some(tc) = parse_tool_block(t, tools, 0) {
                return Some((vec![tc], String::new()));
            }
        }
        None
    } else {
        Some((calls, remaining.trim().to_string()))
    }
}

fn completion_response(
    entry: &ModelEntry,
    is_chat: bool,
    gen: &[u32],
    prompt_len: usize,
    finish: &str,
    final_text: Option<String>,
    json_mode: bool,
    schema: Option<Value>,
    tools: Option<&Value>,
    starts_think: bool,
) -> Value {
    let mut text = final_text.unwrap_or_else(|| entry.tok.decode(gen));
    if json_mode {
        if let Some(j) = extract_json(&text) {
            text = j;
        }
    }
    // Penegakan json_schema: output yang gagal validasi subset diganti
    // respons error terstruktur (bukan JSON salah) agar klien tidak
    // menelan data invalid.
    if let Some(schema) = &schema {
        if let Ok(v) = serde_json::from_str::<Value>(text.trim()) {
            let mut errs = Vec::new();
            validate_schema_subset(&v, schema, "$", &mut errs);
            if !errs.is_empty() {
                return json!({
                    "error": {"message": "output tidak sesuai json_schema", "type": "invalid_request_error",
                              "schema_violations": errs}
                });
            }
        } else {
            return json!({
                "error": {"message": "output bukan JSON valid", "type": "invalid_request_error"}
            });
        }
    }
    let req_id = format!("{}-{}", if is_chat { "chatcmpl" } else { "cmpl" }, now_secs());
    if is_chat {
        // Pisahkan <think> ke reasoning_content (semantik incumbent);
        // parsing tool_calls bekerja pada content bersih.
        let (rt_open, rt_close, rt_strip) = reasoning_tags(entry);
        let (reasoning, content_text) = split_reasoning_tags_starts(&text, rt_open, rt_close, rt_strip, starts_think);
        if let Some((tcs, clean)) = parse_native_tool_calls(&content_text, tools) {
            let mut message = json!({
                "role": "assistant",
                "content": if clean.is_empty() { Value::Null } else { Value::String(clean) },
                "tool_calls": tcs,
            });
            if let Some(r) = &reasoning {
                message["reasoning_content"] = json!(r);
            }
            return json!({
                "id": req_id, "object": "chat.completion", "created": now_secs(), "model": entry.model_id,
                "choices": [{
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls"
                }],
                "usage": {"prompt_tokens": prompt_len, "completion_tokens": gen.len(), "total_tokens": prompt_len + gen.len()}
            });
        }
        let trimmed = content_text.trim();
        let parsed: Option<Value> = serde_json::from_str(trimmed).ok();
        if let Some(tc) = parsed.as_ref().and_then(|v| v.get("tool_calls")).cloned() {
            let mut message = json!({"role": "assistant", "content": Value::Null, "tool_calls": tc});
            if let Some(r) = &reasoning {
                message["reasoning_content"] = json!(r);
            }
            return json!({
                "id": req_id, "object": "chat.completion", "created": now_secs(), "model": entry.model_id,
                "choices": [{
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls"
                }],
                "usage": {"prompt_tokens": prompt_len, "completion_tokens": gen.len(), "total_tokens": prompt_len + gen.len()}
            });
        }
        let mut message = json!({"role": "assistant", "content": content_text});
        if let Some(r) = reasoning {
            message["reasoning_content"] = json!(r);
        }
        json!({
            "id": req_id, "object": "chat.completion", "created": now_secs(), "model": entry.model_id,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": finish
            }],
            "usage": {"prompt_tokens": prompt_len, "completion_tokens": gen.len(), "total_tokens": prompt_len + gen.len()}
        })
    } else {
        json!({
            "id": req_id, "object": "text_completion", "created": now_secs(), "model": entry.model_id,
            "choices": [{"index": 0, "text": text, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt_len, "completion_tokens": gen.len(), "total_tokens": prompt_len + gen.len()}
        })
    }
}


/// Pisahkan blok `<think>...</think>` di awal output menjadi
/// (reasoning, content) mengikuti semantik incumbent
/// (strata/llama.cpp): `reasoning_content` terpisah, content bersih
/// (F5-0: pascal sebelumnya membiarkan tag <think> mentah di content).
fn split_reasoning(text: &str) -> (Option<String>, String) {
    split_reasoning_tags(text, "<think>", "</think>", "")
}

/// Tag reasoning per format model: qwen memakai <think>, gemma4 memakai
/// channel `<|channel>thought ... <channel|>`, gpt-oss memakai harmony
/// `<|channel>analysis<|message|> ... <|end|>` diikuti header final
/// `<|start|>assistant<|channel|>final<|message|>` yang harus dibuang
/// dari content. Tuple: (open, close, strip_prefix_content).
fn reasoning_tags(entry: &ModelEntry) -> (&'static str, &'static str, &'static str) {
    if entry.tok.pre == pascal_tok::PreKind::Gemma4 {
        ("<|channel>thought", "<channel|>", "")
    } else if entry.model_id.starts_with("gpt-oss") {
        (
            "<|channel|>analysis<|message|>",
            "<|end|>",
            "<|start|>assistant<|channel|>final<|message|>",
        )
    } else {
        ("<think>", "</think>", "")
    }
}

fn split_reasoning_tags(text: &str, open: &str, close: &str, strip: &str) -> (Option<String>, String) {
    split_reasoning_tags_starts(text, open, close, strip, false)
}

/// Varian sadar-`starts_think`: bila prompt template sudah dibuka dengan
/// `<think>` (enable_thinking=true), teks generasi mulai DI DALAM think
/// tanpa tag pembuka. Bila `</think>` belum muncul (cap tercapai saat
/// masih berpikir), seluruh teks adalah reasoning — bukan content
/// (bug lama: planning bocor ke content pada jalur non-streaming).
fn split_reasoning_tags_starts(text: &str, open: &str, close: &str, strip: &str, starts_think: bool) -> (Option<String>, String) {
    let strip_content = |c: &str| -> String {
        let c = c.trim_start_matches('\n');
        if !strip.is_empty() {
            if let Some(rest) = c.strip_prefix(strip) {
                return rest.to_string();
            }
        }
        c.to_string()
    };
    let t = text.trim_start_matches(['\n', ' ']);
    if let Some(rest) = t.strip_prefix(open) {
        match rest.find(close) {
            Some(idx) => {
                let reasoning = rest[..idx].trim_matches('\n').to_string();
                let content = strip_content(&rest[idx + close.len()..]);
                (Some(reasoning), content)
            }
            None => (Some(rest.trim_matches('\n').to_string()), String::new()),
        }
    } else if let Some(idx) = t.find(close) {
        // Prompt template GGUF (Qwen3.6) mengisi "<think>\n" di awal:
        // generasi mulai di dalam reasoning tanpa tag pembuka.
        let reasoning = t[..idx].trim_matches('\n').to_string();
        let content = strip_content(&t[idx + close.len()..]);
        (Some(reasoning), content)
    } else if starts_think && open == "<think>" {
        (Some(t.trim_matches('\n').to_string()), String::new())
    } else {
        (None, text.to_string())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ThinkMode {
    Start,
    Think,
    Content,
}

/// Splitter streaming untuk `<think>`: delta teks bertahap
/// diklasifikasikan menjadi reasoning vs content, sambil menahan
/// sementara awalan tag yang terpotong antar-delta.
struct ReasoningSplitter {
    mode: ThinkMode,
    buf: String,
    emitted_reasoning: bool,
    trim_next_content: bool,
    open_tag: &'static str,
    close_tag: &'static str,
    content_strip: &'static str,
    strip_pending: bool,
}

fn holdback_len(buf: &str, tag: &str) -> usize {
    let max = tag.len().min(buf.len());
    for n in (1..=max).rev() {
        if buf.ends_with(&tag[..n]) {
            return n;
        }
    }
    0
}

impl ReasoningSplitter {
    fn new() -> Self {
        Self::new_with_tags("<think>", "</think>")
    }

    fn new_with_tags(open_tag: &'static str, close_tag: &'static str) -> Self {
        Self::new_with_tags2(open_tag, close_tag, "")
    }

    fn new_with_tags2(open_tag: &'static str, close_tag: &'static str, content_strip: &'static str) -> Self {
        Self { mode: ThinkMode::Start, buf: String::new(), emitted_reasoning: false, trim_next_content: false, open_tag, close_tag, content_strip, strip_pending: false }
    }

    fn starting_in_think() -> Self {
        Self { mode: ThinkMode::Think, buf: String::new(), emitted_reasoning: false, trim_next_content: false, open_tag: "<think>", close_tag: "</think>", content_strip: "", strip_pending: false }
    }

    fn feed(&mut self, delta: &str) -> Vec<(bool, String)> {
        let mut out = Vec::new();
        match self.mode {
            ThinkMode::Content => {
                let mut t: &str = delta;
                if self.strip_pending {
                    self.buf.push_str(delta);
                    self.drain_content_strip(&mut out);
                    return out;
                }
                if self.trim_next_content {
                    let trimmed = t.trim_start_matches('\n');
                    if !trimmed.is_empty() {
                        self.trim_next_content = false;
                    }
                    t = trimmed;
                }
                if !t.is_empty() {
                    out.push((false, t.to_string()));
                }
            }
            ThinkMode::Start => {
                self.buf.push_str(delta);
                let stripped = self.buf.trim_start_matches(['\n', ' ']).to_string();
                if let Some(rest) = stripped.strip_prefix(self.open_tag) {
                    self.mode = ThinkMode::Think;
                    self.buf = rest.to_string();
                    out.extend(self.drain_think(false));
                } else if stripped.is_empty() || self.open_tag.starts_with(stripped.as_str()) {
                    // belum bisa memutuskan; tunggu delta berikut
                } else {
                    self.mode = ThinkMode::Content;
                    let b = std::mem::take(&mut self.buf);
                    if !b.is_empty() {
                        out.push((false, b));
                    }
                }
            }
            ThinkMode::Think => {
                self.buf.push_str(delta);
                out.extend(self.drain_think(false));
            }
        }
        out
    }

    fn finish(&mut self) -> Vec<(bool, String)> {
        let mut out = Vec::new();
        match self.mode {
            ThinkMode::Start => {
                let b = std::mem::take(&mut self.buf);
                let stripped = b.trim_start_matches(['\n', ' ']);
                if let Some(rest) = stripped.strip_prefix(self.open_tag) {
                    out.push((true, rest.trim_matches('\n').to_string()));
                } else if !b.is_empty() {
                    out.push((false, b));
                }
            }
            ThinkMode::Think => out.extend(self.drain_think(true)),
            ThinkMode::Content => {
                if self.strip_pending && !self.buf.is_empty() {
                    self.strip_pending = false;
                    let b = std::mem::take(&mut self.buf);
                    let b = b.strip_prefix(self.content_strip).unwrap_or(&b).to_string();
                    if !b.is_empty() {
                        out.push((false, b));
                    }
                }
            }
        }
        self.mode = ThinkMode::Content;
        out
    }

    /// Buang prefix content sekali (header final harmony) bila ada;
    /// tahan buffer selama masih mungkin menjadi awalan header.
    fn drain_content_strip(&mut self, out: &mut Vec<(bool, String)>) {
        if !self.strip_pending {
            return;
        }
        if let Some(rest) = self.buf.strip_prefix(self.content_strip) {
            self.strip_pending = false;
            self.trim_next_content = false;
            let rest = rest.to_string();
            self.buf.clear();
            if !rest.is_empty() {
                out.push((false, rest));
            }
        } else if self.content_strip.starts_with(self.buf.as_str()) {
            // header belum lengkap — tahan sampai delta berikut
        } else {
            self.strip_pending = false;
            self.trim_next_content = false;
            let b = std::mem::take(&mut self.buf);
            if !b.is_empty() {
                out.push((false, b));
            }
        }
    }

    fn drain_think(&mut self, fin: bool) -> Vec<(bool, String)> {
        let mut out = Vec::new();
        if let Some(idx) = self.buf.find(self.close_tag) {
            let mut piece: &str = &self.buf[..idx];
            if !self.emitted_reasoning {
                piece = piece.trim_start_matches('\n');
            }
            let piece = piece.trim_end_matches('\n').to_string();
            if !piece.is_empty() {
                self.emitted_reasoning = true;
            }
            out.push((true, piece));
            let rest_raw = self.buf[idx + self.close_tag.len()..].to_string();
            self.buf = String::new();
            self.mode = ThinkMode::Content;
            self.trim_next_content = true;
            if !self.content_strip.is_empty() {
                self.strip_pending = true;
            }
            if !rest_raw.is_empty() {
                if self.strip_pending {
                    self.buf.push_str(&rest_raw);
                    self.drain_content_strip(&mut out);
                } else {
                    let rest = rest_raw.trim_start_matches('\n');
                    if !rest.is_empty() {
                        self.trim_next_content = false;
                        out.push((false, rest.to_string()));
                    }
                }
            }
            return out;
        }
        if fin {
            let b = std::mem::take(&mut self.buf);
            let mut piece: &str = &b;
            if !self.emitted_reasoning {
                piece = piece.trim_start_matches('\n');
            }
            let piece = piece.trim_end_matches('\n').to_string();
            if !piece.is_empty() {
                out.push((true, piece));
            }
            return out;
        }
        let hold = holdback_len(&self.buf, self.close_tag);
        let emit_len = self.buf.len() - hold;
        if emit_len > 0 {
            let emit: String = self.buf.drain(..emit_len).collect();
            let emit = if !self.emitted_reasoning {
                emit.trim_start_matches('\n').to_string()
            } else {
                emit
            };
            if !emit.is_empty() {
                self.emitted_reasoning = true;
                out.push((true, emit));
            }
        }
        out
    }
}

enum StreamPiece {
    Reasoning(String),
    Content(String),
    ToolCall(Value),
}

/// Pemisah blok `<tool_call>` pada lapisan streaming: konten di luar
/// blok diteruskan sebagai content; blok utuh di-parse (parser yang
/// sama dengan jalur non-streaming) dan dipancarkan sebagai delta
/// tool_calls OpenAI. Sufiks yang bisa menjadi awal `<tool_call>`
/// ditahan sampai delta berikutnya memutuskan.
struct ToolStreamSplitter {
    in_tool: bool,
    buf: String,
    call_index: usize,
    decision_pending: bool,
    bare_mode: bool,
}

impl ToolStreamSplitter {
    fn new() -> Self {
        Self { in_tool: false, buf: String::new(), call_index: 0, decision_pending: true, bare_mode: false }
    }

    fn feed(&mut self, text: &str, tools: Option<&Value>) -> Vec<StreamPiece> {
        let mut out = Vec::new();
        if self.bare_mode {
            self.buf.push_str(text);
            return out;
        }
        self.buf.push_str(text);
        if self.decision_pending && !self.in_tool {
            let t = self.buf.trim_start();
            if t.is_empty() {
                return out;
            }
            if t.starts_with('{') {
                // Dugaan JSON telanjang {name, arguments}: tahan semua
                // sampai finish (terukur nyata di Qwen3.6 streaming).
                self.bare_mode = true;
                self.decision_pending = false;
                return out;
            }
            self.decision_pending = false;
        }
        loop {
            if !self.in_tool {
                if let Some(idx) = self.buf.find("<tool_call>") {
                    let before: String = self.buf.drain(..idx).collect();
                    if !before.is_empty() {
                        out.push(StreamPiece::Content(before));
                    }
                    self.buf.drain(.."<tool_call>".len());
                    self.in_tool = true;
                } else {
                    let hold = holdback_len(&self.buf, "<tool_call>");
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        let e: String = self.buf.drain(..emit_len).collect();
                        out.push(StreamPiece::Content(e));
                    }
                    break;
                }
            } else if let Some(end) = self.buf.find("</tool_call>") {
                let block: String = self.buf.drain(..end).collect();
                self.buf.drain(.."</tool_call>".len());
                self.in_tool = false;
                match parse_tool_block(&block, tools, self.call_index) {
                    Some(tc) => {
                        self.call_index += 1;
                        out.push(StreamPiece::ToolCall(tc));
                    }
                    None => {
                        out.push(StreamPiece::Content(format!("<tool_call>{block}</tool_call>")));
                    }
                }
            } else {
                break;
            }
        }
        out
    }

    fn finish(&mut self) -> Vec<StreamPiece> {
        if self.buf.is_empty() {
            return Vec::new();
        }
        if self.bare_mode {
            let b = std::mem::take(&mut self.buf);
            if let Some(tc) = parse_tool_block(b.trim(), None, self.call_index) {
                self.call_index += 1;
                return vec![StreamPiece::ToolCall(tc)];
            }
            return vec![StreamPiece::Content(b)];
        }
        let b = std::mem::take(&mut self.buf);
        if self.in_tool {
            vec![StreamPiece::Content(format!("<tool_call>{b}"))]
        } else {
            vec![StreamPiece::Content(b)]
        }
    }
}

fn stream_chunk_value(
    is_chat: bool,
    req_id: &str,
    created: u64,
    model: &str,
    piece: &StreamPiece,
) -> Value {
    if is_chat {
        let delta = match piece {
            StreamPiece::Reasoning(t) => json!({"reasoning_content": t}),
            StreamPiece::Content(t) => json!({"content": t}),
            StreamPiece::ToolCall(tc) => json!({"tool_calls": [tc]}),
        };
        json!({"id": req_id, "object": "chat.completion.chunk", "created": created, "model": model,
               "choices": [{"index": 0, "delta": delta, "finish_reason": null}]})
    } else {
        let text = match piece {
            StreamPiece::Reasoning(t) | StreamPiece::Content(t) => t.as_str(),
            StreamPiece::ToolCall(_) => "",
        };
        json!({"id": req_id, "object": "text_completion.chunk", "created": created, "model": model,
               "choices": [{"index": 0, "delta": {"text": text}, "finish_reason": null}]})
    }
}


#[cfg(test)]
mod tool_tests {
    use super::*;

    fn weather_tools() -> Value {
        json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                        "metric": {"type": "boolean"},
                    },
                    "required": ["city"],
                },
            }
        }])
    }

    #[test]
    fn parse_json_block_qwen2() {
        let tools = weather_tools();
        let text = "I'll check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 3}}\n</tool_call>";
        let (calls, rest) = parse_native_tool_calls(text, Some(&tools)).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        let args: Value = serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["city"], "Paris");
        assert_eq!(args["days"], 3);
        assert_eq!(rest, "I'll check.");
    }

    #[test]
    fn parse_xml_block_qwen3_with_coercion() {
        let tools = weather_tools();
        let text = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n5\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n</function>\n</tool_call>";
        let (calls, rest) = parse_native_tool_calls(text, Some(&tools)).unwrap();
        assert_eq!(calls.len(), 1);
        let args: Value = serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["city"], "Paris");
        assert_eq!(args["days"], 5);
        assert_eq!(args["metric"], true);
        assert_eq!(rest, "");
    }

    #[test]
    fn parse_bare_json_single_call() {
        let tools = weather_tools();
        let text = r#"{"name": "get_weather", "arguments": {"city": "Paris"}}"#;
        let (calls, rest) = parse_native_tool_calls(text, Some(&tools)).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(rest, "");
    }


    #[test]
    fn tool_splitter_across_deltas() {
        let tools = weather_tools();
        let mut sp = ToolStreamSplitter::new();
        let mut out = Vec::new();
        for d in ["I'll check. <tool_", "call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}</tool_", "call> done"] {
            out.extend(sp.feed(d, Some(&tools)));
        }
        out.extend(sp.finish());
        let mut content = String::new();
        let mut calls = Vec::new();
        for pc in &out {
            match pc {
                StreamPiece::Content(t) => content.push_str(t),
                StreamPiece::ToolCall(tc) => calls.push(tc.clone()),
                StreamPiece::Reasoning(_) => {}
            }
        }
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert!(content.contains("I'll check."));
        assert!(content.contains("done"));
        assert!(!content.contains("<tool_call>"));
    }

    #[test]
    fn tool_splitter_unclosed_block_flushes_as_content() {
        let tools = weather_tools();
        let mut sp = ToolStreamSplitter::new();
        let mut out = sp.feed("pre <tool_call>{\"name\": \"get_weather\"", Some(&tools));
        out.extend(sp.finish());
        let content: String = out.iter().filter_map(|pc| match pc {
            StreamPiece::Content(t) => Some(t.clone()),
            _ => None,
        }).collect();
        assert!(content.contains("<tool_call>"));
        assert_eq!(sp.call_index, 0);
    }

    #[test]
    fn tool_splitter_bare_json_at_finish() {
        let tools = weather_tools();
        let mut sp = ToolStreamSplitter::new();
        let mut out = Vec::new();
        for d in ["{\"name\": \"get_weather\", ", "\"arguments\": {\"city\": \"Paris\"}}"] {
            out.extend(sp.feed(d, Some(&tools)));
        }
        assert!(out.is_empty());
        out.extend(sp.finish());
        assert_eq!(out.len(), 1);
        match &out[0] {
            StreamPiece::ToolCall(tc) => assert_eq!(tc["function"]["name"], "get_weather"),
            _ => panic!("expected ToolCall"),
        }
        assert_eq!(sp.call_index, 1);
    }

    #[test]
    fn no_block_is_none() {
        assert!(parse_native_tool_calls("just text", None).is_none());
    }
}

#[cfg(test)]
mod reasoning_tests {
    use super::*;

    #[test]
    fn clamp_default_is_budget() {
        assert_eq!(clamp_max_tokens(None, 4096, 3790), 306);
        assert_eq!(clamp_max_tokens(None, 4096, 25), 4071);
    }

    #[test]
    fn clamp_explicit_capped_by_budget() {
        assert_eq!(clamp_max_tokens(Some(100000), 4096, 25), 4071);
        assert_eq!(clamp_max_tokens(Some(512), 4096, 25), 512);
        assert_eq!(clamp_max_tokens(Some(0), 4096, 25), 1);
    }

    #[test]
    fn split_basic() {
        let (r, c) = split_reasoning("<think>\nabc\n</think>\n\nhello");
        assert_eq!(r.as_deref(), Some("abc"));
        assert_eq!(c, "hello");
    }

    #[test]
    fn split_empty_think() {
        let (r, c) = split_reasoning("<think>\n\n</think>\n\n408");
        assert_eq!(r.as_deref(), Some(""));
        assert_eq!(c, "408");
    }

    #[test]
    fn split_unclosed() {
        let (r, c) = split_reasoning("<think>\npartial");
        assert_eq!(r.as_deref(), Some("partial"));
        assert_eq!(c, "");
    }

    #[test]
    fn split_none() {
        let (r, c) = split_reasoning("plain answer");
        assert_eq!(r, None);
        assert_eq!(c, "plain answer");
    }

    #[test]
    fn split_prefilled_open_think() {
        let (r, c) = split_reasoning("deep thought\n</think>\n\nanswer");
        assert_eq!(r.as_deref(), Some("deep thought"));
        assert_eq!(c, "answer");
    }

    #[test]
    fn split_gemma_channel() {
        let (r, c) = split_reasoning_tags(
            "<|channel>thought\nabc\n<channel|>408",
            "<|channel>thought",
            "<channel|>",
            "",
        );
        assert_eq!(r.as_deref(), Some("abc"));
        assert_eq!(c, "408");
        let (r, c) = split_reasoning_tags("plain", "<|channel>thought", "<channel|>", "");
        assert_eq!(r, None);
        assert_eq!(c, "plain");
    }

    #[test]
    fn splitter_gemma_channel_streaming() {
        let mut sp = ReasoningSplitter::new_with_tags("<|channel>thought", "<channel|>");
        let mut out = Vec::new();
        for d in ["<|chan", "nel>thought\nabc<chan", "nel|>408"] {
            out.extend(sp.feed(d));
        }
        out.extend(sp.finish());
        let reasoning: String = out.iter().filter(|(is_r, _)| *is_r).map(|(_, t)| t.clone()).collect();
        let content: String = out.iter().filter(|(is_r, _)| !*is_r).map(|(_, t)| t.clone()).collect();
        assert_eq!(reasoning, "abc");
        assert_eq!(content, "408");
    }

    #[test]
    fn split_gptoss_harmony() {
        let (r, c) = split_reasoning_tags(
            "<|channel|>analysis<|message|>hitung 17*24<|end|><|start|>assistant<|channel|>final<|message|>408<|return|>",
            "<|channel|>analysis<|message|>",
            "<|end|>",
            "<|start|>assistant<|channel|>final<|message|>",
        );
        assert_eq!(r.as_deref(), Some("hitung 17*24"));
        assert_eq!(c, "408<|return|>");
    }

    #[test]
    fn splitter_gptoss_harmony_streaming() {
        let mut sp = ReasoningSplitter::new_with_tags2(
            "<|channel|>analysis<|message|>",
            "<|end|>",
            "<|start|>assistant<|channel|>final<|message|>",
        );
        let mut out = Vec::new();
        for d in [
            "<|channel|>ana",
            "lysis<|message|>abc<|en",
            "d|><|start|>assistant<|channel|>fi",
            "nal<|message|>408",
        ] {
            out.extend(sp.feed(d));
        }
        out.extend(sp.finish());
        let reasoning: String = out.iter().filter(|(is_r, _)| *is_r).map(|(_, t)| t.clone()).collect();
        let content: String = out.iter().filter(|(is_r, _)| !*is_r).map(|(_, t)| t.clone()).collect();
        assert_eq!(reasoning, "abc");
        assert_eq!(content, "408");
    }

    #[test]
    fn split_gptoss_raw_structure() {
        let raw = "<|channel|>analysis<|message|>We need to compute 17 * \", 24 = 408. So answer: 408.<|end|>.<|end|>, but we must not mention";
        let (r, c) = split_reasoning_tags(
            raw,
            "<|channel|>analysis<|message|>",
            "<|end|>",
            "<|start|>assistant<|channel|>final<|message|>",
        );
        assert_eq!(r.as_deref(), Some("We need to compute 17 * \", 24 = 408. So answer: 408."));
        assert_eq!(c, ".<|end|>, but we must not mention");
    }

    #[test]
    fn split_starts_think_tanpa_tutup_jadi_reasoning() {
        // Prompt dibuka <think> (render enable_thinking): generasi masih
        // berpikir saat cap tercapai, tidak ada </think> di teks.
        let (r, c) = split_reasoning_tags_starts("planning panjang tanpa tutup", "<think>", "</think>", "", true);
        assert_eq!(r.as_deref(), Some("planning panjang tanpa tutup"));
        assert_eq!(c, "");
        // Tanpa starts_think: perilaku lama (semua content).
        let (r2, c2) = split_reasoning_tags_starts("planning panjang tanpa tutup", "<think>", "</think>", "", false);
        assert_eq!(r2, None);
        assert_eq!(c2, "planning panjang tanpa tutup");
        // Dengan penutup: tetap split normal.
        let (r3, c3) = split_reasoning_tags_starts("pikir\n</think>\n\njawab", "<think>", "</think>", "", true);
        assert_eq!(r3.as_deref(), Some("pikir"));
        assert_eq!(c3, "jawab");
    }

    #[test]
    fn splitter_starting_in_think() {
        let mut sp = ReasoningSplitter::starting_in_think();
        let mut all = Vec::new();
        for d in ["rea", "son", "</think>\n\n", "final"] {
            all.extend(sp.feed(d));
        }
        all.extend(sp.finish());
        let reasoning: String = all.iter().filter(|(r, _)| *r).map(|(_, t)| t.clone()).collect();
        let content: String = all.iter().filter(|(r, _)| !*r).map(|(_, t)| t.clone()).collect();
        assert_eq!(reasoning.trim(), "reason");
        assert_eq!(content.trim(), "final");
    }

    #[test]
    fn splitter_streaming() {
        let mut sp = ReasoningSplitter::new();
        let mut all = Vec::new();
        for d in ["<thi", "nk>\nrea", "son\n</thi", "nk>\n\nfinal"] {
            all.extend(sp.feed(d));
        }
        all.extend(sp.finish());
        let reasoning: String = all.iter().filter(|(r, _)| *r).map(|(_, t)| t.clone()).collect();
        let content: String = all.iter().filter(|(r, _)| !*r).map(|(_, t)| t.clone()).collect();
        assert_eq!(reasoning.trim(), "reason");
        assert_eq!(content.trim(), "final");
    }

    #[test]
    fn splitter_trims_newlines_after_close() {
        let mut sp = ReasoningSplitter::new();
        let mut all = Vec::new();
        for d in ["<think>reason</think>", "\n", "\n", "final"] {
            all.extend(sp.feed(d));
        }
        all.extend(sp.finish());
        let content: String = all.iter().filter(|(r, _)| !*r).map(|(_, t)| t.clone()).collect();
        assert_eq!(content, "final");
    }

    #[test]
    fn think_budget_forces_close() {
        let mut tb = ThinkBudget::new(Some(3), Some(10), Some(11), true);
        assert_eq!(tb.apply(1), 1);
        assert_eq!(tb.apply(2), 2);
        assert_eq!(tb.apply(3), 3);
        assert_eq!(tb.apply(4), 11);
        assert_eq!(tb.apply(5), 5);
    }

    #[test]
    fn think_budget_opens_on_token() {
        let mut tb = ThinkBudget::new(Some(2), Some(10), Some(11), false);
        assert_eq!(tb.apply(1), 1);
        assert_eq!(tb.apply(10), 10);
        assert_eq!(tb.apply(1), 1);
        assert_eq!(tb.apply(2), 2);
        assert_eq!(tb.apply(3), 11);
    }

    #[test]
    fn think_budget_none_inert() {
        let mut tb = ThinkBudget::new(None, Some(10), Some(11), true);
        assert_eq!(tb.apply(5), 5);
        assert_eq!(tb.apply(10), 10);
    }

    #[test]
    fn splitter_no_think() {
        let mut sp = ReasoningSplitter::new();
        let mut all = Vec::new();
        for d in ["Hel", "lo world"] {
            all.extend(sp.feed(d));
        }
        let content: String = all.iter().map(|(_, t)| t.clone()).collect();
        assert_eq!(content, "Hello world");
        assert!(all.iter().all(|(r, _)| !*r));
    }
}

fn clamp_max_tokens(v: Option<usize>, ctx_len: usize, prompt_len: usize) -> usize {
    // Anggaran generasi: nilai eksplisit klien dibatasi sisa konteks;
    // bila klien tidak mengirim max_tokens, pakai seluruh sisa konteks
    // (perilaku incumbent llama-server/strata) — BUKAN default 256
    // arbitrer yang memotong jawaban model reasoning di tengah jalan
    // (terukur di F5-0: semua varian-tanpa-max_tokens berhenti di 256).
    let budget = ctx_len.saturating_sub(prompt_len).max(1);
    match v {
        None => budget,
        Some(x) => x.max(1).min(budget),
    }
}

fn sse_from_rx(
    rx: mpsc::Receiver<GenEvent>,
    is_chat: bool,
    starts_think: bool,
    reasoning_tags: (&'static str, &'static str, &'static str),
    tools: Option<Value>,
    req_id: String,
    created: u64,
    model: String,
    guard: InflightGuard,
    metrics: Arc<Metrics>,
    sess_guard: Option<SessionBusyGuard>,
) -> Sse<impl futures_util::Stream<Item = Result<Event, std::convert::Infallible>>> {
    let stream = futures_util::stream::unfold(
        (rx, false, req_id, model, guard, metrics, sess_guard, if is_chat && reasoning_tags.0 != "<think>" { ReasoningSplitter::new_with_tags2(reasoning_tags.0, reasoning_tags.1, reasoning_tags.2) } else if starts_think && is_chat { ReasoningSplitter::starting_in_think() } else { ReasoningSplitter::new() }, None::<String>, std::collections::VecDeque::<StreamPiece>::new(), ToolStreamSplitter::new(), tools),
        move |(rx, sent_done, req_id, model, guard, metrics, sess_guard, mut splitter, mut pending_finish, mut flush_queue, mut tool_splitter, tools_val): (
            mpsc::Receiver<GenEvent>,
            bool,
            String,
            String,
            InflightGuard,
            Arc<Metrics>,
            Option<SessionBusyGuard>,
            ReasoningSplitter,
            Option<String>,
            std::collections::VecDeque<StreamPiece>,
            ToolStreamSplitter,
            Option<Value>,
        )| {
            let model_c = model.clone();
            let req_id_c = req_id.clone();
            async move {
                if sent_done {
                    return None;
                }
                loop {
                    if let Some(piece) = flush_queue.pop_front() {
                        let chunk = stream_chunk_value(is_chat, &req_id_c, created, &model_c, &piece);
                        return Some((Ok(Event::default().data(chunk.to_string())), (rx, false, req_id, model, guard, metrics, sess_guard, splitter, pending_finish, flush_queue, tool_splitter, tools_val)));
                    }
                    if let Some(fin) = pending_finish.take() {
                        let fin_chunk = if is_chat {
                            json!({
                                "id": req_id_c, "object": "chat.completion.chunk", "created": created,
                                "model": model_c,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": fin}]
                            })
                        } else {
                            json!({
                                "id": req_id_c, "object": "text_completion.chunk", "created": created,
                                "model": model_c,
                                "choices": [{"index": 0, "text": "", "finish_reason": fin}]
                            })
                        };
                        return Some((Ok(Event::default().data(fin_chunk.to_string())), (rx, false, req_id, model, guard, metrics, sess_guard, splitter, pending_finish, flush_queue, tool_splitter, tools_val)));
                    }
                    match rx.try_recv() {
                        Ok(GenEvent::Delta(delta)) => {
                            if delta.is_empty() {
                                continue;
                            }
                            let raw_emits: Vec<(bool, String)> = if is_chat {
                                splitter.feed(&delta)
                            } else {
                                vec![(false, delta)]
                            };
                            let tool_active = is_chat && tools_val.is_some();
                            let mut pieces: Vec<StreamPiece> = Vec::new();
                            for (is_r, t) in raw_emits {
                                if t.is_empty() {
                                    continue;
                                }
                                if is_r {
                                    pieces.push(StreamPiece::Reasoning(t));
                                } else if tool_active {
                                    pieces.extend(tool_splitter.feed(&t, tools_val.as_ref()));
                                } else {
                                    pieces.push(StreamPiece::Content(t));
                                }
                            }
                            pieces.retain(|pc| match pc {
                                StreamPiece::Reasoning(t) | StreamPiece::Content(t) => !t.is_empty(),
                                StreamPiece::ToolCall(_) => true,
                            });
                            if pieces.is_empty() {
                                continue;
                            }
                            let first = pieces.remove(0);
                            for e in pieces {
                                flush_queue.push_back(e);
                            }
                            let chunk = stream_chunk_value(is_chat, &req_id_c, created, &model_c, &first);
                            return Some((Ok(Event::default().data(chunk.to_string())), (rx, false, req_id, model, guard, metrics, sess_guard, splitter, pending_finish, flush_queue, tool_splitter, tools_val)));
                        }
                        Ok(GenEvent::Done { ids, prompt_len, finish, .. }) => {
                            metrics.generated_tokens.fetch_add(ids.len() as u64, Ordering::Relaxed);
                            metrics.prompt_tokens.fetch_add(prompt_len as u64, Ordering::Relaxed);
                            if is_chat {
                                let tool_active = tools_val.is_some();
                                for (is_r, t) in splitter.finish() {
                                    if t.is_empty() {
                                        continue;
                                    }
                                    if is_r {
                                        flush_queue.push_back(StreamPiece::Reasoning(t));
                                    } else if tool_active {
                                        for pc in tool_splitter.feed(&t, tools_val.as_ref()) {
                                            flush_queue.push_back(pc);
                                        }
                                    } else {
                                        flush_queue.push_back(StreamPiece::Content(t));
                                    }
                                }
                                if tool_active {
                                    for pc in tool_splitter.finish() {
                                        flush_queue.push_back(pc);
                                    }
                                }
                                let finish = if tool_splitter.call_index > 0 && finish == "stop" {
                                    "tool_calls".to_string()
                                } else {
                                    finish
                                };
                                pending_finish = Some(finish);
                            } else {
                                pending_finish = Some(finish);
                            }
                            continue;
                        }
                        Ok(GenEvent::Err(e)) => {
                            metrics.errors.fetch_add(1, Ordering::Relaxed);
                            let chunk = json!({"error": {"message": e, "type": "server_error"}});
                            return Some((Ok(Event::default().data(chunk.to_string())), (rx, true, req_id, model, guard, metrics, sess_guard, splitter, pending_finish, flush_queue, tool_splitter, tools_val)));
                        }
                        Err(mpsc::TryRecvError::Empty) => {
                            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
                        }
                        Err(mpsc::TryRecvError::Disconnected) => {
                            return Some((Ok(Event::default().data("[DONE]")), (rx, true, req_id, model, guard, metrics, sess_guard, splitter, pending_finish, flush_queue, tool_splitter, tools_val)));
                        }
                    }
                }
            }
        },
    );
    Sse::new(stream).keep_alive(KeepAlive::default())
}

fn sse_stream(
    entry: Arc<ModelEntry>,
    prompt: Vec<u32>,
    max_tokens: usize,
    stop: Vec<String>,
    sample: SampleParams,
    is_chat: bool,
    starts_think: bool,
    reasoning_budget: Option<usize>,
    tools: Option<Value>,
    req_id: String,
    created: u64,
    metrics: Arc<Metrics>,
    guard: InflightGuard,
    session: Option<SessionReq>,
    sess_guard: Option<SessionBusyGuard>,
) -> Response {
    let reasoning_tags = reasoning_tags(&entry);
    let (tx, rx) = mpsc::channel::<GenEvent>();
    if entry
        .cmd_tx
        .send(EngineCmd::Generate { prompt, max_tokens, stop, sample, tx, session, reasoning_budget, starts_think })
        .is_err()
    {
        let (tx2, rx2) = mpsc::channel::<GenEvent>();
        let _ = tx2.send(GenEvent::Err("engine mati".to_string()));
        drop(tx2);
        return sse_from_rx(rx2, is_chat, starts_think, reasoning_tags, tools, req_id, created, entry.model_id.clone(), guard, metrics, sess_guard).into_response();
    }
    sse_from_rx(rx, is_chat, starts_think, reasoning_tags, tools, req_id, created, entry.model_id.clone(), guard, metrics, sess_guard).into_response()
}

async fn auth_mw(State(st): State<AppState>, req: Request, next: Next) -> Response {
    if let Some(key) = &st.api_key {
        let path = req.uri().path();
        if path != "/healthz" && path != "/metrics" {
            let ok = req
                .headers()
                .get("authorization")
                .and_then(|v| v.to_str().ok())
                .map(|v| v == format!("Bearer {key}"))
                .unwrap_or(false);
            if !ok {
                return err_response(StatusCode::UNAUTHORIZED, "API key tidak valid atau tidak ada");
            }
        }
    }
    next.run(req).await
}

async fn healthz(State(st): State<AppState>) -> Json<Value> {
    let entries: Vec<Arc<ModelEntry>> = st
        .models
        .lock()
        .map(|m| m.values().cloned().collect())
        .unwrap_or_default();
    let mut loaded = 0usize;
    for e in &entries {
        if query_stats(e.clone()).await.loaded {
            loaded += 1;
        }
    }
    Json(json!({"status": "ok", "models_loaded": loaded, "models_registered": entries.len(), "default_model": st.default_model}))
}

async fn list_models(State(st): State<AppState>) -> Json<Value> {
    let data: Vec<Value> = st
        .specs
        .keys()
        .map(|id| json!({"id": id, "object": "model", "created": now_secs(), "owned_by": "pascal-infer"}))
        .collect();
    Json(json!({"object": "list", "data": data}))
}

async fn set_cache_budget(entry: Arc<ModelEntry>, reserve_mb: u64, wait_idle: bool) -> std::result::Result<u64, String> {
    let (tx, rx) = mpsc::channel();
    if entry
        .cmd_tx
        .send(EngineCmd::SetCacheBudget { reserve_mb, wait_idle, tx })
        .is_err()
    {
        return Err("engine mati".to_string());
    }
    tokio::task::spawn_blocking(move || {
        rx.recv().unwrap_or_else(|_| Err("engine tidak menjawab permintaan budget".to_string()))
    })
    .await
    .unwrap_or_else(|e| Err(e.to_string()))
}

async fn shrink_moe_for_sidecar(st: &AppState) -> Result<(), Response> {
    let entries: Vec<Arc<ModelEntry>> = st
        .models
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .filter(|e| !e.is_dense)
        .cloned()
        .collect();
    for e in entries {
        if query_stats(e.clone()).await.loaded {
            if let Err(err) = set_cache_budget(e.clone(), st.sidecar_reserve_mb, false).await {
                return Err(err_response_retry(
                    StatusCode::SERVICE_UNAVAILABLE,
                    &format!("menyiapkan VRAM sidecar gagal (MoE sedang aktif?): {err}"),
                    5,
                ));
            }
        }
    }
    Ok(())
}

async fn query_stats(entry: Arc<ModelEntry>) -> StatsSnapshot {
    let (tx, rx) = mpsc::channel::<StatsSnapshot>();
    if entry.cmd_tx.send(EngineCmd::Stats { tx }).is_err() {
        return StatsSnapshot::default();
    }
    tokio::task::spawn_blocking(move || rx.recv().unwrap_or_default())
        .await
        .unwrap_or_default()
}

async fn stats_handler(State(st): State<AppState>) -> Response {
    let entries: Vec<Arc<ModelEntry>> = st
        .models
        .lock()
        .map(|m| m.values().cloned().collect())
        .unwrap_or_default();
    let mut models = Vec::new();
    let mut free = 0u64;
    let mut total = 0u64;
    for e in entries {
        let s = query_stats(e.clone()).await;
        free = s.free_bytes;
        total = s.total_bytes;
        let denom = (s.hits + s.misses) as f64;
        models.push(json!({
            "id": e.model_id, "loaded": s.loaded, "slots": e.n_slots,
            "cache_hits": s.hits, "cache_misses": s.misses,
            "hit_rate": if denom > 0.0 { s.hits as f64 / denom } else { 0.0 },
            "active_generations": s.active, "queued_requests": s.queued,
            "kv_pages_used": s.kv_used, "kv_pages_capacity": s.kv_capacity,
            "prefix_cache_entries": s.pc_entries, "prefix_cache_bytes": s.pc_bytes,
            "prefix_cache_hits": s.pc_hits, "prefix_cache_misses": s.pc_misses,
            "prefix_cache_stores": s.pc_stores
        }));
    }
    Json(json!({
        "models": models,
        "vram": {"free_bytes": free, "total_bytes": total, "used_bytes": total.saturating_sub(free)},
        "requests_total": st.metrics.requests.load(Ordering::Relaxed),
        "errors_total": st.metrics.errors.load(Ordering::Relaxed),
        "generated_tokens_total": st.metrics.generated_tokens.load(Ordering::Relaxed),
        "inflight_requests": st.metrics.inflight.load(Ordering::Relaxed),
        "switch_rejected_total": st.metrics.switch_rejected.load(Ordering::Relaxed),
        "min_dwell_ms": st.min_dwell.as_millis(),
        "max_inflight": st.max_inflight,
        "uptime_seconds": st.started.elapsed().as_secs(),
    }))
    .into_response()
}

async fn metrics_handler(State(st): State<AppState>) -> Response {
    let entries: Vec<Arc<ModelEntry>> = st
        .models
        .lock()
        .map(|m| m.values().cloned().collect())
        .unwrap_or_default();
    let mut out = String::new();
    out.push_str("# HELP pascal_requests_total Total HTTP generation requests\n# TYPE pascal_requests_total counter\n");
    out.push_str(&format!("pascal_requests_total {}\n", st.metrics.requests.load(Ordering::Relaxed)));
    out.push_str("# HELP pascal_errors_total Total failed requests\n# TYPE pascal_errors_total counter\n");
    out.push_str(&format!("pascal_errors_total {}\n", st.metrics.errors.load(Ordering::Relaxed)));
    out.push_str("# HELP pascal_generated_tokens_total Total generated tokens\n# TYPE pascal_generated_tokens_total counter\n");
    out.push_str(&format!("pascal_generated_tokens_total {}\n", st.metrics.generated_tokens.load(Ordering::Relaxed)));
    out.push_str("# HELP pascal_prompt_tokens_total Total prompt tokens\n# TYPE pascal_prompt_tokens_total counter\n");
    out.push_str(&format!("pascal_prompt_tokens_total {}\n", st.metrics.prompt_tokens.load(Ordering::Relaxed)));
    let uptime = st.started.elapsed().as_secs_f64();
    let tps = st.metrics.generated_tokens.load(Ordering::Relaxed) as f64 / uptime.max(0.001);
    out.push_str("# HELP pascal_tps Average generated tokens/sec since start\n# TYPE pascal_tps gauge\n");
    out.push_str(&format!("pascal_tps {}\n", tps));
    out.push_str("# HELP pascal_uptime_seconds Seconds since server start\n# TYPE pascal_uptime_seconds gauge\n");
    out.push_str(&format!("pascal_uptime_seconds {}\n", uptime));
    out.push_str("# HELP pascal_inflight_requests Requests currently admitted\n# TYPE pascal_inflight_requests gauge\n");
    out.push_str(&format!("pascal_inflight_requests {}\n", st.metrics.inflight.load(Ordering::Relaxed)));
    out.push_str("# HELP pascal_switch_rejected_total Switches rejected by anti-thrash min-dwell\n# TYPE pascal_switch_rejected_total counter\n");
    out.push_str(&format!("pascal_switch_rejected_total {}\n", st.metrics.switch_rejected.load(Ordering::Relaxed)));
    for e in entries {
        let s = query_stats(e.clone()).await;
        out.push_str(&format!(
            "pascal_engine_cache_hits{{model=\"{}\"}} {}\n",
            e.model_id, s.hits
        ));
        out.push_str(&format!(
            "pascal_engine_cache_misses{{model=\"{}\"}} {}\n",
            e.model_id, s.misses
        ));
        out.push_str(&format!(
            "pascal_engine_loaded{{model=\"{}\"}} {}\n",
            e.model_id, s.loaded as u8
        ));
        out.push_str(&format!(
            "pascal_vram_used_bytes{{model=\"{}\"}} {}\n",
            e.model_id,
            s.total_bytes.saturating_sub(s.free_bytes)
        ));
        let denom = (s.hits + s.misses) as f64;
        let hit_rate = if denom > 0.0 { s.hits as f64 / denom } else { 0.0 };
        out.push_str(&format!("pascal_expert_hit_rate{{model=\"{}\"}} {}\n", e.model_id, hit_rate));
        out.push_str(&format!("pascal_queue_depth{{model=\"{}\"}} {}\n", e.model_id, s.queued));
        out.push_str(&format!("pascal_active_generations{{model=\"{}\"}} {}\n", e.model_id, s.active));
        out.push_str(&format!("pascal_kv_pages_used{{model=\"{}\"}} {}\n", e.model_id, s.kv_used));
        out.push_str(&format!("pascal_kv_pages_capacity{{model=\"{}\"}} {}\n", e.model_id, s.kv_capacity));
        out.push_str(&format!("pascal_vram_total_bytes{{model=\"{}\"}} {}\n", e.model_id, s.total_bytes));
        out.push_str(&format!("pascal_prefix_cache_entries{{model=\"{}\"}} {}\n", e.model_id, s.pc_entries));
        out.push_str(&format!("pascal_prefix_cache_bytes{{model=\"{}\"}} {}\n", e.model_id, s.pc_bytes));
        out.push_str(&format!("pascal_prefix_cache_hits_total{{model=\"{}\"}} {}\n", e.model_id, s.pc_hits));
        out.push_str(&format!("pascal_prefix_cache_misses_total{{model=\"{}\"}} {}\n", e.model_id, s.pc_misses));
        out.push_str(&format!("pascal_prefix_cache_stores_total{{model=\"{}\"}} {}\n", e.model_id, s.pc_stores));
    }
    (
        StatusCode::OK,
        [("content-type", "text/plain; version=0.0.4")],
        out,
    )
        .into_response()
}

async fn unload_handler(State(st): State<AppState>, Json(req): Json<UnloadRequest>) -> Response {
    let id = req.model.clone().unwrap_or_else(|| st.default_model.clone());
    let entry = st
        .models
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&id)
        .cloned();
    let Some(entry) = entry else {
        // Belum pernah dimuat: tidak perlu memuat hanya untuk unload.
        return Json(json!({"unloaded": false, "already_unloaded": true, "model": id})).into_response();
    };
    if unload_entry(entry.clone()).await {
        mark_switch(&st);
        if entry.is_dense {
            // Mode A regrow: bila tidak ada dense lain yang resident, minta
            // MoE pendamping memulihkan pool expert ke pagar penuh (async).
            let other_dense: Vec<Arc<ModelEntry>> = st
                .models
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .values()
                .filter(|e| e.model_id != entry.model_id && st.dense_ids.contains(&e.model_id))
                .cloned()
                .collect();
            let mut dense_loaded = false;
            for e in other_dense {
                if query_stats(e).await.loaded { dense_loaded = true; break; }
            }
            if !dense_loaded {
                let moe_entries: Vec<Arc<ModelEntry>> = st
                    .models
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .values()
                    .filter(|e| !e.is_dense)
                    .cloned()
                    .collect();
                for e in moe_entries {
                    if query_stats(e.clone()).await.loaded {
                        tokio::spawn(async move {
                            match set_cache_budget(e.clone(), 0, true).await {
                                Ok(cap) => eprintln!("Mode A regrow: pool expert {} -> {} MiB", e.model_id, cap >> 20),
                                Err(err) => eprintln!("Mode A regrow {} gagal: {err}", e.model_id),
                            }
                        });
                    }
                }
            }
        }
        Json(json!({"unloaded": true, "model": entry.model_id})).into_response()
    } else {
        err_response(StatusCode::INTERNAL_SERVER_ERROR, "unload gagal/timeout")
    }
}

/// T4.5: `POST /v1/vram {"action":"grow|release","model":id}` — atur
/// pool expert cache MoE dalam pagar 7.408 MiB. Grow menunggu engine idle
/// (deferred otomatis bila masih streaming); release aman saat aktif.
async fn vram_handler(State(st): State<AppState>, Json(req): Json<VramRequest>) -> Response {
    let id = req.model.clone().unwrap_or_else(|| st.default_model.clone());
    let entry = st
        .models
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&id)
        .cloned();
    let Some(entry) = entry else {
        return err_response(StatusCode::NOT_FOUND, &format!("model '{id}' tidak termuat"));
    };
    if entry.is_dense {
        return err_response(StatusCode::BAD_REQUEST, "model dense tidak punya pool expert");
    }
    if !query_stats(entry.clone()).await.loaded {
        return err_response(StatusCode::CONFLICT, &format!("model '{id}' tidak resident"));
    }
    let reserve = match req.action.as_str() {
        "grow" | "regrow" => 0u64,
        "release" | "shrink" => st.sidecar_reserve_mb,
        other => {
            return err_response(StatusCode::BAD_REQUEST, &format!("action '{other}' tidak dikenal (grow|release)"));
        }
    };
    match set_cache_budget(entry.clone(), reserve, req.wait_idle).await {
        Ok(cap) => {
            mark_switch(&st);
            Json(json!({"model": entry.model_id, "action": req.action, "expert_pool_bytes": cap}))
                .into_response()
        }
        Err(e) => err_response_retry(StatusCode::SERVICE_UNAVAILABLE, &format!("atur VRAM gagal: {e}"), 5),
    }
}

/// Jalankan satu generasi non-stream lewat channel engine.
async fn run_generate(
    entry: Arc<ModelEntry>,
    prompt: Vec<u32>,
    max_tokens: usize,
    stop: Vec<String>,
    sample: SampleParams,
    session: Option<SessionReq>,
    reasoning_budget: Option<usize>,
    starts_think: bool,
) -> Result<(Vec<u32>, usize, String, Option<String>), String> {
    let (tx, rx) = mpsc::channel::<GenEvent>();
    entry
        .cmd_tx
        .send(EngineCmd::Generate { prompt, max_tokens, stop, sample, tx, session, reasoning_budget, starts_think })
        .map_err(|_| "engine mati".to_string())?;
    tokio::task::spawn_blocking(move || {
        loop {
            match rx.recv() {
                Ok(GenEvent::Delta(_)) => continue,
                Ok(GenEvent::Done { ids, prompt_len, finish, final_text }) => return Ok((ids, prompt_len, finish, final_text)),
                Ok(GenEvent::Err(e)) => return Err(e),
                Err(_) => return Err("engine mati di tengah generasi".to_string()),
            }
        }
    })
    .await
    .map_err(|e| e.to_string())?
}

async fn chat_completions(State(st): State<AppState>, Json(req): Json<ChatRequest>) -> Response {
    st.metrics.requests.fetch_add(1, Ordering::Relaxed);
    let Some(_inflight_guard) = try_admit(&st) else {
        st.metrics.errors.fetch_add(1, Ordering::Relaxed);
        return rate_limited_response();
    };
    if req.messages.is_empty() {
        st.metrics.errors.fetch_add(1, Ordering::Relaxed);
        return err_response(StatusCode::BAD_REQUEST, "messages kosong");
    }
    let entry = match get_entry(&st, req.model.as_deref()).await {
        Ok(e) => e,
        Err(r) => {
            st.metrics.errors.fetch_add(1, Ordering::Relaxed);
            return r;
        }
    };
    let json_mode = json_mode_of(&req.response_format);
    let stop = parse_stop(&req.stop);
    // Template GGUF per model adalah jalur utama; jalur ChatML lama
    // dipertahankan untuk tools/json-schema (parser tool_calls
    // native-nya belum diadaptasi) dan sebagai fallback bila render
    // template gagal.
    let legacy_prompt =
        json_mode || schema_of(&req.response_format).is_some();
    let (prompt, starts_think) = if legacy_prompt {
        (
            build_chat_prompt(&req.messages, req.tools.as_ref(), json_mode, schema_of(&req.response_format).as_ref()),
            false,
        )
    } else {
        match render_chat_template(&entry, &req.messages, req.tools.as_ref(), req.chat_template_kwargs.as_ref()) {
            Some(p) => {
                let st = p.trim_end().ends_with("<think>");
                (p, st)
            }
            None => (build_chat_prompt(&req.messages, None, false, None), false),
        }
    };
    if std::env::var_os("PASCAL_DUMP_PROMPT").is_some() {
        eprintln!("PROMPT_RENDER:\n{prompt}\n---END---");
    }
    // gemma4: llama.cpp memaksa BOS prepend (metadata GGUF false).
    let add_bos = entry.tok.pre == pascal_tok::PreKind::Gemma4;
    let tokens = entry.tok.encode(&prompt, add_bos, true);
    if tokens.len() >= entry.ctx_len {
        st.metrics.errors.fetch_add(1, Ordering::Relaxed);
        return err_response(StatusCode::BAD_REQUEST, &format!("prompt {} token melebihi konteks model {} token", tokens.len(), entry.ctx_len));
    }
    let max_tokens = clamp_max_tokens(req.max_tokens, entry.ctx_len, tokens.len());
    let (prep, sess_guard) = match prepare_session_prompt(&st, &entry, tokens, req.session_id.as_deref()) {
        Ok(v) => v,
        Err(r) => {
            st.metrics.errors.fetch_add(1, Ordering::Relaxed);
            return r;
        }
    };
    let tokens = prep.effective;
    let session = prep.session;
    let reasoning_budget = entry.reasoning_budget;
    if req.stream.unwrap_or(false) {
        let req_id = format!("chatcmpl-{}", now_secs());
        let sp = effective_sample_params(&entry, req.temperature, req.top_p, req.top_k, req.seed, req.repetition_penalty);
        return sse_stream(entry, tokens, max_tokens, stop, sp, true, starts_think, reasoning_budget, req.tools.clone(), req_id, now_secs(), st.metrics.clone(), _inflight_guard, session, sess_guard);
    }
    let _sess_hold = sess_guard;
    match run_generate(entry.clone(), tokens, max_tokens, stop, effective_sample_params(&entry, req.temperature, req.top_p, req.top_k, req.seed, req.repetition_penalty), session, reasoning_budget, starts_think).await {
        Ok((gen, plen, finish, final_text)) => {
            st.metrics.generated_tokens.fetch_add(gen.len() as u64, Ordering::Relaxed);
            st.metrics.prompt_tokens.fetch_add(plen as u64, Ordering::Relaxed);
            Json(completion_response(&entry, true, &gen, plen, &finish, final_text, json_mode, schema_of(&req.response_format), req.tools.as_ref(), starts_think)).into_response()
        }
        Err(e) => {
            st.metrics.errors.fetch_add(1, Ordering::Relaxed);
            err_response(StatusCode::INTERNAL_SERVER_ERROR, &e)
        }
    }
}

async fn completions(State(st): State<AppState>, Json(req): Json<CompletionRequest>) -> Response {
    st.metrics.requests.fetch_add(1, Ordering::Relaxed);
    let Some(_inflight_guard) = try_admit(&st) else {
        st.metrics.errors.fetch_add(1, Ordering::Relaxed);
        return rate_limited_response();
    };
    let entry = match get_entry(&st, req.model.as_deref()).await {
        Ok(e) => e,
        Err(r) => {
            st.metrics.errors.fetch_add(1, Ordering::Relaxed);
            return r;
        }
    };
    let tokens: Vec<u32> = match &req.prompt {
        Value::String(s) => entry.tok.encode(s, entry.tok.add_bos_token, true),
        Value::Array(a) => {
            if a.first().map(|v| v.is_number()).unwrap_or(false) {
                a.iter().filter_map(|v| v.as_u64().map(|n| n as u32)).collect()
            } else {
                let mut out = Vec::new();
                for p in a {
                    if let Some(s) = p.as_str() {
                        out.extend(entry.tok.encode(s, false, true));
                    }
                }
                out
            }
        }
        _ => return err_response(StatusCode::BAD_REQUEST, "prompt harus string/array"),
    };
    if tokens.is_empty() {
        st.metrics.errors.fetch_add(1, Ordering::Relaxed);
        return err_response(StatusCode::BAD_REQUEST, "prompt kosong");
    }
    if tokens.len() >= entry.ctx_len {
        st.metrics.errors.fetch_add(1, Ordering::Relaxed);
        return err_response(StatusCode::BAD_REQUEST, &format!("prompt {} token melebihi konteks model {} token", tokens.len(), entry.ctx_len));
    }
    let max_tokens = clamp_max_tokens(req.max_tokens, entry.ctx_len, tokens.len());
    let stop = parse_stop(&req.stop);
    let (prep, sess_guard) = match prepare_session_prompt(&st, &entry, tokens, req.session_id.as_deref()) {
        Ok(v) => v,
        Err(r) => {
            st.metrics.errors.fetch_add(1, Ordering::Relaxed);
            return r;
        }
    };
    let tokens = prep.effective;
    let session = prep.session;
    let reasoning_budget = entry.reasoning_budget;
    if req.stream.unwrap_or(false) {
        let req_id = format!("cmpl-{}", now_secs());
        let sp = effective_sample_params(&entry, req.temperature, req.top_p, req.top_k, req.seed, req.repetition_penalty);
        return sse_stream(entry, tokens, max_tokens, stop, sp, false, false, reasoning_budget, None, req_id, now_secs(), st.metrics.clone(), _inflight_guard, session, sess_guard);
    }
    let _sess_hold = sess_guard;
    match run_generate(entry.clone(), tokens, max_tokens, stop, effective_sample_params(&entry, req.temperature, req.top_p, req.top_k, req.seed, req.repetition_penalty), session, reasoning_budget, false).await {
        Ok((gen, plen, finish, final_text)) => {
            st.metrics.generated_tokens.fetch_add(gen.len() as u64, Ordering::Relaxed);
            st.metrics.prompt_tokens.fetch_add(plen as u64, Ordering::Relaxed);
            Json(completion_response(&entry, false, &gen, plen, &finish, final_text, false, schema_of(&req.response_format), None, false)).into_response()
        }
        Err(e) => {
            st.metrics.errors.fetch_add(1, Ordering::Relaxed);
            err_response(StatusCode::INTERNAL_SERVER_ERROR, &e)
        }
    }
}

fn arg_value(args: &[String], name: &str) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == name {
            return args.get(i + 1).cloned();
        }
        if let Some(v) = args[i].strip_prefix(&format!("{name}=")) {
            return Some(v.to_string());
        }
        i += 1;
    }
    None
}

fn spec_id_from_path(path: &str) -> String {
    let stem = Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    stem.replace("-00001-of-00002", "").replace("-00001-of-00003", "").replace("-00001-of-00004", "")
}

fn estimate_dense_reserve_mb(set: &GgufSet, ctx: usize, n_slots: usize) -> Option<u64> {
    if set.arch() != Some("qwen2") { return None; }
    let n_layers = set.u32_of("qwen2.block_count")? as u64;
    let n_heads = set.u32_of("qwen2.attention.head_count")? as u64;
    let nkv = set.u32_of("qwen2.attention.head_count_kv").unwrap_or(n_heads as u32) as u64;
    let h = set.u32_of("qwen2.embedding_length")? as u64;
    let hd = set.u32_of("qwen2.attention.key_length")
        .unwrap_or_else(|| (h / n_heads.max(1)) as u32) as u64;
    if hd == 0 || hd % 32 != 0 || nkv == 0 { return None; }
    let mut bytes = set.total_tensor_bytes();
    if let Some(t) = set.tensor("token_embd.weight") { bytes = bytes.saturating_sub(t.info.nbytes()); }
    let n_pages = (ctx as u64 + 32) / 32;
    let page_bytes = 32 * nkv * (hd / 32) * 34;
    let kv = 2 * n_layers * n_pages * page_bytes * n_slots.max(1) as u64;
    let est = ((bytes + kv) >> 20) + 320;
    Some((est + 63) & !63)
}

async fn serve() -> Result<(), Box<dyn std::error::Error>> {
    // Determinisme output: jalur CPU tail (matvec CPU expert miss) memakai
    // urutan penjumlahan berbeda dari GPU sehingga token greedy bisa
    // bergantung pada state cache (dan merusak kesinambungan sesi).
    // Default server: paksa jalur GPU-all; opt-in eksperimen lewat
    // PASCAL_ENABLE_CPU_TAIL=1 (atau set PASCAL_NO_CPU_TAIL sendiri).
    if std::env::var("PASCAL_ENABLE_CPU_TAIL").ok().as_deref() != Some("1") {
        std::env::set_var("PASCAL_NO_CPU_TAIL", "1");
    }
    let args: Vec<String> = std::env::args().collect();
    let bind = arg_value(&args, "--bind").unwrap_or_else(|| "127.0.0.1:18100".to_string());
    let default_ctx: usize = arg_value(&args, "--ctx").and_then(|v| v.parse().ok()).unwrap_or(4096);
    let default_slots: usize = arg_value(&args, "--slots").and_then(|v| v.parse().ok()).unwrap_or(2);
    let sessions_dir: PathBuf = arg_value(&args, "--sessions-dir")
        .or_else(|| std::env::var("PASCAL_SESSIONS_DIR").ok())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "./pascal-sessions".to_string())
        .into();

    let mut specs: HashMap<String, ModelSpec> = HashMap::new();
    let mut default_model = String::new();
    if let Some(reg_path) = arg_value(&args, "--registry") {
        let text = std::fs::read_to_string(&reg_path)
            .map_err(|e| anyhow!("baca registry {reg_path}: {e}"))?;
        let arr: Vec<Value> = serde_json::from_str(&text)
            .map_err(|e| anyhow!("parse registry {reg_path}: {e}"))?;
        for item in &arr {
            let path = item.get("path").and_then(|v| v.as_str()).unwrap_or("").to_string();
            if path.is_empty() {
                continue;
            }
            let id = item
                .get("id")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| spec_id_from_path(&path));
            let ctx = item.get("ctx").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(default_ctx);
            let slots = item.get("slots").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(default_slots);
            if default_model.is_empty() {
                default_model = id.clone();
            }
            specs.insert(id, ModelSpec {
                path,
                ctx,
                slots: slots.max(1),
                def_temp: item.get("temperature").and_then(|v| v.as_f64()),
                def_repeat_penalty: item.get("repeat_penalty").and_then(|v| v.as_f64()),
                def_top_p: item.get("top_p").and_then(|v| v.as_f64()),
                def_top_k: item.get("top_k").and_then(|v| v.as_i64()),
                reasoning_budget: item.get("reasoning_budget").and_then(|v| v.as_u64()).map(|v| v as usize),
            });
        }
    }
    if let Some(mp) = arg_value(&args, "--model") {
        let id = spec_id_from_path(&mp);
        specs.insert(
            id.clone(),
            ModelSpec { path: mp, ctx: default_ctx, slots: default_slots.max(1), def_temp: None, def_top_p: None, def_top_k: None, reasoning_budget: None, def_repeat_penalty: None },
        );
        default_model = id;
    }
    if specs.is_empty() {
        return Err("tidak ada model: wajib --model atau --registry".into());
    }
    // Deteksi model dense (arch qwen2) dan sidecar kecil (Mode A) untuk
    // menyisihkan headroom VRAM dari pagar 7.408 MiB bagi MoE.
    let mut dense_ids: HashSet<String> = HashSet::new();
    let mut sidecar_ids: HashSet<String> = HashSet::new();
    let mut reserve_mb: u64 = 0;
    for (id, spec) in &specs {
        if let Ok(set) = GgufSet::open(&spec.path) {
            if set.arch() == Some("qwen2") {
                dense_ids.insert(id.clone());
                if let Some(est) = estimate_dense_reserve_mb(&set, spec.ctx, spec.slots) {
                    // Mode A hanya untuk sidecar kecil agar pool expert MoE tetap hidup.
                    if est <= 2400 {
                        sidecar_ids.insert(id.clone());
                        reserve_mb = reserve_mb.max(est);
                    }
                }
            }
        }
    }
    let env_reserve: u64 = std::env::var("PASCAL_VRAM_RESERVE_MB").ok()
        .and_then(|v| v.parse().ok()).unwrap_or(0);
    let reserve_total = reserve_mb.max(env_reserve);
    std::env::set_var("PASCAL_VRAM_RESERVE_MB", reserve_total.to_string());
    if reserve_total > 0 {
        eprintln!("mode A: sidecar {:?}, reserve VRAM {} MiB dari pagar 7408 MiB", sidecar_ids, reserve_total);
    }
    // PASCAL_SLOTS dibaca GpuModel::open dari env; set dari spec default
    // sebelum engine pertama dimuat (thread engine membaca saat open).
    std::env::set_var("PASCAL_SLOTS", specs[&default_model].slots.to_string());

    let max_inflight: u64 = std::env::var("PASCAL_INFERD_MAX_INFLIGHT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| {
            let m = specs.values().map(|s| s.slots).max().unwrap_or(2);
            (m as u64 * 4).max(8)
        });
    let state = AppState {
        models: Arc::new(Mutex::new(HashMap::new())),
        specs: specs.clone(),
        default_model: default_model.clone(),
        api_key: std::env::var("PASCAL_INFERD_API_KEY").ok().filter(|s| !s.is_empty()),
        metrics: Arc::new(Metrics::default()),
        max_inflight,
        started: std::time::Instant::now(),
        last_switch_ms: Arc::new(Mutex::new(None)),
        min_dwell: std::time::Duration::from_millis(
            std::env::var("PASCAL_MIN_DWELL_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(2500),
        ),
        sessions_dir,
        session_busy: Arc::new(Mutex::new(HashSet::new())),
        dense_ids,
        sidecar_ids,
        sidecar_reserve_mb: reserve_total,
    };
    let _ = std::fs::create_dir_all(&state.sessions_dir);
    // Muat model default lebih dulu agar /healthz langsung berarti.
    let default_entry = get_entry(&state, None)
        .await
        .map_err(|r| anyhow!("muat model default gagal: {r:?}"))?;
    // Mode A warm attach: preload satu model sidecar dense yang sudah
    // disiapkan reserve VRAM-nya agar request pertama <1 dtk. Matikan
    // dengan PASCAL_SIDECAR_PRELOAD=0 (attach dingin on-demand).
    if !state.sidecar_ids.is_empty()
        && std::env::var("PASCAL_SIDECAR_PRELOAD").ok().as_deref() != Some("0")
    {
        let mut ids: Vec<String> = state.sidecar_ids.iter().cloned().collect();
        ids.sort();
        if let Some(sid) = ids.first() {
            // lewati anti-thrash saat startup (bukan switch oleh pengguna)
            *state.last_switch_ms.lock().unwrap_or_else(|e| e.into_inner()) = None;
            let t0 = std::time::Instant::now();
            match get_entry(&state, Some(sid.as_str())).await {
                Ok(e) => eprintln!(
                    "preload sidecar {} selesai {:.3}s",
                    e.model_id,
                    t0.elapsed().as_secs_f64()
                ),
                Err(r) => eprintln!("preload sidecar {sid} gagal: {r:?}"),
            }
            *state.last_switch_ms.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
    }

    let app = Router::new()
        .route("/healthz", get(healthz))
        .route("/v1/models", get(list_models))
        .route("/v1/stats", get(stats_handler))
        .route("/metrics", get(metrics_handler))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/admin/unload", post(unload_handler))
        .route("/v1/vram", post(vram_handler))
        .layer(middleware::from_fn_with_state(state.clone(), auth_mw))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind(&bind).await?;
    eprintln!(
        "pascal-inferd: menyajikan di http://{bind} (default={}, {} slot)",
        default_entry.model_id, default_entry.n_slots
    );
    axum::serve(listener, app).await?;
    Ok(())
}


fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--model" || a.starts_with("--model=") || a == "--registry" || a.starts_with("--registry=")) {
        let rt = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
            Ok(r) => r,
            Err(e) => {
                eprintln!("FATAL: runtime tokio: {e}");
                return ExitCode::FAILURE;
            }
        };
        match rt.block_on(serve()) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("FATAL: server: {e}");
                ExitCode::FAILURE
            }
        }
    } else {
        probe()
    }
}

fn probe() -> std::process::ExitCode {
    println!("{}", pascal_kernels_ffi::Context::version());

    let ctx = match pascal_kernels_ffi::Context::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("FATAL: gagal membuat konteks CUDA: {e}");
            return ExitCode::FAILURE;
        }
    };
    let caps = ctx.caps();
    println!(
        "device sm_{}{} vmm={} granule={} MiB vram={}/{} MiB shared_optin={} B",
        caps.sm_major,
        caps.sm_minor,
        caps.vmm_supported,
        caps.granularity_bytes / (1024 * 1024),
        caps.vram_free_bytes / (1024 * 1024),
        caps.vram_total_bytes / (1024 * 1024),
        caps.max_shared_mem_optin
    );
    if !caps.is_sm61() {
        eprintln!("WARN: GPU bukan sm_61; kernel di-build untuk sm_61 saja");
    }
    if caps.vmm_supported == 0 {
        eprintln!("WARN: VMM tidak tersedia -> pascal-mem akan memakai SlabArena");
        return ExitCode::SUCCESS;
    }

    let arena = match VmmArena::new(ctx.clone(), ArenaRole::Core) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("arena gagal: {e:?}");
            return ExitCode::FAILURE;
        }
    };
    let g = arena.granule();
    println!(
        "vmm arena[{}]: base=0x{:x} granule={} MiB capacity={} chunk budget={} MiB",
        arena.role(),
        arena.base(),
        g / (1024 * 1024),
        arena.capacity_chunks(),
        arena.budget_bytes() / (1024 * 1024),
    );

    // Commit 4 chunk fisik (8 MiB di P4000) ke window VA.
    for idx in 0..4u64 {
        match arena.map_chunk(idx as usize) {
            Ok(handle) => match arena.chunk_va(idx as usize) {
                Ok(va) => println!(
                    "  map chunk {idx}: va=0x{va:x} handle=0x{handle:x}",
                ),
                Err(e) => {
                    eprintln!("chunk_va({idx}) gagal: {e:?}");
                    return ExitCode::FAILURE;
                }
            },
            Err(e) => {
                eprintln!("map chunk {idx} gagal: {e:?}");
                return ExitCode::FAILURE;
            }
        }
    }

    // Tulis-baca: memset chunk 0 lalu pastikan byte pertama terbaca balik.
    let va0 = match arena.chunk_va(0) {
        Ok(va) => va,
        Err(e) => {
            eprintln!("chunk_va(0) gagal: {e:?}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = ctx.memset_d8(va0, 0xA5, g) {
        eprintln!("memset_d8 arena gagal: {e}");
        return ExitCode::FAILURE;
    }
    let mut satu = [0u8; 1];
    if let Err(e) = ctx.copy_d2h(&mut satu, va0) {
        eprintln!("copy_d2h arena gagal: {e}");
        return ExitCode::FAILURE;
    }
    if satu[0] != 0xA5 {
        eprintln!("tulis-baca arena tidak cocok: terbaca 0x{:02x}, harap 0xa5", satu[0]);
        return ExitCode::FAILURE;
    }
    println!("vmm arena: tulis-baca OK (0xa5 @ chunk 0)");

    // "Shrink": lepas chunk terakhir, fisik 2 MiB kembali ke driver.
    if let Err(e) = arena.unmap_chunk(3) {
        eprintln!("unmap chunk 3 (shrink) gagal: {e:?}");
        return ExitCode::FAILURE;
    }
    println!(
        "vmm arena: shrink OK (mapped={} chunk, terpakai={} B)",
        arena.mapped_chunks(),
        arena.used_bytes(),
    );
    println!("vmm arena stats: {}", arena.stats().to_json());
    // Drop arena: chunk tersisa di-unmap + VA window dibebaskan (impl Drop).
    ExitCode::SUCCESS
}

#[cfg(test)]
mod sampling_tests {
    use super::*;

    #[test]
    fn temp_zero_is_argmax() {
        let logits = [0.1f32, 3.0, 1.0, -2.0];
        let mut rng = 42u64;
        for _ in 0..10 {
            assert_eq!(sample_token(&logits, 0.0, 1.0, 0, &mut rng), 1);
        }
    }

    #[test]
    fn topk1_is_argmax() {
        let logits = [0.1f32, 3.0, 1.0];
        let mut rng = 7u64;
        assert_eq!(sample_token(&logits, 0.7, 1.0, 1, &mut rng), 1);
    }

    #[test]
    fn seeded_deterministic() {
        let logits: Vec<f32> = (0..50).map(|i| (i as f32 * 0.37).sin() * 2.0).collect();
        let mut a = 12345u64;
        let mut b = 12345u64;
        for _ in 0..20 {
            assert_eq!(
                sample_token(&logits, 0.8, 0.95, 20, &mut a),
                sample_token(&logits, 0.8, 0.95, 20, &mut b)
            );
        }
    }

    #[test]
    fn both_outcomes_appear() {
        let logits = [0.0f32, 0.0];
        let mut rng = 99u64;
        let mut seen = [false; 2];
        for _ in 0..200 {
            seen[sample_token(&logits, 1.0, 1.0, 0, &mut rng) as usize] = true;
        }
        assert!(seen[0] && seen[1]);
    }

    #[test]
    fn schema_subset_validasi() {
        let schema = json!({
            "type": "object",
            "required": ["name", "age"],
            "additionalProperties": false,
            "properties": {
                "name": {"type": "string", "minLength": 1},
                "age": {"type": "integer", "minimum": 0},
                "tags": {"type": "array", "items": {"type": "string"}}
            }
        });
        let ok = json!({"name": "Ada", "age": 36, "tags": ["x"]});
        let mut errs = Vec::new();
        validate_schema_subset(&ok, &schema, "$", &mut errs);
        assert!(errs.is_empty(), "{errs:?}");
        let bad = json!({"name": "", "age": -1, "extra": 1});
        validate_schema_subset(&bad, &schema, "$", &mut errs);
        assert!(errs.len() >= 3, "{errs:?}");
        let arr_schema = json!({"type": "array", "minItems": 2, "items": {"type": "integer"}});
        let bad2 = json!([1, "x"]);
        let mut e2 = Vec::new();
        validate_schema_subset(&bad2, &arr_schema, "$", &mut e2);
        assert!(!e2.is_empty(), "{e2:?}");
    }

    #[test]
    fn schema_of_ekstrak() {
        let rf = json!({"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}});
        assert!(schema_of(&Some(rf)).is_some());
        let rf2 = json!({"type": "json_object"});
        assert!(schema_of(&Some(rf2)).is_none());
        assert!(schema_of(&None).is_none());
    }

    #[test]
    fn session_id_validasi() {
        assert!(valid_session_id("s1"));
        assert!(valid_session_id("abc-123_XYZ"));
        assert!(!valid_session_id(""));
        assert!(!valid_session_id("../etc/passwd"));
        assert!(!valid_session_id("a/b"));
        assert!(!valid_session_id(&"a".repeat(129)));
    }

    #[test]
    fn repeat_penalty_menggeser_argmax() {
        // Token 0 adalah favorit tetapi baru saja dihasilkan berulang:
        // penalty 2.0 membaginya 3.0 -> 1.5 sehingga token 1 menang.
        let logits = [3.0f32, 2.9, 0.0];
        let hist = [0u32, 0, 0];
        let pen = apply_repeat_penalty(&logits, &hist, 64, 2.0);
        assert!((pen[0] - 1.5).abs() < 1e-6);
        let mut rng = 3u64;
        assert_eq!(sample_token(&pen, 0.0, 1.0, 0, &mut rng), 1);
        // penalty 1.0 = identitas; jendela last_n membatasi riwayat.
        let same = apply_repeat_penalty(&logits, &hist, 64, 1.0);
        assert_eq!(same, logits);
        let windowed = apply_repeat_penalty(&logits, &[0u32, 1, 1], 1, 2.0);
        assert!((windowed[0] - 3.0).abs() < 1e-6 && (windowed[1] - 1.45).abs() < 1e-6,
            "hanya token terakhir dalam jendela yang terpenalti: {windowed:?}");
    }

    #[test]
    fn topp_small_keeps_only_top() {
        let logits = [10.0f32, 0.0, 0.0];
        let mut rng = 5u64;
        for _ in 0..20 {
            assert_eq!(sample_token(&logits, 1.0, 0.5, 0, &mut rng), 0);
        }
    }
}
