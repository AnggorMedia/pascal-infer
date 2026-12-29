//! `pascal-tok` — tokenizer BPE tingkat-token (paritas dengan `llama.cpp`) untuk model GGUF
//! yang dipakai engine Pascal.
//!
//! Cakupan: vocabulary + merge + pre-tokenizer + decode. Chat template diteruskan apa adanya
//! (`chat_template()`) agar lapisan prompt di engine yang memutuskan formatnya.
//!
//! Lihat `docs/06-IMPLEMENTATION-WORKPLAN.md` T2.3.

pub mod bpe;
pub mod bytes;
pub mod pre;

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use pascal_gguf::{GgufSet, MetaValue};

pub use bpe::Bpe;
pub use pre::{PreKind, PreSpec};

// ---------------------------------------------------------------------------------------------
// byte map GPT-2
// ---------------------------------------------------------------------------------------------

static TABLES: OnceLock<([char; 256], HashMap<char, u8>)> = OnceLock::new();

fn tables() -> &'static ([char; 256], HashMap<char, u8>) {
    TABLES.get_or_init(bytes::build_tables)
}

/// Karakter byte-encoded → byte aslinya (kebalikan pemetaan GPT-2).
pub(crate) fn char_to_byte(c: char) -> u8 {
    *tables().1.get(&c).unwrap_or(&0)
}

/// Byte → karakter byte-encoded.
pub fn byte_to_char(b: u8) -> char {
    tables().0[b as usize]
}

fn byte_encode(word: &str) -> String {
    let (id_to_char, _) = tables();
    let mut s = String::with_capacity(word.len());
    for b in word.as_bytes() {
        s.push(id_to_char[*b as usize]);
    }
    s
}

// ---------------------------------------------------------------------------------------------
// Vocabulary
// ---------------------------------------------------------------------------------------------

#[derive(Debug)]
pub struct Error(pub String);
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "tokenizer: {}", self.0)
    }
}
impl std::error::Error for Error {}

type Result<T> = std::result::Result<T, Error>;

pub struct Vocabulary {
    pub pre: PreKind,
    bpe: Bpe,
    /// token_type GGUF per id (1 NORMAL, 2 UNKNOWN, 3 CONTROL, 4 USER_DEFINED, 6 BYTE)
    token_type: Vec<i32>,
    /// token spesial (kontrol/user-defined), diurutkan panjang menurun untuk pencocokan greedy
    specials: Vec<(String, u32)>,
    special_ids: HashSet<u32>,
    pub n_vocab: usize,
    pub model: String,
    pub default_bos: Option<u32>,
    pub default_eos: Option<u32>,
    pub add_space_prefix: bool,
    pub add_bos_token: bool,
    chat_template: Option<String>,
}

/// Baca metadata boolean: GGUF menyimpannya sebagai `Bool`, tetapi sebagian penulis
/// GGUF memakai `UINT32 0/1` — terima keduanya.
fn meta_bool(set: &GgufSet, key: &str) -> Option<bool> {
    match set.shards[0].get(key)? {
        MetaValue::Bool(b) => Some(*b),
        other => other.as_u64().map(|v| v != 0),
    }
}

fn meta_array<'a>(set: &'a GgufSet, key: &str) -> Result<&'a [MetaValue]> {
    set.shards[0]
        .get(key)
        .and_then(|v| v.as_array())
        .ok_or_else(|| Error(format!("metadata `{key}` tidak ada / bukan array")))
}

impl Vocabulary {
    /// Muat vocabulary dari GGUF (tokenizer selalu ada di shard pertama).
    pub fn from_gguf(set: &GgufSet) -> Result<Self> {
        let model = set.str_of("tokenizer.ggml.model").unwrap_or("gpt2").to_string();

        let tokens: Vec<String> = meta_array(set, "tokenizer.ggml.tokens")?
            .iter()
            .map(|v| v.as_str().map(|s| s.to_string()).unwrap_or_default())
            .collect();
        if tokens.is_empty() {
            return Err(Error("daftar token kosong".into()));
        }
        let n_vocab = tokens.len();

        let token_type: Vec<i32> = match set.shards[0].get("tokenizer.ggml.token_type") {
            Some(v) => v
                .as_array()
                .ok_or_else(|| Error("token_type bukan array".into()))?
                .iter()
                .map(|x| x.as_u64().map(|u| u as i32).unwrap_or(1))
                .collect(),
            None => vec![1; n_vocab],
        };

        let merges: Vec<String> = match set.shards[0].get("tokenizer.ggml.merges") {
            Some(v) => v
                .as_array()
                .ok_or_else(|| Error("merges bukan array".into()))?
                .iter()
                .map(|x| x.as_str().map(|s| s.to_string()).unwrap_or_default())
                .collect(),
            None => Vec::new(),
        };

        // Pre-tokenizer: model gemma4 dideteksi dari tokenizer.ggml.model
        // (seperti llama.cpp) — menang atas tebakan pre karena berkasnya
        // tidak menulis tokenizer.ggml.pre sama sekali.
        let arch0 = set.arch().unwrap_or("");
        let (spec, pre_from_meta) = if model == "gemma4" || arch0.starts_with("gemma4") {
            (
                PreSpec { kind: PreKind::Gemma4, ignore_merges: false, add_bos: true },
                false,
            )
        } else {
            match PreKind::from_gguf_pre(set.str_of("tokenizer.ggml.pre")) {
                Some(s) => (s, true),
                None => {
                    let arch = set.arch().unwrap_or("");
                    let kind = match arch {
                        a if a.starts_with("spark") => PreKind::Spark2_5,
                        a if a.starts_with("qwen3") || a.starts_with("qwen4") => PreKind::Qwen35,
                        a if a.starts_with("qwen2") => PreKind::Qwen2,
                        a if a.starts_with("llama") && !a.contains("2") => PreKind::Llama3,
                        _ => PreKind::Gpt2,
                    };
                    let ign = kind == PreKind::Llama3;
                    (
                        PreSpec {
                            kind,
                            ignore_merges: ign,
                            add_bos: ign,
                        },
                        false,
                    )
                }
            }
        };
        let pre = spec.kind;

        let bpe = Bpe::from_parts(&tokens, &merges, spec.ignore_merges);

        let mut specials: Vec<(String, u32)> = Vec::new();
        let mut special_ids = HashSet::new();
        for (id, ty) in token_type.iter().enumerate() {
            // CONTROL / USER_DEFINED / UNUSED dianggap spesial, seperti llama.cpp.
            if matches!(ty, 3 | 4 | 5) {
                specials.push((tokens[id].clone(), id as u32));
                special_ids.insert(id as u32);
            }
        }
        // id spesial bernama (bos/eos/...) juga harus dikenali walau tipenya NORMAL
        for key in [
            "tokenizer.ggml.bos_token_id",
            "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.unknown_token_id",
            "tokenizer.ggml.padding_token_id",
            "tokenizer.ggml.sep_token_id",
        ] {
            if let Some(id) = set.u32_of(key) {
                if (id as usize) < n_vocab && !special_ids.contains(&id) {
                    specials.push((tokens[id as usize].clone(), id));
                    special_ids.insert(id);
                }
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        specials.dedup_by(|a, b| a.1 == b.1);

        let add_space_prefix = meta_bool(set, "tokenizer.ggml.add_space_prefix").unwrap_or(false);
        // llama.cpp memaksa add_bos=true untuk gemma4 (workaround upstream)
        // walau metadata GGUF menulis false.
        let add_bos_token = if pre == PreKind::Gemma4 {
            true
        } else {
            meta_bool(set, "tokenizer.ggml.add_bos_token").unwrap_or(pre_from_meta && spec.add_bos)
        };

        Ok(Self {
            pre,
            bpe,
            token_type,
            specials,
            special_ids,
            n_vocab,
            model,
            default_bos: set.u32_of("tokenizer.ggml.bos_token_id"),
            default_eos: set.u32_of("tokenizer.ggml.eos_token_id"),
            add_space_prefix,
            add_bos_token,
            chat_template: set.str_of("tokenizer.chat_template").map(|s| s.to_string()),
        })
    }

    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }

    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.bpe.texts.get(id as usize).map(|s| s.as_str())
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special_ids.contains(&id)
    }

    pub fn special_id(&self, text: &str) -> Option<u32> {
        self.bpe.id(text)
    }

    /// Tokenisasi teks penuh. `parse_special` memungkinkan token spesial dikenali sebagai id
    /// tunggal (mis. `<|im_start|>`), meniru perilaku `llama_tokenize(..., special=true)`.
    pub fn encode(&self, text: &str, add_bos: bool, parse_special: bool) -> Vec<u32> {
        let mut out: Vec<u32> = Vec::with_capacity(text.len() / 3 + 8);
        if add_bos {
            if let Some(bos) = self.default_bos {
                out.push(bos);
            }
        }
        if parse_special && !self.specials.is_empty() {
            let mut pos = 0usize;
            let mut plain_start = 0usize;
            while pos < text.len() {
                let rest = &text[pos..];
                let mut hit: Option<(usize, u32)> = None;
                for (s, id) in &self.specials {
                    if rest.starts_with(s.as_str()) {
                        hit = Some((s.len(), *id));
                        break;
                    }
                }
                match hit {
                    Some((len, id)) => {
                        if plain_start < pos {
                            self.encode_plain(&text[plain_start..pos], &mut out);
                        }
                        out.push(id);
                        pos += len;
                        plain_start = pos;
                    }
                    None => {
                        // maju satu karakter (bukan byte) agar tetap di batas UTF-8
                        let ch = rest.chars().next().unwrap();
                        pos += ch.len_utf8();
                    }
                }
            }
            if plain_start < text.len() {
                self.encode_plain(&text[plain_start..], &mut out);
            }
        } else {
            self.encode_plain(text, &mut out);
        }
        out
    }

    /// Potongan teks biasa: pre-tokenizer → byte-encode → BPE merge.
    pub fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        if self.pre == PreKind::Gemma4 {
            self.encode_plain_gemma4(text, out);
            return;
        }
        let text = if self.add_space_prefix && !text.is_empty() && !text.starts_with(' ') {
            // llama.cpp menambahkan prefiks spasi (dipakai sebagian model BPE)
            " ".into()
        } else {
            std::borrow::Cow::Borrowed(text)
        };
        for word in pre::split_words(self.pre, text.as_ref()) {
            let enc = byte_encode(word);
            out.extend(self.bpe.merge_word(&enc));
        }
    }

    /// Jalur gemma4 (SPM): spasi sudah ter-escape menjadi ▁; segmen hanya
    /// dipisah pada run newline. Run newline utuh yang merupakan token
    /// dilewatkan dari merge (fix upstream llama.cpp untuk gemma4).
    fn encode_plain_gemma4(&self, text: &str, out: &mut Vec<u32>) {
        let escaped: String = text.chars().map(|c| if c == ' ' { '\u{2581}' } else { c }).collect();
        for word in pre::split_words(PreKind::Gemma4, &escaped) {
            if word.bytes().all(|b| b == b'\n') {
                if let Some(id) = self.bpe.id(word) {
                    out.push(id);
                    continue;
                }
            }
            out.extend(self.bpe.merge_word_raw(word));
        }
    }

    /// Kembalikan token id → teks asli (byte-encoded dibalik). Token spesial dilewatkan apa adanya.
    fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut buf: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let Some(t) = self.token_text(id) else { continue };
            if self.special_ids.contains(&id) {
                buf.extend_from_slice(t.as_bytes());
                continue;
            }
            if self.pre == PreKind::Gemma4 {
                // Token byte `<0xXX>` → byte mentah; ▁ → spasi.
                let tb = t.as_bytes();
                if tb.len() == 6 && t.starts_with("<0x") && t.ends_with('>') {
                    if let Ok(v) = u8::from_str_radix(&t[3..5], 16) {
                        buf.push(v);
                        continue;
                    }
                }
                for ch in t.chars() {
                    if ch == '\u{2581}' {
                        buf.push(b' ');
                    } else {
                        let mut tmp = [0u8; 4];
                        buf.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    }
                }
                continue;
            }
            for ch in t.chars() {
                match tables().1.get(&ch) {
                    Some(&b) => buf.push(b),
                    None => {
                        let mut tmp = [0u8; 4];
                        buf.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    }
                }
            }
        }
        buf
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    /// Decode parsial untuk streaming: byte UTF-8 yang belum lengkap di
    /// ekor ditahan (tidak diubah menjadi �) agar delta berikutnya
    /// menyambung utuh. Byte tidak valid di tengah tetap lossy seperti
    /// `decode`.
    pub fn decode_partial(&self, ids: &[u32]) -> String {
        let buf = self.decode_bytes(ids);
        match std::str::from_utf8(&buf) {
            Ok(s) => s.to_string(),
            Err(e) if e.error_len().is_none() => {
                String::from_utf8_lossy(&buf[..e.valid_up_to()]).into_owned()
            }
            Err(_) => String::from_utf8_lossy(&buf).into_owned(),
        }
    }

    /// Berapa token yang dihasilkan tanpa benar-benar menyimpan hasil (untuk uji cepat).
    pub fn count(&self, text: &str) -> usize {
        self.encode(text, false, false).len()
    }

    pub fn token_type(&self, id: u32) -> i32 {
        self.token_type.get(id as usize).copied().unwrap_or(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_encode_spasi() {
        assert_eq!(byte_encode(" a"), "\u{0120}a");
    }

    #[test]
    fn decode_partial_menahan_ekor_utf8() {
        // Vocab nyata bila tersedia (pola lfm3_dump); dilewati bila tidak.
        let path = std::path::Path::new("/root/models/lfm3-1.7b.gguf");
        if !path.exists() {
            return;
        }
        let set = pascal_gguf::GgufSet::open(path).expect("buka gguf");
        let v = Vocabulary::from_gguf(&set).expect("muat vocab");
        for text in ["a🦄b", "x👨‍👩‍👧y"] {
            let ids = v.encode(text, false, false);
            let full = v.decode(&ids);
            assert_eq!(full, text);
            assert_eq!(v.decode_partial(&ids), full);
            if ids.len() > 2 {
                let partial = v.decode_partial(&ids[..ids.len() - 1]);
                assert!(!partial.contains('\u{fffd}'), "partial mengandung replacement: {partial:?}");
                assert!(full.starts_with(&partial), "partial harus awalan full");
            }
        }
    }

    #[test]
    fn decode_membalikkan_utf8() {
        // tanpa vocabulary lengkap: cukup uji pemetaan tabel
        for (b, _) in (0..=255u8).map(|b| (b, b)) {
            assert_eq!(char_to_byte(byte_to_char(b)), b);
        }
    }
}
