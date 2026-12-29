//! Pre-tokenizer: pemecah teks menjadi "kata" sebelum BPE.
//!
//! Algoritma ini adalah port langsung dari pola regex di `llama.cpp`
//! (`src/llama-vocab.cpp`, `llama_vocab_get_bpe_pre`). Semantik yang harus sama:
//!   * dipindai kiri-ke-kanan; pada tiap posisi alternatif dicoba **berurutan**;
//!   * alternatif pertama yang cocok menang, dan setiap alternatif **greedy**;
//!   * karakter yang tidak cocok oleh alternatif mana pun keluar sebagai kata satu karakter.
//!
//! Lihat `docs/06-IMPLEMENTATION-WORKPLAN.md` T2.3 untuk daftar model & tingkat paritasnya.

use unicode_general_category::{get_general_category, GeneralCategory as GC};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreKind {
    /// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
    Gpt2,
    /// cl100k/llama3: `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|…`
    Llama3,
    /// qwen2: seperti llama3 tetapi digit dipisah satu-satu (`\p{N}`).
    Qwen2,
    /// qwen35: seperti qwen2 tetapi combining mark (\p{M}) ikut huruf.
    Qwen35,
    /// spark2_5: num3 | cjk_run | ([punct][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    /// | <spasi>?[\p{P}\p{S}]+ | [\r\n] | \s+(?!\S) | \s+) | num1.
    Spark2_5,
    /// gemma4: SPM-style — tanpa pemecahan kata; hanya split pada run
    /// newline (`[^\n]+|[\n]+`). Spasi di-escape ke ▁ oleh normalizer
    /// (di encode_plain), BPE berjalan atas teks UTF-8 mentah.
    Gemma4,
    /// gpt-4o (gpt-oss): run huruf peka-kasus — alt1 prefix? U* L+,
    /// alt2 prefix? U+ L* (U = huruf/mark bukan a-z, L = bukan A-Z),
    /// lalu angka 1-3, punct+[\r\n/]*, run newline, sisa spasi.
    Gpt4o,
}

impl PreKind {
    /// Petakan nilai `tokenizer.ggml.pre` dari GGUF ke pretokenizer + flag perilakunya.
    ///
    /// Tabel ini mengikuti `llama_vocab::impl::init_tokenizer()` di
    /// `/opt/ai-stack/refs/llama.cpp/src/llama-vocab.cpp` — `ignore_merges` & `add_bos` adalah
    /// properti **nama pre**, bukan jenis pola (mis. `qwen35` vs `qwen4` memakai pola sama
    /// tetapi `qwen4` menyalakan `ignore_merges`).
    pub fn from_gguf_pre(pre: Option<&str>) -> Option<PreSpec> {
        let spec = |kind, ignore_merges, add_bos| PreSpec { kind, ignore_merges, add_bos };
        Some(match pre.unwrap_or("default") {
            "" | "default" | "gpt2" | "gpt-2" | "phi-2" => spec(Self::Gpt2, false, false),
            "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "midm-2.0"
            | "jina-v5-nano" | "lfm2" => spec(Self::Llama3, true, true),
            "qwen2" | "deepseek-r1-qwen" | "stablelm2" | "hunyuan" | "solar-open" | "grok-2" => {
                spec(Self::Qwen2, false, false)
            }
            "qwen35" => spec(Self::Qwen35, false, false),
            "spark2_5" => spec(Self::Spark2_5, false, false),
            "qwen4" => spec(Self::Qwen35, true, false),
            "gemma4" => spec(Self::Gemma4, false, true),
            "gpt-4o" => spec(Self::Gpt4o, false, false),
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreSpec {
    pub kind: PreKind,
    /// Bila kata sudah menjadi token utuh, merge BPE dilewati.
    pub ignore_merges: bool,
    /// Nilai `add_bos` default untuk pre ini (bisa ditimpa metadata GGUF).
    pub add_bos: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Cat {
    Letter,
    Mark,
    Number,
    Space,
    Crlf,
    Other,
}

fn cat_of(c: char, kind: PreKind) -> Cat {
    let gc = get_general_category(c);
    match gc {
        GC::UppercaseLetter | GC::LowercaseLetter | GC::TitlecaseLetter | GC::ModifierLetter
        | GC::OtherLetter => Cat::Letter,
        GC::NonspacingMark | GC::SpacingMark | GC::EnclosingMark => Cat::Mark,
        GC::DecimalNumber | GC::LetterNumber | GC::OtherNumber => Cat::Number,
        _ => {
            if c == '\r' || c == '\n' {
                Cat::Crlf
            } else if c.is_whitespace() {
                Cat::Space
            } else {
                let _ = kind;
                Cat::Other
            }
        }
    }
}

fn is_letter(cat: Cat, kind: PreKind) -> bool {
    cat == Cat::Letter
        || ((kind == PreKind::Qwen35 || kind == PreKind::Spark2_5 || kind == PreKind::Gpt4o) && cat == Cat::Mark)
}

/// Kelas GPT4O: U = [\p{L}\p{M}] bukan a-z; L = bukan A-Z.
fn gpt4o_word_end(cs: &[char], cats: &[Cat], i: usize) -> Option<usize> {
    let is_u = |j: usize| (cats[j] == Cat::Letter || cats[j] == Cat::Mark) && !cs[j].is_ascii_lowercase();
    let is_l = |j: usize| (cats[j] == Cat::Letter || cats[j] == Cat::Mark) && !cs[j].is_ascii_uppercase();
    let is_prefix = |j: usize| !matches!(cats[j], Cat::Letter | Cat::Number | Cat::Crlf);
    for alt in 0..2 {
        for use_prefix in [true, false] {
            let mut j = i;
            if use_prefix {
                if j >= cs.len() || !is_prefix(j) {
                    continue;
                }
                j += 1;
            }
            if alt == 0 {
                let mut u_end = j;
                while u_end < cs.len() && is_u(u_end) {
                    u_end += 1;
                }
                let mut u = u_end;
                loop {
                    let mut e = u;
                    while e < cs.len() && is_l(e) {
                        e += 1;
                    }
                    if e > u {
                        return Some(match_contraction(cs, e, true).unwrap_or(e));
                    }
                    if u == j {
                        break;
                    }
                    u -= 1;
                }
            } else {
                let mut u_end = j;
                while u_end < cs.len() && is_u(u_end) {
                    u_end += 1;
                }
                if u_end > j {
                    let mut e = u_end;
                    while e < cs.len() && is_l(e) {
                        e += 1;
                    }
                    return Some(match_contraction(cs, e, true).unwrap_or(e));
                }
            }
        }
    }
    None
}

fn is_space(cat: Cat) -> bool {
    cat == Cat::Space || cat == Cat::Crlf
}

fn is_crlf(cat: Cat) -> bool {
    cat == Cat::Crlf
}

const CONTRACTIONS: [&str; 7] = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];

/// Cocokkan kontraksi (opsional case-insensitive) pada posisi `i` (index char).
fn match_contraction(cs: &[char], i: usize, icase: bool) -> Option<usize> {
    if cs.get(i) != Some(&'\'') {
        return None;
    }
    for pat in CONTRACTIONS {
        let n = pat.chars().count();
        if i + n > cs.len() {
            continue;
        }
        let mut ok = true;
        for (k, pc) in pat.chars().enumerate() {
            let c = cs[i + k];
            let eq = if icase {
                c.to_ascii_lowercase() == pc
            } else {
                c == pc
            };
            if !eq {
                ok = false;
                break;
            }
        }
        if ok {
            return Some(i + n);
        }
    }
    None
}

/// Pindai run karakter dengan predikat, mulai `i`.
fn run_while<F: Fn(Cat) -> bool>(cats: &[Cat], i: usize, pred: F) -> usize {
    let mut j = i;
    while j < cats.len() && pred(cats[j]) {
        j += 1;
    }
    j
}

/// `\s*[\r\n]+` untuk llama3/qwen2/qwen35 — greedy & leftmost-longest: ambil seluruh run spasi
/// selama karakter terakhirnya CR/LF (sisanya jadi milik alternatif berikutnya).
fn match_newlines(cats: &[Cat], i: usize) -> Option<usize> {
    let end = run_while(cats, i, is_space);
    let mut j = end;
    while j > i && !is_crlf(cats[j - 1]) {
        j -= 1;
    }
    (j > i).then_some(j)
}

/// `\s+(?!\S)|\s+`
fn match_spaces_then_rest(cats: &[Cat], i: usize) -> Option<usize> {
    if !is_space(cats[i]) {
        return None;
    }
    let end = run_while(cats, i, is_space);
    if end < cats.len() {
        // Diikuti non-space → `(?!\S)` memaksa backtrack satu karakter spasi.
        if end - i >= 2 {
            return Some(end - 1);
        }
    } else {
        return Some(end);
    }
    // Alternatif terakhir: seluruh run spasi.
    Some(end)
}

/// Jumlah digit di depan (untuk `\p{N}{1,3}` dengan pengelompokan 3-dari-kanan).
fn digit_run(cats: &[Cat], i: usize) -> usize {
    run_while(cats, i, |c| c == Cat::Number) - i
}

/// Pecah `text` menjadi kata sesuai `kind`. Hasil berupa irisan dari `text` (tanpa alokasi).
pub fn split_words<'a>(kind: PreKind, text: &'a str) -> Vec<&'a str> {
    if kind == PreKind::Gemma4 {
        // [^\n]+ | [\n]+ — run bukan-newline dan run newline bergantian.
        let mut out = Vec::new();
        let mut start = 0usize;
        for (i, c) in text.char_indices() {
            let boundary = if c == '\n' {
                start < i && text[start..i].chars().next() != Some('\n')
            } else {
                start < i && text[start..i].chars().next() == Some('\n')
            };
            if boundary {
                out.push(&text[start..i]);
                start = i;
            }
        }
        if start < text.len() {
            out.push(&text[start..]);
        }
        return out;
    }
    let cs: Vec<char> = text.chars().collect();
    let cats: Vec<Cat> = cs.iter().map(|&c| cat_of(c, kind)).collect();
    // offset byte untuk setiap index char (n+1 entri)
    let mut offs: Vec<usize> = Vec::with_capacity(cs.len() + 1);
    let mut o = 0usize;
    for c in &cs {
        offs.push(o);
        o += c.len_utf8();
    }
    offs.push(o);

    let mut out = Vec::new();
    let mut i = 0usize;
    let icase = kind != PreKind::Gpt2;

    while i < cs.len() {
        let mut end = None;

        // 1. kontraksi
        if let Some(e) = match_contraction(&cs, i, icase) {
            end = Some(e);
        }

        // 2. huruf dengan prefiks opsional
        if end.is_none() {
            if kind == PreKind::Gpt4o {
                end = gpt4o_word_end(&cs, &cats, i);
            } else if kind == PreKind::Gpt2 {
                let mut j = i;
                if cats[j] == Cat::Space {
                    j += 1;
                }
                if j < cats.len() && cats[j] == Cat::Letter {
                    end = Some(run_while(&cats, j, |c| c == Cat::Letter));
                }
            } else {
                let mut j = i;
                // [^\r\n\p{L}\p{N}]? — satu karakter bebas bukan crlf/huruf/angka
                if is_letter(cats[j], kind) {
                    end = Some(run_while(&cats, j, |c| is_letter(c, kind)));
                } else if !is_crlf(cats[j]) && cats[j] != Cat::Number && j + 1 < cs.len() {
                    j += 1;
                    if is_letter(cats[j], kind) {
                        end = Some(run_while(&cats, j, |c| is_letter(c, kind)));
                    }
                }
            }
        }

        // 3. angka
        if end.is_none() && cats[i] == Cat::Number {
            match kind {
                PreKind::Gpt2 => {
                    let mut j = i;
                    if cats[j] == Cat::Space {
                        j += 1;
                    }
                    if j < cats.len() && cats[j] == Cat::Number {
                        end = Some(run_while(&cats, j, |c| c == Cat::Number));
                    }
                }
                PreKind::Llama3 | PreKind::Spark2_5 | PreKind::Gpt4o => {
                    // `rep(N, 1, 3)` — greedy dari KIRI (bukan dikelompokkan dari kanan):
                    // "1234567890" → "123"|"456"|"789"|"0". Ini yang dipakai `llama3`
                    // di llama.cpp; `num3_right` hanyalah varian untuk pre lain.
                    let d = digit_run(&cats, i);
                    end = Some(i + d.min(3));
                }
                PreKind::Qwen2 | PreKind::Qwen35 | PreKind::Gemma4 => end = Some(i + 1),
            }
        }

        // 4. tanda baca / simbol, dengan spasi opsional dan ekor CR/LF
        if end.is_none() {
            let mut j = i;
            if cats[j] == Cat::Space {
                j += 1;
            }
            if j < cs.len()
                && !is_space(cats[j])
                && !is_letter(cats[j], kind)
                && cats[j] != Cat::Number
            {
                let m = run_while(&cats, j, |c| {
                    !is_space(c) && !is_letter(c, kind) && c != Cat::Number
                });
                if kind == PreKind::Gpt2 || kind == PreKind::Spark2_5 {
                    end = Some(m);
                } else {
                    end = Some(run_while(&cats, m, is_crlf));
                }
            }
        }

        // 5. spasi (spark2_5: [\r\n] tunggal didahulukan sebelum run spasi)
        if end.is_none() && is_space(cats[i]) {
            if kind == PreKind::Spark2_5 && cats[i] == Cat::Crlf {
                end = Some(i + 1);
            } else if kind != PreKind::Gpt2 && kind != PreKind::Spark2_5 {
                if let Some(e) = match_newlines(&cats, i) {
                    end = Some(e);
                }
            }
            if end.is_none() {
                end = match_spaces_then_rest(&cats, i);
            }
        }

        let e = end.unwrap_or(i + 1).max(i + 1);
        out.push(&text[offs[i]..offs[e]]);
        i = e;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt2_pisah_kata_dasar() {
        let w = split_words(PreKind::Gpt2, "Hello world!");
        assert_eq!(w, vec!["Hello", " world", "!"]);
    }

    #[test]
    fn qwen2_digit_satu_satu() {
        let w = split_words(PreKind::Qwen2, "abc123");
        assert_eq!(w, vec!["abc", "1", "2", "3"]);
    }

    #[test]
    fn llama3_digit_kelompok_tiga_dari_kiri() {
        let w = split_words(PreKind::Llama3, "1234567");
        assert_eq!(w, vec!["123", "456", "7"]);
        let w = split_words(PreKind::Llama3, "2024-12-21");
        assert_eq!(w, vec!["202", "4", "-", "12", "-", "21"]);
    }

    #[test]
    fn spasi_diakhir_ikut_kata_berikut() {
        // `\s+(?!\S)` + ` ?huruf` → spasi terakhir menempel ke kata berikutnya
        let w = split_words(PreKind::Llama3, "a   b");
        assert_eq!(w, vec!["a", "  ", " b"]);
    }

    #[test]
    fn newline_dan_kontraksi() {
        let w = split_words(PreKind::Qwen2, "it's\nok");
        assert_eq!(w, vec!["it", "'s", "\n", "ok"]);
    }

    #[test]
    fn spark2_5_split() {
        assert_eq!(
            split_words(PreKind::Spark2_5, "Hello world, this is 12345."),
            vec!["Hello", " world", ",", " this", " is", " ", "123", "45", "."]
        );
        assert_eq!(split_words(PreKind::Spark2_5, "abc123"), vec!["abc", "123"]);
        assert_eq!(split_words(PreKind::Spark2_5, "a\n\nb"), vec!["a", "\n", "\n", "b"]);
    }

    #[test]
    fn gemma4_split_newline_saja() {
        assert_eq!(
            split_words(PreKind::Gemma4, "Hello world 123\n\nnext line"),
            vec!["Hello world 123", "\n\n", "next line"]
        );
        assert_eq!(split_words(PreKind::Gemma4, "\nabc\n"), vec!["\n", "abc", "\n"]);
        assert_eq!(split_words(PreKind::Gemma4, "abc"), vec!["abc"]);
    }

    #[test]
    fn gpt4o_split_kasus_dan_newline() {
        assert_eq!(split_words(PreKind::Gpt4o, "HelloWorld"), vec!["Hello", "World"]);
        assert_eq!(split_words(PreKind::Gpt4o, "ABCdef"), vec!["ABCdef"]);
        assert_eq!(split_words(PreKind::Gpt4o, "aBC"), vec!["a", "BC"]);
        assert_eq!(
            split_words(PreKind::Gpt4o, "OpenAI.\nKnowledge cutoff: 2024-06\n\nReasoning"),
            vec!["Open", "AI", ".\n", "Knowledge", " cutoff", ":", " ", "202", "4", "-", "06", "\n\n", "Reasoning"]
        );
        assert_eq!(
            split_words(PreKind::Gpt4o, "don't test1234"),
            vec!["don't", " test", "123", "4"]
        );
    }

    #[test]
    fn kode_rust_terpisah_wajar() {
        // Tanda baca berurutan TIDAK dipisah satu-satu: alternatif `<spasi>?[^\s\p{L}\p{N}]+`
        // bersifat greedy, jadi `()` dan `!("` tetap satu kata — persis seperti llama.cpp.
        let w = split_words(PreKind::Qwen2, "fn main() { println!(\"hi\"); }");
        assert_eq!(
            w,
            vec!["fn", " main", "()", " {", " println", "!(\"", "hi", "\");", " }"]
        );
    }
}
