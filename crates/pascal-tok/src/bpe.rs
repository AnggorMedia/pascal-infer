//! BPE merge atas simbol yang sudah di-byte-encode.
//!
//! Semantik yang direplikasi dari `llama.cpp` (`llm_tokenizer_bpe::tokenizer::tokenize`):
//!   * tiap kata dipecah menjadi simbol per karakter (string byte-encoded 1 char ↔ 1 byte);
//!   * pada setiap iterasi dipilih bigram dengan **rank terkecil**, seri diputus oleh **indeks
//!     kiri terkecil**, lalu satu merge dilakukan; ulangi sampai tidak ada bigram ber-rank;
//!   * bila `ignore_merges` menyala dan kata itu sendiri adalah token, merge dilewati;
//!   * simbol yang tidak ditemukan di vocab di-emit sebagai token byte (`<0xXX>`).

use std::collections::HashMap;

pub struct Bpe {
    /// teks (byte-encoded) → id token
    pub token_of_text: HashMap<String, u32>,
    /// id token → teks (index = id)
    pub texts: Vec<String>,
    /// (kiri, kanan) → prioritas merge; makin kecil makin diprioritaskan
    pub rank: HashMap<(u32, u32), u32>,
    /// byte mentah → id token byte (`<0xXX>`)
    pub byte_to_token: [Option<u32>; 256],
    pub ignore_merges: bool,
}

impl Bpe {
    /// Bangun BPE dari daftar token, daftar baris merge ("kiri kanan"), dan jenis pretokenizer.
    pub fn from_parts(
        tokens: &[String],
        merges: &[String],
        ignore_merges: bool,
    ) -> Self {
        let mut token_of_text = HashMap::with_capacity(tokens.len());
        for (id, t) in tokens.iter().enumerate() {
            token_of_text.entry(t.clone()).or_insert(id as u32);
        }

        let mut rank = HashMap::with_capacity(merges.len());
        for (r, line) in merges.iter().enumerate() {
            // Format GGUF: "kiri kanan" dengan satu spasi pemisah. Teks token sudah
            // byte-encoded sehingga tidak mungkin mengandung spasi mentah.
            let Some((a, b)) = line.split_once(' ') else {
                continue;
            };
            let (Some(&ia), Some(&ib)) = (token_of_text.get(a), token_of_text.get(b)) else {
                continue;
            };
            rank.entry((ia, ib)).or_insert(r as u32);
        }

        let mut byte_to_token = [None; 256];
        for (id, t) in tokens.iter().enumerate() {
            let b = t.as_bytes();
            if b.len() == 6 && t.starts_with("<0x") && t.ends_with('>') {
                if let Ok(v) = u8::from_str_radix(&t[3..5], 16) {
                    byte_to_token[v as usize].get_or_insert(id as u32);
                }
            }
        }

        Self {
            token_of_text,
            texts: tokens.to_vec(),
            rank,
            byte_to_token,
            ignore_merges,
        }
    }

    /// Tebak id token dari teks; `None` bila teks bukan token.
    pub fn id(&self, text: &str) -> Option<u32> {
        self.token_of_text.get(text).copied()
    }

    /// Gabungkan dua simbol; `None` bila hasil gabungan bukan token (tidak boleh terjadi).
    fn concat(&self, a: u32, b: u32) -> Option<u32> {
        let mut s = String::with_capacity(self.texts[a as usize].len() + self.texts[b as usize].len());
        s.push_str(&self.texts[a as usize]);
        s.push_str(&self.texts[b as usize]);
        self.token_of_text.get(&s).copied()
    }

    /// Tokenisasi satu kata yang sudah byte-encoded → daftar id token.
    pub fn merge_word(&self, word: &str) -> Vec<u32> {
        if word.is_empty() {
            return Vec::new();
        }
        if self.ignore_merges {
            if let Some(id) = self.id(word) {
                return vec![id];
            }
        }

        // 1. simbol awal: satu per karakter (byte-encoded)
        let mut syms: Vec<u32> = Vec::with_capacity(word.len());
        let mut unknown = false;
        for ch in word.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            match self.id(s) {
                Some(id) => syms.push(id),
                None => {
                    unknown = true;
                }
            }
        }
        if unknown {
            return self.byte_fallback(word);
        }

        self.merge_ids(syms)
    }

    /// Seperti merge_word tetapi untuk teks mentah (tanpa byte-encoding):
    /// simbol awal = karakter UTF-8 apa adanya; karakter tak dikenal
    /// di-emit sebagai token byte `<0xXX>` per byte UTF-8-nya, tanpa
    /// ikut merge (lagi pula tak ada token yang mengandung mereka).
    pub fn merge_word_raw(&self, word: &str) -> Vec<u32> {
        if word.is_empty() {
            return Vec::new();
        }
        if self.ignore_merges {
            if let Some(id) = self.id(word) {
                return vec![id];
            }
        }
        let mut out: Vec<u32> = Vec::new();
        let mut run: Vec<u32> = Vec::new();
        let flush = |run: &mut Vec<u32>, out: &mut Vec<u32>| {
            if !run.is_empty() {
                out.extend(self.merge_ids(std::mem::take(run)));
            }
        };
        for ch in word.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            match self.id(s) {
                Some(id) => run.push(id),
                None => {
                    flush(&mut run, &mut out);
                    let mut tmp = [0u8; 4];
                    for b in ch.encode_utf8(&mut tmp).as_bytes() {
                        if let Some(tid) = self.byte_to_token[*b as usize] {
                            out.push(tid);
                        }
                    }
                }
            }
        }
        flush(&mut run, &mut out);
        out
    }

    /// Loop merge atas daftar id simbol (dipakai merge_word & merge_word_raw).
    fn merge_ids(&self, mut syms: Vec<u32>) -> Vec<u32> {
        // merge berulang: pilih (rank, kiri) minimum
        loop {
            let mut best: Option<(u32, usize, u32)> = None; // (rank, idx, hasil)
            for i in 0..syms.len().saturating_sub(1) {
                let Some(&r) = self.rank.get(&(syms[i], syms[i + 1])) else {
                    continue;
                };
                let better = match best {
                    None => true,
                    Some((br, bi, _)) => r < br || (r == br && i < bi),
                };
                if better {
                    let Some(c) = self.concat(syms[i], syms[i + 1]) else {
                        continue;
                    };
                    best = Some((r, i, c));
                }
            }
            let Some((_, i, c)) = best else { break };
            syms.splice(i..i + 2, [c]);
        }
        syms
    }

    /// Fallback: setiap byte mentah menjadi token byte-nya sendiri.
    fn byte_fallback(&self, word: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(word.len());
        for ch in word.chars() {
            // balikkan byte-encoding: karakter tunggal → byte aslinya
            let b = crate::char_to_byte(ch);
            match self.byte_to_token[b as usize] {
                Some(id) => out.push(id),
                None => { /* tidak ada token byte: buang, spt llama.cpp */ }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bpe() -> Bpe {
        let tokens: Vec<String> = ["a", "b", "c", "ab", "abc", "bc", "\u{0120}", "\u{0120}a"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        // merge: "a b" rank 0 lebih diutamakan daripada "b c" rank 1
        let merges = vec![
            "a b".to_string(),
            "b c".to_string(),
            "ab c".to_string(),
            "\u{0120} a".to_string(),
        ];
        Bpe::from_parts(&tokens, &merges, false)
    }

    #[test]
    fn merge_ikut_rank_terkecil() {
        let b = bpe();
        let ids = b.merge_word("abc");
        assert_eq!(ids.len(), 1);
        assert_eq!(b.texts[ids[0] as usize], "abc");
    }

    #[test]
    fn tanpa_merge_jadi_per_karakter() {
        let b = bpe();
        let ids = b.merge_word("ac");
        assert_eq!(ids.len(), 2);
    }

    #[test]
    fn spasi_menempel_di_kata() {
        let b = bpe();
        let ids = b.merge_word("\u{0120}a");
        assert_eq!(ids.len(), 1);
        assert_eq!(b.texts[ids[0] as usize], "\u{0120}a");
    }
}
