//! Pemetaan byte ↔ unicode ala GPT-2 (port dari `bytes_to_unicode()` di `llama.cpp`/`transformers`).
//!
//! Setiap byte 0..=255 dipetakan ke satu karakter unicode yang "aman" dicetak, sehingga BPE
//! dapat bekerja pada string tanpa kehilangan byte arbitrer (penting untuk UTF-8 parsial).

/// 256 karakter; `id_to_char[b]` = karakter untuk byte `b`.
pub fn build_tables() -> ([char; 256], std::collections::HashMap<char, u8>) {
    let mut cs: Vec<u32> = (b'!' as u32..=b'~' as u32).collect(); // 33..=126
    cs.extend(0xA1u32..=0xAC); // ¡ .. ¬
    cs.extend(0xAEu32..=0xFF); // ® .. ÿ
    let mut bs: Vec<u32> = cs.clone();

    let mut n = 0u32;
    for b in 0..=255u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }

    // bs[i] -> cs[i] adalah pemetaan yang dipakai; susun tabel per byte.
    let mut id_to_char = ['\0'; 256];
    for (i, &b) in bs.iter().enumerate() {
        let c = char::from_u32(cs[i]).expect("codepoint gpt2 selalu valid");
        id_to_char[b as usize] = c;
    }
    let mut char_to_id = std::collections::HashMap::with_capacity(256);
    for (b, &c) in id_to_char.iter().enumerate() {
        char_to_id.insert(c, b as u8);
    }
    (id_to_char, char_to_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tabel_bolak_balik() {
        let (id_to_char, char_to_id) = build_tables();
        for b in 0..=255u8 {
            assert_eq!(char_to_id[&id_to_char[b as usize]], b);
        }
        // spasi -> 'Ġ' (U+0120), seperti GPT-2.
        assert_eq!(id_to_char[b' ' as usize], '\u{0120}');
        assert_eq!(id_to_char[b'A' as usize], 'A');
    }
}
