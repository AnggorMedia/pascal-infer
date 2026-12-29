#!/usr/bin/env python3
"""Bangkitkan korpus prompt deterministik untuk uji paritas tokenizer.

Keluaran: satu JSON string per baris (newline di dalam prompt ikut di-encode sebagai `\n`
sehingga aman dibaca `while read`), total N prompt.

Kategori sengaja menekan semua cabang pre-tokenizer + BPE:
  * prosa Indonesia/Inggris, kontraksi (`don't`, `it's`),
  * kode Rust/Python/JS/SQL/JSON/bash (tanda baca beruntun, indentasi),
  * markdown, tabel, angka/versi/UUID/hex,
  * emoji, aksen, CJK, Arab, Kiril,
  * ekstrem spasi: leading/trailing, tab, double space, newline,
  * token spesial chat (`<|im_start|>`, `<|fim_prefix|>`),
  * potongan acak dari charset campuran (seed tetap).
"""

from __future__ import annotations

import json
import random
import sys

ID_PROSE = [
    "Halo, apa kabar hari ini?",
    "Saya sedang menguji mesin inferensi untuk kartu grafis Pascal.",
    "Tolong jelaskan cara kerja paging memori pada GPU.",
    "Pemrograman paralel membutuhkan pemahaman tentang race condition.",
    "Data yang tersimpan di NVMe harus dipindahkan ke VRAM sebelum dipakai.",
    "Kita perlu menghemat VRAM karena hanya tersedia delapan gigabyte.",
    "Apakah kamu bisa menulis unit test untuk fungsi ini?",
    "Konfigurasi sistem mencakup swap, zram, dan cache SSD.",
    "Pengguna kedua tidak boleh menunggu terlalu lama.",
    "Kualitas jawaban lebih penting daripada kecepatan mentah.",
    "Saya tidak tahu apakah ini akan berhasil, tapi mari kita coba.",
    "Mohon periksa kembali hasil pengujian tadi malam.",
    "Berkas konfigurasi berada di direktori /opt/ai-stack.",
    "Setiap sesi punya konteks percakapan yang terpisah.",
    "Model campuran ahli memilih beberapa ahli per lapisan.",
    "Kita harus mengukur latensi ekor, bukan hanya rata-rata.",
    "Pengujian dilakukan pada suhu ruang normal.",
    "Angka 1.234.567 dan 42,5 persen muncul di laporan.",
    "Jangan lupa mencatat hasilnya di RESULTS.md.",
    "Bila gagal, ulangi dengan ukuran blok yang lebih kecil.",
    "Saya ingin memahami mengapa throughput-nya turun.",
    "Pustaka itu belum mendukung operasi tersebut.",
    "Tim akan meninjau arsitektur pada hari Senin.",
    "Dokumentasi harus diperbarui bersamaan dengan kode.",
    "Kapasitas 24 GB cukup untuk menampung cache halaman.",
    "Kami menguji tiga mesin: llama.cpp, Strata, dan Atomic.",
    "Hasil pengujian sebelumnya menunjukkan 22 token per detik.",
    "Apakah ada cara mengurangi jumlah salinan memori?",
    "Perintah itu memerlukan hak akses root.",
    "Kesalahan kecil pada offset bisa merusak seluruh tensor.",
]

EN_PROSE = [
    "The quick brown fox jumps over the lazy dog.",
    "I don't think it's possible to fit that model in 8 GB.",
    "She'll check whether we've already merged the branch.",
    "They're going to optimize the kernel for compute capability 6.1.",
    "It's worth measuring before optimizing anything.",
    "We can't assume the cache is warm on the first request.",
    "The user asked: \"what's the token budget per second?\"",
    "Memory bandwidth is the limiting factor, not FLOPs.",
    "Please summarize the last three paragraphs.",
    "A quantized model loses some precision but saves memory.",
    "Write a function that returns the second largest element.",
    "This sentence contains a colon: and a semicolon; plus a dash - here.",
    "Approximately 20 tokens/second is the target throughput.",
    "He said he'd call back after the benchmark finishes.",
    "Don't forget to flush the staging buffer.",
    "The pipeline stages are: load, dequantize, compute, sample.",
    "Numbers like 1,048,576 and 0xdeadbeef appear here.",
    "It isn't clear whether the kernel is bound by latency.",
    "We've seen 830 MB/s sequential reads from the NVMe drive.",
    "Right now the engine handles one request at a time.",
]

CODE = [
    'fn main() { println!("hello"); }',
    "fn add(a: i32, b: i32) -> i32 { a + b }",
    "pub struct GgufSet { shards: Vec<Gguf>, tensors: Vec<TensorRef> }",
    "let v = tokens.iter().map(|t| t as u32).collect::<Vec<_>>();",
    "impl Vocabulary { pub fn encode(&self, s: &str) -> Vec<u32> { todo!() } }",
    "if x >= 0 && y <= 10 { z = x * y + 1; }",
    "match kind { PreKind::Gpt2 => 1, PreKind::Llama3 => 2, _ => 0 }",
    "fn f<'a>(s: &'a str) -> &'a [u8] { s.as_bytes() }",
    "#[derive(Debug, Clone, PartialEq)] enum Error { Io(std::io::Error) }",
    "cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, stream);",
    "for (int i = 0; i < n; ++i) acc += x[i] * y[i];",
    "def tokenize(text: str, add_bos: bool = False) -> list[int]:",
    "import numpy as np\nx = np.zeros((4, 8), dtype=np.float16)",
    "const f = async (req, res) => { res.json({ ok: true }); };",
    "SELECT id, name FROM users WHERE age > 18 ORDER BY name DESC LIMIT 10;",
    "INSERT INTO logs (ts, level, msg) VALUES (now(), 'warn', 'slow');",
    '{"model":"qwen2.5","temperature":0.7,"max_tokens":512,"stream":true}',
    "curl -sS -X POST http://127.0.0.1:8080/v1/chat/completions -d @body.json",
    "export CUDA_VISIBLE_DEVICES=0 && ./bench --iters 100 --warmup 10",
    "grep -rn 'unsafe' src/ | wc -l",
    "for f in *.gguf; do echo \"$f: $(stat -c%s \"$f\")\"; done",
    "let (a, b) = (x >> 31, y << 2 ^ z & 0xff);",
    "assert_eq!(decode(&encode(s)), s, \"roundtrip gagal untuk {:?}\", s);",
    "impl std::fmt::Display for Error { fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, \"{}\", self.0) } }",
    "scores[id] = softmax(logits[:n])[id];",
    "kernel<<<grid, block, smem, stream>>>(out, a, b, n);",
    "if err != nil { return fmt.Errorf(\"gagal: %w\", err) }",
    "<!-- komentar HTML --> <div class=\"x\">teks &amp; simbol</div>",
    "x = a ? b : c; // ternary, lalu -> arrow, lalu :: path",
    "const MAP: [u8; 3] = [0x00, 0xFF, 0x7F];",
]

MARKDOWN = [
    "# Judul\n\n- poin pertama\n- poin kedua\n- poin ketiga",
    "## Sub-bagian\n\n1. satu\n2. dua\n3. tiga",
    "| kolom | nilai |\n|-------|-------|\n| t/s   | 20.5  |",
    "> kutipan blok dengan **tebal** dan *miring* serta `kode`.",
    "```rust\nlet x = 1;\n```",
    "Tautan: [dokumen](https://example.com/path?q=1&r=2) dan gambar ![alt](a.png)",
    "Tanda bintang ***tebal miring*** dan garis bawah _miring_.",
    "Catatan kaki[^1] dengan referensi.\n\n[^1]: isi catatan.",
    "- [ ] tugas belum\n- [x] tugas selesai",
    "Persamaan: `y = mx + b` dan integral ∫₀¹ x² dx = 1/3.",
]

NUMBERS = [
    "1234567890 9876543210",
    "3.141592653589793 2.718281828",
    "0xDEADBEEF 0b1010_1010 0o755",
    "version 1.2.3-beta.4+build.567",
    "2024-12-21T15:04:05Z 2024-12-21",
    "550e8400-e29b-41d4-a716-446655440000",
    "path/to/file_2024_12_21.tar.gz",
    "Rp 1.500.000,00 dan $1,234.56 serta €9,99",
    "+62 812-3456-7890 / (021) 555-1234",
    "1e-9 6.02e23 -0.00001 100%",
    "contoh@email.co.id dan user+tag@sub.domain.org",
    "10.0.0.1:8080/api/v1/items?page=2&size=50",
    "#hashtag @mention _snake_case_ camelCase PascalCase",
    "a1b2c3d4e5f6  deadbeef  cafebabe",
    "Jan 1, 2025 - Feb 29, 2025 (delta 59 hari)",
]

UNICODE = [
    "emoji 🚀 🔥 ✅ ❌ 🧠 💾 🖥️ 📊",
    "aksen: à é î õ ü ç ñ ğ ş",
    "kana: ひらがな カタカナ 漢字 日本語のテキスト",
    "hangul: 안녕하세요 한국어 텍스트",
    "arab: مرحبا بالعالم هذا نص عربي",
    "cyrillic: Привет мир это русский текст",
    "thai: สวัสดีชาวโลก นี่คือข้อความ",
    "devanagari: नमस्ते दुनिया यह हिंदी पाठ है",
    "kombinasi: e\u0301 vs é (precomposed)",
    "simbol: ©®™ §¶†‡ • ‰ ‱ ± × ÷ ≠ ≤ ≥ ∞",
    "panah: ← ↑ → ↓ ↔ ⇒ ⇔ ⟶",
    "kotak: ░▒▓█ ▄▀▌▐ ■ □ ▪ ▫",
    "matematika: ∑ ∏ √ ∫ ≈ ∼ ∂ ∇ ∈ ∉",
    "full-width: ＡＢＣ１２３　（全角スペース）",
    "emoji ZWJ: 👨‍👩‍👧‍👦 👍🏽 🏳️‍🌈",
]

WHITESPACE = [
    "leading spaces:    teks setelah empat spasi",
    "trailing spaces: teks diikuti spasi    ",
    "tab\tseparated\tvalues\there",
    "double  space  between  words",
    "newline\ndi\ntengah\nteks",
    "campur\t spasi\ndan\ttab\n\nbaris kosong",
    "  \n  indentasi kode\n    lebih dalam\n",
    "crlf\r\nline\r\nending\r\n",
    "no_space_after_comma,but_space_after_semicolon; ok",
    "titik.titik.titik... dan elipsis… lainnya",
]

SPECIALS = [
    "<|im_start|>user\nHalo<|im_end|>\n<|im_start|>assistant\n",
    "<|endoftext|>",
    "<|fim_prefix|>fn main() {<|fim_suffix|>}<|fim_middle|>",
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>",
    "<|endofprompt|>Ringkas teks ini.",
    "<tool_call>{\"name\":\"x\"}</tool_call>",
    "<|file_separator|>berkas A<|file_separator|>berkas B",
    "Teks biasa <|im_start|> lalu token kontrol <|endoftext|>",
    "<|vision_start|><|image_pad|><|vision_end|>deskripsi",
    "<|repo_name|>org/proyek<|file_sep|>src/main.rs",
]

CHARSET = list("abcXYZ019 _-.,:;!?(){}[]<>\"'`/\\|@#$%^&*~+=éüñ日🚀\t\n")


def random_prompt(rng: random.Random) -> str:
    n = rng.randint(8, 90)
    return "".join(rng.choice(CHARSET) for _ in range(n))


def build(n: int) -> list[str]:
    rng = random.Random(20251221)
    pool: list[str] = []
    for bucket in (ID_PROSE, EN_PROSE, CODE, MARKDOWN, NUMBERS, UNICODE, WHITESPACE, SPECIALS):
        pool.extend(bucket)

    out: list[str] = []
    # 1 putaran seluruh kategori, lalu sisanya campuran acak + prompt acak karakter.
    for s in pool:
        out.append(s)
        if len(out) >= n:
            return out
    while len(out) < n:
        if rng.random() < 0.5:
            out.append(rng.choice(pool))
        else:
            out.append(random_prompt(rng))
    return out


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    for prompt in build(n):
        # ensure_ascii=False: emoji/CJK tetap harfiah; json.dumps menjamin satu baris
        sys.stdout.write(json.dumps(prompt, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
