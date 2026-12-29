#!/usr/bin/env bash
# Bandingkan tokenizer pascal-tok dengan referensi llama.cpp (`llama-tokenize --ids`).
#
# Pemakaian:  bench/tok_parity.sh [MODEL.gguf] [N_PROMPT]
# Keluaran :  ringkasan jumlah prompt yang identik + contoh mismatch pertama.
#
# Prompt dibuat deterministik oleh gen_prompts.py (campuran prosa ID/EN, kode Rust/Python/JS,
# SQL, JSON, markdown, angka, emoji, CJK, aksen, spasi/indentasi, dan token spesial chat).
#
# `--no-escape` WAJIB: secara default llama-tokenize memproses escape (mis. `\'` → `'`) sehingga
# prompt yang mengandung backslash akan berubah sebelum tokenisasi dan menghasilkan mismatch palsu.
set -uo pipefail

MODEL="${1:-/root/models/Qwen2.5-Coder-1.5B-Instruct-GGUF.gguf}"
N="${2:-200}"
ROOT="/opt/ai-stack/pascal-infer"
TOK="$ROOT/target/release/tok_dump"
REF_DIR="/opt/ai-stack/refs/llama.cpp/build/bin"
LLT="$REF_DIR/llama-tokenize"
export LD_LIBRARY_PATH="$REF_DIR"

for f in "$TOK" "$LLT" "$MODEL"; do
  [[ -e "$f" ]] || { echo "tidak ada: $f" >&2; exit 1; }
done

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

python3 "$ROOT/bench/gen_prompts.py" "$N" > "$WORK/prompts.jsonl" || exit 1

same=0; diff=0; shown=0
# Prompt dibaca sebagai JSON array (agar newline/tab aman sebagai argumen).
while IFS= read -r line; do
  prompt="$(printf '%s' "$line" | python3 -c 'import json,sys; sys.stdout.write(json.load(sys.stdin))')"

  a="$(printf '%s' "$prompt" | "$LLT" -m "$MODEL" --stdin --ids --no-escape 2>/dev/null)"
  b="$(printf '%s' "$prompt" | "$TOK" -m "$MODEL" --ids --parse-special 2>/dev/null)"

  if [[ "$a" == "$b" ]]; then
    same=$((same + 1))
  else
    diff=$((diff + 1))
    if [[ $shown -lt 5 ]]; then
      shown=$((shown + 1))
      echo "MISMATCH #$((same + diff))"
      echo "  prompt  : $(printf '%s' "$prompt" | head -c 160 | cat -A | head -1)"
      echo "  llama.cpp: $a"
      echo "  pascal-tok: $b"
    fi
  fi
done < "$WORK/prompts.jsonl"

total=$((same + diff))
echo "--------------------------------------------------------------"
echo "model      : $(basename "$MODEL")"
echo "prompt     : $total"
echo "identik    : $same"
echo "beda       : $diff"
if [[ $diff -eq 0 ]]; then
  echo "HASIL      : PARITAS PENUH ($same/$total)"
  exit 0
fi
echo "HASIL      : BELUM PARITAS ($same/$total)"
exit 1
