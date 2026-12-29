#!/usr/bin/env bash
# Benchmark T3.4: prefill t/s dan decode t/s terpisah, 3 ulangan, median.
#
# Baseline yang diukur adalah jalur **CPU f32** (`crates/pascal-models`), jadi
# angka decode kecil (~0,04-0,15 t/s terukur di CT 102). Angka ini sengaja
# dilaporkan apa adanya; target >= 20 t/s hanya realistis di jalur GPU + MoE
# (task lain). Default token = 8 supaya bench selesai dalam hitungan menit.
#
# Pemakaian:
#   bench/bench_tps.sh                    # 1.5B + 7B, 3 ulangan
#   bench/bench_tps.sh --model 1.5b       # hanya 1,5B
#   bench/bench_tps.sh --ulang 1 --tokens 8
#
# Hasil: tabel di stdout + `bench/tps.json` (mesin-terbaca).

set -euo pipefail

export PATH=/root/.cargo/bin:$PATH

AKAR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$AKAR"

MODEL_15B="${MODEL_15B:-/root/models/Qwen2.5-Coder-1.5B-Instruct-GGUF.gguf}"
MODEL_7B="${MODEL_7B:-/root/models/q7b-fixed.gguf}"
TOKENS="${TOKENS:-8}"
ULANG="${ULANG:-3}"
PAGES="${PAGES:-8}"
TEMP="${TEMP:-0}"
OUT_JSON="$AKAR/bench/tps.json"
PROMPT="${PROMPT:-Tulis fungsi Python yang mengembalikan bilangan Fibonacci ke-n, lalu jelaskan singkat cara kerjanya.}"

PILIH=("1.5b" "7b")
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) PILIH=("$2"); shift 2 ;;
    --tokens) TOKENS="$2"; shift 2 ;;
    --ulang) ULANG="$2"; shift 2 ;;
    --pages) PAGES="$2"; shift 2 ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "argumen tidak dikenal: $1" >&2; exit 2 ;;
  esac
done

if [[ ! -x "$AKAR/target/release/generate" ]]; then
  echo "[build] cargo build --release --bin generate"
  cargo build --release -p pascal-models --bin generate >/dev/null
fi

median() {
  # median dari angka di stdin (satu per baris)
  sort -g | awk '{a[NR]=$1} END {
    if (NR == 0) { print "nan"; exit }
    if (NR % 2 == 1) printf "%.6f\n", a[(NR+1)/2];
    else printf "%.6f\n", (a[NR/2] + a[NR/2+1]) / 2;
  }'
}

ekstrak() {
  # $1 = berkas log, $2 = kunci ("prefill"|"decode")
  sed -n "s/^$2 *: [0-9]* token dalam [0-9.]* s = \([0-9.]*\) t\/s.*/\1/p" "$1" | head -1
}

ambil() {
  # $1 = kunci nilai dari baris "kv      : X halaman terpakai / Y (Z MiB), past_len N"
  sed -n "s/^kv *: \([0-9]*\) halaman terpakai \/ \([0-9]*\) (\([0-9.]*\) MiB).*/\1 \2 \3/p" "$1" | head -1
}

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

JSON_ROWS=()
TABEL=""

for nama in "${PILIH[@]}"; do
  case "$nama" in
    1.5b) M="$MODEL_15B" ;;
    7b)   M="$MODEL_7B" ;;
    *)    M="$nama" ;;
  esac
  if [[ ! -f "$M" ]]; then
    echo "[lewati] $nama: berkas $M tidak ada" >&2
    continue
  fi
  echo "[bench] $nama (tokens=$TOKENS, ulang=$ULANG, pages=$PAGES)" >&2

  for i in $(seq 1 "$ULANG"); do
    log="$TMP/${nama}_$i.log"
    ./target/release/generate --model "$M" --prompt "$PROMPT" \
      --tokens "$TOKENS" --temp "$TEMP" --seed 42 --pages "$PAGES" \
      > "$log" 2>&1 || { echo "gagal run $nama ulangan $i; lihat $log" >&2; tail -5 "$log" >&2; continue; }
    ekstrak "$log" prefill >> "$TMP/${nama}_prefill.txt"
    ekstrak "$log" decode >> "$TMP/${nama}_decode.txt"
    ambil "$log" > "$TMP/${nama}_kv.txt"
    cp "$log" "$TMP/${nama}_last.log"
  done

  if [[ ! -s "$TMP/${nama}_prefill.txt" ]]; then
    echo "[lewati] $nama: tidak ada hasil ukur" >&2
    continue
  fi

  PRE_MED=$(median < "$TMP/${nama}_prefill.txt")
  DEC_MED=$(median < "$TMP/${nama}_decode.txt")
  PRE_MIN=$(sort -g < "$TMP/${nama}_prefill.txt" | head -1)
  PRE_MAX=$(sort -g < "$TMP/${nama}_prefill.txt" | tail -1)
  DEC_MIN=$(sort -g < "$TMP/${nama}_decode.txt" | head -1)
  DEC_MAX=$(sort -g < "$TMP/${nama}_decode.txt" | tail -1)
  read -r HAL_TERPAKAI HAL_TOTAL KV_MIB <<< "$(tail -1 "$TMP/${nama}_kv.txt")"

  # Determinisme: bandingkan baris OUTPUT run pertama vs terakhir.
  OUT1=$(sed -n 's/^OUTPUT //p' "$TMP/${nama}_1.log" | head -1)
  OUTN=$(sed -n 's/^OUTPUT //p' "$TMP/${nama}_last.log" | head -1)
  if [[ "$OUT1" == "$OUTN" ]]; then DET="identik"; else DET="BERBEDA"; fi

  TABEL+="| $nama | $TOKENS | $PRE_MED | $DEC_MED | $KV_MIB | $HAL_TERPAKAI/$HAL_TOTAL | $DET |"$'\n'
  JSON_ROWS+=("$(printf '    {"model": "%s", "tokens": %d, "ulang": %d, "prefill_tps": %s, "prefill_min": %s, "prefill_max": %s, "decode_tps": %s, "decode_min": %s, "decode_max": %s, "kv_mib": %s, "kv_pages_terpakai": %s, "kv_pages_total": %s, "deterministik": %s}' \
    "$nama" "$TOKENS" "$ULANG" "$PRE_MED" "$PRE_MIN" "$PRE_MAX" "$DEC_MED" "$DEC_MIN" "$DEC_MAX" "${KV_MIB:-0}" "${HAL_TERPAKAI:-0}" "${HAL_TOTAL:-0}" \
    "$([[ "$DET" == "identik" ]] && echo true || echo false)")")
done

if [[ ${#JSON_ROWS[@]} -eq 0 ]]; then
  echo "tidak ada model yang berhasil diukur" >&2
  exit 1
fi

{
  printf '{\n'
  printf '  "tanggal": "%s",\n' "$(date -Iseconds)"
  printf '  "commit": "%s",\n' "$(git rev-parse --short HEAD 2>/dev/null || echo tidak-diketahui)"
  printf '  "jalur": "cpu-f32",\n'
  printf '  "catatan": "baseline CPU f32; target >=20 t/s hanya di jalur GPU+MoE",\n'
  printf '  "hasil": [\n'
  printf '%s\n' "$(IFS=$',\n'; echo "${JSON_ROWS[*]}")"
  printf '  ]\n'
  printf '}\n'
} > "$OUT_JSON"

echo
echo "| Model | Token | Prefill t/s (median) | Decode t/s (median) | KV MiB | Halaman | Determinisme |"
echo "|---|---|---|---|---|---|---|"
printf '%s' "$TABEL"
echo
echo "json: $OUT_JSON"
