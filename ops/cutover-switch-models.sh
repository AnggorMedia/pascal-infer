#!/bin/bash
# T8.5: alihkan model LiteLLM ke pascal-inferd (http://172.19.0.1:18100/v1).
# PATCH /model/{id}/update partial: hanya model/api_base/api_key yang berubah;
# cost/rpm/team-access (model_info) tetap utuh. Nama model tidak berubah.
set -u
KEY=$(docker inspect litellm --format "{{range .Config.Env}}{{println .}}{{end}}" | grep "^LITELLM_MASTER_KEY=" | cut -d= -f2)
LITELLM=http://127.0.0.1:4000
NEW_BASE="${NEW_BASE:-http://172.19.0.1:18100/v1}"
MODELS=("$@")
[ ${#MODELS[@]} -eq 0 ] && MODELS=(Qwen3.6-35B-A3B Qwen3-Coder-30B Qwen4-35B-A3B Qwen2.5-Coder-1.5B DeepSeek-R1-7B)
for M in "${MODELS[@]}"; do
  MID=$(curl -s -m 10 -H "Authorization: Bearer $KEY" "$LITELLM/model/info" | python3 -c "
import json,sys
d=json.load(sys.stdin)
for m in d.get(\"data\",[]):
    if m[\"model_name\"]==\"$M\":
        print(m[\"model_info\"][\"id\"]); break
")
  [ -z "$MID" ] && { echo "SKIP $M: tidak ditemukan"; continue; }
  # Nama model yang dikirim ke pascal-inferd (id registry) bisa berbeda
  # dari nama LiteLLM: LFM2.5-24B (LiteLLM) == LFM2.5-24B-A2B (registry).
  PMODEL="$M"
  case "$M" in
    LFM2.5-24B) PMODEL="LFM2.5-24B-A2B" ;;
    # LiteLLM butuh prefiks provider openai/ untuk dua model ini; prefix
    # di-strip LiteLLM sebelum dikirim, pascal menerima nama polos.
    Ornith-1.5) PMODEL="openai/Ornith-1.5" ;;
    Qwen2.5-Coder-7B) PMODEL="openai/Qwen2.5-Coder-7B" ;;
  esac
  curl -s -m 15 -X PATCH -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
    -d "{\"litellm_params\":{\"model\":\"$PMODEL\",\"api_base\":\"$NEW_BASE\",\"api_key\":\"sk-local\"}}" \
    "$LITELLM/model/$MID/update" >/dev/null
  NOW=$(curl -s -m 10 -H "Authorization: Bearer $KEY" "$LITELLM/model/info" | python3 -c "
import json,sys
d=json.load(sys.stdin)
for m in d.get(\"data\",[]):
    if m[\"model_name\"]==\"$M\":
        print(m.get(\"litellm_params\",{}).get(\"api_base\",\"\")); break
")
  if [ "$NOW" = "$NEW_BASE" ]; then echo "OK   $M -> pascal-inferd"; else echo "GAGAL $M (sekarang: $NOW)"; fi
done
