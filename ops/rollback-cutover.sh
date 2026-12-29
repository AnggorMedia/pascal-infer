#!/bin/bash
# Rollback T8.5 (< 1 menit): kembalikan api_base model LiteLLM ke llama-swap
# lalu matikan pascal-inferd. llama-swap auto-load pada request berikutnya.
set -u
KEY=$(docker inspect litellm --format "{{range .Config.Env}}{{println .}}{{end}}" | grep "^LITELLM_MASTER_KEY=" | cut -d= -f2)
LITELLM=http://127.0.0.1:4000
OLD_BASE="http://llama-swap:8080/v1"  # RESTORE DB, JANGAN kirim api_key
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
  [ -z "$MID" ] && { echo "SKIP $M"; continue; }
  PMODEL="$M"
  case "$M" in
    LFM2.5-24B) PMODEL="LFM2.5-24B" ;;
    Gemma-4-26B-A4B) PMODEL="gemma-4-26B-A4B" ;;
    Ornith-1.5) PMODEL="openai/Ornith-1.5" ;;
    Qwen2.5-Coder-7B) PMODEL="openai/Qwen2.5-Coder-7B" ;;
  esac
  curl -s -m 15 -X PATCH -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
    -d "{\"litellm_params\":{\"model\":\"$PMODEL\",\"api_base\":\"$OLD_BASE\",\"api_key\":\"sk-local\"}}" \
    "$LITELLM/model/$MID/update" >/dev/null
  NOW=$(curl -s -m 10 -H "Authorization: Bearer $KEY" "$LITELLM/model/info" | python3 -c "
import json,sys
d=json.load(sys.stdin)
for m in d.get(\"data\",[]):
    if m[\"model_name\"]==\"$M\":
        print(m.get(\"litellm_params\",{}).get(\"api_base\",\"\")); break
")
  if [ "$NOW" = "$OLD_BASE" ]; then echo "OK   $M -> llama-swap"; else echo "GAGAL $M (sekarang: $NOW)"; fi
done
systemctl disable --now pascal-inferd
echo "pascal-inferd dimatikan; llama-swap melayani request berikutnya (auto-load)."
