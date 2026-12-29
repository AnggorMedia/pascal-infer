#!/bin/bash
pct exec 102 -- bash -c '
IMG=ghcr.io/mostlygeek/llama-swap:unified-cuda
curl -s -m 60 -X POST http://127.0.0.1:8080/api/models/unload >/dev/null; echo unloaded
for i in $(seq 1 20); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$u" -lt 500 ] && break; sleep 2; done
echo "VRAM=${u}MiB"
docker rm -f offload-moe offload-dense 2>/dev/null || true
wait200() { # $1=port $2=nama
  for i in $(seq 1 72); do
    code=$(curl -s -m 5 -o /dev/null -w "%{http_code}" http://127.0.0.1:$1/health 2>/dev/null)
    [ "$code" = "200" ] && echo "$2 READY (HTTP200) after $((i*5))s" && return 0
    st=$(docker inspect offload-$2 --format "{{.State.Status}}" 2>/dev/null)
    [ "$st" != "running" ] && echo "$2 EXITED state=$st" && return 1
    sleep 5
  done
  echo "$2 TIMEOUT"; return 1
}
echo "== start MoE cpu-moe parallel2 ctx16384 =="
docker run -d --name offload-moe --gpus all -p 127.0.0.1:18111:8080 -v /root/models:/models:ro \
  --entrypoint llama-server $IMG \
  -m /models/Qwen3.6-35B-A3B-MTP-GGUF.gguf --host 0.0.0.0 --port 8080 \
  -ngl 99 --cpu-moe --moe-cache-mib 1200 --moe-cache-cpu-share 0.2 \
  -c 16384 --parallel 2 -fa on -ctk q8_0 -ctv q8_0 -t 4 --threads-batch 4 -b 256 -ub 128 --jinja --no-warmup
wait200 18111 moe || docker logs offload-moe 2>&1 | tail -n 15
echo "== start Dense full GPU =="
docker run -d --name offload-dense --gpus all -p 127.0.0.1:18112:8080 -v /root/models:/models:ro \
  --entrypoint llama-server $IMG \
  -m /models/Qwen2.5-Coder-1.5B-Instruct-GGUF.gguf --host 0.0.0.0 --port 8080 \
  -ngl 99 -c 4096 --parallel 2 -fa on -ctk q8_0 -ctv q8_0 -t 2 --threads-batch 2 -b 256 -ub 128 --jinja --no-warmup
wait200 18112 dense || docker logs offload-dense 2>&1 | tail -n 15
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
python3 /tmp/offload_test.py
echo "== cleanup =="
docker rm -f offload-moe offload-dense
nvidia-smi --query-gpu=memory.used --format=csv,noheader
echo OFFLOAD3_DONE
'
pct exec 102 -- python3 /tmp/restore_default.py
