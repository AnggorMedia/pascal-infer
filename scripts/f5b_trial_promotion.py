#!/usr/bin/env python3
"""Trial promosi F5b 1.5B: verifikasi via LiteLLM + uji tabrakan lintas-engine."""
import json, subprocess, time, urllib.request, urllib.error

def env_of(container, name):
    out = subprocess.check_output(["docker", "inspect", container, "--format",
        "{{range .Config.Env}}{{println .}}{{end}}"], text=True)
    return [l.split("=", 1)[1] for l in out.splitlines() if l.startswith(name + "=")][0]

def pascal_key():
    for line in open("/opt/ai-stack/pascal-infer/ops/pascal-inferd.env"):
        if line.startswith("PASCAL_INFERD_API_KEY="):
            return line.split("=", 1)[1].strip()

MK = env_of("litellm", "LITELLM_MASTER_KEY")

def vram():
    o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
                                 "--format=csv,noheader,nounits"], text=True)
    return int(o.strip())

def chat(model, prompt, max_tokens=200, stream=False):
    body = {"model": model, "stream": stream, "temperature": 0.0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}]}
    r = urllib.request.Request("http://127.0.0.1:4000/v1/chat/completions",
        data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {MK}"})
    t0 = time.time()
    try:
        if stream:
            content, finish, done = "", None, False
            with urllib.request.urlopen(r, timeout=900) as resp:
                for raw in resp:
                    line = raw.decode(errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        done = True
                        continue
                    ch = (json.loads(payload).get("choices") or [{}])[0]
                    content += (ch.get("delta") or {}).get("content") or ""
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
            return {"http": 200, "wall": round(time.time() - t0, 1), "finish": finish,
                    "done": done, "content_head": content[:100]}
        with urllib.request.urlopen(r, timeout=900) as resp:
            d = json.load(resp)
            ch = (d.get("choices") or [{}])[0]
            m = ch.get("message") or {}
            return {"http": resp.status, "wall": round(time.time() - t0, 1),
                    "finish": ch.get("finish_reason"),
                    "content_head": (m.get("content") or "")[:100],
                    "reasoning_len": len(m.get("reasoning_content") or "")}
    except urllib.error.HTTPError as e:
        return {"http": e.code, "wall": round(time.time() - t0, 1),
                "error": e.read()[:300].decode(errors="replace")}

print("== 1) 1.5B via LiteLLM (route pascal) non-stream ==")
print(chat("Qwen2.5-Coder-1.5B",
           "Write a Python function using iteration to compute the nth Fibonacci number. Return only code."))
print(f"VRAM after 1.5B load: {vram()} MiB", flush=True)
time.sleep(5)
print("== 2) 1.5B streaming ==")
print(chat("Qwen2.5-Coder-1.5B", "What is 17 multiplied by 24? Answer with just the number.",
           max_tokens=64, stream=True))
print("== 3) CROSS-ENGINE: Qwen3.6 via LiteLLM (route llama-swap) saat 1.5B pascal residen ==")
print(chat("Qwen3.6-35B-A3B", "Reply with exactly: ready", max_tokens=50))
print(f"VRAM now: {vram()} MiB", flush=True)
print("== 4) arbiter manual: POST pascal /admin/unload 1.5B, lalu ulang Qwen3.6 ==")
body = json.dumps({"model": "Qwen2.5-Coder-1.5B"}).encode()
r = urllib.request.Request("http://172.19.0.1:18100/admin/unload", data=body, method="POST",
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {pascal_key()}"})
try:
    with urllib.request.urlopen(r, timeout=300) as resp:
        print("unload resp:", resp.status, resp.read()[:200])
except urllib.error.HTTPError as e:
    print("unload HTTP", e.code, e.read()[:200])
for _ in range(15):
    time.sleep(2)
    if vram() < 1000:
        break
print(f"VRAM after pascal unload: {vram()} MiB", flush=True)
time.sleep(5)
print(chat("Qwen3.6-35B-A3B", "Reply with exactly: ready", max_tokens=50))
print(f"VRAM final: {vram()} MiB")
