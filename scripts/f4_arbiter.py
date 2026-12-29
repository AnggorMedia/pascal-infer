#!/usr/bin/env python3
import json, subprocess, time, urllib.request, urllib.error
out = subprocess.check_output(["docker", "inspect", "litellm", "--format",
    "{{range .Config.Env}}{{println .}}{{end}}"], text=True)
MK = [l.split("=", 1)[1] for l in out.splitlines() if l.startswith("LITELLM_MASTER_KEY=")][0]
PROMPT = "Write a short paragraph about mountains."

def chat(model, max_tokens=50):
    body = {"model": model, "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": max_tokens, "temperature": 0.0}
    r = urllib.request.Request("http://127.0.0.1:4000/v1/chat/completions",
        data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {MK}"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(r, timeout=900) as resp:
            json.load(resp)
            return resp.status, round(time.time() - t0, 2)
    except urllib.error.HTTPError as e:
        e.read()
        return e.code, round(time.time() - t0, 2)

def loaded():
    with urllib.request.urlopen("http://127.0.0.1:8080/v1/models", timeout=30) as r:
        d = json.load(r)
    return [m["id"] for m in d["data"] if m.get("status", {}).get("value") != "unloaded"]

def vram():
    o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
                                 "--format=csv,noheader,nounits"], text=True)
    return int(o.strip())

def unload_all():
    r = urllib.request.Request("http://127.0.0.1:8080/api/models/unload",
                               method="POST", data=b"{}",
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=120) as resp:
        resp.read()

print("setup: load Q35-4B + LFM3 (coexist pair)")
unload_all(); time.sleep(2)
for m in ("Qwen3.5-4B", "LFM3"):
    print(" load", m, chat(m), "loaded=", loaded(), "VRAM=", vram(), flush=True)
print("T1: request V4-Pro (grup swap:true) saat keduanya residen")
print(" ->", chat("DeepSeek-V4-Pro-Qwen3.5"), "loaded=", loaded(), "VRAM=", vram(), flush=True)
print("T2: request Qwen3.5-4B (coexist) saat V4-Pro residen")
print(" ->", chat("Qwen3.5-4B"), "loaded=", loaded(), "VRAM=", vram(), flush=True)
print("T3: request LFM3 lagi (pasangan coexist)")
print(" ->", chat("LFM3"), "loaded=", loaded(), "VRAM=", vram(), flush=True)
