#!/usr/bin/env python3
"""F4 probe: (A) thrash baseline bergantian 2 model segrup; (B) ko-residensi lintas grup.
Key master hanya di memori, tidak dicetak."""
import json, subprocess, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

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

print("== A) thrash baseline: bergantian Qwen3.5-4B <-> LFM3 (segrup active-dense) ==")
unload_all(); time.sleep(2)
seq = ["Qwen3.5-4B", "LFM3"] * 3
for i, m in enumerate(seq):
    code, wall = chat(m)
    print(f"  [{i}] {m}: HTTP {code} {wall}s loaded={loaded()} VRAM={vram()}MiB", flush=True)

print("== B) ko-residensi lintas grup: LFM3 (active-dense) + DeepSeek-R1-7B (dense-9b-27b) ==")
# LFM3 is loaded from phase A end
code, wall = chat("DeepSeek-R1-7B")
print(f"  request R1-7B: HTTP {code} {wall}s loaded={loaded()} VRAM={vram()}MiB", flush=True)
jobs = ["LFM3", "DeepSeek-R1-7B", "LFM3", "DeepSeek-R1-7B"]
with ThreadPoolExecutor(max_workers=4) as ex:
    results = list(ex.map(lambda m: (m, chat(m)), jobs))
for m, (c, w) in zip(jobs, results):
    print(f"  concurrent {m}: HTTP {c} {w}s", flush=True)
print(f"  loaded={loaded()} VRAM={vram()}MiB")
