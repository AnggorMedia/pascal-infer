#!/usr/bin/env python3
"""Uji koeksistensi offload: MoE (cpu-moe) + Dense (full GPU) paralel."""
import json, subprocess, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

MOE_URL = "http://127.0.0.1:18111/v1/chat/completions"
DENSE_URL = "http://127.0.0.1:18112/v1/chat/completions"
PROMPT = "Write a detailed explanation of photosynthesis in about 180 words."

def vram():
    o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
                                 "--format=csv,noheader,nounits"], text=True)
    return int(o.strip())

def ram_used():
    o = subprocess.check_output(["free", "-m"], text=True)
    for line in o.splitlines():
        if line.startswith("Mem:"):
            f = line.split()
            return f"used={f[2]}MiB avail={f[6]}MiB"
    return "?"

def chat(url, model, max_tokens=200):
    body = {"model": model, "stream": False, "temperature": 0.0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": PROMPT}]}
    r = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(r, timeout=1200) as resp:
            d = json.load(resp)
            u = d.get("usage") or {}
            wall = round(time.time() - t0, 2)
            return {"http": resp.status, "wall": wall, "ctok": u.get("completion_tokens"),
                    "tok_s": round((u.get("completion_tokens") or 0) / wall, 1) if wall else 0,
                    "finish": (d.get("choices") or [{}])[0].get("finish_reason")}
    except urllib.error.HTTPError as e:
        return {"http": e.code, "wall": round(time.time() - t0, 2),
                "error": e.read()[:240].decode(errors="replace")}
    except Exception as e:
        return {"http": 0, "wall": round(time.time() - t0, 2), "error": str(e)[:200]}

print(f"start VRAM={vram()}MiB RAM {ram_used()}", flush=True)
print("single MoE :", chat(MOE_URL, "Qwen3.6-35B-A3B"), flush=True)
print("single Dense:", chat(DENSE_URL, "Qwen2.5-Coder-1.5B"), flush=True)
print(f"VRAM={vram()}MiB RAM {ram_used()}", flush=True)

jobs = [(MOE_URL, "Qwen3.6-35B-A3B"), (DENSE_URL, "Qwen2.5-Coder-1.5B")]
print("== concurrent 1 MoE + 1 Dense ==", flush=True)
t0 = time.time()
with ThreadPoolExecutor(max_workers=2) as ex:
    res = list(ex.map(lambda j: chat(j[0], j[1]), jobs))
print(f"makespan={round(time.time()-t0,2)}s")
for (u, m), r in zip(jobs, res):
    print(f"  {m}: {r}")
print(f"VRAM={vram()}MiB RAM {ram_used()}", flush=True)

print("== concurrent 2 MoE + 2 Dense ==", flush=True)
jobs2 = jobs * 2
t0 = time.time()
with ThreadPoolExecutor(max_workers=4) as ex:
    res = list(ex.map(lambda j: chat(j[0], j[1]), jobs2))
print(f"makespan={round(time.time()-t0,2)}s")
for (u, m), r in zip(jobs2, res):
    print(f"  {m}: {r}")
print(f"final VRAM={vram()}MiB RAM {ram_used()}")
