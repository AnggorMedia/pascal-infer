#!/usr/bin/env python3
"""Uji mullama server: single, 4-konkurensi semodel, lalu model kedua bersamaan."""
import json, subprocess, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

BASE = "http://127.0.0.1:18101"
PROMPT = "Write a detailed explanation of photosynthesis in about 180 words."

def vram():
    o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
                                 "--format=csv,noheader,nounits"], text=True)
    return int(o.strip())

def get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return r.status, json.load(r)

def chat(model, prompt=PROMPT, max_tokens=200, temperature=0.0):
    body = {"model": model, "stream": False, "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}]}
    r = urllib.request.Request(BASE + "/v1/chat/completions",
        data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(r, timeout=900) as resp:
            d = json.load(resp)
            ch = (d.get("choices") or [{}])[0]
            u = d.get("usage") or {}
            wall = round(time.time() - t0, 2)
            return {"http": resp.status, "wall": wall, "finish": ch.get("finish_reason"),
                    "ctok": u.get("completion_tokens"),
                    "tok_s": round((u.get("completion_tokens") or 0) / wall, 1) if wall else 0,
                    "timings": d.get("timings")}
    except urllib.error.HTTPError as e:
        return {"http": e.code, "wall": round(time.time() - t0, 2),
                "error": e.read()[:300].decode(errors="replace")}
    except Exception as e:
        return {"http": 0, "wall": round(time.time() - t0, 2), "error": str(e)[:200]}

print("== /v1/models ==")
try:
    code, d = get("/v1/models")
    ids = [m.get("id") for m in d.get("data", [])]
    print("HTTP", code, "models:", ids)
except Exception as e:
    ids = []
    print("ERR", e)

model1 = ids[0] if ids else "/root/models/Qwen2.5-Coder-1.5B-Instruct-GGUF.gguf"
print(f"== single request model={model1} VRAM={vram()}MiB ==")
print(chat(model1))
print(f"VRAM after: {vram()}MiB", flush=True)

print("== 4 concurrent same model ==")
t0 = time.time()
with ThreadPoolExecutor(max_workers=4) as ex:
    res = list(ex.map(lambda _: chat(model1), range(4)))
makespan = round(time.time() - t0, 2)
tot_tok = sum(r.get("ctok") or 0 for r in res)
print(f"makespan={makespan}s agg_tok={tot_tok} agg_tok_s={round(tot_tok/makespan,1) if makespan else 0}")
for r in res:
    print(" ", r)
print(f"VRAM after conc: {vram()}MiB", flush=True)

MODEL2 = "/root/models/DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf"
print(f"== second model R1 via path model={MODEL2} ==")
print(chat(MODEL2, max_tokens=100))
print(f"VRAM after R1 load attempt: {vram()}MiB", flush=True)
try:
    code, d = get("/v1/models")
    print("models now:", [m.get("id") for m in d.get("data", [])])
except Exception as e:
    print("models err", e)
print("== concurrent BEDA model (2x 1.5B + 2x R1) ==")
jobs = [model1, MODEL2, model1, MODEL2]
t0 = time.time()
with ThreadPoolExecutor(max_workers=4) as ex:
    res = list(ex.map(lambda m: (m, chat(m, max_tokens=100)), jobs))
makespan = round(time.time() - t0, 2)
print(f"makespan={makespan}s")
for m, r in res:
    print(f"  {m.split('/')[-1][:30]}: {r}")
print(f"VRAM final: {vram()}MiB")
