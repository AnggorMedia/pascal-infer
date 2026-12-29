#!/usr/bin/env python3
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

def chat(model, max_tokens=100):
    body = {"model": model, "stream": False, "temperature": 0.0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": PROMPT}]}
    r = urllib.request.Request(BASE + "/v1/chat/completions",
        data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(r, timeout=900) as resp:
            d = json.load(resp)
            u = d.get("usage") or {}
            wall = round(time.time() - t0, 2)
            return {"http": resp.status, "wall": wall,
                    "ctok": u.get("completion_tokens"),
                    "tok_s": round((u.get("completion_tokens") or 0) / wall, 1) if wall else 0}
    except urllib.error.HTTPError as e:
        return {"http": e.code, "wall": round(time.time() - t0, 2),
                "error": e.read()[:240].decode(errors="replace")}

code, d = get("/v1/models")
ids = [m.get("id") for m in d.get("data", [])]
print("models:", ids, "VRAM:", vram(), flush=True)
for mid in ids:
    print(f"single {mid}:", chat(mid), flush=True)
if len(ids) >= 2:
    jobs = [ids[0], ids[1], ids[0], ids[1]]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(lambda m: (m, chat(m)), jobs))
    print(f"concurrent diff-model makespan={round(time.time()-t0,2)}s VRAM={vram()}MiB")
    for m, r in res:
        print(f"  {m}: {r}")
    try:
        code, d2 = get("/v1/models")
        print("models after:", [m.get("id") for m in d2.get("data", [])])
    except Exception as e:
        print("models after err", e)
else:
    print("FAIL: server hanya memuat 1 model dari 2 flag --model")
