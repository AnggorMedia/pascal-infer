#!/usr/bin/env python3
"""Benchmark head-to-head pascal vs mullama: model sama, metrik sama."""
import json, subprocess, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

BASE = sys.argv[1]          # http://127.0.0.1:18100 (pascal) / :18101 (mullama)
MODEL = sys.argv[2]
KEY = sys.argv[3] if len(sys.argv) > 3 else ""
PROMPT = "Write a detailed explanation of photosynthesis in about 180 words."

def vram():
    o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
                                 "--format=csv,noheader,nounits"], text=True)
    return int(o.strip())

def chat(prompt, max_tokens, temperature=0.0):
    body = {"model": MODEL, "stream": False, "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}]}
    r = urllib.request.Request(BASE + "/v1/chat/completions",
        data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(r, timeout=900) as resp:
            d = json.load(resp)
            ch = (d.get("choices") or [{}])[0]
            u = d.get("usage") or {}
            wall = time.time() - t0
            ctok = u.get("completion_tokens") or 0
            return {"http": resp.status, "wall": round(wall, 2), "ctok": ctok,
                    "tps_wall": round(ctok / wall, 1) if wall else 0,
                    "finish": ch.get("finish_reason"),
                    "text_head": (ch.get("message", {}).get("content") or "")[:80]}
    except urllib.error.HTTPError as e:
        return {"http": e.code, "error": e.read()[:160].decode(errors="replace")}

print(f"--- {BASE} model={MODEL} VRAM0={vram()}MiB")
# 1) single
r1 = chat(PROMPT, 200)
print("single:", json.dumps(r1))
# 2) 4 konkurren (semua model sama)
t0 = time.time()
with ThreadPoolExecutor(max_workers=4) as ex:
    res = list(ex.map(lambda i: chat(PROMPT, 200), range(4)))
mk = time.time() - t0
tot = sum(r.get("ctok", 0) for r in res)
ok = sum(1 for r in res if r.get("http") == 200)
per = [r.get("tps_wall") for r in res]
print(f"concurrent4: makespan={mk:.2f}s aggregate={tot/mk:.1f} t/s per_user={per} ok={ok}/4 VRAM={vram()}MiB")
for i, r in enumerate(res):
    print(f"  r{i}: {json.dumps(r)}")
