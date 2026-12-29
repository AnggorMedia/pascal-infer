#!/usr/bin/env python3
import json, subprocess, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
out = subprocess.check_output(["docker", "inspect", "open-webui", "--format",
    "{{range .Config.Env}}{{println .}}{{end}}"], text=True)
SVC = [l.split("=", 1)[1] for l in out.splitlines() if l.startswith("OPENAI_API_KEY=")][0]
PROMPT = "Write a detailed explanation of photosynthesis in about 180 words."

def chat(_):
    body = {"model": "Ornith-1.5", "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": 200, "temperature": 0.0}
    r = urllib.request.Request("http://127.0.0.1:4000/v1/chat/completions",
        data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {SVC}"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(r, timeout=900) as resp:
            json.load(resp)
            return resp.status, round(time.time() - t0, 2)
    except urllib.error.HTTPError as e:
        return e.code, round(time.time() - t0, 2)

with ThreadPoolExecutor(max_workers=8) as ex:
    results = list(ex.map(chat, range(8)))
codes = [c for c, w in results]
print(f"svc 8-concurrent (cap=6) on Ornith-1.5:")
for i, (c, w) in enumerate(results):
    print(f"  [{i}] HTTP {c} {w}s")
print(f"summary: 200={codes.count(200)} 429={codes.count(429)} other={8-codes.count(200)-codes.count(429)}")
