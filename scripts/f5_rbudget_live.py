#!/usr/bin/env python3
import json, time, urllib.request, urllib.error

def key():
    for line in open("/opt/ai-stack/pascal-infer/ops/pascal-inferd.env"):
        if line.startswith("PASCAL_INFERD_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("no key")

PROMPT = "Prove that there are infinitely many prime numbers. Give a detailed proof, step by step."
for model in ("DeepSeek-R1-7B", "Qwen3.6-35B-A3B"):
    body = {"model": model, "stream": False, "max_tokens": 1024,
            "messages": [{"role": "user", "content": PROMPT}]}
    r = urllib.request.Request("http://172.19.0.1:18100/v1/chat/completions",
        data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key()}"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(r, timeout=1200) as resp:
            d = json.load(resp)
            ch = (d.get("choices") or [{}])[0]
            m = ch.get("message") or {}
            reasoning = m.get("reasoning_content") or ""
            content = m.get("content") or ""
            print(f"{model}: HTTP {resp.status} {time.time()-t0:.1f}s finish={ch.get('finish_reason')} "
                  f"ctok={(d.get('usage') or {}).get('completion_tokens')} "
                  f"reasoning_chars={len(reasoning)} (~{len(reasoning)//4} tok est) content_len={len(content)}")
            print(f"  content_head={content[:140]!r}")
    except urllib.error.HTTPError as e:
        print(f"{model}: HTTP {e.code} {e.read()[:240]!r}")
    time.sleep(5)
