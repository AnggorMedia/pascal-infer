#!/usr/bin/env python3
"""Uji streaming reasoning split: delta reasoning_content terpisah,
content bersih tanpa <think>, chunk final finish_reason + [DONE]."""
import json, urllib.request

def pascal_key():
    for line in open("/opt/ai-stack/pascal-infer/ops/pascal-inferd.env"):
        if line.startswith("PASCAL_INFERD_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("no key")

for model, prompt in [
    ("Qwen3.6-35B-A3B", "What is 17 multiplied by 24? Answer with just the number."),
    ("Qwen2.5-Coder-1.5B", "Write a Python function using iteration to compute the nth Fibonacci number. Return only code."),
]:
    body = {"model": model, "stream": True,
            "messages": [{"role": "user", "content": prompt}]}
    r = urllib.request.Request("http://172.19.0.1:18100/v1/chat/completions",
        data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {pascal_key()}"})
    reasoning, content, finish, done = "", "", None, False
    with urllib.request.urlopen(r, timeout=1200) as resp:
        for raw in resp:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                done = True
                continue
            d = json.loads(payload)
            ch = (d.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            reasoning += delta.get("reasoning_content") or ""
            content += delta.get("content") or ""
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    print(f"{model}: finish={finish} done={done} reasoning_len={len(reasoning)} "
          f"content_len={len(content)} content_has_think={'<think>' in content}")
    print(f"  content_preview: {content[:160]!r}")
