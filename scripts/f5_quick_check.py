import json, urllib.request, urllib.error

def key():
    for line in open("/opt/ai-stack/pascal-infer/ops/pascal-inferd.env"):
        if line.startswith("PASCAL_INFERD_API_KEY="):
            return line.split("=", 1)[1].strip()

for label, prompt in [
    ("P1", "What is 17 multiplied by 24? Answer with just the number."),
    ("P4-code", "Write a Python function using iteration to compute the nth Fibonacci number. Return only code."),
]:
    body = {"model": "Qwen3.6-35B-A3B", "stream": False,
            "messages": [{"role": "user", "content": prompt}]}
    r = urllib.request.Request("http://172.19.0.1:18100/v1/chat/completions",
        data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key()}"})
    try:
        with urllib.request.urlopen(r, timeout=900) as resp:
            d = json.load(resp)
            ch = (d.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            print(f"{label}: HTTP {resp.status} finish={ch.get('finish_reason')} "
                  f"has_reasoning_key={'reasoning_content' in msg} "
                  f"reasoning_len={len(msg.get('reasoning_content') or '')} "
                  f"ctok={(d.get('usage') or {}).get('completion_tokens')}")
            print(f"  content: {repr((msg.get('content') or '')[:160])}")
    except urllib.error.HTTPError as e:
        print(f"{label}: HTTP {e.code} {e.read()[:200]!r}")
