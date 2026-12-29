#!/usr/bin/env python3
"""Uji live batch3: sampling default registry + tool_calls native + streaming tools."""
import json, time, urllib.request, urllib.error

def key():
    for line in open("/opt/ai-stack/pascal-infer/ops/pascal-inferd.env"):
        if line.startswith("PASCAL_INFERD_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("no key")

K = key()
URL = "http://172.19.0.1:18100/v1/chat/completions"

def post(body, timeout=1200):
    r = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {K}"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, round(time.time() - t0, 2), json.load(resp)
    except urllib.error.HTTPError as e:
        return e.code, round(time.time() - t0, 2), e.read()[:300].decode(errors="replace")

def msg_of(d):
    return ((d.get("choices") or [{}])[0].get("message") or {}) if isinstance(d, dict) else {}

print("== sampling default: 1.5B tanpa temperature x2 (harus berbeda = sampling aktif) ==")
contents = []
for i in range(2):
    code, wall, d = post({"model": "Qwen2.5-Coder-1.5B", "stream": False,
        "messages": [{"role": "user", "content": "Write a detailed explanation of photosynthesis in about 180 words."}],
        "max_tokens": 200})
    c = msg_of(d).get("content") or ""
    contents.append(c)
    print(f" run{i}: HTTP {code} {wall}s len={len(c)} head={c[:60]!r}", flush=True)
print(f" DIFFERENT={contents[0] != contents[1]}")

TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city",
    "parameters": {"type": "object",
                   "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                   "required": ["city"]}}}]

for model in ("Qwen3.6-35B-A3B", "Qwen2.5-Coder-1.5B"):
    time.sleep(4)
    code, wall, d = post({"model": model, "stream": False, "tools": TOOLS, "temperature": 0.0,
        "messages": [{"role": "user", "content": "What is the weather in Paris? You must use the get_weather tool."}],
        "max_tokens": 512})
    m = msg_of(d)
    print(f"== tools non-stream {model}: HTTP {code} {wall}s finish={(d.get('choices') or [{}])[0].get('finish_reason') if isinstance(d, dict) else d}", flush=True)
    print(f"   tool_calls={json.dumps(m.get('tool_calls'))[:300]}")
    print(f"   content={repr((m.get('content') or '')[:160])} reasoning_len={len(m.get('reasoning_content') or '')}")

print("== tools streaming (jalur legacy) Qwen3.6 ==")
time.sleep(4)
body = {"model": "Qwen3.6-35B-A3B", "stream": True, "tools": TOOLS, "temperature": 0.0,
        "messages": [{"role": "user", "content": "What is the weather in Paris? You must use the get_weather tool."}],
        "max_tokens": 512}
r = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST",
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {K}"})
content, reasoning, finish, done = "", "", None, False
with urllib.request.urlopen(r, timeout=1200) as resp:
    for raw in resp:
        line = raw.decode(errors="replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            done = True
            continue
        ch = (json.loads(payload).get("choices") or [{}])[0]
        delta = ch.get("delta") or {}
        content += delta.get("content") or ""
        reasoning += delta.get("reasoning_content") or ""
        if ch.get("finish_reason"):
            finish = ch["finish_reason"]
print(f" stream-tools: finish={finish} done={done} content_len={len(content)} reasoning_len={len(reasoning)}")
print(f"  content_head={content[:200]!r}")
