#!/usr/bin/env python3
import json, time, urllib.request

def key():
    for line in open("/opt/ai-stack/pascal-infer/ops/pascal-inferd.env"):
        if line.startswith("PASCAL_INFERD_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("no key")

TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city",
    "parameters": {"type": "object",
                   "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                   "required": ["city"]}}}]

for model in ("Qwen3.6-35B-A3B", "Qwen2.5-Coder-1.5B"):
    time.sleep(5)
    body = {"model": model, "stream": True, "tools": TOOLS, "temperature": 0.0, "max_tokens": 512,
            "messages": [{"role": "user", "content": "What is the weather in Paris? You must use the get_weather tool."}]}
    r = urllib.request.Request("http://172.19.0.1:18100/v1/chat/completions",
        data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key()}"})
    content, reasoning, tool_calls, finish, done = "", "", [], None, False
    with urllib.request.urlopen(r, timeout=900) as resp:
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
            for tc in delta.get("tool_calls") or []:
                tool_calls.append(tc)
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    print(f"{model}: finish={finish} done={done} reasoning_len={len(reasoning)} "
          f"content_len={len(content)} content_head={content[:120]!r}")
    print(f"  tool_chunks={len(tool_calls)} tool_calls={json.dumps(tool_calls)[:320]}")
