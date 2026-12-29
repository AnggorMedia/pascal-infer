#!/usr/bin/env python3
"""F3 spike: verifikasi max_parallel_requests LiteLLM + session_id direct swap.
Key master & key uji hanya di memori proses, tidak dicetak."""
import json, subprocess, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

def master_key():
    out = subprocess.check_output(["docker", "inspect", "litellm", "--format",
        "{{range .Config.Env}}{{println .}}{{end}}"], text=True)
    return [l.split("=", 1)[1] for l in out.splitlines()
            if l.startswith("LITELLM_MASTER_KEY=")][0]

MK = master_key()
PROMPT = "Write a detailed explanation of photosynthesis in about 180 words."

def call(url, key, body, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            json.load(r)
            return r.status, round(time.time() - t0, 2), ""
    except urllib.error.HTTPError as e:
        return e.code, round(time.time() - t0, 2), e.read()[:220].decode(errors="replace")
    except Exception as e:
        return 0, round(time.time() - t0, 2), f"{type(e).__name__}: {e}"[:220]

def chat_body(model):
    return {"model": model, "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": 200, "temperature": 0.0}

# 1) generate temp key with parallel cap 1
req = urllib.request.Request("http://127.0.0.1:4000/key/generate",
    data=json.dumps({"key_alias": "f3-spike-temp", "max_parallel_requests": 1,
                     "models": ["Qwen3.5-4B"]}).encode(), method="POST",
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {MK}"})
with urllib.request.urlopen(req, timeout=60) as r:
    gen = json.load(r)
temp_key = gen["key"]
print(f"temp key created, token_id_tail=...{str(gen.get('token_id',''))[-6:]}")

try:
    # warmup (loads model)
    code, wall, err = call("http://127.0.0.1:4000/v1/chat/completions", temp_key, chat_body("Qwen3.5-4B"))
    print(f"warmup: HTTP {code} {wall}s {err[:120]}")
    # 3 concurrent with parallel cap 1
    with ThreadPoolExecutor(max_workers=3) as ex:
        results = list(ex.map(lambda _: call("http://127.0.0.1:4000/v1/chat/completions",
                                             temp_key, chat_body("Qwen3.5-4B")), range(3)))
    for i, (c, w, e) in enumerate(results):
        print(f"conc[{i}]: HTTP {c} {w}s {e[:160]}")
finally:
    req = urllib.request.Request("http://127.0.0.1:4000/key/delete",
        data=json.dumps({"keys": [temp_key]}).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {MK}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        print("temp key deleted:", r.status)

# 2) session_id direct to llama-swap (bypass LiteLLM drop_params)
body = chat_body("Qwen3.5-4B")
body["session_id"] = "f3-spike-session-1"
body["user"] = "f3-spike-user"
code, wall, err = call("http://127.0.0.1:8080/v1/chat/completions", "sk-local", body)
print(f"direct swap +session_id+user: HTTP {code} {wall}s {err[:200]}")
