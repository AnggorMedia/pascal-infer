#!/usr/bin/env python3
"""P5-XL: prompt ~6300 token (prefill melintasi 4096) ke pascal staging."""
import json, time, urllib.request, urllib.error

def key():
    for line in open("/opt/ai-stack/pascal-infer/ops/pascal-inferd.env"):
        if line.startswith("PASCAL_INFERD_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("no key")

FACTS = [
    "the blue archive box contains thirty-seven brass hinges",
    "the maintenance log for March is stored in a red binder",
    "the north warehouse door opens only with key number nine",
    "the quarterly inventory counted one hundred twelve crates",
    "the spare generator is fueled every second Tuesday",
    "the loading dock schedule is posted beside the freight elevator",
    "the copper wire spools are wrapped in green protective film",
    "the winter inspection found three cracked loading straps",
    "the fuel depot keeps diesel in tank number four",
    "the night shift stores its tools in cabinet eleven",
]
FILLER = ("The storage room contains boxes of assorted equipment stacked "
          "along the north wall near the loading dock doors. ")

msgs = [{"role": "system", "content": "You are a helpful assistant."}]
for i, fact in enumerate(FACTS, 1):
    msgs.append({"role": "user", "content": f"Please remember fact {i}: {fact}. " + FILLER * 30})
    msgs.append({"role": "assistant", "content": f"Noted fact {i}."})
msgs.append({"role": "user", "content": "Now write a detailed explanation of photosynthesis in about 300 words."})

for model in ("Qwen4-35B-A3B", "Qwen3.6-35B-A3B"):
    body = {"model": model, "stream": False, "messages": msgs}
    r = urllib.request.Request("http://172.19.0.1:18100/v1/chat/completions",
        data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key()}"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(r, timeout=2400) as resp:
            d = json.load(resp)
            ch = (d.get("choices") or [{}])[0]
            u = d.get("usage") or {}
            m = ch.get("message") or {}
            print(f"{model}: HTTP {resp.status} {time.time()-t0:.1f}s finish={ch.get('finish_reason')} "
                  f"ptok={u.get('prompt_tokens')} ctok={u.get('completion_tokens')} "
                  f"content_len={len(m.get('content') or '')} tail={repr(((m.get('content') or '')[-80:]))}", flush=True)
    except urllib.error.HTTPError as e:
        print(f"{model}: HTTP {e.code} {time.time()-t0:.1f}s err={e.read()[:240]!r}", flush=True)
    time.sleep(6)
print("XL_DONE")
