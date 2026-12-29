#!/usr/bin/env python3
"""F5 karakterisasi: prompt kanonik identik ke incumbent (via LiteLLM)
dan pascal (staging :18100). Retry 429 (anti-thrash pascal)."""
import json, re, subprocess, sys, time, urllib.request, urllib.error

ENGINE = sys.argv[1]
MODEL = sys.argv[2]

def pascal_key():
    for line in open("/opt/ai-stack/pascal-infer/ops/pascal-inferd.env"):
        if line.startswith("PASCAL_INFERD_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("no pascal key")

if ENGINE == "pascal":
    BASE, KEY = "http://172.19.0.1:18100/v1", pascal_key()
else:
    _out = subprocess.check_output(["docker", "inspect", "litellm", "--format",
        "{{range .Config.Env}}{{println .}}{{end}}"], text=True)
    KEY = [l.split("=", 1)[1] for l in _out.splitlines()
           if l.startswith("LITELLM_MASTER_KEY=")][0]
    BASE = "http://127.0.0.1:4000/v1"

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

def history_messages():
    msgs = [{"role": "system", "content": "You are a helpful assistant."}]
    for i, fact in enumerate(FACTS, 1):
        msgs.append({"role": "user",
                     "content": f"Please remember fact {i}: {fact}. " + FILLER * 18})
        msgs.append({"role": "assistant", "content": f"Noted fact {i}."})
    msgs.append({"role": "user",
                 "content": "Now write a detailed explanation of photosynthesis in about 300 words."})
    return msgs

P1 = "What is 17 multiplied by 24? Answer with just the number."
P2 = "Write a detailed explanation of photosynthesis in about 180 words."
P3 = ("A farmer has 17 baskets with 24 apples each. He sells 63 apples. "
      "How many apples remain? Show your work briefly, then give the final number.")
P4 = ("Write a Python function using iteration to compute the nth Fibonacci number. "
      "Return only code.")

CASES = [
    ("P1-fact", "A-nomax-notemp", [{"role": "user", "content": P1}], {}),
    ("P1-fact", "B-max512-t07", [{"role": "user", "content": P1}],
     {"max_tokens": 512, "temperature": 0.7, "top_p": 0.9}),
    ("P2-longform", "A-nomax-notemp", [{"role": "user", "content": P2}], {}),
    ("P2-longform", "B-max512-t07", [{"role": "user", "content": P2}],
     {"max_tokens": 512, "temperature": 0.7, "top_p": 0.9}),
    ("P3-math", "B-max512-t07", [{"role": "user", "content": P3}],
     {"max_tokens": 512, "temperature": 0.7, "top_p": 0.9}),
    ("P4-code", "A-nomax-notemp", [{"role": "user", "content": P4}], {}),
    ("P4-code", "B-max512-t07", [{"role": "user", "content": P4}],
     {"max_tokens": 512, "temperature": 0.7, "top_p": 0.9}),
    ("P5-longhist", "A-nomax-notemp", history_messages(), {}),
]

def analyze(content):
    words = re.findall(r"\w+", content.lower())
    rep = round(1 - len(set(words)) / len(words), 3) if len(words) >= 20 else None
    ends_clean = bool(re.search(r"[.!?\"'`)}\]]\s*$", content.strip()))
    return {
        "content_len_chars": len(content),
        "ends_clean": ends_clean,
        "has_think_tag": "<think>" in content,
        "repetition_ratio": rep,
        "preview": content[:240].replace("\n", "\\n"),
        "tail": content[-160:].replace("\n", "\\n") if content else "",
    }

def run_case(pid, variant, messages, extra):
    body = {"model": MODEL, "messages": messages, "stream": False}
    body.update(extra)
    r = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(body).encode(),
        method="POST", headers={"Content-Type": "application/json",
                                "Authorization": f"Bearer {KEY}"})
    t0 = time.time()
    for attempt in range(15):
        try:
            with urllib.request.urlopen(r, timeout=1200) as resp:
                d = json.load(resp)
                wall = round(time.time() - t0, 2)
                ch = (d.get("choices") or [{}])[0]
                msg = ch.get("message") or {}
                content = msg.get("content") or ""
                usage = d.get("usage") or {}
                rec = {"engine": ENGINE, "model": MODEL, "case": pid, "variant": variant,
                       "http": resp.status, "wall_s": wall,
                       "finish_reason": ch.get("finish_reason"),
                       "prompt_tokens": usage.get("prompt_tokens"),
                       "completion_tokens": usage.get("completion_tokens"),
                       "reasoning_content_present": bool(msg.get("reasoning_content")),
                       "reasoning_len": len(msg.get("reasoning_content") or "")}
                rec.update(analyze(content))
                rec["truncated_suspect"] = bool(
                    rec["finish_reason"] == "length" and not rec["ends_clean"])
                return rec
        except urllib.error.HTTPError as e:
            body_txt = e.read()[:300].decode(errors="replace")
            if e.code == 429 and attempt < 14:
                time.sleep(3)
                continue
            return {"engine": ENGINE, "model": MODEL, "case": pid, "variant": variant,
                    "http": e.code, "wall_s": round(time.time() - t0, 2),
                    "error": body_txt}
        except Exception as e:
            return {"engine": ENGINE, "model": MODEL, "case": pid, "variant": variant,
                    "http": 0, "wall_s": round(time.time() - t0, 2),
                    "error": f"{type(e).__name__}: {e}"[:300]}

results = []
for pid, variant, messages, extra in CASES:
    rec = run_case(pid, variant, messages, extra)
    results.append(rec)
    print(f"{ENGINE:9s} {MODEL:22s} {pid:12s} {variant:16s} HTTP {rec['http']} "
          f"{rec['wall_s']}s finish={rec.get('finish_reason')} "
          f"ptok={rec.get('prompt_tokens')} ctok={rec.get('completion_tokens')} "
          f"trunc={rec.get('truncated_suspect')} think={rec.get('has_think_tag')} "
          f"reasoning={rec.get('reasoning_content_present')} rep={rec.get('repetition_ratio')}",
          flush=True)
    if rec.get("error"):
        print(f"   error: {rec['error'][:200]}", flush=True)

path = "/opt/ai-stack/pascal-infer/bench/f5-0-characterization-2026-12-25.json"
try:
    prev = json.load(open(path))
except Exception:
    prev = {"runs": []}
prev["runs"] = [r for r in prev.get("runs", [])
                if not (r.get("engine") == ENGINE and r.get("model") == MODEL)]
prev["runs"].extend(results)
json.dump(prev, open(path, "w"), indent=1)
print(f"saved {path} (runs={len(prev['runs'])})", flush=True)
