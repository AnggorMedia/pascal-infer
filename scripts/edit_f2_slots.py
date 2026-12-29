#!/usr/bin/env python3
import sys
p = "/opt/ai-stack/llama-swap/config.yaml"
s = open(p).read()
mode = sys.argv[1]
if mode == "q35p4":
    old_macro = '  "llama-dense": >'
    new_macro = """  # Dense kecil 4 slot: ctx total 16384 -> 4096/slot (keputusan D3).
  "llama-dense-p4": >
    ${llama-core}
    --ctx-size 16384
    --parallel 4
    --n-gpu-layers 99

  "llama-dense": >"""
    assert s.count(old_macro) == 1, f"macro anchor count={s.count(old_macro)}"
    s = s.replace(old_macro, new_macro)
    old_cmd = "cmd: ${llama-dense-p2} --model /models/Qwen3.5-4B-GGUF.gguf"
    assert s.count(old_cmd) == 1, f"cmd count={s.count(old_cmd)}"
    s = s.replace(old_cmd, "cmd: ${llama-dense-p4} --model /models/Qwen3.5-4B-GGUF.gguf")
elif mode == "v4p2":
    old_cmd = "cmd: ${llama-dense} --model /models/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF.gguf"
    assert s.count(old_cmd) == 1, f"cmd count={s.count(old_cmd)}"
    s = s.replace(old_cmd, "cmd: ${llama-dense-p2} --model /models/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF.gguf")
elif mode == "ornithp2":
    old_cmd = "cmd: ${llama-dense} --model /models/Ornith-1.5-9B-uncensored-GGUF.gguf"
    assert s.count(old_cmd) == 1, f"cmd count={s.count(old_cmd)}"
    s = s.replace(old_cmd, "cmd: ${llama-dense-p2} --model /models/Ornith-1.5-9B-uncensored-GGUF.gguf")
elif mode == "coderp2":
    old_macro = '  "llama-moe-coder-16k": >'
    new_macro = """  # Coder p2 ctx/slot tetap 16K: ctx total 32768 dibagi 2 slot.
  "llama-moe-coder-16k-p2": >
    ${llama-core}
    --ctx-size 32768
    --parallel 2
    --n-gpu-layers 99
    --cpu-moe
    --moe-cache-mib 3000

  "llama-moe-coder-16k": >"""
    assert s.count(old_macro) == 1, f"macro anchor count={s.count(old_macro)}"
    s = s.replace(old_macro, new_macro)
    old_cmd = "cmd: ${llama-moe-coder-16k} --model /models/Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf"
    assert s.count(old_cmd) == 1, f"cmd count={s.count(old_cmd)}"
    s = s.replace(old_cmd, "cmd: ${llama-moe-coder-16k-p2} --model /models/Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
else:
    raise SystemExit(f"unknown mode {mode}")
open(p, "w").write(s)
print(f"edited ok: {mode}")
