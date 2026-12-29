# Changelog

All notable changes to `pascal-infer` are documented here.
Versioning follows [Semantic Versioning](https://semver.org).

## [0.1.0] — 2026-12-29

First public release.

### Added

- OpenAI-compatible inference server (`pascal-inferd`) for NVIDIA Pascal
  `sm_61` GPUs (Quadro P4000 class, 8 GB), built on CUDA 12.4/12.9
  `__dp4a` INT8 kernels and wide-dequant + FP32 SGEMM prefill.
- Continuous-batching multi-session engine: paged Q8_0 KV cache, VMM
  Elastic Arena (2 MiB chunks, runtime probe with slab fallback),
  hard 7408 MiB VRAM fence, prefix cache, persistent `session_id`
  sessions across restarts.
- Mode A dense-sidecar co-residency and Mode B warm-hibernate swap;
  cross-engine VRAM arbiter (auto-unload of the incumbent engine on
  pascal model load + idle auto-unload).
- 18 GGUF architectures/models in production use, each validated
  against the incumbent stack (llama.cpp/Strata/Atomic):
  Qwen2.5-Coder-1.5B/7B, DeepSeek-R1-7B, Qwen3.5-4B, DeepSeek-V4-Pro,
  Ornith-1.5, Qwen3.6-35B-A3B, Qwen3-Coder-30B, Qwen4-35B-A3B,
  Qwen3-VL-4B/4B-Thinking/30B-A3B, Gemma-4-26B-A4B, gpt-oss-20b,
  LFM3-1.7B, LFM3-Omni-2B, LFM2.5-24B-A2B, Spark-X2.6-4B.
- Streaming-correct detokenization (UTF-8 holdback), repetition
  penalty (llama.cpp-parity default 1.1), per-model sampling defaults,
  reasoning/tool-call separation, think-persistence guard.

### Known limitations

- Qwen3.8-27B: IQ1S tensors not yet supported by the GPU kernels.
- Ternary-Bonsai-27B: TQ2_0 tensor type not yet known to the parser.
- Long-context prefill on several MoE models is slower than the
  incumbent (see `docs/BACKLOG-MOE-PREFILL-QWEN4-SPARSE.md`).
- Gemma-4 decode is ~3× slower than llama.cpp on the same card.
