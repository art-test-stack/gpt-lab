# Shared-prefix CORE on Hopper

This experiment keeps master as the stock reference and runs the actual evaluators from PR #61 and PR #62 as timing controls. It uses the pinned SmolLM2-360M BF16 checkpoint and tokenizer, a 2,048-token logical context, and 16 examples from each of the 22 CORE tasks.

The opt-in CUDA extension starts from the exact FlashAttention source used by PyTorch 2.11.0. It keeps the 128-by-128 query/key tiles, MMA, and online softmax schedule. Each virtual stock row uses the answer table to address the shared prompt and its private tail directly. The flat model input supplies logical RoPE positions. Complete prefix tiles run once. An answer whose first token shares a tile with the end of the prompt computes that boundary tile with stock alignment, while the first answer owns its prefix writes. The benchmark retains per-token FP32 cross-entropy losses and applies stock's separate per-answer mean.

The extension checks for sm90, PyTorch 2.11.0 with CUDA 12.8, and the matching development toolkit. The test model uses head dimension 64. The evaluator falls back to stock when cropped prefixes differ, the model or build is unsupported, or the stock split-KV heuristic selects a different accumulation schedule. The finite-window fixture uses the same stock FlashAttention forward with an explicit window.

The two-span addressing follows the same idea as tiled KV-cache addressing in FA3. FA4's Hopper implementation also keeps masking and loads inside the attention tile. This experiment uses the stock arithmetic and dispatch shape as its parity reference. [Pinned FlashAttention build](https://github.com/pytorch/pytorch/tree/v2.11.0/third_party/flash-attention) · [FA3 Hopper mainloop](https://github.com/Dao-AILab/flash-attention/blob/main/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp) · [FA4 kernel source](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/flash_fwd.py)

## Run on an attached H100

From this checkout, set `CORE_CACHE` to the directory containing `data/core/eval_bundle/core.yaml`. The pinned model and source dependencies are cached there. The build uses Ninja and CUDA 12.8. Set `CUDA_HOME` if the toolkit is outside the standard path.

```bash
git fetch origin refs/pull/61/head refs/pull/62/head && \
PYTHONPATH=src uv run --locked --extra gpu --group dev \
  python experiments/20261129-core-prefix-h100/benchmark.py \
  --device cuda:0 --cache "${CORE_CACHE:?set the cache path}" \
  --output .tmp/codex/core-prefix-h100-results --kernel
```

`report.json` records the device and software versions, actual CUDA operators and symbols, fixture bit differences and their first traced stage, stock repeat checks for multiple-choice options, kernel timings, end-to-end timings, routing counts, and the acceptance result. `q6-frozen.pt` contains the captured BF16 layer-0 Q/K/V and outputs for inspection. The same command reruns the stock reference on the attached device.

The one-token and multi-token timing breakdown uses a separate pass that synchronizes after each selected question and excludes task loading and aggregation. The all-task speedup uses complete evaluations.

The prototype stays opt-in. CUDA compilation, hardware parity, and timing are pending the first sm90 run.
