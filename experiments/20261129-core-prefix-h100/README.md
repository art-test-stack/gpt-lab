# Shared-prefix CORE on Hopper

This experiment keeps master as the stock reference and runs the actual evaluators from PR #61 and PR #62 as timing controls. It uses the pinned SmolLM2-360M BF16 checkpoint and tokenizer, a 2,048-token logical context, and 16 examples from each of the 22 CORE tasks.

The opt-in CUDA extension starts from the exact FlashAttention source used by PyTorch 2.11.0. It keeps the 128-by-128 query/key tiles, MMA, and online softmax schedule. Each virtual stock row uses the answer table to address the shared prompt and its private tail directly. The flat model input supplies logical RoPE positions. Complete prefix tiles run once. An answer whose first token shares a tile with the end of the prompt computes that boundary tile with stock alignment, while the first answer owns its prefix writes. The benchmark retains per-token FP32 cross-entropy losses and applies stock's separate per-answer mean.

The extension checks for sm90, PyTorch 2.11.0 with CUDA 12.8, and the matching development toolkit. The test model uses head dimension 64. The evaluator falls back to stock when cropped prefixes differ, the model is unsupported, or the stock split-KV heuristic selects a different accumulation schedule. When `--kernel` is set, a build or dispatch failure stops preflight. The finite-window fixture uses stock FlashAttention with an explicit window.

The two-span addressing follows the same idea as tiled KV-cache addressing in FA3. FA4's Hopper implementation also keeps masking and loads inside the attention tile. The reference runs unmodified master with default PyTorch SDPA dispatch. The report records the stock kernel family for #6 and includes forced FlashAttention diagnostics. [Pinned FlashAttention build](https://github.com/pytorch/pytorch/tree/v2.11.0/third_party/flash-attention) · [FA3 Hopper mainloop](https://github.com/Dao-AILab/flash-attention/blob/main/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp) · [FA4 kernel source](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/flash_fwd.py)

## Scoring through GPT-Lab

The FA2 and masked FA4 full-model candidates call `evaluate_core(..., shared_prefix_scorer=scorer)`.
After tokenization and context cropping, CORE packs eligible multiple-choice rows into one prompt followed by each answer. Logical positions restart at the end of the prompt for every answer. The scorer uses branch-isolated attention and returns one mean token NLL per choice. CORE selects the first minimum. Schema and language-modeling tasks, incompatible cropped rows, and declined layouts use the usual forward.

The experiment supplies the attention backend and SmolLM2 model adapter. The paged FA3 preflight uses frozen Q/K/V and retains separate query rows. Native GPT-Lab checkpoint support and H100 parity and timings for the integrated path remain open.

[CORE evaluator](../../src/gpt_lab/evaluate/core.py) · [Packing and token scoring](../../src/gpt_lab/evaluate/shared_prefix.py)

## Preflight on an attached H100

From this checkout, set `CORE_CACHE` to the directory containing `data/core/eval_bundle/core.yaml`. The pinned model and source dependencies are cached there. The build uses Ninja and CUDA 12.8. Set `CUDA_HOME` if the toolkit is outside the standard path.

```bash
git fetch origin refs/pull/62/head && \
PYTHONPATH=src uv run --locked --extra gpu --group dev \
  python experiments/20261129-core-prefix-h100/benchmark.py \
  --device cuda:0 --cache "${CORE_CACHE:?set the cache path}" \
  --output .tmp/codex/core-prefix-h100-preflight --kernel --preflight-only
```

`report.json` records #6's stock input and Q/K/V shapes, CUDA kernel symbols, fallback status, and bitwise parity at tight width and 1,024. It checks the shared prompt against every stock row and checks each valid branch. It also runs the unequal-answer fixture with padding, sibling, and sliding-window checks. `q6-frozen.pt` contains the BF16 layer-0 tensors and outputs.

## Native FA3 attention preflight

The FA3 prototype uses the same Hopper tile sizes and logical row widths as eager stock FA3. Complete prompt K/V tiles are shared, and each answer gets its own copy of the tile that straddles the prompt and answer. The preflight keeps stock query rows and exercises the K/V loader on frozen Q/K/V. It checks the actual CUDA symbols, bitwise attention parity at tight width and 1,024, sibling isolation, padding, and the 511-token sliding-window fixture.

Use the same H100 environment and CORE cache as above. The FA3 preflight builds against pinned Hopper and CUTLASS sources and writes its results to `report.json`.

```bash
git fetch origin refs/pull/62/head && \
PYTHONPATH=src uv run --locked --extra gpu --group dev \
  python experiments/20261129-core-prefix-h100/fa3_preflight.py \
  --device cuda:0 --cache "${CORE_CACHE:?set the cache path}" \
  --output .tmp/codex/core-fa3-preflight
```

This preflight leaves prompt-once execution through the full model for a later step. CUDA build and parity validation are pending.

## Masked FA4 comparison on the same H100

Use the same stock FA3 revision, BF16 checkpoint, tokenizer and CORE cache as above. Stage
a compatible `flash-attn-4` (`flash_attn.cute`) in the local benchmark environment before
provisioning. The FA4 arm forces FlexAttention's `FLASH` backend. It runs independently of the
paged FA3 extension build. Save each arm in a separate output directory.

```bash
PYTHONPATH=src .venv/bin/python experiments/20261129-core-prefix-h100/fa3_preflight.py \
  --arm masked-fa4 --device cuda:0 --cache "${CORE_CACHE:?set the cache path}" \
  --output .tmp/codex/core-masked-fa4 --core
```

The FA4 input contains one copy of the prompt and each answer once, with separate Q, K and V
and no delimiter. The block mask uses branch-local positions for both causality and the left
window. The two arms use identical layer-0 CommonsenseQA #6 inputs and the same seeded
unequal-answer fixture (511 prompt tokens, left window 128). Each FA4 report includes the
CUDA symbols, bit mismatches and maximum absolute attention error on valid tokens, sibling
and padding perturbations, and tight/padded shapes. Stock and candidate timings come from
unprofiled, warmed CUDA events. Preparation and the first FA4 call are timed separately.
The paged FA3 arm reports its warmed dispatch time, including its in-extension page-table
construction. Its Python page packing and FA4's input packing and mask creation are outside
the attention-only timings.

With `--core`, finite outputs and successful prompt, sibling and padding isolation checks
enable the 352-example SmolLM2 comparison. Numerical differences from FA3 are recorded and
give the comparison a failing parity status. The evaluator still measures their scoring impact. It audits
scored logits, token and option NLLs, winner flips, per-task scores, and the number of questions
actually dispatched to FA4. Warm full-evaluator timings include layout and mask construction.
Inspect `report.json` even on a failed parity check. Use the existing native-checkpoint replay
handoff for the separate 1.17B checkpoint. For that replay the caller must supply each layer's
actual window and the already-cropped identical prompt spans.

## Full comparison

After `preflight.passed` is true, run the same command without `--preflight-only` and use a separate output directory. Fetch `refs/pull/61/head` for the full comparison. The full run repeats preflight before it audits and times the evaluation.

The `correctness` section checks the actual slice of 22 tasks with 16 examples each, deterministic per-task and aggregate scores, and bitwise scored logits, token NLLs, option NLLs, and winners. The `performance` section reports speedup independently using warmed runs.

The one-token and multi-token timing breakdown uses a separate pass that synchronizes after each selected question and excludes task loading and aggregation. The all-task speedup uses complete evaluations.

The prototype stays opt-in. CUDA compilation, hardware parity, and timing are pending the first sm90 run.
