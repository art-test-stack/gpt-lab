# Shared-prompt scoring for one-token CORE choices

Run from a git checkout containing stock master commit `ff96e2c`. The experiment loads the evaluator from that commit for the reference arm. Both arms use SmolLM2-360M revision `f8027fd0`, its tokenizer, BF16, PyTorch SDPA and a context limit of 2,048. Use a separate environment for this Hugging Face benchmark so Transformers can load the pinned model without the optional `kernels` package.

On a single A100, run

```bash
UV_PROJECT_ENVIRONMENT=.tmp/core-hf-venv uv sync --locked --extra gpu --group dev --no-install-package kernels
.tmp/core-hf-venv/bin/python experiments/20261129-core-prefix-only/benchmark.py \
  --prefix-only --output .tmp/core-prefix-only-a100.json
```

For the shorter CPU check, select `--extra cpu` at environment setup and add `--device cpu --fixture-only` to the command. Both commands need the CORE bundle and the pinned Hugging Face model, or network access to download them.

The fixture compares every option NLL for CommonsenseQA indices 1, 13, 5, 6, 7, 8, 3 and 4 in that order, including a second run with a two-token choice in question 6. It checks tight and 1,024-wide right padding. The JSON records option NLLs, winners (zero-based), route and the signed B-minus-D NLL margin for question 6. Add `--trace` to locate the first differing forward stage for the first mismatching original question at each width and for one representative mismatch in the full slice. A fallback mismatch saves its diagnostics and stops the run.

The full run audits every multiple-choice option in the seeded 16-example-per-task slice and saves mismatch and answer-flip counts. Schema and language-modeling tasks use stock scoring. End-to-end wall times cover all 352 examples across 22 tasks, from task loading to host-visible scores. After one warm-up per arm the benchmark alternates the execution order, saves three samples per arm and reports questions/s and median paired speedup. Omitting `--prefix-only` measures stock alone.
