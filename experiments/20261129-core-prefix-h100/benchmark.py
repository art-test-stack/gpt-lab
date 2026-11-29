"""Run the same CORE slice and bitwise gate on an attached CUDA device."""
import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import partial
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
import tarfile
from time import perf_counter
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from backend import CUTLASS, FA2, build
from scorer import Model, Tokenizer, fallback_reason, layout, score, stock_score


MASTER = "ff96e2cd4db79ffc61cadaca5af5ca9d2fdddb06"
PACKED = "276084c6a0ad010e7a3bce00fb5f9c3fecfd1116"
PREFIX = "69f2d1d9a8e759a2f7faf4975fde15eaca5ef434"
MODEL = "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"
EIGHT = (1, 13, 5, 6, 7, 8, 3, 4)
EXP61 = "experiments/20261124-core-shared-prefix"


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def archive(repo, cache, revision, *paths):
    directory = cache / revision
    if not directory.is_dir():
        data = subprocess.check_output(["git", "archive", revision, *paths], cwd=repo)
        directory.mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
            tar.extractall(directory, filter="data")
    return directory


def core_module(name, root):
    spec = importlib.util.spec_from_file_location(name, root / "src/gpt_lab/evaluate/core.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def pr61_import(root, core):
    import gpt_lab.evaluate as evaluation

    key = "gpt_lab.evaluate.core"
    old = sys.modules.get(key)
    with patch.object(evaluation, "core", core, create=True):
        sys.modules[key] = core
        sys.path.insert(0, str(root / EXP61))
        try:
            yield importlib.import_module("core_timing")
        finally:
            sys.path.pop(0)
            if old is None:
                sys.modules.pop(key)
            else:
                sys.modules[key] = old


def bitwise(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    return (a.reshape(-1).contiguous().view(torch.uint8).reshape(-1, a.element_size()) !=
            b.reshape(-1).contiguous().view(torch.uint8).reshape(-1, b.element_size())).any(dim=1)


def differences(reference, candidate):
    return {
        "scored_logits": sum(int(bitwise(a, b).sum()) for a, b in zip(reference[0], candidate[0])),
        "token_nlls": sum(int(bitwise(a, b).sum()) for a, b in zip(reference[1], candidate[1])),
        "answer_nlls": int(bitwise(reference[2], candidate[2]).sum()),
        "winner_flip": reference[3].item() != candidate[3].item(),
        "stock_means": reference[2].tolist(), "candidate_means": candidate[2].tolist(),
        "stock_winner": reference[3].item(), "candidate_winner": candidate[3].item(),
    }


def kernels(run, device):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        run()
        torch.cuda.synchronize(device)
    operators = sorted({event.key for event in prof.key_averages() if "scaled_dot_product" in event.key})
    symbols = sorted({event.name for event in prof.events() if "flash" in event.name.lower()})
    return {"operators": operators, "symbols": symbols}


def load_fixture(core, tokenizer, cache):
    import yaml

    bundle = cache / "data/core/eval_bundle"
    tasks = yaml.safe_load((bundle / "core.yaml").read_text())["icl_tasks"]
    task = next(row for row in tasks if row["label"] == "commonsense_qa")
    data = [json.loads(line) for line in (bundle / "eval_data" / task["dataset_uri"]).read_text().splitlines()]
    random.Random(1337).shuffle(data)
    meta = {"task_type": "multiple_choice", "dataset_uri": task["dataset_uri"],
            "num_fewshot": task["num_fewshot"][0], "continuation_delimiter": task.get("continuation_delimiter", " ")}
    prepared = {str(i): core.prepare_example(i, tokenizer, data[:16], meta, 2048) for i in EIGHT}
    rows, starts, ends = prepared["6"]
    expanded = [row.copy() for row in rows]
    expanded[1].append(rows[3][-1])
    expanded[2].extend([rows[0][-1], rows[1][-1]])
    prepared["6-unequal"] = expanded, starts, [len(row) for row in expanded]
    return prepared


def frozen(stock, model, kernel, prepared, plan, pad, device, width, window=-1, save=None):
    original = F.scaled_dot_product_attention
    captured = []

    def capture(q, k, v, *args, **kwargs):
        if not captured:
            captured.extend(t.detach() for t in (q, k, v))
        return original(q, k, v, *args, **kwargs)

    with patch.object(F, "scaled_dot_product_attention", capture):
        stock_score(prepared, model, stock, device, pad)
    assert captured
    q, k, v = captured
    def reference_attention():
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            if window < 0:
                return original(q, k, v, is_causal=True, enable_gqa=q.size(1) != k.size(1))
            return torch.ops.aten._flash_attention_forward(
                *(t.transpose(1, 2) for t in (q, k, v)), None, None,
                plan.stock_width, plan.stock_width, 0.0, False, False,
                scale=0.125, window_size_left=window, window_size_right=0,
            )[0].transpose(1, 2)

    reference = reference_attention()
    p = plan.prompt_table[0][1]
    valid = len(plan.tokens)
    for t in (q, k, v):
        assert not bitwise(t[:, :, :p], t[:1, :, :p].expand_as(t[:, :, :p])).any()

    def merge(t, padding):
        rows = [t[0, :, :p], *(t[i, :, p:p+length] for _, i, _, length in plan.answer_table)]
        flat = torch.cat(rows, dim=1).transpose(0, 1).contiguous()
        return F.pad(flat, (0, 0, 0, 0, 0, width - valid), value=padding)

    gold = merge(reference, 0)[:valid]
    meta = [torch.tensor(t, dtype=torch.int32, device=device) for t in (plan.prompt_table, plan.answer_table)]
    first = [merge(t, 0) for t in (q, k, v)]
    changed = [merge(t, 2) for t in (q, k, v)]
    run = lambda: kernel.forward(*first, *meta, plan.stock_width, 0.125, window)
    other = kernel.forward(*changed, *meta, plan.stock_width, 0.125, window)[:valid]
    out = run()[:valid]
    diff = bitwise(gold, out).reshape_as(out)
    first_bad = diff.nonzero()
    if save is not None:
        torch.save({"qkv": [t.cpu() for t in first], "prompts": meta[0].cpu(), "answers": meta[1].cpu(),
                    "stock": gold.cpu(), "candidate": out.cpu()}, save)
    return {"valid_attention_mismatches": int(diff.sum()),
            "first_attention_bit_difference": None if not first_bad.numel() else {
                "logical_position": plan.positions[first_bad[0, 0].item()],
                "physical_position": first_bad[0, 0].item(), "head": first_bad[0, 1].item(),
            },
            "padding_mutation_mismatches": int(bitwise(out, other).sum())}, run, reference_attention


def trace_operation(stock, model, prepared, plan, kernel, option, device, pad, width):
    p = plan.prompt_table[0][1]
    _, _, start, length = plan.answer_table[option]
    indices = [*range(p), *range(start, start + length)]
    reference, candidate = {}, {}
    captured = reference
    active_row = option
    query_slice = slice(0, p + length)
    from transformers.models.llama import modeling_llama

    original_sdpa = F.scaled_dot_product_attention
    original_rope = modeling_llama.apply_rotary_pos_emb
    layer = 0
    rotary_layer = 0

    def observe(name, tensor):
        captured[name] = tensor[active_row, query_slice].detach().cpu()

    def attention(q, k, v, *args, **kwargs):
        nonlocal layer
        out = original_sdpa(q, k, v, *args, **kwargs)
        observe(f"{layer}.attention", out.transpose(1, 2).flatten(2))
        layer += 1
        return out

    def rotary(q, k, cos, sin):
        nonlocal rotary_layer
        q, k = original_rope(q, k, cos, sin)
        for name, value in (("q", q), ("k", k)):
            observe(f"{rotary_layer}.rope.{name}", value.transpose(1, 2).flatten(2))
        rotary_layer += 1
        return q, k

    with ExitStack() as stack:
        stack.enter_context(patch.object(modeling_llama, "apply_rotary_pos_emb", rotary))
        for name, module in model.model.named_modules():
            if isinstance(module, torch.nn.Linear) or name.endswith(("embed_tokens", "layernorm", ".norm")):
                if name == "lm_head":
                    continue
                handle = module.register_forward_hook(lambda _, args, out, n=name: observe(n, out))
                stack.callback(handle.remove)
        with patch.object(F, "scaled_dot_product_attention", attention):
            ref = stock_score(prepared, model, stock, device, pad)
        captured, active_row, query_slice, rotary_layer = candidate, 0, indices, 0
        out = score(plan, model, kernel, device, pad, width, observe=observe)
    for stage, value in reference.items():
        other = candidate[stage]
        by_token = bitwise(value, other).reshape(value.shape[0], -1).any(-1)
        if by_token.any():
            return {"operation": stage, "logical_position": by_token.nonzero()[0].item(), "answer": option}
    for name, a, b in (("lm_head", ref[0][option], out[0][option]),
                       ("cross_entropy", ref[1][option], out[1][option])):
        changed = bitwise(a, b).reshape(a.shape[0], -1).any(-1)
        if changed.any():
            return {"operation": name, "logical_position": p - 1 + changed.nonzero()[0].item(), "answer": option}
    return {"operation": "mean_nll", "answer": option}


def measure(run, device, *, event=False, repeats=3):
    run()
    torch.cuda.synchronize(device)
    raw = []
    for _ in range(repeats):
        if event:
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(20):
                run()
            end.record()
            end.synchronize()
            raw.append(begin.elapsed_time(end) / 20)
        else:
            start = perf_counter()
            result = run()
            torch.cuda.synchronize(device)
            raw.append(perf_counter() - start)
    timing = {"median": median(raw), "samples": raw}
    if not event:
        timing["scores"] = result.get("scores", result)
    return timing


def fixtures(stock, prefix, model, tokenizer, cache, device, kernel, output):
    rows = load_fixture(prefix, tokenizer, cache)
    pad = tokenizer.get_bos_token_id()
    out = {}
    for question, prepared in rows.items():
        plan = layout(prepared)
        reason = fallback_reason(plan, model, device, kernel)
        entry = out[question] = {"fallback": reason, "widths": {},
                                 "stock_shape": [len(prepared[0]), max(map(len, prepared[0]))]}
        ref = stock_score(prepared, model, stock, device, pad)
        entry["stock_repeat"] = differences(ref, stock_score(prepared, model, stock, device, pad))
        if reason:
            continue
        for width in (len(plan.tokens), 1024):
            save = output / "q6-frozen.pt" if question == "6" and width == 1024 else None
            saved, call, stock_call = frozen(stock, model, kernel, prepared, plan, pad, device, width, save=save)
            result = score(plan, model, kernel, device, pad, width)
            row = entry["widths"][str(width)] = saved | differences(ref, result)
            row["kernel_ms"] = measure(call, device, event=True, repeats=5)
            row["stock_kernel_ms"] = measure(stock_call, device, event=True, repeats=5)
            row["dispatch"] = kernels(call, device)
            if row["answer_nlls"] or row["scored_logits"] or row["token_nlls"]:
                option = next(i for i in range(len(ref[0])) if bitwise(ref[0][i], result[0][i]).any() or
                              bitwise(ref[1][i], result[1][i]).any() or bitwise(ref[2][i], result[2][i]).any())
                row["first_difference"] = trace_operation(stock, model, prepared, plan, kernel, option,
                                                           device, pad, width)
        if question == "6-unequal":
            mutated, starts, ends = prepared
            mutated = [list(row) for row in mutated]
            mutated[1][starts[1]] = (mutated[1][starts[1]] + 1) % model.config.vocab_size
            entry["sliding_window"], _, _ = frozen(stock, model, kernel, prepared, plan, pad,
                                                 device, 1024, window=3)
            base = score(plan, model, kernel, device, pad)
            alt = score(layout((mutated, starts, ends)), model, kernel, device, pad)
            entry["sibling_mutation_logits_mismatches"] = sum(
                int(bitwise(base[0][i], alt[0][i]).sum()) for i in (0, 2, 3)
            )
    return out


def candidate_evaluation(stock, prefix, model, tokenizer, device, kernel, *, audit=False):
    counts = Counter()
    cohorts = {}
    changes, stock_runs = [], []
    fallback = stock.evaluate_example
    pad = tokenizer.get_bos_token_id()

    def example(i, model, tokenizer, data, device, meta):
        if meta["task_type"] != "multiple_choice":
            counts["stock_other_task"] += 1
            return fallback(i, model, tokenizer, data, device, meta)
        prepared = prefix.prepare_example(i, tokenizer, data, meta, model.max_seq_len)
        plan = layout(prepared)
        reason = fallback_reason(plan, model, device, kernel)
        kind = "one_token" if all(b - a == 1 for a, b in zip(*prepared[1:])) else "multi_token"
        if audit:
            cohorts.setdefault(kind, []).append((meta["dataset_uri"], i))
        counts[f"questions_{kind}"] += 1
        if reason:
            counts[f"stock_{reason}"] += 1
            counts[f"fallback_{kind}"] += 1
        else:
            counts[f"kernel_{kind}"] += 1
        if audit or reason:
            ref = stock_score(prepared, model, stock, device, pad)
        result = ref if reason else score(plan, model, kernel, device, pad)
        if audit:
            again = stock_score(prepared, model, stock, device, pad)
            repeat = differences(ref, again)
            if repeat["scored_logits"] or repeat["token_nlls"] or repeat["answer_nlls"] or repeat["winner_flip"]:
                stock_runs.append({"dataset": meta["dataset_uri"], "index": i, **repeat})
            diff = differences(ref, result)
            counts["bits_mismatched_answer_nlls"] += diff["answer_nlls"]
            counts["winner_flips"] += diff["winner_flip"]
            counts[f"{kind}_nll_mismatches"] += diff["answer_nlls"]
            counts[f"{kind}_winner_flips"] += diff["winner_flip"]
            if (diff["scored_logits"] or diff["token_nlls"] or diff["answer_nlls"] or diff["winner_flip"]):
                entry = {"dataset": meta["dataset_uri"], "index": i, "kind": kind, **diff}
                if not changes:
                    option = next(j for j in range(len(ref[0])) if bitwise(ref[0][j], result[0][j]).any() or
                                  bitwise(ref[1][j], result[1][j]).any() or bitwise(ref[2][j], result[2][j]).any())
                    entry["first_difference"] = trace_operation(stock, model, prepared, plan, kernel, option,
                                                               device, pad, len(plan.tokens))
                changes.append(entry)
        return bool(result[3].item() == data[i]["gold"])

    with patch.object(stock, "evaluate_example", example):
        scores = stock.evaluate_core(model, tokenizer, device, max_per_task=16)
    return {"counts": dict(counts), "changed": changes, "stock_repeat_changes": stock_runs,
            "cohorts": cohorts, "scores": scores}


def cohort_timing(stock, run, device, questions):
    ids = set(map(tuple, questions))
    evaluate_task = stock.evaluate_task
    seconds = []

    def task(*args, **kwargs):
        evaluate = stock.evaluate_example

        def example(i, model, tokenizer, data, device, meta):
            if (meta["dataset_uri"], i) not in ids:
                return False
            start = perf_counter()
            result = evaluate(i, model, tokenizer, data, device, meta)
            torch.cuda.synchronize(device)
            seconds.append(perf_counter() - start)
            return result

        with patch.object(stock, "evaluate_example", example):
            return evaluate_task(*args, **kwargs)

    with patch.object(stock, "evaluate_task", task):
        run()
        seconds.clear()
        for _ in range(3):
            run()
    assert len(seconds) == 3 * len(questions)
    raw = [sum(seconds[i:i + len(questions)]) for i in range(0, len(seconds), len(questions))]
    return {"median_seconds": median(raw), "samples_seconds": raw,
            "questions_per_second": len(questions) / median(raw)}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kernel", action="store_true")
    args = parser.parse_args()
    args.cache = args.cache.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.update(GPTLAB_CACHE_DIR=str(args.cache), DEVELOPMENT="0")
    sys.modules["kernels"] = None
    import transformers

    bundle = args.cache / "data/core/eval_bundle/core.yaml"
    if not bundle.exists():
        parser.error(f"Stage the CORE bundle at {bundle.parent}")
    device = torch.device(args.device)
    if device.type != "cuda":
        parser.error("This benchmark requires a CUDA device")
    torch.set_num_threads(1)
    torch.cuda.set_device(device)
    repo = Path(__file__).resolve().parents[2]
    source = args.cache / "core-h100-source"
    source.mkdir(exist_ok=True)
    stock = core_module("stock_core", archive(repo, source, MASTER, "src"))
    prefix = core_module("prefix_core", archive(repo, source, PREFIX, "src"))
    packed_dir = archive(repo, source, PACKED, "src", EXP61)
    packed_core = core_module("packed_core", packed_dir)
    net = transformers.AutoModelForCausalLM.from_pretrained(
        "HuggingFaceTB/SmolLM2-360M", revision=MODEL, cache_dir=args.cache / "hf", dtype=torch.bfloat16,
        use_safetensors=True, attn_implementation="sdpa",
    ).to(device).eval()
    tokenizer = Tokenizer(transformers.AutoTokenizer.from_pretrained(
        "HuggingFaceTB/SmolLM2-360M", revision=MODEL, cache_dir=args.cache / "hf",
    ))
    model = Model(net).eval()
    report = {"master": MASTER, "pr61": PACKED, "pr62": PREFIX, "model": MODEL, "flash_attention": FA2,
              "cutlass": CUTLASS,
              "device": torch.cuda.get_device_name(device), "capability": torch.cuda.get_device_capability(device),
              "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
              "dtype": "bfloat16", "questions": 352, "tasks": 22, "max_context": 2048}
    path = args.output / "report.json"
    write(path, report)
    try:
        kernel, reason = build(args.cache / "core-h100-build", device) if args.kernel else (None, "flag_disabled")
    except (RuntimeError, OSError) as error:
        report["build_error"] = str(error)
        write(path, report)
        raise
    report["kernel_status"] = reason or "adapted stock FA2"
    pad = tokenizer.get_bos_token_id()
    q6 = load_fixture(prefix, tokenizer, args.cache)["6"]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            report["stock_dispatch"] = kernels(lambda: stock_score(q6, model, stock, device, pad), device)
        if "aten::_scaled_dot_product_flash_attention" not in report["stock_dispatch"]["operators"]:
            write(path, report)
            raise RuntimeError("Stock did not dispatch the pinned FlashAttention backend")
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            report["fixtures"] = fixtures(stock, prefix, model, tokenizer, args.cache, device, kernel, args.output)
            write(path, report)
            report["audit"] = candidate_evaluation(stock, prefix, model, tokenizer, device, kernel, audit=True)
            write(path, report)

        def run_packed():
            with pr61_import(packed_dir, packed_core) as comparison:
                return comparison.evaluate(model, tokenizer, device, batch_size=8,
                                           width_buckets=(512, 1024, 2048, 2160))

        arms = {
            "stock": partial(stock.evaluate_core, model, tokenizer, device, max_per_task=16),
            "pr61": run_packed,
            "pr62": partial(prefix.evaluate_core, model, tokenizer, device, max_per_task=16, prefix_only=True),
            "candidate": partial(candidate_evaluation, stock, prefix, model, tokenizer, device, kernel),
        }
        report["runs"] = {}
        for name, run in arms.items():
            if name == "pr61":
                timing = measure(run, device)
            else:
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    timing = measure(run, device)
            timing["questions_per_second"] = 352 / timing["median"]
            timing["speedup_vs_stock"] = report["runs"].get("stock", timing)["median"] / timing["median"]
            report["runs"][name] = timing
            write(path, report)
        report["multiple_choice_cohorts"] = {}
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            for kind, ids in report["audit"]["cohorts"].items():
                cohort = {name: cohort_timing(stock, arms[name], device, ids) for name in ("stock", "candidate")}
                cohort["speedup_vs_stock"] = cohort["stock"]["median_seconds"] / cohort["candidate"]["median_seconds"]
                report["multiple_choice_cohorts"][kind] = cohort
                write(path, report)
    counts = report["audit"]["counts"]
    fixture_ok = all(item["fallback"] is None and all(
        not row["valid_attention_mismatches"] and not row["padding_mutation_mismatches"]
        and not row["scored_logits"] and not row["token_nlls"] and not row["answer_nlls"] and not row["winner_flip"]
        and any("gptlab_core_fa2" in symbol for symbol in row["dispatch"]["symbols"])
        for row in item["widths"].values()
    ) and not item.get("sibling_mutation_logits_mismatches", 0)
        and not any(item.get("sliding_window", {}).get(k, 0) for k in
                    ("valid_attention_mismatches", "padding_mutation_mismatches"))
        and not any(item["stock_repeat"][k] for k in ("scored_logits", "token_nlls", "answer_nlls", "winner_flip"))
    for item in report["fixtures"].values())
    report["acceptance_met"] = (
        kernel is not None and fixture_ok and not report["audit"]["stock_repeat_changes"]
        and counts.get("kernel_one_token", 0) + counts.get("kernel_multi_token", 0) > 0
        and not counts.get("bits_mismatched_answer_nlls", 0) and not counts.get("winner_flips", 0)
        and report["runs"]["candidate"]["scores"] == report["runs"]["stock"]["scores"]
        and report["runs"]["candidate"]["median"] < report["runs"]["stock"]["median"]
    )
    write(path, report)


if __name__ == "__main__":
    main()
