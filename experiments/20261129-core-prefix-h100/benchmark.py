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
from scorer import Model, Tokenizer, fallback_reason, layout, score, stock_output, stock_score


MASTER = "ff96e2cd4db79ffc61cadaca5af5ca9d2fdddb06"
PACKED = "276084c6a0ad010e7a3bce00fb5f9c3fecfd1116"
PREFIX = "69f2d1d9a8e759a2f7faf4975fde15eaca5ef434"
MODEL = "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"
EIGHT = (1, 13, 5, 6, 7, 8, 3, 4)
EXP61 = "experiments/20261124-core-shared-prefix"
TASKS, EXAMPLES_PER_TASK = 22, 16
BIT_CHECKS = ("scored_logits", "token_nlls", "answer_nlls", "winner_flip")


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
        "scored_logits": sum(int(bitwise(a, b).sum()) for a, b in zip(reference[0], candidate[0], strict=True)),
        "token_nlls": sum(int(bitwise(a, b).sum()) for a, b in zip(reference[1], candidate[1], strict=True)),
        "answer_nlls": int(bitwise(reference[2], candidate[2]).sum()),
        "winner_flip": reference[3].item() != candidate[3].item(),
        "stock_means": reference[2].tolist(), "candidate_means": candidate[2].tolist(),
        "stock_winner": reference[3].item(), "candidate_winner": candidate[3].item(),
    }


def core_scores(result):
    return {"core": result["core/core"], "accuracy": result["core/accuracy"],
            "tasks": {name: {k: v for k, v in task.items() if k != "elapsed_time"}
                      for name, task in result["all_core_results"].items()}}


def correctness(stock, candidate, audit):
    stock, candidate = core_scores(stock), core_scores(candidate)
    counts = [{task: row["num_examples"] for task, row in scores["tasks"].items()}
              for scores in (stock, candidate)]
    slice_ok = all(len(tasks) == TASKS and all(n == EXAMPLES_PER_TASK for n in tasks.values())
                   for tasks in counts)
    diffs = {key: audit["counts"].get(key, 0) for key in BIT_CHECKS}
    examples_checked = audit["counts"].get("examples_checked", 0)
    return {"passed": slice_ok and stock == candidate and not any(diffs.values())
            and not audit["stock_repeat_changes"] and examples_checked == TASKS * EXAMPLES_PER_TASK,
            "slice_ok": slice_ok, "examples_checked": examples_checked,
            "stock": stock, "candidate": candidate, "bit_differences": diffs}


def kernels(run, device):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        result = run()
        torch.cuda.synchronize(device)
    operators = sorted({event.key for event in prof.key_averages() if "scaled_dot_product" in event.key})
    symbols = sorted({event.name for event in prof.events() if event.device_type == torch.autograd.DeviceType.CUDA})
    return result, {"operators": operators, "symbols": symbols}


def load_fixture(core, tokenizer, cache, indices=EIGHT):
    import yaml

    bundle = cache / "data/core/eval_bundle"
    tasks = yaml.safe_load((bundle / "core.yaml").read_text())["icl_tasks"]
    task = next(row for row in tasks if row["label"] == "commonsense_qa")
    data = [json.loads(line) for line in (bundle / "eval_data" / task["dataset_uri"]).read_text().splitlines()]
    random.Random(1337).shuffle(data)
    meta = {"task_type": "multiple_choice", "dataset_uri": task["dataset_uri"],
            "num_fewshot": task["num_fewshot"][0], "continuation_delimiter": task.get("continuation_delimiter", " ")}
    prepared = {str(i): core.prepare_example(i, tokenizer, data[:EXAMPLES_PER_TASK], meta, 2048) for i in indices}
    rows, starts, ends = prepared["6"]
    expanded = [row.copy() for row in rows]
    expanded[1].append(rows[3][-1])
    expanded[2].extend([rows[0][-1], rows[1][-1]])
    prepared["6-unequal"] = expanded, starts, [len(row) for row in expanded]
    return prepared


def capture_stock_attention(stock, model, prepared, pad, device, dispatch=None):
    original = F.scaled_dot_product_attention
    captured = []

    def capture(q, k, v, *args, **kwargs):
        if not captured:
            run = partial(original, q, k, v, *args, **kwargs)
            captured.extend(((q, k, v), run))
            if dispatch is not None:
                result, profile = kernels(run, device)
                dispatch.update(profile)
                return result
        return original(q, k, v, *args, **kwargs)

    with patch.object(F, "scaled_dot_product_attention", capture):
        stock_score(prepared, model, stock, device, pad)
    if not captured:
        raise RuntimeError("The stock #6 model did not call PyTorch SDPA")
    return captured


def stock_dispatch(captured, prepared, device, default):
    qkv, run = captured
    uses_adapted = ("aten::_scaled_dot_product_flash_attention" in default["operators"]
                    and any("flash_fwd_kernel" in name for name in default["symbols"]))
    default["uses_adapted_kernel_family"] = uses_adapted
    default["note"] = ("Stock dispatched the nonsplit FlashAttention kernel family" if uses_adapted
                       else "Stock did not dispatch the nonsplit FlashAttention kernel family adapted here")
    try:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            _, forced = kernels(run, device)
    except RuntimeError as error:
        forced = {"error": str(error)}
    return {"input_ids_shape": [len(prepared[0]), max(map(len, prepared[0]))],
            "qkv_shapes": [list(t.shape) for t in qkv], "qkv_strides": [list(t.stride()) for t in qkv],
            "default": default, "forced_flash_diagnostic": forced}


def attention_differences(reference, packed, plan):
    prompt_start, p = plan.prompt_table[0]
    prefix_count = branch_count = 0
    first = None
    for _, row, start, length in plan.answer_table:
        for logical, physical, size in ((0, prompt_start, p), (p, start, length)):
            gold = reference[row, :, logical:logical + size].transpose(0, 1)
            diff = bitwise(gold, packed[physical:physical + size]).reshape_as(gold)
            count = int(diff.sum())
            if logical == 0:
                prefix_count += count
            else:
                branch_count += count
            if count and first is None:
                token, head, channel = diff.nonzero()[0].tolist()
                first = {"stock_row": row, "logical_position": logical + token,
                         "physical_position": physical + token, "head": head, "channel": channel}
    return {"valid_attention_mismatches": prefix_count + branch_count,
            "prefix_attention_mismatches": prefix_count, "branch_attention_mismatches": branch_count,
            "first_attention_bit_difference": first}


def frozen(captured, kernel, plan, device, width, window=-1):
    (q, k, v), reference_attention = captured
    if window >= 0:
        def reference_attention():
            return torch.ops.aten._flash_attention_forward(
                *(t.transpose(1, 2) for t in (q, k, v)), None, None,
                plan.stock_width, plan.stock_width, 0.0, False, False,
                scale=0.125, window_size_left=window, window_size_right=0,
            )[0].transpose(1, 2)

    p = plan.prompt_table[0][1]
    valid = len(plan.tokens)

    def merge(t, padding):
        rows = [t[0, :, :p], *(t[i, :, p:p+length] for _, i, _, length in plan.answer_table)]
        flat = torch.cat(rows, dim=1).transpose(0, 1).contiguous()
        return F.pad(flat, (0, 0, 0, 0, 0, width - valid), value=padding)

    meta = [torch.tensor(t, dtype=torch.int32, device=device) for t in (plan.prompt_table, plan.answer_table)]
    first = [merge(t, 0) for t in (q, k, v)]
    run = lambda: kernel.forward(*first, *meta, plan.stock_width, 0.125, window)
    return run, reference_attention, first, meta, merge


def check_frozen(captured, kernel, plan, device, width, *, window=-1, save=None, forced_flash=False):
    run, reference_attention, first, meta, merge = frozen(captured, kernel, plan, device, width, window)
    reference = reference_attention()
    qkv, _ = captured
    valid = len(plan.tokens)
    p = plan.prompt_table[0][1]
    out = run()[:valid]
    changed = [merge(t, 2) for t in qkv]
    other = kernel.forward(*changed, *meta, plan.stock_width, 0.125, window)[:valid]
    result = attention_differences(reference, out, plan)
    result["prefix_qkv_mismatches"] = sum(
        int(bitwise(t[:, :, :p], t[:1, :, :p].expand_as(t[:, :, :p])).sum()) for t in qkv)
    result["padding_mutation_mismatches"] = int(bitwise(out, other).sum())
    if forced_flash:
        try:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                forced = reference_attention()
            result["forced_flash_diagnostic"] = attention_differences(forced, out, plan)
        except RuntimeError as error:
            result["forced_flash_diagnostic"] = {"error": str(error)}
    if save is not None:
        torch.save({"qkv": [t.cpu() for t in first], "prompts": meta[0].cpu(), "answers": meta[1].cpu(),
                    "stock": reference.cpu(), "candidate": out.cpu()}, save)
    return result, run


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
            run()
            torch.cuda.synchronize(device)
            raw.append(perf_counter() - start)
    return {"median": median(raw), "samples": raw}


def fixtures(stock, model, rows, pad, device, kernel, output, out, *, require_kernel):
    for question, prepared in rows.items():
        plan = layout(prepared)
        reason = fallback_reason(plan, model, device, kernel)
        entry = out[question] = {"fallback": reason, "widths": {},
                                 "stock_shape": [len(prepared[0]), max(map(len, prepared[0]))]}
        if reason:
            if require_kernel:
                raise RuntimeError(f"Fixture {question} fell back to stock: {reason}")
            continue
        captured = capture_stock_attention(stock, model, prepared, pad, device)
        ref = stock_score(prepared, model, stock, device, pad)
        entry["stock_repeat"] = differences(ref, stock_score(prepared, model, stock, device, pad))
        for width in (len(plan.tokens), 1024):
            save = output / "q6-frozen.pt" if question == "6" and width == 1024 else None
            row = entry["widths"][str(width)] = {"packed_tokens": len(plan.tokens)}
            call, *_ = frozen(captured, kernel, plan, device, width)
            _, row["dispatch"] = kernels(call, device)
            if not any("gptlab_core_fa2" in symbol for symbol in row["dispatch"]["symbols"]):
                entry["fallback"] = "custom_kernel_not_dispatched"
                raise RuntimeError(f"Fixture {question} width {width} did not dispatch the custom kernel")
            saved, _ = check_frozen(captured, kernel, plan, device, width, save=save,
                                    forced_flash=question == "6")
            result = score(plan, model, kernel, device, pad, width)
            row.update(saved | differences(ref, result))
            if any(row[k] for k in BIT_CHECKS):
                option = next(i for i in range(len(ref[0])) if bitwise(ref[0][i], result[0][i]).any() or
                              bitwise(ref[1][i], result[1][i]).any() or bitwise(ref[2][i], result[2][i]).any())
                row["first_difference"] = trace_operation(stock, model, prepared, plan, kernel, option,
                                                           device, pad, width)
        if question == "6-unequal":
            mutated, starts, ends = prepared
            mutated = [list(row) for row in mutated]
            mutated[1][starts[1]] = (mutated[1][starts[1]] + 1) % model.config.vocab_size
            entry["sliding_window"], _ = check_frozen(captured, kernel, plan, device, 1024, window=3)
            base = score(plan, model, kernel, device, pad)
            alt = score(layout((mutated, starts, ends)), model, kernel, device, pad)
            entry["sibling_mutation_logits_mismatches"] = sum(
                int(bitwise(base[0][i], alt[0][i]).sum()) for i in (0, 2, 3)
            )


def fixtures_passed(fixtures):
    attention_checks = ("valid_attention_mismatches", "padding_mutation_mismatches", "prefix_qkv_mismatches")
    return bool(fixtures) and all(item["fallback"] is None and len(item["widths"]) == 2
               and not any(item["stock_repeat"][key] for key in BIT_CHECKS)
               and all(not any(row[key] for key in (*BIT_CHECKS, *attention_checks))
                       for row in item["widths"].values())
               and not item.get("sibling_mutation_logits_mismatches", 0)
               and not any(item.get("sliding_window", {}).get(key, 0) for key in attention_checks)
               for item in fixtures.values())


def candidate_evaluation(stock, prefix, model, tokenizer, device, kernel, *, audit=False, prepare_kernel=None):
    from gpt_lab.evaluate import core

    pad = tokenizer.get_bos_token_id()

    def option_nlls(plan, *, records=None):
        if prepare_kernel is None:
            selected = kernel
            reason = fallback_reason(plan, model, device, kernel)
        else:
            selected = prepare_kernel(plan, device)
            reason = None
        result = score(plan, model, selected, device, pad) if reason is None else None
        if records is not None:
            records.append((plan, selected, reason, result))
        return None if result is None else result[2].tolist()

    def run():
        return core.evaluate_core(model, tokenizer, device, max_per_task=EXAMPLES_PER_TASK,
                                  shared_prefix_scorer=option_nlls)

    if not audit:
        return {"scores": run()}

    counts = Counter()
    cohorts = {}
    changes, stock_runs = [], []
    evaluate = core.evaluate_example

    def audit_example(i, model, tokenizer, data, device, meta, *, shared_prefix_scorer):
        multiple_choice = meta["task_type"] == "multiple_choice"
        prepared = prefix.prepare_example(i, tokenizer, data, meta, model.max_seq_len)
        rows, starts, ends = prepared
        expected_plan = layout(prepared) if multiple_choice else None
        kind = "one_token" if all(b - a == 1 for a, b in zip(starts, ends)) else "multi_token"
        records, fallback_outputs = [], []

        def capture_fallback(module, args, output):
            input_ids = args[0]
            expected_ids = stock.stack_sequences(rows, pad).to(device)
            if not torch.equal(input_ids, expected_ids):
                raise RuntimeError("Integrated fallback input differs from the frozen cropped rows")
            fallback_outputs.append(stock_output(input_ids, output, starts, ends))

        with model.register_forward_hook(capture_fallback):
            correct = evaluate(i, model, tokenizer, data, device, meta,
                               shared_prefix_scorer=partial(shared_prefix_scorer, records=records))

        if len(records) != int(expected_plan is not None):
            raise RuntimeError("Integrated scorer dispatch differs from the frozen row eligibility")
        if records:
            plan, selected, reason, result = records[0]
            if plan != expected_plan:
                raise RuntimeError("Integrated shared-prefix layout differs from the frozen cropped rows")
        else:
            reason = "unaligned_or_empty_choices" if multiple_choice else "other_task"
            result = None
        if len(fallback_outputs) != int(result is None):
            raise RuntimeError("Unexpected number of integrated stock forwards")
        comparison = fallback_outputs[0] if result is None else result

        if multiple_choice:
            cohorts.setdefault(kind, []).append((meta["dataset_uri"], i))
            counts[f"questions_{kind}"] += 1
            if reason:
                counts[f"stock_{reason}"] += 1
                counts[f"fallback_{kind}"] += 1
            else:
                counts[f"kernel_{kind}"] += 1
        else:
            counts["stock_other_task"] += 1

        if meta["task_type"] == "language_modeling":
            targets = torch.tensor(rows[0][starts[0]:ends[0]], device=device)
            scored_correct = torch.equal(comparison[0][0].argmax(dim=-1), targets)
        else:
            scored_correct = comparison[3].item() == data[i]["gold"]
        if correct != scored_correct:
            raise RuntimeError("Integrated answer differs from the audited model output")

        counts["examples_checked"] += 1
        ref = stock_score(prepared, model, stock, device, pad)
        again = stock_score(prepared, model, stock, device, pad)
        repeat = differences(ref, again)
        if any(repeat[k] for k in BIT_CHECKS):
            stock_runs.append({"dataset": meta["dataset_uri"], "index": i, **repeat})
        diff = differences(ref, comparison)
        for key in BIT_CHECKS:
            counts[key] += diff[key]
        if multiple_choice:
            counts[f"{kind}_nll_mismatches"] += diff["answer_nlls"]
            counts[f"{kind}_winner_flips"] += diff["winner_flip"]
        if any(diff[k] for k in BIT_CHECKS):
            entry = {"dataset": meta["dataset_uri"], "index": i, "kind": kind, **diff}
            if result is not None and not any("first_difference" in change for change in changes):
                option = next(j for j in range(len(ref[0])) if bitwise(ref[0][j], result[0][j]).any() or
                              bitwise(ref[1][j], result[1][j]).any() or bitwise(ref[2][j], result[2][j]).any())
                entry["first_difference"] = trace_operation(stock, model, prepared, plan, selected, option,
                                                           device, pad, len(plan.tokens))
            changes.append(entry)
        return correct

    with patch.object(core, "evaluate_example", audit_example):
        scores = run()
    return {"counts": dict(counts), "changed": changes, "stock_repeat_changes": stock_runs,
            "cohorts": cohorts, "scores": scores}


def cohort_timing(core, run, device, questions):
    ids = set(map(tuple, questions))
    evaluate_task = core.evaluate_task
    seconds = []

    def task(*args, **kwargs):
        evaluate = core.evaluate_example

        def example(i, model, tokenizer, data, device, meta, **kwargs):
            if (meta["dataset_uri"], i) not in ids:
                return False
            start = perf_counter()
            result = evaluate(i, model, tokenizer, data, device, meta, **kwargs)
            torch.cuda.synchronize(device)
            seconds.append(perf_counter() - start)
            return result

        with patch.object(core, "evaluate_example", example):
            return evaluate_task(*args, **kwargs)

    with patch.object(core, "evaluate_task", task):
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
    parser.add_argument("--preflight-only", action="store_true",
                        help="Compile and verify dispatch and parity on the two #6 fixtures, then exit")
    args = parser.parse_args()
    if args.preflight_only and not args.kernel:
        parser.error("--preflight-only requires --kernel")
    args.cache = args.cache.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.update(GPTLAB_CACHE_DIR=str(args.cache), DEVELOPMENT="0")
    sys.modules["kernels"] = None

    device = torch.device(args.device)
    if device.type != "cuda":
        parser.error("This benchmark requires a CUDA device")
    path = args.output / "report.json"
    report = {"master": MASTER, "pr61": PACKED, "pr62": PREFIX, "model": MODEL, "flash_attention": FA2,
              "cutlass": CUTLASS, "torch": torch.__version__, "cuda": torch.version.cuda,
              "dtype": "bfloat16", "max_context": 2048, "preflight_only": args.preflight_only}
    write(path, report)
    torch.set_num_threads(1)
    try:
        torch.cuda.set_device(device)
        report.update(device=torch.cuda.get_device_name(device), capability=torch.cuda.get_device_capability(device))
        kernel, reason = build(args.cache / "core-h100-build", device) if args.kernel else (None, "flag_disabled")
    except Exception as error:
        report["kernel_status"] = "build_unavailable"
        report["preflight"] = {"passed": False, "error": str(error)}
        write(path, report)
        raise
    report["kernel_status"] = reason or "extension_built"
    if args.kernel and kernel is None:
        report["preflight"] = {"passed": False, "fallback": reason}
        write(path, report)
        raise SystemExit(f"Cannot run the requested extension: {reason}")
    write(path, report)

    bundle = args.cache / "data/core/eval_bundle/core.yaml"
    if not bundle.exists():
        parser.error(f"Stage the CORE bundle at {bundle.parent}")
    import transformers

    report["transformers"] = transformers.__version__
    repo = Path(__file__).resolve().parents[2]
    source = args.cache / "core-h100-source"
    source.mkdir(exist_ok=True)
    stock = core_module("stock_core", archive(repo, source, MASTER, "src"))
    prefix = core_module("prefix_core", archive(repo, source, PREFIX, "src"))
    net = transformers.AutoModelForCausalLM.from_pretrained(
        "HuggingFaceTB/SmolLM2-360M", revision=MODEL, cache_dir=args.cache / "hf", dtype=torch.bfloat16,
        use_safetensors=True, attn_implementation="sdpa",
    ).to(device).eval()
    tokenizer = Tokenizer(transformers.AutoTokenizer.from_pretrained(
        "HuggingFaceTB/SmolLM2-360M", revision=MODEL, cache_dir=args.cache / "hf",
    ))
    model = Model(net).eval()
    pad = tokenizer.get_bos_token_id()
    rows = load_fixture(prefix, tokenizer, args.cache, (6,) if args.preflight_only else EIGHT)
    preflight_rows = {key: rows[key] for key in ("6", "6-unequal")}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if args.kernel:
            preflight = report["preflight"] = {"passed": False, "fixtures": {}}
            try:
                q6 = rows["6"]
                default = {}
                captured = capture_stock_attention(stock, model, q6, pad, device, default)
                dispatch = report["stock_dispatch_q6"] = stock_dispatch(captured, q6, device, default)
                print(dispatch["default"]["note"])
                if not dispatch["default"]["symbols"]:
                    raise RuntimeError("The profiler did not record a CUDA attention kernel for stock #6")
                fixtures(stock, model, preflight_rows, pad, device, kernel, args.output,
                         preflight["fixtures"], require_kernel=True)
                preflight["passed"] = fixtures_passed(preflight["fixtures"])
            except Exception as error:
                preflight["error"] = str(error)
                raise
            finally:
                write(path, report)
            if not preflight["passed"]:
                raise SystemExit(f"H100 preflight failed parity. See {path}")
        if args.preflight_only:
            print(f"H100 preflight passed. See {path}")
            return

        fixture_report = report["fixtures"] = {}
        try:
            fixtures(stock, model, {key: row for key, row in rows.items() if key not in preflight_rows},
                     pad, device, kernel, args.output, fixture_report, require_kernel=False)
        finally:
            write(path, report)

        stock_run = partial(stock.evaluate_core, model, tokenizer, device, max_per_task=EXAMPLES_PER_TASK)
        audit = report["audit"] = candidate_evaluation(stock, prefix, model, tokenizer, device, kernel, audit=True)
        checks = report["correctness"] = correctness(stock_run(), audit["scores"], audit)
        checks["fixtures_passed"] = fixtures_passed(fixture_report)
        checks["passed"] &= checks["fixtures_passed"]
        if args.kernel:
            checks["candidate_dispatches"] = sum(audit["counts"].get("kernel_" + kind, 0)
                                                for kind in ("one_token", "multi_token"))
            checks["passed"] &= checks["candidate_dispatches"] > 0
        write(path, report)
        if not checks["slice_ok"]:
            raise SystemExit(f"Expected {TASKS} CORE tasks of {EXAMPLES_PER_TASK} examples each. See {path}")

        packed_dir = archive(repo, source, PACKED, "src", EXP61)
        packed_core = core_module("packed_core", packed_dir)

        def run_packed():
            with pr61_import(packed_dir, packed_core) as comparison:
                return comparison.evaluate(model, tokenizer, device, batch_size=8,
                                           width_buckets=(512, 1024, 2048, 2160))

        arms = {
            "stock": stock_run,
            "pr61": run_packed,
            "pr62": partial(prefix.evaluate_core, model, tokenizer, device,
                            max_per_task=EXAMPLES_PER_TASK, prefix_only=True),
            "candidate": partial(candidate_evaluation, stock, prefix, model, tokenizer, device, kernel),
        }
        questions = sum(row["num_examples"] for row in checks["stock"]["tasks"].values())
        performance = report["performance"] = {"questions": questions, "runs": {}}
        for name, run in arms.items():
            timing = measure(run, device)
            timing["questions_per_second"] = questions / timing["median"]
            timing["speedup_vs_stock"] = performance["runs"].get("stock", timing)["median"] / timing["median"]
            performance["runs"][name] = timing
            write(path, report)
        performance["candidate_faster"] = performance["runs"]["candidate"]["speedup_vs_stock"] > 1
        performance["multiple_choice_cohorts"] = {}
        from gpt_lab.evaluate import core as integrated_core

        for kind, ids in audit["cohorts"].items():
            cohort = {name: cohort_timing(module, arms[name], device, ids)
                      for name, module in (("stock", stock), ("candidate", integrated_core))}
            cohort["speedup_vs_stock"] = cohort["stock"]["median_seconds"] / cohort["candidate"]["median_seconds"]
            performance["multiple_choice_cohorts"][kind] = cohort
            write(path, report)
        if kernel is not None:
            performance["fixture_kernel_ms"] = {}
            for question, prepared in rows.items():
                plan = layout(prepared)
                if fallback_reason(plan, model, device, kernel):
                    continue
                captured = capture_stock_attention(stock, model, prepared, pad, device)
                timings = performance["fixture_kernel_ms"][question] = {}
                for width in (len(plan.tokens), 1024):
                    custom, baseline, *_ = frozen(captured, kernel, plan, device, width)
                    timings[str(width)] = {"candidate": measure(custom, device, event=True, repeats=5),
                                           "stock": measure(baseline, device, event=True, repeats=5)}
    write(path, report)
    if args.kernel and not checks["passed"]:
        raise SystemExit(f"CORE correctness failed. Timing results are available in {path}")


if __name__ == "__main__":
    main()
