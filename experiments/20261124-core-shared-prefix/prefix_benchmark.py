"""Check prefix-only CORE scores against master and time all three scorers."""
import argparse
from contextlib import ExitStack, nullcontext
from functools import partial
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
import struct
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from batching import MASTER
from benchmark_a100 import WIDTHS, load_scoring_model
from core_timing import evaluate, timed
from gpt_lab.evaluate import core
import pinned_master
from prefix_only import collate_prefix, prefix_logits, score_prepared, single_token_choices


REVISION = "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"
PACKED = "f837a4f0969273531c17c95af6d330d90f7a4d4b"
BATCH = (1, 13, 5, 6, 7, 8, 3, 4)


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def stock_options(stock, model, prepared, pad, device):
    rows, starts, ends = prepared
    ids = stock.stack_sequences(rows, pad).to(device)
    losses, _ = stock.forward_model(model, ids)
    nll = [losses[i, start - 1:end - 1].mean().item()
           for i, (start, end) in enumerate(zip(starts, ends))]
    return nll, nll.index(min(nll))


def bits(number):
    return struct.pack("<f", number)


def compare_options(reference, candidate):
    a, aw = reference
    b, bw = candidate
    assert len(a) == len(b)
    changed = [i for i in range(len(a)) if bits(a[i]) != bits(b[i])]
    return {"stock": a, "candidate": b, "stock_winner": aw, "candidate_winner": bw,
            "different_options": changed,
            "max_abs_delta": max((abs(a[i] - b[i]) for i in changed), default=0.0)}


def trace_forward(model, run, row, prefix):
    signatures = {}
    original = F.scaled_dot_product_attention
    layer = 0

    def digest(name, value, *, heads=False, final=False):
        value = value[min(row, value.size(0) - 1)]
        start = prefix - 1 if final else 0
        value = value[:, start:prefix] if heads else value[start:prefix]
        raw = value.detach().contiguous().cpu().view(torch.uint8).numpy()
        signatures[name] = hashlib.sha256(raw).hexdigest()

    def sdpa(q, k, v, *args, **kwargs):
        nonlocal layer
        for name, tensor in zip(("q", "k", "v"), (q, k, v)):
            digest(f"{layer}.sdpa.{name}", tensor, heads=True)
        out = original(q, k, v, *args, **kwargs)
        digest(f"{layer}.sdpa.out", out, heads=True)
        layer += 1
        return out

    net = model.model
    with ExitStack() as stack:
        def hook(name, module, final=False):
            handle = module.register_forward_hook(
                lambda _, args, result: digest(name, result[0] if isinstance(result, tuple) else result,
                                               final=final)
            )
            stack.callback(handle.remove)

        hook("embedding", net.model.embed_tokens)
        def rotary_hook(_, args, tables):
            digest("rope.cos", tables[0])
            digest("rope.sin", tables[1])

        stack.callback(net.model.rotary_emb.register_forward_hook(rotary_hook).remove)
        for i, block in enumerate(net.model.layers):
            for name, module in (("input_norm", block.input_layernorm), ("q_proj", block.self_attn.q_proj),
                                 ("k_proj", block.self_attn.k_proj), ("v_proj", block.self_attn.v_proj),
                                 ("o_proj", block.self_attn.o_proj), ("post_attn_norm", block.post_attention_layernorm),
                                 ("gate_proj", block.mlp.gate_proj), ("up_proj", block.mlp.up_proj),
                                 ("down_proj", block.mlp.down_proj), ("out", block)):
                hook(f"{i}.{name}", module)
        hook("final_norm", net.model.norm)
        hook("lm_head.scored_position", net.lm_head, final=True)
        with patch.object(F, "scaled_dot_product_attention", sdpa):
            run()
    return signatures


def trace_mismatch(stock, model, prepared, index, option, pad, device, width):
    choices = [single_token_choices(item) for item in prepared]
    prefix = choices[index]
    assert prefix is not None
    pref_ids, _ = collate_prefix([c for c in choices if c is not None], pad, device, padded_width=width)
    pref_row = sum(c is not None for c in choices[:index])
    stock_ids = stock.stack_sequences(prepared[index][0], pad).to(device)
    original = trace_forward(model, lambda: stock.forward_model(model, stock_ids), option, len(prefix[0]))
    candidate = trace_forward(model, lambda: prefix_logits(model, pref_ids), pref_row, len(prefix[0]))
    assert original.keys() == candidate.keys()
    first = next((key for key in original if original[key] != candidate[key]), None)
    return {"option_index": option, "first_difference": first or "cross_entropy_or_option_reduction",
            "stock_input_shape": list(stock_ids.shape), "candidate_input_shape": list(pref_ids.shape),
            "matching_stages": [key for key in original if original[key] == candidate[key]]}


def fixture(stock, model, tokenizer, device):
    path, tasks, _ = core.load_core_bundle()
    task = next(task for task in tasks if task["label"] == "commonsense_qa")
    data, meta = core.load_core_task(path, task, 16)
    originals = [core.prepare_example(i, tokenizer, data, meta, model.max_seq_len) for i in BATCH]
    assert all(single_token_choices(item) is not None for item in originals)
    pad = tokenizer.get_bos_token_id()
    q6 = BATCH.index(6)
    rows, starts, ends = originals[q6]
    altered = [list(row) for row in rows]
    altered[1].append(rows[3][-1])
    ends = [end + (i == 1) for i, end in enumerate(ends)]
    mixed = [*originals]
    mixed[q6] = altered, starts, ends
    assert single_token_choices(mixed[q6]) is None
    report = {}
    for name, examples in (("original_eight", originals), ("mixed_with_two_token", mixed)):
        labels = [str(i) for i in BATCH]
        if name.startswith("mixed"):
            labels[q6] = "6-two-token"
        reference = [stock_options(stock, model, item, pad, device) for item in examples]
        group = report[name] = {}
        for width in (None, 1024):
            outputs = score_prepared(model, examples, pad, device, padded_width=width)
            rows_out = []
            for question, example, ref, (nll, winner, route) in zip(labels, examples, reference, outputs):
                assert route == (single_token_choices(example) is not None)
                row = compare_options(ref, (nll, winner)) | {"question": question, "used_prefix": route}
                if not route:
                    assert row["different_options"] == [] and ref[1] == winner
                if question == "6":
                    row["stock_B_minus_D"] = ref[0][1] - ref[0][3]
                    row["candidate_B_minus_D"] = nll[1] - nll[3]
                rows_out.append(row)
            failed = [i for i, row in enumerate(rows_out) if row["different_options"]]
            indices = list(dict.fromkeys(failed[:1] + ([q6] if q6 in failed else [])))
            traces = [
                trace_mismatch(stock, model, examples, i, rows_out[i]["different_options"][0], pad, device, width)
                | {"question": labels[i]} for i in indices
            ]
            kernels = None
            if device.type == "cuda":
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                    score_prepared(model, examples, pad, device, padded_width=width)
                kernels = sorted({e.key for e in prof.key_averages() if "aten::_scaled_dot_product" in e.key})
            group["tight" if width is None else str(width)] = {
                "questions_in_input_order": rows_out, "failure_traces": traces, "sdpa_operators": kernels,
                "nll_mismatches": sum(len(row["different_options"]) for row in rows_out),
                "answer_flips": sum(row["stock_winner"] != row["candidate_winner"] for row in rows_out),
            }
    return report


def record(model, tokenizer, device, core_module, evaluate_arm=None):
    with patch.object(pinned_master, "core", core_module):
        records, scores = pinned_master.record_core(model, tokenizer, device, evaluate=evaluate_arm,
                                                    capture_logits=False)
    indexed, offset = {}, 0
    for name, task in scores["all_core_results"].items():
        n = task["num_examples"]
        for row in records[offset:offset + n]:
            indexed[(name, row["index"])] = row
        offset += n
    assert offset == len(indexed) == 352
    return indexed, scores


def choices(row):
    if "option_nll" in row:
        return row["option_nll"]
    nll = row["nll"]
    return None if nll is None else nll.tolist()


def audit(stock, candidate):
    assert stock.keys() == candidate.keys()
    result = {"nll_mismatches": 0, "options": 0, "answer_flips": 0, "correctness_changes": 0,
              "eligible": 0, "changed": []}
    for key, ref in stock.items():
        out = candidate[key]
        assert list(ref["prepared"]) == list(out["prepared"]), key
        a, b = choices(ref), choices(out)
        result["eligible"] += bool(out.get("prefix_only", False))
        result["correctness_changes"] += ref["correct"] != out["correct"]
        if a is None:
            assert b is None
            continue
        result["options"] += len(a)
        row = compare_options((a, ref["winner"]), (b, out["winner"]))
        result["nll_mismatches"] += len(row["different_options"])
        result["answer_flips"] += ref["winner"] != out["winner"]
        if row["different_options"] or ref["winner"] != out["winner"]:
            result["changed"].append({"task": key[0], "index": key[1], **row})
    return result


def benchmark(stock, model, tokenizer, device, report, output):
    kwargs = dict(batch_size=8)
    calls = {
        "stock": partial(stock.evaluate_core, model, tokenizer, device, max_per_task=16),
        "packed": partial(evaluate, model, tokenizer, device, width_buckets=WIDTHS, **kwargs),
        "prefix_only": partial(evaluate, model, tokenizer, device, prefix_only=True, **kwargs),
    }
    reference, scores = record(model, tokenizer, device, stock)
    del scores
    report["audit"] = {arm: audit(reference, reference) for arm in ("stock",)}
    for arm in ("packed", "prefix_only"):
        records, _ = record(model, tokenizer, device, core, lambda rows: calls[arm](records=rows))
        report["audit"][arm] = audit(reference, records)
        if arm == "prefix_only":
            for row in report["audit"][arm]["changed"]:
                key = row["task"], row["index"]
                if not records[key].get("prefix_only"):
                    raise AssertionError(f"Stock fallback differs on {key}")
            first = next((row for row in report["audit"][arm]["changed"] if row["different_options"]), None)
            if first is not None:
                task, i = first["task"], first["index"]
                start = (i // kwargs["batch_size"]) * kwargs["batch_size"]
                group = [records[(task, j)]["prepared"] for j in range(start, start+kwargs["batch_size"])
                         if (task, j) in records]
                report["representative_failure_trace"] = trace_mismatch(
                    stock, model, group, i - start, first["different_options"][0],
                    tokenizer.get_bos_token_id(), device, None,
                ) | {"task": task, "index": i}
        write(output, report)
    eligible = report["audit"]["prefix_only"]["eligible"]
    report["eligible"] = {"questions": eligible, "fraction_of_all": eligible / 352,
                          "fraction_of_multiple_choice": eligible / 176}
    for run in calls.values():
        run()
    raw = {arm: [] for arm in calls}
    for order in (("stock", "packed", "prefix_only"), ("prefix_only", "packed", "stock"),
                  ("packed", "stock", "prefix_only")):
        for arm in order:
            elapsed, _ = timed(calls[arm], device)
            raw[arm].append(elapsed)
    report["timing"] = {arm: {"seconds": durations, "median_seconds": median(durations),
                               "questions_per_second": 352 / median(durations)}
                        for arm, durations in raw.items()}
    write(output, report)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cpu-fixture", action="store_true")
    args = parser.parse_args()
    os.environ["DEVELOPMENT"] = "0"
    torch.set_num_threads(4 if args.cpu_fixture else 1)
    if not args.cpu_fixture and (torch.cuda.device_count() != 1 or "A100" not in torch.cuda.get_device_name()):
        parser.error("exactly one A100 is required")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[2]
    with TemporaryDirectory(dir=args.output.parent, prefix="stock-") as tmp:
        stock_path = Path(tmp) / "core.py"
        stock_path.write_bytes(subprocess.check_output(["git", "show", f"{MASTER}:src/gpt_lab/evaluate/core.py"],
                                                       cwd=repo))
        spec = importlib.util.spec_from_file_location("pinned_stock_core", stock_path)
        stock = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(stock)

        device = torch.device("cpu" if args.cpu_fixture else "cuda")
        model, tokenizer = load_scoring_model(SimpleNamespace(hf_model=args.model, hf_revision=REVISION), device)
        report = {"device": str(device) if device.type == "cpu" else torch.cuda.get_device_name(),
                  "torch": torch.__version__, "dtype": "bfloat16", "stock_sha": MASTER,
                  "packed_sha": PACKED, "model_revision": REVISION, "questions": 352, "max_context": 2048,
                  "prefix_scorer_sha256": hashlib.sha256(Path(__file__).with_name("prefix_only.py").read_bytes()).hexdigest()}
        with torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext():
            report["fixtures"] = fixture(stock, model, tokenizer, device)
            write(args.output, report)
            if not args.cpu_fixture:
                benchmark(stock, model, tokenizer, device, report, args.output)


if __name__ == "__main__":
    main()
