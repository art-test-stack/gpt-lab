"""Compare CORE scoring against stock master on the pinned SmolLM2 BF16 slice."""
import argparse
from contextlib import nullcontext
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
from statistics import median
import struct
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from gpt_lab.evaluate import core


STOCK = "ff96e2cd4db79ffc61cadaca5af5ca9d2fdddb06"
MODEL = "HuggingFaceTB/SmolLM2-360M"
REVISION = "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"
FIXTURE_IDS = (1, 13, 5, 6, 7, 8, 3, 4)
TASK_LIMIT = 16
BATCH_SIZE = 8
REPO = Path(__file__).resolve().parents[2]


class Scorer(torch.nn.Module):
    """Adapt the causal LM to CORE's pre-shifted targets."""
    max_seq_len = 2048

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward_logits(self, input_ids):
        return self.model(input_ids=input_ids, use_cache=False).logits

    @staticmethod
    def loss_from_logits(logits, labels, reduction):
        return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1),
                               ignore_index=-1, reduction=reduction)

    def forward(self, input_ids, labels, reduction):
        logits = self.forward_logits(input_ids)
        return SimpleNamespace(logits=logits, loss=self.loss_from_logits(logits, labels, reduction))


class Tokenizer:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)

    def get_bos_token_id(self):
        return self.tokenizer.bos_token_id

    def __call__(self, texts, *, prepend):
        rows = self.tokenizer(texts, add_special_tokens=False)["input_ids"]
        return [[prepend, *tokens] for tokens in rows]


def load_stock(directory):
    path = Path(directory) / "stock_core.py"
    path.write_bytes(subprocess.check_output(["git", "show", f"{STOCK}:src/gpt_lab/evaluate/core.py"], cwd=REPO))
    spec = importlib.util.spec_from_file_location("stock_core", path)
    stock = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stock)
    return stock


def multiple_choice_tasks(only_fixture):
    # Use the same shuffle-before-truncation as evaluate_core, including for few-shot examples.
    root = core.DATA_DIR / "core"
    bundle = root / "eval_bundle"
    if not bundle.exists():
        root.mkdir(parents=True, exist_ok=True)
        core.download_file_with_lock(core.EVAL_BUNDLE_URL, "eval_bundle.zip", postprocess_fn=core.place_eval_bundle)
    for task in yaml.safe_load((bundle / "core.yaml").read_text())["icl_tasks"]:
        if task["icl_task_type"] != "multiple_choice" or (only_fixture and task["label"] != "commonsense_qa"):
            continue
        with (bundle / "eval_data" / task["dataset_uri"]).open() as source:
            data = [json.loads(line) for line in source]
        random.Random(1337).shuffle(data)
        meta = dict(task_type="multiple_choice", num_fewshot=task["num_fewshot"][0],
                    continuation_delimiter=task.get("continuation_delimiter", " "), dataset_uri=task["dataset_uri"])
        yield task["label"], data[:TASK_LIMIT], meta


def stock_nll(stock, model, prepared, pad, device):
    rows, starts, ends = prepared
    losses, _ = stock.forward_model(model, stock.stack_sequences(rows, pad).to(device))
    return [losses[i, start - 1:end - 1].mean().item() for i, (start, end) in enumerate(zip(starts, ends))]


def compare_batch(model, batch, indices, references, pad, device, width=None):
    outputs = core.score_prefix_batch(model, batch, pad, device, padded_width=width)
    records = []
    for idx, question, reference, (candidate, winner, routed) in zip(indices, batch, references, outputs, strict=True):
        changed = [i for i, (a, b) in enumerate(zip(reference, candidate, strict=True))
                   if struct.pack("!d", a) != struct.pack("!d", b)]
        if routed != (core.single_token_choices(question) is not None):
            raise AssertionError(f"Unexpected route for question {idx}")
        records.append(dict(index=idx, prefix_only=routed, stock_nll=reference, candidate_nll=candidate,
                            stock_winner=reference.index(min(reference)), candidate_winner=winner,
                            changed_options=changed))
    return records


def eight_question_fixture(stock, model, prepared, pad, device, trace):
    originals = [prepared[i] for i in FIXTURE_IDS]
    assert all(core.single_token_choices(question) is not None for question in originals)
    mixed = originals.copy()
    pos = FIXTURE_IDS.index(6)
    rows, starts, ends = originals[pos]
    rows, ends = [row.copy() for row in rows], ends.copy()
    rows[1].append(rows[3][-1])
    ends[1] += 1
    mixed[pos] = rows, starts, ends
    assert core.single_token_choices(mixed[pos]) is None
    reference = [stock_nll(stock, model, question, pad, device) for question in originals]
    mixed_reference = reference.copy()
    mixed_reference[pos] = stock_nll(stock, model, mixed[pos], pad, device)
    fixture = {}
    for name, batch in (("original", originals), ("with_two_token_choice", mixed)):
        for width in (None, 1024):
            records = compare_batch(model, batch, FIXTURE_IDS, reference if name == "original" else mixed_reference,
                                    pad, device, width)
            if trace and name == "original":
                from prefix_trace import trace_mismatch

                first = next((i for i, row in enumerate(records) if row["changed_options"]), None)
                if first is not None:
                    records[first]["trace"] = trace_mismatch(stock, model, batch, first,
                                                             records[first]["changed_options"][0], pad, device, width)
            q6 = records[pos]
            q6["stock_B_minus_D_nats"] = q6["stock_nll"][1] - q6["stock_nll"][3]
            q6["candidate_B_minus_D_nats"] = q6["candidate_nll"][1] - q6["candidate_nll"][3]
            fixture[f"{name}_{width or 'tight'}"] = records
    return fixture


def audit(stock, model, tokenizer, device, fixture_only, trace):
    tasks, fixture, slice_trace = {}, None, None
    pad = tokenizer.get_bos_token_id()
    for name, data, meta in multiple_choice_tasks(fixture_only):
        prepared = [core.prepare_example(i, tokenizer, data, meta, model.max_seq_len) for i in range(len(data))]
        if name == "commonsense_qa":
            fixture = eight_question_fixture(stock, model, prepared, pad, device, trace)
        if not fixture_only:
            records = []
            for i in range(0, len(data), BATCH_SIZE):
                indices = range(i, min(i + BATCH_SIZE, len(data)))
                batch = prepared[indices.start:indices.stop]
                references = [stock_nll(stock, model, question, pad, device) for question in batch]
                batch_rows = compare_batch(model, batch, indices, references, pad, device)
                if trace and slice_trace is None:
                    from prefix_trace import trace_mismatch

                    first = next((j for j, row in enumerate(batch_rows) if row["prefix_only"] and row["changed_options"]), None)
                    if first is not None:
                        row = batch_rows[first]
                        details = trace_mismatch(stock, model, batch, first, row["changed_options"][0], pad, device)
                        slice_trace = {"task": name, "index": row["index"], **details}
                records.extend(batch_rows)
            tasks[name] = records
    if fixture is None:
        raise ValueError("CommonsenseQA missing from the CORE bundle")
    all_records = [row for records in fixture.values() for row in records]
    all_records.extend(row for records in tasks.values() for row in records)
    fallback_changes = [row for row in all_records if not row["prefix_only"]
                        and (row["changed_options"] or row["candidate_winner"] != row["stock_winner"])]
    report = {"fixture": fixture, "fallback_checks_with_drift": len(fallback_changes)}
    if slice_trace is not None:
        report["first_slice_failure_trace"] = slice_trace
    if not fixture_only:
        rows = [row for records in tasks.values() for row in records]
        report["multiple_choice_audit"] = {
            "questions": len(rows), "eligible": sum(row["prefix_only"] for row in rows),
            "options": sum(len(row["stock_nll"]) for row in rows),
            "nll_mismatches": sum(len(row["changed_options"]) for row in rows),
            "winner_flips": sum(row["stock_winner"] != row["candidate_winner"] for row in rows),
            "by_task": tasks,
        }
    return report


def measure(stock, model, tokenizer, device, compare, repeats):
    def run(arm):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        if arm == "stock":
            scores = stock.evaluate_core(model, tokenizer, device, max_per_task=TASK_LIMIT)
        else:
            scores = core.evaluate_core(model, tokenizer, device, max_per_task=TASK_LIMIT,
                                        prefix_only=True, prefix_batch_size=BATCH_SIZE)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return perf_counter() - start, scores

    arms = ["stock", "prefix_only"] if compare else ["stock"]
    times, results = {}, {}
    for arm in arms:
        _, scores = run(arm)
        counts = [task["num_examples"] for task in scores["all_core_results"].values()]
        if counts != [TASK_LIMIT] * 22:
            raise ValueError(f"Expected 16 examples each on 22 tasks, got {counts}")
        times[arm] = []
        results[arm] = {"accuracy": scores["core/accuracy"], "centered_core": scores["core/core"],
                        "task_accuracies": {k: v["accuracy"] for k, v in scores["all_core_results"].items()}}
    for i in range(repeats):
        for arm in (arms if i % 2 == 0 else reversed(arms)):
            seconds, _ = run(arm)
            times[arm].append(seconds)
    for arm in arms:
        results[arm].update(seconds=times[arm], median_seconds=median(times[arm]),
                            questions_per_second=sum(counts) / median(times[arm]))
    if compare:
        results["median_paired_speedup"] = median(a / b for a, b in zip(times["stock"], times["prefix_only"]))
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix-only", action="store_true", help="Audit and time prefix-only scoring alongside stock")
    parser.add_argument("--fixture-only", action="store_true", help="Run only the eight-question parity fixtures")
    parser.add_argument("--trace", action="store_true", help="Trace the first original fixture mismatch at each width")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--repeats", type=int, default=3, help="Warmed, alternating timing pairs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or ((args.fixture_only or args.trace) and not args.prefix_only):
        parser.error("repeats must be positive, and --fixture-only or --trace requires --prefix-only")
    os.environ["DEVELOPMENT"] = "0"
    device = torch.device(args.device)
    torch.set_num_threads(4 if device.type == "cpu" else 1)
    model = Scorer(AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16,
                                                         attn_implementation="sdpa", use_safetensors=True)).eval().to(device)
    tokenizer = Tokenizer()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    candidate_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    report = dict(model=MODEL, revision=REVISION, candidate_sha=candidate_sha, stock_sha=STOCK,
                  candidate_core_sha256=hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),
                  torch=str(torch.__version__), device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                  dtype="bfloat16", context=model.max_seq_len, batch_size=BATCH_SIZE, max_per_task=TASK_LIMIT)
    with TemporaryDirectory() as directory, (torch.autocast("cuda", dtype=torch.bfloat16)
                                            if device.type == "cuda" else nullcontext()):
        stock = load_stock(directory)
        if args.prefix_only:
            report.update(audit(stock, model, tokenizer, device, args.fixture_only, args.trace))
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            if report["fallback_checks_with_drift"]:
                raise RuntimeError(f"Stock fallback changed an output. See {args.output}")
        if not args.fixture_only:
            report["timing"] = measure(stock, model, tokenizer, device, args.prefix_only, args.repeats)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
