"""Export the per-dataset figures from scaling_tok_v3.ipynb for a trusted sweep."""

import argparse
import pickle
import warnings
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

import matplotlib.pyplot as plt
import numpy as np


MARKERS = {
    "pat_str-gpt2": ".", "pat_str-gpt4": "1", "pat_str-punct": "*",
    "pat_str-cl100k_base": "+", "pat_str-o200k_base": "x",
}
# With v2 metrics, compression_ratio is already total tokens / total characters.
PLOTS = [
    ("nb_tokens_trained", "compression_ratio", "Compression Ratio (# tokens / # chars)"),
    ("nb_bytes_trained", "tokens_per_bytes", "Compression Ratio (# tokens / # bytes)"),
    ("max_bytes", "compression_ratio", "Compression Ratio"),
    ("nb_bytes_trained", "nb_char_by_token_avg", "Average Characters per Token"),
    ("nb_bytes_trained", "unused_token_ratio", "Unused Token Ratio"),
]


def load_results(directory):
    runs = []
    for path in sorted(directory.glob("*.pkl")):
        with path.open("rb") as handle:
            run = pickle.load(handle)
        if not isinstance(run, dict) or run.get("metrics_version") != 2:
            raise ValueError(f"{path} requires a fresh metrics-v2 sweep")
        runs.append(run)
    if not any("baseline" not in run for run in runs):
        raise ValueError(f"No trained tokenizers in {directory}")
    return sorted(runs, key=lambda r: ("baseline" not in r, r["vocab_size"], r["pattern"]))


def plot_dataset(dataset, runs, axis, metric, ylabel):
    series = defaultdict(list)
    for run in runs:
        series[run.get("baseline"), run["vocab_size"], run["pattern"]].append(run)
    xs = [r[axis] for r in runs if "baseline" not in r]
    fig, ax = plt.subplots()
    colors = plt.cm.hsv(np.linspace(0, 1, len(series)))
    for color, ((baseline, size, pattern), group) in zip(colors, series.items()):
        if not baseline:
            group.sort(key=lambda r: r[axis])
        values = [r["evaluation"][dataset] for r in group]
        if metric == "unused_token_ratio":
            y = [(size - v["nb_unique_tokens"]) / size for v in values]
        else:
            y = [v[metric] for v in values]
        if baseline:
            ax.hlines(y, min(xs) / 1.5, max(xs) * 1.5, label=baseline, color=color, linestyle="dashed")
        else:
            vocab = f"{size // 1000}k" if size % 1000 == 0 else str(size)
            ax.plot([r[axis] for r in group], y, MARKERS.get(pattern, "x") + "-",
                    label=f"{vocab}-{pattern}", color=color, markeredgewidth=2)
    ax.set_title(f"Dataset: {dataset!r}")
    ax.set_xlabel(axis)
    ax.set_ylabel(ylabel)
    ax.set_xscale("log")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), ncol=3)
    return fig


def export(directory):
    runs = load_results(directory)
    output = directory / "plots"
    output.mkdir(exist_ok=True)
    by_dataset = defaultdict(list)
    for run in runs:
        for dataset in run["evaluation"]:
            by_dataset[dataset].append(run)

    for dataset, group in by_dataset.items():
        if all("baseline" in r for r in group):
            continue
        for axis, metric, ylabel in PLOTS:
            if metric == "unused_token_ratio" and any(
                "nb_unique_tokens" not in r["evaluation"][dataset] for r in group
            ):
                warnings.warn(f"Skipping unused token ratio for {dataset}: missing nb_unique_tokens")
                continue
            fig = plot_dataset(dataset, group, axis, metric, ylabel)
            filename = f"{quote(dataset, safe='')}-{metric}-vs-{axis}.pdf"
            fig.savefig(output / filename, bbox_inches="tight")
            plt.close(fig)

    trained = [r for r in runs if "baseline" not in r]
    fig, ax = plt.subplots()
    ax.set_title("Tokenizer Corpus Scaling: Nb bytes trained vs. max bytes")
    ax.plot([r["max_bytes"] for r in trained], [r["nb_bytes_trained"] for r in trained],
            "o", color="blue", markeredgewidth=2)
    ax.set_xlabel("max_bytes")
    ax.set_ylabel("nb_bytes_trained")
    fig.savefig(output / "corpus_bytes.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True, help="Trusted directory of metrics-v2 pickles")
    args = parser.parse_args()
    try:
        export(args.result_dir)
    except (OSError, ValueError, EOFError, pickle.UnpicklingError) as exc:
        parser.error(str(exc))
