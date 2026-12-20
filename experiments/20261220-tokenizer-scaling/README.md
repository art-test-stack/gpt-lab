# Tokenizer scaling

## Gigatoken on local Parquet

New sweeps default to Gigatoken. Run from the repository root with Python 3.12
and a nightly Rust toolchain for the first build. The optional `gigatoken` extra
pins [the fork](https://github.com/art-test-stack/gigatoken/commit/b0feb4756633dc23be22be696ebbe13ece81d2b3).
Normal installs do not build it.

```bash
RAYON_NUM_THREADS=4 uv run --locked --extra cpu --extra gigatoken --no-group rust-dataloader \
  python -m experiments.20261220-tokenizer-scaling.tokenizer_scaling \
  --corpus-dir ./shards --vocab-sizes 20000,50000 --pat-strs gpt2,cl100k_base \
  --corpus-sizes-gb 0.1,0.5 --result-dir ./parquet-results
```

Supply one Parquet file or a directory of lexically sorted `*.parquet` files
with non-null strings in `text`. Keep file and row order stable across runs.
For each size, Gigatoken reads from the beginning and includes the entire row
that reaches the UTF-8 byte budget. The runner records the actual size in
`nb_bytes_trained`. Insufficient input fails the fit. Resume with the same
extra and `--resume --result-dir ./parquet-results` to reuse the saved trainer.

One fit runs at a time. Rust counts selected documents in parallel within
each batch. Set `RAYON_NUM_THREADS` before launch to control parallelism.
The global pretoken and pair indexes stay in RAM. The byte budget controls
training volume, and memory use depends on corpus diversity. A fit fails if
the selected rows cannot supply enough merges for the vocabulary. For disk-backed
training use `--trainer rbpe`. Baselines and evaluation require downloads or
a populated cache.

## Hugging Face with a generated corpus

```bash
uv run --locked --extra cpu python -m experiments.20261220-tokenizer-scaling.tokenizer_scaling \
  --trainer huggingface --num-procs 2 --vocab-sizes 20000,50000 --pat-strs gpt2,cl100k_base \
  --corpus-sizes-gb 0.1,0.5 --write-corpus --result-dir ./scaling-results
```

Downloads training/evaluation data and baselines. New sweeps require
`--corpus-sizes-gb` (GiB). `--resume --result-dir ./scaling-results` restores saved
sweep settings and skips completed `.pkl` results; otherwise existing results are
backed up to a numbered sibling. `--corpus-dir` overrides
`<cache>/data/corpus/<result-directory-name>`, where the cache root is
`GPTLAB_CACHE_DIR` (default: `~/.cache/gpt_lab`). `--compare-truncated-baselines`
enables comparison; `--board` is unused. Training/evaluation sources may overlap;
check before claiming held-out performance.

Metrics version 2 uses whole-corpus tokens per UTF-8 byte, tokens per
character (`compression_ratio`), characters per token and Rényi entropy from
observed token frequencies. Efficiency divides entropy by the natural log of
the number of observed token types and is zero for a single type.
Accuracy is the fraction of nonblank documents that round-trip exactly.
Legacy metrics cannot be resumed. Start a fresh result directory and rerun
both baselines and trained tokenizers.

## Python BPE reference on local Parquet

To opt in to Python BPE, run a small sweep first. Baselines and evaluation still require downloads or a populated cache.

```bash
uv run --locked --extra cpu python -m experiments.20261220-tokenizer-scaling.tokenizer_scaling \
  --trainer bpe --corpus-dir ./shards --num-procs 2 --vocab-sizes 321,385 \
  --corpus-sizes-gb 0.001,0.01 --result-dir ./parquet-results
```

The runner trains one configuration at a time and saves each result immediately.
`--num-procs` controls counting workers within that fit. Resume reads the saved
trainer. Keep input files unchanged during the sweep and on resume.

Use a file or directory of Parquet shards with a
non-null string column named `text`. Keep shard names and row order stable.
The reader includes the entire row reaching each UTF-8 byte budget and raises
if the input runs out. Append new shards after existing names in lexical order.

For an offline check without evaluation, use the package directly.

```python
from pathlib import Path
from gpt_lab.tokenizer import Tokenizer, TokenizerConfig
from gpt_lab.tokenizer.corpus import parquet_prefix
from gpt_lab.utils.schemas import TokenizerTrainerConfig

config = TokenizerConfig(
    pat_str="gpt2", vocab_size=321,
    trainer=TokenizerTrainerConfig(source="bpe", num_proc=1, to_save=False),
)
tokenizer = Tokenizer.train_from_iterator(parquet_prefix(Path("shards"), 2**20), config)
```

Workers count batches of up to 4 MiB or 8192 rows and spill sorted counts to
temporary Parquet files. Set `TMPDIR` to a volume with ample free space.
Individual documents stay intact. Peak memory also depends on row sizes,
Arrow buffers, worker count and vocabulary. Use one worker initially.
Each merge scans the distinct weighted pretokens and spills large pair maps.
Ties favor the lowest pair of token IDs, which can differ from Hugging Face.
Start with small vocabularies. A 50k vocabulary with one special token requires
49,743 scans, so large sweeps need further performance work.

## Rust BPE on local Parquet

Build the optional PyO3 package with Rust 1.91 and Python 3.12. This example
excludes the unrelated default dataloader build. Use the same input layout
as the Python BPE runner above.

```bash
uv run --locked --extra cpu --extra rust-bpe --no-group rust-dataloader \
  python -m experiments.20261220-tokenizer-scaling.tokenizer_scaling \
  --trainer rbpe --corpus-dir ./shards --num-procs 1 --cache-mib 256 \
  --vocab-sizes 50000 --corpus-sizes-gb 0.25 --result-dir ./rust-results
```

The Python counting workers produce sorted, weighted pretokens once per fit.
Rust groups these into logical shards of up to 32 KiB of original word bytes,
keeping a longer word intact. One temporary redb database holds the token
sequences, pair-to-word index, weighted counts and frequency ranking. The
single writer visits only shards and words containing the winning pair.
It finishes that pair across transaction boundaries before choosing another.
Ties favor the lowest pair of token IDs. Counts include overlapping occurrences,
while replacements proceed left to right without overlap.

`--cache-mib` sets the shared database page cache (default 256 MiB).
Process memory also includes Python, Arrow, counting workers, transaction
buffers, the vocabulary and the largest individual records. Use a fast local
volume for `TMPDIR`. Resume restores the saved budget and skips completed
fits. Interrupted fits rebuild the temporary index.

### Gigatoken comparison

Run each command in a fresh process on the same local text-only Parquet file.
These historical measurements use upstream Gigatoken 0.11.0 without a byte limit. The sweep uses the pinned fork.

```bash
RAYON_NUM_THREADS=1 uv run --locked --extra cpu --no-group rust-dataloader \
  --with gigatoken==0.11.0 python -m experiments.20261220-tokenizer-scaling.benchmark_bpe gigatoken sample.parquet
uv run --locked --extra cpu --extra rust-bpe --no-group rust-dataloader \
  python -m experiments.20261220-tokenizer-scaling.benchmark_bpe rbpe sample.parquet
```

Pilot on an AMD EPYC 9V74 CPU, Linux, Python 3.12, one process, one counting
worker or one Rayon thread. The sample was the first 256 MiB of decoded UTF-8
text from FineWeb-Edu `sample/10BT/000_00000.parquet`, written as one
Snappy Parquet file with 55,225 rows. Only the benchmark cut the last document
at the byte boundary. Both trainers counted 623,245 distinct pretokens and
trained 50,000 mergeable tokens (49,744 merges). The framework also adds its
special token after training.

| Trainer | Wall time | Process peak RSS |
| --- | ---: | ---: |
| Gigatoken 0.11.0, raw token IDs | 10.19 s | 323.6 MiB |
| Rust BPE, 256 MiB redb cache | 163.22 s | 634.0 MiB |

These are single observations on a shared host. Timing includes pretokenization
and training. RSS includes each process's imports. The Rust BPE run used the
package entry point with the Parquet prefix reader and a timer around counting.
Counting took 60.36 s, leaving 102.86 s for indexing, updates and tokenizer
construction. Gigatoken reads the file natively. With four Rayon threads
Gigatoken took 7.73 s and peaked at 336.6 MiB.

Gigatoken's `raw_token_ids` option matched Python's ordered merges on a
four-way tie and 64 merges of multilingual text with code, whitespace and
repeated characters. The Rust backend matched the Python ranks on the latter
fixture. Full-vocabulary parity and the memory crossover at larger sizes
have not been established. Gigatoken was faster and used less memory here.

## Plot a sweep

From the repository root, point the standalone script at a trusted results
directory. It reads pickle files, which can run code when loaded.

```bash
uv run --locked --extra cpu --group dev python -m experiments.20261220-tokenizer-scaling.plot_scaling \
  --result-dir ./parquet-results
```

The script writes PDFs under `plots/` in that directory. It follows
`scaling_tok_v3.ipynb` with a separate figure per dataset and metric,
dashed baselines and markers for each split pattern. The corpus check
compares requested bytes with actual training bytes across the sweep.

Each evaluation records `nb_unique_tokens`, the number of distinct token IDs
seen in that dataset. The unused fraction is
`(vocab_size - nb_unique_tokens) / vocab_size`, including special tokens in
the vocabulary. If any result for a dataset lacks that count, the script
warns and skips its unused-fraction plot. Rerun those evaluations to include it.
