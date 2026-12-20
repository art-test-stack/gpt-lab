# Tokenizer scaling

Run these commands from the repository root.

```bash
uv run --locked --extra cpu python -m experiments.20261220-tokenizer-scaling.tokenizer_scaling \
  --num-procs 2 --vocab-sizes 20000,50000 --pat-strs gpt2,cl100k_base \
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

To opt in to Python BPE, run a small sweep first. Hugging Face remains the
default. Baselines and evaluation still require downloads or a populated cache.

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
