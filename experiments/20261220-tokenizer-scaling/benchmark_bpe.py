"""Measure one trainer per process on the same prepared 256 MiB text-only Parquet file."""

import argparse
import resource
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trainer", choices=("gigatoken", "rbpe"))
    parser.add_argument("parquet", type=Path)
    parser.add_argument("--cache-mib", type=int, default=256)
    args = parser.parse_args()
    size = 50_000  # Mergeable tokens only, excluding the framework's special tokens.
    if args.trainer == "gigatoken":
        import gigatoken

        start = time.perf_counter()
        vocab, merges = gigatoken.train_bpe(args.parquet, size, [], tie_breaking="raw_token_ids")
        assert len(vocab) == size and len(merges) == size - 256
    else:
        from gpt_lab.tokenizer import Tokenizer, TokenizerConfig
        from gpt_lab.tokenizer.corpus import parquet_prefix
        from gpt_lab.utils.schemas import TokenizerTrainerConfig

        config = TokenizerConfig(
            pat_str="gpt2",
            trainer=TokenizerTrainerConfig(
                source="rbpe", num_proc=1, cache_mib=args.cache_mib, to_save=False,
            ),
        )
        config.vocab_size = size + len(config.special_tokens.list())
        start = time.perf_counter()
        tokenizer = Tokenizer.train_from_iterator(parquet_prefix(args.parquet, 256 * 1024**2), config)
        assert len(tokenizer.mergeable_ranks) == size

    elapsed = time.perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mib = rss / (1024**2 if sys.platform == "darwin" else 1024)
    print(f"{args.trainer}  {elapsed:.2f} s  {mib:.1f} MiB peak RSS")


if __name__ == "__main__":
    main()
