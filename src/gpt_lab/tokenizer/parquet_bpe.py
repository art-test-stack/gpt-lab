"""Byte BPE trainers for Parquet scaling experiments."""

from collections import Counter
from itertools import chain, pairwise
from pathlib import Path
from struct import Struct
from tempfile import TemporaryDirectory

import tiktoken

from .counts import aggregate_counts, count_pretokens, read_counts

_PAIR = Struct(">II")
_MAX_PAIRS = 500_000


def _pair_batches(words, encoder):
    counts = Counter()
    for word, frequency in read_counts(words):
        # Apply the learned ranks within this one pretoken, without splitting again.
        ids = encoder._encode_single_piece(word)
        for left, right in pairwise(ids):
            counts[_PAIR.pack(left, right)] += frequency
            if len(counts) >= _MAX_PAIRS:
                yield counts
                counts = Counter()
    if counts:
        yield counts


def _best_pair(words, ranks):
    encoder = tiktoken.Encoding(
        name="bpe-training", pat_str=r".+", mergeable_ranks=ranks, special_tokens={}
    )
    batches = _pair_batches(words, encoder)
    first = next(batches, None)
    if first is None:
        raise ValueError(f"No more pairs available after {len(ranks)} byte tokens")
    # Break frequency ties by ascending token IDs, independent of file or worker order.
    if len(first) < _MAX_PAIRS:
        return min(first, key=lambda pair: (-first[pair], pair))
    with TemporaryDirectory(dir=words.parent) as scratch:
        path = aggregate_counts(chain([first], batches), Path(scratch))
        return min(read_counts(path), key=lambda row: (-row[1], row[0]))[0]


def _shards(words):
    """Bound each shard by the original byte count, except for a single long word."""
    batch = []
    size = 0
    for word, count in read_counts(words):
        if batch and size + len(word) > 32768:
            yield batch
            batch = []
            size = 0
        batch.append((word, count))
        size += len(word)
    if batch:
        yield batch


def train_bpe(texts, pattern, vocab_size, workers, *, rust_cache_mib=None):
    if vocab_size < 256:
        raise ValueError("Byte BPE requires 256 tokens in addition to special tokens")
    if rust_cache_mib is not None:
        try:
            import gpt_lab_rust_bpe
        except ModuleNotFoundError as exc:
            raise ImportError("Install the rust-bpe extra to use --trainer rbpe") from exc
    tokens = [bytes([i]) for i in range(256)]
    ranks = {word: i for i, word in enumerate(tokens)}
    with TemporaryDirectory(prefix="gpt-lab-bpe-") as scratch:
        words = count_pretokens(texts, pattern, workers, Path(scratch))
        if rust_cache_mib is None:
            merges = (_PAIR.unpack(_best_pair(words, ranks)) for _ in range(vocab_size - 256))
        else:
            merges = gpt_lab_rust_bpe.train_bpe(
                _shards(words), Path(scratch) / "index.redb", vocab_size, rust_cache_mib * 1024**2
            )
        for left, right in merges:
            merged = tokens[left] + tokens[right]
            if merged in ranks:
                raise ValueError("BPE merge produced a duplicate token")
            ranks[merged] = len(tokens)
            tokens.append(merged)
    return ranks


def require_gigatoken():
    import inspect

    try:
        import gigatoken
    except ModuleNotFoundError as exc:
        raise ImportError("Install --extra gigatoken to train on Parquet with Gigatoken") from exc
    if "max_bytes" not in inspect.signature(gigatoken.train_bpe).parameters:
        raise ImportError("Use --extra gigatoken for the pinned fork with max_bytes support")
    return gigatoken


def train_gigatoken(path: Path, pattern: str, vocab_size: int, max_bytes: int):
    from .corpus import parquet_paths

    if vocab_size < 256:
        raise ValueError("Byte BPE requires 256 tokens in addition to special tokens")
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    gigatoken = require_gigatoken()
    vocab, _ = gigatoken.train_bpe(
        gigatoken.ParquetFileSource(parquet_paths(path)),
        vocab_size,
        [],
        tie_breaking="raw_token_ids",
        pat_str=pattern,
        max_bytes=max_bytes,
    )
    ranks = {word: rank for rank, word in vocab.items()}
    if len(ranks) != vocab_size:
        raise ValueError(f"Gigatoken learned {len(ranks)} of {vocab_size} requested byte tokens")
    return ranks
