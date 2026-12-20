"""Exact byte BPE over weighted pretokens, without an in-memory position index."""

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


def train_bpe(texts, pattern, vocab_size, workers):
    if vocab_size < 256:
        raise ValueError("Byte BPE requires 256 tokens in addition to special tokens")
    tokens = [bytes([i]) for i in range(256)]
    ranks = {word: i for i, word in enumerate(tokens)}
    with TemporaryDirectory(prefix="gpt-lab-bpe-") as scratch:
        words = count_pretokens(texts, pattern, workers, Path(scratch))
        while len(tokens) < vocab_size:
            left, right = _PAIR.unpack(_best_pair(words, ranks))
            merged = tokens[left] + tokens[right]
            if merged in ranks:
                raise ValueError("BPE merge produced a duplicate token")
            ranks[merged] = len(tokens)
            tokens.append(merged)
    return ranks
