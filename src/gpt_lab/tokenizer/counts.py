"""Exact pretoken counts using worker-local sorted runs and an external merge."""

import heapq
import multiprocessing as mp
from collections import Counter, deque
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from itertools import batched, groupby
from operator import itemgetter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import regex

_BATCH_BYTES = 4 * 1024**2
_BATCH_ROWS = 8192
_FAN_IN = 16
_SCHEMA = pa.schema([("word", pa.binary()), ("count", pa.int64())])


def _batches(texts):
    # Keep documents intact so a batch boundary cannot change a regex match.
    batch = []
    size = 0
    for text in texts:
        n = len(text.encode("utf-8"))
        if batch and (size + n > _BATCH_BYTES or len(batch) >= _BATCH_ROWS):
            yield batch
            batch = []
            size = 0
        batch.append(text)
        size += n
    if batch:
        yield batch


def _write(path, rows):
    with pq.ParquetWriter(path, _SCHEMA, use_dictionary=False) as writer:
        words, counts = [], []
        size = 0
        for word, count in rows:
            words.append(word)
            counts.append(count)
            size += len(word)
            if len(words) >= _BATCH_ROWS or size >= _BATCH_BYTES:
                writer.write_table(pa.table([words, counts], schema=_SCHEMA))
                words, counts = [], []
                size = 0
        if words:
            writer.write_table(pa.table([words, counts], schema=_SCHEMA))


def _count(texts, pattern):
    split = regex.compile(pattern)
    counts = Counter()
    for text in texts:
        end = 0
        for match in split.finditer(text):
            # Preserve unmatched spans just like Split(behavior="isolated").
            if match.start() > end:
                counts[text[end:match.start()].encode()] += 1
            if match.end() > match.start():
                counts[match.group().encode()] += 1
            end = match.end()
        if end < len(text):
            counts[text[end:].encode()] += 1
    return counts


def _spill(counts, path):
    _write(path, ((word, counts[word]) for word in sorted(counts)))


def _count_and_spill(texts, pattern, path):
    _spill(_count(texts, pattern), path)


def read_counts(path: Path):
    with pq.ParquetFile(path) as source:
        # Our writer bounds each row group by size. Avoid combining large ones.
        for index in range(source.num_row_groups):
            batch = source.read_row_group(index, use_threads=False)
            yield from zip(batch.column(0).to_pylist(), batch.column(1).to_pylist())


def _merge(paths, output):
    rows = heapq.merge(*map(read_counts, paths))
    groups = groupby(rows, key=itemgetter(0))
    _write(output, ((word, sum(n for _, n in group)) for word, group in groups))
    for path in paths:
        path.unlink()


def _finish(directory, num_runs):
    if not num_runs:
        raise ValueError("No count batches supplied")
    level = 0
    while num_runs > 1:
        paths = (directory / f"{level}-{i}.parquet" for i in range(num_runs))
        for index, group in enumerate(batched(paths, _FAN_IN)):
            _merge(group, directory / f"{level + 1}-{index}.parquet")
        num_runs = (num_runs + _FAN_IN - 1) // _FAN_IN
        level += 1
    return directory / f"{level}-0.parquet"


def aggregate_counts(counts: Iterable[Counter[bytes]], directory: Path) -> Path:
    """Combine batches in an empty scratch directory, sorted by binary key."""
    num_runs = 0
    for batch in counts:
        _spill(batch, directory / f"0-{num_runs}.parquet")
        num_runs += 1
    return _finish(directory, num_runs)


def count_pretokens(texts: Iterable[str], pattern: str, workers: int, directory: Path) -> Path:
    """Return a sorted, unique (word, count) Parquet file in an empty scratch directory."""
    if workers < 1:
        raise ValueError("workers must be positive")
    batches = _batches(texts)
    if workers == 1:
        return aggregate_counts((_count(batch, pattern) for batch in batches), directory)

    # Spill in each worker so only the input batch crosses process boundaries.
    num_runs = 0
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        pending = deque()
        for batch in batches:
            if len(pending) >= 2 * workers:
                pending.popleft().result()
            path = directory / f"0-{num_runs}.parquet"
            pending.append(pool.submit(_count_and_spill, batch, pattern, path))
            num_runs += 1
        for future in pending:
            future.result()
    return _finish(directory, num_runs)
