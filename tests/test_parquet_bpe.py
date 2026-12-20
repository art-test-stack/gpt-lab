import pytest

from gpt_lab.tokenizer import Tokenizer, TokenizerConfig
from gpt_lab.tokenizer import counts, parquet_bpe
from gpt_lab.utils.schemas import TokenizerTrainerConfig


def train(texts, source, merges):
    config = TokenizerConfig(
        pat_str="gpt2",
        trainer=TokenizerTrainerConfig(source=source, to_save=False, show_progress=False),
    )
    config.vocab_size = 256 + len(config.special_tokens.list()) + merges
    return Tokenizer.train_from_iterator(iter(texts), config)


def test_weighted_merges_survive_spill(monkeypatch):
    # The first pair overlaps itself. Its weighted count exceeds the count of ab.
    texts = ["aaa"] * 3 + ["ab"] * 5
    normal = train(texts, "bpe", 3)
    monkeypatch.setattr(parquet_bpe, "_MAX_PAIRS", 1)
    spilled = train(reversed(texts), "bpe", 3)
    assert normal.mergeable_ranks == spilled.mergeable_ranks
    assert list(normal.mergeable_ranks)[256:] == [b"aa", b"ab", b"aaa"]


def test_bytelevel_export_matches_python_without_ties():
    texts = ["é"] * 5 + ["\n\n"] * 3 + ["xx"]
    reference = train(texts, "huggingface", 3)
    actual = train(texts, "bpe", 3)
    assert reference.mergeable_ranks == actual.mergeable_ranks
    assert actual.decode(actual.encode("é\n\nxx🙂")) == "é\n\nxx🙂"


def test_parallel_external_merge(tmp_path, monkeypatch):
    monkeypatch.setattr(counts, "_BATCH_ROWS", 1)
    monkeypatch.setattr(counts, "_FAN_IN", 2)
    texts = ["a b", "a", "é", "a b", "é"]
    path = counts.count_pretokens(texts, r" ?\w+", 2, tmp_path)
    assert list(counts.read_counts(path)) == [(b" b", 2), (b"a", 3), ("é".encode(), 2)]


def test_nested_parquet_prefixes(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from gpt_lab.tokenizer.corpus import parquet_prefix

    docs = ["é", "a\nb", "last"]
    single = tmp_path / "all.parquet"
    pq.write_table(pa.table({"text": docs}), single)
    shards = tmp_path / "shards"
    shards.mkdir()
    for i in (2, 1, 0):
        pq.write_table(pa.table({"text": [docs[i]]}), shards / f"{i}.parquet")

    for path in (single, shards):
        assert list(parquet_prefix(path, 2)) == docs[:1]
        assert list(parquet_prefix(path, 4)) == docs[:2]
        assert list(parquet_prefix(path, 9)) == docs
        with pytest.raises(ValueError, match="only 9 available"):
            list(parquet_prefix(path, 10))


def test_rust_matches_python_merge_order():
    pytest.importorskip("gpt_lab_rust_bpe")
    docs = ["banana bandana apple", "aaa aaaaa ab abab", "Hello  world!", "\n\n",
            "café 日本語 🙂", "I'd test this 12345.", "def foo(x): return x + 1",
            "مرحبا hello", "antidisestablishmentarianism"] * 3
    expected = train(docs, "bpe", 64)
    actual = train(docs, "rbpe", 64)
    assert actual.mergeable_ranks == expected.mergeable_ranks


def test_rust_finishes_winning_pair_across_shards_and_commits(tmp_path):
    native = pytest.importorskip("gpt_lab_rust_bpe")
    # After the first shard, the runner-up outweighs the remaining aa
    # postings. Finish aa before choosing again. Counts exceed 32 bits.
    weight = 2**32
    shards = [
        [(b"aa" + i.to_bytes(2, "big"), weight) for i in range(8192)],
        [(b"aaa", 1024 * weight), (b"bb", 2049 * weight)],
    ]
    merges = native.train_bpe(shards, tmp_path / "index.redb", 259, 2**20)
    assert merges == [(97, 97), (98, 98), (256, 97)]


@pytest.mark.parametrize("pattern", ["gpt2", "gpt4", "punct", "nanochat", "cl100k_base", "o200k_base"])
def test_gigatoken_matches_nested_python_prefix(tmp_path, pattern):
    pytest.importorskip("gigatoken")
    import pyarrow as pa
    import pyarrow.parquet as pq
    from gpt_lab.tokenizer.corpus import parquet_prefix

    first = "We're 123456789!\n café 中文 abcdefghijklmnopqrstuvwxyz"
    second = "éé " + "zzzzzz " * 20
    pq.write_table(pa.table({"text": [second, "xxxxxxxx " * 100]}), tmp_path / "b.parquet")
    pq.write_table(pa.table({"text": [first]}), tmp_path / "a.parquet")
    for budget in (len(first.encode()), len(first.encode()) + 1):
        config = TokenizerConfig(
            pat_str=pattern, vocab_size=273,
            trainer=TokenizerTrainerConfig(
                source="gigatoken", dircorpus=tmp_path, max_bytes=budget, to_save=False,
            ),
        )
        expected = parquet_bpe.train_bpe(
            parquet_prefix(tmp_path, budget), config.pat_str, 272, 1,
        )
        actual = Tokenizer.train_from_parquet(config)
        assert actual.mergeable_ranks == expected
        assert actual.decode(actual.encode(first + second)) == first + second


def test_gigatoken_rejects_unattainable_vocabulary(tmp_path):
    pytest.importorskip("gigatoken")
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "short.parquet"
    pq.write_table(pa.table({"text": ["abc", "bc"]}), path)
    with pytest.raises(ValueError, match="learned 258 of 259"):
        parquet_bpe.train_gigatoken(path, r"\w+", 259, max_bytes=3)
