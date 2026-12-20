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
    import pytest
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
