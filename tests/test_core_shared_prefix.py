import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from gpt_lab.evaluate import core
from gpt_lab.evaluate.shared_prefix import score_shared_prefix_logits


class LetterTokenizer:
    def get_bos_token_id(self):
        return 0

    def __call__(self, texts, *, prepend):
        return [[prepend, *(ord(char) - ord("a") + 1 for char in text)] for text in texts]


class AttentionLM:
    """Small CPU attention model with explicit positions for the packed forward."""

    def __init__(self):
        rng = torch.Generator().manual_seed(63)
        self.tokens = torch.randn(32, 8, generator=rng)
        self.positions = torch.randn(32, 8, generator=rng)
        self.head = torch.randn(8, 32, generator=rng)
        self.stock_calls = 0

    def logits(self, ids, positions, mask=None):
        x = self.tokens[ids] + self.positions[positions]
        return F.scaled_dot_product_attention(x, x, x, attn_mask=mask, is_causal=mask is None) @ self.head

    @staticmethod
    def token_loss(logits, targets):
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.flatten(), reduction="none")

    def __call__(self, ids, targets, reduction):
        assert reduction == "none"
        self.stock_calls += 1
        logits = self.logits(ids, torch.arange(ids.size(1)))
        return SimpleNamespace(logits=logits, loss=self.token_loss(logits, targets))

    def score_packed(self, plan):
        positions = torch.tensor(plan.positions)
        branch = torch.full_like(positions, -1)
        for _, option, start, length in plan.answer_table:
            branch[start:start + length] = option
        visible = (branch[None, :] == -1) | (branch[:, None] == branch[None, :])
        visible &= positions[:, None] >= positions[None, :]
        logits = self.logits(torch.tensor([plan.tokens]), positions, visible)[0]
        return score_shared_prefix_logits(plan, logits, self.token_loss)


def evaluate(item, model, task_type="multiple_choice", **kwargs):
    meta = dict(task_type=task_type, continuation_delimiter="", num_fewshot=0)
    return core.evaluate_example(0, model, LetterTokenizer(), [item], "cpu", meta, **kwargs)


def test_packed_predictors_and_option_means_match_independent_forwards():
    model = AttentionLM()
    item = dict(query="ab", choices=["c", "de", "fgh"])
    answers = [[3], [4, 5], [6, 7, 8]]
    expected_logits, expected_losses = [], []
    for answer in answers:
        row = torch.tensor([[0, 1, 2, *answer]])
        logits = model.logits(row, torch.arange(row.size(1)))[0, 2:-1]
        expected_logits.append(logits)
        expected_losses.append(model.token_loss(logits, torch.tensor(answer)))
    expected_means = torch.stack([loss.mean() for loss in expected_losses])
    item["gold"] = expected_means.argmin().item()

    def score(plan):
        assert list(plan.positions) == [0, 1, 2, 3, 3, 4, 3, 4, 5]
        logits, losses, means = model.score_packed(plan)
        for actual, expected in zip(logits, expected_logits, strict=True):
            torch.testing.assert_close(actual, expected)
        for actual, expected in zip(losses, expected_losses, strict=True):
            torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(means, expected_means)
        return means.tolist()

    assert evaluate(item, model)
    assert evaluate(item, model, shared_prefix_scorer=score)
    assert model.stock_calls == 1


@pytest.mark.parametrize(("task_type", "item", "max_length", "expected_offers"), [
    ("multiple_choice", dict(query="ab", choices=["c", "de"], gold=1), None, 1),
    ("multiple_choice", dict(query="abcd", choices=["e", "fg"], gold=1), 5, 0),
    ("schema", dict(context_options=["ab", "cd"], continuation="e", gold=1), None, 0),
    ("language_modeling", dict(context="ab", continuation="c"), None, 0),
])
def test_stock_fallback(task_type, item, max_length, expected_offers):
    model = AttentionLM()
    model.max_seq_len = max_length
    offers = []

    def decline(plan):
        offers.append(plan)
        return None

    stock = evaluate(item, model, task_type)
    assert evaluate(item, model, task_type, shared_prefix_scorer=decline) == stock
    assert model.stock_calls == 2
    assert len(offers) == expected_offers


def test_evaluate_core_opt_in_preserves_first_winner_on_ties(tmp_path, monkeypatch):
    bundle = tmp_path / "core" / "eval_bundle"
    data = bundle / "eval_data"
    data.mkdir(parents=True)
    task = dict(label="letters", icl_task_type="multiple_choice", dataset_uri="letters.jsonl",
                num_fewshot=[0], continuation_delimiter="")
    (bundle / "core.yaml").write_text(json.dumps({"icl_tasks": [task]}))
    (bundle / "eval_meta_data.csv").write_text("Eval Task,Random baseline\nletters,50\n")
    (data / "letters.jsonl").write_text(json.dumps(dict(query="a", choices=["b", "cd"], gold=0)))
    monkeypatch.setattr(core, "DATA_DIR", tmp_path)
    model = AttentionLM()
    model.head.zero_()

    def score(plan):
        _, _, means = model.score_packed(plan)
        assert means[0] == means[1]
        return means.tolist()

    for options in ({}, {"shared_prefix_scorer": score}):
        result = core.evaluate_core(model, LetterTokenizer(), "cpu", **options)
        assert result["core/core"] == 1.0
    assert model.stock_calls == 1
