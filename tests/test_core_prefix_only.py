from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from gpt_lab.evaluate import core


class CausalModel(torch.nn.Module):
    """Produce exact, context- and position-sensitive logits in a tiny vocabulary."""

    max_seq_len = 16

    def __init__(self):
        super().__init__()
        self.calls = []

    @staticmethod
    def loss_fn(logits, labels, reduction):
        return F.cross_entropy(logits.reshape(-1, 16), labels.reshape(-1), reduction=reduction)

    def forward(self, input_ids, labels=None, reduction="mean"):
        self.calls.append(input_ids.tolist())
        positions = torch.arange(input_ids.size(1))
        centers = (input_ids.cumsum(1) + positions) % 16
        logits = -(centers.unsqueeze(-1) - torch.arange(16)).abs().float()
        if labels is None:
            # GPT-Lab's generation forward returns only the final physical column.
            return SimpleNamespace(logits=logits[:, -1:], loss=None)
        return SimpleNamespace(logits=logits, loss=self.loss_fn(logits, labels, reduction))


class IntegerTokenizer:
    def get_bos_token_id(self):
        return 0

    def __call__(self, prompts, prepend):
        return [[prepend, *map(int, prompt.split())] for prompt in prompts]


@pytest.mark.parametrize("width", [None, 8])
def test_mixed_batch_matches_stock_option_losses_and_preserves_tie_order(width):
    model = CausalModel()
    tied = ([[1, 2, 3], [1, 2, 5]], [2, 2], [3, 3])
    multi_token = ([[3, 4, 2], [3, 8]], [1, 1], [3, 2])
    short_prompt = ([[8, 2], [8, 8], [8, 7]], [1, 1, 1], [2, 2, 2])
    prepared = [tied, multi_token, short_prompt]
    reference = []
    for rows, starts, ends in prepared:
        losses, _ = core.forward_model(model, core.stack_sequences(rows, 0))
        reference.append([
            losses[i, start - 1:end - 1].mean().item()
            for i, (start, end) in enumerate(zip(starts, ends))
        ])
    model.calls.clear()
    results = core.score_prefix_batch(model, prepared, 0, "cpu", padded_width=width)
    assert [nll for nll, _, _ in results] == reference
    assert reference[0][0] == reference[0][1]
    assert [winner for _, winner, _ in results] == [nll.index(min(nll)) for nll in reference]
    assert [used_prefix for _, _, used_prefix in results] == [True, False, True]

    length = width or 2
    prefix_batch = [[1, 2] + [0] * (length - 2), [8] + [0] * (length - 1)]
    fallback_batch = [[3, 4, 2], [3, 8, 0]]
    assert len(model.calls) == 2
    assert prefix_batch in model.calls
    assert fallback_batch in model.calls


def test_task_uses_stock_by_default_and_routes_after_truncation():
    model = CausalModel()
    model.max_seq_len = 4
    tokenizer = IntegerTokenizer()
    meta = {"task_type": "multiple_choice", "num_fewshot": 0, "continuation_delimiter": " "}
    data = [{"query": "1 2 3 4", "choices": ["4", "5"], "gold": 1}]
    reference = core.evaluate_task(model, tokenizer, data, "cpu", meta)
    assert reference == 1.0
    assert model.calls == [[[2, 3, 4, 4], [2, 3, 4, 5]]]
    model.calls.clear()
    assert core.evaluate_task(model, tokenizer, data, "cpu", meta, prefix_only=True) == reference
    assert model.calls == [[[2, 3, 4]]]


@pytest.mark.parametrize("task_type,item", [
    ("schema", {"context_options": ["1", "4"], "continuation": "5", "gold": 1}),
    ("language_modeling", {"context": "1 2", "continuation": "5"}),
])
def test_other_tasks_keep_stock_inputs_and_score(task_type, item):
    model = CausalModel()
    tokenizer = IntegerTokenizer()
    meta = {"task_type": task_type, "num_fewshot": 0, "continuation_delimiter": " "}
    reference = core.evaluate_task(model, tokenizer, [item], "cpu", meta)
    stock_calls = model.calls.copy()
    model.calls.clear()
    assert core.evaluate_task(model, tokenizer, [item], "cpu", meta, prefix_only=True) == reference == 1.0
    assert model.calls == stock_calls
