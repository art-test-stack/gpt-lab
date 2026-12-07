"""Represent one cropped CORE prompt and the separate continuations scored against it."""

from dataclasses import dataclass

import torch


@dataclass
class SharedPrefixLayout:
    tokens: list[int]
    positions: list[int]
    prompt_table: list[tuple[int, int]]
    answer_table: list[tuple[int, int, int, int]]
    predictors: list[list[int]]
    targets: list[list[int]]
    stock_width: int


def shared_prefix_layout(rows, starts, ends) -> SharedPrefixLayout | None:
    """Pack choices only when each scored suffix follows the same nonempty prompt."""
    if len(rows) < 2 or starts[0] < 1:
        return None
    prompt_length = starts[0]
    prompt = rows[0][:prompt_length]
    for row, start, end in zip(rows, starts, ends, strict=True):
        if start != prompt_length or end != len(row) or end <= start or row[:start] != prompt:
            return None

    tokens = list(prompt)
    positions = list(range(prompt_length))
    answers, predictors, targets = [], [], []
    for choice, row in enumerate(rows):
        tail = row[prompt_length:]
        offset = len(tokens)
        # (prompt index, original choice index, packed tail offset, tail length)
        answers.append((0, choice, offset, len(tail)))
        # Every first answer token is predicted from the last prompt token.
        predictors.append([prompt_length - 1, *range(offset, offset + len(tail) - 1)])
        targets.append(tail)
        tokens.extend(tail)
        positions.extend(range(prompt_length, prompt_length + len(tail)))

    return SharedPrefixLayout(tokens, positions, [(0, prompt_length)], answers,
                              predictors, targets, max(map(len, rows)))


def score_shared_prefix_logits(plan, flat_logits, loss_from_logits):
    """Gather causal predictions and reduce the model's token NLLs within each choice."""
    device = flat_logits.device
    predictors = torch.tensor([i for row in plan.predictors for i in row], device=device)
    targets = torch.tensor([token for row in plan.targets for token in row], device=device)
    scored_logits = flat_logits.index_select(0, predictors)
    lengths = [len(row) for row in plan.targets]
    token_nlls = loss_from_logits(scored_logits, targets).split(lengths)
    return scored_logits.split(lengths), token_nlls, torch.stack([row.mean() for row in token_nlls])
