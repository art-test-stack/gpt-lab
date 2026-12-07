"""Score shared-prompt CORE choices with Llama and the packed FA2 or masked FA4 backend."""
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from gpt_lab.model.kernels.build_fa2 import stock_splits


@dataclass
class Layout:
    tokens: list
    positions: list
    prompt_table: list
    answer_table: list
    predictors: list
    targets: list
    stock_width: int


def layout(prepared):
    rows, starts, ends = prepared
    if len(rows) < 2 or starts[0] < 1:
        return None
    p = starts[0]
    prompt = rows[0][:p]
    if any(s != p or e <= s or e != len(row) or row[:p] != prompt
           for row, s, e in zip(rows, starts, ends)):
        return None
    tokens, positions = list(prompt), list(range(p))
    table, predictors, targets = [], [], []
    for i, row in enumerate(rows):
        start, tail = len(tokens), row[p:]
        table.append((0, i, start, len(tail)))
        predictors.append([p - 1, *range(start, start + len(tail) - 1)])
        targets.append(tail)
        tokens.extend(tail)
        positions.extend(range(p, p + len(tail)))
    return Layout(tokens, positions, [(0, p)], table, predictors, targets, max(map(len, rows)))


class LlamaModel(torch.nn.Module):
    max_seq_len = 2048

    def __init__(self, net):
        super().__init__()
        self.model, self.config = net, net.config
        self.window_sizes = [(-1, -1)] * net.config.num_hidden_layers

    def forward_logits(self, ids, *, position_ids=None, complete_attn_masks=None):
        mask = None if complete_attn_masks is None else complete_attn_masks[0]
        return self.model(input_ids=ids, position_ids=position_ids, attention_mask=mask, use_cache=False).logits

    @staticmethod
    def loss_from_logits(logits, labels, reduction="none"):
        return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1),
                               reduction=reduction, ignore_index=-1)

    def forward(self, input_ids, labels, reduction="none", **kwargs):
        logits = self.forward_logits(input_ids, **kwargs)
        return SimpleNamespace(logits=logits, loss=self.loss_from_logits(logits, labels, reduction))

    def loss_fn(self, logits, labels, reduction="none"):
        return self.loss_from_logits(logits, labels, reduction)


@contextmanager
def attention(model, kernel, prompt_table, answer_table, width, observe=None):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    def shared(module, q, k, v, attention_mask, *, scaling, dropout, **kwargs):
        assert q.size(0) == 1 and dropout == 0 and attention_mask is None
        out = kernel.forward(*(t[0].transpose(0, 1).contiguous() for t in (q, k, v)),
                             prompt_table, answer_table, width, scaling, model.window_sizes[module.layer_idx][0])
        if observe is not None:
            observe(f"{module.layer_idx}.attention", out.reshape(1, out.size(0), -1))
        return out.unsqueeze(0), None

    # Each live forward owns a distinct local registry entry and its own captured tensors.
    name = f"gpt_lab_shared_prefix_{id(shared):x}"
    old = model.config._attn_implementation
    ALL_ATTENTION_FUNCTIONS[name] = shared
    try:
        model.config._attn_implementation = name
        yield
    finally:
        model.config._attn_implementation = old
        del ALL_ATTENTION_FUNCTIONS[name]


def fallback_reason(plan, model, device, kernel):
    if plan is None:
        return "unaligned_or_empty_choices"
    if kernel is None:
        return "kernel_unavailable"
    if torch.device(device).type != "cuda":
        return "unsupported_device"
    heads = model.config.num_attention_heads
    if (model.config.hidden_size // heads != 64 or model.config.model_type != "llama"
            or next(model.parameters()).dtype != torch.bfloat16):
        return "unsupported_model"
    if stock_splits(len(plan.answer_table), heads, plan.stock_width,
                   torch.cuda.get_device_properties(device).multi_processor_count) != 1:
        return "stock_uses_split_kv"
    return None


def score(plan, model, kernel, device, pad, width=None, observe=None):
    width = len(plan.tokens) if width is None else width
    assert width >= len(plan.tokens)
    ids = torch.tensor([plan.tokens + [pad] * (width - len(plan.tokens))], device=device)
    positions = torch.tensor([plan.positions + [0] * (width - len(plan.positions))], device=device)
    table = torch.tensor(plan.answer_table, dtype=torch.int32, device=device)
    prompts = torch.tensor(plan.prompt_table, dtype=torch.int32, device=device)
    src = torch.tensor([i for row in plan.predictors for i in row], device=device)
    targets = torch.tensor([y for row in plan.targets for y in row], device=device)
    with attention(model, kernel, prompts, table, plan.stock_width, observe):
        logits = model.forward_logits(ids, position_ids=positions)[0].index_select(0, src)
    lengths = [len(row) for row in plan.targets]
    losses = model.loss_from_logits(logits, targets).split(lengths)
    means = torch.stack([row.mean() for row in losses])
    winner = means.masked_fill(means.isnan(), torch.inf).argmin().masked_fill(means[0].isnan(), 0)
    return logits.split(lengths), losses, means, winner
