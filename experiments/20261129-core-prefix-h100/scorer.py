"""Flat CORE inputs and the full-forward shared FA2 experiment."""
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from backend import stock_splits


def layout(prepared):
    # Import after the entry point selects GPTLAB_CACHE_DIR.
    from gpt_lab.evaluate.shared_prefix import shared_prefix_layout

    return shared_prefix_layout(*prepared)


class Model(torch.nn.Module):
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


class Tokenizer:
    def __init__(self, tokenizer):
        self.native = tokenizer

    def get_bos_token_id(self):
        return self.native.bos_token_id

    def __call__(self, texts, *, prepend):
        return [[prepend, *tokens] for tokens in self.native(texts, add_special_tokens=False)["input_ids"]]


@contextmanager
def attention(model, kernel, prompt_table, answer_table, width, observe=None):
    from transformers import AttentionInterface
    from transformers.models.llama import modeling_llama

    def shared(module, q, k, v, attention_mask, *, scaling, dropout, **kwargs):
        assert q.size(0) == 1 and dropout == 0 and attention_mask is None
        out = kernel.forward(*(t[0].transpose(0, 1).contiguous() for t in (q, k, v)),
                             prompt_table, answer_table, width, scaling, -1)
        if observe is not None:
            observe(f"{module.layer_idx}.attention", out.reshape(1, out.size(0), -1))
        return out.unsqueeze(0), None

    name = getattr(kernel, "attention_name", "gptlab_core_shared_fa2")
    AttentionInterface.register(name, shared)
    old = model.config._attn_implementation
    try:
        model.config._attn_implementation = name
        with patch.object(modeling_llama, "create_causal_mask", return_value=None):
            yield
    finally:
        model.config._attn_implementation = old


def fallback_reason(plan, model, device, kernel):
    if plan is None:
        return "unaligned_or_empty_choices"
    if kernel is None:
        return "kernel_unavailable"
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
    from gpt_lab.evaluate.shared_prefix import score_shared_prefix_logits

    with attention(model, kernel, prompts, table, plan.stock_width, observe):
        logits = model.forward_logits(ids, position_ids=positions)[0]
    scored_logits, losses, means = score_shared_prefix_logits(plan, logits, model.loss_from_logits)
    winner = means.masked_fill(means.isnan(), torch.inf).argmin().masked_fill(means[0].isnan(), 0)
    return scored_logits, losses, means, winner


def stock_score(prepared, model, core, device, pad):
    rows, starts, ends = prepared
    ids = core.stack_sequences(rows, pad).to(device)
    out = model(ids, ids.roll(-1, dims=1), reduction="none")
    return stock_output(ids, out, starts, ends)


def stock_output(ids, out, starts, ends):
    loss = out.loss.view_as(ids)
    spans = [slice(a - 1, b - 1) for a, b in zip(starts, ends)]
    logits = [out.logits[i, span] for i, span in enumerate(spans)]
    losses = [loss[i, span] for i, span in enumerate(spans)]
    means = torch.stack([row.mean() for row in losses])
    winner = means.masked_fill(means.isnan(), torch.inf).argmin().masked_fill(means[0].isnan(), 0)
    return logits, losses, means, winner
