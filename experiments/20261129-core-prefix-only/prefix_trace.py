"""Compare the same logical prompt in the pinned SmolLM2 stock and prefix-only forwards."""
from contextlib import ExitStack
import hashlib
import struct
from unittest.mock import patch

import torch
import torch.nn.functional as F

from gpt_lab.evaluate import core


def _trace_forward(model, run, row, length, loss_index):
    stages = {}
    layer = 0
    sdpa = F.scaled_dot_product_attention
    loss_from_logits = model.loss_from_logits

    def record(name, value):
        raw = value.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy()
        stages[name] = hashlib.sha256(raw).hexdigest()

    def attention(q, k, v, *args, **kwargs):
        nonlocal layer
        for name, tensor in (("q", q), ("k", k), ("v", v)):
            record(f"{layer}.sdpa.{name}", tensor[row, :, :length])
        out = sdpa(q, k, v, *args, **kwargs)
        record(f"{layer}.sdpa.out", out[row, :, :length])
        layer += 1
        return out

    def loss(logits, labels, reduction):
        result = loss_from_logits(logits, labels, reduction)
        record("cross_entropy", result.reshape(-1)[loss_index])
        return result

    net = model.model.model
    with ExitStack() as stack:
        def hook(module, name, scored=False):
            def save(_, args, result):
                value = result[0] if isinstance(result, tuple) else result
                record(name, value[row, length - 1] if scored else value[row, :length])
            stack.callback(module.register_forward_hook(save).remove)

        hook(net.embed_tokens, "embedding")

        def rotary(_, args, tables):
            for name, value in zip(("cos", "sin"), tables, strict=True):
                record(f"rope.{name}", value[0 if value.size(0) == 1 else row, :length])
        stack.callback(net.rotary_emb.register_forward_hook(rotary).remove)
        for i, block in enumerate(net.layers):
            for name in ("input_layernorm", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                         "self_attn.o_proj", "post_attention_layernorm", "mlp.gate_proj", "mlp.up_proj",
                         "mlp.down_proj"):
                hook(block.get_submodule(name), f"{i}.{name}")
            hook(block, f"{i}.out")
        hook(net.norm, "final_norm")
        hook(model.model.lm_head, "lm_head.scored_position", scored=True)
        stack.enter_context(patch.object(F, "scaled_dot_product_attention", attention))
        stack.enter_context(patch.object(model, "loss_from_logits", loss))
        nll = run()
    stages["option_mean"] = struct.pack("!d", nll).hex()
    return stages


@torch.inference_mode()
def trace_mismatch(stock, model, batch, position, option, pad, device, width=None):
    """Replay one differing eligible option, including its real neighbors and padding."""
    eligible = [i for i, item in enumerate(batch) if core.single_token_choices(item) is not None]
    row = eligible.index(position)
    prepared = [batch[i] for i in eligible]
    rows, starts, ends = batch[position]
    length = starts[option]
    stock_ids = stock.stack_sequences(rows, pad).to(device)

    def stock_run():
        losses, _ = stock.forward_model(model, stock_ids)
        return losses[option, length - 1:ends[option] - 1].mean().item()

    def prefix_run():
        nll, _, _ = core.score_prefix_batch(model, prepared, pad, device, padded_width=width)[row]
        return nll[option]

    stock_pos = option * stock_ids.size(1) + length - 1
    prefix_pos = sum(len(item[0]) for item in prepared[:row]) + option
    original = _trace_forward(model, stock_run, option, length, stock_pos)
    candidate = _trace_forward(model, prefix_run, row, length, prefix_pos)
    if list(original) != list(candidate):
        raise RuntimeError("The two SmolLM2 traces visited different stages")
    first = next((name for name in original if original[name] != candidate[name]), None)
    return {
        "option_index": option, "first_difference": first,
        "nll_difference_reproduced": original["option_mean"] != candidate["option_mean"],
        "matching_stages": sum(original[key] == candidate[key] for key in original),
        "total_stages": len(original), "stock_input_shape": list(stock_ids.shape),
        "prefix_input_shape": [len(eligible), width or max(item[1][0] for item in prepared)],
    }
