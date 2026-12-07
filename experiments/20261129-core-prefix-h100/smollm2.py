"""Tokenizer adapter and stock row reference for the SmolLM2 CORE comparison."""
import torch


class Tokenizer:
    def __init__(self, tokenizer):
        self.native = tokenizer

    def get_bos_token_id(self):
        return self.native.bos_token_id

    def __call__(self, texts, *, prepend):
        return [[prepend, *tokens] for tokens in self.native(texts, add_special_tokens=False)["input_ids"]]


def stock_score(prepared, model, core, device, pad):
    rows, starts, ends = prepared
    ids = core.stack_sequences(rows, pad).to(device)
    out = model(ids, ids.roll(-1, dims=1), reduction="none")
    loss = out.loss.view_as(ids)
    spans = [slice(a - 1, b - 1) for a, b in zip(starts, ends)]
    logits = [out.logits[i, span] for i, span in enumerate(spans)]
    losses = [loss[i, span] for i, span in enumerate(spans)]
    means = torch.stack([row.mean() for row in losses])
    winner = means.masked_fill(means.isnan(), torch.inf).argmin().masked_fill(means[0].isnan(), 0)
    return logits, losses, means, winner
