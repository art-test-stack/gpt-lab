"""Opt-in CORE scoring for choices predicted by a shared final prompt token."""
import torch
import torch.nn.functional as F

from gpt_lab.evaluate import core


def single_token_choices(prepared):
    rows, starts, ends = prepared
    if not rows or len(rows) != len(starts) or len(rows) != len(ends) or starts[0] <= 0:
        return None
    p = starts[0]
    prompt = rows[0][:p]
    if any(start != p or end != p + 1 or end > len(row) or row[:p] != prompt
           for row, start, end in zip(rows, starts, ends)):
        return None
    return prompt, [row[p] for row in rows]


def prefix_logits(model, ids):
    if hasattr(model, "forward_logits"):
        return model.forward_logits(ids)
    return core.forward_rows(model, ids).logits


def prefix_losses(model, logits, targets):
    loss = model.loss_from_logits if hasattr(model, "loss_from_logits") else model.loss_fn
    return loss(logits.float(), targets, reduction="none")


def collate_prefix(choices, pad, device, *, padded_width=None):
    ids = core.stack_sequences([prompt for prompt, _ in choices], pad)
    last = torch.tensor([len(prompt) - 1 for prompt, _ in choices], device=device)
    if padded_width is not None:
        if padded_width < ids.size(1):
            raise ValueError("Padded width must fit every prompt")
        ids = F.pad(ids, (0, padded_width - ids.size(1)), value=pad)
    return ids.to(device), last


@torch.no_grad()
def stock_nll(model, prepared, pad, device):
    tokens, starts, ends = prepared
    ids = core.stack_sequences(tokens, pad).to(device)
    losses = core.forward_rows(model, ids).loss.view_as(ids)
    return core.choice_nll(losses, starts, ends)


@torch.no_grad()
def score_prepared(model, prepared, pad, device, *, padded_width=None):
    """Return option NLLs, winners, and routes in input order."""
    results = [None] * len(prepared)
    routed = [(i, choice) for i, item in enumerate(prepared)
              if (choice := single_token_choices(item)) is not None]
    if routed:
        indices, choices = zip(*routed)
        ids, last = collate_prefix(choices, pad, device, padded_width=padded_width)
        last_logits = prefix_logits(model, ids)[torch.arange(ids.size(0), device=device), last]
        counts = [len(targets) for _, targets in choices]
        rows = torch.arange(len(choices), device=device).repeat_interleave(
            torch.tensor(counts, device=device), output_size=sum(counts),
        )
        labels = torch.tensor([t for _, targets in choices for t in targets], device=device)
        losses = prefix_losses(model, last_logits.index_select(0, rows), labels)
        values = losses.reshape(-1, 1).mean(-1).cpu().tolist()
        offset = 0
        for i, count in zip(indices, counts):
            nll = values[offset:offset + count]
            results[i] = nll, core.first_minimum(nll), True
            offset += count
    for i, result in enumerate(results):
        if result is None:
            nll = stock_nll(model, prepared[i], pad, device)
            results[i] = nll, core.first_minimum(nll), False
    return results


def score_task(model, tokenizer, data, device, meta, *, batch_size, records=None):
    if meta["task_type"] != "multiple_choice":
        return core.evaluate_task(model, tokenizer, data, device, meta)
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        raise ValueError("The experimental batched CORE entry point requires one rank")

    correct = 0
    pad = tokenizer.get_bos_token_id()
    for start in range(0, len(data), batch_size):
        indices = range(start, min(start + batch_size, len(data)))
        prepared = [core.prepare_example(i, tokenizer, data, meta, model.max_seq_len) for i in indices]
        scored = score_prepared(model, prepared, pad, device)
        for i, item, (nll, winner, fast) in zip(indices, prepared, scored):
            match = winner == data[i]["gold"]
            correct += match
            if records is not None:
                records.append({"dataset": meta["dataset_uri"], "index": i, "task_type": "multiple_choice",
                                "winner": winner, "option_nll": nll, "correct": match,
                                "prepared": list(item), "prefix_only": fast})
    return correct / len(data)
