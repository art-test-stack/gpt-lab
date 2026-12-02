"""Shared-prompt FA4 comparator for the Hopper benchmark (forward only)."""
from functools import partial
from time import perf_counter


def token_layout(prompt, lengths, width):
    """Branch -1 is the prompt, -2 is padding. Positions restart on each branch."""
    valid = prompt + sum(lengths)
    if prompt < 1 or not lengths or min(lengths) < 1 or width < valid:
        raise ValueError("invalid prompt, answer lengths, or packed width")
    branch = [-1] * prompt
    position = list(range(prompt))
    for i, length in enumerate(lengths):
        branch.extend([i] * length)
        position.extend(range(prompt, prompt + length))
    return branch + [-2] * (width - valid), position + [0] * (width - valid)


def branch_mask(branch, position, left):
    def visible(b, h, q, k):
        qb, kb = branch[q], branch[k]
        return ((qb >= -1) & ((kb == -1) | (kb == qb))
                & (left[q] <= position[k]) & (position[k] <= position[q]))
    return visible


class MaskedFA4:
    attention_name = "gptlab_core_masked_fa4"

    def __init__(self):
        import torch
        from torch.nn.attention.flex_attention import flex_attention

        # Explicit FLASH raises if CuTeDSL is unavailable; fullgraph disallows graph breaks.
        self.attend = torch.compile(partial(flex_attention, kernel_options={"BACKEND": "FLASH"}),
                                    fullgraph=True, dynamic=True)

    def prepare(self, prompt, lengths, width, window, device):
        import torch
        from torch.nn.attention.flex_attention import create_block_mask

        # Mask construction and boundary tiles may index up to the block boundary.
        block = 128
        rounded = (width + block - 1) // block * block
        branch, position = token_layout(prompt, lengths, rounded)
        branch = torch.tensor(branch, device=device, dtype=torch.int32)
        position = torch.tensor(position, device=device, dtype=torch.int32)
        left = torch.zeros_like(position) if window < 0 else position - window
        mask = create_block_mask(branch_mask(branch, position, left), None, None,
                                 width, width, device=device, BLOCK_SIZE=block)
        return partial(self.attend, block_mask=mask, enable_gqa=True)

    def for_plan(self, plan, device):
        from types import SimpleNamespace

        prompt = plan.prompt_table[0][1]
        lengths = [row[3] for row in plan.answer_table]
        attend = self.prepare(prompt, lengths, len(plan.tokens), -1, device)

        def forward(q, k, v, prompts, answers, stock_width, scale, window):
            if window != -1:
                raise ValueError("the SmolLM2 full-forward scorer expects causal layers")
            return attend(*(t.transpose(0, 1).unsqueeze(0) for t in (q, k, v)),
                          scale=scale)[0].transpose(0, 1)

        return SimpleNamespace(attention_name=self.attention_name, forward=forward)


def warmed(run, device, *, events):
    import torch
    from benchmark import measure

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    alloc = torch.cuda.memory_allocated(device)
    timings = measure(run, device, event=events)
    peak = torch.cuda.max_memory_allocated(device)
    return {**timings, "unit": "ms" if events else "s", "peak_allocated_bytes": peak,
            "peak_above_start_bytes": peak - alloc}


def probe(arm, native, qkv, prompt, lengths, window, device):
    import torch
    from benchmark import bitwise, kernels

    valid = prompt + sum(lengths)
    def pack(t, width, pad):
        parts = [t[0, :prompt], *(t[i, prompt:prompt + n] for i, n in enumerate(lengths))]
        flat = torch.nn.functional.pad(torch.cat(parts), (0, 0, 0, 0, 0, width - valid), value=pad)
        return flat.transpose(0, 1).unsqueeze(0)

    def rows(out):
        flat = out[0].transpose(0, 1)
        tails = flat[prompt:valid].split(lengths)
        return [torch.cat((flat[:prompt], tail)) for tail in tails]

    def difference(reference, candidate):
        mismatch = 0
        max_abs = 0.0
        first = None
        for i, (a, b) in enumerate(zip(reference, candidate, strict=True)):
            different = bitwise(a, b).reshape_as(a)
            mismatch += int(different.sum())
            if first is None and different.any():
                token, head, channel = different.nonzero()[0].tolist()
                first = dict(answer=i, logical_position=token, head=head, channel=channel)
            error = (a.float() - b.float()).abs().max()
            if not torch.isfinite(error):
                max_abs = None
            elif max_abs is not None:
                max_abs = max(max_abs, error.item())
        return dict(bit_mismatches=mismatch, max_abs_error=max_abs, first_difference=first)

    def stock():
        return native(*qkv, causal=True, window_size=(window, 0))

    stock_out, stock_profile = kernels(stock, device)
    stock_rows = [stock_out[i, :prompt + n] for i, n in enumerate(lengths)]
    prefix_bits = sum(int(bitwise(t[:1, :prompt].expand_as(t[:, :prompt]), t[:, :prompt]).sum())
                      for t in qkv)
    result = dict(prompt=prompt, lengths=lengths, window=window, prefix_qkv_bit_mismatches=prefix_bits,
                  stock_symbols=stock_profile["symbols"], stock_warm=warmed(stock, device, events=True))
    outputs = {}
    for name, width in (("tight", valid), ("wide", max(1024, valid))):
        torch.cuda.synchronize(device)
        start = perf_counter()
        packed = tuple(pack(t, width, 0) for t in qkv)
        attend = arm.prepare(prompt, lengths, width, window, device)
        torch.cuda.synchronize(device)
        prep_s = perf_counter() - start

        def run():
            return attend(*packed)

        start = perf_counter()
        output = run()
        torch.cuda.synchronize(device)
        first_s = perf_counter() - start
        _, profile = kernels(run, device)
        fa4_symbols = [s for s in profile["symbols"] if
                       any(tag in s.lower() for tag in ("cutlass_", "flashattentionforward", "flash_fwd_sm90"))]
        if not fa4_symbols or not any("FlashAttnFwdSm90" in s for s in stock_profile["symbols"]):
            raise RuntimeError(f"CUDA dispatch was not observed: stock={stock_profile}, FA4={profile}")
        outputs[name] = rows(output)
        result[name] = dict(width=width, preparation_seconds=prep_s, first_call_seconds=first_s,
                            cuda_symbols=profile["symbols"], flash_symbols=fa4_symbols,
                            **difference(stock_rows, outputs[name]),
                            warm=warmed(run, device, events=True))
        if name == "wide":
            padded = tuple(pack(t, width, 17) for t in qkv)
            result["changed_padding"] = difference(outputs[name], rows(attend(*padded)))
        else:
            q, k, v = packed
            changed_v = v.clone()
            changed_v[:, :, prompt:prompt + lengths[0]] += 8
            changed = rows(attend(q, k, changed_v))
            result["changed_sibling"] = difference([outputs[name][0][:prompt], *outputs[name][1:]],
                                                    [changed[0][:prompt], *changed[1:]])
            result["mutation_changed_own_answer"] = not torch.equal(outputs[name][0], changed[0])

    result["changed_width"] = difference(outputs["tight"], outputs["wide"])
    result["isolation_passed"] = (prefix_bits == 0 and result["mutation_changed_own_answer"] and
                                  all(result[k]["bit_mismatches"] == 0 for k in ("changed_padding", "changed_sibling")) and
                                  all(result[k]["max_abs_error"] is not None for k in ("tight", "wide")))
    result["bitwise_passed"] = (result["isolation_passed"] and
                                all(result[k]["bit_mismatches"] == 0 for k in ("tight", "wide", "changed_width")))
    return result
