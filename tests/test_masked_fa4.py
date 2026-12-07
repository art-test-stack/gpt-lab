"""CPU oracle for the same branch-mask function used by the FLASH backend."""
import unittest

import numpy as np
import pytest
import torch
from torch.nn.attention.flex_attention import flex_attention

from gpt_lab.evaluate.core_shared_prefix import layout
from gpt_lab.model.flash_attn import MaskedFA4, _fa4_branch_mask, _fa4_token_layout


class BranchMaskTest(unittest.TestCase):
    def test_packed_rows_match_independent_prompt_answer_rows(self):
        rng = np.random.default_rng(63)
        for prompt, lengths in ((3, [1, 2, 5]), (127, [3, 5]), (511, [1, 2, 5, 3])):
            width = prompt + sum(lengths) + 7
            branch, position = map(np.asarray, _fa4_token_layout(prompt, lengths, width))
            q, k, v = rng.normal(size=(3, width, 8))
            logits = q @ k.T / np.sqrt(8)
            for window in (-1, 0, 3, 128):
                with self.subTest(prompt=prompt, window=window):
                    left = np.zeros_like(position) if window == -1 else position - window
                    visible = _fa4_branch_mask(branch, position, left)
                    idx = np.arange(width)
                    mask = visible(0, 0, idx[:, None], idx[None, :])
                    offset = prompt
                    for length in lengths:
                        path = np.r_[0:prompt, offset:offset + length]
                        for t, packed_q in enumerate(path):
                            start = 0 if window < 0 else max(0, t - window)
                            expected = path[start:t + 1]
                            actual = np.flatnonzero(mask[packed_q])
                            np.testing.assert_array_equal(actual, expected)
                        # Independent attention on this stock row, including the first answer token.
                        qidx = path[-length:]
                        logical = np.arange(len(path))
                        allowed = logical <= logical[-length:, None]
                        if window >= 0:
                            allowed &= logical >= logical[-length:, None] - window
                        dense = np.where(allowed, q[qidx] @ k[path].T / np.sqrt(8), -np.inf)
                        flat = np.where(mask[qidx], logits[qidx], -np.inf)
                        def softmax(x):
                            weights = np.exp(x - x.max(axis=1, keepdims=True))
                            return weights / weights.sum(axis=1, keepdims=True)
                        np.testing.assert_allclose(softmax(flat) @ v, softmax(dense) @ v[path], atol=1e-12)
                        offset += length
                    self.assertFalse(mask[offset:].any())
                    self.assertFalse(mask[:, offset:].any())


@pytest.mark.parametrize("window", [-1, 1])
def test_prepared_mask_matches_separate_gqa_rows(window, monkeypatch):
    attn = MaskedFA4()
    # Use unfused CPU FlexAttention with the same production mask and GQA options.
    monkeypatch.setattr(attn, "attend", flex_attention)
    prompt, lengths, width = 3, [1, 3], 8
    generator = torch.Generator().manual_seed(63)
    q = torch.randn(1, 4, width, 8, generator=generator)
    k, v = torch.randn(2, 1, 2, width, 8, generator=generator)
    plan = layout(([[1, 2, 3, 4], [1, 2, 3, 5, 6, 7]], [prompt, prompt], [4, 6]))
    kernel = attn.for_plan(plan, q.device)
    flat = [tensor[0].transpose(0, 1) for tensor in (q, k, v)]
    result = kernel.forward(*flat, None, None, plan.stock_width, q.size(-1) ** -0.5, window)
    actual = result.transpose(0, 1).unsqueeze(0)
    offset = prompt
    for length in lengths:
        path = [*range(prompt), *range(offset, offset + length)]
        positions = torch.arange(len(path))
        distance = positions[:, None] - positions
        mask = distance >= 0
        if window >= 0:
            mask &= distance <= window
        expected = torch.nn.functional.scaled_dot_product_attention(
            q[:, :, path], k[:, :, path], v[:, :, path], attn_mask=mask, enable_gqa=True,
        )
        torch.testing.assert_close(actual[:, :, path], expected)
        offset += length
