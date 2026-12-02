"""CPU oracle for the same branch-mask function used by the FLASH backend."""
import unittest

import numpy as np

from masked_fa4 import branch_mask, token_layout


class BranchMaskTest(unittest.TestCase):
    def test_packed_rows_match_independent_prompt_answer_rows(self):
        rng = np.random.default_rng(63)
        for prompt, lengths in ((3, [1, 2, 5]), (127, [3, 5]), (511, [1, 2, 5, 3])):
            width = prompt + sum(lengths) + 7
            branch, position = map(np.asarray, token_layout(prompt, lengths, width))
            q, k, v = rng.normal(size=(3, width, 8))
            logits = q @ k.T / np.sqrt(8)
            for window in (-1, 0, 3, 128):
                with self.subTest(prompt=prompt, window=window):
                    left = np.zeros_like(position) if window == -1 else position - window
                    visible = branch_mask(branch, position, left)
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


if __name__ == "__main__":
    unittest.main()
