import unittest

import torch

from .orthogonal import orthogonal_


class TestOrthogonal(unittest.TestCase):
    def test_gram_matrix(self):
        for rows, cols in [(8, 4), (4, 8), (8, 8)]:
            for gain in [1.0, 2**0.5]:
                with self.subTest(rows=rows, cols=cols, gain=gain):
                    weight = orthogonal_(torch.empty(rows, cols), gain)
                    gram = weight.T @ weight if rows >= cols else weight @ weight.T
                    target = torch.eye(min(rows, cols)) * gain**2
                    torch.testing.assert_close(gram, target, atol=1e-5, rtol=1e-5)

    def test_expanding_layer_preserves_norm(self):
        weight = orthogonal_(torch.empty(8, 4))
        x = torch.randn(4)
        torch.testing.assert_close((weight @ x).norm(), x.norm(), atol=1e-6, rtol=1e-6)
