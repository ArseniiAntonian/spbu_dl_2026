import unittest

import torch

from .optimizers import Adagrad, Adam, AdamW, Momentum


class TestOptimizers(unittest.TestCase):
    def test_match_pytorch(self):
        cases = [
            (Momentum, torch.optim.SGD, dict(lr=0.07, momentum=0.85)),
            (Adagrad, torch.optim.Adagrad, dict(lr=0.02)),
            (Adam, torch.optim.Adam, dict(lr=0.01, betas=(0.8, 0.99))),
            (AdamW, torch.optim.AdamW, dict(lr=0.01, weight_decay=0.2)),
        ]
        for custom, reference, kwargs in cases:
            with self.subTest(name=custom.__name__):
                a = [torch.tensor([1.0, -2.0], dtype=torch.float64) for _ in range(2)]
                b = [p.clone() for p in a]
                ours, ref = custom(a, **kwargs), reference(b, **kwargs)
                for step in range(8):
                    ours.zero_grad()
                    ref.zero_grad()
                    for i in range(2):
                        self.assertIsNone(a[i].grad)
                        if i == 1 and step % 2:
                            continue  # второй параметр получает градиент не всегда
                        g = torch.tensor(
                            [(-1.0) ** step, step / 3], dtype=torch.float64
                        )
                        a[i].grad, b[i].grad = g, g.clone()
                    ours.step()
                    ref.step()
                    torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)

    def test_adamw_zero_gradient(self):
        p = torch.tensor(5.0)
        p.grad = torch.zeros_like(p)
        AdamW([p], lr=0.1, weight_decay=0.2).step()
        self.assertAlmostEqual(p.item(), 4.9, places=6)

    def test_reduce_quadratic(self):
        for cls in (Momentum, Adagrad, Adam, AdamW):
            with self.subTest(name=cls.__name__):
                x = torch.tensor(2.0, requires_grad=True)
                opt = cls([x], lr=0.1)
                for _ in range(100):
                    opt.zero_grad()
                    (x - 1).square().backward()
                    opt.step()
                self.assertLess(abs(x.item() - 1), 0.1)
