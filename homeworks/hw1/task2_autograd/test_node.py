import unittest

from .node import Node


class TestNode(unittest.TestCase):
    def test_add_and_multiply(self):
        a, b, c = Node(2), Node(-3), Node(10)
        d = a + b * c
        d.backward()
        self.assertEqual(d.data, -28)
        self.assertEqual((a.grad, b.grad, c.grad, d.grad), (1, 10, -3, 1))

    def test_example_with_negative_relu(self):
        a, b, c = Node(2), Node(-3), Node(10)
        d = a + b * c
        e = d.relu()
        e.backward()
        self.assertEqual(e.data, 0)
        self.assertEqual((a.grad, b.grad, c.grad, d.grad, e.grad), (0, 0, 0, 0, 1))

    def test_relu_at_zero(self):
        x = Node(0)
        x.relu().backward()
        self.assertEqual(x.grad, 0)

    def test_shared_branch(self):
        x = Node(3)
        y = x * x
        z = (y * y + 2 * y + 1).relu()
        z.backward()
        self.assertEqual(z.data, 100)
        self.assertEqual(y.grad, 20)
        self.assertEqual(x.grad, 120)

    def test_repeat_backward(self):
        x = Node(2)
        y = 1 + x * 3
        y.backward()
        y.backward()
        self.assertEqual(x.grad, 3)

    def test_finite_difference(self):
        x = Node(1.7)
        (x * (x + 2)).relu().backward()

        def f(t):
            return max(0, t * (t + 2))

        h = 1e-5
        self.assertAlmostEqual(x.grad, (f(x.data + h) - f(x.data - h)) / (2 * h))
