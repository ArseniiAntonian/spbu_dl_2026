"""Задание 3. Сравнение четырёх оптимизаторов на одинаковой сети."""

import torch
from torch import nn

from common.fashion import load_data, make_model, save_table, train

from . import RESULTS
from .optimizers import Adagrad, Adam, AdamW, Momentum


def histogram(model, name):
    weights = torch.cat(
        [
            layer.weight.detach().flatten()
            for layer in model.layers
            if isinstance(layer, nn.Linear)
        ]
    )
    counts, edges = torch.histogram(weights, bins=120)
    assert counts.sum() == weights.numel()
    return [
        dict(optimizer=name, left=left.item(), right=right.item(), count=int(n))
        for left, right, n in zip(edges, edges[1:], counts)
    ]


def main():
    data = load_data()
    metrics = []
    weights = histogram(make_model(), "Start")
    for cls in (Momentum, Adagrad, Adam, AdamW):
        model = make_model()
        optimizer = cls(model.parameters())
        history = train(model, optimizer, data)
        print(cls.__name__, history[-1], flush=True)
        metrics.extend(
            dict(optimizer=cls.__name__, lr=optimizer.lr, **row) for row in history
        )
        weights.extend(histogram(model, cls.__name__))
    save_table(RESULTS / "optimizers.csv", metrics)
    save_table(RESULTS / "weights.csv", weights)


if __name__ == "__main__":
    main()
