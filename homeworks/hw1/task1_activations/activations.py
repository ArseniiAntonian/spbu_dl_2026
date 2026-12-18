"""Задание 1. Один и тот же батч до обучения, затем одинаковые эпохи SGD."""

import torch
from torch import nn

from common.fashion import BATCH, load_data, make_model, save_table, train

from . import RESULTS


def inspect_layers(model, x, y):
    outputs = []
    logits = model(x, outputs)
    nn.functional.cross_entropy(logits, y).backward()
    rows = []
    for i, out in enumerate(outputs):
        name = f"Z{i//2 + 1}" if i % 2 == 0 else f"A{i//2 + 1}"
        rows.append(
            dict(
                layer=name,
                rms=out.detach().square().mean().sqrt().item(),
                grad_rms=out.grad.square().mean().sqrt().item(),
            )
        )
    return rows


def main():
    data = load_data()
    layers, metrics = [], []
    for activation in ("ReLU", "Tanh", "Identity", "LeakyReLU"):
        for init in ("Constant", "Normal", "Xavier", "He"):
            model = make_model(activation, init)
            config = dict(activation=activation, init=init)
            probe = inspect_layers(model, data[0][:BATCH], data[1][:BATCH])
            layers.extend({**config, **row} for row in probe)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.005)
            history = train(model, optimizer, data)
            metrics.extend({**config, **row} for row in history)
            print(activation, init, history[-1], flush=True)
    save_table(RESULTS / "layers.csv", layers)
    save_table(RESULTS / "sgd.csv", metrics)


if __name__ == "__main__":
    main()
