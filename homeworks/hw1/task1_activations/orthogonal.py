import math

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn

from common.fashion import BATCH, SEED, BaseNetwork, load_data, save_table, train

from . import RESULTS
from .activations import inspect_layers

ACTIVATIONS = ("ReLU", "Tanh", "Identity", "LeakyReLU")
BASELINES = ("Xavier", "He")


@torch.no_grad()
def orthogonal_(weight, gain=1.0):
    rows, cols = weight.shape
    sample = torch.randn(
        max(rows, cols), min(rows, cols), device=weight.device, dtype=weight.dtype
    )
    q, r = torch.linalg.qr(sample, mode="reduced")
    signs = torch.where(r.diagonal() < 0, -1.0, 1.0)
    q = q * signs
    weight.copy_((q.T if rows < cols else q) * gain)
    return weight


def make_orthogonal(activation):
    torch.manual_seed(SEED)
    model = BaseNetwork(getattr(nn, activation)())
    for layer in model.layers:
        if isinstance(layer, nn.Linear):
            gain = {
                "ReLU": math.sqrt(2),
                "LeakyReLU": math.sqrt(2 / (1 + 0.01**2)),
            }.get(activation, 1.0)
            if layer is model.layers[-1]:
                gain = 1.0
            orthogonal_(layer.weight, gain)
            nn.init.zeros_(layer.bias)
    return model


def plot_comparison():
    old_layers = pd.read_csv(RESULTS / "layers.csv")
    old_metrics = pd.read_csv(RESULTS / "sgd.csv")
    layers = pd.concat(
        [
            old_layers[old_layers.init.isin(BASELINES)],
            pd.read_csv(RESULTS / "orthogonal_layers.csv"),
        ]
    )
    metrics = pd.concat(
        [
            old_metrics[old_metrics.init.isin(BASELINES)],
            pd.read_csv(RESULTS / "orthogonal_sgd.csv"),
        ]
    )
    fig, axes = plt.subplots(4, 3, figsize=(13, 12))
    colors = {"Xavier": "#127e72", "He": "#204fb8", "Orthogonal": "#b34e26"}
    for i, activation in enumerate(ACTIVATIONS):
        for j, (table, x, y, title) in enumerate(
            [
                (layers, "layer", "rms", "RMS выхода"),
                (layers, "layer", "grad_rms", "RMS градиента"),
                (metrics, "epoch", "val_loss", "Validation loss"),
            ]
        ):
            ax = axes[i, j]
            for init in (*BASELINES, "Orthogonal"):
                subset = table[(table.activation == activation) & (table.init == init)]
                ax.plot(
                    subset[x],
                    subset[y],
                    label=init,
                    marker="o",
                    markersize=3,
                    color=colors[init],
                    linewidth=1.8,
                )
            if j < 2:
                ax.set_yscale("log")
            ax.set_title(f"{activation} — {title}")
            ax.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(RESULTS / "orthogonal_comparison.png", dpi=150)
    plt.close(fig)


def main():
    torch.set_num_threads(4)
    data = load_data()
    layers, metrics = [], []
    for activation in ACTIVATIONS:
        model = make_orthogonal(activation)
        config = dict(activation=activation, init="Orthogonal")
        layers.extend(
            {**config, **row}
            for row in inspect_layers(model, data[0][:BATCH], data[1][:BATCH])
        )
        history = train(model, torch.optim.SGD(model.parameters(), lr=0.005), data)
        metrics.extend({**config, **row} for row in history)
        print(activation, history[-1], flush=True)
    save_table(RESULTS / "orthogonal_layers.csv", layers)
    save_table(RESULTS / "orthogonal_sgd.csv", metrics)
    plot_comparison()


if __name__ == "__main__":
    main()
