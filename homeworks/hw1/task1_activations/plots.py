import matplotlib.pyplot as plt
import pandas as pd

from common.plots import lines, save

from . import RESULTS


def by_activation(table, metric, ylabel, name):
    data = pd.read_csv(RESULTS / table)
    x = "layer" if table == "layers.csv" else "epoch"
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharey=True)
    for ax, (activation, frame) in zip(
        axes.flat, data.groupby("activation", sort=False)
    ):
        lines(ax, frame, "init", x, metric)
        ax.set_title(activation)
        if x == "layer":
            ax.set_yscale("log")
        else:
            ax.set_xlabel("Эпоха")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    save(fig, axes[0, 0], RESULTS / name)


if __name__ == "__main__":
    by_activation("layers.csv", "rms", "RMS выхода", "outputs.png")
    by_activation("layers.csv", "grad_rms", "RMS градиента", "gradients.png")
    by_activation("sgd.csv", "val_loss", "Кросс-энтропия на валидации", "sgd.png")
