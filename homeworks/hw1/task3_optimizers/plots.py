import matplotlib.pyplot as plt
import pandas as pd

from common.plots import COLORS, lines, save

from . import RESULTS


def compare_optimizers():
    data = pd.read_csv(RESULTS / "optimizers.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (key, title) in zip(
        axes.flat,
        [
            ("train_loss", "Кросс-энтропия на обучении"),
            ("val_loss", "Кросс-энтропия на валидации"),
            ("accuracy", "Доля верных ответов на валидации"),
            ("grad_norm", "Средняя норма градиента"),
        ],
    ):
        lines(ax, data, "optimizer", "epoch", key)
        ax.set_title(title)
        ax.set_xlabel("Эпоха")
    save(fig, axes[0, 0], RESULTS / "optimizers.png")


def weight_distributions():
    data = pd.read_csv(RESULTS / "weights.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True, sharey=True)
    for i, (ax, name) in enumerate(zip(axes.flat, data.optimizer.unique()[1:])):
        for key, label, color in [
            ("Start", "До обучения", "#778499"),
            (name, "После 5 эпох", COLORS[i]),
        ]:
            frame = data[data.optimizer == key]
            density = frame["count"] / frame["count"].sum() / (frame.right - frame.left)
            edges = [*frame.left, frame.right.iloc[-1]]
            ax.stairs(density, edges, label=label, color=color, linewidth=1.7)
            ax.stairs(density, edges, color=color, fill=True, alpha=0.1)
        ax.set_title(name)
        ax.tick_params(labelbottom=True)
        ax.set_xlabel("Вес")
        ax.set_ylabel("Плотность")
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "weights.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    compare_optimizers()
    weight_distributions()
