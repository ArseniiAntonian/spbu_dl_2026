"""Построение графиков из сохранённых таблиц без повторного обучения."""

import matplotlib.pyplot as plt
import pandas as pd

from fashion import RESULTS

plt.switch_backend("Agg")
COLORS = ["#9a4f18", "#8d5ca8", "#127e72", "#204fb8"]
MARKERS = ["o", "s", "^", "D"]
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e1e6ee",
        "axes.titleweight": "bold",
        "axes.titlepad": 10,
        "font.size": 11,
        "lines.linewidth": 2,
        "lines.markersize": 5,
    }
)


def lines(ax, frame, group, x, y):
    for i, (name, data) in enumerate(frame.groupby(group, sort=False)):
        ax.plot(
            data[x],
            data[y],
            label=name,
            color=COLORS[i],
            marker=MARKERS[i],
            markersize=9 if name == "Constant" else 5,
        )
    ax.set_xticks(frame[x].unique())


def save(fig, ax, name):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=2.2)
    fig.savefig(RESULTS / name, dpi=150)
    plt.close(fig)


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
    save(fig, axes[0, 0], name)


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
    save(fig, axes[0, 0], "optimizers.png")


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
    by_activation("layers.csv", "rms", "RMS выхода", "outputs.png")
    by_activation("layers.csv", "grad_rms", "RMS градиента", "gradients.png")
    by_activation("sgd.csv", "val_loss", "Кросс-энтропия на валидации", "sgd.png")
    compare_optimizers()
    weight_distributions()
