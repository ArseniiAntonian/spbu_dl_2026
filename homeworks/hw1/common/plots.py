"""Общее оформление графиков для заданий 1 и 3."""

import matplotlib.pyplot as plt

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


def save(fig, ax, path):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=2.2)
    fig.savefig(path, dpi=150)
    plt.close(fig)
