import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from common import RESULTS

INK, ACCENT, RULE = "#2d3142", "#bf4520", "#bfc0c0"
MM = 1 / 25.4
WIDTH = 190 * MM
HEIGHT = 86 * MM

SETS = [("Montgomery + Shenzhen", "Montgomery + Shenzhen", ACCENT, "o"), ("TBX11K", "TBX11K", INK, "s")]
METRICS = [("sensitivity TB", "Difference in sensitivity"), ("specificity TB", "Difference in specificity"), ("AUC TB vs Normal", "Difference in AUC, TB vs Normal")]
NUMBERS = {
    "original_labels": 1,
    "corrected_labels": 2,
    "adult_added": 3,
    "fine_tuned": 4,
    "weighted": 5,
    "adults_only": 6,
    "weighted_densenet169": 7,
    "weighted_resnet50": 8,
    "weighted_mobilenetv2": 9,
    "weighted_448": 10,
}
COMPARISONS = [
    ("corrected_labels", "original_labels", "Corrected labels"),
    ("adult_added", "corrected_labels", "+ Adult Non-TB images"),
    ("fine_tuned", "adult_added", "+ Fine-tuning"),
    ("weighted", "fine_tuned", "+ Class weights"),
    ("adults_only", "weighted", "Adults only"),
    ("weighted_densenet169", "weighted", "DenseNet169"),
    ("weighted_resnet50", "weighted", "ResNet50"),
    ("weighted_mobilenetv2", "weighted", "MobileNetV2"),
    ("weighted_448", "weighted", "448 × 448 pixels"),
]
OFFSET = 0.17


def style():
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "pdf.fonttype": 42,
    })


def clean_axes(ax):
    ax.grid(axis="x", color=RULE, lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)


def labels():
    return [f"({NUMBERS[c]}) {name} vs ({NUMBERS[r]})" for c, r, name in COMPARISONS]


def limits(table):
    low, high = table["low"].min(), table["high"].max()
    return (min(-0.1, round(low - 0.05, 1)), round(high + 0.05, 1))


def draw_panel(ax, table, metric, xlabel, xlim, letter):
    for index, (configuration, reference, _) in enumerate(COMPARISONS):
        for shift, (key, _, colour, marker) in zip((-OFFSET, OFFSET), SETS):
            row = table[(table.configuration == configuration) & (table.reference == reference) & (table.set == key) & (table.metric == metric)].iloc[0]
            y = index + shift
            ax.plot([row.low, row.high], [y, y], color=colour, lw=1.0, solid_capstyle="butt")
            ax.plot(row.value, y, marker=marker, ms=3.6, color=colour, mec=colour, ls="none")
    ax.axvline(0, color=INK, lw=0.8, ls=(0, (4, 3)))
    ax.set_xlim(*xlim)
    ax.set_ylim(len(COMPARISONS) - 0.5, -0.5)
    ax.set_xlabel(xlabel)
    clean_axes(ax)
    ax.text(-0.02, 1.02, f"({letter})", transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK, ha="right", va="bottom")


def legend(fig):
    handles = [Line2D([0], [0], color=c, marker=m, ms=3.6, lw=1.0, label=name) for _, name, c, m in SETS]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=2.0, columnspacing=2.5)


def main():
    style()
    table = pd.read_csv(RESULTS / "differences.csv")
    shown = table[table.set.isin([s[0] for s in SETS]) & table.metric.isin([m[0] for m in METRICS]) & table.configuration.isin([c for c, _, _ in COMPARISONS])]
    xlim = limits(shown)
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, HEIGHT), sharey=True)
    for ax, (metric, xlabel), letter in zip(axes, METRICS, "abc"):
        draw_panel(ax, shown, metric, xlabel, xlim, letter)
    axes[0].set_yticks(range(len(COMPARISONS)))
    axes[0].set_yticklabels(labels())
    fig.subplots_adjust(left=0.235, right=0.985, top=0.93, bottom=0.215, wspace=0.12)
    legend(fig)
    fig.savefig(RESULTS / "figure_2.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
