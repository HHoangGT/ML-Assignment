"""The figures of the report, with the names, colours and markers that they share with the tables.

results/figures/README.md has a caption for each figure and says what its error bars mean.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from paths import RESULTS

DATASETS = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "pets": "Oxford Pets", "paddy": "Paddy Doctor"}
FRACTIONS = {0.01: "1%", 0.1: "10%", 1.0: "100%"}

BACKBONES = {  # name, pre-training
    "dinov2_vitb14": ("DINOv2 ViT-B/14", "self-supervised, 142M images"),
    "dinov2_vits14": ("DINOv2 ViT-S/14", "self-supervised, 142M images"),
    "clip_vitb16": ("CLIP ViT-B/16", "contrastive, 400M image-text pairs"),
    "clip_vitb32": ("CLIP ViT-B/32", "contrastive, 400M image-text pairs"),
    "sup_rn50": ("Supervised ResNet-50", "ImageNet-1k with labels"),
    "simclr_rn50": ("SimCLR ResNet-50", "contrastive, ImageNet-1k without labels"),
    "scratch_rn50": ("Random ResNet-50", "none"),
    "metadata": ("Variety and age only", "none"),
}
NAMES = {key: name for key, (name, _) in BACKBONES.items()}
MAIN = ["dinov2_vitb14", "clip_vitb16", "sup_rn50", "simclr_rn50"]
METHODS = {"linear_probe": "Linear probe", "knn": "kNN", "finetune": "Fine-tuning"}
VARIANTS = {"l2": "L2 normalised", "post_proj": "after projection", "cls_patch_mean": "CLS + mean patch"}
ARMS = {"image": "Images", "burst": "Bursts", "session": "Sessions"}

# dataviz/scripts/validate_palette.py --pairs all: the four hues stay apart with colour-vision deficiency. Two of
# them have less than 3:1 contrast with white, so every backbone also has its own marker.
COLORS = {"dinov2": "#257de0", "clip": "#ec4647", "sup": "#00b894", "simclr": "#f2a600", "scratch": "#666666"}
COLORS |= {"metadata": "#666666"}
MARKERS = {"dinov2": "o", "clip": "s", "sup": "D", "simclr": "^", "scratch": "X", "metadata": "X"}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
COLUMN, PAGE = 3.3, 6.9  # inches
FILLS = [lambda color: "white", lambda color: 0.5 + 0.5 * np.array(to_rgb(color)), lambda color: color]  # by fraction

# 8 pt in print, because the figures are made in their final size. Type 42 embeds the fonts as TrueType.
plt.rcParams.update(
    {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8}
    | {"legend.fontsize": 8, "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 200}
    | {"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.grid": True}
    | {"grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.5}
    | {"text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED}
    | {"lines.markersize": 4.5, "legend.handlelength": 2.6, "figure.constrained_layout.use": True}
)


def save_figure(name: str, figure: Figure) -> None:
    # Without a date, a second run writes the same bytes.
    figure.savefig(RESULTS / "figures" / f"{name}.pdf", metadata={"CreationDate": None})
    figure.savefig(RESULTS / "figures" / f"{name}.png")
    plt.close(figure)


def style(backbone: str, filled: bool = True) -> dict:
    family = backbone.split("_")[0]
    color = COLORS[family]
    return {"color": color, "marker": MARKERS[family], "mfc": color if filled else "white", "mec": color}


def legend_key(backbone: str) -> Line2D:
    return Line2D([], [], label=NAMES[backbone], **style(backbone))


def label_axis(ax: Axes) -> None:
    ax.set_xscale("log")
    ax.set_xticks([100 * f for f in FRACTIONS], list(FRACTIONS.values()))
    ax.minorticks_off()
    ax.set_xlim(0.7, 145)
    ax.grid(axis="x", visible=False)


def draw_curve(ax: Axes, rows: pd.DataFrame, shift: float = 0, **look) -> None:
    """Score against label fraction. shift separates the bars.

    The bars match the few_label table: the standard deviation over the labelled subsets at 1% and 10%, and the
    interval over the test images at 100%, where the seeds share the training images.
    """
    x = 100 * rows["fraction"] * 10**shift
    is_full = rows["fraction"] == 1
    below = rows["seed_std"].mask(is_full, rows["value"] - rows["low"])
    above = rows["seed_std"].mask(is_full, rows["high"] - rows["value"])
    ax.errorbar(x, rows["value"], [below, above], elinewidth=1, **look)


def score_figures(scores: pd.DataFrame, zero_shot: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 4, figsize=(PAGE, 2.5))
    for ax, (dataset, name) in zip(axes, DATASETS.items()):
        for i, backbone in enumerate(MAIN):
            rows = scores.query("dataset == @dataset and backbone == @backbone and method == 'linear_probe'")
            draw_curve(ax, rows, 0.05 * (i - 1.5), **style(backbone))
        clip = zero_shot.query("dataset == @dataset and backbone == 'clip_vitb16' and prompts != 'single'")
        reference = clip["value"].item()
        ax.axhline(reference, color=MUTED, linestyle=(0, (4, 3)), linewidth=1)
        ax.annotate(f"{reference:.1f}", (0.75, reference), xytext=(0, 2), textcoords="offset points", color=MUTED)
        ax.set_title(name)
        label_axis(ax)
    axes[0].set_ylabel("Score (%)")
    figure.supxlabel("Labelled training images", fontsize=8)
    key = Line2D([], [], color=MUTED, linestyle=(0, (4, 3)), linewidth=1, label="Zero-shot CLIP ViT-B/16")
    figure.legend(handles=[*map(legend_key, MAIN), key], loc="outside upper center", ncols=3)
    save_figure("few_label", figure)

    looks = {"finetune": (True, "-"), "linear_probe": (False, "--"), "knn": (False, ":")}
    figure, axes = plt.subplots(2, 4, figsize=(PAGE, 3.6), sharex=True, sharey="row")
    for row_axes, dataset in zip(axes, ("cifar100", "paddy")):
        for ax, backbone in zip(row_axes, MAIN):
            for i, (method, (filled, line)) in enumerate(looks.items()):
                rows = scores.query("dataset == @dataset and backbone == @backbone and method == @method")
                draw_curve(ax, rows, 0.05 * (1 - i), linestyle=line, **style(backbone, filled))
            label_axis(ax)
        row_axes[0].set_ylabel(f"{DATASETS[dataset]}\naccuracy (%)")
    for ax, backbone in zip(axes[0], MAIN):
        ax.set_title(NAMES[backbone])
    scratch = scores.query("backbone == 'scratch_rn50'")
    draw_curve(axes[0, 2], scratch, **style("scratch_rn50"))
    figure.supxlabel("Labelled training images", fontsize=8)
    keys = [
        Line2D([], [], color=INK, linestyle=line, marker="o", mfc=INK if filled else "white", label=METHODS[method])
        for method, (filled, line) in looks.items()
    ]
    if len(scratch):
        keys.append(legend_key("scratch_rn50"))
    figure.legend(handles=keys, loc="outside upper center", ncols=4)
    save_figure("methods", figure)


def group_split_figure(group_split: pd.DataFrame) -> None:
    f1 = group_split.groupby(["backbone", "arm"])["macro_f1"].agg(["mean", "std"])
    figure, ax = plt.subplots(figsize=(COLUMN, 2.9))
    for i, backbone in enumerate([*MAIN, "metadata"]):
        rows, x = f1.loc[backbone].loc[list(ARMS)], np.arange(3) + 0.06 * (i - 2)
        ax.errorbar(x, rows["mean"], rows["std"], elinewidth=1, clip_on=False, **style(backbone))
    ax.set_xticks(range(3), ARMS.values())
    ax.set_xlabel("Held out for the test")
    ax.set_ylabel("Macro F1 (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    keys = [legend_key(name) for name in [*MAIN, "metadata"]]
    figure.legend(handles=keys, loc="outside upper center", ncols=2, handlelength=1.8, columnspacing=1)
    save_figure("group_split", figure)


def reproduction_figure(reproduction: pd.DataFrame, zero_shot: pd.DataFrame) -> None:
    zero_shot = zero_shot.dropna(subset="paper").assign(source="clip_table_11")
    table = pd.concat([reproduction, zero_shot])
    rows = list(table[["source", "backbone"]].drop_duplicates().itertuples(index=False))
    papers = {"clip_table_10": "CLIP Tab. 10", "clip_table_11": "zero-shot, Tab. 11"}
    papers |= {"dinov2_table_8": "DINOv2 Tab. 8", "simclr_table_b5": "SimCLR Tab. B.5"}
    figure, axes = plt.subplots(1, 3, figsize=(PAGE, 2.5), sharex=True, sharey=True)
    for ax, dataset in zip(axes, ("cifar10", "cifar100", "pets")):
        ax.axvspan(-1, 1, color=GRID, linewidth=0)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        for y, (source, backbone) in enumerate(rows):
            cell = table.query("dataset == @dataset and source == @source and backbone == @backbone")
            difference = cell["difference"].item()
            is_small = backbone in ("clip_vitb32", "dinov2_vits14")
            ax.plot(difference, y, **style(backbone, not is_small), linestyle="")
            if abs(difference) > 1:
                side = np.sign(difference)
                text, align = f"{difference:+.1f}".replace("-", "−"), "right" if side < 0 else "left"
                ax.annotate(text, (difference, y), (6 * side, 0), textcoords="offset points", va="center", ha=align)
        ax.set_title(DATASETS[dataset])
        ax.set(xlim=(-7, 4.5), xticks=[-4, -2, 0, 2, 4])
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(rows)), [f"{NAMES[b]} ({papers[s]})" for s, b in rows], color=INK)
    axes[0].invert_yaxis()
    axes[1].set_xlabel("Ours minus paper (points), band: 1 point")
    save_figure("reproduction", figure)


def ablation_variants(intervals: pd.DataFrame) -> list[tuple[str, str]]:
    found = set(intervals.loc["ablation"].index.droplevel(["dataset", "fraction"]))
    return [(backbone, variant) for backbone in MAIN for variant in VARIANTS if (backbone, variant) in found]


def ablation_figure(intervals: pd.DataFrame) -> None:
    rows = ablation_variants(intervals)
    figure, axes = plt.subplots(1, 4, figsize=(PAGE, 3.2), sharey=True)
    for ax, (dataset, name) in zip(axes, DATASETS.items()):
        ax.axvline(0, color=MUTED, linewidth=0.8)
        for y, (backbone, variant) in enumerate(rows):
            for i, fraction in enumerate(FRACTIONS):
                cell = intervals.loc[("ablation", dataset, backbone, variant, fraction)]
                error = [[cell["value"] - cell["low"]], [cell["high"] - cell["value"]]]
                look = style(backbone)
                look["mfc"] = FILLS[i](look["color"])
                ax.errorbar(cell["value"], y + 0.24 * (i - 1), xerr=error, elinewidth=1, **look)
        ax.set_title(name)
        ax.grid(axis="y", visible=False)
    labels = [f"{NAMES[backbone]}\n{VARIANTS[variant]}" for backbone, variant in rows]
    axes[0].set_yticks(range(len(rows)), labels, color=INK)
    axes[0].invert_yaxis()
    figure.supxlabel("Change of the linear probe (points)", fontsize=8)
    keys = [
        Line2D([], [], color=INK, linestyle="", marker="o", mfc=fill(INK), label=f"{label} of the labels")
        for label, fill in zip(FRACTIONS.values(), FILLS)
    ]
    figure.legend(handles=keys, loc="outside upper center", ncols=3)
    save_figure("ablation", figure)


def confusion_figure() -> None:
    table = pd.read_csv(RESULTS / "paddy_confusion.csv")
    counts = table.pivot(index="true", columns="predicted", values="images")
    percent = 100 * counts.div(counts.sum(axis=1), axis=0)
    figure, ax = plt.subplots(figsize=(COLUMN, 3.4))
    ax.imshow(percent, cmap="Blues", vmin=0, vmax=100)
    for (y, x), value in np.ndenumerate(percent.to_numpy()):
        if value >= 0.5:
            ax.text(x, y, f"{value:.0f}", ha="center", va="center", color="white" if value > 60 else INK)
    ax.set_xticks(range(len(percent)), percent.columns, rotation=90)
    ax.set_yticks(range(len(percent)), percent.index)
    ax.set_xlabel("Predicted (% of the true class)")
    ax.set_ylabel("True")
    ax.grid(visible=False)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=INK)
    save_figure("paddy_confusion", figure)
