"""Every table and figure of the report, from the files in results/ alone.

Tables go to results/tables as CSV and LaTeX (packages booktabs and adjustbox), figures to results/figures as PDF
and PNG.
"""

import json
import re

import numpy as np
import pandas as pd

import figures
from figures import ARMS, BACKBONES, DATASETS, FRACTIONS, MAIN, METHODS, NAMES, VARIANTS, ablation_variants
from paths import RESULTS

METRICS = {"accuracy": "accuracy", "mean_per_class": "mean per-class accuracy"}
SEEDS = [0, 1, 2]
FINETUNED = {name: ["cifar100", "paddy"] for name in ("dinov2_vitb14", "clip_vitb16", "sup_rn50")}
FINETUNED |= {"scratch_rn50": ["cifar100"]}
SOURCES = {
    "clip_table_10": "CLIP, Table 10",
    "dinov2_table_8": "DINOv2, Table 8",
    "simclr_table_b5": "SimCLR, Table B.5",
}


def mean_std(values: pd.Series) -> str:
    return f"{values.mean():.1f} ± {values.std():.1f}" if len(values) > 1 else f"{values.mean():.1f}"


def with_interval(row: pd.Series) -> str:
    return f"{row['value']:.1f} [{row['low']:.1f}, {row['high']:.1f}]"


def change(row: pd.Series) -> str:
    text = f"{row['value']:+.1f} [{row['low']:+.1f}, {row['high']:+.1f}]"
    return re.sub(r"[+-](0\.0)", r"\1", text)


def write_table(name: str, rows: list[dict], caption: str) -> None:
    """The same cells as CSV and as LaTeX. A new value in the first column starts a new block."""
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "tables" / f"{name}.csv", index=False)

    def tex(text: object) -> str:
        text = re.sub(r"([%&_#])", r"\\\1", str(text)).replace("±", r"$\pm$").replace("−", "$-$")
        return re.sub(r"(^|[\[ ])([+-])(?=\d)", r"\1$\2$", text)

    lines = []
    previous = None
    for row in table.itertuples(index=False):
        if previous is not None and row[0] != previous and table.iloc[:, 0].duplicated().any():
            lines.append(r"\midrule")
        first = "" if row[0] == previous else tex(row[0])
        lines.append(" & ".join([first, *map(tex, row[1:])]) + r" \\")
        previous = row[0]
    is_text = [table[column].astype(str).str.contains("[A-Za-z]").any() for column in table]
    document = [
        r"\begin{table}[t]",
        r"\centering\small\setlength{\tabcolsep}{4pt}\setlength{\belowcaptionskip}{6pt}",
        rf"\caption{{{tex(caption)}}}",
        rf"\label{{tab:{name}}}",
        r"\begin{adjustbox}{max width=\linewidth}",
        rf"\begin{{tabular}}{{{''.join('l' if text else 'r' for text in is_text)}}}",
        r"\toprule",
        " & ".join(map(tex, table.columns)) + r" \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{adjustbox}",
        r"\end{table}",
    ]
    (RESULTS / "tables" / f"{name}.tex").write_text("\n".join(document) + "\n")


def read_finetune() -> pd.DataFrame:
    """The finished final runs. Prints the ones that are missing."""
    columns = ["backbone", "dataset", "fraction", "seed", "learning_rate", "value", "seconds", "peak_gpu_memory_mib"]
    files = sorted((RESULTS / "finetune").glob("final_*.json"))
    runs = pd.DataFrame([json.loads(path.read_text()) for path in files], columns=columns)
    done = set(zip(runs["backbone"], runs["dataset"], runs["fraction"], runs["seed"]))
    for backbone, datasets in FINETUNED.items():
        for dataset in datasets:
            for fraction in FRACTIONS:
                seeds = [seed for seed in SEEDS if (backbone, dataset, fraction, seed) not in done]
                if seeds:
                    print(f"missing fine-tuning: {backbone} {dataset} {FRACTIONS[fraction]} seeds {seeds}")
    return runs


def setup_tables(extraction: pd.DataFrame) -> None:
    sizes = pd.read_csv(RESULTS / "datasets.csv").set_index("dataset")
    subsets = pd.read_csv(RESULTS / "label_subsets.csv").query("seed == 0").set_index(["dataset", "fraction"])
    rows = []
    for dataset, name in DATASETS.items():
        size = sizes.loc[dataset]
        row = {"Dataset": name, "Classes": size["classes"], "Metric": METRICS[size["metric"]]}
        row |= {f"Train {label}": subsets.loc[(dataset, f), "images"] for f, label in FRACTIONS.items()}
        smallest, largest = subsets.loc[(dataset, 0.01), ["smallest_class", "largest_class"]]
        row["Per class at 1%"] = smallest if smallest == largest else f"{smallest} to {largest}"
        rows.append(row | {"Test": size["test_images"]})
    bursts = sizes.loc["paddy", "test_units"]
    caption = "Datasets, test metric and number of labelled images at each label fraction. The subsets of seeds 0, 1 "
    caption += f"and 2 have equal sizes. The test images of Paddy Doctor come from {bursts} bursts."
    write_table("datasets", rows, caption)

    rows = []
    for backbone in (name for name in BACKBONES if name in set(extraction["backbone"])):
        run = extraction[extraction["backbone"] == backbone].iloc[0]
        feature = "pre_proj" if "clip" in backbone else "cls" if "dinov2" in backbone else "pool"
        label = {"pre_proj": "CLS before projection", "cls": "CLS", "pool": "average pool"}[feature]
        rows.append(
            {
                "Backbone": NAMES[backbone],
                "Pre-training": BACKBONES[backbone][1],
                "Parameters (M)": f"{run['parameters'] / 1e6:.1f}",
                "Feature": label,
                "Size": run["feature_dims"][feature],
            }
        )
    write_table("backbones", rows, "Image encoders, without a classification head, and the feature that is probed.")


def paper_tables(reproduction: pd.DataFrame, zero_shot: pd.DataFrame) -> None:
    order = {dataset: i for i, dataset in enumerate(DATASETS)}
    probes = reproduction.groupby(["source", "backbone"], sort=False).ngroup()
    reproduction = reproduction.iloc[np.lexsort([reproduction["dataset"].map(order), probes])]
    rows = [
        {
            "Paper": SOURCES[row.source],
            "Backbone": NAMES[row.backbone],
            "Dataset": DATASETS[row.dataset],
            "Ours": f"{row.mean:.2f} ± {row.std:.2f}",
            "Reported": f"{row.paper:.1f}",
            "Difference": f"{row.difference:+.2f}",
        }
        for row in reproduction.itertuples()
    ]
    caption = "Linear probes with the protocol of each paper against the reported values, in percent. Mean and "
    caption += "standard deviation over 3 random validation splits."
    write_table("reproduction", rows, caption)

    prompts = {"ensemble": "paper", "single": "single", "own": "own"}
    rows = [
        {
            "Dataset": DATASETS[row.dataset],
            "Backbone": NAMES[row.backbone],
            "Prompts": f"{prompts[row.prompts]} ({row.templates})",
            "Ours": f"{row.value:.2f}",
            "Reported": "--" if np.isnan(row.paper) else f"{row.paper:.1f}",
            "Difference": "--" if np.isnan(row.paper) else f"{row.difference:+.2f}",
        }
        for row in zero_shot.sort_values("dataset", key=lambda x: x.map(order), kind="stable").itertuples()
    ]
    caption = "Zero-shot CLIP against CLIP, Table 11, in percent. The number of prompt templates is in brackets. "
    caption += "The single prompt is “a photo of a [class].” No paper reports Paddy Doctor, where chance is 10%."
    write_table("zero_shot", rows, caption)


def few_label_table(few_label: pd.DataFrame, intervals: pd.DataFrame) -> None:
    runs = few_label.groupby(["dataset", "backbone", "method", "fraction"])["value"]
    rows = []
    for dataset, name in DATASETS.items():
        for method in ("linear_probe", "knn"):
            for backbone in MAIN:
                row = {"Dataset": name, "Method": METHODS[method], "Backbone": NAMES[backbone]}
                row |= {FRACTIONS[f]: mean_std(runs.get_group((dataset, backbone, method, f))) for f in (0.01, 0.1)}
                full = intervals.loc[("score", dataset, backbone, method, 1.0)]
                rows.append(row | {"100%": with_interval(full)})
    caption = "Frozen features with 1%, 10% and 100% of the labels, in percent. At 1% and 10%: mean and standard "
    caption += "deviation over 3 labelled subsets. At 100% all seeds share the training images, so the brackets hold "
    caption += "the 95% bootstrap interval over the test images (over the bursts on Paddy Doctor)."
    write_table("few_label", rows, caption)


def finetune_table(finetune: pd.DataFrame, few_label: pd.DataFrame, intervals: pd.DataFrame) -> None:
    keys = ["dataset", "backbone", "fraction"]
    runs = dict(list(finetune.groupby(keys)))
    for (dataset, backbone, fraction), run in runs.items():
        score = ("score", dataset, backbone, "finetune", fraction)
        stored = intervals.loc[score] if score in intervals.index else None
        if stored is None or stored["seeds"] != len(run) or abs(stored["value"] - run["value"].mean()) > 1e-3:
            raise ValueError(f"run intervals.py first: results/intervals.csv is older than the runs of {score[1:]}")
    probes = few_label.query("method == 'linear_probe'").groupby(keys)["value"]
    rows = []
    for dataset in ("cifar100", "paddy"):
        for backbone in (name for name, datasets in FINETUNED.items() if dataset in datasets):
            for fraction, label in FRACTIONS.items():
                row = {"Dataset": DATASETS[dataset], "Backbone": NAMES[backbone], "Labels": label}
                row |= dict.fromkeys(["LR (1e-4)", "Linear probe", "Fine-tuning"], "--")
                row |= dict.fromkeys(["Difference", "Seed std"], "--")
                cell = (dataset, backbone, fraction)
                if backbone in MAIN:
                    probe = probes.get_group(cell)
                    # At 100% the seeds of the probe share everything but the validation split.
                    row["Linear probe"] = f"{probe.mean():.1f}" if fraction == 1 else mean_std(probe)
                if cell in runs:
                    run = runs[cell]
                    row["LR (1e-4)"] = f"{1e4 * run['learning_rate'].iloc[0]:g}"
                    row["Fine-tuning"] = mean_std(run["value"])
                    if len(run) < len(SEEDS):
                        row["Fine-tuning"] += f" ({len(run)} of {len(SEEDS)} seeds)"
                difference = ("method", dataset, backbone, "finetune", fraction)
                if difference in intervals.index:
                    row["Difference"] = change(intervals.loc[difference])
                    row["Seed std"] = f"{intervals.loc[difference, 'seed_std']:.1f}".replace("nan", "--")
                rows.append(row)
    caption = "Fine-tuning against the linear probe on the same labelled images, in percent. Values: mean and standard "
    caption += "deviation over the seeds. Difference: paired over the seeds that both have, with the 95% bootstrap "
    caption += "interval over the test images (bursts on Paddy Doctor). Seed std: standard deviation of the difference "
    caption += "over the seeds, which the interval does not cover. LR: peak learning rate in units of 1e-4, chosen on "
    caption += "20% of the labelled images of seed 0."
    write_table("finetune", rows, caption)


def ablation_table(intervals: pd.DataFrame) -> None:
    rows = []
    for dataset, name in DATASETS.items():
        for backbone, variant in ablation_variants(intervals):
            row = {"Dataset": name, "Backbone": NAMES[backbone], "Feature": VARIANTS[variant]}
            for fraction, label in FRACTIONS.items():
                row[label] = change(intervals.loc[("ablation", dataset, backbone, variant, fraction)])
            rows.append(row)
    caption = "Change of the linear probe, in points, when the default feature is replaced. Defaults: CLS token for "
    caption += "DINOv2, CLS token before the projection for CLIP, average pool for ResNet-50, none normalised. Mean "
    caption += "over 3 seeds with the paired 95% bootstrap interval over the test images (bursts on Paddy Doctor). "
    caption += "The interval does not cover the choice of the labelled images."
    write_table("ablation", rows, caption)


def group_split_table(group_split: pd.DataFrame) -> None:
    f1 = group_split.groupby(["backbone", "arm"])["macro_f1"]
    table = pd.read_csv(RESULTS / "group_split_differences.csv").query("metric == 'macro_f1'")
    differences = table.set_index(["arm", "backbone"])
    rows = []
    for backbone in [*MAIN, "metadata"]:
        row = {"Backbone": NAMES[backbone]} | {ARMS[arm]: mean_std(f1.get_group((backbone, arm))) for arm in ARMS}
        for a, b in (("image", "burst"), ("burst", "session")):
            difference = differences.loc[(f"{a} - {b}", backbone)]
            text = f"{difference['difference']:.1f} ± {difference['ci95_corrected']:.1f}"
            row[f"{ARMS[a]} − {ARMS[b].lower()}"] = text
        rows.append(row)
    caption = "Macro F1 on Paddy Doctor, in percent, when single images, whole bursts or whole sessions are held out. "
    caption += "A session is a pair of variety and age, as a stand-in for the capture session that the dataset does "
    caption += "not record. Mean and standard deviation over 10 random splits. The differences carry the half width of "
    caption += "the 95% interval of Nadeau and Bengio (2003)."
    write_table("group_split", rows, caption)


def cost_table(extraction: pd.DataFrame, few_label: pd.DataFrame, finetune: pd.DataFrame) -> None:
    probe = few_label.query("method == 'linear_probe' and fraction == 1").groupby(["dataset", "backbone"])["seconds"]
    runs = dict(list(finetune.groupby(["dataset", "backbone", "fraction"])))
    rows = []
    for dataset in ("cifar100", "paddy"):
        for backbone in (*MAIN, "scratch_rn50"):
            if backbone == "scratch_rn50" and dataset not in FINETUNED[backbone]:
                continue
            row = {"Dataset": DATASETS[dataset], "Backbone": NAMES[backbone]}
            # The random ResNet-50 has the layers of the supervised one, and its features are never extracted.
            source = "sup_rn50" if backbone == "scratch_rn50" else backbone
            run = extraction.query("dataset == @dataset and backbone == @source").iloc[0]
            row |= {"Params": f"{run['parameters'] / 1e6:.1f}", "Extract": "--", "Mem.": "--", "Probe": "--"}
            if backbone in MAIN:
                row["Extract"] = f"{run['seconds'] / 60:.1f}"
                row["Mem."] = f"{run['peak_gpu_memory_mib'] / 1024:.1f}"
                row["Probe"] = f"{probe.get_group((dataset, backbone)).mean() / 60:.1f}"
            tuned = [runs[cell] for f in FRACTIONS if (cell := (dataset, backbone, f)) in runs]
            memory = max((run["peak_gpu_memory_mib"].max() for run in tuned), default=None)
            row["Tune mem."] = f"{memory / 1024:.1f}" if memory else "--"
            for fraction, label in FRACTIONS.items():
                cell = (dataset, backbone, fraction)
                row[label] = f"{runs[cell]['seconds'].mean() / 60:.0f}" if cell in runs else "--"
            rows.append(row)
    caption = "Parameters in millions, mean time in minutes and peak GPU memory in GiB. Extract and Mem.: features of "
    caption += "all images. Probe: search for C and the final fit with 100% of the labels. Tune mem., 1%, 10% and "
    caption += "100%: one final fine-tuning run with the prediction of the test images, without the search for the "
    caption += "learning rate. The GPUs were shared with other jobs, so the times are upper bounds."
    write_table("cost", rows, caption)


def main() -> None:
    for folder in ("tables", "figures"):
        (RESULTS / folder).mkdir(exist_ok=True)
    files = sorted((RESULTS / "extraction").glob("*.json"))
    extraction = pd.DataFrame([json.loads(path.read_text()) for path in files])
    reproduction = pd.read_csv(RESULTS / "reproduction_summary.csv")
    zero_shot = pd.read_csv(RESULTS / "zero_shot.csv")
    few_label = pd.read_csv(RESULTS / "few_label.csv")
    group_split = pd.read_csv(RESULTS / "group_split.csv")
    finetune = read_finetune()
    keys = ["comparison", "dataset", "backbone", "method", "fraction"]
    intervals = pd.read_csv(RESULTS / "intervals.csv").set_index(keys).sort_index()

    setup_tables(extraction)
    paper_tables(reproduction, zero_shot)
    few_label_table(few_label, intervals)
    finetune_table(finetune, few_label, intervals)
    ablation_table(intervals)
    group_split_table(group_split)
    cost_table(extraction, few_label, finetune)

    figures.score_figures(intervals.loc["score"].reset_index(), zero_shot)
    figures.group_split_figure(group_split)
    figures.reproduction_figure(reproduction, zero_shot)
    figures.ablation_figure(intervals)
    figures.confusion_figure()


if __name__ == "__main__":
    main()
