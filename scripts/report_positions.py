"""Summarize the paired eight-frame position experiment."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    with (args.results / "metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    config = json.loads((args.results / "config.json").read_text())
    lookup = {(r["model"], r["condition"]): r for r in rows}
    conditions = ("complete", "random", "block", "ed", "es", "systole", "diastole")
    labels = ("Complete", "Random", "Random block", "Around ED", "Around ES",
              "Mid-systole", "Post-ES diastole")
    models = (("baseline", "R(2+1)D-18"), ("mamba", "Mamba-style"))
    lines = ["# Missing-frame position on the official TEST set", "",
             f"Same {config['evaluated_n']} eligible TEST videos, one 32-frame clip per video. "
             "Every incomplete condition removes exactly eight frames (25%). "
             "Both models receive the same shortened clip in each condition.", "",
             "| Condition | Baseline MAE | Mamba MAE | Baseline ΔMAE | Mamba ΔMAE | "
             "Baseline bias | Mamba bias |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for condition, label in zip(conditions, labels):
        b, m = lookup[("baseline", condition)], lookup[("mamba", condition)]
        lines.append(f"| {label} | {float(b['mae']):.3f} | {float(m['mae']):.3f} | "
                     f"{float(b['delta_mae']):+.3f} | {float(m['delta_mae']):+.3f} | "
                     f"{float(b['bias']):+.3f} | {float(m['bias']):+.3f} |")
    lines += ["", "MAE and ΔMAE are EF percentage points. Bias is mean(predicted EF − reference EF); "
              "a negative value means underestimation. The mid-systole block stays strictly "
              "between traced ED and ES; the post-ES diastole block stays after ES. "
              "ED/ES were inferred from the two traced LV areas. Diastole is a proxy because "
              "the next ED is not annotated.", ""]
    if "source" in config:
        lines += [f"Exact-phase subset: {config['evaluated_n']} of the "
                  f"{config['evaluated_n'] + config['excluded_from_broad_position_set']} "
                  "phase-eligible TEST videos. Both traced ED and ES frames are exactly "
                  "present in the sampled stride-2 clip. The other phase-eligible clips "
                  "have an ED sample one original frame away; their results are kept "
                  "separately as a near-phase sensitivity analysis.", ""]
    else:
        lines += [f"Near-phase subset: {config['eligible_total']} of "
                  f"{config['official_test_n']} TEST videos. ES is exact; ED may be "
                  "one original frame away. Clips that could not fit all four eight-frame "
                  "blocks were excluded. Use the exact-phase subset for the strict "
                  "assignment result.", ""]
    lines += ["This is a separate subset from the main 1,276-video missing-ratio "
              "evaluation.", "",
              "![MAE by missing-frame position](position_mae.png)", ""]
    (args.results / "position_summary.md").write_text("\n".join(lines))

    x = np.arange(len(conditions))
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    for offset, (model, label), color in zip((-.19, .19), models, ("#1f77b4", "#d95f02")):
        y = [float(lookup[(model, c)]["mae"]) for c in conditions]
        ax.bar(x + offset, y, .37, label=label, color=color)
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.set_ylabel("MAE (EF percentage points)")
    ax.set_title(f"Effect of removing eight frames by position (TEST subset, n={config['evaluated_n']})")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    fig.savefig(args.results / "position_mae.png", dpi=220)
    fig.savefig(args.results / "position_mae.svg")
    plt.close(fig)
    print(f"Saved position summary and figure to {args.results}")


if __name__ == "__main__":
    main()
