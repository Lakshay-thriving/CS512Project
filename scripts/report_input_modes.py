"""Format the paired four-mode input-handling experiment."""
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
    lookup = {(r["model"], r["pattern"], r["mode"]): r for r in rows}
    modes = ("remove", "zero", "repeat", "interpolate")
    patterns = ("random", "block")
    labels = {"remove": "Removal", "zero": "Zero fill", "repeat": "Repeat",
              "interpolate": "Interpolation"}
    lines = ["# Input-handling study", "",
             f"Official TEST set: {config['evaluated_n']} paired videos, "
             f"{config['ratio']:.0%} of the 32 sampled frames missing. "
             "The two models use the same source clip and missing-frame mask for each row.", "",
             "| Missing pattern | Input method | Baseline MAE | Mamba MAE | "
             "Baseline shift | Mamba shift |",
             "|---|---|---:|---:|---:|---:|"]
    for pattern in patterns:
        for mode in modes:
            b, m = lookup[("baseline", pattern, mode)], lookup[("mamba", pattern, mode)]
            lines.append(f"| {pattern.capitalize()} | {labels[mode]} | "
                         f"{float(b['mae']):.3f} | {float(m['mae']):.3f} | "
                         f"{float(b['prediction_shift']):.3f} | "
                         f"{float(m['prediction_shift']):.3f} |")
    lines += ["", "MAE and prediction shift are in EF percentage points. Removal is the "
              "pre-registered main comparison. The other methods are a test-time "
              "input-handling study using the same trained checkpoints; neither model "
              "was retrained for the filled inputs. For Mamba, filled frames are treated "
              "as observed at consecutive times, because they occupy all 32 positions.", "",
              "![MAE by input-handling method](input_modes_mae.png)", ""]
    (args.results / "input_modes_summary.md").write_text("\n".join(lines))

    x = np.arange(len(modes))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True, layout="constrained")
    for ax, pattern in zip(axes, patterns):
        for offset, model, label, color in ((-.19, "baseline", "R(2+1)D-18", "#1f77b4"),
                                             (.19, "mamba", "Mamba-style", "#d95f02")):
            y = [float(lookup[(model, pattern, mode)]["mae"]) for mode in modes]
            ax.bar(x + offset, y, .37, label=label, color=color)
        ax.set_title("Random missing positions" if pattern == "random" else
                     "Consecutive missing block")
        ax.set_xticks(x, [labels[m] for m in modes], rotation=20, ha="right")
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("MAE (EF percentage points)")
    axes[0].legend(frameon=False)
    fig.suptitle(f"Input handling at {config['ratio']:.0%} missing frames "
                 f"(TEST, n={config['evaluated_n']})")
    fig.savefig(args.results / "input_modes_mae.png", dpi=220)
    fig.savefig(args.results / "input_modes_mae.svg")
    plt.close(fig)
    print(f"Saved summary and figure to {args.results}")


if __name__ == "__main__":
    main()
