"""Plot mean MC-dropout spread against missing ratio."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    with (args.results / "metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    config = json.loads((args.results / "config.json").read_text())
    lookup = {(r["pattern"], float(r["ratio"])): r for r in rows}
    ratios = (0., .1, .25, .5, .75)
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    for pattern, label, color in (("random", "Random removal", "#1f77b4"),
                                  ("block", "Block removal", "#d95f02")):
        values = [float(lookup[("complete", 0.)]["mean_mc_std"])] + [
            float(lookup[(pattern, r)]["mean_mc_std"]) for r in ratios[1:]]
        ax.plot([100 * r for r in ratios], values, marker="o", linewidth=2,
                label=label, color=color)
    ax.set_xticks([0, 10, 25, 50, 75])
    ax.set_xlabel("Frames removed (%)")
    ax.set_ylabel("Mean MC-dropout standard deviation (EF points)")
    ax.set_ylim(bottom=0)
    ax.set_title(f"Mamba prediction spread (TEST, n={config['sample_n']}, "
                 f"{config['passes']} passes/video)")
    ax.grid(alpha=.25)
    ax.legend(frameon=False)
    fig.savefig(args.results / "mc_spread.png", dpi=220)
    fig.savefig(args.results / "mc_spread.svg")
    plt.close(fig)
    print(f"Saved uncertainty figure to {args.results}")


if __name__ == "__main__":
    main()
