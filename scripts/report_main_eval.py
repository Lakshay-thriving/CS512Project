"""Render the original paired TEST metrics as assignment tables and an MAE plot."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RATIOS = (0.0, 0.1, 0.25, 0.5, 0.75)
ACTUAL_RATIOS = tuple(round(32 * ratio) / 32 for ratio in RATIOS)
PATTERNS = ("random", "block")
MODELS = (("baseline", "R(2+1)D-18 baseline"),
          ("mamba", "Mamba-style model"))
METRICS = (("mae", "MAE (EF points)"),
           ("mse", "MSE (EF points²)"),
           ("rmse", "RMSE (EF points)"),
           ("r2", "R²"),
           ("mape", "MAPE (%)"),
           ("pearson", "Pearson r"),
           ("prediction_shift", "Prediction shift (EF points)"),
           ("bias", "Signed bias (EF points)"),
           ("delta_mae", "ΔMAE (EF points)"),
           ("relative_delta_mae", "Relative ΔMAE"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.metrics.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    lookup = {(r["model"], r["pattern"], float(r["ratio"])): r for r in rows}

    def value(model, pattern, ratio, field):
        key = (model, "complete" if ratio == 0 else pattern, ratio)
        return float(lookup[key][field])

    # Fail before writing a partial report if any planned condition is absent.
    for pattern in PATTERNS:
        for model, _ in MODELS:
            for ratio in RATIOS:
                value(model, pattern, ratio, "mae")

    args.output.mkdir(parents=True, exist_ok=True)
    report = ["# Main EF evaluation — original models", "",
              f"Official EchoNet-Dynamic TEST set, n = {int(float(rows[0]['n']))} videos. "
              "One fixed 32-frame, stride-2 clip per video; the same removed frames "
              "are used for both models. MAE, RMSE, and ΔMAE are EF percentage points.", ""]
    for pattern in PATTERNS:
        report += [f"## {pattern.capitalize()} missing frames", "",
                   "| Model | Metric | 0% (complete) | 10% | 25% | 50% | 75% |",
                   "|---|---|---:|---:|---:|---:|---:|"]
        for model, label in MODELS:
            for field, name in METRICS:
                cells = [f"{value(model, pattern, ratio, field):.3f}" for ratio in RATIOS]
                report.append("| " + " | ".join([label, name, *cells]) + " |")
        report.append("")
    report += ["ΔMAE = MAE at the missing ratio − MAE at 0%; "
               "relative ΔMAE = ΔMAE / MAE at 0%.", "",
               "![MAE versus missing ratio](mae_vs_missing_ratio.png)", ""]
    report += ["## Robustness AUC", "",
               "Trapezoidal area under MAE versus actual missing fraction from 0 to 0.75. "
               "The nominal 10% condition removes 3/32 frames (9.375%). "
               "Lower is better. Dividing the AUC by 0.75 gives the average MAE over this range.", "",
               "| Model | Pattern | AUC | Average MAE across ratio range |",
               "|---|---|---:|---:|"]
    with (args.output / "robustness_auc.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "pattern", "auc_mae_ratio_0_to_0.75", "normalized_auc_mae"])
        for model, label in MODELS:
            for pattern in PATTERNS:
                y = [value(model, pattern, ratio, "mae") for ratio in RATIOS]
                auc = sum((r2 - r1) * (y1 + y2) / 2
                          for r1, r2, y1, y2 in zip(ACTUAL_RATIOS, ACTUAL_RATIOS[1:], y, y[1:]))
                writer.writerow([model, pattern, auc, auc / .75])
                report.append(f"| {label} | {pattern} | {auc:.3f} | {auc/.75:.3f} |")
    report.append("")
    (args.output / "main_eval_tables.md").write_text("\n".join(report))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True, layout="constrained")
    colors = {"baseline": "#1f77b4", "mamba": "#d95f02"}
    for ax, pattern in zip(axes, PATTERNS):
        for model, label in MODELS:
            ax.plot([r * 100 for r in ACTUAL_RATIOS],
                    [value(model, pattern, r, "mae") for r in RATIOS],
                    marker="o", linewidth=2.2, markersize=5.5,
                    color=colors[model], label=label)
        ax.set_title(f"{pattern.capitalize()} removal")
        ax.set_xlabel("Frames removed (%)")
        ax.set_xticks([0, 9.375, 25, 50, 75], ["0", "9.4", "25", "50", "75"])
        ax.grid(alpha=0.25)
        ax.set_xlim(-2, 77)
    axes[0].set_ylabel("MAE (EF percentage points)")
    axes[0].legend(loc="upper left", frameon=False)
    fig.suptitle("EF error versus missing-frame ratio — TEST set (n=1,276)")
    fig.savefig(args.output / "mae_vs_missing_ratio.png", dpi=220)
    fig.savefig(args.output / "mae_vs_missing_ratio.svg")
    plt.close(fig)
    print(f"Saved tables and plot to {args.output}")


if __name__ == "__main__":
    main()
