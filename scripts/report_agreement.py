"""Extra EF agreement metrics from saved paired TEST predictions."""
import argparse
import csv
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    groups = {}
    with args.predictions.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["model"], row["pattern"], float(row["ratio"]))
            groups.setdefault(key, []).append(float(row["predicted_ef"]) - float(row["true_ef"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "pattern", "ratio", "n", "bias",
                         "error_sd", "loa_lower", "loa_upper", "p90_absolute_error"])
        for (model, pattern, ratio), values in sorted(groups.items()):
            error = np.asarray(values)
            bias = error.mean()
            sd = error.std(ddof=1)
            writer.writerow([model, pattern, ratio, len(error), bias, sd,
                             bias - 1.96 * sd, bias + 1.96 * sd,
                             np.percentile(np.abs(error), 90)])
    print(f"Saved {len(groups)} conditions to {args.output}")


if __name__ == "__main__":
    main()
