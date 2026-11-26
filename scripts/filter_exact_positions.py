"""Keep position TEST cases whose 32-frame stride-2 clip contains exact ED and ES."""
import argparse
import csv
import json
from pathlib import Path

from sklearn.metrics import mean_absolute_error

from evaluate_positions import CONDITIONS, metrics


def copy_csv(source, target, keep):
    with source.open(newline="") as src, target.open("w", newline="") as dst:
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(row for row in reader if row["filename"] in keep)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.source / "selection.csv").open(newline="") as stream:
        selection = list(csv.DictReader(stream))
    exact = {row["filename"] for row in selection
             if int(row["ed_raw"]) == int(row["start"]) + 2 * int(row["ed_clip"])
             and int(row["es_raw"]) == int(row["start"]) + 2 * int(row["es_clip"])}
    if not exact:
        raise ValueError("No exact ED/ES clips")
    copy_csv(args.source / "selection.csv", args.output / "selection.csv", exact)
    copy_csv(args.source / "predictions.csv", args.output / "predictions.csv", exact)
    with (args.source / "masks.jsonl").open() as src, \
         (args.output / "masks.jsonl").open("w") as dst:
        for line in src:
            if json.loads(line)["filename"] in exact:
                dst.write(line)
    config = json.loads((args.source / "config.json").read_text())
    config.update(source=str(args.source), eligible_total=len(exact), evaluated_n=len(exact),
                  phase_rule="both traced ED and ES frames exactly present in the stride-2 clip",
                  excluded_from_broad_position_set=len(selection) - len(exact))
    (args.output / "config.json").write_text(json.dumps(config, indent=2))

    grouped = {model: {condition: ([], []) for condition in CONDITIONS}
               for model in ("baseline", "mamba")}
    with (args.output / "predictions.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            y, p = grouped[row["model"]][row["condition"]]
            y.append(float(row["true_ef"]))
            p.append(float(row["predicted_ef"]))
    rows = []
    for model, conditions in grouped.items():
        truth, complete = conditions["complete"]
        complete_mae = mean_absolute_error(truth, complete)
        for condition, (y, p) in conditions.items():
            if len(y) != len(exact) or y != truth:
                raise ValueError(f"Non-paired predictions for {model}/{condition}")
            row = metrics(y, p, complete)
            row.update(model=model, condition=condition,
                       delta_mae=row["mae"] - complete_mae,
                       relative_delta_mae=(row["mae"] - complete_mae) / complete_mae)
            rows.append(row)
    with (args.output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Exact ED/ES subset: {len(exact)} of {len(selection)} phase-eligible videos. "
          f"Saved to {args.output}")


if __name__ == "__main__":
    main()
