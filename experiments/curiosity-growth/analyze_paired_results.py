#!/usr/bin/env python3
"""Validate growth-study rows and calculate paired seed-level contrasts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


POLICIES = ("full", "goal_only", "random")
METRICS = (
    "default_success_rate",
    "heldout_target_success_rate",
    "heldout_mse_default",
)
BOOTSTRAP_RESAMPLES = 10_000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("output_json", type=Path)
    parser.add_argument("--expected-seeds", type=int, default=20)
    args = parser.parse_args()

    with args.input_csv.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    expected_rows = args.expected_seeds * 3 * 2 * 3 * 2
    if len(rows) != expected_rows:
        raise ValueError(f"expected {expected_rows} result rows, found {len(rows)}")

    indexed = {}
    for row in rows:
        for field, raw_value in row.items():
            try:
                number = float(raw_value)
            except ValueError:
                continue
            if not np.isfinite(number):
                raise ValueError(f"non-finite {field} in row {row}")
        key = (
            int(row["seed"]),
            row["model_size"],
            row["complexity"],
            row["training"],
            row["policy"],
        )
        if key in indexed:
            raise ValueError(f"duplicate result row for {key}")
        values = {metric: float(row[metric]) for metric in METRICS}
        if not all(np.isfinite(value) for value in values.values()):
            raise ValueError(f"non-finite metric in row {key}")
        indexed[key] = values

    expected_seeds = set(range(args.expected_seeds))
    rng = np.random.default_rng(2025)
    contrasts = []
    for model_size in ("linear", "mlp16", "mlp64"):
        for complexity in ("simple", "nonlinear"):
            for training in ("staged", "ungated"):
                for comparator in ("goal_only", "random"):
                    for metric in METRICS:
                        differences = []
                        for seed in sorted(expected_seeds):
                            full = indexed[
                                (seed, model_size, complexity, training, "full")
                            ][metric]
                            control = indexed[
                                (seed, model_size, complexity, training, comparator)
                            ][metric]
                            differences.append(full - control)
                        if len(differences) != args.expected_seeds:
                            raise ValueError("paired conditions have unequal seed counts")
                        samples = np.asarray(differences)
                        bootstrap_indices = rng.integers(
                            0,
                            len(samples),
                            size=(BOOTSTRAP_RESAMPLES, len(samples)),
                        )
                        bootstrap_means = samples[bootstrap_indices].mean(axis=1)
                        lower, upper = np.quantile(bootstrap_means, [0.025, 0.975])
                        contrasts.append(
                            {
                                "model_size": model_size,
                                "complexity": complexity,
                                "training": training,
                                "contrast": f"full_minus_{comparator}",
                                "metric": metric,
                                "n_seeds": len(samples),
                                "mean_difference": float(samples.mean()),
                                "bootstrap_95_percent_interval": [
                                    float(lower),
                                    float(upper),
                                ],
                                "seeds_full_higher": int(np.count_nonzero(samples > 0)),
                                "seeds_tied": int(np.count_nonzero(samples == 0)),
                            }
                        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(
            {
                "rows": len(rows),
                "seeds": args.expected_seeds,
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                "bootstrap_rng_seed": 2025,
                "resampling_unit": "training seed; paired within condition",
                "multiple_comparison_correction": "none; exploratory contrasts",
                "contrasts": contrasts,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"validated {len(rows)} rows; wrote {len(contrasts)} paired contrasts "
        f"to {args.output_json}"
    )


if __name__ == "__main__":
    main()
