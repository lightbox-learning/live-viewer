#!/usr/bin/env python3
"""Validate matched-exploration rows and estimate paired seed-level contrasts."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np


METRICS = (
    "default_success_rate",
    "heldout_target_success_rate",
    "heldout_mse_default",
    "coverage_cells",
    "training_action_entropy",
    "default_action_entropy",
    "heldout_action_entropy",
)
EXPLORATION_FRACTIONS = (
    "training_forced_random_fraction",
    "default_forced_random_fraction",
    "heldout_forced_random_fraction",
)
BOOTSTRAP_RESAMPLES = 10_000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("output_json", type=Path)
    parser.add_argument("--expected-seeds", type=int, default=40)
    parser.add_argument("--seed-start", type=int, default=1000)
    args = parser.parse_args()

    with args.input_csv.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    expected_rows = args.expected_seeds * 3 * 2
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
        key = (int(row["seed"]), row["training"], row["policy"])
        if key in indexed:
            raise ValueError(f"duplicate result row for {key}")
        indexed[key] = {
            metric: float(row[metric])
            for metric in (*METRICS, *EXPLORATION_FRACTIONS)
        }

    seeds = set(range(args.seed_start, args.seed_start + args.expected_seeds))
    expected_keys = {
        (seed, training, policy)
        for seed in seeds
        for training in ("staged", "ungated")
        for policy in ("full", "goal_only", "random")
    }
    if set(indexed) != expected_keys:
        raise ValueError("result rows do not match the expected seed/policy grid")
    for seed, training in itertools.product(seeds, ("staged", "ungated")):
        for metric in EXPLORATION_FRACTIONS:
            full = indexed[(seed, training, "full")][metric]
            goal_only = indexed[(seed, training, "goal_only")][metric]
            random = indexed[(seed, training, "random")][metric]
            if not np.isclose(full, goal_only, atol=1e-12):
                raise ValueError(f"{metric} is not matched for seed {seed}")
            if not np.isclose(random, 1.0, atol=1e-12):
                raise ValueError("random baseline should use uniform actions every step")

    rng = np.random.default_rng(2026)
    contrasts = []
    for training in ("staged", "ungated"):
        for metric in METRICS:
            differences = []
            for seed in sorted(seeds):
                full = indexed[(seed, training, "full")][metric]
                goal_only = indexed[(seed, training, "goal_only")][metric]
                differences.append(full - goal_only)
            samples = np.asarray(differences)
            indices = rng.integers(
                0,
                len(samples),
                size=(BOOTSTRAP_RESAMPLES, len(samples)),
            )
            bootstrap_means = samples[indices].mean(axis=1)
            lower, upper = np.quantile(bootstrap_means, [0.025, 0.975])
            contrasts.append(
                {
                    "training": training,
                    "contrast": "full_minus_goal_only",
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
                "bootstrap_rng_seed": 2026,
                "resampling_unit": "training seed; paired within schedule",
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
