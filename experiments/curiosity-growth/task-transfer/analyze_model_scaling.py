#!/usr/bin/env python3
"""Validate model-scaling results and compute paired seed-level contrasts."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np


TASK_FAMILIES = ("reach", "waypoint", "avoidance")
DYNAMICS_FAMILIES = ("nominal", "rotated")
POLICIES = ("full", "goal_only", "random")
MODEL_SIZES = (16, 64, 256)
TRAINING_BUDGETS = (50, 200)
METRICS = ("success_rate", "collision_rate", "mean_min_goal_distance", "heldout_mse")
BOOTSTRAP_RESAMPLES = 10_000


def paired_summary(differences, rng):
    samples = np.asarray(differences, dtype=float)
    indices = rng.integers(
        0,
        len(samples),
        size=(BOOTSTRAP_RESAMPLES, len(samples)),
    )
    means = samples[indices].mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return {
        "n_seeds": len(samples),
        "mean_difference": float(samples.mean()),
        "bootstrap_95_percent_interval": [float(lower), float(upper)],
        "seeds_positive": int(np.count_nonzero(samples > 0)),
        "seeds_tied": int(np.count_nonzero(samples == 0)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("output_json", type=Path)
    parser.add_argument("--seed-start", type=int, default=4000)
    parser.add_argument("--seed-count", type=int, default=20)
    parser.add_argument("--model-sizes", type=int, nargs="+", default=list(MODEL_SIZES))
    parser.add_argument(
        "--training-budgets", type=int, nargs="+", default=list(TRAINING_BUDGETS)
    )
    args = parser.parse_args()
    if args.model_sizes != sorted(set(args.model_sizes)):
        parser.error("model sizes must be unique and in ascending order")
    if args.training_budgets != sorted(set(args.training_budgets)):
        parser.error("training budgets must be unique and in ascending order")

    with args.input_csv.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    seeds = set(range(args.seed_start, args.seed_start + args.seed_count))
    expected_keys = set(
        itertools.product(
            TASK_FAMILIES,
            DYNAMICS_FAMILIES,
            seeds,
            POLICIES,
            args.model_sizes,
            args.training_budgets,
        )
    )
    if len(rows) != len(expected_keys):
        raise ValueError(f"expected {len(expected_keys)} rows, found {len(rows)}")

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
            row["heldout_task_family"],
            row["dynamics_family"],
            int(row["seed"]),
            row["policy"],
            int(row["model_hidden_size"]),
            int(row["training_episodes"]),
        )
        if key in indexed:
            raise ValueError(f"duplicate result row for {key}")
        expected_sources = [
            task for task in TASK_FAMILIES if task != row["heldout_task_family"]
        ]
        if row["source_task_families"].split(";") != expected_sources:
            raise ValueError(f"incorrect source task families in row {key}")
        if int(row["training_interactions"]) != 100 * key[-1]:
            raise ValueError(f"incorrect interaction budget in row {key}")
        indexed[key] = {
            **{metric: float(row[metric]) for metric in METRICS},
            "pretrain_forced_random_fraction": float(
                row["pretrain_forced_random_fraction"]
            ),
        }

    if set(indexed) != expected_keys:
        raise ValueError("result rows do not match the expected scaling grid")

    rng = np.random.default_rng(2028)
    contrasts = []
    for task, dynamics, size, budget, metric in itertools.product(
        TASK_FAMILIES,
        DYNAMICS_FAMILIES,
        args.model_sizes,
        args.training_budgets,
        METRICS,
    ):
        differences = []
        for seed in sorted(seeds):
            full_key = (task, dynamics, seed, "full", size, budget)
            goal_key = (task, dynamics, seed, "goal_only", size, budget)
            if not np.isclose(
                indexed[full_key]["pretrain_forced_random_fraction"],
                indexed[goal_key]["pretrain_forced_random_fraction"],
                atol=1e-12,
            ):
                raise ValueError(
                    f"exploration fraction is not matched for {task}/{dynamics}"
                )
            differences.append(
                indexed[full_key][metric] - indexed[goal_key][metric]
            )
        contrasts.append(
            {
                "type": "curiosity_minus_goal_only",
                "heldout_task_family": task,
                "dynamics_family": dynamics,
                "model_hidden_size": size,
                "training_episodes": budget,
                "metric": metric,
                **paired_summary(differences, rng),
            }
        )

    for task, dynamics, policy, budget, metric in itertools.product(
        TASK_FAMILIES,
        DYNAMICS_FAMILIES,
        POLICIES,
        args.training_budgets,
        ("success_rate", "mean_min_goal_distance", "heldout_mse"),
    ):
        for smaller, larger in zip(args.model_sizes, args.model_sizes[1:]):
            differences = [
                indexed[(task, dynamics, seed, policy, larger, budget)][metric]
                - indexed[(task, dynamics, seed, policy, smaller, budget)][metric]
                for seed in sorted(seeds)
            ]
            contrasts.append(
                {
                    "type": "larger_minus_smaller_model",
                    "heldout_task_family": task,
                    "dynamics_family": dynamics,
                    "policy": policy,
                    "smaller_hidden_size": smaller,
                    "larger_hidden_size": larger,
                    "training_episodes": budget,
                    "metric": metric,
                    **paired_summary(differences, rng),
                }
            )

    if len(args.training_budgets) > 1:
        for task, dynamics, policy, metric in itertools.product(
            TASK_FAMILIES,
            DYNAMICS_FAMILIES,
            POLICIES,
            ("success_rate", "mean_min_goal_distance", "heldout_mse"),
        ):
            for smaller, larger in zip(
                args.training_budgets, args.training_budgets[1:]
            ):
                differences = [
                    np.mean(
                        [
                            indexed[(task, dynamics, seed, policy, size, larger)][
                                metric
                            ]
                            - indexed[(task, dynamics, seed, policy, size, smaller)][
                                metric
                            ]
                            for size in args.model_sizes
                        ]
                    )
                    for seed in sorted(seeds)
                ]
                contrasts.append(
                    {
                        "type": "larger_budget_minus_smaller",
                        "heldout_task_family": task,
                        "dynamics_family": dynamics,
                        "policy": policy,
                        "training_episodes_small": smaller,
                        "training_episodes_large": larger,
                        "metric": metric,
                        **paired_summary(differences, rng),
                    }
                )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(
            {
                "rows": len(rows),
                "seed_count": args.seed_count,
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                "bootstrap_rng_seed": 2028,
                "resampling_unit": (
                    "training seed, paired within held-out task, dynamics, "
                    "model size, and training budget"
                ),
                "multiple_comparison_correction": "none; exploratory contrasts",
                "contrasts": contrasts,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"validated {len(rows)} rows; wrote {len(contrasts)} contrasts")


if __name__ == "__main__":
    main()
