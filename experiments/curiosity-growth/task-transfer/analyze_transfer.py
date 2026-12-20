#!/usr/bin/env python3
"""Validate task-transfer outputs and calculate paired seed-level contrasts."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np


TASK_FAMILIES = ("reach", "waypoint", "avoidance")
DYNAMICS_FAMILIES = ("nominal", "rotated")
POLICIES = ("full", "goal_only", "random")
METRICS = (
    "success_rate",
    "collision_rate",
    "mean_min_goal_distance",
    "heldout_mse",
)
MATCHED_FRACTIONS = (
    "pretrain_forced_random_fraction",
    "adaptation_forced_random_fraction",
    "forced_random_fraction",
)
INTERACTION_COUNTS = (
    "pretrain_interactions",
    "adaptation_interactions",
    "total_training_interactions",
)
BOOTSTRAP_RESAMPLES = 10_000


def paired_summary(differences, rng):
    samples = np.asarray(differences, dtype=float)
    indices = rng.integers(
        0,
        len(samples),
        size=(BOOTSTRAP_RESAMPLES, len(samples)),
    )
    bootstrap_means = samples[indices].mean(axis=1)
    lower, upper = np.quantile(bootstrap_means, [0.025, 0.975])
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
    parser.add_argument("--seed-start", type=int, default=3000)
    parser.add_argument("--seed-count", type=int, default=20)
    parser.add_argument("--pretrain-episodes", type=int, default=20)
    parser.add_argument("--adaptation-checkpoints", type=int, nargs="+", default=[0, 5, 10])
    args = parser.parse_args()

    with args.input_csv.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    expected_rows = (
        len(TASK_FAMILIES)
        * len(DYNAMICS_FAMILIES)
        * args.seed_count
        * len(POLICIES)
        * len(args.adaptation_checkpoints)
    )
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
            row["heldout_task_family"],
            row["dynamics_family"],
            int(row["seed"]),
            row["policy"],
            int(row["adaptation_episodes"]),
        )
        if key in indexed:
            raise ValueError(f"duplicate result row for {key}")
        if row["source_task_families"].split(";") != [
            task for task in TASK_FAMILIES if task != row["heldout_task_family"]
        ]:
            raise ValueError(f"incorrect source task families in row {key}")
        indexed[key] = {
            metric: float(row[metric])
            for metric in (*METRICS, *MATCHED_FRACTIONS, *INTERACTION_COUNTS)
        }

    seeds = set(range(args.seed_start, args.seed_start + args.seed_count))
    checkpoints = set(args.adaptation_checkpoints)
    expected_keys = {
        (task, dynamics, seed, policy, checkpoint)
        for task, dynamics, seed, policy, checkpoint in itertools.product(
            TASK_FAMILIES,
            DYNAMICS_FAMILIES,
            seeds,
            POLICIES,
            checkpoints,
        )
    }
    if set(indexed) != expected_keys:
        raise ValueError("result rows do not match the expected task/dynamics/policy grid")
    for task, dynamics, seed, checkpoint in itertools.product(
        TASK_FAMILIES, DYNAMICS_FAMILIES, seeds, checkpoints
    ):
        full_key = (task, dynamics, seed, "full", checkpoint)
        goal_key = (task, dynamics, seed, "goal_only", checkpoint)
        random_key = (task, dynamics, seed, "random", checkpoint)
        for field in INTERACTION_COUNTS + MATCHED_FRACTIONS:
            if not np.isclose(
                indexed[full_key][field], indexed[goal_key][field], atol=1e-12
            ):
                raise ValueError(f"{field} is not matched for {task}/{dynamics}/{seed}")
        if not np.isclose(
            indexed[full_key]["pretrain_interactions"],
            100 * args.pretrain_episodes,
        ):
            raise ValueError("pretraining interaction budget is incorrect")
        if not np.isclose(indexed[full_key]["adaptation_interactions"], 100 * checkpoint):
            raise ValueError(f"adaptation interaction budget is incorrect at {checkpoint}")
        for field in (
            "pretrain_forced_random_fraction",
            "forced_random_fraction",
        ):
            if not np.isclose(indexed[random_key][field], 1.0, atol=1e-12):
                raise ValueError("random baseline should use uniform actions every step")
        expected_adaptation_fraction = 0.0 if checkpoint == 0 else 1.0
        if not np.isclose(
            indexed[random_key]["adaptation_forced_random_fraction"],
            expected_adaptation_fraction,
            atol=1e-12,
        ):
            raise ValueError("random adaptation action fraction is incorrect")

    rng = np.random.default_rng(2027)
    contrasts = []
    for task, dynamics, checkpoint, metric in itertools.product(
        TASK_FAMILIES,
        DYNAMICS_FAMILIES,
        sorted(checkpoints),
        METRICS,
    ):
        differences = [
            indexed[(task, dynamics, seed, "full", checkpoint)][metric]
            - indexed[(task, dynamics, seed, "goal_only", checkpoint)][metric]
            for seed in sorted(seeds)
        ]
        contrasts.append(
            {
                "type": "curiosity_minus_goal_only",
                "heldout_task_family": task,
                "dynamics_family": dynamics,
                "adaptation_episodes": checkpoint,
                "metric": metric,
                **paired_summary(differences, rng),
            }
        )

    if 0 in checkpoints and max(checkpoints) in checkpoints:
        final_checkpoint = max(checkpoints)
        for task, dynamics, policy, metric in itertools.product(
            TASK_FAMILIES,
            DYNAMICS_FAMILIES,
            POLICIES,
            ("success_rate", "mean_min_goal_distance"),
        ):
            differences = [
                indexed[(task, dynamics, seed, policy, final_checkpoint)][metric]
                - indexed[(task, dynamics, seed, policy, 0)][metric]
                for seed in sorted(seeds)
            ]
            contrasts.append(
                {
                    "type": "final_minus_zero_shot",
                    "heldout_task_family": task,
                    "dynamics_family": dynamics,
                    "policy": policy,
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
                "bootstrap_rng_seed": 2027,
                "resampling_unit": "training seed, paired within held-out task and dynamics",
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
