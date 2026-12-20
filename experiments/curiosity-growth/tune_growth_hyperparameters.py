#!/usr/bin/env python3
"""Tune reward and REINFORCE settings on validation seeds only."""

import argparse
import csv
import itertools
import json
import statistics
from pathlib import Path

from model_growth_experiment import (
    TARGET_DEFAULT,
    TARGET_HELDOUT,
    evaluate,
    train,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[910, 911, 912, 913])
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--eval-episodes", type=int, default=3)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--output-dir", type=Path, default=Path("growth-results"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    grid = itertools.product(
        (0.5, 1.0, 2.0),
        (0.5, 1.0, 2.0),
        (2.0, 5.0, 10.0),
    )
    rows = []
    for eta, beta, actor_lr in grid:
        for seed in args.seeds:
            for staged in (True, False):
                result = train(
                    seed,
                    "mlp64",
                    "nonlinear",
                    "full",
                    staged,
                    args.steps,
                    100,
                    actor_lr,
                    eta,
                    beta,
                )
                default = evaluate(
                    result,
                    seed + 700_000,
                    TARGET_DEFAULT,
                    args.eval_episodes,
                    args.eval_steps,
                )
                heldout = evaluate(
                    result,
                    seed + 800_000,
                    TARGET_HELDOUT,
                    args.eval_episodes,
                    args.eval_steps,
                )
                rows.append(
                    {
                        "seed": seed,
                        "training": "staged" if staged else "ungated",
                        "eta": eta,
                        "beta": beta,
                        "actor_learning_rate": actor_lr,
                        "default_success_rate": default["success_rate"],
                        "heldout_target_success_rate": heldout["success_rate"],
                        "default_min_distance": default["mean_min_distance"],
                        "heldout_target_min_distance": heldout["mean_min_distance"],
                    }
                )
        print(
            f"eta={eta:g} beta={beta:g} actor_lr={actor_lr:g} complete",
            flush=True,
        )

    csv_path = args.output_dir / "validation_hyperparameters.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    grouped = {}
    for row in rows:
        key = (row["eta"], row["beta"], row["actor_learning_rate"])
        grouped.setdefault(key, []).append(row)
    summary = []
    for (eta, beta, actor_lr), group in grouped.items():
        target_success = statistics.mean(
            (row["default_success_rate"] + row["heldout_target_success_rate"]) / 2
            for row in group
        )
        mean_distance = statistics.mean(
            (row["default_min_distance"] + row["heldout_target_min_distance"]) / 2
            for row in group
        )
        summary.append(
            {
                "eta": eta,
                "beta": beta,
                "actor_learning_rate": actor_lr,
                "mean_success_rate": target_success,
                "mean_min_distance": mean_distance,
                "validation_seed_regime_rows": len(group),
            }
        )
    summary.sort(
        key=lambda item: (-item["mean_success_rate"], item["mean_min_distance"])
    )
    output = {
        "tuning_target": "MLP64 in randomized nonlinear dynamics",
        "validation_seeds": args.seeds,
        "training_steps": args.steps,
        "selection_rule": (
            "maximize mean success rate averaged over default and held-out targets "
            "and both training regimes; tie-break by lower mean minimum distance"
        ),
        "selected": summary[0],
        "ranking": summary,
    }
    summary_path = args.output_dir / "validation_hyperparameters.json"
    summary_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"selected={summary[0]}")
    print(f"saved {csv_path} and {summary_path}")


if __name__ == "__main__":
    main()
