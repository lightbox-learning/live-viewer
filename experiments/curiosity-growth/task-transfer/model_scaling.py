#!/usr/bin/env python3
"""Measure forward-model capacity and interaction-budget effects on transfer."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from task_transfer import (
    DYNAMICS_FAMILIES,
    POLICIES,
    TASK_FAMILIES,
    evaluate_agent,
    evaluate_model,
    pretrain_agent,
    source_tasks_for,
)


MODEL_SIZES = (16, 64, 256)
TRAINING_BUDGETS = (50, 200)


def model_parameter_count(model):
    return int(
        sum(
            parameter.size
            for parameter in (
                model.w_skip,
                model.b_skip,
                model.w1,
                model.b1,
                model.w2,
                model.b2,
            )
        )
    )


def run(args):
    tuning = json.loads(args.tuning_json.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for heldout_task, seed, policy, hidden_size, budget in itertools.product(
        TASK_FAMILIES,
        range(args.seed_start, args.seed_start + args.seed_count),
        POLICIES,
        args.model_sizes,
        args.training_budgets,
    ):
        source_tasks = source_tasks_for(heldout_task)
        settings = (
            {"eta": 0.0, "beta": 0.0, "actor_learning_rate": 0.0}
            if policy == "random"
            else tuning["selected"][heldout_task][policy]
        )
        actor, model, pretrain_metrics, _, _ = pretrain_agent(
            seed,
            source_tasks,
            policy,
            settings,
            budget,
            model_hidden_size=hidden_size,
        )

        for dynamics_family in DYNAMICS_FAMILIES:
            eval_seed = (
                seed
                + 1_000_000
                + TASK_FAMILIES.index(heldout_task) * 100_000
                + DYNAMICS_FAMILIES.index(dynamics_family) * 10_000
            )
            evaluation = evaluate_agent(
                actor,
                policy,
                eval_seed,
                heldout_task,
                dynamics_family,
                args.eval_episodes,
            )
            row = {
                "heldout_task_family": heldout_task,
                "source_task_families": ";".join(source_tasks),
                "dynamics_family": dynamics_family,
                "seed": seed,
                "policy": policy,
                "model_hidden_size": hidden_size,
                "model_parameters": model_parameter_count(model),
                "training_episodes": budget,
                "training_interactions": pretrain_metrics["pretrain_interactions"],
                **settings,
                **pretrain_metrics,
                "heldout_mse": evaluate_model(
                    model,
                    eval_seed + 500_000,
                    heldout_task,
                    dynamics_family,
                    args.prediction_eval_steps,
                ),
                "success_rate": evaluation["success_rate"],
                "collision_rate": evaluation["collision_rate"],
                "mean_min_goal_distance": evaluation["mean_min_goal_distance"],
                "action_entropy": evaluation["action_entropy"],
                "forced_random_fraction": evaluation["forced_random_fraction"],
            }
            rows.append(row)
            print(
                f"task={heldout_task:9s} dynamics={dynamics_family:7s} "
                f"seed={seed} policy={policy:9s} hidden={hidden_size:3d} "
                f"episodes={budget:3d} success={evaluation['success_rate']:.2f}",
                flush=True,
            )

    with (args.output_dir / "per_seed.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for (
        task,
        dynamics,
        policy,
        hidden_size,
        budget,
    ) in itertools.product(
        TASK_FAMILIES,
        DYNAMICS_FAMILIES,
        POLICIES,
        args.model_sizes,
        args.training_budgets,
    ):
        subset = [
            row
            for row in rows
            if row["heldout_task_family"] == task
            and row["dynamics_family"] == dynamics
            and row["policy"] == policy
            and row["model_hidden_size"] == hidden_size
            and row["training_episodes"] == budget
        ]
        summary.setdefault(task, {}).setdefault(dynamics, {}).setdefault(policy, {}).setdefault(
            str(hidden_size), {}
        )[str(budget)] = {
            metric: float(np.mean([row[metric] for row in subset]))
            for metric in (
                "pretrain_success_rate",
                "success_rate",
                "collision_rate",
                "mean_min_goal_distance",
                "heldout_mse",
            )
        }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    metadata = {
        "test_seeds": list(
            range(args.seed_start, args.seed_start + args.seed_count)
        ),
        "validation_seeds": tuning["validation_seeds"],
        "validation_settings_source": (
            "The 64-unit task-transfer validation settings are frozen and reused "
            "at every forward-model width."
        ),
        "task_families": TASK_FAMILIES,
        "dynamics_families": DYNAMICS_FAMILIES,
        "model_hidden_sizes": args.model_sizes,
        "training_budgets_episodes": args.training_budgets,
        "evaluation": (
            f"{args.eval_episodes} held-out episodes per condition; "
            "no held-out-task adaptation"
        ),
        "architecture_scope": (
            "Only the forward-model hidden width changes; the linear actor, "
            "environment, reward, action mixture, and optimizer remain fixed."
        ),
        "policies": POLICIES,
        "epsilon_random_action_fraction": 0.2,
        "compute_fairness": (
            "Within each task/fold/seed/budget, curiosity and goal-only use "
            "identical model widths, interaction budgets, and exogenous action "
            "mixtures. Random is a diagnostic control."
        ),
        "limitations": [
            "This scales the forward model, not the policy or a general-purpose AI model.",
            "Three hand-designed tasks and one synthetic dynamics shift are tested.",
            "The linear policy and shaped rewards limit what the benchmark can establish.",
            "Validation settings are fixed across widths, not independently retuned by size.",
            "Results measure transfer and model-capacity effects, not AGI.",
        ],
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"saved per_seed.csv, summary.json, and metadata.json in {args.output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tuning-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed-start", type=int, default=4000)
    parser.add_argument("--seed-count", type=int, default=20)
    parser.add_argument(
        "--model-sizes", type=int, nargs="+", default=list(MODEL_SIZES)
    )
    parser.add_argument(
        "--training-budgets", type=int, nargs="+", default=list(TRAINING_BUDGETS)
    )
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--prediction-eval-steps", type=int, default=100)
    args = parser.parse_args()
    if min(
        args.seed_count,
        args.eval_episodes,
        args.prediction_eval_steps,
        *args.model_sizes,
        *args.training_budgets,
    ) < 1:
        parser.error("all counts and model sizes must be positive")
    if len(set(args.model_sizes)) != len(args.model_sizes):
        parser.error("model sizes must be unique")
    if len(set(args.training_budgets)) != len(args.training_budgets):
        parser.error("training budgets must be unique")
    if args.model_sizes != sorted(args.model_sizes):
        parser.error("model sizes must be in ascending order")
    if args.training_budgets != sorted(args.training_budgets):
        parser.error("training budgets must be in ascending order")
    run(args)


if __name__ == "__main__":
    main()
