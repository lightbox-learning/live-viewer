#!/usr/bin/env python3
"""Tune and test curiosity against goal-only control with matched random action injection."""

import argparse
import csv
import itertools
import json
import statistics
from pathlib import Path

import numpy as np

from curiosity_reinforce_experiment import (
    ACTIONS,
    HIT_RADIUS,
    LinearSoftmaxPolicy,
)
from model_growth_experiment import (
    MODEL_LR,
    TARGET_DEFAULT,
    TARGET_HELDOUT,
    evaluate_model,
    make_env,
    make_model,
    mean_sd,
)


EPSILON = 0.20
TAU = 0.008
MODEL_SIZE = "mlp64"
COMPLEXITY = "nonlinear"
POLICIES = ("full", "goal_only", "random")


def action_entropy(counts):
    probabilities = counts / max(1, counts.sum())
    positive = probabilities[probabilities > 0]
    return float(-np.sum(positive * np.log(positive)))


def update_mixture_policy(actor, features, action_indices, rewards, epsilon):
    returns = np.empty(len(rewards), dtype=float)
    running_return = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        running_return = rewards[index] + 0.99 * running_return
        returns[index] = running_return
    advantages = returns - returns.mean()
    return_scale = returns.std()
    if return_scale > 1e-8:
        advantages /= return_scale

    gradient = np.zeros_like(actor.weights)
    action_count = len(ACTIONS)
    for feature, action_index, advantage in zip(
        features, action_indices, advantages
    ):
        probabilities = actor.distribution(feature)
        mixture_probability = (
            (1.0 - epsilon) * probabilities[action_index] + epsilon / action_count
        )
        score_scale = (
            (1.0 - epsilon) * probabilities[action_index] / mixture_probability
        )
        score_gradient = -probabilities
        score_gradient[action_index] += 1.0
        gradient += (
            advantage
            * score_scale
            * score_gradient[:, None]
            * feature[None, :]
        )

        safe_probabilities = np.maximum(probabilities, 1e-12)
        entropy = -float(np.sum(safe_probabilities * np.log(safe_probabilities)))
        entropy_gradient = -probabilities * (np.log(safe_probabilities) + entropy)
        gradient += (
            actor.entropy_weight
            * entropy_gradient[:, None]
            * feature[None, :]
        )

    gradient /= max(1, len(rewards))
    norm = float(np.linalg.norm(gradient))
    if norm > 5.0:
        gradient *= 5.0 / norm
    actor.weights += actor.learning_rate * gradient


def train(seed, policy, staged, steps, rollout_length, settings):
    env = make_env(COMPLEXITY, staged, seed + 10_000)
    model = make_model(MODEL_SIZE, seed)
    actor = LinearSoftmaxPolicy(
        seed + 100_000,
        learning_rate=settings["actor_learning_rate"],
        entropy_weight=0.01,
    )
    coin_rng = np.random.default_rng(seed + 200_000)
    forced_action_rng = np.random.default_rng(seed + 300_000)
    rolling_errors = []
    coverage = set()
    action_counts = np.zeros(len(ACTIONS), dtype=int)
    episode_count = int(np.ceil(steps / rollout_length))
    surprise_total = 0.0
    goal_total = 0.0
    train_hits = 0
    forced_actions = 0

    for start in range(0, steps, rollout_length):
        obs = env.reset()
        episode_features = []
        episode_actions = []
        episode_rewards = []
        stop = min(steps, start + rollout_length)
        for _ in range(start, stop):
            gravity = float(env.gravity)
            goal_available = bool(env.gate[2])
            distance_before = float(np.linalg.norm(env.target_pos - env.pos))
            actor_action, features, actor_index = actor.choose(obs, gravity)
            if policy == "random":
                action_index = int(forced_action_rng.integers(len(ACTIONS)))
                forced_actions += 1
            elif coin_rng.random() < EPSILON:
                action_index = int(forced_action_rng.integers(len(ACTIONS)))
                forced_actions += 1
            else:
                action_index = actor_index
            action_counts[action_index] += 1
            action = ACTIONS[action_index].copy()

            prediction = model.predict(obs, action, gravity)
            next_obs = env.step(action)
            surprise = float(np.sum((prediction - next_obs) ** 2))
            distance_after = float(np.linalg.norm(env.target_pos - env.pos))
            hit = distance_after <= HIT_RADIUS
            if hit:
                train_hits += 1
            coverage.add(
                (min(9, int(env.pos[0] * 10)), min(9, int(env.pos[1] * 10)))
            )
            goal_reward = (
                distance_before
                - distance_after
                + (1.0 if distance_before > HIT_RADIUS and hit else 0.0)
                if goal_available
                else 0.0
            )
            eta = 0.0 if policy == "goal_only" else settings["eta"]
            reward = eta * surprise + settings["beta"] * goal_reward
            surprise_total += surprise
            goal_total += goal_reward

            mse = model.update(obs, action, gravity, next_obs)
            rolling_errors.append(mse)
            if staged and len(rolling_errors) >= 25:
                env.update_curriculum(
                    float(np.mean(rolling_errors[-25:])), tau=TAU
                )
            if policy != "random":
                episode_features.append(features)
                episode_actions.append(action_index)
                episode_rewards.append(reward)
            obs = next_obs
        if episode_rewards:
            update_mixture_policy(
                actor, episode_features, episode_actions, episode_rewards, EPSILON
            )

    return {
        "seed": seed,
        "policy": policy,
        "training": "staged" if staged else "ungated",
        "model": model,
        "actor": actor,
        "train_hits": train_hits,
        "coverage_cells": len(coverage),
        "training_action_entropy": action_entropy(action_counts),
        "training_forced_random_fraction": forced_actions / steps,
        "mean_surprise": surprise_total / steps,
        "mean_goal_reward": goal_total / steps,
        "final_phase": env.phase,
        "final_gravity": float(env.gravity),
        "episodes": episode_count,
    }


def evaluate(result, seed, target, episodes, horizon):
    successes = 0
    minima = []
    final_distances = []
    action_counts = np.zeros(len(ACTIONS), dtype=int)
    forced_actions = 0

    for episode in range(episodes):
        env = make_env(
            COMPLEXITY,
            staged=False,
            seed=seed + episode,
            fixed_target=target,
        )
        obs = env.reset()
        coin_rng = np.random.default_rng(seed + 100_000 + episode)
        forced_action_rng = np.random.default_rng(seed + 200_000 + episode)
        policy_rng = np.random.default_rng(seed + 300_000 + episode)
        min_distance = float(np.linalg.norm(env.target_pos - env.pos))
        hit = False

        for _ in range(horizon):
            if result["policy"] == "random":
                action_index = int(forced_action_rng.integers(len(ACTIONS)))
                forced_actions += 1
            elif coin_rng.random() < EPSILON:
                action_index = int(forced_action_rng.integers(len(ACTIONS)))
                forced_actions += 1
            else:
                features = result["actor"].features(obs, env.gravity)
                probabilities = result["actor"].distribution(features)
                action_index = int(
                    policy_rng.choice(len(ACTIONS), p=probabilities)
                )
            action_counts[action_index] += 1
            obs = env.step(ACTIONS[action_index])
            distance = float(np.linalg.norm(env.target_pos - env.pos))
            min_distance = min(min_distance, distance)
            hit |= distance <= HIT_RADIUS

        successes += int(hit)
        minima.append(min_distance)
        final_distances.append(float(np.linalg.norm(env.target_pos - env.pos)))

    total_actions = episodes * horizon
    return {
        "successes": successes,
        "success_rate": successes / episodes,
        "mean_min_distance": float(np.mean(minima)),
        "mean_final_distance": float(np.mean(final_distances)),
        "action_entropy": action_entropy(action_counts),
        "forced_random_fraction": forced_actions / total_actions,
    }


def tune(args):
    seeds = args.validation_seeds
    grid = []
    for eta, beta, actor_learning_rate in itertools.product(
        (0.5, 1.0, 2.0), (0.5, 1.0, 2.0), (2.0, 5.0, 10.0)
    ):
        grid.append(
            ("full", {"eta": eta, "beta": beta, "actor_learning_rate": actor_learning_rate})
        )
    for beta, actor_learning_rate in itertools.product(
        (0.5, 1.0, 2.0), (2.0, 5.0, 10.0)
    ):
        grid.append(
            (
                "goal_only",
                {"eta": 0.0, "beta": beta, "actor_learning_rate": actor_learning_rate},
            )
        )

    rows = []
    for policy, settings in grid:
        for seed in seeds:
            for staged in (True, False):
                result = train(
                    seed,
                    policy,
                    staged,
                    args.steps,
                    args.rollout_length,
                    settings,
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
                        "policy": policy,
                        "training": result["training"],
                        **settings,
                        "default_success_rate": default["success_rate"],
                        "heldout_target_success_rate": heldout["success_rate"],
                        "default_min_distance": default["mean_min_distance"],
                        "heldout_target_min_distance": heldout["mean_min_distance"],
                        "default_action_entropy": default["action_entropy"],
                        "heldout_action_entropy": heldout["action_entropy"],
                    }
                )
        print(
            f"validation {policy} settings={settings} complete",
            flush=True,
        )

    grouped = {}
    for row in rows:
        key = (
            row["policy"],
            row["eta"],
            row["beta"],
            row["actor_learning_rate"],
        )
        grouped.setdefault(key, []).append(row)
    rankings = {"full": [], "goal_only": []}
    for (policy, eta, beta, actor_learning_rate), group in grouped.items():
        rankings[policy].append(
            {
                "eta": eta,
                "beta": beta,
                "actor_learning_rate": actor_learning_rate,
                "mean_success_rate": statistics.mean(
                    (
                        row["default_success_rate"]
                        + row["heldout_target_success_rate"]
                    )
                    / 2
                    for row in group
                ),
                "mean_min_distance": statistics.mean(
                    (
                        row["default_min_distance"]
                        + row["heldout_target_min_distance"]
                    )
                    / 2
                    for row in group
                ),
                "validation_seed_regime_rows": len(group),
            }
        )
    for ranking in rankings.values():
        ranking.sort(
            key=lambda row: (
                -row["mean_success_rate"],
                row["mean_min_distance"],
            )
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "validation.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "epsilon_random_action_fraction": EPSILON,
        "model_size": MODEL_SIZE,
        "complexity": COMPLEXITY,
        "validation_seeds": seeds,
        "training_steps": args.steps,
        "rollout_length": args.rollout_length,
        "selection_rule": (
            "select each learned policy separately by highest average success "
            "across default/held-out targets and staged/ungated regimes; "
            "tie-break by lower mean closest distance"
        ),
        "selected": {policy: ranking[0] for policy, ranking in rankings.items()},
        "ranking": rankings,
        "random_baseline": "uniform over the same 25 actions; not tuned",
    }
    json_path = args.output_dir / "validation.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"saved {csv_path} and {json_path}")


def run(args):
    tuning = json.loads(args.tuning_json.read_text(encoding="utf-8"))
    settings = tuning["selected"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for seed, policy, staged in itertools.product(
        range(args.seed_start, args.seed_start + args.seed_count),
        POLICIES,
        (True, False),
    ):
        result = train(
            seed,
            policy,
            staged,
            args.steps,
            args.rollout_length,
            settings.get(policy, {"eta": 0.0, "beta": 1.0, "actor_learning_rate": 5.0}),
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
        row = {
            key: value
            for key, value in result.items()
            if key not in ("model", "actor", "episodes")
        }
        row.update(
            {
                "eta": settings["full"]["eta"] if policy == "full" else 0.0,
                "beta": settings[policy]["beta"]
                if policy != "random"
                else 0.0,
                "actor_learning_rate": settings[policy]["actor_learning_rate"]
                if policy != "random"
                else 0.0,
                "heldout_mse_default": evaluate_model(
                    result["model"],
                    COMPLEXITY,
                    seed,
                    args.heldout_steps,
                    TARGET_DEFAULT,
                ),
                "default_successes": default["successes"],
                "default_success_rate": default["success_rate"],
                "default_min_distance": default["mean_min_distance"],
                "default_final_distance": default["mean_final_distance"],
                "default_action_entropy": default["action_entropy"],
                "default_forced_random_fraction": default[
                    "forced_random_fraction"
                ],
                "heldout_target_successes": heldout["successes"],
                "heldout_target_success_rate": heldout["success_rate"],
                "heldout_target_min_distance": heldout["mean_min_distance"],
                "heldout_target_final_distance": heldout["mean_final_distance"],
                "heldout_action_entropy": heldout["action_entropy"],
                "heldout_forced_random_fraction": heldout[
                    "forced_random_fraction"
                ],
            }
        )
        rows.append(row)
        print(
            f"seed={seed} {policy:9s} {result['training']:7s} "
            f"default={default['successes']}/{args.eval_episodes} "
            f"heldout={heldout['successes']}/{args.eval_episodes} "
            f"coverage={result['coverage_cells']} "
            f"entropy={result['training_action_entropy']:.2f}",
            flush=True,
        )

    per_seed_path = args.output_dir / "per_seed.csv"
    with per_seed_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for policy in POLICIES:
        summary[policy] = {}
        for training in ("staged", "ungated"):
            subset = [
                row
                for row in rows
                if row["policy"] == policy and row["training"] == training
            ]
            summary[policy][training] = {
                metric: mean_sd([row[metric] for row in subset])
                for metric in (
                    "default_success_rate",
                    "heldout_target_success_rate",
                    "default_min_distance",
                    "heldout_target_min_distance",
                    "heldout_mse_default",
                    "coverage_cells",
                    "training_action_entropy",
                    "default_action_entropy",
                    "heldout_action_entropy",
                    "training_forced_random_fraction",
                    "default_forced_random_fraction",
                    "heldout_forced_random_fraction",
                )
            }
        summary[policy]["one_g_reached"] = sum(
            row["policy"] == policy and row["final_gravity"] >= 1.0
            for row in rows
        )

    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    metadata = {
        "design": "matched exogenous epsilon-random action injection",
        "epsilon_random_action_fraction": EPSILON,
        "model_size": MODEL_SIZE,
        "model_learning_rate": MODEL_LR[MODEL_SIZE],
        "complexity": COMPLEXITY,
        "training_seeds": list(
            range(args.seed_start, args.seed_start + args.seed_count)
        ),
        "validation_seeds": tuning["validation_seeds"],
        "steps_per_condition": args.steps,
        "rollout_length": args.rollout_length,
        "evaluation": (
            f"{args.eval_episodes} episodes per target per seed; "
            f"{args.eval_steps} steps; same epsilon mixture as training"
        ),
        "heldout_prediction_mse": (
            f"Mean squared one-step prediction error over {args.heldout_steps} "
            "continuous random-action transitions on the default target; no model update"
        ),
        "selected_policy_settings": settings,
        "random_baseline": "uniform over the same 25 discrete actions",
        "paired_rng_protocol": (
            "same seed-derived epsilon coin and uniform-action streams across "
            "learned policies; policy-action sampling and learner streams are separate"
        ),
        "analysis_unit": "independent training seed; evaluation episodes are averaged within seed",
        "limitations": [
            "The 20% uniform-action mixture matches exogenous action injection, not total state coverage or entropy; those are measured as outcomes.",
            "Hyperparameters are tuned separately for the learned policies on validation seeds and one model/environment setting.",
            "This is a hand-designed simulation, not a robotics benchmark or evidence of general-AI scaling.",
        ],
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"saved {per_seed_path}, summary.json, and metadata.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("tune", "run"), default="run")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tuning-json", type=Path)
    parser.add_argument("--validation-seeds", type=int, nargs="+", default=[920, 921, 922, 923])
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--seed-count", type=int, default=40)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--rollout-length", type=int, default=100)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--eval-steps", type=int, default=250)
    parser.add_argument("--heldout-steps", type=int, default=500)
    args = parser.parse_args()
    if min(
        args.steps,
        args.rollout_length,
        args.eval_episodes,
        args.eval_steps,
        args.heldout_steps,
    ) < 1:
        parser.error("all counts must be positive")
    if args.mode == "tune":
        if not args.validation_seeds:
            parser.error("at least one validation seed is required")
        tune(args)
    else:
        if args.tuning_json is None:
            parser.error("--tuning-json is required with --mode run")
        if args.seed_count < 1:
            parser.error("--seed-count must be positive")
        run(args)


if __name__ == "__main__":
    main()
