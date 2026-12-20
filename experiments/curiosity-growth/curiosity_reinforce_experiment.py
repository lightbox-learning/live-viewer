#!/usr/bin/env python3
"""Test a REINFORCE policy using the paper's curiosity-plus-goal reward.

The paper specifies an intrinsic reward but not the policy optimizer. This
experiment uses a linear softmax policy over a discrete torque/push grid and
episodic REINFORCE. It compares curiosity+goal, curiosity-only, goal-only,
uniform-random, and the viewer's original predicted-state-change selector.
"""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from light_box_live_viewer import CuriousForwardLearner, LightBoxEnv


ACTION_LEVELS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
ACTIONS = np.asarray(list(itertools.product(ACTION_LEVELS, repeat=2)))
POLICIES = ("full", "curiosity_only", "goal_only", "random", "legacy_novelty")
TARGET_DEFAULT = np.array([0.75, 0.75])
TARGET_HELDOUT = np.array([0.85, 0.70])
HIT_RADIUS = 0.10
TAU = 0.008


def softmax(logits):
    shifted = logits - np.max(logits)
    exp_logits = np.exp(shifted)
    return exp_logits / np.sum(exp_logits)


class LinearSoftmaxPolicy:
    """Linear categorical policy with episodic REINFORCE updates."""

    def __init__(self, seed, learning_rate=0.01, entropy_weight=0.01):
        self.weights = np.zeros((len(ACTIONS), 5), dtype=float)
        self.rng = np.random.default_rng(seed)
        self.learning_rate = learning_rate
        self.entropy_weight = entropy_weight

    @staticmethod
    def features(obs, gravity):
        return np.concatenate(([1.0], np.asarray(obs, dtype=float), [gravity]))

    def distribution(self, features):
        return softmax(self.weights @ features)

    def choose(self, obs, gravity):
        features = self.features(obs, gravity)
        probs = self.distribution(features)
        action_index = int(self.rng.choice(len(ACTIONS), p=probs))
        return ACTIONS[action_index].copy(), features, action_index

    def update(self, features, action_indices, rewards, discount=0.99):
        returns = np.empty(len(rewards), dtype=float)
        running_return = 0.0
        for index in range(len(rewards) - 1, -1, -1):
            running_return = rewards[index] + discount * running_return
            returns[index] = running_return
        advantages = returns - returns.mean()
        scale = returns.std()
        if scale > 1e-8:
            advantages /= scale

        gradient = np.zeros_like(self.weights)
        for feature, action_index, advantage in zip(
            features, action_indices, advantages
        ):
            probs = self.distribution(feature)
            score_gradient = -probs
            score_gradient[action_index] += 1.0
            gradient += advantage * score_gradient[:, None] * feature[None, :]

            safe_probs = np.maximum(probs, 1e-12)
            entropy = -float(np.sum(safe_probs * np.log(safe_probs)))
            entropy_gradient = -probs * (np.log(safe_probs) + entropy)
            gradient += (
                self.entropy_weight
                * entropy_gradient[:, None]
                * feature[None, :]
            )

        gradient /= max(1, len(rewards))
        norm = float(np.linalg.norm(gradient))
        if norm > 5.0:
            gradient *= 5.0 / norm
        self.weights += self.learning_rate * gradient


def train_condition(
    seed,
    policy_name,
    staged,
    steps,
    rollout_length,
    actor_learning_rate,
    entropy_weight,
):
    env = LightBoxEnv(staged=staged)
    learner = CuriousForwardLearner(seed=seed)
    actor = LinearSoftmaxPolicy(
        seed + 100_000,
        learning_rate=actor_learning_rate,
        entropy_weight=entropy_weight,
    )
    random = np.random.default_rng(seed + 200_000)
    rolling_errors = []
    train_hits = 0
    minimum_distance = float("inf")
    coverage = set()
    episode_count = 0
    reward_sums = {"surprise": 0.0, "goal": 0.0}
    action_counts = np.zeros(len(ACTIONS), dtype=int)

    for episode_start in range(0, steps, rollout_length):
        obs = env.reset()
        saved_features = []
        saved_action_indices = []
        saved_rewards = []
        episode_count += 1
        episode_stop = min(steps, episode_start + rollout_length)

        for _ in range(episode_start, episode_stop):
            gravity = float(env.gravity)
            goal_available = bool(env.gate[2])
            distance_before = float(np.linalg.norm(env.target_pos - env.pos))

            if policy_name in ("full", "curiosity_only", "goal_only"):
                action, features, action_index = actor.choose(obs, gravity)
            elif policy_name == "random":
                action_index = int(random.integers(len(ACTIONS)))
                action = ACTIONS[action_index].copy()
                features = None
            else:
                action = learner.select_action(obs, gravity)
                action_index = int(
                    np.argmin(np.sum((ACTIONS - action[None, :]) ** 2, axis=1))
                )
                features = None
            action_counts[action_index] += 1

            prediction = learner.predict(obs, action, gravity)
            next_obs = env.step(action)
            error = prediction - next_obs
            surprise = float(np.sum(error**2))
            distance_after = float(np.linalg.norm(env.target_pos - env.pos))
            reached = distance_after <= HIT_RADIUS
            if reached:
                train_hits += 1
            minimum_distance = min(minimum_distance, distance_after)
            coverage.add(
                (min(9, int(env.pos[0] * 10)), min(9, int(env.pos[1] * 10)))
            )

            goal_reward = (
                distance_before
                - distance_after
                + (
                    1.0
                    if distance_before > HIT_RADIUS and reached
                    else 0.0
                )
                if goal_available
                else 0.0
            )
            eta = 0.0 if policy_name == "goal_only" else 1.0
            beta = 0.0 if policy_name == "curiosity_only" else 1.0
            reward = eta * surprise + beta * goal_reward
            reward_sums["surprise"] += surprise
            reward_sums["goal"] += goal_reward

            mse = learner.update(obs, action, gravity, next_obs)
            rolling_errors.append(mse)
            if staged and len(rolling_errors) >= 25:
                env.update_curriculum(
                    float(np.mean(rolling_errors[-25:])),
                    tau=TAU,
                )

            if features is not None:
                saved_features.append(features)
                saved_action_indices.append(action_index)
                saved_rewards.append(reward)
            obs = next_obs

        if saved_rewards:
            actor.update(saved_features, saved_action_indices, saved_rewards)

    action_probs = action_counts / max(1, action_counts.sum())
    action_entropy = -float(
        np.sum(action_probs[action_probs > 0] * np.log(action_probs[action_probs > 0]))
    )
    return {
        "seed": seed,
        "policy": policy_name,
        "training": "staged" if staged else "ungated",
        "learner": learner,
        "actor": actor,
        "train_hits": train_hits,
        "train_min_distance": minimum_distance,
        "coverage_cells": len(coverage),
        "action_entropy": action_entropy,
        "mean_surprise": reward_sums["surprise"] / steps,
        "mean_goal_reward": reward_sums["goal"] / steps,
        "final_phase": env.phase,
        "final_gravity": float(env.gravity),
        "rollouts": episode_count,
    }


def evaluate_policy(result, seed, target, episodes, horizon):
    hits = 0
    first_hit_steps = []
    minimum_distances = []
    final_distances = []
    for episode in range(episodes):
        env = LightBoxEnv(staged=False)
        env.target_pos = np.asarray(target, dtype=float)
        obs = env.reset()
        rng = np.random.default_rng(seed + 300_000 + episode)
        minimum_distance = float(np.linalg.norm(env.target_pos - env.pos))
        first_hit = None
        for step in range(1, horizon + 1):
            policy_name = result["policy"]
            if policy_name in ("full", "curiosity_only", "goal_only"):
                features = result["actor"].features(obs, env.gravity)
                probs = result["actor"].distribution(features)
                action = ACTIONS[int(rng.choice(len(ACTIONS), p=probs))].copy()
            elif policy_name == "random":
                action = ACTIONS[int(rng.integers(len(ACTIONS)))].copy()
            else:
                action = result["learner"].select_action(obs, env.gravity)
            obs = env.step(action)
            distance = float(np.linalg.norm(env.target_pos - env.pos))
            minimum_distance = min(minimum_distance, distance)
            if first_hit is None and distance <= HIT_RADIUS:
                first_hit = step
        if first_hit is not None:
            hits += 1
            first_hit_steps.append(first_hit)
        minimum_distances.append(minimum_distance)
        final_distances.append(float(np.linalg.norm(env.target_pos - env.pos)))
    return {
        "success_rate": hits / episodes,
        "successes": hits,
        "episodes": episodes,
        "median_first_hit_step": (
            float(np.median(first_hit_steps)) if first_hit_steps else ""
        ),
        "mean_min_distance": float(np.mean(minimum_distances)),
        "mean_final_distance": float(np.mean(final_distances)),
    }


def heldout_mse(learner, seed, steps):
    env = LightBoxEnv(staged=False)
    obs = env.reset()
    actions = np.random.default_rng(seed + 400_000).uniform(
        -1.0, 1.0, size=(steps, 2)
    )
    errors = []
    for action in actions:
        prediction = learner.predict(obs, action, 1.0)
        next_obs = env.step(action)
        errors.append(float(np.mean((prediction - next_obs) ** 2)))
        obs = next_obs
    return float(np.mean(errors))


def mean_sd(values):
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--rollout-length", type=int, default=100)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--eval-steps", type=int, default=250)
    parser.add_argument("--heldout-steps", type=int, default=500)
    parser.add_argument("--actor-learning-rate", type=float, default=0.01)
    parser.add_argument("--entropy-weight", type=float, default=0.01)
    parser.add_argument("--output-dir", type=Path, default=Path("curiosity-results"))
    args = parser.parse_args()
    if min(args.seeds, args.steps, args.rollout_length, args.eval_episodes, args.eval_steps, args.heldout_steps) < 1:
        parser.error("all counts must be positive")
    if args.actor_learning_rate <= 0 or args.entropy_weight < 0:
        parser.error("actor-learning-rate must be positive and entropy-weight nonnegative")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(args.seeds):
        for staged in (True, False):
            for policy_name in POLICIES:
                result = train_condition(
                    seed,
                    policy_name,
                    staged,
                    args.steps,
                    args.rollout_length,
                    args.actor_learning_rate,
                    args.entropy_weight,
                )
                default_eval = evaluate_policy(
                    result,
                    seed + 500_000,
                    TARGET_DEFAULT,
                    args.eval_episodes,
                    args.eval_steps,
                )
                heldout_eval = evaluate_policy(
                    result,
                    seed + 600_000,
                    TARGET_HELDOUT,
                    args.eval_episodes,
                    args.eval_steps,
                )
                row = {
                    key: value
                    for key, value in result.items()
                    if key not in ("learner", "actor")
                }
                row["heldout_mse"] = heldout_mse(
                    result["learner"], seed, args.heldout_steps
                )
                row["default_success_rate"] = default_eval["success_rate"]
                row["default_successes"] = default_eval["successes"]
                row["default_median_hit_step"] = default_eval["median_first_hit_step"]
                row["default_mean_min_distance"] = default_eval["mean_min_distance"]
                row["default_mean_final_distance"] = default_eval["mean_final_distance"]
                row["heldout_target_success_rate"] = heldout_eval["success_rate"]
                row["heldout_target_successes"] = heldout_eval["successes"]
                row["heldout_target_median_hit_step"] = heldout_eval["median_first_hit_step"]
                row["heldout_target_mean_min_distance"] = heldout_eval["mean_min_distance"]
                row["heldout_target_mean_final_distance"] = heldout_eval["mean_final_distance"]
                rows.append(row)
                print(
                    f"seed={seed:02d} {row['training']:7s} {policy_name:14s} "
                    f"train_hits={row['train_hits']:3d} "
                    f"default={row['default_successes']}/{args.eval_episodes} "
                    f"heldout={row['heldout_target_successes']}/{args.eval_episodes} "
                    f"mse={row['heldout_mse']:.5f}",
                    flush=True,
                )

    fields = list(rows[0])
    csv_path = args.output_dir / "per_seed.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for training in ("staged", "ungated"):
        summary[training] = {}
        for policy_name in POLICIES:
            subset = [
                row
                for row in rows
                if row["training"] == training and row["policy"] == policy_name
            ]
            summary[training][policy_name] = {
                "training_success_count": mean_sd(
                    [row["train_hits"] > 0 for row in subset]
                ),
                "coverage_cells": mean_sd(
                    [row["coverage_cells"] for row in subset]
                ),
                "action_entropy": mean_sd(
                    [row["action_entropy"] for row in subset]
                ),
                "heldout_mse": mean_sd([row["heldout_mse"] for row in subset]),
                "default_eval_success_rate": mean_sd(
                    [row["default_success_rate"] for row in subset]
                ),
                "heldout_target_success_rate": mean_sd(
                    [row["heldout_target_success_rate"] for row in subset]
                ),
                "default_min_distance": mean_sd(
                    [row["default_mean_min_distance"] for row in subset]
                ),
                "heldout_target_min_distance": mean_sd(
                    [row["heldout_target_mean_min_distance"] for row in subset]
                ),
                "mean_surprise_reward": mean_sd(
                    [row["mean_surprise"] for row in subset]
                ),
                "mean_goal_reward": mean_sd(
                    [row["mean_goal_reward"] for row in subset]
                ),
                "one_g_reached": sum(
                    row["final_gravity"] >= 1.0 for row in subset
                ),
            }

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "source_commit": "db0a0f29e052bdb80e442f23c8a4859977c778df",
        "seeds": args.seeds,
        "steps_per_condition": args.steps,
        "rollout_length": args.rollout_length,
        "actor_learning_rate": args.actor_learning_rate,
        "entropy_weight": args.entropy_weight,
        "eval_episodes_per_target": args.eval_episodes,
        "eval_steps": args.eval_steps,
        "heldout_probe_steps": args.heldout_steps,
        "actions": ACTIONS.tolist(),
        "reward": (
            "eta * sum((predicted_next_obs-next_obs)^2) + beta * "
            "(distance_before-distance_after + 1 on target hit); beta is zero "
            "until target observation is available"
        ),
        "policy_update": "linear softmax categorical REINFORCE, gamma=0.99, batch=rollout_length",
        "limitations": [
            "The paper does not specify the inverse-policy optimizer, reward scaling, or r_goal definition.",
            "The reference viewer's current action selector is predicted-state-change novelty, not prediction-error reward.",
            "This experiment uses a discrete action grid and a chosen dense goal-progress reward.",
        ],
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"saved {csv_path} and {summary_path}")


if __name__ == "__main__":
    main()
