#!/usr/bin/env python3
"""Scale the REINFORCE curiosity experiment across model sizes and dynamics.

The policy optimizer is a linear softmax REINFORCE actor. Forward models are
the repository's linear learner or small NumPy MLPs. This is a scratch research
harness, not a change to the live viewer.
"""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from curiosity_reinforce_experiment import (
    ACTIONS,
    HIT_RADIUS,
    LinearSoftmaxPolicy,
    LightBoxEnv,
    mean_sd,
)


MODEL_SIZES = ("linear", "mlp16", "mlp64")
COMPLEXITIES = ("simple", "nonlinear")
POLICIES = ("full", "goal_only", "random")
TAU = 0.008
TARGET_DEFAULT = np.array([0.75, 0.75])
TARGET_HELDOUT = np.array([0.85, 0.70])
MODEL_LR = {"linear": 0.08, "mlp16": 0.01, "mlp64": 0.003}


class NonlinearLightBoxEnv(LightBoxEnv):
    """Randomized, noisy variant with nonlinear actuator-ground coupling."""

    def __init__(self, staged, seed, fixed_target=None):
        self.rng = np.random.default_rng(seed)
        self.fixed_target = (
            None if fixed_target is None else np.asarray(fixed_target, dtype=float)
        )
        self.sensor_noise = 0.01
        super().__init__(staged=staged)

    def reset(self):
        if self.fixed_target is None:
            self.target_pos = self.rng.uniform(0.60, 0.90, size=2)
        else:
            self.target_pos = self.fixed_target.copy()
        self.action_gain = float(self.rng.uniform(0.75, 1.25))
        self.friction_gain = float(self.rng.uniform(0.70, 1.30))
        return super().reset()

    def _get_obs(self):
        light_grad = 1.0 - np.linalg.norm(self.pos - np.array([1.0, 1.0])) / 1.42
        target_dx = self.target_pos[0] - self.pos[0]
        raw_state = np.array([self.limb_angle, light_grad, target_dx])
        noisy_state = raw_state + self.rng.normal(0.0, self.sensor_noise, size=3)
        return self.gate * noisy_state

    def step(self, action):
        torque, push = np.clip(action, -1.0, 1.0)
        self.limb_angle = float(
            np.clip(self.limb_angle + 0.1 * torque, -1.5, 1.5)
        )
        if self.gravity == 0.0:
            accel = self.action_gain * np.array(
                [
                    0.05 * push + 0.02 * push * abs(push),
                    0.05 * torque + 0.01 * torque * push,
                ]
            )
        else:
            ground_reaction = (
                -0.08 * push * self.friction * self.friction_gain * self.gravity
                - 0.015 * push * abs(push) * self.gravity
            )
            lift = 0.06 * torque - 0.03 * self.gravity + 0.01 * torque * push
            accel = self.action_gain * np.array([ground_reaction, lift])
        self.vel = 0.85 * self.vel + accel
        self.pos = np.clip(self.pos + self.vel, 0.0, 1.0)
        return self._get_obs()


class MLPForwardModel:
    """One-hidden-layer tanh model with online SGD and squared-error loss."""

    def __init__(self, seed, hidden_size, learning_rate):
        rng = np.random.default_rng(seed)
        self.learning_rate = learning_rate
        self.w_skip = rng.normal(0.0, 0.15, size=(3, 6))
        self.b_skip = np.zeros(3)
        self.w1 = rng.normal(0.0, 0.3, size=(hidden_size, 6))
        self.b1 = np.zeros(hidden_size)
        self.w2 = rng.normal(
            0.0, 0.01 / np.sqrt(hidden_size), size=(3, hidden_size)
        )
        self.b2 = np.zeros(3)

    @staticmethod
    def _features(obs, action, gravity):
        return np.concatenate([obs, action, [gravity]])

    def _forward(self, x):
        hidden = np.tanh(self.w1 @ x + self.b1)
        output = self.w_skip @ x + self.b_skip + self.w2 @ hidden + self.b2
        return hidden, output

    def predict(self, obs, action, gravity):
        _, output = self._forward(self._features(obs, action, gravity))
        return output

    def update(self, obs, action, gravity, next_obs):
        x = self._features(obs, action, gravity)
        hidden, prediction = self._forward(x)
        error = prediction - next_obs
        loss = float(np.mean(error**2))
        output_gradient = (2.0 / len(error)) * error
        grad_w_skip = np.outer(output_gradient, x)
        grad_b_skip = output_gradient
        grad_w2 = np.outer(output_gradient, hidden)
        grad_b2 = output_gradient
        hidden_gradient = (self.w2.T @ output_gradient) * (1.0 - hidden**2)
        grad_w1 = np.outer(hidden_gradient, x)
        grad_b1 = hidden_gradient
        norm = np.sqrt(
            np.sum(grad_w1**2)
            + np.sum(grad_b1**2)
            + np.sum(grad_w_skip**2)
            + np.sum(grad_b_skip**2)
            + np.sum(grad_w2**2)
            + np.sum(grad_b2**2)
        )
        scale = min(1.0, 5.0 / (norm + 1e-12))
        rate = self.learning_rate * scale
        self.w_skip -= rate * grad_w_skip
        self.b_skip -= rate * grad_b_skip
        self.w1 -= rate * grad_w1
        self.b1 -= rate * grad_b1
        self.w2 -= rate * grad_w2
        self.b2 -= rate * grad_b2
        return loss


def make_model(size, seed):
    if size == "linear":
        from light_box_live_viewer import CuriousForwardLearner

        return CuriousForwardLearner(seed=seed, lr=MODEL_LR[size])
    hidden = 16 if size == "mlp16" else 64
    return MLPForwardModel(seed, hidden, MODEL_LR[size])


def make_env(complexity, staged, seed, fixed_target=None):
    if complexity == "simple":
        env = LightBoxEnv(staged=staged)
        if fixed_target is not None:
            env.target_pos = np.asarray(fixed_target, dtype=float)
            env.reset()
        return env
    return NonlinearLightBoxEnv(staged, seed, fixed_target=fixed_target)


def train(
    seed,
    model_size,
    complexity,
    policy_name,
    staged,
    steps,
    rollout_length,
    actor_learning_rate,
    eta,
    beta,
):
    env = make_env(complexity, staged, seed + 10_000)
    model = make_model(model_size, seed)
    actor = LinearSoftmaxPolicy(
        seed + 100_000,
        learning_rate=actor_learning_rate,
        entropy_weight=0.01,
    )
    random = np.random.default_rng(seed + 200_000)
    rolling_errors = []
    coverage = set()
    train_hits = 0
    min_distance = float("inf")
    surprise_total = 0.0
    goal_total = 0.0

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
            if policy_name in ("full", "goal_only"):
                action, features, action_index = actor.choose(obs, gravity)
            else:
                action_index = int(random.integers(len(ACTIONS)))
                action = ACTIONS[action_index].copy()
                features = None

            prediction = model.predict(obs, action, gravity)
            next_obs = env.step(action)
            error = prediction - next_obs
            surprise = float(np.sum(error**2))
            distance_after = float(np.linalg.norm(env.target_pos - env.pos))
            hit = distance_after <= HIT_RADIUS
            if hit:
                train_hits += 1
            min_distance = min(min_distance, distance_after)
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
            curiosity_weight = 0.0 if policy_name == "goal_only" else eta
            reward = curiosity_weight * surprise + beta * goal_reward
            surprise_total += surprise
            goal_total += goal_reward

            mse = model.update(obs, action, gravity, next_obs)
            rolling_errors.append(mse)
            if staged and len(rolling_errors) >= 25:
                env.update_curriculum(float(np.mean(rolling_errors[-25:])), tau=TAU)
            if features is not None:
                episode_features.append(features)
                episode_actions.append(action_index)
                episode_rewards.append(reward)
            obs = next_obs
        if episode_rewards:
            actor.update(episode_features, episode_actions, episode_rewards)

    return {
        "seed": seed,
        "model_size": model_size,
        "complexity": complexity,
        "policy": policy_name,
        "training": "staged" if staged else "ungated",
        "model": model,
        "actor": actor,
        "train_hits": train_hits,
        "training_min_distance": min_distance,
        "coverage_cells": len(coverage),
        "mean_surprise": surprise_total / steps,
        "mean_goal_reward": goal_total / steps,
        "final_phase": env.phase,
        "final_gravity": float(env.gravity),
    }


def evaluate(result, seed, target, episodes, horizon):
    successes = 0
    minima = []
    final_distances = []
    for episode in range(episodes):
        env = make_env(
            result["complexity"],
            staged=False,
            seed=seed + episode,
            fixed_target=target,
        )
        obs = env.reset()
        rng = np.random.default_rng(seed + 100_000 + episode)
        min_dist = float(np.linalg.norm(env.target_pos - env.pos))
        hit = False
        for _ in range(horizon):
            if result["policy"] in ("full", "goal_only"):
                features = result["actor"].features(obs, env.gravity)
                probs = result["actor"].distribution(features)
                action = ACTIONS[int(rng.choice(len(ACTIONS), p=probs))]
            else:
                action = ACTIONS[int(rng.integers(len(ACTIONS)))]
            obs = env.step(action)
            distance = float(np.linalg.norm(env.target_pos - env.pos))
            min_dist = min(min_dist, distance)
            hit |= distance <= HIT_RADIUS
        successes += int(hit)
        minima.append(min_dist)
        final_distances.append(float(np.linalg.norm(env.target_pos - env.pos)))
    return {
        "successes": successes,
        "success_rate": successes / episodes,
        "mean_min_distance": float(np.mean(minima)),
        "mean_final_distance": float(np.mean(final_distances)),
    }


def evaluate_model(model, complexity, seed, steps, target):
    env = make_env(
        complexity,
        staged=False,
        seed=seed + 500_000,
        fixed_target=target,
    )
    obs = env.reset()
    rng = np.random.default_rng(seed + 600_000)
    losses = []
    for action in rng.uniform(-1.0, 1.0, size=(steps, 2)):
        prediction = model.predict(obs, action, 1.0)
        next_obs = env.step(action)
        losses.append(float(np.mean((prediction - next_obs) ** 2)))
        obs = next_obs
    return float(np.mean(losses))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--rollout-length", type=int, default=100)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--eval-steps", type=int, default=250)
    parser.add_argument("--heldout-steps", type=int, default=500)
    parser.add_argument("--actor-learning-rate", type=float, default=5.0)
    parser.add_argument("--eta", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, default=Path("growth-results"))
    args = parser.parse_args()
    if min(
        args.seeds,
        args.steps,
        args.rollout_length,
        args.eval_episodes,
        args.eval_steps,
        args.heldout_steps,
    ) < 1:
        parser.error("all counts must be positive")
    if args.actor_learning_rate <= 0 or args.eta < 0 or args.beta < 0:
        parser.error("actor-learning-rate must be positive; eta and beta nonnegative")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed, model_size, complexity, policy_name, staged in itertools.product(
        range(args.seeds),
        MODEL_SIZES,
        COMPLEXITIES,
        POLICIES,
        (True, False),
    ):
        result = train(
            seed,
            model_size,
            complexity,
            policy_name,
            staged,
            args.steps,
            args.rollout_length,
            args.actor_learning_rate,
            args.eta,
            args.beta,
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
            if key not in ("model", "actor")
        }
        row.update(
            {
                "heldout_mse_default": evaluate_model(
                    result["model"],
                    complexity,
                    seed,
                    args.heldout_steps,
                    TARGET_DEFAULT,
                ),
                "default_successes": default["successes"],
                "default_success_rate": default["success_rate"],
                "default_min_distance": default["mean_min_distance"],
                "default_final_distance": default["mean_final_distance"],
                "heldout_target_successes": heldout["successes"],
                "heldout_target_success_rate": heldout["success_rate"],
                "heldout_target_min_distance": heldout["mean_min_distance"],
                "heldout_target_final_distance": heldout["mean_final_distance"],
            }
        )
        rows.append(row)
        print(
            f"seed={seed:02d} {model_size:6s} {complexity:9s} "
            f"{row['training']:7s} {policy_name:9s} "
            f"hits={row['default_successes']}/{args.eval_episodes} "
            f"heldout={row['heldout_target_successes']}/{args.eval_episodes} "
            f"mse={row['heldout_mse_default']:.5f}",
            flush=True,
        )

    per_seed = args.output_dir / "per_seed.csv"
    with per_seed.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for model_size in MODEL_SIZES:
        summary[model_size] = {}
        for complexity in COMPLEXITIES:
            summary[model_size][complexity] = {}
            for training in ("staged", "ungated"):
                summary[model_size][complexity][training] = {}
                for policy_name in POLICIES:
                    subset = [
                        row
                        for row in rows
                        if row["model_size"] == model_size
                        and row["complexity"] == complexity
                        and row["training"] == training
                        and row["policy"] == policy_name
                    ]
                    summary[model_size][complexity][training][policy_name] = {
                        "default_success_rate": mean_sd(
                            [row["default_success_rate"] for row in subset]
                        ),
                        "heldout_target_success_rate": mean_sd(
                            [row["heldout_target_success_rate"] for row in subset]
                        ),
                        "default_min_distance": mean_sd(
                            [row["default_min_distance"] for row in subset]
                        ),
                        "heldout_target_min_distance": mean_sd(
                            [row["heldout_target_min_distance"] for row in subset]
                        ),
                        "heldout_mse_default": mean_sd(
                            [row["heldout_mse_default"] for row in subset]
                        ),
                        "coverage_cells": mean_sd(
                            [row["coverage_cells"] for row in subset]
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
        "model_sizes": MODEL_SIZES,
        "model_learning_rates": MODEL_LR,
        "model_learning_rate_tuning": (
            "MLP rates selected on validation seeds 900-903 by held-out "
            "prediction MSE averaged across both environment complexities "
            "under random-action training; values then fixed for test seeds."
        ),
        "complexities": {
            "simple": "original LightBoxEnv dynamics",
            "nonlinear": (
                "randomized target per rollout, action gain [0.75,1.25], "
                "friction gain [0.70,1.30], sensor noise 0.01, nonlinear "
                "actuator-ground coupling"
            ),
        },
        "reward": (
            f"full={args.eta}*sum(prediction_error^2)+{args.beta}*goal_progress; "
            f"goal_only={args.beta}*goal_progress; "
            "goal reward activates with target gate; random is uniform"
        ),
        "policy": (
            "linear softmax REINFORCE, 25 discrete actions, "
            f"lr={args.actor_learning_rate}, entropy=0.01, gamma=0.99"
        ),
        "policy_hyperparameter_tuning": (
            "eta, beta, and actor learning rate selected on validation seeds "
            "910-913 for MLP64 in nonlinear dynamics; maximize mean success "
            "across default/held-out targets and staged/ungated regimes, then "
            "minimize mean closest distance."
        ),
        "validation_seeds": [910, 911, 912, 913],
        "test_seeds": list(range(args.seeds)),
        "reward_coefficients": {
            "eta_full": args.eta,
            "eta_goal_only": 0.0,
            "beta": args.beta,
        },
        "evaluation": (
            f"{args.eval_episodes} episodes per target per seed; "
            f"{args.eval_steps} steps; seeds 0-{args.seeds - 1}"
        ),
        "heldout_prediction_mse": (
            f"mean squared one-step prediction error over {args.heldout_steps} "
            "random-action transitions on the default target; model is not updated"
        ),
        "heldout_target": TARGET_HELDOUT.tolist(),
        "limitations": [
            "The paper does not define the inverse-policy optimizer, goal reward, or reward scaling.",
            "This is a hand-designed nonlinear variation, not a standard robotics benchmark.",
            "Each condition's five evaluation episodes share one trained seed and are not independent training runs.",
        ],
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"saved {per_seed} and {summary_path}")


if __name__ == "__main__":
    main()
