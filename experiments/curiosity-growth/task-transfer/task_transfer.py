#!/usr/bin/env python3
"""Leave-one-task-family-out transfer and adaptation study."""

import argparse
import csv
import itertools
import json
import statistics
from pathlib import Path

import numpy as np

from curiosity_reinforce_experiment import ACTIONS, HIT_RADIUS


TASK_FAMILIES = ("reach", "waypoint", "avoidance")
DYNAMICS_FAMILIES = ("nominal", "rotated")
POLICIES = ("full", "goal_only", "random")
EPSILON = 0.20
HORIZON = 100
HIDDEN_SIZE = 64
MODEL_LEARNING_RATE = 0.003
MODEL_GAMMA = 0.99
OBSERVATION_SIZE = 12


def mean_sd(values):
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
    }


class TaskEnvironment:
    """2D point mass with reach, ordered-waypoint, and hazard-avoidance tasks."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def reset(self, task_family, dynamics_family, goal_region):
        self.task_family = task_family
        self.dynamics_family = dynamics_family
        self.task_index = TASK_FAMILIES.index(task_family)
        self.pos = self.rng.uniform(0.10, 0.22, size=2)
        self.vel = np.zeros(2, dtype=float)
        if goal_region == "train":
            goal = self.rng.uniform(0.32, 0.68, size=2)
        elif goal_region == "heldout":
            goal = self.rng.uniform(0.76, 0.94, size=2)
        else:
            raise ValueError(f"unknown goal region: {goal_region}")
        self.final_goal = goal
        self.waypoint = None
        self.waypoint_index = 0
        self.hazard = None
        self.hazard_radius = 0.09
        if task_family == "waypoint":
            direction = self.final_goal - self.pos
            midpoint = self.pos + direction * self.rng.uniform(0.35, 0.60)
            perpendicular = np.array([-direction[1], direction[0]])
            perpendicular /= np.linalg.norm(perpendicular) + 1e-12
            self.waypoint = np.clip(
                midpoint + perpendicular * self.rng.uniform(-0.08, 0.08),
                0.20,
                0.80,
            )
        elif task_family == "avoidance":
            direction = self.final_goal - self.pos
            midpoint = (self.final_goal + self.pos) / 2.0
            perpendicular = np.array([-direction[1], direction[0]])
            perpendicular /= np.linalg.norm(perpendicular) + 1e-12
            self.hazard = np.clip(
                midpoint + perpendicular * self.rng.uniform(-0.06, 0.06),
                0.25,
                0.75,
            )
        if dynamics_family == "nominal":
            self.action_matrix = np.eye(2)
            self.friction = float(self.rng.uniform(0.82, 0.90))
        elif dynamics_family == "rotated":
            angle = np.deg2rad(70.0)
            self.action_matrix = np.array(
                [
                    [np.cos(angle), -np.sin(angle)],
                    [np.sin(angle), np.cos(angle)],
                ]
            )
            self.friction = float(self.rng.uniform(0.91, 0.97))
        else:
            raise ValueError(f"unknown dynamics family: {dynamics_family}")
        self.action_gain = float(self.rng.uniform(0.009, 0.012))
        self.steps = 0
        self.done = False
        self.episode_finished = False
        return self.observe()

    def active_goal(self):
        if self.task_family == "waypoint" and self.waypoint_index == 0:
            return self.waypoint
        return self.final_goal

    def observe(self):
        goal_delta = self.active_goal() - self.pos
        if self.hazard is None:
            hazard_delta = np.zeros(2)
            hazard_visible = 0.0
        else:
            hazard_delta = self.hazard - self.pos
            hazard_visible = 1.0
        task_code = np.zeros(len(TASK_FAMILIES))
        task_code[self.task_index] = 1.0
        return np.concatenate(
            [
                self.pos,
                np.clip(self.vel / 0.08, -1.0, 1.0),
                goal_delta,
                hazard_delta,
                [hazard_visible],
                task_code,
            ]
        )

    def step(self, action):
        if self.done:
            raise RuntimeError("step called after episode termination")
        previous_goal = self.active_goal().copy()
        distance_before = float(np.linalg.norm(previous_goal - self.pos))
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        acceleration = self.action_gain * (self.action_matrix @ action)
        self.vel = np.clip(self.friction * self.vel + acceleration, -0.08, 0.08)
        self.pos = np.clip(self.pos + self.vel, 0.0, 1.0)
        self.steps += 1

        collision = bool(
            not self.episode_finished
            and self.hazard is not None
            and np.linalg.norm(self.hazard - self.pos) <= self.hazard_radius
        )
        distance_after = float(np.linalg.norm(previous_goal - self.pos))
        reached_goal = bool(
            not self.episode_finished and distance_after <= HIT_RADIUS
        )
        success = False
        if self.episode_finished:
            reward = 0.0
        elif collision:
            reward = -1.0
            self.episode_finished = True
        elif reached_goal:
            reward = distance_before - distance_after + 1.0
            if self.task_family == "waypoint" and self.waypoint_index == 0:
                self.waypoint_index = 1
            else:
                success = True
                self.episode_finished = True
        else:
            reward = distance_before - distance_after
        if self.steps >= HORIZON:
            self.done = True
        return self.observe(), float(reward), self.done, {
            "success": success,
            "collision": collision,
            "distance_to_active_goal": float(
                np.linalg.norm(self.active_goal() - self.pos)
            ),
        }


class ForwardModel:
    """Residual one-hidden-layer MLP trained online on observation transitions."""

    def __init__(self, seed, hidden_size=HIDDEN_SIZE):
        rng = np.random.default_rng(seed)
        self.learning_rate = MODEL_LEARNING_RATE
        input_size = OBSERVATION_SIZE + 2
        self.w_skip = rng.normal(0.0, 0.08, size=(OBSERVATION_SIZE, input_size))
        self.b_skip = np.zeros(OBSERVATION_SIZE)
        self.w1 = rng.normal(0.0, 0.20, size=(hidden_size, input_size))
        self.b1 = np.zeros(hidden_size)
        self.w2 = rng.normal(
            0.0, 0.01 / np.sqrt(hidden_size), size=(OBSERVATION_SIZE, hidden_size)
        )
        self.b2 = np.zeros(OBSERVATION_SIZE)

    @staticmethod
    def features(obs, action):
        return np.concatenate([obs, action])

    def forward(self, x):
        hidden = np.tanh(self.w1 @ x + self.b1)
        output = self.w_skip @ x + self.b_skip + self.w2 @ hidden + self.b2
        return hidden, output

    def predict(self, obs, action):
        _, prediction = self.forward(self.features(obs, action))
        return prediction

    def update(self, obs, action, next_obs):
        x = self.features(obs, action)
        hidden, prediction = self.forward(x)
        error = prediction - next_obs
        loss = float(np.mean(error**2))
        output_gradient = (2.0 / len(error)) * error
        grad_skip = np.outer(output_gradient, x)
        grad_skip_bias = output_gradient
        grad_w2 = np.outer(output_gradient, hidden)
        grad_b2 = output_gradient
        hidden_gradient = (self.w2.T @ output_gradient) * (1.0 - hidden**2)
        grad_w1 = np.outer(hidden_gradient, x)
        grad_b1 = hidden_gradient
        norm = np.sqrt(
            np.sum(grad_skip**2)
            + np.sum(grad_skip_bias**2)
            + np.sum(grad_w2**2)
            + np.sum(grad_b2**2)
            + np.sum(grad_w1**2)
            + np.sum(grad_b1**2)
        )
        scale = min(1.0, 5.0 / (norm + 1e-12))
        rate = self.learning_rate * scale
        self.w_skip -= rate * grad_skip
        self.b_skip -= rate * grad_skip_bias
        self.w2 -= rate * grad_w2
        self.b2 -= rate * grad_b2
        self.w1 -= rate * grad_w1
        self.b1 -= rate * grad_b1
        return loss


class SoftmaxActor:
    def __init__(self, seed, learning_rate):
        self.weights = np.zeros((len(ACTIONS), OBSERVATION_SIZE + 1))
        self.rng = np.random.default_rng(seed)
        self.learning_rate = learning_rate
        self.entropy_weight = 0.01

    @staticmethod
    def features(obs):
        return np.concatenate([[1.0], obs])

    @staticmethod
    def softmax(logits):
        shifted = logits - np.max(logits)
        exponentials = np.exp(shifted)
        return exponentials / exponentials.sum()

    def distribution(self, features):
        return self.softmax(self.weights @ features)

    def choose(self, obs):
        features = self.features(obs)
        probabilities = self.distribution(features)
        index = int(self.rng.choice(len(ACTIONS), p=probabilities))
        return features, index

    def update_mixture(self, features, action_indices, rewards):
        returns = np.empty(len(rewards), dtype=float)
        running_return = 0.0
        for index in range(len(rewards) - 1, -1, -1):
            running_return = rewards[index] + MODEL_GAMMA * running_return
            returns[index] = running_return
        advantages = returns - returns.mean()
        return_std = returns.std()
        if return_std > 1e-8:
            advantages /= return_std

        gradient = np.zeros_like(self.weights)
        action_count = len(ACTIONS)
        for feature, action_index, advantage in zip(
            features, action_indices, advantages
        ):
            probabilities = self.distribution(feature)
            mixture_probability = (
                (1.0 - EPSILON) * probabilities[action_index]
                + EPSILON / action_count
            )
            score_scale = (
                (1.0 - EPSILON)
                * probabilities[action_index]
                / mixture_probability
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
            entropy = -float(
                np.sum(safe_probabilities * np.log(safe_probabilities))
            )
            entropy_gradient = -probabilities * (
                np.log(safe_probabilities) + entropy
            )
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


def run_episode(
    env,
    task_family,
    dynamics_family,
    goal_region,
    policy,
    actor,
    model,
    settings,
    coin_rng,
    random_action_rng,
):
    obs = env.reset(task_family, dynamics_family, goal_region)
    episode_features = []
    episode_actions = []
    episode_rewards = []
    successes = 0
    collisions = 0
    forced_random = 0
    action_counts = np.zeros(len(ACTIONS), dtype=int)
    surprise_total = 0.0

    for _ in range(HORIZON):
        features = None
        actor_index = None
        policy_active = not env.episode_finished
        if actor is not None:
            features, actor_index = actor.choose(obs)
        if policy == "random" or coin_rng.random() < EPSILON:
            action_index = int(random_action_rng.integers(len(ACTIONS)))
            forced_random += 1
        else:
            action_index = actor_index
        action_counts[action_index] += 1
        action = ACTIONS[action_index].copy()
        prediction = model.predict(obs, action)
        next_obs, task_reward, done, info = env.step(action)
        surprise = float(np.mean((prediction - next_obs) ** 2))
        model.update(obs, action, next_obs)
        eta = 0.0 if policy == "goal_only" else settings["eta"]
        reward = eta * surprise + settings["beta"] * task_reward
        surprise_total += surprise
        successes += int(info["success"])
        collisions += int(info["collision"])
        if policy != "random" and policy_active:
            episode_features.append(features)
            episode_actions.append(action_index)
            episode_rewards.append(reward)
        obs = next_obs
        if done:
            break
    if actor is not None:
        actor.update_mixture(episode_features, episode_actions, episode_rewards)
    return {
        "success": successes,
        "collision": collisions,
        "steps": env.steps,
        "forced_random_fraction": forced_random / env.steps,
        "action_entropy": entropy(action_counts),
        "mean_surprise": surprise_total / env.steps,
        "mean_task_reward": sum(episode_rewards) / max(1, len(episode_rewards))
        if episode_rewards
        else 0.0,
    }


def entropy(counts):
    probabilities = counts / max(1, counts.sum())
    positive = probabilities[probabilities > 0]
    return float(-np.sum(positive * np.log(positive)))


def make_agent(seed, policy, settings, model_hidden_size=HIDDEN_SIZE):
    actor = (
        None
        if policy == "random"
        else SoftmaxActor(seed + 100_000, settings["actor_learning_rate"])
    )
    model = ForwardModel(seed + 200_000, hidden_size=model_hidden_size)
    return actor, model


def pretrain_agent(
    seed, source_tasks, policy, settings, episodes, model_hidden_size=HIDDEN_SIZE
):
    env = TaskEnvironment(seed + 10_000)
    task_rng = np.random.default_rng(seed + 20_000)
    actor, model = make_agent(seed, policy, settings, model_hidden_size)
    metrics = []
    for episode in range(episodes):
        task_family = source_tasks[int(task_rng.integers(len(source_tasks)))]
        metrics.append(
            run_episode(
                env,
                task_family,
                "nominal",
                "train",
                policy,
                actor,
                model,
                settings,
                np.random.default_rng(seed + 30_000 + episode),
                np.random.default_rng(seed + 40_000 + episode),
            )
        )
    return actor, model, {
        "pretrain_interactions": int(sum(item["steps"] for item in metrics)),
        "pretrain_success_rate": float(np.mean([item["success"] for item in metrics])),
        "pretrain_collision_rate": float(
            np.mean([item["collision"] for item in metrics])
        ),
        "pretrain_action_entropy": float(
            np.mean([item["action_entropy"] for item in metrics])
        ),
        "pretrain_forced_random_fraction": float(
            np.mean([item["forced_random_fraction"] for item in metrics])
        ),
        "pretrain_mean_surprise": float(
            np.mean([item["mean_surprise"] for item in metrics])
        ),
    }, env, task_rng


def evaluate_agent(actor, policy, seed, task_family, dynamics_family, episodes):
    successes = 0
    collisions = 0
    min_distances = []
    action_counts = np.zeros(len(ACTIONS), dtype=int)
    forced_random = 0
    total_steps = 0

    for episode in range(episodes):
        env = TaskEnvironment(seed + episode * 10_000)
        obs = env.reset(task_family, dynamics_family, "heldout")
        coin_rng = np.random.default_rng(seed + 100_000 + episode)
        random_action_rng = np.random.default_rng(seed + 200_000 + episode)
        policy_rng = np.random.default_rng(seed + 300_000 + episode)
        min_distance = float(np.linalg.norm(env.active_goal() - env.pos))
        for _ in range(HORIZON):
            if policy == "random":
                action_index = int(random_action_rng.integers(len(ACTIONS)))
                forced_random += 1
            elif coin_rng.random() < EPSILON:
                action_index = int(random_action_rng.integers(len(ACTIONS)))
                forced_random += 1
            else:
                features = actor.features(obs)
                probabilities = actor.distribution(features)
                action_index = int(
                    policy_rng.choice(len(ACTIONS), p=probabilities)
                )
            action_counts[action_index] += 1
            obs, _, done, info = env.step(ACTIONS[action_index])
            successes += int(info["success"])
            collisions += int(info["collision"])
            min_distance = min(
                min_distance,
                float(np.linalg.norm(env.active_goal() - env.pos)),
            )
            total_steps += 1
            if done:
                break
        min_distances.append(min_distance)

    return {
        "success_rate": successes / episodes,
        "collision_rate": collisions / episodes,
        "mean_min_goal_distance": float(np.mean(min_distances)),
        "action_entropy": entropy(action_counts),
        "forced_random_fraction": forced_random / total_steps,
    }


def evaluate_model(model, seed, task_family, dynamics_family, steps=100):
    env = TaskEnvironment(seed + 500_000)
    obs = env.reset(task_family, dynamics_family, "heldout")
    rng = np.random.default_rng(seed + 600_000)
    losses = []
    for action in rng.uniform(-1.0, 1.0, size=(steps, 2)):
        prediction = model.predict(obs, action)
        obs, _, done, _ = env.step(action)
        losses.append(float(np.mean((prediction - obs) ** 2)))
        if done:
            obs = env.reset(task_family, dynamics_family, "heldout")
    return float(np.mean(losses))


def source_tasks_for(heldout_task):
    return tuple(task for task in TASK_FAMILIES if task != heldout_task)


def tune(args):
    rows = []
    rankings = {}
    for heldout_task in TASK_FAMILIES:
        source_tasks = source_tasks_for(heldout_task)
        configurations = []
        for eta, beta, actor_learning_rate in itertools.product(
            (0.1, 1.0),
            (0.5, 2.0),
            (5.0, 10.0, 20.0),
        ):
            configurations.append(
                (
                    "full",
                    {
                        "eta": eta,
                        "beta": beta,
                        "actor_learning_rate": actor_learning_rate,
                    },
                )
            )
        for beta, actor_learning_rate in itertools.product(
            (0.5, 2.0), (5.0, 10.0, 20.0)
        ):
            configurations.append(
                (
                    "goal_only",
                    {
                        "eta": 0.0,
                        "beta": beta,
                        "actor_learning_rate": actor_learning_rate,
                    },
                )
            )

        fold_rows = []
        for policy, settings in configurations:
            for seed in args.validation_seeds:
                actor, model, _, _, _ = pretrain_agent(
                    seed,
                    source_tasks,
                    policy,
                    settings,
                    args.validation_pretrain_episodes,
                )
                task_scores = []
                for source_task_index, task_family in enumerate(source_tasks):
                    score = evaluate_agent(
                        actor,
                        policy,
                        seed + 700_000 + source_task_index * 100_000,
                        task_family,
                        "nominal",
                        args.eval_episodes,
                    )
                    task_scores.append(score)
                row = {
                    "heldout_task_family": heldout_task,
                    "seed": seed,
                    "policy": policy,
                    **settings,
                    "mean_source_success_rate": float(
                        np.mean([score["success_rate"] for score in task_scores])
                    ),
                    "mean_source_min_goal_distance": float(
                        np.mean(
                            [
                                score["mean_min_goal_distance"]
                                for score in task_scores
                            ]
                        )
                    ),
                }
                fold_rows.append(row)
                rows.append(row)
            print(
                f"validation fold={heldout_task} policy={policy} "
                f"settings={settings} complete",
                flush=True,
            )

        rankings[heldout_task] = {}
        for policy in ("full", "goal_only"):
            groups = {}
            for row in fold_rows:
                if row["policy"] != policy:
                    continue
                key = (
                    row["eta"],
                    row["beta"],
                    row["actor_learning_rate"],
                )
                groups.setdefault(key, []).append(row)
            ranking = []
            for (eta, beta, actor_learning_rate), group in groups.items():
                ranking.append(
                    {
                        "eta": eta,
                        "beta": beta,
                        "actor_learning_rate": actor_learning_rate,
                        "mean_source_success_rate": statistics.mean(
                            row["mean_source_success_rate"] for row in group
                        ),
                        "mean_source_min_goal_distance": statistics.mean(
                            row["mean_source_min_goal_distance"] for row in group
                        ),
                        "validation_rows": len(group),
                    }
                )
            ranking.sort(
                key=lambda row: (
                    -row["mean_source_success_rate"],
                    row["mean_source_min_goal_distance"],
                )
            )
            rankings[heldout_task][policy] = ranking

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "validation.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    selected = {
        task: {
            policy: ranking[0]
            for policy, ranking in policy_rankings.items()
        }
        for task, policy_rankings in rankings.items()
    }
    summary = {
        "task_families": TASK_FAMILIES,
        "validation_seeds": args.validation_seeds,
        "validation_pretrain_episodes": args.validation_pretrain_episodes,
        "eval_episodes": args.eval_episodes,
        "epsilon_random_action_fraction": EPSILON,
        "selection_rule": (
            "for each held-out task fold, select each policy separately by "
            "source-task success, tie-break by closest distance; held-out task "
            "results are not used in tuning"
        ),
        "selected": selected,
        "ranking": rankings,
        "model": {
            "hidden_size": HIDDEN_SIZE,
            "learning_rate": MODEL_LEARNING_RATE,
        },
    }
    (args.output_dir / "tuning.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"saved validation.csv and tuning.json in {args.output_dir}")


def run(args):
    tuning = json.loads(args.tuning_json.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for heldout_task, dynamics_family, seed, policy in itertools.product(
        TASK_FAMILIES,
        DYNAMICS_FAMILIES,
        range(args.seed_start, args.seed_start + args.seed_count),
        POLICIES,
    ):
        source_tasks = source_tasks_for(heldout_task)
        if policy == "random":
            settings = {
                "eta": 0.0,
                "beta": 0.0,
                "actor_learning_rate": 0.0,
            }
        else:
            settings = tuning["selected"][heldout_task][policy]
        actor, model, pretrain_metrics, env, task_rng = (
            pretrain_agent(
                seed,
                source_tasks,
                policy,
                settings,
                args.pretrain_episodes,
            )
        )
        adaptation_metrics = []
        for adaptation_episode in range(args.adaptation_episodes + 1):
            if adaptation_episode in (0, 5, args.adaptation_episodes):
                checkpoint = adaptation_episode
                eval_seed = (
                    seed
                    + 1_000_000
                    + TASK_FAMILIES.index(heldout_task) * 100_000
                    + DYNAMICS_FAMILIES.index(dynamics_family) * 10_000
                    + checkpoint * 1_000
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
                    "adaptation_episodes": checkpoint,
                    "pretrain_episodes": args.pretrain_episodes,
                    "adaptation_interactions": int(
                        sum(item["steps"] for item in adaptation_metrics)
                    ),
                    "total_training_interactions": int(
                        pretrain_metrics["pretrain_interactions"]
                        + sum(item["steps"] for item in adaptation_metrics)
                    ),
                    "adaptation_forced_random_fraction": float(
                        sum(
                            item["forced_random_fraction"] * item["steps"]
                            for item in adaptation_metrics
                        )
                        / max(
                            1,
                            sum(item["steps"] for item in adaptation_metrics),
                        )
                    ),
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
                    "mean_min_goal_distance": evaluation[
                        "mean_min_goal_distance"
                    ],
                    "action_entropy": evaluation["action_entropy"],
                    "forced_random_fraction": evaluation[
                        "forced_random_fraction"
                    ],
                }
                rows.append(row)
                print(
                    f"fold={heldout_task:9s} dynamics={dynamics_family:7s} "
                    f"seed={seed} {policy:9s} adapt={checkpoint:02d} "
                    f"success={evaluation['success_rate']:.2f} "
                    f"collision={evaluation['collision_rate']:.2f}",
                    flush=True,
                )
            if adaptation_episode == args.adaptation_episodes:
                break
            adaptation_metrics.append(
                run_episode(
                    env,
                    heldout_task,
                    dynamics_family,
                    "heldout",
                    policy,
                    actor,
                    model,
                    settings,
                    np.random.default_rng(
                        seed + 30_000 + args.pretrain_episodes + adaptation_episode
                    ),
                    np.random.default_rng(
                        seed + 40_000 + args.pretrain_episodes + adaptation_episode
                    ),
                )
            )

    with (args.output_dir / "per_seed.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for heldout_task, dynamics_family, policy, adaptation_episode in itertools.product(
        TASK_FAMILIES, DYNAMICS_FAMILIES, POLICIES, (0, 5, args.adaptation_episodes)
    ):
        subset = [
            row
            for row in rows
            if row["heldout_task_family"] == heldout_task
            and row["dynamics_family"] == dynamics_family
            and row["policy"] == policy
            and row["adaptation_episodes"] == adaptation_episode
        ]
        summary.setdefault(heldout_task, {}).setdefault(dynamics_family, {}).setdefault(
            policy, {}
        )[str(adaptation_episode)] = {
            metric: mean_sd([row[metric] for row in subset])
            for metric in (
                "success_rate",
                "collision_rate",
                "mean_min_goal_distance",
                "heldout_mse",
                "action_entropy",
            )
        }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    metadata = {
        "task_families": TASK_FAMILIES,
        "dynamics_families": DYNAMICS_FAMILIES,
        "leave_one_task_family_out": True,
        "source_task_training_dynamics": "nominal",
        "heldout_goal_region": [0.76, 0.94],
        "test_seeds": list(
            range(args.seed_start, args.seed_start + args.seed_count)
        ),
        "validation_seeds": tuning["validation_seeds"],
        "pretrain_episodes": args.pretrain_episodes,
        "adaptation_episodes": args.adaptation_episodes,
        "evaluation": (
            f"{args.eval_episodes} episodes per checkpoint; {HORIZON} steps "
            "per episode; checkpoints at zero, five, and ten adaptation episodes"
        ),
        "epsilon_random_action_fraction": EPSILON,
        "model": {
            "hidden_size": HIDDEN_SIZE,
            "learning_rate": MODEL_LEARNING_RATE,
        },
        "selected_settings": {
            task: {
                policy: tuning["selected"][task][policy]
                for policy in ("full", "goal_only")
            }
            for task in TASK_FAMILIES
        },
        "compute_fairness": (
            "curiosity and goal-only are matched for model size, environment "
            "interactions, model updates, and action-mixture probability within "
            "each fold/dynamics/seed; capacity scaling is not tested here"
        ),
        "limitations": [
            "Only three hand-designed task families and one synthetic physics shift are tested.",
            "This probes transfer and adaptation, not general intelligence.",
            "Uniform-random action injection matches exogenous exploration, not total action entropy or state coverage.",
            "Evaluation episodes share a trained policy; the independent unit is the training seed.",
            "Condition-wise contrasts are exploratory and are not corrected for multiple comparisons.",
        ],
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"saved per_seed.csv, summary.json, and metadata.json in {args.output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("tune", "run"), default="run")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tuning-json", type=Path)
    parser.add_argument("--validation-seeds", type=int, nargs="+", default=[2000, 2001, 2002, 2003])
    parser.add_argument("--seed-start", type=int, default=3000)
    parser.add_argument("--seed-count", type=int, default=20)
    parser.add_argument("--validation-pretrain-episodes", type=int, default=50)
    parser.add_argument("--pretrain-episodes", type=int, default=50)
    parser.add_argument("--adaptation-episodes", type=int, default=10)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--prediction-eval-steps", type=int, default=100)
    args = parser.parse_args()
    if min(
        args.seed_count,
        args.validation_pretrain_episodes,
        args.pretrain_episodes,
        args.adaptation_episodes,
        args.eval_episodes,
        args.prediction_eval_steps,
    ) < 1:
        parser.error("all counts must be positive")
    if args.adaptation_episodes < 5 or args.adaptation_episodes % 5:
        parser.error("adaptation episodes must be a positive multiple of five")
    if args.mode == "tune":
        if not args.validation_seeds:
            parser.error("at least one validation seed is required")
        tune(args)
    else:
        if args.tuning_json is None:
            parser.error("--tuning-json is required with --mode run")
        run(args)


if __name__ == "__main__":
    main()
