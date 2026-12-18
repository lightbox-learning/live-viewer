"""Run the four-condition experiment proposed in live-viewer issue #1."""

import argparse
from contextlib import nullcontext
import csv
from pathlib import Path
import sys

import numpy as np

from light_box_live_viewer import CuriousForwardLearner, LightBoxEnv


SEEDS = (0, 1, 7, 21, 42, 88, 101, 143, 244, 345, 446)
CONDITIONS = (("full", "fixed"), ("staged", "fixed"),
              ("full", "ramped"), ("staged", "ramped"))
FIELDS = ("seed", "steps", "senses", "gravity", "blind_angle_mse",
          "stationary_1g_mse", "moving_1g_mse")


def make_probes():
    """Build the same frozen probes as the Light Box Lab export."""
    random = CuriousForwardLearner(seed=2026).rng
    blind_rows = random.uniform(-1.0, 1.0, size=(200, 5))
    angle, torque, push, px, py = blind_rows.T
    angle = 1.2 * angle
    zero = np.zeros_like(angle)
    blind = np.column_stack((angle, zero, zero, torque, push, zero))
    blind_truth = np.column_stack((angle + 0.1 * torque, zero, zero))

    def full_probe(rows, velocity):
        angle, torque, push, px, py = rows[:, :5].T
        angle = 1.2 * angle
        position = (np.column_stack((px, py)) + 1) / 2
        inputs = np.column_stack((
            angle, 1 - np.linalg.norm(1 - position, axis=1) / 1.42,
            0.75 - position[:, 0], torque, push, np.ones_like(angle),
        ))
        acceleration = np.column_stack((-0.064 * push, 0.06 * torque - 0.03))
        next_pos = np.clip(position + acceleration + 0.85 * velocity, 0, 1)
        truth = np.column_stack((
            angle + 0.1 * torque, 1 - np.linalg.norm(1 - next_pos, axis=1) / 1.42,
            0.75 - next_pos[:, 0],
        ))
        return inputs, truth

    stationary = full_probe(blind_rows, np.zeros((200, 2)))
    random = CuriousForwardLearner(seed=2026).rng
    random.uniform(-1.0, 1.0, size=10_000)
    moving_rows = random.uniform(-1.0, 1.0, size=(200, 7))
    moving = full_probe(moving_rows, 0.2 * moving_rows[:, 5:])
    return ((blind, blind_truth), stationary, moving)


def probe_errors(weights, probes):
    for index, (inputs, truth) in enumerate(probes):
        error = inputs @ weights.T - truth
        if index == 0:
            error = error[:, 0]
        yield float(np.mean(error ** 2))


def trial(seed, steps, learning_rate, probes):
    checkpoints = {n for n in (250, 2500, 10_000) if n < steps} | {steps}
    # The viewer draws its initial weights first, then takes actions from this
    # same generator. Precompute one shared uniform stream for all conditions.
    random = CuriousForwardLearner(seed=seed).rng
    actions = random.uniform(-1.0, 1.0, size=(steps, 2))
    records = []
    for senses, gravity in CONDITIONS:
        env = LightBoxEnv(staged=senses == "staged")
        learner = CuriousForwardLearner(seed=seed, lr=learning_rate)
        obs = env.reset()
        env.friction = 0.8
        for step, action in enumerate(actions, 1):
            env.gate[1:] = int(senses == "full" or step >= 34)
            env.gravity = 1.0 if gravity == "fixed" else min(1.0, max(0.0, (step - 237) / 5))
            next_obs = env.step(action)
            learner.update(obs, action, env.gravity, next_obs)
            obs = next_obs
            if step in checkpoints:
                values = (seed, step, senses, gravity, *probe_errors(learner.W, probes))
                records.append(dict(zip(FIELDS, values)))
    order = {condition: index for index, condition in enumerate(CONDITIONS)}
    return sorted(records, key=lambda record: (record["steps"], order[record["senses"], record["gravity"]]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--output", type=Path, help="CSV path. Defaults to stdout.")
    args = parser.parse_args()
    if not 1 <= args.steps <= 10_000:
        parser.error("--steps must be between 1 and 10000")
    if not 0.001 <= args.learning_rate <= 0.1:
        parser.error("--learning-rate must be between 0.001 and 0.1")
    if any(seed < 0 for seed in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be distinct nonnegative integers")

    probes = make_probes()
    with (args.output.open("w", newline="", encoding="utf-8") if args.output else nullcontext(sys.stdout)) as output:
        writer = csv.DictWriter(output, fieldnames=(*FIELDS, "learning_rate"))
        writer.writeheader()
        for seed in args.seeds:
            for row in trial(seed, args.steps, args.learning_rate, probes):
                writer.writerow({**row, "learning_rate": args.learning_rate})


if __name__ == "__main__":
    main()

