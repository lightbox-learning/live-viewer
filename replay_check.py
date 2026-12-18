"""Headless deterministic replay check for the default viewer."""

from collections import deque

import numpy as np

from light_box_live_viewer import CuriousForwardLearner, LightBoxEnv


# Seed 42, default learning rate and threshold. Captured from the unmodified
# viewer loop. Each checkpoint records action, position, velocity, observation,
# rolling error and gravity, in that order. No rendering is required.
STEPS = (1, 33, 241, 2500)
MILESTONES = [
    (33, "2A_LIGHT_BOX", 0.0),
    (237, "2B_FLOOR_GRAVITY", 0.2),
    (238, "2B_FLOOR_GRAVITY", 0.4),
    (239, "2B_FLOOR_GRAVITY", 0.6),
    (240, "2B_FLOOR_GRAVITY", 0.8),
    (241, "2B_FLOOR_GRAVITY", 1.0),
]
EXPECTED = [[0.5567669941475237,
  -0.6107225842960649,
  0.16946387078519676,
  0.2278383497073762,
  -0.030536129214803243,
  0.027838349707376187,
  0.055676699414752374,
  0.0,
  0.0,
  0.024942820439204243,
  0.0],
 [-0.940330459800605,
  -0.30704268918563815,
  0.0,
  0.23826491076094142,
  -0.13435164976898667,
  0.011391495549225916,
  -0.021996909370729345,
  0.0,
  0.0,
  0.00798000124204781,
  0.0],
 [0.9910523581238839,
  0.988697133894064,
  0.9307164193055792,
  0.0,
  -0.0591958577543966,
  -0.05786151628546415,
  -0.16249997498768887,
  0.294086454991756,
  -0.18071641930557925,
  0.006962986054453205,
  1.0],
 [0.7311411444177311,
  0.8955083597681943,
  1.0,
  0.0,
  0.04755522844433702,
  -0.18197619290051403,
  -0.37109857495469245,
  0.2957746478873239,
  -0.25,
  0.0008992783643820299,
  1.0]]


def replay():
    env = LightBoxEnv()
    learner = CuriousForwardLearner(seed=42)
    obs = env.reset()
    errors = deque(maxlen=25)
    checkpoints = []
    milestones = []

    for step in range(1, STEPS[-1] + 1):
        action = learner.select_action(obs, env.gravity)
        next_obs = env.step(action)
        errors.append(learner.update(obs, action, env.gravity, next_obs))
        rolling = float(np.mean(errors))
        previous = (env.phase, env.gravity)
        if len(errors) == errors.maxlen:
            env.update_curriculum(rolling, tau=0.008)
        obs = next_obs

        if (env.phase, env.gravity) != previous:
            milestones.append((step, env.phase, env.gravity))
        if step in STEPS:
            checkpoints.append([*action, *env.pos, *env.vel, *obs, rolling, env.gravity])

    return checkpoints, milestones


def main():
    checkpoints, milestones = replay()
    repeated, repeated_milestones = replay()
    np.testing.assert_array_equal(checkpoints, repeated)
    np.testing.assert_allclose(checkpoints, EXPECTED, rtol=0, atol=1e-10)
    if milestones != MILESTONES or repeated_milestones != MILESTONES:
        raise AssertionError(f"Unexpected milestones: {milestones!r}")
    print("Seed 42 replay passed at steps 1, 33, 241 and 2500. All six milestones matched.")


if __name__ == "__main__":
    main()
