# Offline Qwen3 4B vs. Nova lifetime

Seed 42, 2,500 steps per policy. Both arms started with identical weights and received the same 12 candidates at each step. One arm used Qwen3 4B Q4_K_M through local Unsloth to select a candidate. The other used the viewer’s curiosity policy. Each action trained the original linear learner on its arm’s own trajectory. All 2,500 Qwen choices were valid.

![Learning curves and gravity over 2,500 steps](learning-curves.png)

| Held-out probe at step 2,500 | Qwen-selected actions MSE | Nova curiosity MSE |
|---|---:|---:|
| Blind angle at 0g | 0.00024942 | 0.31107522 |
| Stationary start at 1g | 0.12120500 | 0.15986318 |
| Moving start at 1g | 0.10389470 | 0.16923462 |

| Policy | Light unlocked | Floor contact | Full gravity |
|---|---:|---:|---:|
| Qwen3 4B | 99 | 128 | 132 |
| Nova curiosity | 33 | 237 | 241 |

Each held-out probe scores 200 fixed examples shared by both learners. The angle-only probe uses 0g and masks the other sensors. The new conditions apply after the listed transition steps.

The learned coefficient on prior angle was 0.999994 with Qwen selecting actions and 0.198796 with Nova curiosity. The simulator’s reference coefficient is 1 on the blind probe, where angles stay away from clipping. This helps explain the blind-angle gap. The result is for one seed and one prompt. Each policy affected both the trajectory and curriculum timing.

## Verification and data

- [Held-out probe curves](held-out-probes.csv) record scores at initialization and every 25 steps.
- [Phase transitions](phase-transitions.csv) record phase, gravity, and rolling training MSE at each transition.
- Both trajectories, errors, and transitions were recomputed from the saved actions. All 2,500 Nova positions, rolling errors, and gravity values matched the independent seed-42 reference within floating-point tolerance.

The pull request attachment contains the replay scripts, saved decisions, and per-step curves. Extract the ZIP and run python verify_report.py seed42-full to verify without model inference. The original viewer and its dependencies are unchanged.

## Five-seed follow-ups

- [Adaptive phase timing](five-seed-results.md)
- [Fixed phase timing and comparison](fixed-schedule/README.md)
