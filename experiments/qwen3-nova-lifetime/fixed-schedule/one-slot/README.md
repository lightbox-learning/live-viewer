# Qwen3 4B fixed versus adaptive timing with one inference slot

The earlier [five-seed comparison](../README.md) found Qwen action differences before phase timing changed. This rerun used the same offline Unsloth CUDA inference slot for both schedules within each seed. The model, prompt, 4,096-token context, temperature 0, inference seed 42, and 80-token output limit matched. Prompt reuse was disabled, and each choice was requested independently. The simulator seeds were 42, 143, 244, 345, and 446. Each policy ran 2,500 steps per schedule with the same initial weights and 12 seeded candidate actions per step.

## Choice verification

| Seed | Valid choices matched before divergence | First different observation request | First different Qwen action |
|---:|---:|---:|---:|
| 42 | 33/33 | 34 | 39 |
| 143 | 33/33 | 34 | 34 |
| 244 | 33/33 | 34 | 38 |
| 345 | 33/33 | 34 | 36 |
| 446 | 33/33 | 34 | 37 |

All 165 paired requests and selected actions matched exactly before the schedule difference. All 25,000 Qwen selections were valid. Replay verified both policies’ trajectories, phase transitions, and held-out probe scores.

![Mean held-out prediction error across all five seeds](five-seed-schedule-curves.png)

## Where the seed 42 tradeoff held

The full seed 42 pattern held in **three of five seeds (42, 345, and 446)**. Adaptive timing had lower final blind-angle error in all five. Fixed timing had lower error on both 1g probes in those three seeds. Adaptive timing had lower error on all three probes in seeds 143 and 244, where the larger 1g differences gave adaptive timing lower five-seed means.

| Final shared probe | Adaptive Qwen mean MSE | Fixed Qwen mean MSE | Seeds favoring adaptive | Seeds favoring fixed |
|---|---:|---:|---:|---:|
| Blind angle at 0g | 0.00332094 | 0.01346935 | 5 | 0 |
| Stationary start at 1g | 0.12542842 | 0.13581267 | 2 | 3 |
| Moving start at 1g | 0.10919731 | 0.12014263 | 2 | 3 |

Lower MSE is better. Each probe uses 200 shared held-out examples, and each seed has equal weight in the mean.

## What the comparison establishes

The matched prefix resolves the earlier pre-transition mismatch under these inference settings. The fixed schedule enables light on interaction 34 and increases gravity over interactions 238–242. The adaptive schedule uses rolling prediction error to advance each arm. This comparison estimates the effect of changing the schedule as a whole, including the actions and trajectories that follow. Light access and gravity timing vary together across the schedules, so their individual contributions remain unresolved.

[Verification by seed](prefix-checks.csv) · [Final probe scores by seed](paired-final-probe-scores.csv) · [Mean learning curves](mean-probe-curves.csv) · [Learning curves by seed](per-seed-probe-curves.csv) · [Phase transitions by seed](phase-transitions.csv)
