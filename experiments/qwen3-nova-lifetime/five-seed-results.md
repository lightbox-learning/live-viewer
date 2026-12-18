# Offline Qwen3 4B vs. Nova | Five paired lifetimes

Seeds 42, 143, 244, 345, and 446. Each arm ran 2,500 steps. The four new seeds came from the earlier five-seed Light Box benchmark.

![Held-out prediction curves by policy across five seeds](five-seed-curves.png)

## What repeated from seed 42

- Blind-angle prediction favored Qwen-selected actions in all five seeds. Mean error was 99.0% lower.
- Moving-start prediction favored Qwen in four seeds, with 12.5% lower mean error. Seed 345 favored Nova.
- Stationary-start prediction favored Qwen for seed 42 and two additional seeds. The five-seed mean favored Nova. Seed 345 had the largest reversal, and seed 446 also favored Nova.
- Qwen-controlled learners unlocked light later and reached 1g sooner in all five seeds. Floor contact itself occurred later with Qwen for seed 143.

## Final shared probes

| Probe | Mean Qwen MSE | Mean Nova MSE | Qwen lower / tied / Nova lower |
|---|---:|---:|---:|
| Blind angle at 0g | 0.00282304 | 0.29357636 | 5 / 0 / 0 |
| Stationary at 1g | 0.13189180 | 0.12482424 | 3 / 0 / 2 |
| Moving at 1g | 0.11495575 | 0.13133145 | 4 / 0 / 1 |

Lower is better. Each probe uses the same 200 frozen examples for both policies at every checkpoint.

## Graduation after completed steps

| Seed | Light Qwen / Nova | Floor Qwen / Nova | 1g Qwen / Nova | Invalid Qwen choices |
|---:|---:|---:|---:|---:|
| 42 | 99 / 33 | 128 / 237 | 132 / 241 | 0 |
| 143 | 125 / 34 | 152 / 78 | 156 / 201 | 0 |
| 244 | 80 / 33 | 126 / 218 | 130 / 262 | 0 |
| 345 | 99 / 50 | 151 / 157 | 155 / 161 | 0 |
| 446 | 69 / 41 | 99 / 174 | 103 / 178 | 0 |

New gravity and sensing take effect on the following step. An invalid Qwen response, if present, uses that arm’s curiosity policy.

## Method and verification

Each pair starts with the same seeded 18 weights and receives the same 12 uniformly drawn torque/push candidates each step. The frozen Qwen3 4B Q4_K_M picks an action from the visible observations and candidate list. Nova picks by predicted novelty. Each choice produces one transition and one linear model update in that policy’s own world. Threshold 0.008, learning rate 0.08, rolling window 25, the original physics and the original curriculum all remain in force.

Seed 42 is the prior single-slot result. The four new lifetimes share one offline CUDA Unsloth server with four request slots. Each request is independent and uses the same prompt and decoding settings as the earlier run. Concurrency and inference kernels can affect determinism. The recorded choices make the trajectories and scoring replayable without running the model.

The verifier replayed each candidate and per-step observation, loss, and phase transition, and recomputed all shared probes. The runner also checks the linear update against its closed-form single-example MSE identity at every step.

Training loss follows each arm’s own trajectory and sensors. The common probes provide comparable one-step measurements. The five seeds are an exploratory replication. These results quantify the behavior of the complete policy plus curriculum on this simulator.

The original seed-42 reproduction bundle is attached to PR #3. This update records the five verified lifetimes as tabular data and a figure.
The original viewer is included under the MIT license by N.K. Williams.

## Data files

- [Held-out curves by seed](per-seed-held-out-curves.csv)
- [Mean held-out curves and seed standard deviations](mean-held-out-curves.csv)
- [All phase and gravity transitions](five-seed-phase-transitions.csv)
- [Milestone steps by seed](milestones.csv)
- [Paired final probe scores](paired-final-probe-scores.csv)
- [Independent baseline verification](reference-verification.txt)