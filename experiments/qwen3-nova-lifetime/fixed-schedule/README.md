# Qwen3 4B vs. Nova with a fixed phase schedule

Both policies completed 2,500 steps on each of seeds 42, 143, 244, 345, and 446. The fixed schedule used the original seed-42 Nova timing for both policies. Light became available on step 34, and gravity increased from 0.2g to 1g over steps 238–242. Each pair started with the same weights and received the same 12 candidate actions at each step. Qwen3 4B Q4_K_M selected actions through the offline Unsloth runtime. Nova used the viewer’s curiosity policy. Each arm trained the same linear predictor on its own trajectory at a learning rate of 0.08.

![Mean held-out learning curves for Qwen and Nova under adaptive and fixed schedules](fixed-vs-adaptive-curves.png)

## Final shared probes

Each probe scores the same 200 held-out examples for both policies. MSE is averaged across the five seeds. Lower is better.

| Probe | Adaptive Qwen MSE | Adaptive Nova MSE | Fixed Qwen MSE | Fixed Nova MSE | Qwen wins, adaptive → fixed |
|---|---:|---:|---:|---:|---:|
| Blind angle at 0g | 0.00282304 | 0.29357636 | 0.01459819 | 0.27927451 | 5/5 → 5/5 |
| Stationary start at 1g | 0.13189180 | 0.12482424 | 0.13142864 | 0.13759499 | 3/5 → 2/5 |
| Moving start at 1g | 0.11495575 | 0.13133145 | 0.11651794 | 0.14442124 | 4/5 → 4/5 |

The blind-angle advantage held in all five seeds, with 94.8% lower mean error in the fixed runs. The moving-start advantage held in four seeds, with 19.3% lower mean error. The stationary-start mean shifted from 5.7% higher with Qwen in the adaptive runs to 4.5% lower in the fixed runs, while the number of Qwen wins fell from three to two.

## What the schedule comparison can establish

Within each fixed pair, phase timing was identical. Across schedules, Qwen’s first different action occurred at steps 3, 1, 11, 15, and 19 for seeds 42, 143, 244, 345, and 446, respectively. In each case the request was identical at that step, and the difference preceded the first scheduled sensing change at step 34. The historical adaptive runs used one or four inference slots. The fixed run used five. The source of the early action differences is unresolved. The fixed-versus-adaptive comparison is descriptive, and the effect of phase timing alone remains undetermined.

## Verification and data

Replay verified the 25,000 policy steps, including candidate actions, observations, losses, phase transitions, and shared probe scores. All 12,500 Qwen choices were valid. The first 1,670 saved decisions per seed matched the completed traces exactly after resuming. All 12,500 fixed-schedule Nova rows matched the separately saved fixed Nova baseline exactly.

- [Fixed-schedule final probe scores by seed](paired-final-probe-scores.csv) and [adaptive final probe scores by seed](../paired-final-probe-scores.csv)
- [Fixed versus adaptive score differences by seed](fixed-vs-adaptive.csv)
- [Mean learning curves every 25 steps](fixed-vs-adaptive-curves.csv), [fixed-schedule curves by seed](per-seed-held-out-curves.csv), and [fixed-schedule plot by seed](five-seed-curves.png)
- [Fixed phase transitions](phase-transitions.csv) and [baseline and early-action audit](baseline-and-prefix-audit.md)

## Matched one-slot follow-up

The [verified five-seed one-slot comparison](one-slot/README.md) matched all pre-transition Qwen choices and checked whether the seed 42 tradeoff repeated.
