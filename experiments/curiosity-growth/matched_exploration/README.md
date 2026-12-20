# Matched-Exploration Follow-up

## Question

With the same fixed source of random actions, does adding forward-model prediction error to a goal-progress reward improve held-out target success over a separately tuned goal-only controller?

## Protocol

- Fix the forward model to the 64-unit MLP and the randomized nonlinear environment used in the prior study; compare staged and ungated training.
- Compare curiosity-plus-goal, goal-only, and a uniform-random control. Tune the curiosity and goal-only actor/reward settings separately on validation seeds 920–923, using the same success-based selection rule and the same exploration mixture.
- For both learned policies, use a 20% uniform-action mixture throughout training and evaluation. This matches the *exogenous random-action injection*, not the policies' total action entropy or resulting state coverage; log both action entropy and 10×10 state coverage.
- Reserve test seeds 1000–1039. Train for 2,500 steps per condition; evaluate five episodes per target for 250 steps on the default target `[0.75, 0.75]` and held-out target `[0.85, 0.70]`.
- Use target success as the primary outcome. Also report closest distance, one-step prediction MSE, action entropy, and coverage. Evaluation episodes are averaged within each training seed; the seed is the statistical unit.
- Compare curiosity-plus-goal against goal-only with paired seed-level differences and 10,000-resample percentile bootstrap 95% intervals. Treat all comparisons as exploratory and do not adjust for multiple comparisons.

The shared random-action schedule is generated from seed-derived streams; policy-action sampling and learner randomness use separate streams. This gives learned policies the same exogenous random-action opportunities while allowing their policy-driven actions and resulting state distributions to differ. The random baseline uses uniform actions at every step and is not tuned.

The goal-progress reward is distance reduction plus a bonus when moving into the hit radius from outside, gated until target visibility. Re-entering the radius after leaving it can earn the bonus again. The curiosity reward adds `eta * sum(prediction_error**2)` to that goal reward. The optimizer remains episodic REINFORCE; this is a controlled simulation, not a physical robotics benchmark.

## Run

From the repository root:

```bash
PYTHONPATH=. python experiments/curiosity-growth/matched_exploration.py \
  --mode tune --steps 1500 --eval-episodes 3 --eval-steps 200 \
  --output-dir experiments/curiosity-growth/matched_exploration/validation

PYTHONPATH=. python experiments/curiosity-growth/matched_exploration.py \
  --mode run \
  --tuning-json experiments/curiosity-growth/matched_exploration/validation/validation.json \
  --seed-start 1000 --seed-count 40 --steps 2500 \
  --eval-episodes 5 --eval-steps 250 \
  --output-dir experiments/curiosity-growth/matched_exploration/results

python experiments/curiosity-growth/analyze_matched_exploration.py \
  experiments/curiosity-growth/matched_exploration/results/per_seed.csv \
  experiments/curiosity-growth/matched_exploration/results/paired_contrasts.json
```

## Results

The separately tuned validation settings were `eta=0.5`, `beta=1.0`, actor learning rate `10` for curiosity-plus-goal, and `beta=0.5`, actor learning rate `10` for goal-only. On the untouched 40-seed test set, curiosity-minus-goal-only paired success differences were:

| Training schedule | Default target | Held-out target |
|---|---:|---:|
| Staged | −1.5 percentage points (95% bootstrap interval −8.5 to +5.0) | −3.0 points (−9.0 to +3.0) |
| Ungated | +2.0 points (−4.0 to +8.5) | +0.5 points (−5.0 to +6.5) |

All four intervals include zero. In staged training, curiosity also visited 4.35 fewer 10×10 state cells on average than goal-only (95% interval −8.33 to −0.60), despite identical seed-paired random-action injection. Random-action controls had no target hits in the test episodes, but achieved the lowest mean one-step prediction MSE (0.0022–0.0024, versus 0.0073–0.0165 for curiosity and 0.0084–0.0221 for goal-only, depending on schedule). Thus, under matched 20% random-action injection, the curiosity bonus did not produce a reliable task-success improvement; prediction error and task competence remain distinct measures.

The 40 seeds are the independent units; the five evaluation episodes per target share one trained policy. `results/paired_contrasts.json` contains the seed-paired estimates and intervals. These contrasts are exploratory and uncorrected for multiple comparisons.
