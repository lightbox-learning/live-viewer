# Curiosity and Model-Growth Experiment

This exploratory simulation asks whether a curiosity reward based on forward-model prediction error helps a small controller as the forward model and environment grow more complex. It is a new experiment inspired by the Light Box Learning paper, not a replication of the paper's results or a test of general intelligence.

## Reproduce

Run commands from the repository root. NumPy and Matplotlib are already listed in the repository requirements; no additional dependencies are needed.

```bash
PYTHONPATH=. python experiments/curiosity-growth/tune_growth_hyperparameters.py \
  --seeds 910 911 912 913 --steps 1500 --eval-episodes 3 --eval-steps 200 \
  --output-dir experiments/curiosity-growth/validation

PYTHONPATH=. python experiments/curiosity-growth/model_growth_experiment.py \
  --seeds 20 --steps 2500 --eval-episodes 5 --eval-steps 250 \
  --actor-learning-rate 10 --eta 0.5 --beta 1 \
  --output-dir experiments/curiosity-growth/results

python experiments/curiosity-growth/analyze_paired_results.py \
  experiments/curiosity-growth/results/per_seed.csv \
  experiments/curiosity-growth/results/paired_contrasts.json

PYTHONPATH=. python experiments/curiosity-growth/matched_exploration.py \
  --mode tune --steps 1500 --eval-episodes 3 --eval-steps 200 \
  --output-dir experiments/curiosity-growth/matched_exploration/validation

PYTHONPATH=. python experiments/curiosity-growth/matched_exploration.py \
  --mode run \
  --tuning-json experiments/curiosity-growth/matched_exploration/validation/validation.json \
  --output-dir experiments/curiosity-growth/matched_exploration/results

python experiments/curiosity-growth/analyze_matched_exploration.py \
  experiments/curiosity-growth/matched_exploration/results/per_seed.csv \
  experiments/curiosity-growth/matched_exploration/results/paired_contrasts.json
```

The committed CSV and JSON files are the outputs from the run documented below. Commands overwrite output files of the same names, so select a different output directory to preserve them.

## Design

The experiment varies forward-model capacity (the repository's linear learner, a 16-unit MLP, or a 64-unit MLP), environment dynamics (the original environment or a randomized/noisy nonlinear variant), learning schedule (staged or ungated), and action/reward policy (curiosity plus goal progress, goal progress alone, or uniform-random actions). The nonlinear environment randomizes target position, action gain, and friction gain at rollout boundaries, adds observation noise, and includes nonlinear actuator-ground coupling.

The policy is a linear softmax actor trained with episodic REINFORCE over 25 discrete torque/push actions. Its optimizer is an experiment choice: the paper describes an intrinsic prediction-error reward, but does not specify this optimizer, the goal-progress reward, or reward scaling. The full reward here is `eta * sum(prediction_error**2) + beta * goal_progress`; goal-only sets the curiosity coefficient to zero. Goal progress is the distance decrease plus a bonus when moving into the hit radius from outside, and is gated until target visibility. Re-entering the radius can earn the bonus again. The actor uses entropy weight 0.01 and discount 0.99.

The forward-model learning rates were selected using separate validation seeds 900–903, then held fixed. The REINFORCE settings were selected using validation seeds 910–913 from `eta`, `beta` in `{0.5, 1, 2}` and actor learning rate in `{2, 5, 10}`. The selection target was the MLP-64 in nonlinear dynamics; the rule maximized mean target success across staged/ungated regimes and default/held-out targets, then minimized mean closest distance. The selected settings were `eta=0.5`, `beta=1.0`, and actor learning rate `10`. The held-out study uses seeds 0–19. Do not interpret the validation sweep as an independent performance estimate.

Each trained seed is evaluated on default target `[0.75, 0.75]` and held-out target `[0.85, 0.70]`, with five episodes of 250 steps per target. Those episodes share the same trained policy and are not independent training runs. `per_seed.csv` contains the training seed as the unit of replication; `summary.json` reports condition means and standard deviations. `analyze_paired_results.py` validates the row grid and calculates paired differences by seed with percentile bootstrap 95% intervals (10,000 resamples). Contrasts are exploratory and are not corrected for multiple comparisons.

## Results

Across the 240 condition/seed rows for each policy, mean default-target success was 9.4% for curiosity-plus-goal, 8.6% for goal-only, and 0% for random; held-out-target success was 7.8%, 5.3%, and 0%, respectively. Mean one-step held-out MSE was 0.0131, 0.0226, and 0.0025. These are descriptive aggregates over repeated seeds across conditions, not 240 independent experiments. Curiosity's task-success advantage is small and inconsistent, while random-action model training has the lowest prediction error. `results/summary.json` and `results/paired_contrasts.json` provide condition-level outcomes and paired uncertainty intervals. No general-AI inference is supported.

## Limitations

- This is a hand-designed toy environment and nonlinear variation, not a standard robotics benchmark.
- Prediction error is not itself evidence of useful exploration or task competence.
- The reward is shaped and includes goal progress; the paper does not define this control objective or the REINFORCE optimizer.
- Hyperparameter selection targets one model/environment combination and observed validation success is modest.
- Twenty training seeds remain a small sample; the many condition-wise contrasts are exploratory.
- Results do not establish that the concept scales to general AI, physical robots, or real-world environments.

## Matched-exploration follow-up

[`matched_exploration/README.md`](matched_exploration/README.md) specifies a focused follow-up that separately tunes curiosity-plus-goal and goal-only policies while giving both the same 20% uniform-action mixture. It records action entropy and state coverage because equal random-action injection does not guarantee equal total exploration. The 40-seed test run and paired contrasts are in `matched_exploration/results/`.
