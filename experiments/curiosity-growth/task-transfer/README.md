# Held-Out Task-Family Transfer Test

This study tests cross-task transfer and few-shot adaptation in a small point-mass simulator. It is not a direct test of AGI or parameter-count scaling.

## Protocol

- Task families are goal-reaching, ordered two-waypoint navigation, and reaching while avoiding a circular hazard.
- Use leave-one-family-out evaluation: for each fold, pretrain on the other two task families, then adapt on the unseen family. Hyperparameters for each fold are selected only using its two source families and separate validation seeds.
- Pretraining uses nominal physics and center-region goals. Test goals are sampled from a held-out corner region. Test dynamics are either nominal or a rotated, cross-coupled action map with higher friction; all settings are frozen before test seeds.
- Compare curiosity-plus-task-reward, task-reward-only, and uniform-random actions. The learned policies use the same fixed 20% uniform-action mixture, model architecture, optimizer-step budget, and task interactions.
- Pretrain for 50 episodes, then measure zero-shot performance and performance after 5 and 10 held-out adaptation episodes. Each episode has 100 steps; evaluate on ten fresh episodes at each checkpoint.
- Use 20 independent test seeds per held-out task and dynamics condition. Report success, collision rate, minimum goal distance, and held-out prediction MSE. Seed-level paired bootstrap intervals compare curiosity against goal-only.

The curiosity policy uses `eta * mean((predicted_observation - next_observation)**2) + beta * task_reward`. The goal-only control uses the same forward model, actor, and training interactions, but sets `eta=0`. Both are tuned independently on source-task validation data; neither sees the held-out task family during tuning or pretraining.

This is a deliberately small, hand-designed battery. It probes whether the method transfers across these task and dynamics shifts; a positive result would still not demonstrate general intelligence.

The related [`model-scaling/README.md`](model-scaling/README.md) follow-up varies forward-model width and source-task interaction budget on the same held-out task families. It keeps the linear actor fixed, so it tests predictor capacity rather than scaling the whole agent.

## Run

From the repository root:

```bash
PYTHONPATH=.:experiments/curiosity-growth python experiments/curiosity-growth/task-transfer/task_transfer.py \
  --mode tune --validation-pretrain-episodes 50 --eval-episodes 10 \
  --output-dir experiments/curiosity-growth/task-transfer/validation

PYTHONPATH=.:experiments/curiosity-growth python experiments/curiosity-growth/task-transfer/task_transfer.py \
  --mode run \
  --tuning-json experiments/curiosity-growth/task-transfer/validation/tuning.json \
  --pretrain-episodes 50 \
  --eval-episodes 10 \
  --output-dir experiments/curiosity-growth/task-transfer/results

python experiments/curiosity-growth/task-transfer/analyze_transfer.py \
  experiments/curiosity-growth/task-transfer/results/per_seed.csv \
  experiments/curiosity-growth/task-transfer/results/paired_contrasts.json \
  --pretrain-episodes 50
```

## Results

The final run contains 1,080 rows across 20 test seeds, three held-out task families, two dynamics conditions, three policies, and three adaptation checkpoints. Validation used separate seeds 2000-2003 and selected each learned policy's settings using source-task success and then minimum goal distance. The test data were not used for tuning. The analyzer validated finite outputs, the complete task/policy/checkpoint grid, and equal training interactions and forced-random-action fractions between the learned policies.

Across all task and dynamics conditions, mean success for curiosity was 11.0% at zero-shot and 12.5% after ten adaptation episodes; goal-only was 13.2% and 16.8%, respectively; random was 4.8% and 4.9%. Of the 18 condition-specific curiosity-minus-goal-only success intervals at the final checkpoint, none excluded zero. Estimates ranged from -13.5 percentage points for nominal reach (95% paired bootstrap interval -29.5 to +2.5) to +1.5 points for rotated waypoint (-8.0 to +9.0). A zero-shot advantage for rotated reach (+14.5 points, +5.0 to +25.5) did not persist through adaptation; nominal reach at five adaptation episodes favored goal-only (-18.5 points, -33.0 to -4.0).

This benchmark does not show a reliable task-success benefit from curiosity or evidence of scaling toward general AI. Success remained modest, especially under rotated dynamics and obstacle avoidance, and the condition-wise intervals are exploratory without multiple-comparison correction. Random controls also had lower held-out one-step prediction MSE than the learned policies, so prediction error alone should not be treated as evidence of useful transfer.
