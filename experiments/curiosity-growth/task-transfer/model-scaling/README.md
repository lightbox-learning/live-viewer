# Forward-Model Capacity and Budget Sweep

This follow-up asks whether a larger curiosity forward model or more source-task interaction improves zero-shot transfer in the same hand-designed task suite. It is not a scaling test of a general-purpose AI: the policy remains a fixed linear softmax actor.

## Protocol

- Hold out one task family globally; pretrain on the other two under nominal dynamics, then evaluate on the withheld task and held-out goal region under nominal or rotated dynamics.
- Compare curiosity-plus-task-reward, goal-only, and uniform-random policies.
- Sweep forward-model hidden widths 16, 64, and 256 (624, 1,920, and 7,104 forward-model parameters) and 50 or 200 pretraining episodes (5,000 or 20,000 environment interactions).
- Use 20 independent test seeds, 4000-4019. Each test condition is evaluated on ten episodes with the same evaluation seeds across policies, widths, and budgets.
- Reuse the fold-specific policy and reward settings selected on source tasks for the 64-unit, 50-episode validation. Freeze them across sizes and budgets rather than tuning on test tasks or test seeds.
- Keep the actor architecture, environment, task reward, exploration mixture, optimizer, and interaction horizon fixed. This isolates forward-model capacity, but does not scale the whole agent.

## Run

From the repository root:

```bash
PYTHONPATH=.:experiments/curiosity-growth/task-transfer:experiments/curiosity-growth \
python experiments/curiosity-growth/task-transfer/model_scaling.py \
  --tuning-json experiments/curiosity-growth/task-transfer/validation/tuning.json \
  --output-dir experiments/curiosity-growth/task-transfer/model-scaling/results

python experiments/curiosity-growth/task-transfer/analyze_model_scaling.py \
  experiments/curiosity-growth/task-transfer/model-scaling/results/per_seed.csv \
  experiments/curiosity-growth/task-transfer/model-scaling/results/paired_contrasts.json
```

The analyzer checks the complete grid, finite metrics, fixed interaction budgets, and matched exogenous exploration fractions for the learned policies. Paired bootstrap intervals use the training seed as the independent unit. All condition-wise contrasts are exploratory and uncorrected for multiple comparisons.

## Results

The completed run contains 2,160 rows and 414 exploratory paired contrasts. Averaged equally across task and dynamics conditions, curiosity success at 50 episodes was 11.1%, 12.9%, and 13.9% for widths 16, 64, and 256; at 200 episodes it was 13.0%, 13.4%, and 15.7%. Goal-only success was 15.3% at 50 episodes and 14.7% at 200 episodes for every width; random success was 5.3%.

The descriptive curiosity gain from width 16 to 256 was 2.8 percentage points at 50 episodes (paired 95% interval -1.4 to +7.1) and 2.7 points at 200 episodes (-0.7 to +6.2). Increasing the budget from 50 to 200 episodes changed curiosity success by +1.4 points (-0.8 to +3.8), averaged across widths. These intervals include zero. Source-task success also remained modest (roughly 15-20%), so this run does not establish a reliable scaling trend or strong learned competence.

This is evidence that a wider forward model may be worth testing further, not that larger agents are smarter: the policy did not scale, the width comparisons are noisy, and the task suite is deliberately narrow.

## Limitations

- Only the forward-model hidden width changes; the policy remains linear. This does not test scaling of the complete agent or an LLM.
- The task battery is small and hand-designed, and the task reward is shaped.
- Validation settings are fixed from the 64-unit model across widths, so size-specific optimization is not tested.
- Success rates in the preceding transfer study were modest. These results should be read as a narrow scaling probe, not as evidence for or against AGI.
