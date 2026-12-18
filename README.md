# Light Box Learning — Live Viewer (`lightbox-learning/live-viewer`)

> *"Transparency isn't something you bolt onto an AI after it's trained—it is a property of the environment you raise it in."*  
> — **N.K. Williams**

A pure, real-time visual window into the exact, un-tweaked `LightBoxEnv` physics and `CuriousForwardLearner` from [`lightbox-learning/core`](https://github.com/lightbox-learning/core) across a **2,500-step developmental lifetime**.

Unlike demo scripts that add hand-coded reward shaping to force movement, this viewer keeps the physics **100% pure** so you can watch the agent naturally progress through every developmental milestone on its own:

1. **Phase 1 — Dark Box (`0.0g`, `M = [1, 0, 0]`):** Pitch-dark zero-gravity proprioceptive babbling to map internal limb boundaries without visual distraction.
2. **Phase 2a — Light Box (`0.0g`, `M = [1, 1, 1]`):** Illumination turns on alongside the target object; the agent calibrates light gradients and Newtonian inertia.
3. **Phase 2b — Floor Contact & Gravity Annealing (`0.2g -> 1.0g`):** Gravity gradually engages onto a high-friction floor. Watch the live telemetry readout as the agent feels surface contact, experiences ground-reaction force reversal, and calibrates inverse traction purely through prediction error.

---

## Quick Start

```bash
git clone https://github.com/lightbox-learning/live-viewer.git
cd live-viewer
pip install -r requirements.txt
python light_box_live_viewer.py
```

### Optional CLI Flags
```bash
python light_box_live_viewer.py --steps 3000 --seed 7 --interval 15
```

---

## Related Repository
* **Foundational Paper & 5-Seed Benchmark:** [`lightbox-learning/core`](https://github.com/lightbox-learning/core)

## Headless experiments

Run the optional four-condition experiment and save a CSV:

    python four_condition_runner.py --output nova-factorial.csv

The default run uses 11 seeds, 10,000 steps, and a learning rate of 0.08.
For a short run, use:

    python four_condition_runner.py --seeds 42 --steps 250

The runner compares full and delayed sensory access at fixed and ramped
gravity. Each seed shares initial weights and uniformly sampled actions
across four new learners. Fixed schedules replace error-triggered
graduation for this experiment. Delayed sensors reveal light and offset
at step 34. Ramped gravity rises from 0 to 1g over steps 238 through 242.
The CSV reports frozen blind-angle, stationary 1g, and moving 1g prediction
errors at each available checkpoint. See [issue #1](https://github.com/lightbox-learning/live-viewer/issues/1)
for the protocol and released comparison.

Run the deterministic check with:

    python replay_check.py

The check runs the seed-42 viewer learning loop twice and compares four
reference checkpoints and all six transitions. Both scripts reuse the
viewer's environment and learner and use its existing dependencies.
