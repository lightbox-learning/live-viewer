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

## Experiments
* **Curiosity and model growth study:** [`experiments/curiosity-growth`](experiments/curiosity-growth/README.md) contains a reproducible, exploratory comparison of forward-model capacity, curiosity rewards, and staged training.
