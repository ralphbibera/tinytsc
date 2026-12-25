---
license: mit
tags:
  - traffic-signal-control
  - reinforcement-learning
  - evolutionary-strategies
  - cma-es
  - cityflow
  - sumo
  - zero-shot
  - edge-ai
  - formal-verification
  - tla-plus
library_name: tinytsc
---

# TinyTSC-Kinematic (44 Learned Scalars, Zero-Shot Traffic Signal Control)

**TinyTSC-Kinematic** is a **44-learned-parameter** (`22` floats per protocol + `1` fixed structural constant `age_cap = 3.0` on Fast = `45` stored floats / `180 bytes` as `float32`), decentralized, communication-free traffic signal controller wrapped in a **TLA+ model-checked `SignalFSM`**.

Trained solely on procedural synthetic grids (`tinytsc/synth.py`) with box-normalized CMA-ES, it achieves **#1 mean Average Travel Time (ATT)** across all 4 evaluated multi-simulator suites (13 real-world scenarios across 5 cities, 3,600 s each) against 6 published baselines under identical `SignalFSM` timing while running in **~20 µs per decision** (`~50,000 decisions/sec` on CPU).

- **GitHub Repository**: [github.com/ralphbibera/tinytsc](https://github.com/ralphbibera/tinytsc)
- **DOI**: [10.5281/zenodo.25632372](https://doi.org/10.5281/zenodo.25632372)
- **Interactive Leaderboard**: [ralphbibera.github.io/tinytsc](https://ralphbibera.github.io/tinytsc/)
- **Full Technical Write-up**: [docs/WRITEUP.md](https://github.com/ralphbibera/tinytsc/blob/main/docs/WRITEUP.md)
- **License**: [MIT](https://github.com/ralphbibera/tinytsc/blob/main/LICENSE)

![TinyTSC-Kinematic Multi-Simulator Results](https://raw.githubusercontent.com/ralphbibera/tinytsc/main/docs/assets/tinytsc_results.png)

## Model Summary

- **Learned Parameters**: `44` scalar floats (`22` for Fast actuated protocol + `22` for Native 30 s protocol), plus `1` fixed v3 structural constant (`age_cap = 3.0`) stored in the Fast block (`45` serialized floats total).
- **Weight Size**: `1,203 bytes` JSON (`92 B` Fast + `88 B` Native = `180 B` as `float32`).
- **Inference Latency**: `20.1 µs` / intersection decision (8-phase × 6-lane, `KinematicScorer.select()` in Python/NumPy on Apple Silicon; excludes simulator state extraction).
- **Communication**: None (strictly local per-intersection lane detectors only).
- **Safety Timing**: Bounded `SignalFSM` timing invariants (min green, yellow clearance, decision cadence) exhaustively model-checked with TLC and `tla-py`.
- **Training Data**: Procedural synthetic 3×3–6×4 grids and 3-arm T-junctions (`tinytsc/synth.py`) only. No real-city data was used for training; one architectural/prior iteration (v3 monotonic distance bands, `age_cap = 3.0`, 50% 8-phase synthetic training worlds) was motivated by diagnosing Fast v2's failure mode on `REAL7`.

## Multi-Simulator Zero-Shot Benchmark Results (3,600 s)

### 1. CityFlow `REAL7` (7 Scenarios × 7 Published Controllers)

| Controller                              | Fast Mean ATT | Fast vs AdvMP-Sum |   Fast `p95` | Native Mean ATT | Native vs AdvMP-Sum | Native `p95` |
| --------------------------------------- | ------------: | ----------------: | -----------: | --------------: | ------------------: | -----------: |
| **TinyTSC-Kinematic**                   |   **547.7 s** |  **-0.77% (5/7)** | **1213.6 s** |     **603.2 s** |    **-0.97% (7/7)** | **1324.4 s** |
| **Advanced-MP (Lane-Mean)** (ICML 2022) |       549.5 s |          `-0.04%` |     1220.5 s |         608.1 s |            `-0.28%` |     1337.8 s |
| **Advanced-MP (Sum)** (ICML 2022)       |       549.9 s |           `0.00%` |     1221.8 s |         610.3 s |             `0.00%` |     1339.1 s |
| **MaxPressure** (TRC 2013)              |       590.8 s |          `+5.90%` |     1289.3 s |         626.7 s |            `+1.88%` |     1367.0 s |
| **Efficient-MP** (2021)                 |       591.2 s |          `+5.94%` |     1290.6 s |         625.9 s |            `+1.80%` |     1368.1 s |
| **SOTL** (2007)                         |       752.0 s |         `+34.56%` |     1615.7 s |         693.1 s |            `+9.51%` |     1460.5 s |
| **FixedTime-30s**                       |       802.4 s |         `+57.87%` |     1862.6 s |         793.7 s |           `+37.21%` |     1840.5 s |

_TinyTSC sweeps **7/7** vs both AdvMP-Sum (`-0.97%`) and AdvMP-Mean (`-0.69%`) in Native, and wins **5/7** vs both (`-0.77%` / `-0.74%`) in Fast. Switch count ratio vs AdvMP-Sum: Fast `1.17×` mean; Native `1.34×` mean (`T_green = 32.3 s`)._

### 2. Eclipse SUMO / `RESCO` Germany (6 Scenarios, Zero-Shot Cross-Simulator)

| Controller                  | Fast Mean ATT | Fast vs AdvMP-Sum (Wins) |  Fast `p95` | Native Mean ATT | Native vs AdvMP-Sum (Wins) | Native `p95` |
| --------------------------- | ------------: | -----------------------: | ----------: | --------------: | -------------------------: | -----------: |
| **TinyTSC-Kinematic**       |   **101.7 s** |        **-19.73% (4/6)** | **228.4 s** |     **175.0 s** |           **-7.05% (2/6)** |      861.1 s |
| **Efficient-MP**            |       146.0 s |          `+11.31%` (3/6) |     395.4 s |         318.9 s |           `+114.62%` (2/6) |     1469.8 s |
| **FixedTime-30s**           |       156.8 s |          `+36.37%` (2/6) |     336.1 s |         194.3 s |             `+9.28%` (2/6) |  **842.8 s** |
| **MaxPressure**             |       194.6 s |          `+18.48%` (2/6) |     677.4 s |         250.7 s |             `+6.65%` (2/6) |     1325.4 s |
| **Advanced-MP (Sum)**       |       199.0 s |                  `0.00%` |     695.5 s |         228.0 s |                    `0.00%` |     1128.7 s |
| **Advanced-MP (Lane-Mean)** |       516.2 s |         `+299.29%` (1/6) |    1941.6 s |         524.7 s |           `+197.29%` (1/6) |     2249.1 s |

_Pure lane-mean AdvMP collapses on asymmetric German SUMO junctions (`516.2 s` Fast / `524.7 s` Native), while TinyTSC beats AdvMP-Mean **5/6** in Fast and **6/6** in Native and stays #1 overall across all 4 suites._

### 3. Incremental Deployment (`HZ-1`, `JN-1`, `NY-196 2×`, 120/120 Balanced No-Replacement Jobs)

- **1 single intersection** in a Fixed-30s city (`n=6`, 2/city): **`-2.53%` city ATT**, **`-81.3%` local queue**, `+2.6%` neighbor queue (Fast); **`-2.79%` city ATT**, **`-72.0%` local queue**, **`-3.5%` neighbor queue** (Native).
- **1 single intersection** in an AdvMP-Sum city (`n=6`): city-neutral (`+0.08%` Fast, `-13.7%` neighbor queue; `+0.01%` Native).
- **25% (`n=9`) / 50% (`n=9`) / 100% (`n=3`) rollout** vs Fixed-30s: **`-7.40% / -13.79% / -40.14%`** city ATT (Fast); **`-4.67% / -13.40% / -32.37%`** (Native).

## Quick Usage

```bash
pip install "git+https://github.com/ralphbibera/tinytsc.git"
```

```python
import cityflow
from tinytsc import CityFlowTinyTSC

# config.json must set "rlTrafficLight": true
eng = cityflow.Engine("config.json", thread_num=1)
ctrl = CityFlowTinyTSC.from_roadnet("roadnet_4_4.json", protocol="fast")  # or "native"
for step in range(3600):
    ctrl.step(eng, step)   # verified SignalFSM + 22-scalar local scorer (~20 us)
    eng.next_step()
```

For Eclipse SUMO / TraCI (`SumoTinyTSC`) or simulator-agnostic environments (`load_champion`):

```python
from tinytsc import SumoTinyTSC, load_champion

scorer = load_champion("fast")  # pass a tinytsc.types.KinematicObs dict to scorer.select(...)
```

## Safety & Non-Certification Notice

- **Not certified for roadway deployment**: TinyTSC is MIT-licensed research software provided as-is without warranty for simulation and academic benchmarking. It is **not** certified for physical traffic cabinets or public roadways (NEMA TS-2 / NTCIP / MUTCD). Formal verification covers only the bounded single-intersection timing model in [`specs/signal_fsm.tla.ts`](https://github.com/ralphbibera/tinytsc/blob/main/specs/signal_fsm.tla.ts) (min-green, yellow clearance, decision cadence) and does **not** model all-red clearance, hardware conflict monitors (MMU/CMU), pedestrian phases, emergency/rail preemption, or fail-safe flash fallback.
- **Provenance**: Trained exclusively on procedural synthetic scenarios generated by [`tinytsc/synth.py`](https://github.com/ralphbibera/tinytsc/blob/main/tinytsc/synth.py). Third-party evaluation datasets ([`usail-hkust/LLMTSCS`](https://github.com/usail-hkust/LLMTSCS), [`Pi-Star-Lab/RESCO`](https://github.com/Pi-Star-Lab/RESCO)) are neither trained on nor redistributed.
- **Limitations**: Evaluated with noiseless local lane/band detectors in simulation; real-world deployment requires sensor-noise calibration, hardware-in-the-loop validation, and traffic-engineering certification.

## Citation

```bibtex
@software{bibera2026tinytsc,
  author  = {Bibera, Ralph},
  title   = {TinyTSC: 44-Parameter Formally Verified Zero-Shot Traffic Signal Control},
  version = {0.1.0},
  year    = {2026},
  doi     = {10.5281/zenodo.25632372},
  url     = {https://github.com/ralphbibera/tinytsc},
  license = {MIT}
}
```
