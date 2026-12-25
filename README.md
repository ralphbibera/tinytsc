# TinyTSC

[![CI](https://github.com/ralphbibera/tinytsc/actions/workflows/ci.yml/badge.svg)](https://github.com/ralphbibera/tinytsc/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25632372.svg)](https://doi.org/10.5281/zenodo.25632372)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Leaderboard](https://img.shields.io/badge/Leaderboard-13%20Scenarios%20%C3%97%202%20Sims-38bdf8)](https://ralphbibera.github.io/tinytsc/)

**44 learned floating-point parameters (22 per protocol; +1 fixed `age_cap = 3.0` constant on Fast = 180 B float32), 20 µs per decision on CPU, zero inter-intersection communication, and a TLA+ model-checked `SignalFSM`** — trained solely on procedural synthetic grids (`tinytsc/synth.py`), achieving **#1 mean travel time across all 4 simulator × protocol suites** under identical `SignalFSM` timing (100% reproducible on `HEAD`):

- **CityFlow `REAL7` (7 scenarios across Hangzhou, Jinan, Manhattan, 3,600 s)**: **#1 mean ATT** against all 6 published baselines — sweeping **7/7** vs both sum-normalized and ICML-2022 lane-mean Advanced-MP in Native (`-0.97%` / `-0.69%`), and winning **5/7** vs both in Fast (`-0.77%` / `-0.74%`, sweeping Hangzhou & Jinan 5/5), while cutting Fixed-30s travel time by **27–36%**.
- **Eclipse SUMO / `RESCO` Germany (6 scenarios across Cologne & Ingolstadt, zero-shot cross-simulator, 3,600 s)**: **#1 overall** in Fast (`101.7 s` mean ATT vs AdvMP-Sum `199.0 s`, AdvMP-Mean `516.2 s`, Efficient-MP `146.0 s`, Fixed-30s `156.8 s`; 4/6 vs AdvMP-Sum & 5/6 vs AdvMP-Mean) and **#1 mean ATT** in Native (`175.0 s` vs Fixed-30s `194.3 s`, AdvMP-Sum `228.0 s`, AdvMP-Mean `524.7 s`; 6/6 vs AdvMP-Mean, 2/6 vs AdvMP-Sum).

![TinyTSC-Kinematic Results](docs/assets/tinytsc_results.png)

- **Interactive Benchmark Leaderboard**: [ralphbibera.github.io/tinytsc](https://ralphbibera.github.io/tinytsc/) ([`docs/index.html`](docs/index.html), backed by [`docs/data/leaderboard.json`](docs/data/leaderboard.json))
- **Full technical write-up**: [`docs/WRITEUP.md`](docs/WRITEUP.md)
- **Hugging Face model card**: [`MODEL_CARD.md`](MODEL_CARD.md)
- **Bundled champion weights (1,203 B JSON)**: [`tinytsc/weights/champion.json`](tinytsc/weights/champion.json)

---

## Use in Your Own Benchmark (5 Lines)

Core runtime and evaluation require **only `numpy`** (no PyTorch, no GPU, weights bundled in the package):

```bash
pip install "git+https://github.com/ralphbibera/tinytsc.git"
```

### 1. Drop into any CityFlow loop (all intersections or a partial subset)

```python
import cityflow
from tinytsc import CityFlowTinyTSC

# config.json must set "rlTrafficLight": true
eng = cityflow.Engine("config.json", thread_num=1)
ctrl = CityFlowTinyTSC.from_roadnet("roadnet_4_4.json", protocol="fast")  # or "native"
# Optional: pass intersection_ids=["intersection_1_1"] for partial-deployment benchmarks

for step in range(3600):
    ctrl.step(eng, step)   # verified SignalFSM + 22-scalar local scorer (~20 us/decision)
    eng.next_step()
```

### 2. Drop into any Eclipse SUMO / TraCI / RESCO loop

```python
import traci
from tinytsc import SumoTinyTSC

traci.start(["sumo", "-c", "city.sumocfg", "--step-length", "1.0"])
ctrl = SumoTinyTSC(protocol="fast")  # or "native"; optional tls_ids=[...]
ctrl.attach(traci)
for step in range(3600):
    ctrl.step(traci, step)
    traci.simulationStep()
traci.close()
```

### 3. One-command CityFlow benchmark CLI

```bash
tinytsc-eval --roadnet path/to/roadnet.json --flow path/to/flow.json \
  --protocol fast --seconds 3600
```

### 4. Simulator-agnostic scorer (LibSignal or custom environments)

```python
from tinytsc import load_champion

scorer = load_champion("fast")   # or load_champion("native")
phase_idx = scorer.select(local_kin_obs)  # see tinytsc.types.KinematicObs for exact schema
```

---

## Multi-Simulator Benchmark Summary (3,600 s Full 1-Hour Episodes)

All controllers below run under **identical `SignalFSM` timing** (5 s yellow clearance; **Fast**: 10 s min green / 2 s interval / all native phases; **Native**: 30 s min green / 30 s interval / first 4 phases) and strictly local detectors with consistent keep-ties-on-current-phase tie-breaking across both simulators. Weights were trained exclusively on procedural synthetic grids (`tinytsc/synth.py`); one architectural/prior iteration (v3 monotonic bands, `age_cap = 3.0`, 50% 8-phase synthetic worlds) was motivated by diagnosing Fast v2's error mode on `REAL7`, with zero direct training on any real city.

### CityFlow `REAL7` — 7 Published Controllers × 7 Scenarios (Hangzhou, Jinan, Manhattan 196)

| Controller                  | Reference                                           | Fast Mean ATT | Fast vs AdvMP-Sum |   Fast `p95` | Native Mean ATT | Native vs AdvMP-Sum | Native `p95` |
| --------------------------- | --------------------------------------------------- | ------------: | ----------------: | -----------: | --------------: | ------------------: | -----------: |
| **TinyTSC-Kinematic**       | Ours (22p, `20.1 µs`)                               |   **547.7 s** |  **-0.77% (5/7)** | **1213.6 s** |     **603.2 s** |    **-0.97% (7/7)** | **1324.4 s** |
| **Advanced-MP (Lane-Mean)** | Zhang et al., ICML 2022 (`arXiv:2112.10107`)        |       549.5 s |          `-0.04%` |     1220.5 s |         608.1 s |            `-0.28%` |     1337.8 s |
| **Advanced-MP (Sum)**       | Zhang et al., ICML 2022 (sum variant)               |       549.9 s |           `0.00%` |     1221.8 s |         610.3 s |             `0.00%` |     1339.1 s |
| **MaxPressure**             | Varaiya, TRC 2013 (`doi:10.1016/j.trc.2013.08.014`) |       590.8 s |          `+5.90%` |     1289.3 s |         626.7 s |            `+1.88%` |     1367.0 s |
| **Efficient-MP**            | Wu et al., 2021 (`arXiv:2112.02336`)                |       591.2 s |          `+5.94%` |     1290.6 s |         625.9 s |            `+1.80%` |     1368.1 s |
| **SOTL**                    | Cools et al., 2007 (`arXiv:nlin/0610040`)           |       752.0 s |         `+34.56%` |     1615.7 s |         693.1 s |            `+9.51%` |     1460.5 s |
| **FixedTime-30s**           | Municipal 30 s cycle (8ph Fast / 4ph Native)        |       802.4 s |         `+57.87%` |     1862.6 s |         793.7 s |           `+37.21%` |     1840.5 s |

_TinyTSC vs ICML-2022 Lane-Mean Advanced-MP: **5/7 wins** (`-0.74%` mean) in Fast (sweeps HZ/JN 5/5; trails NY-196 by `0.23–0.47%`) and **7/7 wins** (`-0.69%` mean) in Native. Switching rates vs AdvMP-Sum: Fast mean `1.17×` (`T_green = 14.8 s`); Native mean `1.34×` (`T_green = 32.3 s`)._

### Eclipse SUMO / `RESCO` Germany — Zero-Shot Cross-Simulator Transfer (6 Scenarios)

| Controller                  | Fast Mean ATT | Fast vs AdvMP-Sum (Wins) |  Fast `p95` | Native Mean ATT | Native vs AdvMP-Sum (Wins) | Native `p95` |
| --------------------------- | ------------: | -----------------------: | ----------: | --------------: | -------------------------: | -----------: |
| **TinyTSC-Kinematic**       |   **101.7 s** |        **-19.73% (4/6)** | **228.4 s** |     **175.0 s** |           **-7.05% (2/6)** |      861.1 s |
| **Efficient-MP**            |       146.0 s |          `+11.31%` (3/6) |     395.4 s |         318.9 s |           `+114.62%` (2/6) |     1469.8 s |
| **FixedTime-30s**           |       156.8 s |          `+36.37%` (2/6) |     336.1 s |         194.3 s |             `+9.28%` (2/6) |  **842.8 s** |
| **MaxPressure**             |       194.6 s |          `+18.48%` (2/6) |     677.4 s |         250.7 s |             `+6.65%` (2/6) |     1325.4 s |
| **Advanced-MP (Sum)**       |       199.0 s |                  `0.00%` |     695.5 s |         228.0 s |                    `0.00%` |     1128.7 s |
| **Advanced-MP (Lane-Mean)** |       516.2 s |         `+299.29%` (1/6) |    1941.6 s |         524.7 s |           `+197.29%` (1/6) |     2249.1 s |

_Why the learned fractional lane exponent matters: pure lane-mean AdvMP (`α = 0`) is strong on CityFlow Manhattan (`1032.0 s`), but collapses 5× on asymmetric German SUMO junctions (`516.2 s` Fast / `524.7 s` Native). Pure sum AdvMP (`α = 1`) avoids that collapse but still gridlocks Cologne-8 (`547.6 s`) and Ingolstadt-21 (`400.3 s`). TinyTSC's learned `α_lane = 0.96 (Fast) / 0.87 (Native)` + saturation + backpressure wins all 4 suites overall (in SUMO Native it wins Cologne-8 and Ingolstadt-1 vs AdvMP-Sum and 6/6 vs AdvMP-Mean, while trailing AdvMP-Sum on 4 individual German maps)._

### Incremental Partial Deployment (`HZ-1`, `JN-1`, `NY-196 2×`, 120/120 Balanced No-Replacement Jobs)

- **1 single node** in a Fixed-30s city (`n=6`, 2 unique interior nodes/city): **`-2.53%` city ATT**, **`-81.3%` local queue**, `+2.6%` neighbor queue (Fast); **`-2.79%` city ATT**, **`-72.0%` local queue**, **`-3.5%` neighbor queue** (Native).
- **1 single node** in an AdvMP-Sum city (`n=6`): city-neutral (`+0.08%` Fast, `-13.7%` neighbor queue; `+0.01%` Native).
- **25% (`n=9`) / 50% (`n=9`) / 100% (`n=3`) rollout** vs Fixed-30s: **`-7.40% / -13.79% / -40.14%`** city ATT (Fast); **`-4.67% / -13.40% / -32.37%`** (Native).

---

## Development & Verification

```bash
npm install
npm run check                        # oxfmt + oxlint --type-aware + tsc
npx tla specs/signal_fsm.tla.ts      # TLC exhaustive check: 100 states, 0 violations
pip install -e ".[dev]"              # pure-NumPy dev install (no PyTorch required)
ruff format --check tinytsc tests examples && ruff check tinytsc tests examples
pytest -q                            # core NumPy tests pass; add .[rl] for all 73 tests
```

## Safety & Non-Certification Notice

> **Safety & Non-Certification Notice (Not Certified for Roadway Deployment):** TinyTSC is MIT-licensed research software (`LICENSE`) provided as-is without warranty for simulation and academic benchmarking. It is **not** certified for physical traffic-signal cabinets, NEMA TS-2 / NTCIP / MUTCD compliance, or roadway operation. "Formally verified `SignalFSM`" refers strictly to exhaustive model-checking of the bounded single-intersection timing model in `specs/signal_fsm.tla.ts` (min-green, yellow clearance, decision cadence) and does **not** model or enforce all-red clearance intervals, hardware conflict monitors (MMU/CMU), pedestrian walk/clearance phases, emergency/rail preemption, or fail-safe flash fallback.

- **Weights provenance:** The bundled champion (`tinytsc/weights/champion.json`) was trained solely on TinyTSC's own procedural synthetic generator (`tinytsc/synth.py`). No third-party datasets were used for training.
- **External benchmark datasets (not redistributed in this repo):**
  - CityFlow `REAL7` maps (Hangzhou, Jinan, New York 196): obtain directly from [`usail-hkust/LLMTSCS`](https://github.com/usail-hkust/LLMTSCS) (Lai et al., KDD 2025, `arXiv:2312.16044`; no upstream license file — obtain directly from upstream) and set `TINYTSC_DATA_ROOT`.
  - SUMO `RESCO` German city maps (Cologne, Ingolstadt): obtain directly from [`Pi-Star-Lab/RESCO`](https://github.com/Pi-Star-Lab/RESCO) (Ault & Sharon, NeurIPS 2021; licensed GPL-3.0 / Cologne maps CC BY-NC-SA upstream).
  - Simulators: [CityFlow](https://github.com/cityflow-project/CityFlow) (Apache-2.0; Zhang et al., WWW 2019, `arXiv:1905.05217`) and [Eclipse SUMO](https://eclipse.dev/sumo/) (EPL-2.0).

## Layout

```
tinytsc/
├── .github/workflows/ci.yml         # CI: ruff format/lint, strict mypy, pytest, npm check, tla-py
├── specs/signal_fsm.tla.ts          # Exhaustively checked TLA-ts state machine
├── src/signal_fsm.ts                # Strict TypeScript SignalFSM
├── tinytsc/api.py                   # Drop-in CityFlowTinyTSC + load_champion() API
├── tinytsc/sumo_adapter.py          # Drop-in SumoTinyTSC + TraCI SUMO/RESCO adapter
├── tinytsc/baselines.py             # Literature baselines (MaxPressure, SOTL, Efficient-MP, AdvMP-Mean)
├── tinytsc/cli.py                   # tinytsc-eval one-command benchmark CLI
├── tinytsc/kinematic.py             # 22-scalar saturation-capped kinematic scorer
├── tinytsc/weights/champion.json    # Bundled 44-learned-scalar champion (1,203 B)
├── tinytsc/fsm.py                   # 1:1 Python port of verified SignalFSM
├── tinytsc/job_runner.py            # Torch-free CityFlow job runner & scenario helpers
├── tinytsc/kinematic_cma.py         # Box-normalized CRN sep-CMA-ES trainer (NumPy-only)
├── examples/                        # Runnable quickstart scripts (CityFlow & SUMO)
├── docs/index.html                  # Interactive multi-simulator benchmark leaderboard
├── docs/WRITEUP.md                  # Full technical report, equations & lessons
├── CITATION.cff                     # Machine-readable citation metadata
└── MODEL_CARD.md                    # Hugging Face Model Card
```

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
