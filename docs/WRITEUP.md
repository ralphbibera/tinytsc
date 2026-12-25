# TinyTSC: A 44-Parameter, Formally Verified, Zero-Shot Traffic Signal Controller Across CityFlow and SUMO

**TL;DR:** We set out to train a `< 5,000`-parameter neural traffic-signal controller. After fixing evaluation/physics bugs and a 4-phase → 8-phase sim-to-real mismatch, we found that a **22-learned-scalar kinematic formula per protocol (44 learned floats total, plus 1 fixed structural constant `age_cap = 3.0` on Fast = 180 bytes float32; ~20 µs per decision)** with **zero inter-intersection communication** and a **TLA+ model-checked `SignalFSM`** achieves **#1 mean travel time across all four evaluated simulator × protocol suites** under identical timing (100% reproducible on `HEAD`):

- **CityFlow `REAL7` (7 scenarios across Hangzhou, Jinan, Manhattan, 3,600 s)**: **#1 mean ATT** against all 6 published baselines — sweeping **7/7** vs both sum-normalized and ICML-2022 lane-mean Advanced-MP in Native (`-0.97%` / `-0.69%`), and winning **5/7** vs both in Fast (`-0.77%` / `-0.74%`, sweeping Hangzhou & Jinan 5/5), while cutting Fixed-30s travel time by **27–36%**.
- **Eclipse SUMO / `RESCO` Germany (6 scenarios across Cologne & Ingolstadt, zero-shot cross-simulator, 3,600 s)**: **#1 overall** in Fast (`101.7 s` mean ATT vs AdvMP-Sum `199.0 s`, AdvMP-Mean `516.2 s`, Efficient-MP `146.0 s`, Fixed-30s `156.8 s`) and **#1 mean ATT** in Native (`175.0 s` vs Fixed-30s `194.3 s`, AdvMP-Sum `228.0 s`, AdvMP-Mean `524.7 s`).
- **Incremental rollout (`HZ-1`, `JN-1`, `NY-196 2×`, 120/120 balanced no-replacement jobs)**: upgrading **1 single intersection** in a Fixed-30s city cuts its local queue by **`-81.3%`** (Fast) / **`-72.0%`** (Native) and citywide ATT by **`-2.53%`** / **`-2.79%`** (`+2.6%` Fast / `-3.5%` Native neighbor queue).

Interactive multi-simulator dashboard: [ralphbibera.github.io/tinytsc](https://ralphbibera.github.io/tinytsc/) ([`docs/index.html`](index.html), backed by [`docs/data/leaderboard.json`](data/leaderboard.json)) · DOI: [10.5281/zenodo.25632372](https://doi.org/10.5281/zenodo.25632372).

---

## 1. Why This Matters

Modern deep RL traffic signal control (TSC) papers typically train 50K–500K-parameter graph neural networks **per city**, require inter-intersection communication or centralized coordination, and rarely enforce formally verified green/yellow safety timing. Cities cannot deploy that:

1. **No city-specific retraining**: A controller should transfer zero-shot to unseen road geometries (3-arm T-junctions, 4-arm grids, 4-phase or 8-phase NEMA controllers, short Manhattan blocks or long European/Asian arterials) and even across different traffic simulators.
2. **No intersection-to-intersection comms**: Real cabinets fail independently; each intersection must run solely on its own local detector/camera state.
3. **Incremental rollout**: Upgrading **one single intersection** should help immediately, and upgrading **25–50%** of intersections should produce smooth citywide travel-time reductions.
4. **Hard timing invariants**: Yellow clearance must never eat into minimum green time, and every phase transition must satisfy formally verified state-machine rules.

**TinyTSC-Kinematic** satisfies all four at **180 bytes float32** (`1,203 bytes` JSON across both protocols) and **~20.1 µs per `KinematicScorer.select()` call** (`~50,000 decisions/sec` in single-threaded Python/NumPy on Apple Silicon; excludes simulator state extraction).

---

## 2. Architecture: Model-Checked SignalFSM + 22-Scalar Kinematic Scorer

### Formally Verified Timing (`SignalFSM`)

Every intersection is wrapped in [`tinytsc/fsm.py`](../tinytsc/fsm.py) (1:1 port of [`src/signal_fsm.ts`](../src/signal_fsm.ts) and [`specs/signal_fsm.tla.ts`](../specs/signal_fsm.tla.ts), exhaustively model-checked with TLC and `tla-py` with 0 invariant violations). Two timing protocols are evaluated under strict timing parity with all baselines:

- **Fast** (actuated): `min_green = 10 s`, `decision_interval = 2 s`, `yellow = 5 s`, all native green phases (4 or 8).
- **Native** (fixed-cadence): `min_green = 30 s`, `decision_interval = 30 s`, `yellow = 5 s`, first 4 green phases.

*(Note: FixedTime-30s travel time differs slightly between Fast and Native on 8-phase cities because Fast cycles all 8 native phases whereas Native truncates to the first 4 phases.)*

### 22-Learned-Scalar Local Kinematic Scorer (`KinematicScorer`)

At each decision tick, each intersection reads **only its own** local lane observations (`tinytsc.types.KinematicObs`): waiting queue $q_l$ (speed $< 0.1\text{ m/s}$), 4 moving-vehicle distance bands $n_{l,0..3}$ (`0–45 / 45–100 / 100–167 / 167–330 m`, speed $\ge 0.1\text{ m/s}$), normalized mean lane speed $v_l / v_{\max} \in [0, 1]$, clipped queue delta $\Delta q_l \in [-10, 10]$, downstream queue/occupancy/speed, and phase age:

1. **Phase demand** (separate distance-band weights $w^{\text{hold}}_{0..3}$ for holding the current phase $c$ vs. $w^{\text{sw}}_{0..3}$ for switching to $p \neq c$, plus queue-growth anticipation $w_{\text{dq}}$):
   $$d_l = q_l + \sum_{k=0}^{3} w^{(p)}_k \, n_{l,k} + \mathbf{1}[p \neq c]\, w_{\text{dq}} \max(0, \Delta q_l)$$
2. **Per-lane concave saturation cap** (favors multi-lane throughput balance over one overloaded lane):
   $$\phi(d_l) = (1 - \eta)\, c_{\text{sat}} \tanh\!\left(\frac{d_l}{c_{\text{sat}}}\right) + \eta \, d_l$$
3. **Downstream backpressure** (with occupancy $\text{occ}_m = n_m^{\text{out}} / \max(1, C_m)$ and fixed threshold $0.72$):
   $$b_m = w_{\text{out}}\, q_m^{\text{out}} + w_{\text{out\_tot}}\, n_m^{\text{out}} + w_{\text{slow}}\, C_m \,\text{occ}_m (1 - v_m/v_{\max}) + w_{\text{occ}}\, C_m \max(0, \text{occ}_m - 0.72)^2$$
4. **Dimensionally balanced lane-count scaling & anti-starvation**: Let raw phase demand $\text{dem}_p = \sum_{l \in \text{in}_p} d_l$.
   $$S(p) = \frac{\sum_{l \in \text{in}_p} \phi(d_l) - \frac{|\text{in}_p|}{\max(1,|\text{out}_p|)} \sum_{m \in \text{out}_p} b_m}{|\text{in}_p|^{1 - \alpha_{\text{lane}}}} + w_{\text{age}}\, A(p)\,\mathbf{1}[p \neq c]$$
   where:
   - **Fast (v3, `age_cap = 3.0`)**: $A(p) = \min(\text{age}_p / 30,\; 3.0)\cdot\mathbf{1}[\text{dem}_p > 0.5]$ (bounded anti-starvation for 8-phase intersections).
   - **Native (v2, `age_cap = 0.0`)**: $A(p) = (\text{age}_p / 30)\cdot\mathbf{1}[\text{dem}_p > 0.0]$ (unbounded linear age term).
   Dividing both incoming and outgoing pressure by $|\text{in}_p|^{1 - \alpha_{\text{lane}}}$ preserves exact zero-pressure equilibrium while interpolating between sum-pressure ($\alpha_{\text{lane}} = 1$) and mean-pressure ($\alpha_{\text{lane}} = 0$).
5. **Explicit switch gate**: Let $p^* = \arg\max_{p \neq c} S(p)$. Switch iff $S(p^*) > S(c) + H_{\text{hold}}$, where:
   $$H_{\text{hold}} = w_{\text{stay}} + w_{\text{imm}}\, u_{\text{imm}}(c) + w_{\text{disch}}\, u_{\text{disch}}(c) - w_{\text{gap}}\,\mathbf{1}[u_{\text{imm}}(c) < 0.5] - w_{\text{green\_decay}} \frac{\max(0, g_{\text{elapsed}} - g_{\min})}{30}$$
   with $u_{\text{imm}}(c) = \sum_{l \in \text{in}_c} \min(q_l + n_{l,0}, 4)$ and $u_{\text{disch}}(c) = \sum_{l \in \text{in}_c} \min(q_l + n_{l,0}, 4)\,(v_l / v_{\max})$.

At identity weights (`KINEMATIC_ADVMP_V2`), the scorer reproduces sum-normalized AdvMP to `< 1e-6` (unit-tested).

---

## 3. Training: Procedural Synthetic Worlds Only

All weight optimization ran solely on **procedural synthetic roadnets and surge flows** (`tinytsc/synth.py`: 3×3 to 6×4 grids and 3-arm T-junctions, 200–850 m curriculum blocks, light through gridlock-stress demand, symmetric and asymmetric lane counts, and 50% 4-phase / 50% 8-phase NEMA schedules for Fast v3).

We optimized the 22 scalars per protocol using **box-normalized `[0, 1]^22` diagonal CMA-ES (`SepCMA`)** with Common Random Numbers (CRN) against matched-timing AdvMP on 14 healthy synthetic training worlds (600 s), validated on 10 stratified synthetic dev worlds (1200 s) and 11 locked synthetic test worlds (1200 s), using a robust geometric-mean objective with a per-world regression guard, citywide spawn-waiting (`spw`) guard, physical switching-rate cap, and hard rejection (`1e6`) for any incomplete rollout.

**Evaluation-protocol transparency:** Neither `REAL7` nor `RESCO` was ever used for CMA-ES weight training or checkpoint selection. However, evaluating our initial Fast v2 candidate on `REAL7` exposed the 4-phase → 8-phase transfer failure described in Section 6, which motivated adding 8-phase synthetic worlds and physical v3 constraints (monotonic distance bands, `age_cap = 3.0`, `w_out >= 0.80`) before retraining Fast v3 purely on synthetic grids. The 6 Eclipse SUMO / RESCO German networks were never inspected during any design iteration (true cross-simulator zero-shot test).

---

## 4. Multi-Simulator Zero-Shot Benchmarks (3,600 s Full 1-Hour Episodes)

### 4A. CityFlow `REAL7` — 7 Published Controllers × 7 Scenarios

All 7 controllers evaluated on `HEAD` code (`docs/data/cityflow_leaderboard.json` + `docs/data/cf_extra.json`) with consistent keep-ties-on-`cur` tie-breaking across Hangzhou (`4×4`, 2 profiles), Jinan (`3×4`, 3 profiles), and Manhattan (`28×7`, 196 intersections, 2× and 3× demand):

#### Fast Protocol (`min_green = 10 s`, `interval = 2 s`, `yellow = 5 s`, all native phases)

| City | Fixed-30s | SOTL | MaxPressure | Efficient-MP | AdvMP (Sum) | AdvMP (Mean) | **TinyTSC Fast** | **vs Sum** | **vs Mean** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **HZ-1** (16n) | 590.3 | 598.1 | 325.1 | 325.2 | 309.1 | 309.1 | **308.1** | **-0.33%** | **-0.33%** |
| **HZ-2** (16n) | 570.1 | 529.0 | 415.2 | 414.0 | 394.0 | 393.9 | **380.5** | **-3.41%** | **-3.40%** |
| **JN-1** (12n) | 516.7 | 323.0 | 306.8 | 307.2 | 294.3 | 294.4 | **291.1** | **-1.08%** | **-1.11%** |
| **JN-2** (12n) | 434.6 | 310.4 | 285.2 | 284.7 | 275.3 | 276.0 | **274.6** | **-0.24%** | **-0.49%** |
| **JN-3** (12n) | 462.2 | 302.1 | 281.9 | 282.8 | 271.7 | 270.9 | **269.4** | **-0.81%** | **-0.53%** |
| **NY-196 2×** | 1459.3 | 1580.1 | 1146.3 | 1148.8 | 1033.4 | **1032.0** | 1036.8 | `+0.33%` | `+0.47%` |
| **NY-196 3×** | 1583.8 | 1621.1 | 1374.9 | 1375.6 | 1271.3 | **1270.3** | 1273.2 | `+0.15%` | `+0.23%` |
| **7-City Mean** | 802.4 s | 752.0 s | 590.8 s | 591.2 s | 549.9 s | 549.5 s | **547.7 s** | **-0.77% (5/7)** | **-0.74% (5/7)** |

#### Native Protocol (`min_green = 30 s`, `interval = 30 s`, `yellow = 5 s`, 4 phases)

| City | Fixed-30s | SOTL | MaxPressure | Efficient-MP | AdvMP (Sum) | AdvMP (Mean) | **TinyTSC Native** | **vs Sum** | **vs Mean** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **HZ-1** (16n) | 580.3 | 410.5 | 364.4 | 364.5 | 359.9 | 359.5 | **355.0** | **-1.37%** | **-1.26%** |
| **HZ-2** (16n) | 565.9 | 450.5 | 437.1 | 435.0 | 427.6 | 426.5 | **425.9** | **-0.41%** | **-0.14%** |
| **JN-1** (12n) | 507.0 | 340.0 | 334.3 | 332.1 | 328.2 | 328.6 | **326.8** | **-0.43%** | **-0.56%** |
| **JN-2** (12n) | 422.5 | 335.3 | 328.2 | 330.1 | 327.7 | 326.1 | **324.5** | **-0.96%** | **-0.48%** |
| **JN-3** (12n) | 447.1 | 324.2 | 318.2 | 319.4 | 317.5 | 317.0 | **315.3** | **-0.68%** | **-0.52%** |
| **NY-196 2×** | 1457.4 | 1426.0 | 1187.2 | 1186.7 | 1145.4 | 1131.8 | **1126.0** | **-1.70%** | **-0.52%** |
| **NY-196 3×** | 1575.6 | 1565.0 | 1417.7 | 1413.2 | 1365.6 | 1367.0 | **1348.9** | **-1.22%** | **-1.33%** |
| **7-City Mean** | 793.7 s | 693.1 s | 626.7 s | 625.9 s | 610.3 s | 608.1 s | **603.2 s** | **-0.97% (7/7)** | **-0.69% (7/7)** |

*(Switching rates vs AdvMP-Sum: Fast mean `1.17×` with `T_green = 14.8 s`; Native mean `1.34×` with `T_green = 32.3 s`, rising to `1.88×–2.03×` on Manhattan due to `w_stay = -2.0`.)*

---

### 4B. Cross-Simulator Transfer: Eclipse SUMO / `RESCO` Germany (6 Scenarios)

Same frozen weights running through `tinytsc/sumo_adapter.py` with identical `SignalFSM` (`docs/data/sumo_resco_leaderboard.json` + `docs/data/sumo_extra.json`):

#### SUMO Fast (`min_green = 10 s`, `interval = 2 s`, `yellow = 5 s`)

| German City | Fixed-30s | MaxPressure | Efficient-MP | AdvMP (Sum) | AdvMP (Mean) | **TinyTSC Fast** | **vs Sum** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cologne-1** (1n) | 116.8 | 52.0 | 88.0 | 47.9 | 76.6 | **47.1** | **-1.6%** |
| **Cologne-3** (3n) | 123.7 | 126.9 | 80.8 | **60.6** | 552.1 | 62.7 | `+3.5%` |
| **Cologne-8** (8n) | 174.6 | 563.4 | 275.6 | 547.6 | 767.8 | **115.9** | **-78.8%** |
| **Ingolstadt-1** (1n) | 57.6 | **40.0** | 48.3 | 54.3 | 50.8 | 51.6 | **-5.1%** |
| **Ingolstadt-7** (7n) | 121.0 | 126.2 | 121.7 | **83.2** | 712.7 | 84.5 | `+1.6%` |
| **Ingolstadt-21** (21n) | 347.0 | 259.3 | 261.6 | 400.3 | 937.4 | **248.7** | **-37.9%** |
| **6-City Mean** | 156.8 s | 194.6 s | 146.0 s | 199.0 s | 516.2 s | **101.7 s** | **-19.73% (4/6)** |

#### SUMO Native (`min_green = 30 s`, `interval = 30 s`, `yellow = 5 s`)

| German City | Fixed-30s | MaxPressure | Efficient-MP | AdvMP (Sum) | AdvMP (Mean) | **TinyTSC Native** | **vs Sum** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cologne-1** (1n) | 341.8 | 327.5 | 334.9 | **325.7** | 332.8 | 330.1 | `+1.4%` |
| **Cologne-3** (3n) | 123.7 | 66.4 | 474.2 | **65.9** | 218.9 | 78.0 | `+18.4%` |
| **Cologne-8** (8n) | 174.6 | 480.6 | 477.9 | 522.7 | 824.2 | **126.3** | **-75.8%** |
| **Ingolstadt-1** (1n) | 57.6 | **47.9** | 52.6 | 67.7 | 58.5 | 55.3 | **-18.4%** |
| **Ingolstadt-7** (7n) | 121.0 | 109.1 | 142.9 | **97.3** | 751.0 | 106.7 | `+9.7%` |
| **Ingolstadt-21** (21n) | 347.0 | 472.8 | 430.9 | **288.8** | 963.1 | 353.8 | `+22.5%` |
| **6-City Mean** | 194.3 s | 250.7 s | 318.9 s | 228.0 s | 524.7 s | **175.0 s** | **-7.05% (2/6)** |

**Why the learned fractional lane exponent matters across simulators:** Pure lane-mean Advanced-MP ($\alpha = 0$) is strong on CityFlow Manhattan (`1032.0 s`), but over-serves 1-lane turning phases at asymmetric German SUMO intersections and collapses 5× (`516.2 s` Fast / `524.7 s` Native). Pure sum-normalized Advanced-MP ($\alpha = 1$) avoids that extreme collapse yet still gridlocks Cologne-8 (`547.6 s`) and Ingolstadt-21 (`400.3 s`). TinyTSC's learned fractional exponent ($\alpha_{\text{lane}} = 0.96$ in Fast, $0.87$ in Native) + concave saturation + backpressure is the only controller that stays #1 overall across all four suites.

---

## 5. Incremental Real-World Deployment (`HZ-1`, `JN-1`, `NY-196 2×`, `3,600 s`)

Clean, balanced no-replacement evaluation (`docs/data/partial_real7_clean.json`, 120/120 unique completed jobs on `HEAD`: 2 unique interior nodes/city for single-node `n=6`, 3 random masks/city for 25%/50% `n=9`, and 100% `n=3`):

| Protocol & Rollout | vs **Fixed-30s** (City ATT / Queue) | vs **Fixed-30s** (Single-Node Local / Neighbor Q) | vs **AdvMP-Sum** (City ATT / Queue) | vs **AdvMP-Sum** (Single-Node Local / Neighbor Q) |
| --- | --- | --- | --- | --- |
| **Fast — Single node (`n=6`)** | **-2.53%** / **-5.48%** | **-81.3%** local / `+2.6%` neighbor | `+0.08%` / `+0.44%` | `+28.1%`\* local / **-13.7%** neighbor |
| **Fast — 25% subset (`n=9`)** | **-7.40%** / **-14.20%** | — | `+0.05%` / `+0.17%` | — |
| **Fast — 50% subset (`n=9`)** | **-13.79%** / **-26.53%** | — | `+0.30%` / **-0.91%** | — |
| **Fast — 100% all (`n=3`)** | **-40.14%** / **-73.83%** | — | **-0.36%** / **-4.30%** | — |
| **Native — Single node (`n=6`)** | **-2.79%** / **-6.30%** | **-72.0%** local / **-3.5%** neighbor | `+0.01%` / **-0.63%** | `+33.7%`\* local / `+9.4%` neighbor |
| **Native — 25% subset (`n=9`)** | **-4.67%** / **-8.20%** | — | **-0.07%** / **-0.69%** | — |
| **Native — 50% subset (`n=9`)** | **-13.40%** / **-22.09%** | — | **-0.46%** / **-2.19%** | — |
| **Native — 100% all (`n=3`)** | **-32.37%** / **-58.40%** | — | **-1.15%** / **-5.21%** | — |

*\*Single-node ratio caveat: On Manhattan (`ny2x`), lightly loaded interior nodes under AdvMP have near-zero baseline queues, amplifying relative ratios (e.g., Fast `ny2x|intersection_4_13` at `+300%` local / `-48%` neighbor with `0.00%` city ATT change; Native `ny2x|intersection_4_14` at `+160%` local / `+68.6%` neighbor with `-0.03%` city ATT change). Across Hangzhou and Jinan (4/4 targets vs Fixed-30s), single-node Fast cuts local queue `-60%` to `-96%` and neighbor queue `-1.2%` to `-3.1%`.*

---

## 6. Engineering Lessons That Made the Difference

Five specific catches mattered far more than model capacity:

1. **A NumPy broadcasting bug broke gap-out**: `np.minimum(q + b0, 4.0) * in_mask[cur]` broadcast `(L_in,)` across all `P` phases instead of indexing `q[cur] + b0[cur]`, silently disabling stop-bar gap-out whenever any competing phase had a queue.
2. **Asymmetric `max_green_seconds` broke matched timing**: Baseline `AdvMP` (`rl_ids=[]`) received `max_green_seconds=30`, turning it into a 1-second re-evaluating controller after 30 s while candidates (`max_green_seconds=None`) waited a full 30 s interval.
3. **400× per-tick CityFlow dict serialization**: `_lane_snapshot` was calling all four full-city CityFlow queries once per lane per intersection (~400× per tick on 5×5 grids). Fetching once per decision tick with a shared tick cache sped up rollouts ~20× and eliminated spurious timeouts.
4. **Silent watchdog drops & `spw` divide-by-zero**: Skipping timed-out worlds rewarded policies that gridlocked hard worlds, and per-world `spw / max(1, base_spw)` exploded when `base_spw == 0`. Adding retries + `1e6` incomplete-world rejection + citywide `sum(spw)` ratio stabilized CMA-ES completely.
5. **The 4-phase → 8-phase sim-to-real cliff**: Our first Fast v2 candidate crushed 4-phase synthetic grids but regressed `+2.7%` to `+15.3%` (`0/7`) on real Hangzhou/Jinan because real cities expose **8 NEMA phases** where unbounded `age / 30` exploded on unused split phases, and unconstrained distance bands inverted (`w_hold_2 > w_hold_0`). Adding **50% 8-phase synthetic worlds**, **monotonic distance decay (`w_0 ≥ w_1 ≥ w_2 ≥ w_3`)**, **`age_cap = 3.0`**, and **`w_out ≥ 0.80`** flipped Fast from `0/7` to **#1 overall on CityFlow REAL7** and **#1 zero-shot on SUMO Germany** — with zero real-city training.

---

## 7. Honest Limitations, Safety Notice & Provenance

- **Safety & Non-Certification Notice (Not Certified for Roadway Deployment):** TinyTSC is MIT-licensed research software provided as-is without warranty for simulation and academic benchmarking. It is **not** certified for real-world traffic signal cabinets, NEMA TS-2 / NTCIP / MUTCD compliance, or safety-critical roadway operation. "Formally verified `SignalFSM`" refers strictly to exhaustive model-checking of the bounded single-intersection timing invariants in `specs/signal_fsm.tla.ts` (min-green, yellow clearance, decision cadence) and does **not** model all-red clearance intervals, hardware conflict monitors (MMU/CMU), pedestrian phases, emergency/rail preemption, or fail-safe flash fallback.
- **Training provenance & dataset licensing:** The champion parameters were optimized exclusively on TinyTSC's own procedural synthetic generator (`tinytsc/synth.py`). External evaluation suites (`usail-hkust/LLMTSCS` and `Pi-Star-Lab/RESCO`) are never trained on and are not redistributed in this repository.
- **Simulator fidelity:** Results are in CityFlow (`laneChange=True`, 1 s step) and Eclipse SUMO (1 s step) with noiseless local lane/band detectors (queue, speed, and 4 approach distance bands out to 330 m). Real-world deployment requires mapping radar/camera/loop detections to those bands and validating under sensor noise/dropout.
- **Native transfer & switching trade-off:** Fast v3 transfers cleanly to both CityFlow (5/7 vs both AdvMP variants, #1 mean ATT) and SUMO (`4/6` vs AdvMP-Sum, `5/6` vs AdvMP-Mean, #1 mean ATT: `-48.9%` vs AdvMP-Sum and `-30.3%` vs #2 Efficient-MP), whereas Native v2 sweeps CityFlow `7/7` against both AdvMP variants but has higher switching on Manhattan (`1.88×–2.03×`) and loses `4/6` individual maps in SUMO Native vs AdvMP-Sum while sweeping AdvMP-Mean `6/6`.

---

## 8. Reproducing Results

```bash
# 1. Verify formatting, lint, strict types, unit tests, and TLA+ checks
ruff format --check tinytsc tests examples
ruff check tinytsc tests examples
pytest -q                                # 73 passed (with .[rl]); 34 passed (numpy-only)
npm run check                            # oxfmt + oxlint --type-aware + tsc
npx tla specs/signal_fsm.tla.ts          # 100 reachable states, 0 violations

# 2. Evaluate the champion on REAL7 (requires CityFlow + LLMTSCS/data)
python -m tinytsc.bench --suite real7 --protocols fast,native \
  --controller kinematic --kinematic-json tinytsc/weights/champion.json \
  --sim-seconds 3600 --out experiments/results/real7_champion.json

# 3. Run the 3-regime partial-deployment audit (balanced no-replacement)
python -m tinytsc.bench_partial --datasets hz1,jn1,ny2x --protocols fast,native \
  --modes single,subset25,subset50,all --bg adv_mp,fixed30 \
  --n-single 2 --n-masks 3 \
  --kinematic-json tinytsc/weights/champion.json \
  --sim-seconds 3600 --out experiments/results/real7_partial.json
```

Champion weights: [`tinytsc/weights/champion.json`](../tinytsc/weights/champion.json) (1,203 bytes).
