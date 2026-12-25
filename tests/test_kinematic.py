import numpy as np

from tinytsc.kinematic import (
    KINEMATIC_ADVMP,
    KINEMATIC_ADVMP_V2,
    KinematicScorer,
    dict_from_theta,
    theta_from_dict,
)
from tinytsc.kinematic_cma import (
    SepCMA,
    objective_from_summary,
    robust_objective_from_summary,
)


def _kin_from_lanes(
    in_q,
    in_bands,
    out_q,
    out_n,
    cur=0,
    out_cap=40.0,
    out_speed=0.5,
    age=None,
    scale=None,
):
    in_q = np.asarray(in_q, dtype=np.float64)
    in_bands = np.asarray(in_bands, dtype=np.float64)
    out_q = np.asarray(out_q, dtype=np.float64)
    out_n = np.asarray(out_n, dtype=np.float64)
    p = in_q.shape[0]
    lo = out_q.shape[1]
    return {
        "in_q": in_q,
        "in_bands": in_bands,
        "in_mask": np.ones((p, in_q.shape[1]), dtype=bool),
        "out_q": out_q,
        "out_n": out_n,
        "out_cap": np.full((p, lo), out_cap, dtype=np.float64),
        "out_speed": np.full((p, lo), out_speed, dtype=np.float64),
        "out_mask": np.ones((p, lo), dtype=bool),
        "age": np.zeros(p) if age is None else np.asarray(age, dtype=np.float64),
        "scale": np.ones(p) if scale is None else np.asarray(scale, dtype=np.float64),
        "cur": int(cur),
    }


def test_identity_weights_match_advmp_on_random_intersections():
    rng = np.random.default_rng(0)
    scorer = KinematicScorer(KINEMATIC_ADVMP)
    for n_phases in (2, 4, 8):
        for _ in range(20):
            n_in = int(rng.integers(1, 4))
            n_out = int(rng.integers(1, 4))
            in_q = rng.random((n_phases, n_in)) * 8.0
            in_bands = rng.random((n_phases, n_in, 4)) * 5.0
            out_q = rng.random((n_phases, n_out)) * 8.0
            out_n = rng.random((n_phases, n_out)) * 8.0
            cur = int(rng.integers(0, n_phases))
            kin = _kin_from_lanes(in_q, in_bands, out_q, out_n, cur=cur)
            got = scorer.score(kin)
            adv = (
                in_q.sum(axis=-1)
                + in_bands[:, :, :3].sum(axis=-1).sum(axis=-1)
                - out_q.sum(axis=-1)
            )
            assert np.allclose(got, adv, atol=1e-6)
            assert scorer.select(kin) == int(np.argmax(adv))


def test_saturation_cap_prefers_balanced_two_lane_phase():
    params = {**KINEMATIC_ADVMP, "c_sat": 14.0, "eta_lin": 0.2}
    scorer = KinematicScorer(params)
    # phase 0: [12, 12] in two lanes; phase 1: [28, 0]
    in_q = np.array([[12.0, 12.0], [28.0, 0.0]])
    in_bands = np.zeros((2, 2, 4))
    out_q = np.zeros((2, 1))
    out_n = np.zeros((2, 1))
    kin = _kin_from_lanes(in_q, in_bands, out_q, out_n, cur=1)
    scores = scorer.score(kin)
    assert scores[0] > scores[1]
    assert scorer.select(kin) == 0


def test_gap_out_switches_empty_phase_and_protects_platoon():
    base = {**KINEMATIC_ADVMP, "w_gap": 2.0, "w_imm": 1.0}
    scorer = KinematicScorer(base)
    # current phase has only far stragglers at 100-167 m (band 2), nothing imminent
    in_q = np.array([[0.0], [0.0]])
    in_bands = np.zeros((2, 1, 4))
    in_bands[0, 0, 2] = 1.0
    out_q = np.zeros((2, 1))
    out_n = np.zeros((2, 1))
    kin = _kin_from_lanes(in_q, in_bands, out_q, out_n, cur=0)
    assert scorer.select(kin) == 1

    # active 0-45 m platoon on the current phase is protected
    in_q2 = np.array([[5.0], [0.0]])
    in_bands2 = np.zeros((2, 1, 4))
    in_bands2[0, 0, 0] = 3.0
    out_q2 = np.array([[0.0], [1.5]])
    out_n2 = np.zeros((2, 1))
    kin2 = _kin_from_lanes(in_q2, in_bands2, out_q2, out_n2, cur=0)
    assert scorer.select(kin2) == 0


def test_gap_out_uses_only_current_phase_not_competing_phases():
    """Regression: u_imm must index cur only, never broadcast across all phases."""
    scorer = KinematicScorer({**KINEMATIC_ADVMP, "w_gap": 4.0, "w_imm": 1.5, "w_stay": 1.0})
    # cur=0 has only 2 far stragglers (band 2), 0 imminent. Phase 1 has 2 queued vehicles.
    # scores: cur=2.0, p1=2.0. Without gap-out h_hold>=1.0 would hold; with cur-only u_imm=0
    # h_hold = 1.0 - 4.0 = -3.0, so it MUST switch to phase 1!
    in_q = np.array([[0.0], [2.0]])
    in_bands = np.zeros((2, 1, 4))
    in_bands[0, 0, 2] = 2.0
    in_bands[1, 0, 0] = 2.0
    out_q = np.zeros((2, 1))
    out_n = np.zeros((2, 1))
    kin = _kin_from_lanes(in_q, in_bands, out_q, out_n, cur=0)
    assert scorer.select(kin) == 1


def test_v2_alpha_lane_and_discharge_preserve_identity_and_fix_asymmetry():
    # Identity check on v2 defaults
    assert theta_from_dict(KINEMATIC_ADVMP_V2, version="v2").shape == (22,)
    scorer_id = KinematicScorer(KINEMATIC_ADVMP_V2)
    in_q = np.array([[4.0, 4.0, 4.0, 4.0], [10.0, 0.0, 0.0, 0.0]])
    in_bands = np.zeros((2, 4, 4))
    out_q = np.zeros((2, 1))
    out_n = np.zeros((2, 1))
    kin = _kin_from_lanes(in_q, in_bands, out_q, out_n, cur=0)
    kin["in_mask"] = np.array([[True, True, True, True], [True, False, False, False]])
    # Under AdvMP sum (alpha_lane=1.0), 4-lane phase scores 16 > 1-lane phase 10.
    assert scorer_id.select(kin) == 0
    # Under alpha_lane=0.5 (sqrt lane scaling), 4-lane scores 16/2=8 < 1-lane 10/1=10.
    scorer_fair = KinematicScorer({**KINEMATIC_ADVMP_V2, "alpha_lane": 0.5})
    assert scorer_fair.select(kin) == 1
    # Zero-pressure balance preserved even when alpha_lane < 1.0
    kin_bal = _kin_from_lanes(
        np.array([[4.0, 4.0], [3.0, 0.0]]),
        np.zeros((2, 2, 4)),
        np.array([[4.0], [3.0]]),
        np.zeros((2, 1)),
        cur=0,
        scale=np.array([2.0, 1.0]),
    )
    kin_bal["in_mask"] = np.array([[True, True], [True, False]])
    assert np.allclose(scorer_fair.score(kin_bal), [0.0, 0.0], atol=1e-6)


def test_robust_objective_rejects_incomplete_worlds():
    s = {
        "mean": 0.85,
        "geom_mean": 0.85,
        "spw_ratio": 0.8,
        "sw_per_node_min": 1.5,
        "n": 5.0,
        "n_expected": 6.0,
        "per_world": {"w0": 0.85},
    }
    assert robust_objective_from_summary(s, "fast") >= 1e6
    assert objective_from_summary(s) >= 1e6
    s["n"] = 6.0
    assert robust_objective_from_summary(s, "fast") < 1.0


def test_v3_monotonic_bands_and_bounded_age_cap():
    from tinytsc.kinematic import clip_params

    # Inverted band weights are projected to monotonic non-increasing order in v3
    bad = theta_from_dict(
        {**KINEMATIC_ADVMP_V2, "w_hold_0": 1.0, "w_hold_1": 1.4, "w_hold_2": 0.9, "w_out": 0.4},
        version="v3",
    )
    fixed = clip_params(bad, "fast", "v3")
    assert fixed[0] >= fixed[1] >= fixed[2] >= fixed[3]
    assert fixed[10] >= 0.80  # w_out lower bound
    # Bounded age_cap=3.0 prevents unused 8-phase split phases from exploding
    d = dict_from_theta(fixed, "fast", "v3")
    assert d["age_cap"] == 3.0
    scorer = KinematicScorer({**d, "w_age": 0.5})
    kin = _kin_from_lanes(
        np.array([[2.0], [1.0]]),
        np.zeros((2, 1, 4)),
        np.zeros((2, 1)),
        np.zeros((2, 1)),
        cur=0,
        age=np.array([0.0, 900.0]),
    )
    sc = scorer.score(kin)
    # age=900s -> age/30=30, capped at 3.0 -> bonus <= 0.5 * 3.0 = 1.5
    assert sc[1] < 3.0


def test_sep_cma_converges_on_noisy_quadratic():
    n = 18
    rng = np.random.default_rng(1)
    target = np.full(n, 0.35)
    es = SepCMA(mean=np.zeros(n), sigma=0.5, pop=16, seed=0)

    def f(x):
        return float(((x - target) ** 2).sum() + rng.normal(0.0, 0.01))

    f0 = f(es.mean)
    for _ in range(80):
        xs = es.ask()
        fs = np.array([f(x) for x in xs])
        es.tell(xs, fs)
    f1 = f(es.mean)
    assert f1 < f0 * 0.25
    assert np.linalg.norm(es.mean - target) < 0.4


def test_objective_from_summary_switch_penalty():
    s = {"mean": 0.94, "spw_ratio": 0.98, "sw_ratio": 1.10}
    assert objective_from_summary(s) == 0.94
    assert objective_from_summary(s, 0.5) == 0.94
    s = {"mean": 0.94, "spw_ratio": 1.10, "sw_ratio": 1.45}
    assert np.isclose(objective_from_summary(s), 0.94 + 0.5 * (1.10 - 1.03))
    assert np.isclose(
        objective_from_summary(s, 0.5), 0.94 + 0.5 * (1.10 - 1.03) + 0.5 * (1.45 - 1.15)
    )
    assert objective_from_summary(s, 0.0) == objective_from_summary(s)
    s = {"mean": 1.0, "spw_ratio": 1.03, "sw_ratio": 1.15}
    assert objective_from_summary(s, 2.0) == 1.0


def test_theta_roundtrip_is_eighteen_params():
    theta = theta_from_dict(KINEMATIC_ADVMP)
    assert theta.shape == (18,)
    back = dict_from_theta(theta, "fast")
    assert set(back) == set(KINEMATIC_ADVMP)
    assert abs(back["c_sat"] - 12.0) < 1e-6


def test_two_head_variant_param_budget_and_step0_parity():
    import pytest

    torch = pytest.importorskip("torch")

    from tinytsc.models.resset import TinyTSCResSet

    model = TinyTSCResSet(use_gru=True, two_head=True)
    n = sum(p.numel() for p in model.parameters())
    assert n < 5000, n
    n_nogru = sum(p.numel() for p in TinyTSCResSet(use_gru=False, two_head=True).parameters())
    assert n_nogru < 5000

    b, p, lin, lout = 2, 4, 3, 2
    anchor = torch.randn(b, p) * 3.0 + 5.0
    args = (
        torch.randn(b, p, lin, 9),
        torch.ones(b, p, lin, dtype=torch.bool),
        torch.randn(b, p, lout, 4),
        torch.ones(b, p, lout, dtype=torch.bool),
        torch.randn(b, p, 12),
        torch.randint(0, 4, (p, p)),
        anchor,
    )
    scores, _ = model(*args, cur_pos=torch.tensor([0, 2]))
    assert torch.allclose(scores, anchor, atol=1e-6)
