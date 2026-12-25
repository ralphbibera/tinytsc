import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tinytsc.anchor import ANCHOR_ADVMP, is_anchor_pair, make_pair, resolve_anchor
from tinytsc.awr import ReplayBuffer, collate_sequences
from tinytsc.features import FAR_LENGTH_M, extract_intersection_features
from tinytsc.models.resset import TinyTSCResSet
from tinytsc.rollout import PROTOCOLS, NodeTrajectory
from tinytsc.synth import build_roadnet, sample_random_spec
from tinytsc.types import IntersectionSpec, PhaseLaneMap
from tinytsc.world_health import judge_health


def test_protocol_split_anchor_resolution():
    pair = make_pair({**ANCHOR_ADVMP, "w_run": 2.0}, {**ANCHOR_ADVMP, "w_run": 0.5})
    assert is_anchor_pair(pair)
    assert resolve_anchor(pair, PROTOCOLS["fast"])["w_run"] == 2.0
    assert resolve_anchor(pair, PROTOCOLS["native"])["w_run"] == 0.5
    assert not is_anchor_pair(ANCHOR_ADVMP)
    assert resolve_anchor(ANCHOR_ADVMP, PROTOCOLS["fast"])["w_run"] == 1.0
    assert resolve_anchor(None, PROTOCOLS["fast"]) is None


def test_zero_residual_matches_anchor_for_both_protocol_blocks():
    torch.manual_seed(0)
    model = TinyTSCResSet(use_gru=True)
    b, p, lin, lout = 2, 4, 3, 2
    anchor = torch.randn(b, p)
    scores, _ = model(
        torch.randn(b, p, lin, 9),
        torch.ones(b, p, lin, dtype=torch.bool),
        torch.randn(b, p, lout, 4),
        torch.ones(b, p, lout, dtype=torch.bool),
        torch.randn(b, p, 12),
        torch.randint(0, 4, (p, p)),
        anchor,
    )
    assert torch.allclose(scores, anchor, atol=1e-6)


class _BandEngine:
    def __init__(self, dist_m: float):
        self.dist_m = dist_m

    def get_lane_waiting_vehicle_count(self):
        return {"r0_0": 1}

    def get_lane_vehicles(self):
        return {"r0_0": ["v1"]}

    def get_vehicle_distance(self):
        return {"v1": self.dist_m}

    def get_vehicle_speed(self):
        return {"v1": 4.0}


def _single_lane_spec():
    return IntersectionSpec(
        intersection_id="i0",
        yellow_phase_id=0,
        green_phases=(PhaseLaneMap(1, ("r0_0",), ("r2_0",), 40.0, 1.0),),
        all_in_lanes=("r0_0",),
    )


def test_far_band_captures_167_to_330_meters():
    assert FAR_LENGTH_M == 330.0
    spec = _single_lane_spec()
    # road length 300 m -> distance to stop line = 300 - v_dist
    far = extract_intersection_features(
        _BandEngine(100.0),
        spec,
        {"r0": 300.0, "r2": 300.0},
        cur_phase_pos=0,
        step=0,
        last_served=[0.0],
        green_elapsed=0,
        prev_q={"r0_0": 0.0},
        prev_occ={"r2_0": 0.0},
        decision_interval=2,
        min_green=10,
        yellow=5,
    )
    near = extract_intersection_features(
        _BandEngine(200.0),
        spec,
        {"r0": 300.0, "r2": 300.0},
        cur_phase_pos=0,
        step=0,
        last_served=[0.0],
        green_elapsed=0,
        prev_q={"r0_0": 0.0},
        prev_occ={"r2_0": 0.0},
        decision_interval=2,
        min_green=10,
        yellow=5,
    )
    assert far["in_feats"].shape[-1] == 9
    assert near["in_feats"].shape[-1] == 9
    # vehicle at 200 m (v_dist=100) is inside the new 167-330 m band only
    assert far["in_feats"][0, 0, 4] > near["in_feats"][0, 0, 4]


def _traj_fast(length: int, switch_positions: set[int]) -> NodeTrajectory:
    ls = np.zeros((length, 6), dtype=np.float32)
    for t in switch_positions:
        ls[t, 3] = 1.0
    return NodeTrajectory(
        iid="a",
        protocol="fast",
        in_feats=np.zeros((length, 2, 1, 9), dtype=np.float16),
        in_mask=np.ones((length, 2, 1), dtype=bool),
        out_feats=np.zeros((length, 2, 1, 4), dtype=np.float16),
        out_mask=np.ones((length, 2, 1), dtype=bool),
        phase_feats=np.zeros((length, 2, 12), dtype=np.float16),
        anchor=np.zeros((length, 2), dtype=np.float32),
        relations=np.zeros((2, 2), dtype=np.int8),
        actions=np.zeros(length, dtype=np.int64),
        phys_actions=np.zeros(length, dtype=np.int64),
        rewards=np.zeros(length, dtype=np.float32),
        local_stats=ls,
        nbr_stats=np.zeros((length, 8), dtype=np.float32),
        next_targets=np.zeros((length, 3), dtype=np.float32),
        dt=2.0,
    )


def test_fast_windows_alternate_switch_and_hold():
    rng = np.random.default_rng(0)
    buf = ReplayBuffer(capacity_transitions=10_000)
    for _ in range(4):
        buf.add(_traj_fast(40, {5, 12, 20, 28, 35}))
    batch = collate_sequences(buf.items, rng, seq_len=4, stratify_switch=True)
    flags = []
    for i in range(batch["local_stats"].shape[0]):
        t = int(batch["mask"][i].sum()) - 1
        flags.append(float(batch["local_stats"][i, t, 3]))
    assert flags.count(1.0) == 2 and flags.count(0.0) == 2


def test_t_junction_world_has_three_arm_nodes():
    spec = sample_random_spec(11)
    spec.topology = "t"
    rn, meta = build_roadnet(spec)
    real = [i for i in rn["intersections"] if not i.get("virtual")]
    arms = []
    for inter in real:
        in_dirs = {rl["direction"] for rl in inter["roadLinks"]}
        arms.append(len(in_dirs))
    assert min(arms) == 3
    assert any(len(i["trafficLight"]["lightphases"]) == 5 for i in real)
    assert len(meta["entry_portals"]) > 0


def test_world_health_gate_rejects_broken_worlds():
    ok = judge_health(
        {
            "fast": {"stuck_frac": 0.05, "aql_per_inter": 2.0, "cf_att": 120.0, "switches": 40.0},
            "native": {"stuck_frac": 0.05, "aql_per_inter": 2.0, "cf_att": 120.0, "switches": 12.0},
        }
    )
    assert ok["healthy"] is True
    bad = judge_health(
        {
            "fast": {"stuck_frac": 0.6, "aql_per_inter": 2.0, "cf_att": 120.0, "switches": 40.0},
            "native": {"stuck_frac": 0.05, "aql_per_inter": 2.0, "cf_att": 120.0, "switches": 0.0},
        }
    )
    assert bad["healthy"] is False
    assert any("stuck" in r for r in bad["reasons"])
    assert any("no_switches" in r for r in bad["reasons"])


def test_anchor_es_theta_roundtrip_is_sixteen_dim():
    from tinytsc.anchor_es import anchor_from_theta, theta_from_anchor

    pair = make_pair(
        {**ANCHOR_ADVMP, "w_run": 1.4, "occ_brake": 0.7}, {**ANCHOR_ADVMP, "w_run": 0.6}
    )
    theta = theta_from_anchor(pair)
    assert theta.shape == (16,)
    back = anchor_from_theta(theta)
    assert abs(back["fast"]["w_run"] - 1.4) < 1e-6
    assert abs(back["native"]["w_run"] - 0.6) < 1e-6
    assert back["fast"]["occ_brake"] == 0.7
    assert back["native"]["occ_brake"] == 0.0


def test_anchor_matches_advmp_at_reference_weights():
    """At ANCHOR_ADVMP weights the feature anchor must equal in_waiting + near_running - out_waiting."""
    from tinytsc.anchor import ANCHOR_ADVMP
    from tinytsc.controllers import AdvMPController
    from tinytsc.features import build_phase_relations
    from tinytsc.rollout import NodeGeometry, _build_phase_observations
    from tinytsc.types import IntersectionSpec, PhaseLaneMap

    spec = IntersectionSpec(
        intersection_id="i0",
        yellow_phase_id=0,
        green_phases=(
            PhaseLaneMap(1, ("r0_0", "r0_1"), ("r2_0",), 40.0, 2.0),
            PhaseLaneMap(2, ("r1_0",), ("r3_0",), 40.0, 1.0),
        ),
        all_in_lanes=("r0_0", "r0_1", "r1_0"),
    )

    class _Eng:
        def get_lane_waiting_vehicle_count(self):
            return {"r0_0": 2, "r0_1": 1, "r1_0": 4, "r2_0": 3, "r3_0": 0}

        def get_lane_vehicles(self):
            return {
                "r0_0": ["v1", "v2"],
                "r0_1": ["v3"],
                "r1_0": ["v4", "v5"],
                "r2_0": [],
                "r3_0": [],
            }

        def get_vehicle_distance(self):
            return {"v1": 250.0, "v2": 100.0, "v3": 280.0, "v4": 50.0, "v5": 20.0}

        def get_vehicle_speed(self):
            return {"v1": 5.0, "v2": 4.0, "v3": 6.0, "v4": 0.0, "v5": 3.0}

    road_len = {"r0": 300.0, "r1": 300.0, "r2": 300.0, "r3": 300.0}
    out = extract_intersection_features(
        _Eng(),
        spec,
        road_len,
        cur_phase_pos=0,
        step=0,
        last_served=[0.0, 0.0],
        green_elapsed=0,
        prev_q={},
        prev_occ={},
        decision_interval=2,
        min_green=10,
        yellow=5,
        anchor_params=ANCHOR_ADVMP,
    )
    spec_geom = NodeGeometry(
        spec=spec,
        relations=build_phase_relations(spec),
        all_in=spec.all_in_lanes,
        out_lanes=("r2_0", "r3_0"),
        lane_cap={},
        phase_in=tuple(tuple(p.in_lanes) for p in spec.green_phases),
        phase_out=tuple(tuple(p.out_lanes) for p in spec.green_phases),
        phase_scale=tuple(p.in_out_scale for p in spec.green_phases),
        neighbors=(),
    )
    lw = _Eng().get_lane_waiting_vehicle_count()
    lv = _Eng().get_lane_vehicles()
    dist = _Eng().get_vehicle_distance()
    spd = _Eng().get_vehicle_speed()
    lane_near = {}
    for lane, vehs in lv.items():
        road = lane.rsplit("_", 1)[0]
        rlen = road_len[road]
        lane_near[lane] = sum(
            1 for v in vehs if spd.get(v, 0.0) >= 0.1 and dist.get(v, 0.0) >= rlen - 167.0
        )
    obs = _build_phase_observations(
        spec_geom, lw, lane_near, {}, {}, {l: 0 for l in lw}, 0, 0, [0.0, 0.0], 0.0
    )
    adv = AdvMPController()
    for p_pos, o in enumerate(obs):
        adv_score = o.in_waiting + o.near_running - o.out_waiting
        assert abs(float(out["anchor"][p_pos]) - adv_score) < 1e-5, (
            p_pos,
            out["anchor"],
            adv_score,
        )
    assert adv.select_phase(obs, 0) == int(np.argmax(out["anchor"]))
