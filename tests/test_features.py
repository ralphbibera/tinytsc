import numpy as np

from tinytsc.features import extract_intersection_features
from tinytsc.types import IntersectionSpec, PhaseLaneMap


class DummyEngine:
    def __init__(self):
        self.lw = {"r0_0": 3, "r1_0": 1, "r2_0": 0}
        self.lv = {"r0_0": ["v1", "v2"], "r1_0": ["v3"], "r2_0": []}
        self.vd = {"v1": 50.0, "v2": 100.0, "v3": 20.0}
        self.vs = {"v1": 0.0, "v2": 5.0, "v3": 4.0}

    def get_lane_waiting_vehicle_count(self):
        return self.lw

    def get_lane_vehicles(self):
        return self.lv

    def get_vehicle_distance(self):
        return self.vd

    def get_vehicle_speed(self):
        return self.vs


def test_feature_shapes_and_masks():
    spec = IntersectionSpec(
        intersection_id="i0",
        yellow_phase_id=0,
        green_phases=(
            PhaseLaneMap(1, ("r0_0", "r1_0"), ("r2_0",), 40.0, 2.0),
            PhaseLaneMap(2, ("r1_0",), ("r2_0",), 40.0, 1.0),
        ),
        all_in_lanes=("r0_0", "r1_0"),
    )
    out = extract_intersection_features(
        DummyEngine(),
        spec,
        {"r0": 300.0, "r1": 300.0, "r2": 300.0},
        cur_phase_pos=0,
        step=10,
        last_served=[0.0, 0.0],
        green_elapsed=10,
        prev_q={"r0_0": 1.0, "r1_0": 1.0},
        prev_occ={"r2_0": 0.0},
        decision_interval=2,
        min_green=10,
        yellow=5,
    )
    assert out["in_feats"].shape == (2, 2, 9)
    assert out["out_feats"].shape == (2, 1, 4)
    assert out["phase_feats"].shape == (2, 12)
    assert out["in_mask"][0].all()
    assert out["in_mask"][1].sum() == 1
    assert out["in_mask"][1, 1] is np.bool_(False)
    assert np.isfinite(out["in_feats"]).all()
    assert np.isfinite(out["phase_feats"]).all()
