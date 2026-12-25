import pytest

torch = pytest.importorskip("torch")

from tinytsc.models.resset import TinyTSCResSet


def _dummy(batch, phases, lanes_in, lanes_out):
    in_f = torch.randn(batch, phases, lanes_in, 9)
    in_m = torch.ones(batch, phases, lanes_in, dtype=torch.bool)
    out_f = torch.randn(batch, phases, lanes_out, 4)
    out_m = torch.ones(batch, phases, lanes_out, dtype=torch.bool)
    ph = torch.randn(batch, phases, 12)
    conflict = torch.randint(0, 4, (phases, phases))
    anchor = torch.randn(batch, phases)
    return in_f, in_m, out_f, out_m, ph, conflict, anchor


def test_param_counts():
    assert sum(p.numel() for p in TinyTSCResSet(use_gru=True).parameters()) == 4888
    assert sum(p.numel() for p in TinyTSCResSet(use_gru=False).parameters()) == 3256


def test_phase_and_lane_invariance():
    for phases in (2, 4, 8):
        for in_lanes, out_lanes in ((1, 1), (3, 2), (6, 4)):
            model = TinyTSCResSet(use_gru=True)
            args = _dummy(2, phases, in_lanes, out_lanes)
            scores, hidden = model(*args)
            assert scores.shape == (2, phases)
            assert hidden.shape == (2, phases, 16)
            assert torch.isfinite(scores).all()


def test_zero_residual_at_init_matches_anchor():
    model = TinyTSCResSet(use_gru=True)
    args = _dummy(3, 4, 3, 2)
    scores, _ = model(*args)
    assert torch.allclose(scores, args[-1], atol=1e-6)


def test_masked_lanes_are_ignored():
    model = TinyTSCResSet(use_gru=True)
    in_f, in_m, out_f, out_m, ph, conflict, anchor = _dummy(2, 4, 3, 2)
    in_m[0, 0, 1:] = False
    out_m[0, 1, :] = False
    scores, _ = model(in_f, in_m, out_f, out_m, ph, conflict, anchor)
    assert torch.isfinite(scores).all()


def test_gru_memory_changes_output():
    model = TinyTSCResSet(use_gru=True)
    args = _dummy(1, 4, 3, 2)
    _, h1 = model(*args)
    _, h2 = model(*args, hidden=h1)
    assert not torch.allclose(h1, h2)
