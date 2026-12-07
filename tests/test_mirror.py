"""--mirror (train.Agent) and obs.mirror_map: the mirror image is its own inverse, the policy is mirror-equivariant
(steering changes sign, the rest stays) and the value mirror-invariant, for every encoder; the normalization's
statistics fed both images commute with the mirror. Also --encoder attention's shapes."""
import sys
import types
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

from rlpilot import obs as O

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import train  # noqa: E402

CONFIGS = [dict(), dict(height="bank", privileged=True, history=(1, 3)), dict(height="edges", reach=True, step=5.0),
           dict(height="bank", privileged=True, frame="road")]


@pytest.fixture(autouse=True)
def default_inputs():
    yield
    O.configure()  # the other tests read the default layout


def agent(encoder, **kw):
    space = types.SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (O.DIM,), np.float32))
    torch.manual_seed(0)
    return train.Agent(space, 64, learned_std=True, encoder=encoder, actor_dim=O.ACTOR_DIM, mirror=True, **kw)


@pytest.mark.parametrize("cfg", CONFIGS)
def test_mirror_map_is_an_involution(cfg):
    O.configure(**cfg)
    perm, sign = O.mirror_map()
    x = np.random.default_rng(0).normal(size=(5, O.DIM))
    np.testing.assert_array_equal((x[:, perm] * sign)[:, perm] * sign, x)
    assert (perm[: O.ACTOR_DIM] < O.ACTOR_DIM).all()  # the actor's inputs stay among the actor's


@pytest.mark.parametrize("encoder", ["mlp", "conv", "attention"])
@pytest.mark.parametrize("cfg", CONFIGS[:2])
def test_policy_equivariant_value_invariant(encoder, cfg):
    O.configure(**cfg)
    net = agent(encoder)
    perm, sign = O.mirror_map()
    x = torch.as_tensor(np.random.default_rng(1).normal(size=(7, O.DIM)), dtype=torch.float32)
    mx = x[:, torch.as_tensor(perm)] * torch.as_tensor(sign)
    with torch.no_grad():
        a, _, _, v = net.get_action_and_value(x, entropy=False)
        mean, std = net.last_mean, net.last_std
        ma, _, _, mv = net.get_action_and_value(mx, entropy=False)
        mmean, mstd = net.last_mean, net.last_std
        det, mdet = net.act_deterministic(x), net.act_deterministic(mx)
        _, logits = net.actor_outputs(x)
        _, mlogits = net.actor_outputs(mx)
    flip = torch.tensor([-1.0, 1.0])
    torch.testing.assert_close(mmean, mean * flip, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mstd, std, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mv, v, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mlogits, logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mdet[:, :2], det[:, :2] * flip, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(mean[:, 0], torch.zeros(7), atol=1e-4)  # the steering isn't trivially 0 everywhere


def test_normalization_commutes_with_the_mirror():
    O.configure(height="bank", privileged=True)
    perm, sign = O.mirror_map()
    norm = object.__new__(train.NormalizeObservation)  # the statistics part only, no env
    norm.obs_rms = gym.wrappers.utils.RunningMeanStd(shape=(O.DIM,))
    norm.epsilon, norm.fixed, norm.mirror = 1e-8, np.zeros(O.DIM, bool), (perm, sign)
    rng = np.random.default_rng(2)
    for _ in range(3):  # lopsided data: more to one side than the other
        norm._update(rng.normal(1.0, 2.0, size=(64, O.DIM)) + np.arange(O.DIM) / 10)
    raw = rng.normal(size=(9, O.DIM))
    np.testing.assert_allclose(norm.normalize(raw[:, perm] * sign), norm.normalize(raw)[:, perm] * sign, atol=1e-5)


def test_attention_encoder_shapes():
    O.configure(height="bank", privileged=True)
    space = types.SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (O.DIM,), np.float32))
    net = train.Agent(space, 64, learned_std=True, encoder="attention", actor_dim=O.ACTOR_DIM)
    x = torch.randn(4, O.DIM)
    a, logprob, ent, v = net.get_action_and_value(x)
    assert a.shape == (4, 3) and logprob.shape == (4,) and v.shape == (4, 1)
    assert net.act_deterministic(x).shape == (4, 3)


def test_road_frame_ignores_the_cars_heading():
    from rlpilot.client import F, OBS_DIM
    from rlpilot.controls import Controls
    from rlpilot.tracks import Track, TrackTable

    table = TrackTable([Track.load("dijon")])
    track, s0 = np.zeros(3, np.int64), np.array([100.0, 900.0, 2100.0])
    e = table.at(track, s0[:, None], ("left_x", "left_y", "right_x", "right_y"))[:, 0]
    raw = np.zeros((3, OBS_DIM), np.float32)
    raw[:, F["dist_from_start"]], raw[:, F["track_width"]], raw[:, F["rpm_redline"]] = s0, 12.0, 1000.0
    raw[:, F["pos_x"]], raw[:, F["pos_y"]] = 0.5 * (e[:, 0] + e[:, 2]), 0.5 * (e[:, 1] + e[:, 3])
    out = {}
    for frame in ("car", "road"):
        O.configure(frame=frame)
        road = slice(O.CAR_DIM, O.ACTOR_DIM)
        for yaw in (0.3, -0.5):
            raw[:, F["yaw"]] = yaw
            out[frame, yaw] = O.observe(raw, track, Controls(3), table)[:, road]
    np.testing.assert_allclose(out["road", 0.3], out["road", -0.5], atol=1e-5)
    assert not np.allclose(out["car", 0.3], out["car", -0.5], atol=1e-3)
    # the car on the centreline, the road's direction at the car as x: at the car's own point the edges are beside
    # it (x ~ 0), one each side
    O.configure(frame="road")
    i = list(O.POINTS).index(0.0)
    n = len(O.POINTS)
    lx, ly, rx, ry = (out["road", 0.3][:, k * n + i] for k in range(4))
    assert np.abs(lx * 100).max() < 0.5 and np.abs(rx * 100).max() < 0.5 and (ly > 0).all() and (ry < 0).all()
