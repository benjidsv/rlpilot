"""--slow-share (env.RacingEnv): where the policy loses time is measured per stretch, and slow starts land before the
worst stretches. Without workers: the env's start logic on a bare object."""
import numpy as np

from rlpilot.client import F, OBS_DIM
from rlpilot.env import RacingEnv
from rlpilot.starts import K, train_kinds
from rlpilot.tracks import Track, TrackTable


class FakeReward:
    def __init__(self, n):
        self.raced = np.full(n, 500.0)


def bare_env(n=4, share=1.0):
    env = object.__new__(RacingEnv)
    env.track_names = ["dijon"]
    env.table = TrackTable([Track.load("dijon")])
    env.track = np.zeros(n, np.int64)
    env._rng = np.random.default_rng(0)
    env.crashed_share, env.mistake_share = 0.0, 0.0
    env.slow_share, env.slow_back, env.slow_bin = share, (50.0, 250.0), 25.0
    bins = np.ceil(env.table.length / env.slow_bin).astype(np.int64)
    env._slow_off = np.concatenate([[0], np.cumsum(bins)])
    env._slow_car, env._slow_bot = np.zeros(env._slow_off[-1]), np.zeros(env._slow_off[-1])
    env._slow_decay = 1.0
    env.spot_starts = env.slow_starts = env.random_starts = 0
    env._spot_kind = np.isin(np.arange(len(K)), [K[k] for k in ("grid", "nominal", "mild", "perturbed")])
    env.dt = 0.04
    env._lost = np.zeros(n, bool)
    env.reward = FakeReward(n)
    env.starts = type("S", (), {"kind": np.full(n, K["nominal"])})()
    return env


def test_weights_pick_the_stretch_slower_than_the_track_pace():
    env = bare_env()
    nb = env._slow_off[1]
    env._slow_bot[:nb] = 10.0
    env._slow_car[:nb] = 9.5  # 5% faster than the bot nearly everywhere...
    env._slow_car[40] = 11.0  # ...but slower here
    w = env.slow_weights(0)
    assert w.argmax() == 40 and (w > 0).sum() == 1


def test_slow_starts_land_before_the_slow_stretch():
    env = bare_env(n=400)
    nb = env._slow_off[1]
    env._slow_bot[:nb], env._slow_car[:nb] = 10.0, 9.5
    env._slow_car[40] = 11.0
    idx = np.arange(400)
    kinds = train_kinds(400, env._rng)
    s = env._at_slow(idx, kinds, np.zeros(400), np.zeros(400, bool))
    moved = kinds != K["grid"]
    back = 40 * 25.0 - s[moved]
    assert (back > 50.0 - 25.0).all() and (back < 250.0 + 1e-9).all()
    assert (s[~moved] == 0).all() and env.slow_starts == moved.sum()


def test_record_adds_time_where_the_car_is():
    env = bare_env(n=2)
    raw = np.zeros((2, OBS_DIM), np.float32)
    raw[:, F["dist_from_start"]] = [30.0, 1000.0]
    env._slow_record(raw, np.ones(2, bool), np.array([1.6, 1.6]))
    assert env._slow_car[1] == env.dt and env._slow_car[40] == env.dt and env._slow_car.sum() == 2 * env.dt
    assert env._slow_bot[1] > 0 and env._slow_bot[40] > 0
    env._lost[0] = True  # out of control: not counted
    env._slow_record(raw, np.ones(2, bool), np.array([1.6, 1.6]))
    assert env._slow_car[1] == env.dt and env._slow_car[40] == 2 * env.dt
