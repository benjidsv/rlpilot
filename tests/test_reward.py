"""The reward on hand-made states (no simulator): progress bookkeeping and the cost of losing control."""
import numpy as np

from rlpilot.client import F, OBS_DIM
from rlpilot.reward import COMPONENTS, DAMAGE, LOST_CAUSES, PROGRESS, Reward

P, D, C = (COMPONENTS.index(c) for c in ("progress", "damage", "control"))


def state(dist=0.0, damage=0.0, angle=0.0, to_middle=0.0, wheels_off=0, width=10.0, walls=0):
    """walls: the engine's count of wall collisions so far (damage without a new one is a scrape on the ground)."""
    raw = np.zeros((1, OBS_DIM), np.float32)
    raw[0, F["dist_raced"]], raw[0, F["damage"]], raw[0, F["angle"]] = dist, damage, angle
    raw[0, F["coll_count"]] = walls
    raw[0, F["to_middle"]], raw[0, F["wheels_off"]] = to_middle, wheels_off
    raw[0, F["track_width"]], raw[0, F["track_length"]] = width, 5000.0
    return raw


def drive(r, states):
    """Step through states; returns the components [steps, len(COMPONENTS)] and onsets [steps, len(LOST_CAUSES)]."""
    comps, onsets = [], []
    for s in states:
        r.step(s)
        comps.append(r.components[:, 0].copy())
        onsets.append(r.onset[:, 0].copy())
    return np.array(comps), np.array(onsets)


def test_best_only_progress():
    r = Reward(1, 0.04, best_only=True)
    r.reset(np.array([0]), state(100))
    # forward 10 m, back 5 m, forward 8 m (3 new), then 4 m fully off the road, then 2 m back on it
    path = [110, 105, 113, 117, 119]
    off = [0, 0, 0, 4, 0]
    comps, _ = drive(r, [state(d, wheels_off=w) for d, w in zip(path, off)])
    assert np.allclose(comps[:, P] / PROGRESS, [10, 0, 3, 0, 2], atol=1e-4)  # reversing free, off-road metres unpaid


def test_signed_progress_is_the_old_reward():
    r = Reward(1, 0.04)  # the defaults: the phase-1 reward
    r.reset(np.array([0]), state(100))
    path, off = [110, 105, 113, 109, 117], [0, 0, 0, 4, 4]
    comps, _ = drive(r, [state(d, wheels_off=w) for d, w in zip(path, off)])
    assert np.allclose(comps[:, P] / PROGRESS, [10, -5, 8, -4, 0], atol=1e-4)  # reversing costs even off the road
    assert (comps[:, C] == 0).all()


def test_losing_control_is_charged_once_per_entry():
    r = Reward(1, 0.04, lost_cost=2.0)
    r.reset(np.array([0]), state(0))
    hits = [0, 50, 50, 80, 80, 80]                           # one contact over two steps, then nothing more
    walls = [0, 1, 1, 2, 2, 2]                              # both from walls
    angle = [0, 0, 0, 3.0, 3.0, 0]                          # backwards for two steps
    mid = [0, 0, 0, 0, 9.0, 9.0]                            # beyond the edge (5 m half width + 3) from step 4
    comps, onsets = drive(r, [state(10 * (i + 1), h, a, m, walls=w)
                              for i, (h, w, a, m) in enumerate(zip(hits, walls, angle, mid))])
    expect = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0], [1, 1, 0], [0, 0, 1], [0, 0, 0]], bool)
    assert (onsets == expect).all()
    assert np.allclose(comps[:, C], -2.0 * expect.sum(axis=1))
    assert np.allclose(comps[:, D], -DAMAGE * np.diff([0] + hits))


def test_a_launch_already_out_of_control_isnt_charged():
    r = Reward(1, 0.04, lost_cost=2.0)
    r.reset(np.array([0]), state(0, angle=3.0, to_middle=9.0))  # a crashed start: backwards and far off
    comps, onsets = drive(r, [state(1, angle=3.0, to_middle=9.0), state(2, angle=0.0, to_middle=9.0),
                              state(3, angle=3.0, to_middle=0.0)])
    assert (onsets[:, LOST_CAUSES.index("far_off")] == 0).all()
    assert list(onsets[:, LOST_CAUSES.index("backwards")]) == [False, False, True]  # turned round, then back again
    assert np.allclose(comps[:, C], [0, 0, -2.0])


def test_charged_causes_terminal_and_metre_weight():
    r = Reward(1, 0.04, lost_cost=2.0, lost_causes=("contact",), terminal=20.0, metre_weight=lambda raw: np.full(1, 0.5))
    r.reset(np.array([0]), state(0))
    comps, onsets = drive(r, [state(10, angle=3.0), state(20, damage=5, angle=3.0, walls=1)])
    assert onsets[0, LOST_CAUSES.index("backwards")] and comps[0, C] == 0  # tracked, not charged
    assert comps[1, C] == -2.0
    assert np.allclose(comps[:, P], [0.5, 0.5])  # 10 m at weight 0.5
    r.since_best[:] = 100.0  # the no-progress rule
    comps, _ = drive(r, [state(20, damage=5, walls=1)])
    assert comps[0, COMPONENTS.index("terminal")] == -20.0


def test_a_scrape_isnt_losing_control():
    r = Reward(1, 0.04, lost_cost=2.0)
    r.reset(np.array([0]), state(0))
    # damage from the ground (the wall count doesn't move), then from a wall
    comps, onsets = drive(r, [state(10, damage=4), state(20, damage=4), state(30, damage=10, walls=1)])
    assert list(onsets[:, LOST_CAUSES.index("contact")]) == [False, False, True]
    assert np.allclose(comps[:, C], [0, 0, -2.0])
    assert np.allclose(comps[:, D], -DAMAGE * np.array([4, 0, 6]))  # a scrape still costs its damage


H = COMPONENTS.index("heading")


def test_heading_potential_telescopes():
    """Pure potential: a backwards start that turns round earns k (gamma-discounted) and the same start frozen until it
    fails earns about the same in total: the shaping only depends on where it starts and ends (Phi = 0 at a failure)."""
    k, g = 5.0, 0.995
    turn = Reward(1, 0.04, heading_potential=k, gamma=g)
    turn.reset(np.array([0]), state(100, angle=np.pi))
    angles = np.linspace(np.pi, 0, 50)
    comps, _ = drive(turn, [state(100, angle=a) for a in angles])
    disc = sum(g**t * c for t, c in enumerate(comps[:, H]))
    assert np.isclose(disc, g ** len(angles) * 0.0 - (-k), atol=0.05 * k)  # ~ +k: Phi -k -> 0
    frozen = Reward(1, 0.04, heading_potential=k, gamma=g)
    frozen.reset(np.array([0]), state(100, angle=np.pi))
    steps = int(10 / 0.04) + 1  # until the no-progress failure
    comps, _ = drive(frozen, [state(100, angle=np.pi)] * steps)
    disc = sum(g**t * c for t, c in enumerate(comps[:, H]))
    assert np.isclose(disc, k, atol=1e-3)  # Phi = 0 at the failure: the same +k, only later
    impure = Reward(1, 0.04, heading_potential=k, heading_pure=False, gamma=g)
    impure.reset(np.array([0]), state(100, angle=np.pi))
    comps, _ = drive(impure, [state(100, angle=np.pi)] * steps)
    # not pure: freezing keeps only the drift (gamma - 1) Phi = +(1 - gamma) k per step while backwards, k (1 - g^T)
    # in total (~0.71 k at 10 s), vs ~k for turning round: the extra pressure is g^T k, ~0.29 k
    assert np.isclose(sum(g**t * c for t, c in enumerate(comps[:, H])), k * (1 - g**steps), atol=1e-3)


def test_heading_potential_free_when_driving_straight():
    r = Reward(1, 0.04, heading_potential=5.0)
    r.reset(np.array([0]), state(100))
    comps, _ = drive(r, [state(100 + i) for i in range(1, 20)])
    assert np.allclose(comps[:, H], 0.0)


def test_heading_best_pays_once_from_the_worst_angle():
    """Launched at 150 deg, turns further to 180 (nothing), back to 0 (k in total), wobbles (nothing), spins to 120 deg
    (past 90: a new backwards onset) and turns back (paid again, from 120 deg: 0.75 k)."""
    k = 5.0
    r = Reward(1, 0.04, heading_best=k)
    r.reset(np.array([0]), state(100, angle=np.radians(150)))
    deg = list(np.linspace(150, 180, 5)) + list(np.linspace(180, 0, 30)) + [10, 0, 10, 0]
    comps, _ = drive(r, [state(100 + i * 0.1, angle=np.radians(d)) for i, d in enumerate(deg)])
    assert np.allclose(comps[:5, H], 0.0)                 # turning away pays nothing
    assert np.isclose(comps[:, H].sum(), k, atol=1e-4)    # 180 -> 0 = k, the wobble after it nothing
    spin = list(np.linspace(0, 120, 10)) + list(np.linspace(120, 0, 10))
    comps2, onsets = drive(r, [state(110 + i * 0.1, angle=np.radians(d)) for i, d in enumerate(spin)])
    assert onsets[:, LOST_CAUSES.index("backwards")].sum() == 1
    paid = comps2[:, H].sum()
    assert np.isclose(paid, k * (1 - (1 + np.cos(np.radians(120))) / 2), atol=1e-4)  # from the worst angle, 120 deg
