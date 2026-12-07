"""What the policy sees: what a driver gets. NAMES lists every input in order, with its scale (105 inputs).

- The car (21): its motion and what the driver feels (speed, yaw rate, accelerations with gravity in them), where it
  is on the road, the engine and the gearbox, and the controls applied at the previous step.
- The road's shape (84), from the track map (a driver who knows the track, or reads the pace notes): both edges at
  POINTS along the centreline, in the car's frame, from 20 m behind (the mirrors, for backing out) to 300 m ahead (the
  longest braking zones), densest around the car.

How this was chosen (3M tests on a 10M schedule, 2026-11-22/23; the variants' code is in
runs/obs-variants-2026-11-23.py):
- No rays: they only measured the road's edge, and read 0 as soon as the car was off the road. Without them the car
  learned about as well (validation nominal survival 0.58 at 3M, against verify's 0.61 at 5M) and completed far more
  crashed starts (0.64 against 0.38).
- Extras at every point (height, runoff width, grass / loose; 273 inputs) cost most of the driving (0.23): they drown
  the edges in the first layer. relu or a smaller first-layer init barely helped.
- 24 compact extras at fixed scales (129 inputs) trained better but evaluated worse than this (0.46): fewer clean
  scenarios, more lost control, slower. Left for later ablations. The track table still has all of it (tracks.py).

Optional, `configure(height=...)` (train.py --obs-height; saved in checkpoints): the road's height at the same POINTS,
against the road's height at the car, in m / 10. "centre": the centreline's (21 inputs: slopes, crests and dips);
"edges": each edge's (42: also the banking). The failure map (docs/v2.md) found a downhill approach makes a corner
harder, and the policy can't see slopes otherwise. Off by default.

FIXED marks inputs already at a fixed scale, which the trainer's running normalization must skip (it would blow up
the noise of near-constant inputs). Off by default. `configure(fixed_gears=True)` (train.py --fixed-gear-inputs, the
mask is saved in checkpoints as `obs_fixed`): the gear one-hots and the shift cooldown pass through as 0 / 1. Under the
running normalization a gear the car rarely uses reads as a huge input when it engages (2026-11-24, baseline s1 at 10M:
5th +7.2 sd, 6th +7.7, R +13.3 and clipped to 10, against +0.6 for 3rd): a jump at the very upshifts the car avoids.

Optional, `configure(history=(1, 3, 7, 15))` (train.py --obs-history, 2026-12-05): a short memory as inputs. The car's
dynamic inputs (HISTORY_SOURCES: its motion, heading, offset, and the controls it applied) as they were that many
steps ago (a step is ~0.04 s: (1, 3, 7, 15) reach back ~0.6 s), right after the car's own inputs. At an episode's
start the past is filled with its first state (the env keeps the history: RacingEnv). CAR_DIM counts them in.

Optional, `configure(far=(350, 400, 450, 500))` (train.py --lookahead-far, 2026-12-06): more points beyond 300 m,
after the base ones. The longest braking zones (longjour 278 -> 85 km/h) need ~340-390 m at the car's 10-12 m/s2, plus
1.5 s to see the corner (docs/training-notes-2.md).

Optional, `configure(road_scale="fixed")` (train.py --road-scale fixed, 2026-12-06): every road channel at a fixed
scale and outside the running normalization (FIXED): a point's x and y divided by ROAD_K(s) = 5 m + |s| / 2, the same
for both, so rotations and mirrors still apply. That spread is what the running normalization gave the points (5 m
near the car, ~0.45 s further), measured on conv-priv s1-6; values stay ~1 at every point, precise near the car,
close to a bearing far out. "rms" (default): x / 100, y / 50, then the running normalization per input.

Optional, `configure(height="bank")` (2026-12-06): 2 channels, the centreline's height against the road's at the car
and the banking (left edge's height - right's). Fixed scale: 16 dz / ROAD_K(s) (a slope: spread ~0.8-1, p99 ~3) and
banking / 0.5 m (spread 0.9, p99 4); with "rms": dz / 10 and banking / 1 m.

Optional, `configure(reach=True)` (train.py --obs-reach, 2026-12-06): 1 channel, the time to reach each point at
today's speed, s / max(speed, 5 m/s). Fixed scale: clipped to [-4, 20] s, / 5.

Optional, `configure(frame="road")` (train.py --road-frame road, 2026-12-07): the road points in the road's frame
instead of the car's: still from the car's position, but x along the road's direction at the car (the centreline from
2 m behind to 2 m ahead) instead of the car's heading. A slide or a yaw then no longer swings the whole road ahead,
far points most; the car's heading against the road and its offset stay in the car's inputs. "car" (default): the
car's frame.

Optional, `configure(privileged=True)` (train.py --critic-privileged, 2026-12-05): inputs the critic sees and the
policy doesn't, appended last (the actor reads the first ACTOR_DIM): what a driver only senses roughly. Per wheel:
the slip against the tyre's peak slip, the sideways and longitudinal slip speeds, the load, the share of the
available grip in use, the grip (mu x surface). The car's damage, wheels off, vertical speed. Ahead of the car (at
PRIV_POINTS): the bot's speed and line, the runoff width each side. Needs protocol 10 (the tyre fields).
"""

from __future__ import annotations

import numpy as np

from .client import F
from .controls import SHIFT_COOLDOWN, TOP_GEAR, Controls
from .tracks import TrackTable

BASE_POINTS = np.array([-20, -10, -5, -2, 0, 2, 5, 10, 15, 20, 30, 40, 55, 70, 90, 115, 145, 180, 220, 260, 300],
                       np.float64)  # m along the centreline from the car
POINTS = BASE_POINTS
GEARS = (-1,) + tuple(range(1, TOP_GEAR + 1))

_CAR_NAMES = (
    ["speed_x / 50", "speed_y / 10", "yaw_rate / 2", "accel_x / 10", "accel_y / 10", "accel_z / 10"]  # car frame
    + ["angle / pi", "to_middle / half width"]  # heading to the road (+ = road points left), offset (+ = left)
    + ["rpm / redline", "rpm_up / redline", "rpm_down / redline"]
    + [f"gear {g}" for g in ("R",) + GEARS[1:]] + ["shift cooldown / max"]
    + ["steer command", "pedal"]  # the controls applied at the previous step
)
CAR_BASE = len(_CAR_NAMES)
HISTORY_SOURCES = ("speed_x / 50", "speed_y / 10", "yaw_rate / 2", "accel_x / 10", "accel_y / 10", "accel_z / 10",
                   "angle / pi", "to_middle / half width", "steer command", "pedal")
HIST_IDX = np.array([_CAR_NAMES.index(n) for n in HISTORY_SOURCES])  # their columns in the car's inputs
HISTORY: tuple[int, ...] = ()  # steps back (configure(history=...)); () = none
PRIVILEGED = False
PRIV_POINTS = np.array([0.0, 20, 50, 100, 150, 250])  # m along the centreline: the privileged look ahead
WHEELS = ("FR", "FL", "RR", "RL")
_PRIV_NAMES = ([f"{w} {k}" for k in ("slip / peak slip", "side slip / 10", "long slip / 10", "load / 5000",
                                       "grip used", "mu / 2") for w in WHEELS]
               + ["damage / 1000", "wheels off / 4", "speed_z / 10"]
               + [f"{k} @{d:g}m" for k in ("bot speed / 50", "bot offset / 10", "runoff left / 20",
                                           "runoff right / 20") for d in PRIV_POINTS])
PRIV_DIM = 0
CAR_DIM = len(_CAR_NAMES)  # the car's inputs (and their history) come first; then the points, channel by channel


def _point_names(points, height, fixed=False, reach=False):
    xy = ("x / k", "y / k") if fixed else ("x / 100", "y / 50")
    names = [f"{side} {c} @{d:g}m" for side in ("left", "right") for c in xy for d in points]
    names += {"none": [], "centre": [f"height @{d:g}m / 10" for d in points],
              "edges": [f"{side} height @{d:g}m / 10" for side in ("left", "right") for d in points],
              "bank": [f"height @{d:g}m {'16 / k' if fixed else '/ 10'}" for d in points]
              + [f"banking @{d:g}m {'/ 0.5' if fixed else '/ 1'}" for d in points]}[height]
    return names + ([f"time to reach @{d:g}m {'/ 5' if fixed else '(s)'}" for d in points] if reach else [])


HEIGHTS = ("none", "centre", "edges", "bank")
HEIGHT = "none"
ROAD_SCALES = ("rms", "fixed")
ROAD_SCALE = "rms"
REACH = False
FRAMES = ("car", "road")
FRAME = "car"
BASE_CHANNELS = 4  # left x, left y, right x, right y: the channels every conv has (the encoder zero-inits the others)


def road_k(points):
    """the fixed scale of a point's x and y (m): 5 m + |s| / 2 (road_scale "fixed")"""
    return 5.0 + 0.5 * np.abs(points)
NAMES = _CAR_NAMES + _point_names(POINTS, HEIGHT)
DIM, FIXED = len(NAMES), np.zeros(len(NAMES), bool)
ACTOR_DIM = DIM  # the policy's inputs: the first ACTOR_DIM (the rest, PRIV_DIM, are the critic's)
CHANNELS = 4  # per point: left x, left y, right x, right y (+ 1 or 2 heights)


def _history_names(history) -> list[str]:
    return [f"{n} @-{k}" for k in history for n in HISTORY_SOURCES]


def configure(height: str = "none", fixed_gears: bool = False, step: float = 0.0, history=(),
              privileged: bool = False, far=(), road_scale: str = "rms", reach: bool = False,
              frame: str = "car") -> None:
    """Set the optional inputs (before making envs or a policy): NAMES, DIM, FIXED, POINTS, CHANNELS, CAR_DIM,
    ACTOR_DIM, PRIV_DIM follow. fixed_gears: the gear one-hots and the shift cooldown skip the running normalization.
    step: 0 = the 21 BASE_POINTS (dense near the car); > 0 = evenly spaced points every step m from -20 to 300 m
    (train.py --lookahead-step, for the conv encoder: a conv wants an even grid; 5 m = 65 points). history: steps back
    of the car's dynamic inputs (module docstring). privileged: the critic's extra inputs, last. far: more points
    beyond 300 m. road_scale: "rms" or "fixed". reach: the time-to-reach channel. frame: "car" or "road", the frame
    of the road points (module docstring)."""
    global HEIGHT, NAMES, DIM, FIXED, POINTS, CHANNELS, HISTORY, PRIVILEGED, CAR_DIM, ACTOR_DIM, PRIV_DIM, ROAD_SCALE
    global REACH, FRAME
    history = tuple(int(k) for k in history)
    if any(k < 1 for k in history) or list(history) != sorted(set(history)):
        raise ValueError(f"history: increasing steps back >= 1, not {history}")
    HISTORY, PRIVILEGED = history, bool(privileged)
    if height not in HEIGHTS:
        raise ValueError(f"height: one of {HEIGHTS}, not {height!r}")
    if road_scale not in ROAD_SCALES:
        raise ValueError(f"road_scale: one of {ROAD_SCALES}, not {road_scale!r}")
    far = np.array(sorted(float(d) for d in far), np.float64)
    if len(far) and far[0] <= 300:
        raise ValueError(f"far points: beyond 300 m, not {far.tolist()}")
    if frame not in FRAMES:
        raise ValueError(f"frame: one of {FRAMES}, not {frame!r}")
    ROAD_SCALE, REACH, FRAME = road_scale, bool(reach), frame
    if step > 0:
        if 20 % step:
            raise ValueError(f"lookahead step {step}: must divide 20 (the grid must contain the car's own point)")
        POINTS = np.arange(-20.0, 300.0 + 1e-6, step)
    else:
        POINTS = BASE_POINTS
    POINTS = np.concatenate([POINTS, far])
    HEIGHT = height
    NAMES = _CAR_NAMES + _history_names(HISTORY) + _point_names(POINTS, height, road_scale == "fixed", REACH)
    CAR_DIM = CAR_BASE + len(HISTORY) * len(HIST_IDX)
    CHANNELS = BASE_CHANNELS + {"none": 0, "centre": 1, "edges": 2, "bank": 2}[height] + int(REACH)
    ACTOR_DIM = len(NAMES)
    PRIV_DIM = len(_PRIV_NAMES) if PRIVILEGED else 0
    NAMES = NAMES + (_PRIV_NAMES if PRIVILEGED else [])
    DIM = len(NAMES)
    FIXED = np.array([fixed_gears and (n.startswith("gear ") or n.startswith("shift cooldown")) for n in NAMES], bool)
    if road_scale == "fixed":  # the road channels: after the car's inputs, before the critic's
        FIXED[CAR_DIM:ACTOR_DIM] = True


# mirror_map: the car's inputs whose sign flips in the left / right mirror image (lateral speed, yaw rate, lateral
# acceleration, heading to the road, offset, the steering applied), and the critic's
_MIRROR_FLIP = {"speed_y / 10", "yaw_rate / 2", "accel_y / 10", "angle / pi", "to_middle / half width", "steer command"}
_MIRROR_WHEEL = {"FR": "FL", "FL": "FR", "RR": "RL", "RL": "RR"}


def _mirror_name(name: str) -> tuple[str, float]:
    """The input that `name` becomes in the left / right mirror image, and the sign it takes."""
    base, at = (name.rsplit(" @", 1) + [""])[:2]
    tail = f" @{at}" if at else ""
    if base in _MIRROR_FLIP:  # the car's inputs and their history (" @-k")
        return name, -1.0
    for a, b in (("left ", "right "), ("right ", "left ")):  # the edges and their heights: swap sides
        if base.startswith(a):
            other = b + base[len(a):] + tail
            return other, -1.0 if (" y /" in base) else 1.0  # y (left of the car) also changes sign
    if base.startswith("banking"):  # left height - right height
        return name, -1.0
    if base.split(" ")[0] in _MIRROR_WHEEL:  # the critic's per-wheel inputs: the other side's wheel
        w, rest = base.split(" ", 1)
        return f"{_MIRROR_WHEEL[w]} {rest}{tail}", -1.0 if rest.startswith("side slip") else 1.0
    if base.startswith("bot offset"):
        return name, -1.0
    for a, b in (("runoff left", "runoff right"), ("runoff right", "runoff left")):
        if base.startswith(a):
            return b + base[len(a):] + tail, 1.0
    return name, 1.0  # speed, accelerations along / up, rpm, gears, pedal, heights, time to reach, damage...


def mirror_map() -> tuple[np.ndarray, np.ndarray]:
    """The left / right mirror image of an observation as (perm, sign) over NAMES: mirrored = sign * obs[..., perm].
    Its own inverse. Every input maps to one input of the same scale, so with the running normalization's statistics
    made symmetric (train.NormalizeObservation with mirror) it also holds for normalized observations (2026-12-07)."""
    index = {n: i for i, n in enumerate(NAMES)}
    perm, sign = np.arange(len(NAMES)), np.ones(len(NAMES), np.float32)
    for i, n in enumerate(NAMES):
        other, sg = _mirror_name(n)
        perm[i], sign[i] = index[other], sg
    assert (perm[perm] == np.arange(len(NAMES))).all() and (sign * sign[perm] == 1).all()
    return perm, sign


def observe(raw: np.ndarray, track: np.ndarray, controls: Controls, table: TrackTable,
            history: np.ndarray | None = None) -> np.ndarray:
    """raw [n, OBS_DIM] (shm rows), track [n] (index in table.tracks) -> observations [n, DIM] (float32).
    history [n, max(HISTORY), len(HIST_IDX)]: the car's HISTORY_SOURCES 1, 2, ... steps ago (needed with HISTORY)."""
    n = len(raw)
    red = np.maximum(raw[:, F["rpm_redline"]], 1.0)
    hw = np.maximum(raw[:, F["track_width"]], 1.0) * 0.5
    car = np.stack([raw[:, F["speed_x"]] / 50, raw[:, F["speed_y"]] / 10, raw[:, F["yaw_rate"]] / 2,
                    raw[:, F["accel_x"]] / 10, raw[:, F["accel_y"]] / 10, raw[:, F["accel_z"]] / 10,
                    raw[:, F["angle"]] / np.pi, raw[:, F["to_middle"]] / hw,
                    raw[:, F["rpm"]] / red, raw[:, F["rpm_up"]] / red, raw[:, F["rpm_down"]] / red], 1)
    gear = (controls.gear[:, None] == np.array(GEARS)[None, :]).astype(np.float32)
    shift = (controls.cooldown / SHIFT_COOLDOWN)[:, None]
    prev = np.stack([controls.steer, controls.pedal], 1)

    s = raw[:, F["dist_from_start"]].astype(np.float64)[:, None] + POINTS[None, :]
    world = table.at(track, s, ("left_x", "left_y", "right_x", "right_y", "left_z", "right_z"))  # [n, k, 6]
    x, y, yaw = (raw[:, F[k]].astype(np.float64)[:, None] for k in ("pos_x", "pos_y", "yaw"))
    if FRAME == "road":  # x along the centreline's direction at the car (from 2 m behind to 2 m ahead)
        ends = table.at(track, s[:, POINTS == 0] + np.array([[-2.0, 2.0]]), ("left_x", "left_y", "right_x", "right_y"))
        mid = 0.5 * (ends[..., 0:2] + ends[..., 2:4])  # [n, 2, xy]
        yaw = np.arctan2(mid[:, 1, 1] - mid[:, 0, 1], mid[:, 1, 0] - mid[:, 0, 0])[:, None]
    c, si = np.cos(yaw), np.sin(yaw)
    edges = []
    fixed = ROAD_SCALE == "fixed"
    k = road_k(POINTS)[None, :]
    for o in (0, 2):  # left, right
        dx, dy = world[..., o] - x, world[..., o + 1] - y
        fwd, left = c * dx + si * dy, c * dy - si * dx
        edges += [fwd / k, left / k] if fixed else [fwd / 100, left / 50]
    if HEIGHT != "none":
        z0 = 0.5 * (world[:, POINTS == 0, 4] + world[:, POINTS == 0, 5])  # [n, 1]: the road's height at the car
        if HEIGHT == "centre":
            edges.append((0.5 * (world[..., 4] + world[..., 5]) - z0) / 10)
        elif HEIGHT == "edges":
            edges += [(world[..., 4] - z0) / 10, (world[..., 5] - z0) / 10]
        else:  # bank
            dz, bank = 0.5 * (world[..., 4] + world[..., 5]) - z0, world[..., 4] - world[..., 5]
            edges += [16 * dz / k, bank / 0.5] if fixed else [dz / 10, bank]
    if REACH:
        t = np.clip(POINTS[None, :] / np.maximum(raw[:, F["speed_x"]].astype(np.float64), 5.0)[:, None], -4.0, 20.0)
        edges.append(t / 5 if fixed else t)
    past = []
    if HISTORY:
        past = [history[:, np.array(HISTORY) - 1].reshape(n, -1)]
    extra = [_privileged(raw, track, table, s[:, POINTS == 0][:, 0])] if PRIVILEGED else []
    out = np.concatenate([car, gear, shift, prev, *past, *edges, *extra], 1).astype(np.float32)
    assert out.shape == (n, DIM)
    return out


def _privileged(raw: np.ndarray, track: np.ndarray, table: TrackTable, s0: np.ndarray) -> np.ndarray:
    """The critic's extra inputs (_PRIV_NAMES order). s0 [n]: the car's place along the lap (m)."""
    w = lambda k: raw[:, [F[f"{k}{i}"] for i in range(4)]].astype(np.float64)  # noqa: E731  [n, 4]
    load = np.maximum(w("wheel_load"), 1.0)
    mu = w("wheel_mu")
    wheel = [np.clip(w("wheel_slip") / np.maximum(w("wheel_slip_opt"), 1e-3), 0, 5),
             np.clip(w("wheel_slip_side") / 10, -5, 5), np.clip(w("wheel_slip_long") / 10, -5, 5),
             np.clip(w("wheel_load") / 5000, -1, 5),
             np.clip(w("wheel_force") / np.maximum(load * mu, 1.0), 0, 3), mu / 2]
    car = [raw[:, F["damage"]][:, None] / 1000, raw[:, F["wheels_off"]][:, None] / 4, raw[:, F["speed_z"]][:, None] / 10]
    look = table.at(track, s0[:, None] + PRIV_POINTS[None, :], ("bot_speed", "bot_offset", "side_left", "side_right"))
    ahead = [look[..., 0] / 50, look[..., 1] / 10, look[..., 2] / 20, look[..., 3] / 20]
    return np.concatenate([*wheel, *car, *ahead], 1)
