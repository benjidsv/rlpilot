"""Evaluation on the fixed scenario suite (data/suite-v2.csv, see scripts/setup/make_suite.py), and grid laps.

A scenario is a start (track, place, tier, offsets, kick) and a task: drive SCENARIO_DISTANCE along the track. Every
checkpoint of every run plays exactly the same list, so results are reproducible and two runs can be compared scenario
by scenario (scripts/analysis/compare.py). Each scenario is a fresh race, so its result doesn't depend on the worker layout
(checked: 48 and 64 workers give the same CSV).

Outcome of a scenario, best first:
- clean:     reached the distance, never fully off the road, never scraped the ground, never lost control
- survived:  reached it, went fully off the road or scraped the ground at some point, but kept control
- recovered: reached it, but lost control on the way (hit a wall, faced backwards, or got far off the road)
- failed:    didn't reach it (no progress for 10 s, wrecked, or out of time)
A scrape is damage from the ground (bottoming out in a dip, a kerb, a landing), not from a wall: the car kept control,
but it isn't clean. Caveat: the bot scrapes too, at a few dips (2026-11-24: 33 times in 599 km, at fixed spots on
Charmey, Ole-road-1, Brondehach, Spring, E-track-4 and Ruudskogen), so a scrape there is the track, not the driving,
and "clean" is slightly too strict on those tracks.
Losing control uses the reward's tests (reward.LOST_CAUSES): `lost_first` is the first cause seen, `contact`,
`backwards` and `far_off` count how often each was entered (a state the launch began in isn't counted), `damage` is in
points.
"survival" = clean or survived. Crashed starts begin out of control, so for them the useful number is "completion"
(anything but failed).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable

import numpy as np

from .client import DATA, F
from .env import ENDS, START_RETRIES, RacingEnv
from .reward import LOST_CAUSES
from .starts import KINDS, Starts
from .tracks import TRACE_COLUMNS, Track, TrackTable, _prefix

SUITE = DATA / "suite-v2.csv"
SCENARIO_DISTANCE = 500.0  # m along the track
SCENARIO_SECONDS = 60.0    # 500 m at 30 km/h on average: a car that hasn't made it by then failed
OUTCOMES = ("failed", "recovered", "survived", "clean")
BACKWARDS_YAW = 2 * np.pi / 3  # rad: a crashed start facing at least this far from the road counts as backwards (120 deg)
STARTS_COLUMNS = ("kind", "s", "lateral", "yaw", "speed", "kick_steer", "kick_pedal", "kick_steps")
Policy = Callable[[np.ndarray], np.ndarray]  # observations [n, DIM] -> actions [n, 3], deterministic


def load_suite(splits: tuple[str, ...] = ("validation",), path: Path = SUITE) -> list[dict]:
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["split"] in splits]
    for r in rows:
        for k in ("s", "lateral", "yaw", "speed", "kick_steer", "kick_pedal", "bot_time"):
            r[k] = float(r[k])
        r["kick_steps"] = int(r["kick_steps"])
        r["kind"] = KINDS.index(r["tier"])
        r["goal"] = float(r.get("goal") or SCENARIO_DISTANCE)  # m to drive (corner scenarios set their own)
    return rows


def spread(counts: dict[str, int], n_workers: int) -> list[str]:
    """Workers per track for the suite: one each, then each next worker to the track whose workers have the most
    scenarios to play each, so that the busiest worker, which sets the eval's length, has as few as possible. Returns
    one track name per worker, grouped by track."""
    names = sorted(counts)
    workers = dict.fromkeys(names, 1)
    for _ in range(n_workers - len(names)):
        workers[max(names, key=lambda t: counts[t] / workers[t])] += 1
    return [t for t in names for _ in range(workers[t])]


class _Layout:
    """The suite's layout: workers spread over the tracks by `spread`, each working through its share in suite order.
    `start_fn` hands each env its next scenario (`running`, -1 = none left, then a grid start and the env is paused);
    `refill` queues the whole suite again."""

    def __init__(self, suite: list[dict], n_workers: int):
        counts = {}
        for r in suite:
            counts[r["track"]] = counts.get(r["track"], 0) + 1
        self.suite, self.tracks = suite, spread(counts, max(n_workers, len(counts)))
        self.plan: list[list[int]] = [[] for _ in self.tracks]
        self.goal = np.full(len(self.tracks), SCENARIO_DISTANCE)  # per worker: its current scenario's distance
        for t in counts:  # a track's scenarios, dealt round-robin to its workers
            mine = [w for w, wt in enumerate(self.tracks) if wt == t]
            for j, i in enumerate([i for i, r in enumerate(suite) if r["track"] == t]):
                self.plan[mine[j % len(mine)]].append(i)
        self.refill()

    def refill(self) -> None:
        self.queues = [list(q) for q in self.plan]
        self.running = np.full(len(self.tracks), -1)

    def start_fn(self, idx: np.ndarray) -> Starts:
        cols = {k: np.zeros(len(idx), np.int64 if k in ("kind", "kick_steps") else np.float64) for k in STARTS_COLUMNS}
        for j, e in enumerate(idx):
            self.running[e] = self.queues[e].pop(0) if self.queues[e] else -1
            if self.running[e] >= 0:
                self.goal[e] = self.suite[self.running[e]].get("goal", SCENARIO_DISTANCE)
                for k in STARTS_COLUMNS:
                    cols[k][j] = self.suite[self.running[e]][k]
        return Starts(**cols)

    def bad_launch(self, idx: np.ndarray, attempt: int) -> Starts:
        ids = [self.suite[self.running[e]]["id"] for e in idx if self.running[e] >= 0]
        raise RuntimeError(f"suite scenarios with a non-finite launch: {ids} (make_suite.py checks launches: regenerate)")


def _forget(policy, env) -> None:
    """A policy with a memory (one with a reset(mask) method, train.StatefulPolicy) forgets it for the envs whose
    episode just began."""
    reset = getattr(policy, "reset", None)
    if reset is not None:
        reset(env.began)


class Suite:
    """A scenario suite with its workers, which stay up between runs: starting 48 workers takes ~12 s, so train.py
    keeps one for all its evaluations. Each run plays every scenario once from a fresh race, so runs don't depend on
    what the workers played before."""

    def __init__(self, suite: list[dict], n_workers: int = 48):
        self.suite, self.layout = suite, _Layout(suite, n_workers)
        self.lengths = {t: Track.load(t).length for t in set(self.layout.tracks)}
        self.env = RacingEnv(self.layout.tracks, episode_seconds=SCENARIO_SECONDS, max_distance=self.layout.goal,
                             start_fn=self.layout.start_fn, retry_fn=self.layout.bad_launch, overlap_starts=True)

    def run(self, policy: Policy) -> list[dict]:
        """Play every scenario once; returns one result row per scenario, in suite order."""
        suite, lay, env = self.suite, self.layout, self.env
        lay.refill()
        results: list[dict | None] = [None] * len(suite)
        obs, _ = env.reset()
        _forget(policy, env)
        while (lay.running >= 0).any():
            before = lay.running.copy()
            obs, _, _, _, info = env.step(policy(obs), before >= 0)
            _forget(policy, env)
            if "episode_end" not in info:
                continue
            e = info["episode_end"]
            for i in np.flatnonzero(info["_episode_end"]):
                sc = suite[before[i]]
                end = ENDS[e["end"][i]]
                reached = end == "distance"
                outcome = ("recovered" if e["lost_control"][i] else
                           "survived" if e["ever_off"][i] or e["scraped"][i] else "clean") \
                    if reached else "failed"
                results[before[i]] = {"id": sc["id"], "split": sc["split"], "track": sc["track"], "tier": sc["tier"],
                                      "s": sc["s"], "yaw": round(sc["yaw"], 4), "outcome": outcome, "end": end,
                                      "distance": round(float(e["distance"][i]), 1),
                                      "seconds": round(float(e["seconds"][i]), 2), "bot_seconds": sc["bot_time"],
                                      "pace": round(sc["bot_time"] / e["seconds"][i], 4) if reached else "",
                                      "end_s": round(float(np.mod(sc["s"] + e["distance"][i],
                                                                  self.lengths[sc["track"]])), 1),
                                      "lost_first": LOST_CAUSES[e["lost_first"][i]] if e["lost_first"][i] >= 0 else "",
                                      **{c: int(e[f"lost_{c}"][i]) for c in LOST_CAUSES},
                                      "damage": round(float(e["damage"][i]), 1),
                                      **{k: _r(e[k][i]) for k in ("lost_at", "lost_s", "lost_speed", "last_lost_at",
                                                                  "peak", "end_speed", "end_angle", "end_offset",
                                                                  "wall_damage", "ground_damage", "ground_at",
                                                                  "ground_off")},
                                      "end_wheels_off": int(e["end_wheels_off"][i])}
        assert all(r is not None for r in results)
        return results

    def close(self) -> None:
        self.env.close()


def _r(x: float, digits: int = 2):
    """A float for the CSV: rounded, empty when nan (e.g. never lost control)."""
    return "" if not np.isfinite(x) else round(float(x), digits)


def run_suite(policy: Policy, suite: list[dict], n_workers: int = 48) -> list[dict]:
    """Play every scenario once with workers of its own; returns one result row per scenario, in suite order."""
    s = Suite(suite, n_workers)
    try:
        return s.run(policy)
    finally:
        s.close()


def check_launches(suite: list[dict], n_workers: int = 48) -> list[int]:
    """Launch every scenario once (with its kick) without driving it; returns the indices of those whose state comes
    back non-finite. The engine is deterministic, so a suite without any always launches cleanly."""
    lay = _Layout(suite, n_workers)
    bad: list[int] = []

    def record(idx: np.ndarray, attempt: int) -> Starts:
        bad.extend(int(lay.running[e]) for e in idx if lay.running[e] >= 0)
        z = np.zeros(len(idx))
        return Starts(np.zeros(len(idx), np.int64), z, z, z, z, z, z, np.zeros(len(idx), np.int64))  # the grid

    env = RacingEnv(lay.tracks, start_fn=lay.start_fn, retry_fn=record)
    try:
        env.reset()
        while (lay.running >= 0).any():
            env._start(np.flatnonzero(lay.running >= 0))
    finally:
        env.close()
    return sorted(set(bad))


def write_results(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_results(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def summarize(rows: list[dict], n_boot: int = 2000) -> dict[str, float]:
    """Metrics per split ("{split}/..."): pooled over scenarios, so every 200 m of road weighs the same; the 90% interval
    of the headline is a bootstrap over tracks (the unit of generalization)."""
    m: dict[str, float] = {}
    for split in sorted({r["split"] for r in rows}):
        sp = [r for r in rows if r["split"] == split]
        for tier in sorted({r["tier"] for r in sp}, key=KINDS.index):
            t = [r for r in sp if r["tier"] == tier]
            m[f"{split}/{tier}/survival"] = float(np.mean([r["outcome"] in ("clean", "survived") for r in t]))
            m[f"{split}/{tier}/completion"] = float(np.mean([r["outcome"] != "failed" for r in t]))
            m[f"{split}/{tier}/clean"] = float(np.mean([r["outcome"] == "clean" for r in t]))
            back = [r for r in t if tier == "crashed" and "yaw" in r and abs(float(r["yaw"])) >= BACKWARDS_YAW]
            if back:  # crashed starts facing backwards: the cap runs' weak spot (CSVs from 2026-11-26 on have the yaw)
                m[f"{split}/crashed/backwards_completion"] = float(np.mean([r["outcome"] != "failed" for r in back]))
        nom = [r for r in sp if r["tier"] == "nominal"]
        for c in LOST_CAUSES:  # nominal scenarios that entered this loss-of-control state (absent from old CSVs)
            if nom and c in nom[0]:
                m[f"{split}/nominal/lost_{c}"] = float(np.mean([int(r[c]) > 0 for r in nom]))
        if nom and "ground_at" in nom[0]:  # nominal scenarios that scraped the ground (CSVs from 2026-11-24 on)
            m[f"{split}/nominal/scraped"] = float(np.mean([r["ground_at"] != "" for r in nom]))
        if not nom:
            continue
        paces = [float(r["pace"]) for r in nom if r["outcome"] in ("clean", "survived")]
        m[f"{split}/pace"] = float(np.median(paces)) if paces else float("nan")
        by_track = {}
        for r in nom:
            by_track.setdefault(r["track"], []).append(r["outcome"] in ("clean", "survived"))
        groups = list(by_track.values())
        rng = np.random.default_rng(0)
        boot = [np.mean(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(n_boot)]
        m[f"{split}/nominal/survival_lo"], m[f"{split}/nominal/survival_hi"] = map(float, np.percentile(boot, [5, 95]))
    return m


def lost_breakdown(rows: list[dict]) -> list[dict]:
    """Per split and tier: recovered scenarios by the first cause of losing control, and the median damage of the
    scenarios that hit something."""
    out = []
    for split in sorted({r["split"] for r in rows}):
        for tier in sorted({r["tier"] for r in rows if r["split"] == split}, key=KINDS.index):
            t = [r for r in rows if r["split"] == split and r["tier"] == tier]
            rec = [r for r in t if r["outcome"] == "recovered"]
            hit = [float(r["damage"]) for r in t if int(r["contact"]) > 0 or float(r["damage"]) > 0]
            out.append({"split": split, "tier": tier, "scenarios": len(t), "recovered": len(rec),
                        **{c: sum(r["lost_first"] == c for r in rec) for c in LOST_CAUSES},
                        "with damage": len(hit), "median damage": float(np.median(hit)) if hit else float("nan")})
    return out


def per_track(rows: list[dict]) -> list[dict]:
    """One row per track: survival per tier, and pace."""
    out = []
    for track in sorted({r["track"] for r in rows}):
        t = [r for r in rows if r["track"] == track]
        row = {"track": track, "split": t[0]["split"], "scenarios": len(t)}
        for tier in sorted({r["tier"] for r in t}, key=KINDS.index):
            tt = [r for r in t if r["tier"] == tier]
            row[tier] = float(np.mean([r["outcome"] in ("clean", "survived") for r in tt])) if tier != "crashed" \
                else float(np.mean([r["outcome"] != "failed" for r in tt]))
        paces = [float(r["pace"]) for r in t if r["tier"] == "nominal" and r["outcome"] in ("clean", "survived")]
        row["pace"] = float(np.median(paces)) if paces else float("nan")
        out.append(row)
    return out


def bot_standing(track: str) -> tuple[np.ndarray, np.ndarray]:
    """The bot's race from the grid (setup_tracks.py's reference laps, standing start included): metres raced since
    its start -> seconds. Interpolate with np.interp(distance, *bot_standing(track))."""
    data = np.loadtxt(f"{_prefix(track)}_laps.csv", ndmin=2)
    d, t = data[:, TRACE_COLUMNS.index("dist_raced")], data[:, TRACE_COLUMNS.index("time")]
    step = np.diff(d)  # the engine's dist_raced can jump by a lap for a tick at the line (Spa): drop lap-sized jumps,
    length = Track.load(track).length  # as reward.py does
    step -= length * np.rint(step / length)
    return np.maximum.accumulate(np.concatenate([[0.0], np.cumsum(step)])), t - t[0]


LAP_CAP = 7500.0  # m: in-training laps stop here (Spring's 22 km and Longjour's 13.6 km lap would set the eval's length)
START_AT = 200.0  # m from the grid: the standing start's delta to the bot is measured here
FLYING_FROM = 500.0  # m from the grid: the drives' gap leaves out the standing start before this
DRIVES = 4  # drives per track in the in-run eval: drive 0 from the grid (= the old single lap), drive d from d/DRIVES of the lap
JITTER = 0.0  # action noise of drives 1.. (was 1e-5 on 4 grid drives: they disagreed on 6.5% of track evals, 2026-12-03)
INCIDENT_GAP = 100.0  # m: a loss of control within this distance of the last one is the same incident (a spin = contact
                      # + backwards + far off in one go)
SPOT = 150.0  # m: incidents of different drives of a track within this distance of each other are the same spot


class GridLaps:
    """The real task: `laps` laps from a standing start on the grid, one episode per track (the sim and the policy are
    deterministic, so more would be copies), on workers that stay up between runs (train.py keeps one for the whole
    run). A track's drive ends when its laps are done, after `cap` m (None: no cap), or on a failure. Per track:
    - completion: share of the distance (the laps, or the cap) driven before the episode ended (1 = all of it; a car
      that recovers from a spin and carries on keeps counting);
    - clean: share driven before the first loss of control (the suite's test: a wall, facing backwards, far off);
    - pace: the bot's time over that clean distance, from its own standing start, / the car's time over it
      (> 1 = faster than the bot). Only the clean stretch counts, so a crash doesn't leave a hole, and the spin
      that follows doesn't count as slowness.
    Times are the sim's clock, not steps x env.dt: the engine calls the robots every 0.020 or 0.022 s (float rounding
    of its 0.002 s physics steps), so an agent step lasts 0.040-0.044 s, ~0.042 on average."""

    def __init__(self, tracks: list[str], laps: int = 1, cap: float | None = LAP_CAP):
        self.tracks, self.laps = list(tracks), laps
        info = {t: Track.load(t) for t in tracks}
        self.length = np.array([info[t].length for t in tracks])
        self.bot_lap = np.array([info[t].bot_lap for t in tracks])
        self.goal = laps * self.length if cap is None else np.minimum(laps * self.length, cap)
        self.capped = self.goal < laps * self.length
        self.bot = {t: bot_standing(t) for t in tracks}
        self.info = info
        self.table = TrackTable([info[t] for t in tracks])  # row i = tracks[i] = env i
        self.offset = 0.0  # lap fraction the current run starts from (0 = the grid)
        # the line is crossed a few metres after the grid: uncapped drives end on their last crossing, not on distance
        self.grid_max = np.where(self.capped, self.goal, laps * self.length + 100.0)
        seconds = float(np.max(self.goal / self.length * self.bot_lap)) / 0.6 + 30
        self.env = RacingEnv(self.tracks, episode_seconds=seconds, start_fn=self._starts, retry_fn=self._retry,
                             max_distance=self.grid_max)

    def _starts(self, idx: np.ndarray, shift: float = 0.0) -> Starts:
        """The grid (offset 0), or a flying start offset x the lap in, on the bot's line at the bot's speed."""
        n, z = len(idx), np.zeros(len(idx))
        if self.offset == 0.0:
            return Starts(np.zeros(n, np.int64), z, z, z, z, z, z, np.zeros(n, np.int64))
        s = self.offset * self.length[idx] + shift
        look = self.table.at(idx, s[:, None], ("bot_offset", "bot_speed"))[:, 0]
        return Starts(np.full(n, KINDS.index("nominal"), np.int64), s, look[:, 0], z, look[:, 1], z, z,
                      np.zeros(n, np.int64))

    def _retry(self, idx: np.ndarray, attempt: int) -> Starts:
        """A flying start that didn't launch: 30 m further on per attempt (the start's s is read back from the env)."""
        starts = self._starts(idx, 30.0 * (attempt + 1))
        if attempt == START_RETRIES - 1:  # as the env's own retries: the grid always launches
            starts.kind[:], starts.speed[:], starts.lateral[:] = KINDS.index("grid"), 0.0, 0.0
        return starts

    def run(self, policy: Policy, jitter: float = 0.0, seed: int = 0, offset: float = 0.0) -> list[dict]:
        """One drive per track. jitter > 0 adds N(0, jitter) to the steer and pedal actions at every step (seeded, so
        a drive is repeatable). offset > 0: a flying start `offset` x the lap in (on the bot's line, at its speed),
        driven for the same distance as from the grid (goal), so it covers road a grid drive that failed never saw;
        its lap times aren't kept, and its pace is against the bot's fastest lap over the same road.
        Every drive counts its incidents (a loss of control, INCIDENT_GAP m apart at least) and where they were
        (incident_s, m from the start line)."""
        env, n, laps = self.env, len(self.tracks), self.laps
        self.offset = float(offset)
        flying = self.offset > 0
        env.max_distance = self.goal.copy() if flying else self.grid_max
        incidents: list[list[float]] = [[] for _ in range(n)]
        last_inc = np.full(n, -np.inf)  # distance raced at the last incident
        was_lost = np.zeros(n, bool)
        times: list[list[float]] = [[] for _ in range(n)]
        end, distance = [""] * n, np.zeros(n)
        clean_d, clean_s = np.full(n, np.nan), np.full(n, np.nan)  # at the first loss of control
        now = np.zeros(n)  # sim seconds into each drive (env.seconds)
        lost = np.zeros(n, bool)  # lost control on the way
        at = {m: np.full(n, np.nan) for m in (START_AT, FLYING_FROM)}  # sim seconds when the car passed m metres
        rng = np.random.default_rng(seed)
        obs, _ = env.reset()
        _forget(policy, env)
        active = np.ones(n, bool)
        LAPS, LAST_LAP, DFS = F["laps"], F["last_lap_time"], F["dist_from_start"]
        prev_laps = env._raw[:, LAPS].copy()
        # The bookkeeping is vectorized over the envs (it was a Python loop per env, with env.seconds() recomputed for
        # every env: ~0.4 ms a step at 38 tracks); the same operations, in the same order for each env.
        while active.any():
            action = policy(obs)
            if jitter > 0:
                action = action.copy()
                action[:, :2] += rng.normal(0.0, jitter, (n, 2)).astype(action.dtype)
            before_d, before_t = distance.copy(), now.copy()
            obs, _, term, trunc, info = env.step(action, active)
            _forget(policy, env)
            raw = env._raw
            done = (term | trunc) & active
            going = active & ~done
            if done.any():  # these envs have already moved on to their next start: read the episode from its stats
                e = info["episode_end"]
                distance[done], now[done] = e["distance"][done], e["seconds"][done]
                lc = done & (e["lost_control"] != 0)
                first = lc & np.isnan(clean_d)
                clean_d[first], clean_s[first], lost[first] = e["lost_at"][first], now[first], True
                for i in np.flatnonzero(lc):
                    if not incidents[i]:  # lost on its very last step
                        incidents[i].append(float(e["lost_s"][i]))
            if going.any():
                now[going] = env.seconds()[going]
                first = going & env._lost & np.isnan(clean_d)
                clean_d[first], clean_s[first], lost[first] = env._lost_at[first], now[first], True
                if not flying:
                    for i in np.flatnonzero(going & (raw[:, LAPS] > prev_laps) & (raw[:, LAPS] >= 2)):
                        times[i].append(float(raw[i, LAST_LAP]))
                distance[going] = env.reward.raced[going]
                is_lost = env.reward.lost.any(axis=0)
                inc = going & is_lost & ~was_lost & (distance - last_inc >= INCIDENT_GAP)
                for i in np.flatnonzero(inc):
                    incidents[i].append(float(raw[i, DFS]))
                last_inc[inc] = distance[inc]
                was_lost[going] = is_lost[going]
            prev_laps[active] = raw[active, LAPS]
            for m, t_m in at.items():  # interpolated within the step
                hit = active & np.isnan(t_m) & (distance >= m) & (m > before_d)
                if hit.any():
                    t_m[hit] = before_t[hit] + (now[hit] - before_t[hit]) * (m - before_d[hit]) \
                        / (distance[hit] - before_d[hit])
            lapped = np.array([len(t) >= laps for t in times]) if not flying else np.zeros(n, bool)
            finish = active & (lapped | done)
            for i in np.flatnonzero(finish):
                end[i] = "laps_done" if lapped[i] else ENDS[info["episode_end"]["end"][i]]
            never = finish & np.isnan(clean_d)  # never lost control
            clean_d[never], clean_s[never] = distance[never], now[never]
            active &= ~finish
        out = []
        for i, t in enumerate(self.tracks):
            s0 = self.offset * self.length[i]
            def between(a: float, d: float, tr=self.info[t], length=self.length[i]) -> float:
                """the bot's fastest lap from s0 + a for d m (whole laps added: bot_time_between wraps at one lap)"""
                return float(d // length * tr.bot_lap + tr.bot_time_between(np.array([s0 + a]), d % length)[0])
            bot_s = between(0.0, max(clean_d[i], 0.0)) if flying else float(np.interp(max(clean_d[i], 0.0), *self.bot[t]))
            # the start (car and bot seconds to START_AT m) and the flying part of the clean stretch (FLYING_FROM m
            # to the first loss of control), if the car got there before losing control; else nan. A flying start
            # has no standing start; its bot is the fastest lap over the same road
            start = clean_d[i] >= START_AT and not flying
            fly = clean_d[i] > FLYING_FROM
            timing = {
                "start_seconds": float(at[START_AT][i]) if start else float("nan"),
                "bot_start_seconds": float(np.interp(START_AT, *self.bot[t])) if start else float("nan"),
                "flying_seconds": float(clean_s[i] - at[FLYING_FROM][i]) if fly else float("nan"),
                "bot_flying_seconds": (between(FLYING_FROM, clean_d[i] - FLYING_FROM) if flying else
                                       bot_s - float(np.interp(FLYING_FROM, *self.bot[t]))) if fly else float("nan"),
            }
            out.append({"track": t, "end": end[i], "laps": len(times[i]), "lap_times": times[i],
                        "bot_lap": float(self.bot_lap[i]), "goal": float(self.goal[i]),
                        "best_vs_bot": (min(times[i]) / self.bot_lap[i]) if times[i] else float("nan"),
                        "distance": float(distance[i]), "clean_distance": float(clean_d[i]),
                        "clean_seconds": float(clean_s[i]), "bot_seconds": bot_s,
                        "completion": float(min(1.0, max(distance[i], 0.0) / self.goal[i])),
                        "clean": float(min(1.0, max(clean_d[i], 0.0) / self.goal[i])),
                        "pace": bot_s / clean_s[i] if clean_s[i] > 0 else float("nan"),
                        "lost": bool(lost[i]), **timing, "offset": self.offset, "start_s": float(s0),
                        "incidents": len(incidents[i]), "incident_s": incidents[i]})
        self.offset = 0.0
        return out

    def close(self) -> None:
        self.env.close()


def drives(g: GridLaps, policy: Policy, k: int = DRIVES, jitter: float = JITTER) -> list[dict]:
    """k drives per track on g: drive 0 from the grid (the same as g.run(policy)), drive d a flying start d/k of the
    lap in, over the same distance (jitter on drives 1.., seed = the drive). Repeating the grid drive with tiny noise
    gave the same result 93.5% of the time (2026-12-03): the car fails at the same corner every time, and never sees
    the road after it. Offsets drive that road, and approach every corner from somewhere else. Rows get "drive"."""
    rows = []
    for d in range(k):
        rows += [r | {"drive": d} for r in g.run(policy, jitter if d else 0.0, seed=d, offset=d / k)]
    return rows


def spots(rows: list[dict], gap: float = SPOT) -> int:
    """Distinct places where control was lost: every incident of every drive, per track, merged within `gap` m along
    the lap (wrapping at the line)."""
    n = 0
    for t in {r["track"] for r in rows}:
        xs = sorted(x for r in rows if r["track"] == t for x in r.get("incident_s", []))
        if not xs:
            continue
        length = Track.load(t).length
        groups = 1 + sum(b - a > gap for a, b in zip(xs, xs[1:]))
        if groups > 1 and xs[0] + length - xs[-1] <= gap:  # the first and last group meet across the line
            groups -= 1
        n += groups
    return n


def summarize_drives(rows: list[dict], split_of: dict[str, str], name: str = "drives") -> dict[str, float]:
    """drives() rows -> the headline metrics per split ("{split}/{name}/..."), over every drive of every track:
    - gap: % faster than the bot (+ = faster, - = slower) over the clean stretches past FLYING_FROM m, pooled:
      100 x (1 - car seconds / bot seconds). The bot's time is its own standing-start race. Only clean road counts,
      so a mistake never enters the gap: read it with clean_rate, never alone (faster usually means riskier).
    - clean_rate: share of drives that went the whole way (the laps, or the cap) without losing control.
    - finish_rate: share of drives that went the whole way, recovered or not.
    - completion: mean share of the way driven.
    - start_delta: seconds behind the bot at START_AT m from the grid (+ = slower), median over the drives that got
      there in control.
    - gap counts the grid drives only (vs the bot's race, as before); gap_flying the flying starts (vs its fastest lap).
    - losses_100km: incidents (losses of control, INCIDENT_GAP m apart) per 100 km driven, every drive: a count, so
      it moves when one corner of a track is fixed, where clean_rate needs the whole track.
    - spots: distinct places where control was lost (spots()), every drive. Caveat: a drive that fails early sees fewer."""
    m: dict[str, float] = {}
    for split in sorted({split_of[r["track"]] for r in rows}):
        sp = [r for r in rows if split_of[r["track"]] == split]
        whole = [r["end"] in ("laps_done", "distance") for r in sp]
        for key, sel in (("gap", [r for r in sp if not r.get("offset", 0.0)]),
                         ("gap_flying", [r for r in sp if r.get("offset", 0.0)])):
            fly = [r for r in sel if np.isfinite(r["flying_seconds"])]
            car, bot = sum(r["flying_seconds"] for r in fly), sum(r["bot_flying_seconds"] for r in fly)
            if sel or key == "gap":
                m[f"{split}/{name}/{key}"] = 100 * (1 - car / bot) if bot > 0 else float("nan")
        km = sum(max(r["distance"], 0.0) for r in sp) / 1000
        if "incidents" in sp[0]:
            m[f"{split}/{name}/losses_100km"] = 100 * sum(r["incidents"] for r in sp) / km if km > 0 else float("nan")
            m[f"{split}/{name}/spots"] = float(spots(sp))
        m[f"{split}/{name}/clean_rate"] = float(np.mean([w and not r["lost"] for w, r in zip(whole, sp)]))
        m[f"{split}/{name}/finish_rate"] = float(np.mean(whole))
        m[f"{split}/{name}/completion"] = float(np.mean([r["completion"] for r in sp]))
        st = [r["start_seconds"] - r["bot_start_seconds"] for r in sp if np.isfinite(r["start_seconds"])
              and not r.get("offset", 0.0)]
        m[f"{split}/{name}/start_delta"] = float(np.median(st)) if st else float("nan")
    return m


def grid_laps(policy: Policy, tracks: list[str], laps: int = 2, cap: float | None = None) -> list[dict]:
    """GridLaps(tracks, laps, cap).run(policy) on workers started for this call."""
    g = GridLaps(tracks, laps, cap)
    try:
        return g.run(policy)
    finally:
        g.close()


def summarize_laps(rows: list[dict], split_of: dict[str, str], name: str = "lap") -> dict[str, float]:
    """grid_laps rows -> metrics per split ("{split}/{name}/..."): completion and clean averaged over tracks (each track
    weighs the same), finished = share of tracks that drove all of it (the laps, or up to the cap), pace pooled =
    total bot seconds / total car seconds over the clean stretches (long clean stretches weigh more, a crash after
    200 m adds little noise)."""
    m: dict[str, float] = {}
    for split in sorted({split_of[r["track"]] for r in rows}):
        sp = [r for r in rows if split_of[r["track"]] == split]
        m[f"{split}/{name}/completion"] = float(np.mean([r["completion"] for r in sp]))
        m[f"{split}/{name}/clean"] = float(np.mean([r["clean"] for r in sp]))
        m[f"{split}/{name}/finished"] = float(np.mean([r["end"] in ("laps_done", "distance") for r in sp]))
        car = sum(r["clean_seconds"] for r in sp if r["clean_seconds"] > 0)
        m[f"{split}/{name}/pace"] = sum(r["bot_seconds"] for r in sp if r["clean_seconds"] > 0) / car if car \
            else float("nan")
    return m


def write_laps(rows: list[dict], path: Path) -> None:
    """GridLaps rows -> CSV (lap times space-separated)."""
    write_results([{k: (" ".join(f"{x:.3f}" for x in v) if k == "lap_times" else
                        " ".join(f"{x:.0f}" for x in v) if k == "incident_s" else
                        _r(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows], path)

