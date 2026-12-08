"""Gymnasium VectorEnv over rlpilot-worker processes: one solo race per worker, each on a fixed track.

- Each env is one worker on one track (see tracks.allocate for spreading workers over tracks by road length).
- Every episode starts from a start drawn by `start_fn` (default: random training starts, see starts.py). Disturbed
  starts run their forced steps inside the reset, so an episode begins at the handover.
- Same-step autoreset: when an env's episode ends, the observation returned for it is already the first of its next
  episode; the last one is in info["final_obs"] (dense [n, DIM], valid where info["_final_obs"]). Per-episode
  statistics are in info["episode_end"] (arrays [n], valid where info["_episode_end"]).
- Ends: a failure (reward.FAILURES) terminates; the time limit, or `max_distance` along the track (eval scenarios),
  truncates.
- `overlap_starts` (evaluation): an env whose episode ended launches its next one while the others keep driving. Its
  reset is sent without waiting for the answer (a race restart takes ~8 ms, several steps of the others), and its
  kick steps run in the others' exchanges. Otherwise every reset holds up every worker. Not gymnasium's autoreset:
  until `driving` is true again, the env's returned observation, reward and action are meaningless.
- No busy-waiting by default (spin_us = client_spin_us = 0: everyone sleeps on a futex). Desktop, 2026-12-05: one run
  goes as fast as with the old 50 / 1000 us spins, and 3 runs at once do 48k steps/s in all instead of 39k (the
  spinning workers took cores from the others). macOS (os_sync_wait_on_address): the old spins are no faster.
"""

from __future__ import annotations

from collections import deque
from typing import Callable

import gymnasium as gym
import numpy as np
from gymnasium.vector import AutoresetMode, VectorEnv

from . import obs as observation
from .client import CMD_NONE, CMD_RESET, CMD_STEP, Client, F
from .controls import HOLD, Controls
from .reward import COMPONENTS, FAILURES, LOST_CAUSES, LOST_COST, TERMINAL, Reward
from .starts import K, Starts, draw, train_kinds, write_launch
from .corners import straight_map
from .tracks import Track, TrackTable, race_for

ENDS = FAILURES + ("time_limit", "distance")  # end codes of info["episode_end"]["end"]
START_RETRIES = 4  # new draws for a start whose first observation isn't finite (rare launches); then the grid
REF_SPEED = 40.0   # m/s: progress_units="bot_seconds" pays a metre at this bot speed like a metre (the bot averages
                   # 39.3 m/s over the training road), so the costs keep their size against progress
# resets before a worker is replaced by a fresh process (Client.respawn): the engine keeps ~0.18 MB per in-process race
# restart. At 2000 (the default until 2026-12-08), a worker grew to ~400 MB: 3 runs at once (402 workers, training and
# eval) filled the desktop's 26 GB at ~22M steps. At 100: workers under 50 MB, a respawn 0.15 s, no visible cost in
# steps/s. train.py sets it (--recycle-resets) before any env is built, the eval's included.
RECYCLE_RESETS = 100
NEAR_START = 50.0  # m: an episode that fails without ever getting this far down the road led nowhere (start too hard?)


class RacingEnv(VectorEnv):
    metadata = {"autoreset_mode": AutoresetMode.SAME_STEP}

    def __init__(self, tracks: list[str], episode_seconds: float = 30.0, max_distance: float | np.ndarray | None = None,
                 start_fn: Callable[[np.ndarray], Starts] | None = None,
                 retry_fn: Callable[[np.ndarray, int], Starts] | None = None, seed: int = 0, frame_skip: int = 2,
                 spin_us: int = 0, recycle_resets: int | None = None, run_dir=None, overlap_starts: bool = False,
                 lost_cost: float = LOST_COST, best_only_progress: bool = False, terminal: float = TERMINAL,
                 lost_causes: tuple[str, ...] = LOST_CAUSES, progress_units: str = "metres", wall_cost: float = 0.0,
                 offroad_cost: float = 0.0, width_bonus: float = 0.0, line_bonus: float = 0.0,
                 weave_cost: float = 0.0, stuck_cost: float = 0.0, crashed_share: float = 0.0,
                 idle_cost: float = 0.0, wrong_way_cost: float = 0.0, heading_potential: float = 0.0,
                 heading_pure: bool = True, heading_best: float = 0.0, gamma: float = 0.995,
                 mistake_share: float = 0.0, mistake_back: tuple[float, float] = (50.0, 400.0),
                 mistake_memory: int = 32, mistake_scrape_weight: float = 1.0, client_spin_us: int = 0,
                 slow_share: float = 0.0, slow_back: tuple[float, float] = (50.0, 250.0), slow_bin: float = 25.0,
                 slow_halflife: float = 20000.0):
        """tracks: one per worker. start_fn(env indices) -> their next Starts (default: random training starts).
        retry_fn(env indices, attempt) -> replacements for starts whose first observation wasn't finite (default: new
        random starts, then the grid). max_distance: one for all envs, or an array [n] the caller may update
        between episodes (the eval's corner scenarios each have their own). lost_cost, best_only_progress, terminal,
        lost_causes, wall_cost, offroad_cost, width_bonus, line_bonus (on the bot's line), weave_cost, stuck_cost, idle_cost, wrong_way_cost, heading_potential, heading_pure, heading_best, gamma: see reward.py. crashed_share: see
        starts.train_kinds. mistake_share: share of the random starts placed mistake_back m (uniform) before a
        place where the policy lost control on that track lately (the last mistake_memory onsets, from grid, nominal,
        mild and perturbed starts: crashed and disturbed ones begin out of control or get kicked); the start's kind is
        drawn as usual, only its place changes. 0 = off (the random stream is then the same as before).
        mistake_scrape_weight: a remembered spot is picked with probability proportional to its weight: 1 for a spin
        or an off (backwards, far off), this for a wall contact alone (a contact that turns into a spin within the
        same 100 m is upgraded to 1). 1 = every onset alike (the 2026-12-03 behaviour, same random stream). progress_units: "metres", or "bot_seconds": each metre pays REF_SPEED / the bot's speed
        there, so a second at the bot's pace pays the same everywhere (and a metre at REF_SPEED as much as in metres).
        slow_share: share of the random starts (not on the grid, not already moved by mistake_share) placed slow_back m
        (uniform) before a stretch of road where the policy loses time lately: _slow_weights. 0 = off (the random
        stream is then the same as before). slow_bin: m per stretch; slow_halflife: env steps (vector steps) over which
        the time measured halves its weight, so the weights follow the current policy."""
        self.track_names = sorted(set(tracks))
        self.table = TrackTable([Track.load(t) for t in self.track_names])
        self.track = np.array([self.track_names.index(t) for t in tracks], np.int64)  # per env, index in track_names
        self.num_envs = n = len(tracks)
        self.dt = 0.02 * frame_skip
        self.max_steps = int(round(episode_seconds / self.dt))
        self.max_distance = max_distance
        self.recycle_resets = RECYCLE_RESETS if recycle_resets is None else recycle_resets
        self.overlap_starts = overlap_starts
        self.start_fn = start_fn or self._random_starts
        self.retry_fn = retry_fn or self._random_retry
        self._rng = np.random.default_rng(seed)
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, (observation.DIM,), np.float32)
        # steer change and pedal in [-1, 1]; shift choice 0 / 1 / 2 = down / hold / up
        self.single_action_space = gym.spaces.Box(np.array([-1, -1, 0], np.float32), np.array([1, 1, 2], np.float32))
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, n)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, n)

        self.client = Client([race_for(t) for t in tracks], frame_skip, spin_us, run_dir, client_spin_us=client_spin_us)
        self._raw = self.client.obs[:, 0]  # [n, OBS_DIM] view on shared memory
        self._act = self.client.act[:, 0]
        self._last_raw = np.zeros_like(self._raw)  # each env's last finite state
        self._cmds = np.full(n, CMD_STEP, np.uint32)
        self._sim_failed = np.zeros(n, bool)
        self.controls = Controls(n)
        if progress_units not in ("metres", "bot_seconds"):
            raise ValueError(f"progress_units: metres or bot_seconds, not {progress_units!r}")
        weight = self._bot_second_weight if progress_units == "bot_seconds" else None
        # 1 on a long straight, per grid cell, all tracks end to end like self.table (corners.straight_map)
        self._straight = np.concatenate([straight_map(t) for t in self.table.tracks])
        self.reward = Reward(n, self.dt, lost_cost, best_only_progress, terminal, lost_causes, weight, wall_cost,
                             offroad_cost, width_bonus, line_bonus, self._bot_offset, weave_cost, self._on_straight,
                             stuck_cost, idle_cost, wrong_way_cost, heading_potential, heading_pure, heading_best,
                             gamma)
        self.crashed_share = crashed_share
        self.mistake_share, self.mistake_back = mistake_share, tuple(mistake_back)
        self._spots = [deque(maxlen=mistake_memory) for _ in self.track_names]  # per track: [m from the line, weight]
        self.mistake_scrape_weight = mistake_scrape_weight
        self._spot_last: list = [None] * n  # per env: its episode's latest entry (upgraded if the scrape turns serious)
        self._spot_kind = np.isin(np.arange(len(K)), [K[k] for k in ("grid", "nominal", "mild", "perturbed")])
        self.spot_starts = self.slow_starts = self.random_starts = 0  # counters (train.py logs their ratios)
        # --slow-share: per stretch of slow_bin m, all tracks end to end, the policy's seconds through it and the bot's
        # seconds for the same metres (decayed by slow_halflife), from in-control driving (_slow_record)
        self.slow_share, self.slow_back, self.slow_bin = slow_share, tuple(slow_back), slow_bin
        bins = np.ceil(self.table.length / slow_bin).astype(np.int64)
        self._slow_off = np.concatenate([[0], np.cumsum(bins)])  # track i's stretches: _slow_off[i]:_slow_off[i + 1]
        self._slow_car, self._slow_bot = np.zeros(self._slow_off[-1]), np.zeros(self._slow_off[-1])
        self._slow_decay = 0.5 ** (1.0 / slow_halflife)
        self._spot_at = np.full(n, -np.inf)  # m into the episode of its last remembered onset (one per 100 m: a spin
                                             # scraping a wall is one mistake, not six)
        self.starts = draw(np.zeros(n, np.int64), self.track, np.zeros(n), self.table, self._rng)  # current, per env
        self.start_retries = 0
        # per-episode accumulators
        self._ret = np.zeros(n)
        self._len = np.zeros(n, np.int64)
        # sim time at the episode's start: its length is the sim's clock, not steps x dt (the engine calls the robots
        # every 0.020 or 0.022 s, float rounding of its 0.002 s physics steps: a step lasts 0.040-0.044 s)
        self._t0 = np.zeros(n)
        self._comp = np.zeros((len(COMPONENTS), n))
        self._shifts = np.zeros(n, np.int64)
        self._refused = np.zeros(n, np.int64)
        self._off_steps = np.zeros(n, np.int64)
        self._speed = np.zeros(n)
        self._ever_off = np.zeros(n, bool)     # all four wheels off the road at some point
        self._lost = np.zeros(n, bool)         # lost control at some point: hit something, faced backwards, far off
        self._lost_first = np.full(n, -1)      # the first of LOST_CAUSES seen (-1 = none)
        self._lost_count = np.zeros((len(LOST_CAUSES), n), np.int64)  # times each was entered (not at the launch)
        self._damage = np.zeros(n)
        # where control was first lost (m into the episode, m from the start line, speed) and last entered (m into it)
        self._lost_at, self._lost_s, self._lost_speed, self._last_lost_at = (np.full(n, np.nan) for _ in range(4))
        # damage by source (reward.py): walls, or the ground (a scrape: bottoming out, a kerb, a landing)
        self._wall_dmg, self._ground_dmg = np.zeros(n), np.zeros(n)
        self._ground_at, self._ground_off = np.full(n, np.nan), np.full(n, np.nan)  # first ground hit: m in, wheels off
        # overlap_starts: envs waiting for their launch, launched but not answered yet, forced steps left of their kick,
        # retries of their launch
        self._pending = np.zeros(n, bool)
        self._in_flight = np.zeros(n, bool)
        self._kick_left = np.zeros(n, np.int64)
        self._attempt = np.zeros(n, np.int64)
        self._next = self.starts[np.arange(n)]  # the start each pending env launches next (valid where _queued)
        self._queued = np.zeros(n, bool)
        # envs whose episode began in the last reset() / step() (a stateful policy forgets its memory there)
        self.began = np.zeros(n, bool)
        # obs.HISTORY: the car's HISTORY_SOURCES 1, 2, ... steps ago, per env; _fresh: episode just began (its past
        # is filled with its first state at the next observation)
        depth = max(observation.HISTORY, default=0)
        self._hist = np.zeros((n, depth, len(observation.HIST_IDX)), np.float32) if depth else None
        self._hist_now = np.zeros((n, len(observation.HIST_IDX)), np.float32)
        self._fresh = np.ones(n, bool)

    @property
    def driving(self) -> np.ndarray:
        """[n] bool: envs in an episode, driven by the actions (overlap_starts: false while an env is launching)."""
        return ~self._pending & ~self._in_flight & (self._kick_left == 0)

    def _settle(self) -> None:
        """Wait for the launches still in flight (before anything synchronous: a reset, closing)."""
        if self._in_flight.any():
            self.client.wait(np.where(self._in_flight, CMD_RESET, CMD_NONE).astype(np.uint32))
            self._overlap_landed(np.flatnonzero(self._in_flight), np.zeros(0, np.int64))

    # ---- starts ----

    def _random_starts(self, idx: np.ndarray) -> Starts:
        s = self._rng.uniform(0, self.table.length[self.track[idx]])
        kinds = train_kinds(len(idx), self._rng, self.crashed_share)
        moved = np.zeros(len(idx), bool)
        if self.mistake_share > 0:
            s, moved = self._at_spots(idx, kinds, s)
        if self.slow_share > 0:
            s = self._at_slow(idx, kinds, s, moved)
        if self.mistake_share > 0 or self.slow_share > 0:
            self.random_starts += len(idx)
        return draw(kinds, self.track[idx], s, self.table, self._rng)

    def _at_spots(self, idx: np.ndarray, kinds: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """--mistake-share: move a share of the starts to mistake_back m before a remembered loss of control on
        their track (grid starts stay on the grid; a track with none remembered yet keeps its uniform s). Returns the
        new s and which starts moved."""
        pick = self._rng.random(len(idx)) < self.mistake_share
        back = self._rng.uniform(*self.mistake_back, len(idx))
        s, moved = s.copy(), np.zeros(len(idx), bool)
        for j, e in enumerate(idx):
            spots = self._spots[self.track[e]]
            if pick[j] and spots and kinds[j] != K["grid"]:
                moved[j] = True
                if self.mistake_scrape_weight == 1.0:
                    k = int(self._rng.integers(len(spots)))
                else:  # --mistake-scrape-weight: spins and offs first
                    w = np.array([x[1] for x in spots])
                    k = int(self._rng.choice(len(spots), p=w / w.sum()))
                s[j] = spots[k][0] - back[j]
                self.spot_starts += 1
        return s, moved

    def slow_weights(self, track: int) -> np.ndarray:
        """--slow-share: per stretch of `track`, the seconds the policy loses there beyond its own pace against the
        bot on the rest of the track: max(car - R x bot, 0), R = the track's car / bot seconds. The agent is faster
        than the bot on most of the road, so this picks where it does worst relative to itself, not merely where it's
        slower than the bot. Stretches measured over less than 0.5 bot-seconds (in all, decayed) count 0."""
        car, bot = (a[self._slow_off[track]:self._slow_off[track + 1]] for a in (self._slow_car, self._slow_bot))
        if bot.sum() <= 0:
            return np.zeros_like(bot)
        excess = car - car.sum() / bot.sum() * bot
        return np.where(bot >= 0.5, np.maximum(excess, 0.0), 0.0)

    def _at_slow(self, idx: np.ndarray, kinds: np.ndarray, s: np.ndarray, moved: np.ndarray) -> np.ndarray:
        """--slow-share: move a share of the starts (not grid ones, not ones already at a mistake spot) to slow_back
        m before a stretch picked with probability proportional to slow_weights; a track with no weight yet keeps
        its uniform s."""
        pick = self._rng.random(len(idx)) < self.slow_share
        back = self._rng.uniform(*self.slow_back, len(idx))
        at = self._rng.random(len(idx))  # where in the stretch
        s = s.copy()
        for j, e in enumerate(idx):
            if not pick[j] or moved[j] or kinds[j] == K["grid"]:
                continue
            w = self.slow_weights(int(self.track[e]))
            if w.sum() <= 0:
                continue
            b = int(self._rng.choice(len(w), p=w / w.sum()))
            s[j] = (b + at[j]) * self.slow_bin - back[j]
            self.slow_starts += 1
        return s

    def _slow_record(self, raw: np.ndarray, on: np.ndarray, progress: np.ndarray) -> None:
        """--slow-share, each step: the seconds of in-control driving (no loss of control yet this episode, past the
        first 150 m of the episode, a start that isn't crashed or disturbed) and the bot's seconds for the same
        metres, added to the stretch the car is in."""
        self._slow_car *= self._slow_decay
        self._slow_bot *= self._slow_decay
        ok = on & ~self._lost & (self.reward.raced >= 150.0) & self._spot_kind[self.starts.kind] & (progress > 0)
        e = np.flatnonzero(ok)
        if not len(e):
            return
        s = np.mod(raw[e, F["dist_from_start"]].astype(np.float64), self.table.length[self.track[e]])
        v_bot = self.table.at(self.track[e], s[:, None], "bot_speed")[:, 0]
        b = self._slow_off[self.track[e]] + np.minimum((s // self.slow_bin).astype(np.int64),
                                                       self._slow_off[self.track[e] + 1] - self._slow_off[self.track[e]] - 1)
        np.add.at(self._slow_car, b, self.dt)
        np.add.at(self._slow_bot, b, progress[e] / np.maximum(v_bot, 5.0))

    def _random_retry(self, idx: np.ndarray, attempt: int) -> Starts:
        """Rare launches come back non-finite (probably a car corner placed past a barrier): redraw, then the grid."""
        starts = self._random_starts(idx)
        if attempt == START_RETRIES - 1:
            starts.kind[:], starts.kick_steps[:] = K["grid"], 0
        return starts

    def _start(self, idx: np.ndarray) -> None:
        """Start envs idx's next episodes: launch (reset, or respawn a worker due for recycling), kick, check."""
        starts = self.start_fn(idx)
        todo = np.arange(len(idx))  # rows of idx / starts still to (re)launch
        for attempt in range(START_RETRIES + 1):
            envs = idx[todo]
            launch = self._act[envs].copy()
            write_launch(starts[todo], self.track[envs], self.table, launch)
            self._act[envs] = launch
            due = envs[self.client.resets_since_spawn[envs] >= self.recycle_resets]
            self._cmds[:] = CMD_NONE
            self._cmds[envs] = CMD_RESET
            self._cmds[due] = CMD_NONE
            for i in due:
                self.client.respawn(int(i))
            if len(due) < len(envs):
                self.client.exchange(self._cmds)
            self.controls.reset(envs, self._raw)
            self._kick(envs, starts[todo])
            bad = ~np.isfinite(self._raw[envs]).all(axis=1)
            if not bad.any():
                break
            if attempt == START_RETRIES:
                raise RuntimeError(f"non-finite first observations after {START_RETRIES} retries: envs {envs[bad].tolist()}")
            self.start_retries += int(bad.sum())
            todo = todo[bad]
            redraw = self.retry_fn(idx[todo], attempt)
            for f, v in redraw.to_columns().items():
                getattr(starts, f)[todo] = v
        for f, v in starts.to_columns().items():
            getattr(self.starts, f)[idx] = v
        self._begin(idx)

    def _begin(self, idx: np.ndarray) -> None:
        """Envs idx are launched (and kicked): their episode starts at the current state."""
        self.began[idx] = True
        self._fresh[idx] = True
        self.reward.reset(idx, self._raw)
        self._last_raw[idx] = self._raw[idx]
        self._ret[idx] = self._len[idx] = self._comp[:, idx] = 0
        self._t0[idx] = self._raw[idx, F["time"]]
        self._shifts[idx] = self._refused[idx] = self._off_steps[idx] = self._speed[idx] = 0
        self._ever_off[idx] = self._lost[idx] = False
        self._spot_at[idx] = -np.inf
        for e in idx:
            self._spot_last[e] = None
        self._lost_first[idx], self._lost_count[:, idx], self._damage[idx] = -1, 0, 0
        self._lost_at[idx] = self._lost_s[idx] = self._lost_speed[idx] = self._last_lost_at[idx] = np.nan
        self._wall_dmg[idx] = self._ground_dmg[idx] = 0
        self._ground_at[idx] = self._ground_off[idx] = np.nan

    def seconds(self, raw: np.ndarray | None = None) -> np.ndarray:
        """[n] sim seconds since each episode started (steps x dt where the clock isn't finite, e.g. a sim error)."""
        t = (self._raw if raw is None else raw)[:, F["time"]] - self._t0
        return np.where(np.isfinite(t) & (t >= 0), t, self._len * self.dt)

    def _kick(self, envs: np.ndarray, starts: Starts) -> None:
        """Forced actions of disturbed starts, stepped inside the reset (no reward, no observation)."""
        steps = starts.kick_steps
        action = np.zeros((self.num_envs, 3), np.float32)
        action[:, 2] = HOLD
        action[envs, 0], action[envs, 1] = starts.kick_steer, starts.kick_pedal
        for k in range(int(steps.max(initial=0))):
            on = np.zeros(self.num_envs, bool)
            on[envs[steps > k]] = True
            self.controls.apply(action, self._raw, self._act, active=on)
            self.client.exchange(np.where(on, CMD_STEP, CMD_NONE).astype(np.uint32))

    def _overlap_launch(self, on: np.ndarray, cmds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """overlap_starts, before the exchange: pending envs get their launch and a RESET, sent right away (answered
        later), kicking envs their forced action and a STEP in `cmds`. Returns (landed, kicked) env indices: the
        launches answered since the last step, and the envs kicked in this one."""
        n = self.num_envs
        kicked = np.flatnonzero(on & (self._kick_left > 0))
        if len(kicked):
            action = np.zeros((n, 3), np.float32)
            action[:, 0], action[:, 1], action[:, 2] = self.starts.kick_steer, self.starts.kick_pedal, HOLD
            k = np.zeros(n, bool)
            k[kicked] = True
            self.controls.apply(action, self._raw, self._act, active=k)
            cmds[kicked] = CMD_STEP
        launched = np.flatnonzero(on & self._pending)
        if len(launched):
            fresh = launched[~self._queued[launched]]  # retries already have their start
            if len(fresh):
                for f, v in self.start_fn(fresh).to_columns().items():
                    getattr(self._next, f)[fresh] = v
            self._queued[launched] = False
            starts = self._next[launched]
            for f, v in starts.to_columns().items():
                getattr(self.starts, f)[launched] = v
            launch = self._act[launched].copy()
            write_launch(starts, self.track[launched], self.table, launch)
            self._act[launched] = launch
            self._pending[launched] = False
            due = launched[self.client.resets_since_spawn[launched] >= self.recycle_resets]
            for i in due:
                self.client.respawn(int(i))  # rare: blocks, and comes back launched
            send = np.setdiff1d(launched, due)
            reset = np.full(self.num_envs, CMD_NONE, np.uint32)
            reset[send] = CMD_RESET
            self.client.send(reset)
            self._in_flight[send] = True
            landed = due
        else:
            landed = np.zeros(0, np.int64)
        return landed, kicked

    def _overlap_landed(self, launched: np.ndarray, kicked: np.ndarray) -> None:
        """overlap_starts, after the exchange: launches answered by now land and start their kick, and envs done
        launching begin their episode, or retry if their state isn't finite (as in _start)."""
        fl = np.flatnonzero(self._in_flight)
        if len(fl):
            done = fl[np.array([self.client.answered(int(i)) for i in fl], bool)]
            self._in_flight[done] = False
            launched = np.union1d(launched, done)
        if len(launched):
            self.controls.reset(launched, self._raw)
            self._kick_left[launched] = self.starts.kick_steps[launched]
        self._kick_left[kicked] -= 1
        ready = np.concatenate([launched, kicked])
        ready = ready[self._kick_left[ready] == 0]
        if not len(ready):
            return
        bad = ~np.isfinite(self._raw[ready]).all(axis=1)
        if bad.any():
            b = ready[bad]
            if (self._attempt[b] >= START_RETRIES).any():
                raise RuntimeError(f"non-finite first observations after {START_RETRIES} retries: envs {b.tolist()}")
            self.start_retries += len(b)
            for a in np.unique(self._attempt[b]):  # retry_fn takes one attempt number per call
                envs = b[self._attempt[b] == a]
                for f, v in self.retry_fn(envs, int(a)).to_columns().items():
                    getattr(self._next, f)[envs] = v
            self._attempt[b] += 1
            self._pending[b] = self._queued[b] = True  # relaunched at the next step
        good = ready[~bad]
        self._attempt[good] = 0
        self._begin(good)

    # ---- gymnasium API ----

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.began[:] = False
        self._settle()
        self._pending[:], self._kick_left[:] = False, 0
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._start(np.arange(self.num_envs))
        return self._observe(), {}

    def _observe(self) -> np.ndarray:
        if self._hist is None:
            return observation.observe(self._raw, self.track, self.controls, self.table)
        obs = observation.observe(self._raw, self.track, self.controls, self.table, self._hist)
        self._hist_now = obs[:, observation.HIST_IDX]  # this state's values: pushed into the past at the next step
        fresh = np.flatnonzero(self._fresh)
        if len(fresh):  # an episode's first state: no past yet, so the past reads as this state
            self._hist[fresh] = self._hist_now[fresh, None, :]
            obs[fresh, observation.CAR_BASE:observation.CAR_DIM] = np.tile(self._hist_now[fresh],
                                                                           len(observation.HISTORY))
            self._fresh[fresh] = False
        return obs

    def step(self, actions, active: np.ndarray | None = None):
        """actions [n, 3]. active [n] bool (default all): envs left out aren't simulated and can't end; their returned
        observation and reward are meaningless (evaluation pauses envs that have run out of scenarios)."""
        n = self.num_envs
        self.began[:] = False
        if self._hist is not None:  # the state the actions were chosen in becomes the past
            self._hist[:, 1:] = self._hist[:, :-1]
            self._hist[:, 0] = self._hist_now
        asked = np.ones(n, bool) if active is None else np.asarray(active, bool)
        on = asked & self.driving  # simulated and driven by the actions
        cmds = np.where(on, CMD_STEP, CMD_NONE).astype(np.uint32)
        if self.overlap_starts:  # first: the kick's controls.apply would overwrite this step's shift flags
            landed, kicked = self._overlap_launch(asked & ~on, cmds)
        self.controls.apply(np.asarray(actions, np.float32).reshape(n, 3), self._raw, self._act, on)
        self.client.exchange(cmds)
        if self.overlap_starts:
            self._overlap_landed(landed, kicked)
        bad = ~np.isfinite(self._raw).all(axis=1) & on
        if bad.any():
            self._sim_error(np.flatnonzero(bad))
        raw = self._raw
        raced_before = self.reward.raced.copy() if self.slow_share > 0 else None

        reward, terminated, reason = self.reward.step(raw, on)
        if self._sim_failed.any():  # no reward, no penalty: the episode just ends, on its last finite state
            f = self._sim_failed
            reward[f], self.reward.components[:, f] = 0.0, 0.0
            terminated |= f
            reason[f] = FAILURES.index("sim_error")
            self._sim_failed[:] = False
        off = raw[:, F["wheels_off"]] >= 4
        lost = self.reward.lost.any(axis=0)  # the reward's tests (reward.lost_states), so both agree
        self._ret += reward * on
        self._len += on
        self._comp += self.reward.components * on
        self._shifts += self.controls.shifted
        self._refused += self.controls.refused
        self._off_steps += off & on
        self._speed += raw[:, F["speed_x"]] * on
        self._ever_off |= off & on
        first = lost & on & (self._lost_first < 0)
        self._lost_first[first] = self.reward.lost[:, first].argmax(axis=0)
        self._lost_at[first], self._lost_s[first] = self.reward.raced[first], raw[first, F["dist_from_start"]]
        self._lost_speed[first] = raw[first, F["speed_x"]]
        entered = (self.reward.onset.any(axis=0) | first) & on
        self._wall_dmg += np.where(self.reward.wall_hit, self.reward.d_damage, 0)
        self._ground_dmg += np.where(self.reward.ground_hit, self.reward.d_damage, 0)
        g = self.reward.ground_hit & np.isnan(self._ground_at)
        self._ground_at[g], self._ground_off[g] = self.reward.raced[g], raw[g, F["wheels_off"]]
        self._last_lost_at[entered] = self.reward.raced[entered]
        if self.mistake_share > 0:  # remember where the policy lost control (not the launch's own state)
            serious = self.reward.onset[1:].any(axis=0)  # backwards or far off (LOST_CAUSES[0] = contact)
            for e in np.flatnonzero(self.reward.onset.any(axis=0) & on & self._spot_kind[self.starts.kind]):
                w = 1.0 if serious[e] else self.mistake_scrape_weight
                if self.reward.raced[e] - self._spot_at[e] >= 100.0:
                    entry = [float(raw[e, F["dist_from_start"]]), w]
                    self._spots[self.track[e]].append(entry)
                    self._spot_last[e], self._spot_at[e] = entry, self.reward.raced[e]
                elif self._spot_last[e] is not None:  # the same mistake getting worse: a scrape that became a spin
                    self._spot_last[e][1] = max(self._spot_last[e][1], w)
        if self.slow_share > 0:  # before this step's loss is added: the step that lost control doesn't count
            self._slow_record(raw, on & ~lost, self.reward.raced - raced_before)
        self._lost |= lost & on
        self._lost_count += self.reward.onset
        self._damage += self.reward.d_damage

        truncated = self._len >= self.max_steps
        if self.max_distance is not None:
            truncated |= self.reward.raced >= self.max_distance
        truncated &= on & ~terminated
        obs = self._observe()
        done = terminated | truncated
        self._last_raw[on] = raw[on]
        if not done.any():
            return obs, reward, terminated, truncated, {}

        idx = np.flatnonzero(done)
        end = np.where(terminated, reason, np.where(self._len >= self.max_steps, ENDS.index("time_limit"), ENDS.index("distance")))
        steps = np.maximum(self._len, 1)
        at_end = lambda v: np.where(done, v, 0)
        stats = {
            "return": at_end(self._ret), "steps": at_end(self._len), "seconds": at_end(self.seconds(raw)),
            "distance": at_end(self.reward.raced), "end": np.where(done, end, -1), "kind": at_end(self.starts.kind),
            "start_yaw": at_end(self.starts.yaw),
            "track": at_end(self.track), "failed_near_start": at_end(terminated & (self.reward.best < NEAR_START)),
            "shifts_per_min": at_end(self._shifts / (steps * self.dt / 60)), "refused_shifts": at_end(self._refused),
            "offroad_frac": at_end(self._off_steps / steps), "mean_speed": at_end(self._speed / steps),
            "ever_off": at_end(self._ever_off), "lost_control": at_end(self._lost),
            "lost_first": np.where(done, self._lost_first, -1), "damage": at_end(self._damage),
            "lost_at": at_end(self._lost_at), "lost_s": at_end(self._lost_s), "lost_speed": at_end(self._lost_speed),
            "last_lost_at": at_end(self._last_lost_at), "peak": at_end(self.reward.peak),
            "wall_damage": at_end(self._wall_dmg), "ground_damage": at_end(self._ground_dmg),
            "ground_at": at_end(self._ground_at), "ground_off": at_end(self._ground_off),
            "scraped": at_end(np.isfinite(self._ground_at)),
            # the car at the end (a failure: where and how it got stuck)
            "end_speed": at_end(raw[:, F["speed_x"]]), "end_angle": at_end(raw[:, F["angle"]]),
            "end_offset": at_end(raw[:, F["to_middle"]]), "end_wheels_off": at_end(raw[:, F["wheels_off"]]),
        } | {f"lost_{c}": at_end(self._lost_count[i]) for i, c in enumerate(LOST_CAUSES)} \
          | {f"reward_{c}": at_end(self._comp[i]) for i, c in enumerate(COMPONENTS)}
        info = {"final_obs": obs.copy(), "_final_obs": done.copy(), "episode_end": stats, "_episode_end": done.copy()}
        if self.overlap_starts:
            self._pending[idx] = True  # launched during the next steps
        else:
            self._start(idx)
            obs[idx] = self._observe()[idx]
        return obs, reward, terminated, truncated, info

    def _bot_offset(self, raw: np.ndarray) -> np.ndarray:
        """The bot's offset from the middle (to_middle's sign) where each car is on its track."""
        return self.table.at(self.track, raw[:, F["dist_from_start"]].astype(np.float64)[:, None], "bot_offset")[:, 0]

    def _on_straight(self, raw: np.ndarray) -> np.ndarray:
        """[n] 1.0 where each car is on a long straight (corners.straight_map), else 0.0."""
        s = np.nan_to_num(raw[:, F["dist_from_start"]].astype(np.float64)) / self.table.spacing[self.track]
        cell = np.mod(np.floor(s).astype(np.int64), self.table.cells[self.track])
        return self._straight[self.table.offset[self.track] + cell]

    def on_straight(self) -> np.ndarray:
        """[n] 1.0 where each car is on a long straight now (the last observation), else 0.0."""
        return self._on_straight(self._raw)

    def _bot_second_weight(self, raw: np.ndarray) -> np.ndarray:
        v = self.table.at(self.track, raw[:, F["dist_from_start"]].astype(np.float64)[:, None], "bot_speed")[:, 0]
        return REF_SPEED / np.maximum(v, 5.0)

    def _sim_error(self, idx: np.ndarray) -> None:
        """Envs idx came back from a step with a non-finite state (v1 saw a NaN position mid-episode, about once per
        100M steps). The episode ends on its last finite state with no reward, and the worker is replaced."""
        for i in idx:
            print(f"rlpilot: non-finite engine state, env {i} on {self.client.races[i]} after {self._len[i]} steps: "
                  "episode ended, worker replaced", flush=True)
        self._raw[idx] = self._last_raw[idx]
        self._sim_failed[idx] = True
        self.client.resets_since_spawn[idx] = self.recycle_resets  # respawn at the coming start

    def close_extras(self, **kwargs):
        self._settle()
        self.client.close()
