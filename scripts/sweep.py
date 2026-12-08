"""The sweep: tests of training variants (the reward, then the steering noise), 3 seeds each (the default for any comparison: one run's result moves by
~0.055 in validation nominal survival from seed to seed), one after the other on this machine. 3M-step runs follow a
10M learning-rate schedule; --steps 10000000 runs a full 10M schedule with an eval every 2M. Seed-major: every variant's seed 1, then every seed 2, ..., so a sweep stopped early still
covers every variant. Resumable: a run whose final eval CSV exists is skipped, so rerunning the command continues.

    caffeinate -i uv run python scripts/sweep.py                  # the whole sweep (~8.5 min per run)
    uv run python scripts/sweep.py --dry-run                      # list the runs and their commands
    caffeinate -i uv run python scripts/sweep.py --only base --seeds 1 --steps 10000000   # one 10M run
    uv run python scripts/analysis/sweep_report.py [--steps 10000000]      # the results, per variant over seeds

Runs are runs/sw-<variant>__<seed>__<time>/ (3M) or runs/sw<N>m-<variant>__<seed>__<time>/; each run's output goes to
runs/sweep/<prefix>-<variant>-s<seed>.log (3M: <variant>-s<seed>.log) and one line per finished run to
runs/sweep/status.tsv. Every variant spells out every reward argument, so the sweep doesn't
depend on train.py's defaults.

On a terminal, each run's header is followed by train.py's progress bar (live for the current run, kept with its final
numbers for the finished ones); the log gets the whole output. The sweep's end time comes from the runs it timed.

--parallel N runs N trainings at once (in the same seed-major order: a slot that frees takes the next run; runs start
one at a time, each once the previous one's workers are up). One run
leaves most of the machine idle (the rollout is a serial loop: the policy, then the sim, then Python; the update leaves
the workers asleep): on the desktop (8 cores / 16 threads, training only, no spinning waits), one run does ~20k
steps/s, 3 at once 58k in all (2026-12-05, CUDA-graph update; 48k before it). Results don't depend on it: each run steps its workers in
lockstep and the engine is deterministic. Each run needs ~4-5 GB of RAM (its 48 training workers, the eval's ~90 kept
up, ~25 MB each, and the trainer itself), so mind the RAM before going past 3-4.
With --parallel, the terminal shows one live line per running run.
"""

import argparse
import codecs
import glob
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

STEPS, ANNEAL = 3_000_000, 10_000_000  # the default run: a 10M run's first 3M
LONG_EVAL_EVERY = 2_000_000  # runs longer than STEPS are evaluated this often (3M runs: once, at the end)
SEEDS = (1, 2, 3)

# The phase-1 reward: 0.1 per metre (signed), damage 0.001 per point, -10 on failure, no control cost, gamma 0.995.
# Training's steering noise doesn't depend on the speed, and the std is one number for every state (--no-learned-std,
# while train.py now learns it per state): the setup these sweeps' "base" runs were made with.
BASE = {
    "lost-control-cost": 0.0,
    "best-only-progress": False,
    "terminal": 10.0,
    "gamma": 0.995,
    "progress-units": "metres",
    "lost-control-causes": ("contact", "backwards", "far_off"),
    "steer-noise-power": 0.0,
    "steer-noise-speed": 20.0,
    "steer-noise-floor": 0.1,
    "learned-std": False,
    "obs-height": "none",
    "gearbox": "manual",
    "gae-lambda": 0.95,
    "fixed-gear-inputs": False,
    "pedal-std-floor": 0.0,
    "steer-std-floor": 0.0,
    "steer-noise-straight": 0.0,
    "weave-cost": 0.0,
    "stuck-cost": 0.0,
    "idle-cost": 0.0,
    "wrong-way-cost": 0.0,
    "crashed-share": 0.0,
    "mistake-share": 0.0,
    "std-max": 0.0,
    "noise-beta": 0.0,
    "noise-dims": ("pedal",),
    "wall-cost": 0.0,
    "offroad-cost": 0.0,
    "width-bonus": 0.0,
    "width-fade": 0,
    "auto-upshift": 0.92,
}

VARIANTS = {
    # the reference, and the noise between seeds
    "base": {},
    # control-3m split in two: the cost alone, best-only progress alone, both (control-3m again)
    "cost2": {"lost-control-cost": 2.0},
    "best": {"best-only-progress": True},
    "best-cost2": {"best-only-progress": True, "lost-control-cost": 2.0},
    # the cost's size
    "cost0.5": {"lost-control-cost": 0.5},
    "cost1": {"lost-control-cost": 1.0},
    # giving up made dearer: the failure is 10 s away, so -10 is worth ~-2.9 at gamma 0.995. A bigger terminal, or a
    # longer horizon (gamma 0.998: -10 worth ~-6.1), alone and with the cost
    "t20": {"terminal": 20.0},
    "cost1-t20": {"lost-control-cost": 1.0, "terminal": 20.0},
    "cost2-t20": {"lost-control-cost": 2.0, "terminal": 20.0},
    "g998": {"gamma": 0.998},
    "cost2-g998": {"lost-control-cost": 2.0, "gamma": 0.998},
    # facing backwards uncharged: crashed starts froze facing backwards, and a turn round can cross 90 degrees often
    "cost2-nobackwards": {
        "lost-control-cost": 2.0,
        "lost-control-causes": ("contact", "far_off"),
    },
    # progress in the bot's seconds (the next planned test), alone and with a cost
    "botsec": {"progress-units": "bot_seconds"},
    "botsec-cost1": {"progress-units": "bot_seconds", "lost-control-cost": 1.0},
    # the sweep's lead (botsec-cost1) with best-only progress, which raised crashed completion on its own
    "botsec-best-cost1": {
        "progress-units": "bot_seconds",
        "best-only-progress": True,
        "lost-control-cost": 1.0,
    },
    # steering noise that shrinks with speed above 20 m/s (std x 20 / v, or x (20 / v)^2, never below x 0.1): is the noise at speed what
    # holds the steering back? The steering's rate is unchanged
    "steernoise-v1": {"steer-noise-power": 1.0},
    "steernoise-v2": {"steer-noise-power": 2.0},
    # the std of steer and pedal learned per state (an output of the actor), no speed scaling: can it keep v1's crashed
    # recovery without v2's loss in nominal driving?
    "learnedstd": {"learned-std": True},
    # the learned std with progress in the bot's seconds: more reward pressure where the car is slow, where the learned
    # std stays high (no pressure on it there)
    "learnedstd-botsec": {"learned-std": True, "progress-units": "bot_seconds"},
    # 2026-11-24: new names after the launch fix (speed along the road's slope) and wall-only contacts, so these runs
    # never mix with the ones before: the new baseline (learned std), and the road's height in the observation
    "fix-learnedstd": {"learned-std": True},
    "fix-height-centre": {"learned-std": True, "obs-height": "centre"},
    # 2026-11-24 diagnostic: the car sits in 3rd (its limiter caps it at 166 km/h) and barely brakes. With rpm-based
    # shifting while moving, does it go flat out (the gearbox was the trap) or still hold ~166 (the reward's trade-off)?
    "fix-autoshift": {"learned-std": True, "gearbox": "auto"},
    # 2026-11-24 restart (old runs deleted): train.py's defaults, measured with the lean eval (nominal + crashed + a
    # capped grid lap per track) and the sim-clock pace. Every later variant is compared with this
    "baseline": {"learned-std": True},
    # 2026-11-24 speed round, each lever alone on top of baseline (the car won't accelerate into high speed)
    # GAE lambda 0.95 credits ~0.76 s ahead, 0.98 ~1.6 s: braking and the gain from accelerating play out over seconds
    "lambda98": {"learned-std": True, "gae-lambda": 0.98},
    # the gear one-hots and the shift cooldown skip the input normalization (a rare gear read +7 sd when it engaged)
    "gearfixed": {"learned-std": True, "fixed-gear-inputs": True},
    # the pedal's learned std never below 0.1 (it collapsed to ~0.05 at speed; pace followed how fast it did)
    "pedalfloor": {"learned-std": True, "pedal-std-floor": 0.1},
    # colored pedal noise, beta 0.5 (Hollenstein et al. 2024): a 1 s average of the noise is 2x white noise's
    "colored": {"learned-std": True, "noise-beta": 0.5, "noise-dims": ("pedal",)},
    # a wall costs speed^2 (Fuchs et al. 2021): 1 per step of wall damage at 40 m/s = 10 m of progress
    "wallcost": {"learned-std": True, "wall-cost": 1.0},
    # follow-ups, picked from the seed-1 results: stronger / broader colored noise, a higher pedal floor, the wall
    # cost halved or doubled
    "colored-pink": {"learned-std": True, "noise-beta": 1.0, "noise-dims": ("pedal",)},
    "colored-both": {
        "learned-std": True,
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
    },
    "pedalfloor02": {"learned-std": True, "pedal-std-floor": 0.2},
    "wallcost05": {"learned-std": True, "wall-cost": 0.5},
    "wallcost2": {"learned-std": True, "wall-cost": 2.0},
    # 2026-11-24 combination (user's pick): the rpm gearbox (the policies' shift habits govern speed; correct upshifts
    # alone are worth ~0-0.025 pace), colored pedal noise (flat out, bot-like braking), the wall cost (walls ~free)
    # colored-both weaves on straights (steer sd 2x, lateral sd 1.0 vs 0.45 m) but is the best in corners: its
    # correlated steering noise faded with speed, std x min(1, 30 / v): full below 108 km/h, half at 216
    "colored-both-fade": {
        "learned-std": True,
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
        "steer-noise-power": 1.0,
        "steer-noise-speed": 30.0,
    },
    # the rpm gearbox + colored pedal noise: autoshift alone moved the speed governor to the pedal (lifting), colored
    # noise is what stopped the lifting
    "auto-colored": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("pedal",),
    },
    # colored pedal noise that can't collapse either: colored kept its pedal std ~0.19 by itself, floor 0.2 alone was
    # the safest arm (crashed completion +0.15) without colored's driving
    "colored-floor02": {
        "learned-std": True,
        "noise-beta": 0.5,
        "noise-dims": ("pedal",),
        "pedal-std-floor": 0.2,
    },
    # 2026-11-25: sw30m-colored-floor02 s1 was ahead of every 10M arm already at its 10M checkpoint, where its
    # learning rate was still 2/3 of the start. Two 10M tests: the floor on top of colored (colored-floor02 at 10M),
    # and the 30M run's schedule cut at 10M (seed 1 = that run's first 10M: the learning rate stays above 2e-4)
    "colored-floor02-a30": {
        "learned-std": True,
        "noise-beta": 0.5,
        "noise-dims": ("pedal",),
        "pedal-std-floor": 0.2,
        "anneal-timesteps": 30_000_000,
    },
    # more pressure (user's pick): the auto gearbox + colored + floor, walls cost speed^2, and each metre driven with
    # four wheels off costs 0.01 per metre beyond the edge (Spa's runoffs; reward.py "offroad")
    "auto-colored-pressure": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("pedal",),
        "pedal-std-floor": 0.2,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
    },
    # 2026-11-25: every policy enters corners from the middle; a bonus for using the width, fading out at mid-run
    # (meant for 30M: --width-fade 15M). And the auto box's upshift at 0.995 of the redline instead of 0.92
    "auto-colored-pressure-width": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("pedal",),
        "pedal-std-floor": 0.2,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "width-bonus": 0.004,
        "width-fade": 15_000_000,
    },
    # 2026-11-25: pressure + v1's steering exploration (std >= 0.1; learned std sits on 0.03 at every speed)
    "auto-colored-pressure-steer01": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("pedal",),
        "pedal-std-floor": 0.2,
        "steer-std-floor": 0.1,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "anneal-timesteps": 30_000_000,
    },  # 10M = pressure 30M's first 10M
    # 2026-11-25 backup if steer01 flops: colored noise on both (best corners, but weaving straights) + both floors,
    # and either a yaw-rate cost on long straights or the steering noise cut to 1/4 there. Same 30M schedule
    "auto-both-pressure-weave25": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
        "pedal-std-floor": 0.2,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "weave-cost": 0.25,
        "anneal-timesteps": 30_000_000,
    },
    "auto-both-pressure-gate": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
        "pedal-std-floor": 0.2,
        "steer-std-floor": 0.1,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "steer-noise-straight": 0.25,
        "anneal-timesteps": 30_000_000,
    },
    "auto-both-pressure-gate05": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
        "pedal-std-floor": 0.2,
        "steer-std-floor": 0.1,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "steer-noise-straight": 0.05,
        "anneal-timesteps": 30_000_000,
    },
    # 2026-11-25: gate05 + v1's std cap (0.5 on both): the learned std at standstill climbs to 1.65 after a crash and
    # the mean the eval drives stays stopped (most of gate05's no-progress ends)
    "auto-both-pressure-gate05-cap05": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
        "pedal-std-floor": 0.2,
        "steer-std-floor": 0.1,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "steer-noise-straight": 0.05,
        "std-max": 0.5,
        "anneal-timesteps": 30_000_000,
    },
    # 2026-11-25 crashed tier: cap05 30M fails 202/439 crashed scenarios, 176 never move, nearly all facing backwards
    # (ok 0.03 at 150-180 deg; 0.45 at its 14M checkpoint: learnt, then lost). Same seed = identical to cap05 until the
    # change bites. More practice (8% -> 20% of starts, from nominal) vs sitting still costing more
    "auto-both-pressure-gate05-cap05-crash20": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
        "pedal-std-floor": 0.2,
        "steer-std-floor": 0.1,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "steer-noise-straight": 0.05,
        "std-max": 0.5,
        "crashed-share": 0.2,
        "anneal-timesteps": 30_000_000,
    },
    "auto-both-pressure-gate05-cap05-stuck05": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
        "pedal-std-floor": 0.2,
        "steer-std-floor": 0.1,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "steer-noise-straight": 0.05,
        "std-max": 0.5,
        "stuck-cost": 0.5,
        "anneal-timesteps": 30_000_000,
    },
    # stuck05 was ~7% slower (a crash cost in disguise): charge standing still instead, not the way out
    "auto-both-pressure-gate05-cap05-idle05": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
        "pedal-std-floor": 0.2,
        "steer-std-floor": 0.1,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "steer-noise-straight": 0.05,
        "std-max": 0.5,
        "idle-cost": 0.5,
        "anneal-timesteps": 30_000_000,
    },
    # 2026-11-26 overnight: idle05 (10M: every lap finished, 32/32 train + 6/6 validation, pace kept) on a long schedule
    "auto-both-pressure-gate05-cap05-idle05-long": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
        "pedal-std-floor": 0.2,
        "steer-std-floor": 0.1,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "steer-noise-straight": 0.05,
        "std-max": 0.5,
        "idle-cost": 0.5,
        "anneal-timesteps": 100_000_000,
    },
    # 2026-11-26: idle05 cost ~1.9% of lap pace and didn't move backwards crashed starts (0.00 at 120+ deg, as cap05):
    # cap05 + a flat cost per second facing the wrong way instead, which normal driving never pays
    "auto-both-pressure-gate05-cap05-wrongway05": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
        "pedal-std-floor": 0.2,
        "steer-std-floor": 0.1,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "steer-noise-straight": 0.05,
        "std-max": 0.5,
        "wrong-way-cost": 0.5,
        "anneal-timesteps": 30_000_000,
    },
    # 2026-11-28 post-interview: heading rewards for backwards recovery on the 100M recipe (idle05; compare with its
    # 10M run, re-evaluated). A = pure potential (can't change the best policy), A2 = the same kept at failures (an
    # extra terminal cost for dying backwards), B = best alignment since the last backwards onset (reward.py "heading")
    "auto-both-pressure-gate05-cap05-idle05-headpot5": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
        "pedal-std-floor": 0.2,
        "steer-std-floor": 0.1,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "steer-noise-straight": 0.05,
        "std-max": 0.5,
        "idle-cost": 0.5,
        "heading-potential": 5.0,
        "anneal-timesteps": 30_000_000,
    },
    "auto-both-pressure-gate05-cap05-idle05-headpot5-impure": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
        "pedal-std-floor": 0.2,
        "steer-std-floor": 0.1,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "steer-noise-straight": 0.05,
        "std-max": 0.5,
        "idle-cost": 0.5,
        "heading-potential": 5.0,
        "heading-pure": False,
        "anneal-timesteps": 30_000_000,
    },
    "auto-both-pressure-gate05-cap05-idle05-headbest5": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
        "pedal-std-floor": 0.2,
        "steer-std-floor": 0.1,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "steer-noise-straight": 0.05,
        "std-max": 0.5,
        "idle-cost": 0.5,
        "heading-best": 5.0,
        "anneal-timesteps": 30_000_000,
    },
    # B with each backwards onset charged k: a self-made spin nets 0 (B alone farmed spins early: ~2.8 per episode at
    # 1-2M, 2-4M behind the control); crashed starts already backwards aren't onsets, so they keep the full +k
    "auto-both-pressure-gate05-cap05-idle05-headbest5-net": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
        "pedal-std-floor": 0.2,
        "steer-std-floor": 0.1,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "steer-noise-straight": 0.05,
        "std-max": 0.5,
        "idle-cost": 0.5,
        "heading-best": 5.0,
        "lost-control-cost": 5.0,
        "lost-control-causes": ("backwards",),
        "anneal-timesteps": 30_000_000,
    },
    # 2026-11-29: B alone until 4M (its spinning = the turnaround practice), then the spin cost ramps in to 8M
    "auto-both-pressure-gate05-cap05-idle05-headbest5-ramp": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
        "pedal-std-floor": 0.2,
        "steer-std-floor": 0.1,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "steer-noise-straight": 0.05,
        "std-max": 0.5,
        "idle-cost": 0.5,
        "heading-best": 5.0,
        "lost-control-cost": 5.0,
        "lost-control-causes": ("backwards",),
        "lost-control-ramp": ("4000000", "8000000"),
        "anneal-timesteps": 30_000_000,
    },
    # 2026-11-29: more practice instead of farming: crashed starts 25% (backwards ~8% of starts, was ~2.7%)
    "auto-both-pressure-gate05-cap05-idle05-headbest5-net-crash25": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
        "pedal-std-floor": 0.2,
        "steer-std-floor": 0.1,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "steer-noise-straight": 0.05,
        "std-max": 0.5,
        "idle-cost": 0.5,
        "heading-best": 5.0,
        "lost-control-cost": 5.0,
        "lost-control-causes": ("backwards",),
        "crashed-share": 0.25,
        "anneal-timesteps": 30_000_000,
    },
    # 2026-11-29: the lowest crashed share that still recovers (net = no extra share 0.14 back ok, crash25 0.74)
    "auto-both-pressure-gate05-cap05-idle05-headbest5-net-crash15": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
        "pedal-std-floor": 0.2,
        "steer-std-floor": 0.1,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "steer-noise-straight": 0.05,
        "std-max": 0.5,
        "idle-cost": 0.5,
        "heading-best": 5.0,
        "lost-control-cost": 5.0,
        "lost-control-causes": ("backwards",),
        "crashed-share": 0.15,
        "anneal-timesteps": 30_000_000,
    },
    # 2026-11-29 desktop night: net crash25 on the 100M schedule, against the idle05-long baseline (pi-baseline-100m)
    "auto-both-pressure-gate05-cap05-idle05-headbest5-net-crash25-long": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
        "pedal-std-floor": 0.2,
        "steer-std-floor": 0.1,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "steer-noise-straight": 0.05,
        "std-max": 0.5,
        "idle-cost": 0.5,
        "heading-best": 5.0,
        "lost-control-cost": 5.0,
        "lost-control-causes": ("backwards",),
        "crashed-share": 0.25,
        "anneal-timesteps": 100_000_000,
    },
    # 2026-11-29 LR schedule pair, 20M: linear over the run (CleanRL) vs flat then linear over the last 20%
    "auto-both-pressure-gate05-cap05-idle05-lin20": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
        "pedal-std-floor": 0.2,
        "steer-std-floor": 0.1,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "steer-noise-straight": 0.05,
        "std-max": 0.5,
        "idle-cost": 0.5,
        "anneal-timesteps": 20_000_000,
    },
    # 2026-12-01: net crash25 finished at 20M, against lin20: does its ~1.5% pace cost (10M, LR at 0.67) close?
    "auto-both-pressure-gate05-cap05-idle05-headbest5-net-crash25-lin20": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
        "pedal-std-floor": 0.2,
        "steer-std-floor": 0.1,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "steer-noise-straight": 0.05,
        "std-max": 0.5,
        "idle-cost": 0.5,
        "heading-best": 5.0,
        "lost-control-cost": 5.0,
        "lost-control-causes": ("backwards",),
        "crashed-share": 0.25,
        "anneal-timesteps": 20_000_000,
    },
    "auto-both-pressure-gate05-cap05-idle05-sd20": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
        "pedal-std-floor": 0.2,
        "steer-std-floor": 0.1,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "steer-noise-straight": 0.05,
        "std-max": 0.5,
        "idle-cost": 0.5,
        "anneal-timesteps": 20_000_000,
        "lr-decay-start": 16_000_000,
    },
    # 2026-11-29: practice alone: the control with crashed starts 25%
    "auto-both-pressure-gate05-cap05-idle05-crash25": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
        "pedal-std-floor": 0.2,
        "steer-std-floor": 0.1,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "steer-noise-straight": 0.05,
        "std-max": 0.5,
        "idle-cost": 0.5,
        "crashed-share": 0.25,
        "anneal-timesteps": 30_000_000,
    },
    # the onset cost alone (no heading reward): is net's cleaner, faster driving the spin cost or the heading term?
    "auto-both-pressure-gate05-cap05-idle05-spincost5": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("steer", "pedal"),
        "pedal-std-floor": 0.2,
        "steer-std-floor": 0.1,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "steer-noise-straight": 0.05,
        "std-max": 0.5,
        "idle-cost": 0.5,
        "lost-control-cost": 5.0,
        "lost-control-causes": ("backwards",),
        "anneal-timesteps": 30_000_000,
    },
    # 2026-11-25: the cap alone on pressure (colored pedal only, no steer floor, no gate): is the cap the whole win?
    "auto-colored-pressure-cap05": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("pedal",),
        "pedal-std-floor": 0.2,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "std-max": 0.5,
        "anneal-timesteps": 30_000_000,
    },
    "auto-colored-pressure-up995": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("pedal",),
        "pedal-std-floor": 0.2,
        "wall-cost": 1.0,
        "offroad-cost": 0.01,
        "auto-upshift": 0.995,
    },
    "auto-colored-wall": {
        "learned-std": True,
        "gearbox": "auto",
        "noise-beta": 0.5,
        "noise-dims": ("pedal",),
        "wall-cost": 1.0,
    },
}

# 2026-12-03 optimizer round (docs/training-notes.md): b20 = net crash25 lin20, the new baseline. With the flat LR, PPO's
# approx_kl per update sat at 0.2-0.6 (clipfrac ~0.33; the usual is ~0.01-0.02) and the decay is what brought it down:
# do smaller updates from the start reach the decayed pace earlier, and keep rare skills (backwards escapes)?
B20 = "auto-both-pressure-gate05-cap05-idle05-headbest5-net-crash25-lin20"
VARIANTS |= {
    "b20-lr1e4": VARIANTS[B20] | {"learning-rate": 1e-4},  # 3x smaller steps, same linear decay
    "b20-ep4": VARIANTS[B20] | {"update-epochs": 4},  # fewer passes over each batch (was 10)
    "b20-kl02": VARIANTS[B20] | {"target-kl": 0.02},  # CleanRL's early stop: an update's epochs end past 0.02
    # mistake starts: 30% of the random starts 50-400 m before one of the last 32 losses of control on the track
    "b20-mistake03": VARIANTS[B20] | {"mistake-share": 0.3},
    # colored noise closer to white: only 0.5 and 1 were tried (0.5 kept); 0 = white (CleanRL), 1 = pink
    "b20-beta025": VARIANTS[B20] | {"noise-beta": 0.25},
}

# 2026-12-04: e4 = b20-ep4, the new baseline (2 seeds: as fast as b20, fewer losses on validation, 30% cheaper)
E4 = "b20-ep4"
VARIANTS |= {
    "e4-h512": VARIANTS[E4] | {"hidden": 512},  # bigger MLP: 2 x 512 (was 2 x 256), actor and critic
    "e4-height": VARIANTS[E4] | {"obs-height": "centre"},  # the road's height at the 21 centre points (built 2026-11-24)
    # mistake starts on e4, 2 doses: b20-mistake03 (3 seeds) had fewer train losses than b20 / ep4 on every seed, at the
    # same pace; a dose-response on the cheaper base tells if it's real
    "e4-mistake03": VARIANTS[E4] | {"mistake-share": 0.3},
    "e4-mistake05": VARIANTS[E4] | {"mistake-share": 0.5},
}
# 2026-12-05: e4-mistake03 = the new baseline (user: ~2% pace for 25% fewer incidents is acceptable). Win the pace back:
M3 = "e4-mistake03"
VARIANTS |= {
    "m3-fade10": VARIANTS[M3] | {"mistake-fade": 10_000_000},  # q 0.3 -> 0 over 10-20M: the end drives normal starts
    # spot picking: remember 128 (was 32), a scrape weighs 0.25 vs 1 for a spin / an off (uniform over entries already
    # weighs a corner by how often it fails; this weighs by how badly)
    "m3-sev": VARIANTS[M3] | {"mistake-memory": 128, "mistake-scrape-weight": 0.25},
    # pace recovery 2: the same decay over 40M (run with --steps 40000000)
    "m3-40m": VARIANTS[M3] | {"anneal-timesteps": 40_000_000},
    # the 1D conv over the lookahead points (train.PointEncoder): on today's 21 points, then 65 points every 5 m
    "m3-conv": VARIANTS[M3] | {"encoder": "conv"},
    "m3-conv5": VARIANTS[M3] | {"encoder": "conv", "lookahead-step": 5.0},
    # 2026-12-05 night, Mac (vs its 6 m3 seeds): a longer horizon (a crash's lost progress counts for more, the -10
    # worth ~-6 instead of ~-3), and GAE crediting further ahead (lambda 0.98: ~1.6 s instead of ~0.76 s)
    "m3-g998": VARIANTS[M3] | {"gamma": 0.998},
    "m3-lambda98": VARIANTS[M3] | {"gae-lambda": 0.98},
    # 2026-12-05 night, architecture (desktop, 6 seeds each, vs a desktop m3 control: dk20m-e4-mistake03).
    # The critic sees what a driver only senses roughly (tyre slip / load / grip, damage, the bot's speed and the
    # runoff ahead); the policy's inputs unchanged. Needs protocol 10
    "m3-priv": VARIANTS[M3] | {"critic-privileged": True},
    # SimBa-style residual net (embedding, 2 pre-LayerNorm residual blocks of 512 -> 2048 -> 512, LayerNorm)
    "m3-res": VARIANTS[M3] | {"body": "residual", "hidden": 512, "res-blocks": 2},
    # a short memory as inputs: the car's dynamic inputs 1, 3, 7, 15 steps back (~0.04-0.6 s)
    "m3-hist": VARIANTS[M3] | {"obs-history": ("1", "3", "7", "15")},
    # a long memory: an LSTM (256) between the first and the second layer, actor and critic
    "m3-lstm": VARIANTS[M3] | {"recurrent": "lstm"},
    # 2026-12-05 night, Mac: the conv encoder won (+5.2% pace, -35% losses vs m3), so the Mac stacks the critic's
    # privileged inputs and the short history on it (vs the desktop's dk20m-m3-conv)
    "m3-conv-priv": VARIANTS[M3] | {"encoder": "conv", "critic-privileged": True},
    "m3-conv-hist": VARIANTS[M3] | {"encoder": "conv", "obs-history": ("1", "3", "7", "15")},
}
# 2026-12-06, observation round (docs/training-notes-2.md): baseline conv + privileged critic. The control adds the
# points out to 500 m and the fixed road scale (both go into every arm); arm A the heights and banking, arm B the time
# to reach each point. Desktop, 6 seeds each, 3 at once
OBS_CONTROL = VARIANTS[M3] | {"encoder": "conv", "critic-privileged": True,
                              "lookahead-far": ("350", "400", "450", "500"), "road-scale": "fixed"}
VARIANTS |= {
    "obs-control": OBS_CONTROL,
    "obs-height": OBS_CONTROL | {"obs-height": "bank"},
    "obs-reach": OBS_CONTROL | {"obs-reach": True},
    # the control had ~70% more losses than m3-conv-priv: which of its two changes costs it
    "obs-far": VARIANTS["m3-conv-priv"] | {"lookahead-far": ("350", "400", "450", "500")},
    "obs-fixed": VARIANTS["m3-conv-priv"] | {"road-scale": "fixed"},
}
# arms A and B again on the baseline's running normalization (the fixed scale cost the losses), with or without the far
# points depending on obs-far
for base in ("m3-conv-priv", "obs-far"):
    tag = "obs-far-" if base == "obs-far" else "obs-rms-"
    VARIANTS |= {tag + "height": VARIANTS[base] | {"obs-height": "bank"},
                 tag + "reach": VARIANTS[base] | {"obs-reach": True}}
VARIANTS["obs-rms-both"] = VARIANTS["obs-rms-height"] | {"obs-reach": True}  # heights and time to reach together

# 2026-12-07: the heights join the baseline (user: they don't hurt, maybe a little better): hb = obs-rms-height
# (m3 + conv + privileged critic + heights and banking, running normalization), 12 seeds already. Next round, each
# alone against it (docs/training-notes-2.md):
HB = "obs-rms-height"
VARIANTS |= {
    # 30% of the starts (not grid, not mistake starts) 50-250 m before where the policy loses time vs its own pace
    "hb-slow03": VARIANTS[HB] | {"slow-share": 0.3},
    "hb-attn": VARIANTS[HB] | {"encoder": "attention"},  # transformer over the points instead of the conv
    "hb-frame": VARIANTS[HB] | {"road-frame": "road"},  # road points along the road's direction, not the car's
    "hb-mirror": VARIANTS[HB] | {"mirror": True},  # left / right mirror-equivariant policy and value
}
# 2026-12-08: the 100M check (does the mirror's edge hold over a full run?): the same pair on a 100M schedule. Workers
# recycled every 100 resets (was 2000: 3 runs at once ran out of memory at ~22M; ~0.18 MB per reset, 0.15 s a respawn)
LONG = {"anneal-timesteps": 100_000_000, "recycle-resets": 100}
VARIANTS |= {"hb-long": VARIANTS[HB] | LONG, "hb-mirror-long": VARIANTS["hb-mirror"] | LONG}

# 2026-12-08, round closed (user): the mirror joins the baseline. hm = hb-mirror (heights + mirror-equivariant policy);
# its controls: dk20m-hb-mirror 1-12 (20M), dk100m-hb-mirror-long 1-2 (100M)
HM = "hb-mirror"


PREFIX = "sw"  # run names: <prefix>[<steps>m]-<variant> (--prefix; "pi" = post-interview runs)


def prefix(steps: int) -> str:
    return PREFIX if steps == STEPS else f"{PREFIX}{steps / 1e6:g}m"


def command(variant: str, seed: int, steps: int) -> list[str]:
    cmd = [
        sys.executable,
        "scripts/train.py",
        "--exp-name",
        f"{prefix(steps)}-{variant}",
        "--seed",
        str(seed),
        "--total-timesteps",
        str(steps),
        "--anneal-timesteps",
        str(VARIANTS[variant].get("anneal-timesteps", max(ANNEAL, steps))),
    ]
    if steps > STEPS:
        cmd += ["--eval-every", str(LONG_EVAL_EVERY)]
    for k, v in (BASE | VARIANTS[variant]).items():
        if k == "anneal-timesteps":  # a variant's own learning-rate schedule, set above
            continue
        if isinstance(v, bool):
            cmd.append(f"--{k}" if v else f"--no-{k}")
        elif isinstance(v, tuple):
            cmd += [f"--{k}", *v]
        else:
            cmd += [f"--{k}", str(v)]
    return cmd


def finished(variant: str, seed: int, steps: int = STEPS) -> list[str]:
    """Final eval CSVs of this variant and seed (the eval at the last iteration is the one named after it)."""
    return [
        p
        for d in glob.glob(f"runs/{prefix(steps)}-{variant}__{seed}__*")
        for p in glob.glob(f"{d}/eval/*.csv")
        if Path(p).stem.isdigit() and int(Path(p).stem) >= steps - 20_000
    ]


def run(cmd: list[str], log_path: Path) -> int:
    """Runs one training: its whole output to the log and, on a terminal, its progress bar (train.py's tqdm, desc
    "train") redrawn on the current line. Returns the exit code."""
    show = sys.stdout.isatty()
    decoder = codecs.getincrementaldecoder("utf-8")(
        errors="replace"
    )  # a bar's blocks are 3 bytes, chunks can split them
    pending, shown = "", False
    env = os.environ | {
        "PYTHONUNBUFFERED": "1"
    }  # the log in the order it was written, the bar as soon as it changes
    with (
        open(log_path, "wb") as log,
        subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env
        ) as p,
    ):
        try:
            while chunk := os.read(p.stdout.fileno(), 65536):
                log.write(chunk)
                log.flush()
                if not show:
                    continue
                *done, pending = re.split(r"[\r\n]", pending + decoder.decode(chunk))
                bars = [
                    s for s in (*done, pending) if s.startswith("train:")
                ]  # tqdm writes each redraw in one go
                if bars:
                    width = shutil.get_terminal_size().columns
                    sys.stdout.write("\r\x1b[K" + bars[-1][: width - 1])
                    sys.stdout.flush()
                    shown = True
            return p.wait()
        except (
            BaseException
        ):  # as subprocess.call does: don't leave the training running
            p.kill()
            raise
        finally:
            if shown:
                sys.stdout.write("\n")


class Job:
    """One training running in the background (--parallel): its whole output to the log, its last progress bar kept
    for the status lines."""

    def __init__(self, name: str, seed: int, cmd: list[str], log_path: Path):
        self.name, self.seed, self.t0, self.bar = name, seed, time.time(), "starting"
        self.log = open(log_path, "wb")
        env = os.environ | {"PYTHONUNBUFFERED": "1"}
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        pending = ""
        while chunk := os.read(self.p.stdout.fileno(), 65536):
            self.log.write(chunk)
            self.log.flush()
            *done, pending = re.split(r"[\r\n]", pending + decoder.decode(chunk))
            bars = [s for s in (*done, pending) if s.startswith(("train:", "eval:"))]
            if bars:
                self.bar = bars[-1]

    def up(self) -> bool:
        """Past its startup (training and eval workers launched), finished, or starting for over 5 min"""
        return self.bar != "starting" or self.p.poll() is not None or time.time() - self.t0 > 300

    def finish(self) -> int:
        code = self.p.wait()
        self.reader.join()
        self.log.close()
        return code

    def kill(self):
        if self.p.poll() is None:
            self.p.kill()


def run_parallel(todo: list[tuple[str, int]], parallel: int, steps: int, out: Path, per_run: float) -> None:
    """Runs `todo` with up to `parallel` trainings at once, in order. On a terminal, one live line per running job
    under the finished runs' lines."""
    show = sys.stdout.isatty()
    queue, jobs, timed, drawn = list(todo), [], [], 0

    def say(text: str = ""):
        nonlocal drawn
        if show and drawn:  # clear the status lines, print, the next redraw puts them back
            sys.stdout.write(f"\x1b[{drawn}A\r\x1b[J")
            drawn = 0
        if text:
            print(text, flush=True)

    def redraw():
        nonlocal drawn
        if not show:
            return
        say()
        width = shutil.get_terminal_size().columns
        lines = [f"  {j.name} s{j.seed}: {j.bar}"[: width - 1] for j in jobs]
        sys.stdout.write("".join(line + "\n" for line in lines))
        sys.stdout.flush()
        drawn = len(lines)

    try:
        while queue or jobs:
            # one launch at a time: the next waits until the running ones show their progress bar (workers up). 3
            # runs starting together on the Mac (144 workers at once) missed the workers' startup limit (2026-12-05)
            while queue and len(jobs) < parallel and all(j.up() for j in jobs):
                v, s = queue.pop(0)
                name = v if steps == STEPS else f"{prefix(steps)}-{v}"
                estimate = sum(timed) / len(timed) if timed else per_run  # minutes per run, side by side
                left = len(queue) + len(jobs) + 1  # runs not finished, this one included
                end = time.strftime("%H:%M", time.localtime(time.time() + left * estimate * 60 / parallel))
                say(f"[{time.strftime('%H:%M')}] {len(todo) - len(queue)}/{len(todo)} {name} seed {s} started"
                    f"   (sweep done ~{end})")
                jobs.append(Job(name, s, command(v, s, steps), out / f"{name}-s{s}.log"))
            for j in [j for j in jobs if j.p.poll() is not None]:
                jobs.remove(j)
                code = j.finish()
                minutes = (time.time() - j.t0) / 60
                if code == 0:
                    timed.append(minutes)
                with open(out / "status.tsv", "a") as f:
                    f.write(f"{time.strftime('%Y-%m-%d %H:%M')}\t{j.name}\t{j.seed}\t{code}\t{minutes:.1f}\n")
                say(f"[{time.strftime('%H:%M')}] {j.name} seed {j.seed}: exit {code}, {minutes:.1f} min"
                    + ("  <- FAILED, see the log" if code else "") + f"   ({j.bar.split('|')[-1].strip()})")
            redraw()
            time.sleep(1.0)
    except BaseException:  # don't leave trainings running
        for j in jobs:
            j.kill()
        raise
    finally:
        say()


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--only",
        nargs="+",
        choices=list(VARIANTS),
        help="variants to run (default: all)",
    )
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument(
        "--steps",
        type=int,
        default=STEPS,
        help="run length (3M: a 10M schedule's start; more: full schedule)",
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--prefix", default="sw", help="run name prefix (default sw): <prefix>10m-<variant>")
    p.add_argument("--parallel", type=int, default=1,
                   help="trainings at once (default 1). Desktop (8 cores): 3 gave 2.1x the throughput of 1")
    a = p.parse_args()
    global PREFIX
    PREFIX = a.prefix
    variants = a.only or list(VARIANTS)
    todo = [(v, s) for s in a.seeds for v in variants if not finished(v, s, a.steps)]
    out = Path("runs/sweep")
    out.mkdir(parents=True, exist_ok=True)
    per_run = 8.5 * a.steps / STEPS  # minutes, a guess until this sweep has timed a run
    print(
        f"{len(todo)} runs to go ({len(variants) * len(a.seeds) - len(todo)} done), ~{len(todo) * per_run / 60:.1f} h"
        + (f" one at a time ({a.parallel} at once: less)" if a.parallel > 1 else "")
    )
    if a.parallel > 1 and not a.dry_run:
        run_parallel(todo, a.parallel, a.steps, out, per_run)
        return
    timed = []  # minutes of this sweep's finished runs
    for i, (v, s) in enumerate(todo):
        cmd = command(v, s, a.steps)
        if a.dry_run:
            print(" ".join(cmd[1:]))
            continue
        t0 = time.time()
        name = v if a.steps == STEPS else f"{prefix(a.steps)}-{v}"
        estimate = sum(timed) / len(timed) if timed else per_run
        end = time.strftime(
            "%H:%M", time.localtime(t0 + (len(todo) - i) * estimate * 60)
        )
        print(
            f"[{time.strftime('%H:%M')}] {i + 1}/{len(todo)} {name} seed {s}   (sweep done ~{end})",
            flush=True,
        )
        code = run(cmd, out / f"{name}-s{s}.log")
        minutes = (time.time() - t0) / 60
        if code == 0:  # a crash's minutes say nothing about a run's length
            timed.append(minutes)
        with open(out / "status.tsv", "a") as f:
            f.write(
                f"{time.strftime('%Y-%m-%d %H:%M')}\t{name}\t{s}\t{code}\t{minutes:.1f}\n"
            )
        print(
            f"         exit {code}, {minutes:.1f} min"
            + ("  <- FAILED, see the log" if code else ""),
            flush=True,
        )


if __name__ == "__main__":
    main()
