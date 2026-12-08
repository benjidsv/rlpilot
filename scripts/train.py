# CleanRL's ppo_continuous_action.py (https://github.com/vwxyzjn/cleanrl, commit 35896b1), adapted to rlpilot.
# Every change is marked "rlpilot:". docs: https://docs.cleanrl.dev/rl-algorithms/ppo/#ppo_continuous_actionpy
#
#     python scripts/train.py --exp-name first --total-timesteps 50000000
#     metrics: Weights & Biases, project RLPilot (--no-track to skip it); eval results: runs/<run>/eval/*.csv
import copy  # rlpilot
import json
import os
import random
import time
from collections import deque  # rlpilot
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.distributions import Distribution  # rlpilot
from torch.distributions.categorical import (
    Categorical,
)  # rlpilot: the gear shift is a discrete choice
from torch.distributions.normal import Normal
from tqdm import tqdm  # rlpilot
import wandb

from rlpilot import controls, evaluate, obs as observation  # rlpilot
import rlpilot.env  # rlpilot
from rlpilot.env import ENDS, FAILURES, RacingEnv  # rlpilot
from rlpilot.reward import COMPONENTS  # rlpilot
from rlpilot.starts import KINDS  # rlpilot
from rlpilot.tracks import Track, allocate, load_split  # rlpilot

# rlpilot: no argument checks in Normal / Categorical (a dozen small ops per call, at every rollout step and minibatch;
# they only raise on NaN / out-of-support inputs). The numbers are the same.
Distribution.set_default_validate_args(False)


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default (rlpilot: for the PPO update only, see update_device)"""
    track: bool = True  # rlpilot: on by default (was False); off = no metrics logged (eval CSVs still written)
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "RLPilot"  # rlpilot: was "cleanRL"; the entity defaults to the logged-in account
    """the wandb's project name"""
    wandb_entity: str | None = None
    """the entity (team) of wandb's project"""
    # rlpilot: removed TensorBoard, video capture and the Hugging Face upload; the model is always saved (checkpoints/)

    # Algorithm specific arguments
    # rlpilot: no env_id; the env is RacingEnv on the training tracks of data/split-v2.json
    total_timesteps: int = 50_000_000
    """total timesteps of the experiments"""
    learning_rate: float = 3e-4
    """the learning rate of the optimizer"""
    num_envs: int = 48  # rlpilot: one worker process each, spread over the training tracks by road length (was 1)
    """the number of parallel game environments"""
    num_steps: int = 256  # rlpilot: was 2048; 48 x 256 = 12288 samples per update
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.995  # rlpilot: was 0.99; at 25 Hz, 0.99 only looks ~4 s ahead, too short for braking zones
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 8  # rlpilot: was 32 (minibatches of 1536 instead of 384)
    """the number of mini-batches"""
    update_epochs: int = 10
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """the surrogate clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.0
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float = None
    """the target KL divergence threshold"""

    # rlpilot: our own arguments
    hidden: int = 256
    """width of the two hidden layers of the actor and the critic (CleanRL: 64)"""
    anneal_timesteps: int = 0
    """steps over which the learning rate anneals to 0 (0 = total-timesteps). Set it to a longer run's length to stop
    early on that run's schedule: a 3M test with 10M here follows a 10M run's first 3M exactly"""
    lr_decay_start: int = 0
    """stable-decay schedule: the learning rate stays at its value until this step, then anneals linearly to 0 at
    anneal-timesteps. 0 = linear from the start (CleanRL's). Old runs: decay over the whole run vs only its end"""
    activation: str = "tanh"
    """activation of the hidden layers: tanh (CleanRL) or relu"""
    encoder: str = "mlp"
    """how the actor and the critic read the lookahead points: "mlp" (flat, with everything else) or "conv" (a 1D
    conv along the points, per channel = left / right edge x / y and the heights, its features joined with the car's
    inputs before the MLP; PointEncoder). 2026-12-05: more points collapsed the MLP before, a conv may take them.
    "attention" (2026-12-07): each point a token (its channels and its distance along the road, plus a learned
    embedding of its place), the car's inputs one more token, attn_layers transformer layers over all of them
    (PointAttention)"""
    conv_width: int = 32
    """--encoder conv: filters per conv layer"""
    conv_out: int = 128
    """--encoder conv / attention: features the point encoder hands to the MLP"""
    attn_dim: int = 32
    """--encoder attention: width of each point's token"""
    attn_layers: int = 2
    """--encoder attention: transformer layers over the points"""
    attn_heads: int = 4
    """--encoder attention: heads per layer"""
    mirror: bool = False
    """left / right mirror-equivariant policy (2026-12-07): the actor's mean is the average of its output for the
    observation and the mirror image of its output for the mirrored observation (steering changes sign), its std and
    shift choice and the critic's value the plain average, so a left corner and the same corner to the right are
    driven alike by construction. The running normalization's statistics are kept symmetric (fed both images).
    Doubles the network's work. Not with --recurrent"""
    body: str = "mlp"
    """the actor's and the critic's hidden layers (2026-12-05): "mlp" (2 x hidden, as CleanRL) or "residual"
    (SimBa, Lee et al. 2024: a linear embedding, res_blocks pre-LayerNorm residual blocks of hidden -> 4 hidden ->
    hidden with ReLU, a final LayerNorm: the structure that let RL nets get bigger without training worse)"""
    res_blocks: int = 2
    """--body residual: residual blocks per network"""
    recurrent: str = "none"
    """memory (2026-12-05): "none", or "lstm": an LSTM (hidden units) between the first and the second hidden layer,
    in the actor and in the critic (one each). Trained on the rollout's sequences (each env's num_steps, from the state
    it had at the rollout's start, reset at episode starts); minibatches are whole envs. Runs the rollout and the evals
    on the CPU and the update without a CUDA graph"""
    obs_history: tuple[int, ...] = ()
    """a short memory as inputs (2026-12-05): the car's dynamic inputs as they were this many steps ago (a step is
    ~0.04 s; e.g. 1 3 7 15 = up to ~0.6 s back), after the car's inputs (obs.configure). Saved in checkpoints"""
    lookahead_far: tuple[float, ...] = ()
    """more lookahead points beyond 300 m (2026-12-06; e.g. 350 400 450 500: the longest braking zones plus 1.5 s need
    up to ~500 m). Saved in checkpoints"""
    road_scale: str = "rms"
    """the road channels' scale (obs.py): "rms" = x / 100, y / 50, then the running normalization; "fixed" = x and y /
    (5 m + |s| / 2), heights and the rest at fixed scales, all outside the running normalization (2026-12-06). Saved
    in checkpoints"""
    obs_reach: bool = False
    """a time-to-reach channel at the lookahead points: s / max(speed, 5 m/s) (2026-12-06). Saved in checkpoints"""
    road_frame: str = "car"
    """the frame of the road points (obs.py): "car" = along the car's heading; "road" = along the road's direction at
    the car, so a yaw doesn't swing the road ahead (2026-12-07). Saved in checkpoints"""
    critic_privileged: bool = False
    """the critic also sees what a driver only senses roughly (2026-12-05; obs.py: per-wheel slip against the tyre's
    peak, slip speeds, loads, grip in use, surface grip; damage; the bot's speed and line and the runoff ahead). The
    policy's inputs don't change. Needs protocol 10. Saved in checkpoints"""
    lookahead_step: float = 0.0
    """lookahead points: 0 = the 21 base points (dense near the car), > 0 = every step m from -20 to 300 m (5 = 65
    points; obs.configure). Saved in checkpoints"""
    first_gain: float = float(np.sqrt(2))
    """orthogonal-init gain of the first layer of the actor and the critic (CleanRL: sqrt 2). With many correlated
    inputs, sqrt 2 starts tanh units saturated: 273 inputs gave a pre-activation std of 1.2, 16% of units past 0.95"""
    hold_bias: float = 3.0
    """initial logit of 'hold' over 'down' / 'up': exp(3) / (exp(3) + 2) = 91% hold, so ~4.5% per shift at the start"""
    episode_seconds: float = 30.0
    """training episodes are cut (and bootstrapped) after this much sim time"""
    lost_control_cost: float = 0.0
    """reward lost each time the car loses control: a new contact, starting to face backwards, or going 3 m beyond the
    road's edge (reward.py; 1 = 10 m of progress). Off by default: the reward sweep found 2 makes the car give up"""
    best_only_progress: bool = False
    """progress pays only past the furthest point reached this episode, so reversing costs nothing (default: signed,
    the phase-1 reward)"""
    lost_control_causes: tuple[str, ...] = ("contact", "backwards", "far_off")
    """which ways of losing control --lost-control-cost charges (all are still tracked and evaluated)"""
    terminal: float = 10.0
    """reward lost when a training episode fails (no progress for 10 s, wrecked). The eval's rules don't change"""
    progress_units: str = "metres"
    """metres (0.1 each) or bot_seconds (each metre pays 40 m/s / the bot's speed there: ~4 per second of the bot's
    lap, the same on average, but a second weighs the same on a straight as in a hairpin)"""
    steer_noise_power: float = 0.0
    """training's steering noise shrinks with speed: its std is multiplied by max(floor, min(1, (steer_noise_speed /
    speed) ^ power)), 1 = halved when the speed doubles, 2 = quartered. 0 = off. The steering itself (its rate) doesn't change,
    nor does the evaluation (it drives the mean)"""
    steer_noise_speed: float = 20.0
    """m/s: below this speed the steering noise is the policy's own std"""
    steer_noise_floor: float = 0.1
    """the steering std's multiplier never goes below this: at power 2 it reaches 0.1 at 63 m/s (the base runs' fastest
    1% of validation driving is above 58 m/s). A std near 0 would also make PPO's ratio explode for tiny changes of
    the mean"""
    steer_noise_straight: float = 0.0
    """training's steering noise on a long straight (corners.straight_map: no bend tighter than 800 m radius from 30 m
    behind to 150 m ahead): its std is multiplied by this there (1 elsewhere, so corner approaches keep it all).
    0 = off. Colored steering noise gave the best corners but weaving straights; fading it with speed lost the corner
    gain (it needs the noise at 30-50 m/s), this fades it where the road is straight instead (2026-11-25)"""
    obs_height: str = "none"
    """optional inputs (obs.py): the road's height at the edge points, "centre" (21), "edges" (42), "bank" (the
    centreline's height and the banking: 2 channels, 2026-12-06) or "none" (off)"""
    gearbox: str = "manual"
    """who shifts while the car moves: the policy ("manual") or an rpm rule ("auto", controls.auto_shift: up at 92% of
    the redline, down when the lower gear stays under 70%). With auto, the policy still shifts when the car is nearly
    stopped (1st <-> reverse), and its shift choice counts in the PPO loss only there. A diagnostic: is the car's 3rd
    gear cap (2026-11-24) a gearbox trap?"""
    learned_std: bool = True
    """the std of steer and pedal is an output of the actor (a linear head on its body, per state, within
    [exp(LOGSTD_MIN), exp(LOGSTD_MAX)]) instead of one learned number for every state (CleanRL, --no-learned-std).
    Starts at 1, like it. The steering round (3 seeds x 10M, docs/v2.md): it learns ~0.65 below 20 m/s and ~0.05
    above 40, with better nominal driving than one std"""
    fixed_gear_inputs: bool = False
    """the gear one-hots and the shift cooldown skip the running input normalization (obs.FIXED): with it, a gear the
    car rarely uses reads +7 sd or more when it engages (2026-11-24 speed round, arm A)"""
    pedal_std_floor: float = 0.0
    """the pedal's std never goes below this (learned std: the squashing's lower end, per dimension; it still starts at
    1). 0 = off (the steer and pedal floor is exp(LOGSTD_MIN) = 0.03). The pedal std at speed collapses to ~0.05, and
    past seeds' pace was ordered by how fast it did (2026-11-24 speed round, arm B)"""
    std_max: float = 0.0
    """the std of steer and pedal never goes above this (learned std: the squashing's upper end, and it starts just
    under it instead of at 1). 0 = off (exp(LOGSTD_MAX) = 1.65). v1 clamped every action's std to [0.1, 0.5]; v2's
    learned std at standstill climbs to the 1.65 end after a crash (random actions beat a mean that was never trained
    there), so the mean the eval drives brakes and stays stopped (2026-11-25, steer01 / gate05: most no-progress ends)"""
    steer_std_floor: float = 0.0
    """the steering's std never goes below this (as pedal_std_floor). 0 = off (0.03). With a learned std, every 30M run
    sits on the 0.03 end at all speeds; v1 (proto-8-cont, 6.7% faster than the bot on train tracks) had a fixed 0.1 on
    the same steering-rate action, ~3x more steering exploration at speed (2026-11-25)"""
    noise_beta: float = 0.0
    """colored exploration noise (Hollenstein et al., AAAI 2024): the Gaussian's standard normal draws z for
    `noise_dims` come from a per-env sequence with power spectrum 1 / f^beta, fresh at each episode, instead of white
    noise. Each step is still N(mean, std), so the log-probability is unchanged. 0 = off (white, as CleanRL); 1 = pink;
    the paper's best for PPO is 0.5. White noise at 25 Hz averages out within a second, so it barely tries "faster on
    this straight" (2026-11-24 speed round, arm C)"""
    noise_dims: tuple[str, ...] = ("pedal",)
    """which actions get the colored noise (steer, pedal): correlated steering noise drifts the car off the road at speed"""
    offroad_cost: float = 0.0
    """reward lost per metre driven and per metre beyond the road's edge, while all four wheels are off (progress
    already pays nothing there): 0.01 = a metre driven 10 m off (the cap) costs a metre of progress (reward.py)"""
    width_bonus: float = 0.0
    """reward per metre of progress at the road's edge, x |offset| / half width: a bonus for using the road's width
    (every policy so far enters corners from the middle). 0.004 = progress at the edge pays 4% more. 0 = off (reward.py)"""
    width_fade: int = 0
    """steps over which width_bonus fades linearly to 0 (0 = it doesn't fade): the bonus gets the car to wide lines,
    then the true reward decides whether it keeps them"""
    line_bonus: float = 0.0
    """reward per metre of progress on the bot's line, x closeness to it (1 on it, 0 a half width away): a curriculum
    towards the whole racing line (wide entry, apex, run-out on the exit). Training only: never an input. 0 = off"""
    line_fade: int = 0
    """steps over which line_bonus fades linearly to 0 (0 = it doesn't fade)"""
    auto_upshift: float = 0.92
    """with --gearbox auto, the upshift point, as a share of the redline (controls.configure). The gears are tall:
    0.995 is ~2% faster at the end of the long straights than 0.92 (2026-11-25)"""
    weave_cost: float = 0.0
    """reward lost per second on a long straight at a yaw rate of 0.1 rad/s, x (yaw rate / 0.1)^2: against weaving
    (colored steering noise). 0.5 = ~18% of the progress at 60 m/s at colored-both's weave, ~1.5% at pressure's.
    0 = off (reward.py)"""
    stuck_cost: float = 0.0
    """reward lost per second without a new best distance, after 2 s: against sitting still after a crash (crashed
    starts facing backwards never move). 0 = off (reward.py)"""
    idle_cost: float = 0.0
    """reward lost per second standing still (under 0.5 m/s), after 1 s: against sitting after a crash, without
    charging a turnaround or a reverse (which gain no distance for a while, unlike stuck_cost). 0 = off (reward.py)"""
    wrong_way_cost: float = 0.0
    """reward lost per second facing backwards (more than 90 deg from the road), flat: against backwards crashed starts
    sitting still under the std cap, without charging normal crashes as stuck_cost did. 0 = off (reward.py)"""
    lost_control_ramp: tuple[int, int] = (0, 0)
    """steps (from, full): lost_control_cost is 0 until `from`, then rises linearly to its value at `full` (0 0 =
    always at its value). For B then the spin cost: the heading reward's early spinning is the turnaround practice,
    the cost then takes the farming away (2026-11-29)"""
    heading_potential: float = 0.0
    """potential-based heading reward for backwards recovery: gamma Phi(s') - Phi(s), Phi = -k (1 - cos(angle)) / 2
    (0 facing down the road, -k backwards). 0 = off (reward.py)"""
    heading_pure: bool = True
    """heading_potential: Phi = 0 at a failure (pure: can't change the best policy). False: Phi kept there, i.e. an
    extra terminal cost of up to k for dying backwards"""
    heading_best: float = 0.0
    """heading reward: k x the gain in the best alignment (1 + cos(angle)) / 2 since the start or the last backwards
    onset, at most k per onset (can't be farmed by spinning). 0 = off (reward.py)"""
    crashed_share: float = 0.0
    """share of training starts that are crashed (nearly stopped, facing any way), taken from nominal. 0 = the
    default 0.08 (starts.TRAIN_SHARES)"""
    mistake_share: float = 0.0
    """share of the training starts placed shortly before a place where the policy lost control lately on that
    track (env.py; 2026-12-03, Sophy's mistake learning done with launches). 0 = off"""
    mistake_back: tuple[float, float] = (50.0, 400.0)
    """m before the remembered spot a mistake start is placed (uniform between the two)"""
    mistake_memory: int = 32
    """onsets remembered per track (the latest): ~10 min of training per track at 48 workers"""
    mistake_scrape_weight: float = 1.0
    """weight of a remembered wall contact (a scrape) when a mistake start picks its spot; spins and offs weigh 1.
    1 = all alike (2026-12-03). 2026-12-05: 0.25 with memory 128 (user: a scrape is worth half or less)"""
    mistake_fade: float = 0.0
    """step from which the mistake share fades linearly to 0 at the last step (0 = never): the end of the run then
    drives the normal starts again, to win back the pace mistake starts cost (2026-12-05)"""
    slow_share: float = 0.0
    """share of the training starts (not on the grid, not already mistake starts) placed shortly before a stretch of
    road where the policy loses time lately, against its own pace vs the bot on that track (env.py slow_weights;
    2026-12-07, user: practise where it's slow, not the straights). 0 = off"""
    slow_back: tuple[float, float] = (50.0, 250.0)
    """m before the picked stretch a slow start is placed (uniform between the two)"""
    slow_bin: float = 25.0
    """m per stretch the time lost is measured over"""
    slow_halflife: float = 20000.0
    """env steps (all envs at once) over which the measured time halves its weight: ~1M agent steps at 48 envs"""
    wall_cost: float = 0.0
    """reward lost per step of wall damage, at 40 m/s: scales with the speed squared (Fuchs et al. 2021: -c |v|^2 in
    wall contact; without it their car grinded along the walls, a fixed cost made it freeze). 1 = 10 m of progress
    at 40 m/s, 2.5 m at 20. 0 = off (reward.py)"""
    eval_every: int = 10_000_000
    """steps between two evaluations: the scenario suite's eval_tiers and eval_drives grid drives of 1 lap per track
    (capped at evaluate.LAP_CAP), validation and training tracks. The last one plays the whole suite and eval_drives
    drives of 2 full laps too. 0 = no evaluation at all, not even the last (benchmarks: the checkpoint is still
    saved)"""
    eval_tiers: tuple[str, ...] = ("nominal", "crashed")
    """tiers of the suite played during the run (the last eval plays all). Over 225 checkpoints of the sweeps, mild
    tracked nominal at 0.97-0.98, perturbed and disturbed at 0.82-0.92; crashed is the one that differs (0.1)"""
    eval_drives: int = evaluate.DRIVES
    """drives per track at each eval: the first from the grid (the old single lap, 3_eval/<split>/lap/*), drive d a
    flying start d/eval_drives of the lap in (evaluate.drives); all of them give the headline 3_eval/<split>/drives/*
    (evaluate.summarize_drives: clean/finish rates, losses_100km, spots)"""
    eval_jitter: float = evaluate.JITTER
    """action noise of drives 1.. (0 = off; 1e-5 on repeated grid drives changed 6.5% of results: it only breaks
    the coin flips)"""
    eval_workers: int = 48
    """workers of the eval env (results don't depend on it; 48 is the fastest on the Mac's 8 cores)"""
    rollout_threads: int = 1
    """torch threads while collecting rollouts (small batches: more threads only add overhead)"""
    update_threads: int = 4
    """torch threads during the PPO update (on the CPU)"""
    update_device: str = "auto"
    """where the PPO update runs: auto (cuda if available and --cuda, else cpu), cpu, cuda or mps. The rollout and the
    evals follow --rollout-device (eagerly at 48 rows a step, a GPU's launches and copies cost more than the maths:
    desktop, 2026-12-05, 1.6 ms per rollout step on CUDA vs 0.6 on the CPU; the update's 32 minibatches of 1536 rows
    2x faster on CUDA)"""
    cuda_graph: bool = True
    """with a CUDA update device: each minibatch's step (forward, losses, backward, clipping, Adam) is captured once as
    a CUDA graph and replayed, instead of launching its ~300 small kernels one by one from Python (desktop,
    2026-12-05: 88 -> 19 ms per update). Adam runs foreach + capturable instead of fused: the floats round a little
    differently, the same algorithm"""
    rollout_device: str = "auto"
    """where the rollout's and the evals' policy runs: auto (cuda when the update runs on CUDA, else cpu: the Mac stays
    on the CPU), cpu, or cuda (needs a CUDA update device: the policy reads the learner's weights in place). On CUDA
    the rollout's whole policy call (forward, sampling) is one captured CUDA graph, replayed each step, and so is the
    evals' (one graph per batch size, GraphedEval): without graphs, the ~50 kernel launches make CUDA slower than the
    CPU (desktop, 2026-12-05, 48 envs: 1.6 ms a step eager, 0.37 on the CPU, 0.16 as a graph). Desktop, training
    steps/s (2026-12-05): MLP 1 run 21.6k -> 24.6k, 3 runs at once 61.2k -> 57.4k in all (they queue for the GPU: +2
    min on a 6-seed 20M sweep); --encoder conv 3 runs 42.3k -> 51.2k, with --lookahead-step 5 28.2k -> 42.2k. The
    shift and Gaussian draws then come from the GPU's generator: the same distribution, another random stream (runs
    on cpu and cuda don't pair seed by seed)"""
    update_compile: bool = False
    """torch.compile the minibatch's losses (not with --cuda-graph). CPU, desktop: 291 -> 227 ms per update at 4
    threads, 226 -> 192 at 8; ~10 s of compiling at the start. Slower on the Mac (8 cores, 2026-12-05: 12.7k -> 10.5k
    steps/s), where --update-threads 8 and --update-device mps don't help either (12.9k, 12.3k)"""
    spin_us: int = 0
    """training workers: µs of busy-waiting for the next command before sleeping (env.py: 0 is as fast for one run on
    the desktop, and much faster with several runs at once; was 50)"""
    client_spin_us: int = 0
    """the trainer: µs of busy-waiting for each worker's answer before sleeping (was 1000)"""
    recycle_resets: int = 100
    """resets before a worker (training or eval) is replaced by a fresh process: the engine keeps ~0.18 MB per race
    restart (env.RECYCLE_RESETS). 2000 (the default until 2026-12-08) let 3 runs at once fill the desktop's 26 GB at
    ~22M steps"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""


class NormalizeObservation(gym.vector.VectorWrapper):
    # rlpilot: gymnasium's NormalizeObservation + TransformObservation(clip), for an env that resets in the same step
    # (gymnasium's refuse it, since they can't see info["final_obs"]): the final observations are normalized too.
    # rlpilot: inputs marked `fixed` are already at a fixed scale (obs.FIXED) and pass through unchanged.
    def __init__(self, env, epsilon=1e-8, fixed=None, mirror=None):
        super().__init__(env)
        # rlpilot: mirror = obs.mirror_map()'s (perm, sign): the statistics are fed each batch and its mirror image,
        # so they're symmetric and the mirror commutes with the normalization (--mirror)
        self.mirror = mirror
        self.obs_rms = gym.wrappers.utils.RunningMeanStd(
            shape=self.single_observation_space.shape
        )
        self.epsilon = epsilon
        self.fixed = (
            np.zeros(self.single_observation_space.shape, bool) if fixed is None else np.asarray(fixed, bool)
        )

    def normalize(
        self, obs
    ):  # without updating the statistics: the final observations, and evaluation
        mean = np.where(self.fixed, 0.0, self.obs_rms.mean)
        std = np.where(self.fixed, 1.0, np.sqrt(self.obs_rms.var + self.epsilon))
        return np.clip((obs - mean) / std, -10, 10).astype(np.float32)

    def _update(self, obs):
        if self.mirror is None:
            self.obs_rms.update(obs)
        else:
            perm, sign = self.mirror
            self.obs_rms.update(np.concatenate([obs, obs[:, perm] * sign]))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._update(obs)
        return self.normalize(obs), info

    def step(self, actions):
        obs, reward, terminated, truncated, info = self.env.step(actions)
        self._update(obs)
        if "final_obs" in info:
            info["final_obs"] = self.normalize(info["final_obs"])
        return self.normalize(obs), reward, terminated, truncated, info


def make_env(
    args,
):  # rlpilot: one vector env over the simulator's workers, instead of SyncVectorEnv(make_env(...))
    train = load_split()["train"]
    tracks = allocate(
        {t: Track.load(t).length for t in train}, args.num_envs
    )  # samples spread per metre of road
    env = RacingEnv(
        tracks,
        episode_seconds=args.episode_seconds,
        seed=args.seed,
        lost_cost=args.lost_control_cost,
        best_only_progress=args.best_only_progress,
        terminal=args.terminal,
        lost_causes=tuple(args.lost_control_causes),
        progress_units=args.progress_units,
        wall_cost=args.wall_cost,  # rlpilot
        offroad_cost=args.offroad_cost,  # rlpilot
        width_bonus=args.width_bonus,  # rlpilot
        line_bonus=args.line_bonus,  # rlpilot
        weave_cost=args.weave_cost,  # rlpilot
        stuck_cost=args.stuck_cost,  # rlpilot
        crashed_share=args.crashed_share,  # rlpilot
        mistake_share=args.mistake_share,  # rlpilot
        mistake_back=tuple(args.mistake_back),  # rlpilot
        mistake_memory=args.mistake_memory, mistake_scrape_weight=args.mistake_scrape_weight,  # rlpilot
        slow_share=args.slow_share, slow_back=tuple(args.slow_back), slow_bin=args.slow_bin,  # rlpilot
        slow_halflife=args.slow_halflife,  # rlpilot
        idle_cost=args.idle_cost,  # rlpilot
        wrong_way_cost=args.wrong_way_cost,  # rlpilot
        heading_potential=args.heading_potential,  # rlpilot
        heading_pure=args.heading_pure,  # rlpilot
        heading_best=args.heading_best,  # rlpilot
        gamma=args.gamma,  # rlpilot: the heading potential's discount
        spin_us=args.spin_us, client_spin_us=args.client_spin_us,  # rlpilot
    )
    env = norm = NormalizeObservation(
        env, fixed=observation.FIXED, mirror=observation.mirror_map() if args.mirror else None
    )  # kept to normalize the eval's observations the same way
    env = gym.wrappers.vector.NormalizeReward(env, gamma=args.gamma)
    env = gym.wrappers.vector.TransformReward(
        env, lambda reward: np.clip(reward, -10, 10)
    )
    return env, norm


def layer_init(layer, std=None, bias_const=0.0):
    if std is None:
        std = np.sqrt(2)
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Conv1dMM(nn.Conv1d):
    """rlpilot: nn.Conv1d computed as unfold + one matmul. Same parameters and results; on the Mac's CPU torch's own
    conv1d took 690 ms for a [1536, 4, 65] minibatch forward + backward, this 45 ms (2026-12-05)."""

    def forward(self, x):
        n, k, s = len(x), self.kernel_size[0], self.stride[0]
        u = nn.functional.pad(x, (self.padding[0], self.padding[0])).unfold(2, k, s)  # [n, C, L', k]
        out_len = u.shape[2]
        u = u.permute(0, 2, 1, 3).reshape(n * out_len, -1)  # [n L', C k]
        y = u @ self.weight.reshape(self.out_channels, -1).T + self.bias
        return y.reshape(n, out_len, self.out_channels).permute(0, 2, 1)


def first_conv(channels, width, gain):
    """rlpilot: the encoder's first conv. Channels past obs.BASE_CHANNELS (heights, banking, time to reach) start at
    zero weight, and the base channels are drawn as a 4-channel layer's, from the same random numbers: an arm that adds
    channels starts as the very network of the run without them (2026-12-06)."""
    base = layer_init(Conv1dMM(min(channels, observation.BASE_CHANNELS), width, 5, padding=2), std=gain)
    if channels <= observation.BASE_CHANNELS:
        return base
    with torch.random.fork_rng(devices=[]):  # building the wider layer draws its own init: keep the stream as is
        conv = Conv1dMM(channels, width, 5, padding=2)
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[:, : observation.BASE_CHANNELS] = base.weight
        conv.bias.copy_(base.bias)
    return conv


class PointEncoder(nn.Module):
    """rlpilot (--encoder conv): the car's inputs pass through; the lookahead points ([channels, points], obs.py's
    layout after the car's CAR_DIM inputs) go through 3 conv layers along the points (kernel 5, the last two stride 2)
    and a linear layer to `out` features. out_dim = car inputs + out. The same filters read every stretch of road, so
    more points add length to the strip, not weights to the first layer."""

    def __init__(self, car_dim, channels, n_points, act, width=32, out=128, first_gain=np.sqrt(2), extra=0):
        super().__init__()
        self.car_dim, self.channels, self.n_points = car_dim, channels, n_points
        self.extra = extra  # rlpilot: inputs after the points (the critic's privileged ones), passed by like the car's
        self.conv = nn.Sequential(
            first_conv(channels, width, first_gain), act(),
            layer_init(Conv1dMM(width, width, 5, stride=2, padding=2)), act(),
            layer_init(Conv1dMM(width, width, 5, stride=2, padding=2)), act(),
            nn.Flatten(),
        )
        with torch.no_grad():
            flat = self.conv(torch.zeros(1, channels, n_points)).shape[1]
        self.head = nn.Sequential(layer_init(nn.Linear(flat, out)), act())
        self.out_dim = car_dim + out + extra

    def forward(self, x):
        end = self.car_dim + self.channels * self.n_points
        car, pts = x[:, : self.car_dim], x[:, self.car_dim: end].reshape(-1, self.channels, self.n_points)
        if self.extra:
            return torch.cat([car, self.head(self.conv(pts)), x[:, end:]], 1)
        return torch.cat([car, self.head(self.conv(pts))], 1)


class PointAttention(nn.Module):
    """rlpilot (--encoder attention, 2026-12-07): the lookahead points as tokens: each point's channels and its
    distance along the road (s / 100) embedded to `dim`, plus a learned embedding of its place in the list; the car's
    inputs one more token. `layers` pre-LayerNorm transformer layers (heads, 2 dim feed-forward, no dropout) over all
    of them, then the point tokens flattened through a linear layer to `out` features (as PointEncoder's head: it
    keeps which point said what) joined with the car token's output. out_dim = car inputs + dim + out (+ extra)."""

    def __init__(self, car_dim, channels, n_points, act, dim=32, layers=2, heads=4, out=128, extra=0):
        super().__init__()
        self.car_dim, self.channels, self.n_points, self.extra = car_dim, channels, n_points, extra
        self.register_buffer("dist", torch.as_tensor(observation.POINTS / 100.0, dtype=torch.float32)[None, :, None],
                             persistent=False)
        self.embed = layer_init(nn.Linear(channels + 1, dim), std=1.0)
        self.place = nn.Parameter(torch.randn(1, n_points, dim) * 0.02)
        self.car = layer_init(nn.Linear(car_dim, dim), std=1.0)
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout=0.0, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(layer_init(nn.Linear(n_points * dim, out)), act())
        self.out_dim = car_dim + dim + out + extra

    def forward(self, x):
        end = self.car_dim + self.channels * self.n_points
        car = x[:, : self.car_dim]
        pts = x[:, self.car_dim: end].reshape(-1, self.channels, self.n_points).transpose(1, 2)  # [n, points, ch]
        tok = self.embed(torch.cat([pts, self.dist.expand(len(x), -1, -1)], 2)) + self.place
        tok = self.norm(self.blocks(torch.cat([self.car(car)[:, None], tok], 1)))
        parts = [car, tok[:, 0], self.head(tok[:, 1:].flatten(1))]
        return torch.cat(parts + ([x[:, end:]] if self.extra else []), 1)


class ResBlock(nn.Module):
    """rlpilot (--body residual): x + W2 relu(W1 LayerNorm(x)), hidden -> 4 hidden -> hidden (SimBa's block)"""

    def __init__(self, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(hidden), layer_init(nn.Linear(hidden, 4 * hidden)), nn.ReLU(),
                                 layer_init(nn.Linear(4 * hidden, hidden), std=1.0))

    def forward(self, x):
        return x + self.net(x)


def run_lstm(lstm, x, h, c, done):
    """rlpilot (--recurrent lstm): x [T, B, in] time-major, h / c [1, B, H] the state before x[0], done [T, B]
    (1 = x[t] is an episode's first step: the state is zeroed before it). The sequence goes through the LSTM in one
    call per stretch without resets (a stretch starts wherever some env resets). Returns (y [T, B, H], h, c)."""
    rows = torch.nonzero(done.any(1)).flatten().tolist() if done.shape[0] > 1 else []
    bounds = [0] + [t for t in rows if t > 0] + [x.shape[0]]
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        keep = (1.0 - done[a]).view(1, -1, 1)
        y, (h, c) = lstm(x[a:b], (h * keep, c * keep))
        out.append(y)
    return torch.cat(out) if len(out) > 1 else out[0], h, c


LOGSTD_MIN, LOGSTD_MAX = -3.5, 0.5  # rlpilot: a learned std stays in [0.03, 1.65]
LOGSTD_BIAS = float(np.log(-LOGSTD_MIN / LOGSTD_MAX))  # rlpilot: sigmoid(bias) = 3.5 / 4, so the std starts at 1


def logstd_max(std_max=0.0):
    """rlpilot: [steer, pedal] upper ends of the learned log std (Args.std_max lowers both)"""
    hi = min(LOGSTD_MAX, float(np.log(std_max))) if std_max > 0 else LOGSTD_MAX
    return np.array([hi, hi])


def logstd_min(pedal_std_floor=0.0, steer_std_floor=0.0):
    """rlpilot: [steer, pedal] lower ends of the learned log std (Args.steer_std_floor / pedal_std_floor raise them)"""
    floor = lambda f: max(LOGSTD_MIN, float(np.log(f))) if f > 0 else LOGSTD_MIN
    return np.array([floor(steer_std_floor), floor(pedal_std_floor)])


class Agent(nn.Module):
    # rlpilot: a hybrid policy. Actions are [steer, pedal, shift]: a Gaussian over steer and pedal (as in CleanRL) and a
    # categorical over the shift (down / hold / up), from the same actor body. The log-probability of an action is the
    # sum of the two, and so is the entropy.
    def __init__(
        self, envs, hidden=64, hold_bias=0.0, activation="tanh", first_gain=np.sqrt(2), learned_std=False,
        pedal_std_floor=0.0, steer_std_floor=0.0, std_max=0.0, encoder="mlp", conv_width=32, conv_out=128,
        actor_dim=None, body="mlp", res_blocks=2, recurrent="none", attn_dim=32, attn_layers=2, attn_heads=4,
        mirror=False,
    ):  # rlpilot: activation, first_gain, learned_std and the std floors are our arguments (see Args)
        super().__init__()
        n_obs = np.array(envs.single_observation_space.shape).prod()
        # rlpilot: actor_dim: the actor reads the first actor_dim inputs, the critic all of them (--critic-privileged).
        # None = the same inputs (and the same code path as before)
        self.actor_dim = None if actor_dim is None or actor_dim == n_obs else int(actor_dim)
        n_in = {"critic": n_obs, "actor": n_obs if self.actor_dim is None else self.actor_dim}
        act = {"tanh": nn.Tanh, "relu": nn.ReLU}[activation]
        if body not in ("mlp", "residual"):
            raise ValueError(f"body: mlp or residual, not {body!r}")
        if recurrent not in ("none", "lstm"):
            raise ValueError(f"recurrent: none or lstm, not {recurrent!r}")
        if recurrent != "none" and body != "mlp":
            raise ValueError("--recurrent lstm goes with --body mlp")
        # rlpilot: --encoder conv puts a PointEncoder in front of the critic's and the actor's MLPs (one each)
        if encoder == "conv":
            enc = lambda who: PointEncoder(observation.CAR_DIM, observation.CHANNELS, len(observation.POINTS), act,  # noqa: E731
                                           conv_width, conv_out, first_gain,
                                           extra=n_in[who] - observation.ACTOR_DIM)  # the critic's privileged
            critic_enc, actor_enc = enc("critic"), enc("actor")
            front = lambda e, who: [e, layer_init(nn.Linear(e.out_dim, hidden))]  # noqa: E731
        elif encoder == "attention":  # rlpilot: PointAttention, the same way
            enc = lambda who: PointAttention(observation.CAR_DIM, observation.CHANNELS, len(observation.POINTS), act,  # noqa: E731
                                             attn_dim, attn_layers, attn_heads, conv_out,
                                             extra=n_in[who] - observation.ACTOR_DIM)
            critic_enc, actor_enc = enc("critic"), enc("actor")
            front = lambda e, who: [e, layer_init(nn.Linear(e.out_dim, hidden))]  # noqa: E731
        elif encoder == "mlp":
            front = lambda e, who: [layer_init(nn.Linear(n_in[who], hidden), std=first_gain)]  # noqa: E731
            critic_enc = actor_enc = None
        else:
            raise ValueError(f"encoder: mlp, conv or attention, not {encoder!r}")
        if mirror and recurrent != "none":
            raise ValueError("--mirror doesn't go with --recurrent")
        self.mirror = bool(mirror)
        if self.mirror:  # rlpilot: not parameters, derived from the inputs' layout: kept out of checkpoints
            perm, sign = observation.mirror_map()
            if len(perm) != n_obs:
                raise ValueError(f"--mirror: the mirror map has {len(perm)} inputs, the env {n_obs}")
            self.register_buffer("mirror_perm", torch.as_tensor(perm, dtype=torch.long), persistent=False)
            self.register_buffer("mirror_sign", torch.as_tensor(sign, dtype=torch.float32), persistent=False)
            self.register_buffer("mirror_act", torch.tensor([-1.0, 1.0]), persistent=False)  # steer, pedal
        self.recurrent = recurrent != "none"
        self.hidden = hidden
        if body == "residual":  # rlpilot: SimBa: embedding, residual blocks, LayerNorm (no activation on the embedding)
            res = lambda: [ResBlock(hidden) for _ in range(res_blocks)] + [nn.LayerNorm(hidden)]  # noqa: E731
            self.critic = nn.Sequential(*front(critic_enc, "critic"), *res(), layer_init(nn.Linear(hidden, 1), std=1.0))
            self.actor_body = nn.Sequential(*front(actor_enc, "actor"), *res())
        elif self.recurrent:  # rlpilot: first layer -> LSTM -> second layer, in each network
            self.critic_pre = nn.Sequential(*front(critic_enc, "critic"), act())
            self.critic_lstm = nn.LSTM(hidden, hidden)
            self.critic = nn.Sequential(layer_init(nn.Linear(hidden, hidden)), act(),
                                        layer_init(nn.Linear(hidden, 1), std=1.0))
            self.actor_pre = nn.Sequential(*front(actor_enc, "actor"), act())
            self.actor_lstm = nn.LSTM(hidden, hidden)
            self.actor_body = nn.Sequential(layer_init(nn.Linear(hidden, hidden)), act())
            for lstm in (self.critic_lstm, self.actor_lstm):
                for name, param in lstm.named_parameters():
                    if "bias" in name:
                        nn.init.constant_(param, 0)
                    elif "weight" in name:
                        nn.init.orthogonal_(param, 1.0)
        else:
            self.critic = nn.Sequential(
                *front(critic_enc, "critic"),
                act(),
                layer_init(nn.Linear(hidden, hidden)),
                act(),
                layer_init(nn.Linear(hidden, 1), std=1.0),
            )
            self.actor_body = (
                nn.Sequential(  # rlpilot: was actor_mean, without its output layer
                    *front(actor_enc, "actor"),
                    act(),
                    layer_init(nn.Linear(hidden, hidden)),
                    act(),
                )
            )
        self.actor_mean = layer_init(
            nn.Linear(hidden, 2), std=0.01
        )  # rlpilot: steer, pedal
        self.actor_logstd = nn.Parameter(torch.zeros(1, 2))
        self.shift_logits = layer_init(
            nn.Linear(hidden, 3), std=0.01
        )  # rlpilot: down, hold, up
        with torch.no_grad():
            self.shift_logits.bias[1] = hold_bias
        self.learned_std = learned_std  # rlpilot: a per-state std (Args.learned_std), created last: off = as before
        # rlpilot: not parameters; buffers so that .to(device) moves them, non-persistent so checkpoints don't change
        self.register_buffer("logstd_min", torch.tensor(logstd_min(pedal_std_floor, steer_std_floor),
                                                        dtype=torch.float32), persistent=False)
        self.register_buffer("logstd_max", torch.tensor(logstd_max(std_max), dtype=torch.float32), persistent=False)
        # rlpilot: any std floor or cap set (off: the code path is the one before both existed)
        self.floored = bool((self.logstd_min > LOGSTD_MIN).any() or (self.logstd_max < LOGSTD_MAX).any())
        if learned_std:
            self.logstd_head = layer_init(nn.Linear(hidden, 2), std=0.01, bias_const=LOGSTD_BIAS)
            for i in range(2):  # rlpilot: other ends, the bias moved so the std still starts at 1 (or just under a cap)
                lo, hi = float(self.logstd_min[i]), float(self.logstd_max[i])
                if lo > LOGSTD_MIN or hi < LOGSTD_MAX:
                    start = min(0.0, hi - 0.05)  # the log std it starts at (0 = std 1, as without a cap)
                    p = (start - lo) / (hi - lo)
                    with torch.no_grad():
                        self.logstd_head.bias[i] = float(np.log(p / (1 - p)))

    def initial_state(self, n: int, device=None) -> torch.Tensor:
        """rlpilot (--recurrent): the memory of n envs at an episode's start, [n, 4, hidden]: actor h, c, critic h, c"""
        return torch.zeros(n, 4, self.hidden, device=device)

    def _actor_in(self, x):
        return x if self.actor_dim is None else x[:, : self.actor_dim]

    def _both(self, x):
        """rlpilot (--mirror): x and its mirror image stacked, [2 n, obs] (else x)"""
        return torch.cat([x, x[:, self.mirror_perm] * self.mirror_sign]) if self.mirror else x

    def _heads(self, h):
        """rlpilot: the actor's outputs from its features h: mean [n, 2], log-std head's output (learned std, else
        None), shift logits [n, 3]. --mirror: h holds both images; the mean is the average of the observation's and the
        mirrored one's mirrored back (steer changes sign), the others the plain average."""
        mean, shift = self.actor_mean(h), self.shift_logits(h)
        std = self.logstd_head(h) if self.learned_std else None
        if self.mirror:
            n = len(h) // 2
            mean = 0.5 * (mean[:n] + mean[n:] * self.mirror_act)
            shift = 0.5 * (shift[:n] + shift[n:])
            std = None if std is None else 0.5 * (std[:n] + std[n:])
        return mean, std, shift

    def actor_outputs(self, x):
        """rlpilot: (mean [n, 2], shift logits [n, 3]) for normalized observations x: what eval.Driver needs"""
        mean, _, shift = self._heads(self.actor_features(x))
        return mean, shift

    def _recurrent(self, which, x, state, done):
        """rlpilot: which = "actor" / "critic"; x [T B, in] time-major (B = len(state)), state [B, 4, H] before x[0],
        done [T B] (1 = an episode's first step). Returns (features [T B, H], its new h, c [B, H] each)."""
        pre, lstm, k = (self.actor_pre, self.actor_lstm, 0) if which == "actor" else \
            (self.critic_pre, self.critic_lstm, 2)
        b = state.shape[0]
        z = pre(self._actor_in(x) if which == "actor" else x).reshape(-1, b, self.hidden)
        d = torch.zeros(z.shape[:2], device=x.device) if done is None else done.reshape(-1, b).to(z.dtype)
        y, h, c = run_lstm(lstm, z, state[:, k][None].contiguous(), state[:, k + 1][None].contiguous(), d)
        return y.reshape(-1, self.hidden), h[0], c[0]

    def actor_features(self, x, state=None, done=None):
        """rlpilot: the actor's last hidden layer (recurrent: from `state`; the new state goes to self.last_state)"""
        if not self.recurrent:  # --mirror: [2 n, hidden], both images (_heads averages them)
            return self.actor_body(self._actor_in(self._both(x)))
        if state is None:
            raise ValueError("a recurrent agent needs its state (Agent.initial_state, then last_state)")
        y, h, c = self._recurrent("actor", x, state, done)
        self.last_state = torch.stack([h, c, state[:, 2], state[:, 3]], 1)
        return self.actor_body(y)

    def _value(self, x):
        if not self.mirror:
            return self.critic(x)
        v = self.critic(self._both(x))
        return 0.5 * (v[: len(x)] + v[len(x):])

    def get_value(self, x, state=None, done=None):
        if not self.recurrent:
            return self._value(x)
        y, h, c = self._recurrent("critic", x, state, done)
        return self.critic(y)

    def get_action_and_value(self, x, action=None, steer_scale=None, shift_mask=None, noise=None, entropy=True,
                             state=None, done=None):
        # rlpilot: steer_scale [n] multiplies the steering's std (steer_noise_scale); the update must pass the same
        # scale the rollout sampled with, so it is stored with the actions. shift_mask [n] (0 / 1): whether the shift
        # choice was used (--gearbox auto ignores it while moving): an unused choice adds nothing to the log-probability
        # or the entropy. entropy=False (the rollout): not computed, None returned. Recurrent: state [B, 4, H] before
        # x's first step, done [T B] (x time-major, T B rows); the state after x's last step goes to self.last_state
        if self.recurrent:
            ya, ha, ca = self._recurrent("actor", x, state, done)
            yc, hc, cc = self._recurrent("critic", x, state, done)
            self.last_state = torch.stack([ha, ca, hc, cc], 1)
            h, value = self.actor_body(ya), self.critic(yc)
        else:
            h = self.actor_features(x)
        action_mean, std_out, shift_logits = self._heads(h)  # rlpilot
        if self.learned_std:  # rlpilot: squashed into [LOGSTD_MIN, LOGSTD_MAX], so no state's noise can vanish
            if self.floored:  # rlpilot: --pedal-std-floor / --steer-std-floor
                lo, hi = self.logstd_min, self.logstd_max
                action_logstd = lo + (hi - lo) * torch.sigmoid(std_out)
            else:
                action_logstd = LOGSTD_MIN + (LOGSTD_MAX - LOGSTD_MIN) * torch.sigmoid(std_out)
        else:
            action_logstd = self.actor_logstd.expand_as(action_mean)
            if self.floored:  # rlpilot: a std floor / cap without a learned std: a clamp
                action_logstd = torch.clamp(action_logstd, self.logstd_min, self.logstd_max)
        action_std = torch.exp(action_logstd)
        if steer_scale is not None:  # rlpilot
            action_std = action_std * torch.stack([steer_scale, torch.ones_like(steer_scale)], 1)
        self.last_mean, self.last_std = action_mean.detach(), action_std.detach()  # rlpilot: for the logs
        probs = Normal(action_mean, action_std)
        shift = Categorical(logits=shift_logits)
        if action is None:
            if noise is None:
                action = torch.cat([probs.sample(), shift.sample()[:, None].float()], 1)
            else:  # rlpilot: colored noise, noise [n, 2] standard normal draws (ColoredNoise)
                action = torch.cat([action_mean + action_std * noise, shift.sample()[:, None].float()], 1)
        mask = 1.0 if shift_mask is None else shift_mask  # rlpilot
        logprob = probs.log_prob(action[:, :2]).sum(1) + shift.log_prob(
            action[:, 2].long()
        ) * mask
        entropy = probs.entropy().sum(1) + shift.entropy() * mask if entropy else None
        return action, logprob, entropy, value if self.recurrent else self._value(x)

    def act_deterministic(
        self, x, state=None, done=None
    ):  # rlpilot: for evaluation: the mean and the most likely shift (recurrent: StatefulPolicy keeps the state)
        mean, _, shift = self._heads(self.actor_features(x, state, done))
        return torch.cat(
            [mean, shift.argmax(1, keepdim=True).float()],
            1,
        )


SPEED = observation.NAMES.index("speed_x / 50")  # rlpilot
CRASHED = KINDS.index("crashed")  # rlpilot
FAILED = [float(ENDS.index(f)) for f in FAILURES]  # rlpilot: end codes of a failed episode


def powerlaw_noise(beta, n, size, rng):
    """rlpilot: [size, n] Gaussian sequences with power spectrum 1 / f^beta along the last axis, unit variance
    (Timmer & Koenig 1995, as in the colorednoise package that Hollenstein et al. use). beta 0 = white."""
    f = np.fft.rfftfreq(n)
    f[0] = 1.0 / n  # the lowest frequency stands in for f = 0 (no infinite power)
    scale = f ** (-beta / 2.0)
    w = scale[1:].copy()
    w[-1] *= (1 + (n % 2)) / 2.0
    sigma = 2 * np.sqrt(np.sum(w**2)) / n  # the sequences' theoretical std
    sr, si = rng.normal(size=(size, len(f))) * scale, rng.normal(size=(size, len(f))) * scale
    if n % 2 == 0:  # the Nyquist component is real
        si[:, -1] = 0
        sr[:, -1] *= np.sqrt(2)
    si[:, 0] = 0  # so is the mean
    sr[:, 0] *= np.sqrt(2)
    return np.fft.irfft(sr + 1j * si, n=n, axis=-1) / sigma


class ColoredNoise:
    """rlpilot: per-env standard normal draws for [steer, pedal] (Args.noise_beta): colored along time for the
    dimensions in `dims`, white for the others. Each env reads its own sequence, a fresh one at the start of each
    episode (and when it runs out). Its own generator, so the policy's torch draws don't change."""

    LENGTH = 1024  # steps per sequence: ~43 s, longer than a 30 s training episode

    def __init__(self, n_envs, beta, dims, seed):
        self.n, self.beta = n_envs, beta
        if set(dims) - {"steer", "pedal"}:
            raise ValueError(f"noise_dims: steer and/or pedal, not {dims}")
        self.colored = np.array([d in dims for d in ("steer", "pedal")])
        self.rng = np.random.default_rng(seed)
        self.seq = np.zeros((n_envs, 2, self.LENGTH))
        self.pos = np.zeros(n_envs, np.int64)
        self.refresh(np.arange(n_envs))

    def refresh(self, envs):
        if len(envs) == 0:
            return
        self.seq[envs] = self.rng.normal(size=(len(envs), 2, self.LENGTH))
        for d in np.flatnonzero(self.colored):
            self.seq[envs, d] = powerlaw_noise(self.beta, self.LENGTH, len(envs), self.rng)
        self.pos[envs] = 0

    def draw(self):
        """[n, 2] this step's draws (call once per step)"""
        self.refresh(np.flatnonzero(self.pos >= self.LENGTH))
        z = self.seq[np.arange(self.n), :, self.pos]
        self.pos += 1
        return z


def car_speed(norm, x):
    """rlpilot: x [n, obs] normalized observations -> [n] the car's forward speed in m/s, unsigned (read back from the
    normalization: its statistics are the ones x was normalized with)"""
    m, s = norm.obs_rms.mean[SPEED], np.sqrt(norm.obs_rms.var[SPEED] + norm.epsilon)
    return (x[:, SPEED] * float(s) + float(m)).abs() * 50


def shift_mask(norm, x, speed=None):
    """rlpilot: x [n, obs] normalized observations -> [n] 1 where the policy's shift choice is used, else 0
    (controls.policy_shifts: always with the manual gearbox, only nearly stopped with the auto one). speed: x's
    car_speed, if already computed"""
    speed = car_speed(norm, x) if speed is None else speed
    return torch.as_tensor(controls.policy_shifts(speed.cpu().numpy()), dtype=torch.float32, device=x.device)


def steer_noise_scale(norm, x, args, speed=None):
    """rlpilot: x [n, obs] normalized observations -> [n] multiplier of the steering's std, from the car's speed
    (--steer-noise-power) and whether it is on a long straight (--steer-noise-straight, from the env's last
    observation, which x is). speed: x's car_speed, if already computed"""
    scale = torch.ones(len(x), device=x.device)
    if args.steer_noise_power != 0:
        speed = car_speed(norm, x) if speed is None else speed
        scale = torch.clamp(args.steer_noise_speed / speed.clamp(min=1e-3), max=1.0) ** args.steer_noise_power
        scale = scale.clamp(min=args.steer_noise_floor)
    if args.steer_noise_straight > 0:
        straight = torch.as_tensor(norm.env.on_straight(), dtype=torch.float32, device=x.device)
        scale = scale * (1.0 - (1.0 - args.steer_noise_straight) * straight)
    return scale


def minibatch_losses(learner, args, batch, mb_inds, mb_envs=None):
    """rlpilot: CleanRL's minibatch losses, moved into a function (unchanged) so they can be compiled or captured.
    batch: the flattened rollout's tensors by name. Returns (loss, approx_kl, clipfrac, old_approx_kl, pg_loss,
    v_loss, entropy_loss). Recurrent: mb_inds are whole envs' sequences, time-major (mb_envs: those envs), run from
    their state at the rollout's start (batch["init_state"]) with the resets at batch["dones"]"""
    rec = {} if mb_envs is None else {"state": batch["init_state"][mb_envs], "done": batch["dones"][mb_inds]}
    _, newlogprob, entropy, newvalue = learner.get_action_and_value(
        batch["obs"][mb_inds], batch["actions"][mb_inds], steer_scale=batch["steer_scales"][mb_inds],
        shift_mask=batch["shift_masks"][mb_inds], **rec
    )  # rlpilot: the steering noise's scale the actions were sampled with, which shifts were used
    logratio = newlogprob - batch["logprobs"][mb_inds]
    ratio = logratio.exp()

    with torch.no_grad():
        # calculate approx_kl http://joschu.net/blog/kl-approx.html
        old_approx_kl = (-logratio).mean()
        approx_kl = ((ratio - 1) - logratio).mean()
        clipfrac = ((ratio - 1.0).abs() > args.clip_coef).float().mean()

    mb_advantages = batch["advantages"][mb_inds]
    if args.norm_adv:
        mb_advantages = (mb_advantages - mb_advantages.mean()) / (
            mb_advantages.std() + 1e-8
        )

    # Policy loss
    pg_loss1 = -mb_advantages * ratio
    pg_loss2 = -mb_advantages * torch.clamp(
        ratio, 1 - args.clip_coef, 1 + args.clip_coef
    )
    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

    # Value loss
    newvalue = newvalue.view(-1)
    b_returns, b_values = batch["returns"], batch["values"]
    if args.clip_vloss:
        v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
        v_clipped = b_values[mb_inds] + torch.clamp(
            newvalue - b_values[mb_inds],
            -args.clip_coef,
            args.clip_coef,
        )
        v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
        v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
        v_loss = 0.5 * v_loss_max.mean()
    else:
        v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

    entropy_loss = entropy.mean()
    loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef
    return loss, approx_kl, clipfrac, old_approx_kl, pg_loss, v_loss, entropy_loss


def minibatch_step(learner, optimizer, args, batch, mb_inds, losses=minibatch_losses, mb_envs=None):
    """rlpilot: one minibatch's gradient step. Returns the minibatch's statistics as tensors (no wait for the device):
    (approx_kl, clipfrac, grad_norm before clipping, old_approx_kl, pg_loss, v_loss, entropy_loss)"""
    loss, approx_kl, clipfrac, old_approx_kl, pg_loss, v_loss, entropy_loss = losses(
        learner, args, batch, mb_inds, **({} if mb_envs is None else {"mb_envs": mb_envs}))
    optimizer.zero_grad(set_to_none=False)  # rlpilot: kept allocated (a CUDA graph needs fixed addresses); same sums
    loss.backward()
    grad_norm = nn.utils.clip_grad_norm_(learner.parameters(), args.max_grad_norm)
    optimizer.step()
    return approx_kl, clipfrac, grad_norm, old_approx_kl.detach(), pg_loss.detach(), v_loss.detach(), entropy_loss.detach()


class GraphedStep:
    """rlpilot: --cuda-graph. minibatch_step captured once in a CUDA graph on fixed buffers: load() copies the
    rollout's batch in, step(mb_inds) replays the graph for one minibatch. The optimizer must be Adam with
    capturable=True and a tensor lr. Capturing needs warm-up steps (they allocate the gradients and Adam's state):
    the weights and Adam's state are put back afterwards, so training starts from the same point."""

    def __init__(self, learner, optimizer, args, shapes: dict, device):
        # ones, not zeros: the warm-up's placeholder batch must give finite numbers (a steer scale of 0 is a std of 0)
        self.batch = {k: torch.ones((args.batch_size,) + tuple(s), device=device) for k, s in shapes.items()}
        self.mb = torch.zeros(args.minibatch_size, dtype=torch.long, device=device)
        params = [p.detach().clone() for p in learner.parameters()]
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                minibatch_step(learner, optimizer, args, self.batch, self.mb)
        torch.cuda.current_stream().wait_stream(side)
        with torch.no_grad():  # back to the start, in place (the graph reads these very tensors)
            for p, v in zip(learner.parameters(), params):
                p.copy_(v)
            for state in optimizer.state.values():  # Adam's step count and moments, as never stepped
                for v in state.values():
                    if torch.is_tensor(v):
                        v.zero_()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = minibatch_step(learner, optimizer, args, self.batch, self.mb)

    def load(self, batch: dict) -> None:
        for k, v in batch.items():
            self.batch[k].copy_(v.reshape(self.batch[k].shape))

    def step(self, mb_inds):
        self.mb.copy_(mb_inds)
        self.graph.replay()
        return [t.clone() for t in self.out]  # the next replay overwrites the outputs


class GraphedPolicy:
    """rlpilot: --rollout-device cuda. The rollout's policy call (agent.get_action_and_value, sampling included)
    captured once as a CUDA graph on fixed input buffers, replayed each step. It reads `net`'s parameters in place, so
    it follows the update without recapturing. Returns CPU tensors (action, logprob, value, std, mean)."""

    def __init__(self, net, n: int, obs_dim: int, device, noise: bool):
        self.net = net
        self.x = torch.zeros(n, obs_dim, device=device)
        self.scale, self.mask = torch.ones(n, device=device), torch.ones(n, device=device)
        self.noise = torch.zeros(n, 2, device=device) if noise else None
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(side):
            for _ in range(3):  # warm-up outside the graph (no state changes: only draws)
                self._call()
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self.graph):
            self.out = self._call()
        self.host = torch.empty(self.out.shape, pin_memory=True)  # one copy back per step

    def _call(self):
        action, logprob, _, value = self.net.get_action_and_value(self.x, steer_scale=self.scale, shift_mask=self.mask,
                                                                  noise=self.noise, entropy=False)
        return torch.cat([action, logprob[:, None], value, self.net.last_std, self.net.last_mean], 1)

    def __call__(self, x, scale, mask, noise):
        self.x.copy_(x)
        self.scale.copy_(scale)
        self.mask.copy_(mask)
        if self.noise is not None:
            self.noise.copy_(noise)
        self.graph.replay()
        self.host.copy_(self.out)  # waits for the replay
        h = self.host.clone()
        return h[:, :3], h[:, 3], h[:, 4:5], h[:, 5:7], h[:, 7:9]


class GraphedEval:
    """rlpilot: the evals' policy (act_deterministic) on CUDA when the rollout runs there: one CUDA graph per batch size
    (the suite's workers, the grid drives' tracks), captured at its first call and replayed after. It reads `net`'s
    parameters in place (the learner: the weights the CPU agent gets after each update). Called with the normalized
    observations (CPU), returns the actions as numpy. The same checkpoint gives the same actions on the same GPU; a CPU
    eval of it (eval.py) rounds a little differently. Desktop, 2026-12-05, one regular eval of an untrained policy:
    eagerly on CUDA no faster than the CPU (MLP 169 -> 256 µs a call, conv 550 -> 554)."""

    def __init__(self, net, device):
        self.net, self.device, self.graphs = net, device, {}

    def _capture(self, n: int, dim: int):
        x = torch.zeros(n, dim, device=self.device)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(side):
            for _ in range(3):  # warm-up outside the graph
                self.net.act_deterministic(x)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph):
            out = self.net.act_deterministic(x)
        return x, graph, out, torch.empty(out.shape, pin_memory=True)

    def __call__(self, x):
        if x.shape[0] not in self.graphs:
            self.graphs[x.shape[0]] = self._capture(x.shape[0], x.shape[1])
        buf, graph, out, host = self.graphs[x.shape[0]]
        buf.copy_(x)
        graph.replay()
        host.copy_(out)  # waits for the replay
        return host.numpy().copy()


class StatefulPolicy:
    """rlpilot (--recurrent): the deterministic policy with a memory per env, for the evals (evaluate's loops call
    reset(env.began) after every reset / step: those envs forget). fn(x [n, obs] normalized, CPU) -> actions numpy."""

    def __init__(self, agent, normalize=None):
        self.agent, self.normalize, self.state = agent, normalize, None

    def reset(self, mask=None):
        if self.state is not None:
            if mask is None or len(mask) != len(self.state):  # another env (the drives' grid after the suite)
                self.state = None
            elif np.any(mask):
                self.state[torch.as_tensor(np.asarray(mask, bool))] = 0.0

    def __call__(self, x):
        if self.normalize is not None:
            x = self.normalize(x)
        x = torch.as_tensor(x)
        if self.state is None or len(self.state) != len(x):
            self.state = self.agent.initial_state(len(x))
        with torch.no_grad():
            out = self.agent.act_deterministic(x, self.state)
        self.state = self.agent.last_state
        return out.numpy()


def set_lr(optimizer, lr: float) -> None:
    """rlpilot: in place when the lr is a tensor (--cuda-graph: the graph reads it)"""
    group = optimizer.param_groups[0]
    if torch.is_tensor(group["lr"]):
        group["lr"].fill_(lr)
    else:
        group["lr"] = lr


# rlpilot: the metrics are logged to W&B in numbered sections: 2_ppo (health), 3_eval (every tier of both splits),
# 4_driving (training episodes), 5_perf. The workspace's charts are laid out by scripts/setup/wandb_workspace.py.


def run_eval(
    agent, norm, args, step, run_dir, best, suite, laps, final, graphed=None
):  # rlpilot: the scenario suite and grid laps, validation + train (final: the whole suite and 2 full laps too)
    torch.set_num_threads(
        1
    )  # a fixed thread count: the same checkpoint must always give the same actions

    def policy(o):
        x = torch.as_tensor(norm.normalize(o))
        if graphed is not None:  # rlpilot: --rollout-device cuda, GraphedEval
            return graphed(x)
        with torch.no_grad():
            return agent.act_deterministic(x).numpy()

    if agent.recurrent:  # rlpilot: a memory per env, reset by evaluate's loops (env.began)
        policy = StatefulPolicy(agent, norm.normalize)

    t0 = time.time()
    if final:  # every tier: the scenarios eval_tiers shares play the same (each is a fresh race)
        suite.close()  # rlpilot: its workers first (RAM: several runs at once, 2026-12-05); no later eval needs them
        full = evaluate.Suite(evaluate.load_suite(("validation", "train")), args.eval_workers)
        try:
            rows = full.run(policy)
        finally:
            full.close()
    else:
        rows = suite.run(policy)
    evaluate.write_results(rows, run_dir / "eval" / f"{step:010d}.csv")
    split = load_split()
    split_of = {t: s for s in ("validation", "train") for t in split[s]}
    drive_rows = evaluate.drives(laps, policy, args.eval_drives, args.eval_jitter)
    lap_rows = [r for r in drive_rows if r["drive"] == 0]  # the plain drive: the old single lap
    evaluate.write_laps(lap_rows, run_dir / "eval" / f"{step:010d}-laps.csv")
    evaluate.write_laps(drive_rows, run_dir / "eval" / f"{step:010d}-drives.csv")
    metrics = evaluate.summarize(rows) | evaluate.summarize_laps(lap_rows, split_of) \
        | evaluate.summarize_drives(drive_rows, split_of)
    if final:
        laps.close()  # rlpilot: as suite above
        full_laps = evaluate.GridLaps(laps.tracks, laps=2, cap=None)
        try:
            drive_rows = evaluate.drives(full_laps, policy, args.eval_drives, args.eval_jitter)
        finally:
            full_laps.close()
        laps2 = [r for r in drive_rows if r["drive"] == 0]
        evaluate.write_laps(laps2, run_dir / "eval" / f"{step:010d}-laps2.csv")
        evaluate.write_laps(drive_rows, run_dir / "eval" / f"{step:010d}-laps2-drives.csv")
        metrics |= evaluate.summarize_laps(laps2, split_of, "laps2") \
            | evaluate.summarize_drives(drive_rows, split_of, "drives2")
    wandb.log(
        {f"3_eval/{k}": v for k, v in metrics.items()}
        | {"5_perf/eval_seconds": time.time() - t0, "global_step": step}
    )
    ckpt = {
        "agent": agent.state_dict(),
        "obs_mean": norm.obs_rms.mean,
        "obs_var": norm.obs_rms.var,
        "epsilon": norm.epsilon,
        "obs_fixed": norm.fixed,  # rlpilot: inputs that skip the normalization
        "args": vars(args),
        "step": step,
        "metrics": metrics,
    }
    torch.save(ckpt, run_dir / "checkpoints" / f"{step:010d}.pt")
    score = metrics[
        "validation/nominal/survival"
    ]  # best/ = nominal survival on validation tracks
    if score > best:
        torch.save(ckpt, run_dir / "checkpoints" / "best.pt")
        best = score
    tqdm.write(  # rlpilot: above the progress bar
        f"eval at {step}: validation nominal survival {score:.3f} (best {best:.3f}), lap pace "
        f"{metrics['validation/lap/pace']:.3f}, lap clean {metrics['validation/lap/clean']:.3f}; train nominal survival "
        f"{metrics['train/nominal/survival']:.3f}, lap pace {metrics['train/lap/pace']:.3f}; {time.time() - t0:.0f} s"
    )
    torch.set_num_threads(args.rollout_threads)
    return best


if __name__ == "__main__":
    args = tyro.cli(Args)
    observation.configure(args.obs_height, args.fixed_gear_inputs, args.lookahead_step, args.obs_history,
                          args.critic_privileged, args.lookahead_far, args.road_scale, args.obs_reach,
                          args.road_frame)  # rlpilot: before any env or policy
    rlpilot.env.RECYCLE_RESETS = args.recycle_resets  # rlpilot: before any env, the eval's included
    if args.recurrent != "none":  # rlpilot: the graphs have no state, and minibatches are whole envs
        args.rollout_device, args.cuda_graph = "cpu", False
        if args.num_envs % args.num_minibatches:
            raise ValueError("--recurrent: num_envs must be a multiple of num_minibatches (minibatches are envs)")
    controls.configure(args.gearbox, args.auto_upshift)  # rlpilot
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size
    if args.rollout_device == "auto":  # rlpilot: recorded as resolved (on CUDA the draws come from another stream)
        cuda_update = args.update_device == "cuda" or (
            args.update_device == "auto" and torch.cuda.is_available() and args.cuda)
        args.rollout_device = "cuda" if cuda_update else "cpu"
    run_name = f"{args.exp_name}__{args.seed}__{int(time.time())}"  # rlpilot: no env_id
    run_dir = Path("runs") / run_name  # rlpilot
    (run_dir / "checkpoints").mkdir(parents=True)  # rlpilot
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2))  # rlpilot
    wandb.init(
        project=args.wandb_project_name,
        entity=args.wandb_entity,
        config=vars(args),  # rlpilot: replaces the hyperparameters text
        name=run_name,
        group=args.exp_name,  # rlpilot: the seeds of one setup share a group (mean + band in the UI)
        dir=str(run_dir),  # rlpilot: wandb's local files go in the run's folder
        save_code=True,
        mode=None if args.track else "disabled",  # rlpilot: disabled = wandb.log does nothing
    )  # rlpilot: no sync_tensorboard (no TensorBoard), no monitor_gym (no videos)
    for section in ("2_ppo", "3_eval", "4_driving", "5_perf"):  # rlpilot: plot against env steps
        wandb.define_metric(f"{section}/*", step_metric="global_step")
    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    # rlpilot: two devices. The update trains `learner` on the update device (the same module when that is the CPU),
    # copied back into `agent` (CPU) after each update. The rollout and the evals run `agent` on the CPU, or with
    # --rollout-device cuda (auto on a CUDA machine) `learner` itself, as CUDA graphs (GraphedPolicy, GraphedEval).
    if args.update_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    else:
        device = torch.device(args.update_device)
    cpu = torch.device("cpu")

    # env setup
    envs, norm = make_env(args)  # rlpilot

    agent = Agent(envs, args.hidden, args.hold_bias, args.activation, args.first_gain, args.learned_std,
                  args.pedal_std_floor, args.steer_std_floor, args.std_max, args.encoder, args.conv_width,
                  args.conv_out, actor_dim=observation.ACTOR_DIM, body=args.body, res_blocks=args.res_blocks,
                  recurrent=args.recurrent, attn_dim=args.attn_dim, attn_layers=args.attn_layers,
                  attn_heads=args.attn_heads, mirror=args.mirror)  # rlpilot: hidden width, hold bias, encoder, body, memory; CPU
    learner = agent if device == cpu else copy.deepcopy(agent).to(device)  # rlpilot
    # rlpilot: fused Adam on CUDA (one kernel for every parameter instead of a dozen per tensor)
    use_graph = device.type == "cuda" and args.cuda_graph  # rlpilot
    if use_graph:  # rlpilot: Adam inside a CUDA graph: its step count and lr live on the GPU
        optimizer = optim.Adam(learner.parameters(), lr=torch.tensor(args.learning_rate, device=device), eps=1e-5,
                               capturable=True, foreach=True)
    else:
        optimizer = optim.Adam(learner.parameters(), lr=args.learning_rate, eps=1e-5,
                               **({"fused": True} if device.type == "cuda" else {}))
    losses_fn = minibatch_losses  # rlpilot: --update-compile
    if args.update_compile and not use_graph:
        losses_fn = torch.compile(minibatch_losses)

    # ALGO Logic: Storage setup
    # rlpilot: on the CPU, where the rollout runs (the batch goes to the update device once per update)
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape)
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape)
    logprobs = torch.zeros((args.num_steps, args.num_envs))
    rewards = torch.zeros((args.num_steps, args.num_envs))
    dones = torch.zeros((args.num_steps, args.num_envs))
    values = torch.zeros((args.num_steps, args.num_envs))
    steer_scales = torch.ones((args.num_steps, args.num_envs))  # rlpilot: see steer_noise_scale
    shift_masks = torch.ones((args.num_steps, args.num_envs))  # rlpilot: see shift_mask
    stds = torch.zeros((args.num_steps, args.num_envs, 2))  # rlpilot: the std applied, for the logs
    speeds = torch.zeros((args.num_steps, args.num_envs))  # rlpilot: m/s, for the logs
    means = torch.zeros((args.num_steps, args.num_envs, 2))  # rlpilot: the Gaussian's mean, for the logs

    # TRY NOT TO MODIFY: start the game
    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.Tensor(next_obs)
    next_done = torch.zeros(args.num_envs)
    state = agent.initial_state(args.num_envs) if agent.recurrent else None  # rlpilot: --recurrent, per env
    colored = ColoredNoise(args.num_envs, args.noise_beta, args.noise_dims, args.seed) if args.noise_beta > 0 \
        else None  # rlpilot: off = probs.sample(), as CleanRL
    rollout_policy = eval_policy = None  # rlpilot: --rollout-device
    if args.rollout_device == "cuda":
        if device.type != "cuda":
            raise ValueError("--rollout-device cuda needs the update on CUDA too (--update-device cuda or auto)")
        rollout_policy = GraphedPolicy(learner, args.num_envs, envs.single_observation_space.shape[0], device,
                                       noise=colored is not None)
        eval_policy = GraphedEval(learner, device)
    elif args.rollout_device != "cpu":
        raise ValueError(f"--rollout-device: auto, cpu or cuda, not {args.rollout_device!r}")
    torch.set_num_threads(args.rollout_threads)  # rlpilot
    next_eval, best = args.eval_every, -1.0  # rlpilot
    backwards = deque(maxlen=200)  # rlpilot: did crashed starts facing backwards escape (not fail), the last 200
    suite = laps = None
    if args.eval_every > 0:  # rlpilot: --eval-every 0 = no evaluation, no eval workers
        suite = evaluate.Suite(
            [r for r in evaluate.load_suite(("validation", "train")) if r["tier"] in args.eval_tiers],
            args.eval_workers,
        )  # rlpilot: the eval's workers, up for the whole run (starting them takes ~12 s)
        laps = evaluate.GridLaps(load_split()["validation"] + load_split()["train"], laps=1)  # rlpilot: same
    bar = tqdm(total=args.num_iterations * args.batch_size, unit="step", unit_scale=True, desc="train",
               dynamic_ncols=True, smoothing=0.05)  # rlpilot: replaces the SPS print
    # rlpilot: wall seconds per phase (5_perf/*, and a summary at the end): the policy's forward passes in the rollout,
    # the env steps (the simulator and the env's Python, resets included), the update, the evals
    clock = time.perf_counter
    spent = dict.fromkeys(("policy", "env", "update", "eval"), 0.0)
    run_t0 = clock()

    for iteration in range(1, args.num_iterations + 1):
        iter_t0, iter_spent = clock(), dict(spent)  # rlpilot
        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / (
                (args.anneal_timesteps or args.total_timesteps) // args.batch_size
            )  # rlpilot: was / args.num_iterations
            if args.lr_decay_start > 0:  # rlpilot: --lr-decay-start, flat then linear to 0
                horizon = args.anneal_timesteps or args.total_timesteps
                done_steps = (iteration - 1) * args.batch_size
                frac = min(1.0, max(0.0, (horizon - done_steps) / max(horizon - args.lr_decay_start, 1)))
            lrnow = frac * args.learning_rate
            set_lr(optimizer, lrnow)  # rlpilot: in place on a tensor lr
        if args.lost_control_ramp[1] > 0:  # rlpilot: --lost-control-ramp, like width_fade
            lo, hi = args.lost_control_ramp
            done_steps = (iteration - 1) * args.batch_size
            norm.env.reward.lost_cost = args.lost_control_cost * min(1.0, max(0.0, (done_steps - lo) / max(hi - lo, 1)))
        if args.width_fade > 0:  # rlpilot: --width-fade, set before the rollout (the env computes the reward)
            norm.env.reward.width_bonus = args.width_bonus * max(0.0, 1.0 - (iteration - 1) * args.batch_size
                                                                 / args.width_fade)
        if args.line_fade > 0:  # rlpilot: --line-fade, the same way
            norm.env.reward.line_bonus = args.line_bonus * max(0.0, 1.0 - (iteration - 1) * args.batch_size
                                                               / args.line_fade)
        if args.mistake_share > 0 and args.mistake_fade > 0:  # rlpilot: --mistake-fade
            done_steps = (iteration - 1) * args.batch_size
            left = (args.total_timesteps - done_steps) / max(args.total_timesteps - args.mistake_fade, 1)
            envs.unwrapped.mistake_share = args.mistake_share * min(1.0, max(0.0, left))

        ended = []  # rlpilot: statistics of the episodes that ended during this rollout
        logs = {}  # rlpilot: this iteration's metrics, one wandb.log at its end
        init_state = state.clone() if state is not None else None  # rlpilot: the memory the sequences start from
        for step in range(0, args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            # ALGO LOGIC: action logic
            t_policy = clock()  # rlpilot
            with torch.no_grad():
                speed = car_speed(norm, next_obs)  # rlpilot: once, for the three uses below
                steer_scales[step] = steer_noise_scale(norm, next_obs, args, speed)  # rlpilot
                shift_masks[step] = shift_mask(norm, next_obs, speed)  # rlpilot
                noise = None if colored is None else torch.as_tensor(colored.draw(), dtype=torch.float32)  # rlpilot
                if rollout_policy is not None:  # rlpilot: --rollout-device cuda, a graph replay
                    action, logprob, value, std, mean = rollout_policy(next_obs, steer_scales[step], shift_masks[step],
                                                                       noise)
                else:
                    rec = {} if state is None else {"state": state, "done": next_done}  # rlpilot: --recurrent
                    action, logprob, _, value = agent.get_action_and_value(next_obs, steer_scale=steer_scales[step],
                                                                           shift_mask=shift_masks[step], noise=noise,
                                                                           entropy=False, **rec)  # rlpilot: unused
                    std, mean = agent.last_std, agent.last_mean
                    if state is not None:
                        state = agent.last_state
                values[step] = value.flatten()
                stds[step], speeds[step] = std, speed  # rlpilot
                means[step] = mean  # rlpilot
            actions[step] = action
            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            t_env = clock()  # rlpilot
            spent["policy"] += t_env - t_policy
            next_obs, reward, terminations, truncations, infos = envs.step(
                action.numpy()  # rlpilot: on the CPU already
            )
            spent["env"] += clock() - t_env  # rlpilot
            next_done = np.logical_or(terminations, truncations)
            if colored is not None:  # rlpilot: a fresh noise sequence for each new episode
                colored.refresh(np.flatnonzero(next_done))
            # rlpilot: a time-limit cut isn't the end of the task: bootstrap from the value of the state it cut at.
            # CleanRL treats it like a crash (done = terminated | truncated, no value after it). infos["final_obs"]
            # is the last observation (the returned one is already the next episode's first).
            if truncations.any():
                cut = np.flatnonzero(truncations)
                with torch.no_grad():
                    final = torch.Tensor(infos["final_obs"][cut])
                    reward = reward.copy()
                    rec = {} if state is None else {"state": state[torch.as_tensor(cut)]}  # rlpilot: carried on
                    reward[cut] += (
                        args.gamma * agent.get_value(final, **rec).flatten().numpy()
                    )
            rewards[step] = torch.tensor(reward).view(-1)
            next_obs, next_done = (
                torch.Tensor(next_obs),
                torch.Tensor(next_done),
            )

            if "episode_end" in infos:  # rlpilot: our env's per-episode statistics
                e, m = infos["episode_end"], infos["_episode_end"]
                ended += [
                    {k: float(v[i]) for k, v in e.items()} for i in np.flatnonzero(m)
                ]

        # rlpilot: log the rollout's episodes (CleanRL printed each episode's return)
        if ended:
            for k in (
                "return",
                "seconds",
                "distance",
                "failed_near_start",
                "shifts_per_min",
                "refused_shifts",
                "offroad_frac",
                "mean_speed",
                *(f"reward_{c}" for c in COMPONENTS),  # every component, as reward.py lists them
                "lost_contact",
                "lost_backwards",
                "lost_far_off",
                "damage",
            ):
                logs[f"4_driving/{k}"] = np.mean([x[k] for x in ended])
            racing = envs.unwrapped
            if (args.mistake_share > 0 or args.slow_share > 0) and racing.random_starts:  # rlpilot: starts moved
                if args.mistake_share > 0:
                    logs["4_driving/spot_start_share"] = racing.spot_starts / racing.random_starts
                    logs["4_driving/mistake_share"] = racing.mistake_share
                if args.slow_share > 0:
                    logs["4_driving/slow_start_share"] = racing.slow_starts / racing.random_starts
                racing.spot_starts = racing.slow_starts = racing.random_starts = 0
            for code, name in enumerate(ENDS):
                logs[f"4_driving/end/{name}"] = np.mean([x["end"] == code for x in ended])
            backwards += [x["end"] not in FAILED for x in ended  # rlpilot: crashed starts facing backwards
                          if x["kind"] == CRASHED and abs(x["start_yaw"]) >= evaluate.BACKWARDS_YAW]
            if backwards:  # ~1 such episode per rollout: a window over the last ones
                logs["4_driving/backwards_escape"] = np.mean(backwards)
            for code, name in enumerate(KINDS):
                mine = [x for x in ended if x["kind"] == code]
                if mine:
                    logs[f"4_driving/failed_near_start/{name}"] = np.mean(
                        [x["failed_near_start"] for x in mine]
                    )
        # rlpilot: the policy's std (before any speed scaling; with --learned-std, its mean over the rollout), then the
        # std applied (after it), overall, at low speed and at high speed
        policy_std = (stds / torch.stack([steer_scales, torch.ones_like(steer_scales)], -1)).reshape(-1, 2).mean(0)
        logs["2_ppo/std_steer"], logs["2_ppo/std_pedal"] = policy_std.tolist()
        logs["2_ppo/std_steer_applied"] = stds[..., 0].mean().item()
        for band, sel in (("slow", speeds < 20), ("fast", speeds > 40)):  # m/s
            if sel.any():
                logs[f"2_ppo/std_steer_{band}"] = stds[..., 0][sel].mean().item()
                logs[f"2_ppo/std_pedal_{band}"] = stds[..., 1][sel].mean().item()

        # bootstrap value if not done
        with torch.no_grad():
            rec = {} if state is None else {"state": state, "done": next_done}  # rlpilot: --recurrent
            next_value = agent.get_value(next_obs, **rec).reshape(1, -1)
            advantages = torch.zeros_like(rewards)  # rlpilot: on the CPU (256 tiny steps: faster than on a GPU)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = (
                    rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                )
                advantages[t] = lastgaelam = (
                    delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                )
            returns = advantages + values

            # rlpilot: the std's pressure, per speed band: the mean of A * (z^2 - 1), A the normalized advantage and z
            # how far the sampled action strayed from the mean in stds. It's the policy gradient on log std (at ratio
            # 1): > 0 the noise paid and PPO raises the std there, < 0 it cost and PPO lowers it, ~0 no signal
            z = (actions[..., :2] - means) / stds
            adv = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            pressure = adv[..., None] * (z**2 - 1)
            for band, sel in (("slow", speeds < 20), ("fast", speeds > 40)):  # m/s
                if sel.any():
                    logs[f"2_ppo/std_pressure_steer_{band}"] = pressure[..., 0][sel].mean().item()
                    logs[f"2_ppo/std_pressure_pedal_{band}"] = pressure[..., 1][sel].mean().item()

        # flatten the batch
        # rlpilot: and move it to the update device, once (by name: minibatch_losses reads it)
        batch = {
            "obs": obs.reshape((-1,) + envs.single_observation_space.shape),
            "logprobs": logprobs.reshape(-1),
            "actions": actions.reshape((-1,) + envs.single_action_space.shape),
            "advantages": advantages.reshape(-1),
            "returns": returns.reshape(-1),
            "values": values.reshape(-1),
            "steer_scales": steer_scales.reshape(-1),  # rlpilot
            "shift_masks": shift_masks.reshape(-1),  # rlpilot
        }
        if state is not None:  # rlpilot: --recurrent: resets inside the sequences, and where they start from
            batch["dones"], batch["init_state"] = dones.reshape(-1), init_state

        # Optimizing the policy and value network
        t_update = clock()  # rlpilot
        torch.set_num_threads(args.update_threads)  # rlpilot
        if use_graph:  # rlpilot: --cuda-graph, captured at the first update
            if iteration == 1:
                graphed = GraphedStep(learner, optimizer, args, {k: v.shape[1:] for k, v in batch.items()}, device)
            graphed.load(batch)
            step_fn = graphed.step
        else:
            batch = {k: v.to(device) for k, v in batch.items()}
            step_fn = lambda mb, envs_=None: minibatch_step(learner, optimizer, args, batch, mb, losses_fn,  # noqa: E731
                                                            mb_envs=envs_)
        b_inds = np.arange(args.batch_size)
        if agent.recurrent:  # rlpilot: minibatches of whole envs (their num_steps in time order)
            env_inds, per_mb = np.arange(args.num_envs), args.num_envs // args.num_minibatches
            t_rows = torch.arange(args.num_steps, device=device)[:, None] * args.num_envs
        # rlpilot: the per-minibatch statistics stay tensors on the update device until the update is over: a .item()
        # per minibatch waits for the GPU each time (3 x 32 waits per update)
        clipfracs = []
        grad_norms = []  # rlpilot: before clipping, one per minibatch
        epoch_kls = []  # rlpilot: per epoch, the mean approx_kl of its minibatches (each measured before its own step)
        for epoch in range(args.update_epochs):
            if agent.recurrent:  # rlpilot
                np.random.shuffle(env_inds)
                epoch_kls.append([])
                for start in range(0, args.num_envs, per_mb):
                    mb_envs = torch.as_tensor(env_inds[start:start + per_mb], device=device)
                    approx_kl, clipfrac, grad_norm, old_approx_kl, pg_loss, v_loss, entropy_loss = step_fn(
                        (t_rows + mb_envs[None, :]).reshape(-1), mb_envs)
                    epoch_kls[-1].append(approx_kl)
                    clipfracs.append(clipfrac)
                    grad_norms.append(grad_norm)
                continue
            np.random.shuffle(b_inds)
            d_inds = torch.as_tensor(b_inds, device=device)  # rlpilot: one copy per epoch, not one per minibatch
            epoch_kls.append([])
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = d_inds[start:end]
                # rlpilot: CleanRL's losses and step, in minibatch_losses / minibatch_step
                approx_kl, clipfrac, grad_norm, old_approx_kl, pg_loss, v_loss, entropy_loss = step_fn(mb_inds)
                epoch_kls[-1].append(approx_kl)  # rlpilot
                clipfracs.append(clipfrac)
                grad_norms.append(grad_norm)  # rlpilot: logged

            if args.target_kl is not None and approx_kl > args.target_kl:
                break
        torch.set_num_threads(args.rollout_threads)  # rlpilot
        if learner is not agent:  # rlpilot: the rollout's copy gets the new weights
            agent.load_state_dict(learner.state_dict())
        # rlpilot: the update's statistics, back as numbers in one go
        epoch_kls = [torch.stack(k).tolist() for k in epoch_kls]
        clipfracs = torch.stack(clipfracs).tolist()
        grad_norms = torch.stack(grad_norms).tolist()
        spent["update"] += clock() - t_update  # rlpilot: .tolist() waited for the device

        y_pred, y_true = values.reshape(-1).numpy(), returns.reshape(-1).numpy()  # rlpilot: the CPU copies
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        # rlpilot: grouped under 2_ppo and 5_perf, logged to W&B; old_approx_kl dropped
        logs["2_ppo/learning_rate"] = float(optimizer.param_groups[0]["lr"])
        logs["2_ppo/width_bonus"] = norm.env.reward.width_bonus  # rlpilot
        logs["2_ppo/line_bonus"] = norm.env.reward.line_bonus  # rlpilot
        logs["2_ppo/value_loss"] = v_loss.item()
        logs["2_ppo/policy_loss"] = pg_loss.item()
        logs["2_ppo/entropy"] = entropy_loss.item()
        logs["2_ppo/approx_kl"] = approx_kl.item()
        # rlpilot: approx_kl above is one minibatch of the last epoch run, before its own step. These read the update
        # as a whole: kl_start = the first minibatch before any step (rollout vs update policy: should be ~0),
        # kl_first_epoch / kl_last_epoch = the mean over an epoch's minibatches, epochs_done (< update_epochs if
        # --target-kl stopped it)
        logs["2_ppo/kl_start"] = epoch_kls[0][0]
        logs["2_ppo/kl_first_epoch"] = float(np.mean(epoch_kls[0]))
        logs["2_ppo/kl_last_epoch"] = float(np.mean(epoch_kls[-1]))
        logs["2_ppo/epochs_done"] = len(epoch_kls)
        logs["2_ppo/clipfrac"] = np.mean(clipfracs)
        logs["2_ppo/grad_norm"] = np.mean(grad_norms)  # rlpilot: before clipping
        logs["2_ppo/grad_clipped"] = np.mean(np.array(grad_norms) > args.max_grad_norm)  # rlpilot: share clipped
        logs["2_ppo/explained_variance"] = explained_var
        bar.update(args.batch_size)  # rlpilot
        bar.set_postfix(
            sps=int(global_step / (time.time() - start_time)),
            ret=f"{np.mean([x['return'] for x in ended]):.0f}" if ended else "-",
            speed=f"{np.mean([x['mean_speed'] for x in ended]):.1f}" if ended else "-",
            best=f"{best:.3f}" if best >= 0 else "-",
            refresh=False,
        )
        logs["5_perf/SPS"] = int(global_step / (time.time() - start_time))
        # rlpilot: this iteration's seconds per phase (the eval's, if any, is 5_perf/eval_seconds at its own step)
        for k in ("policy", "env", "update"):
            logs[f"5_perf/{k}_seconds"] = spent[k] - iter_spent[k]
        logs["5_perf/other_seconds"] = clock() - iter_t0 - sum(spent[k] - iter_spent[k] for k in spent)
        wandb.log(logs | {"global_step": global_step})  # rlpilot

        if args.eval_every <= 0:  # rlpilot: no evals: just the last checkpoint
            if iteration == args.num_iterations:
                torch.save({"agent": agent.state_dict(), "obs_mean": norm.obs_rms.mean, "obs_var": norm.obs_rms.var,
                            "epsilon": norm.epsilon, "obs_fixed": norm.fixed, "args": vars(args), "step": global_step,
                            "metrics": {}}, run_dir / "checkpoints" / f"{global_step:010d}.pt")
        elif (
            global_step >= next_eval or iteration == args.num_iterations
        ):  # rlpilot: evaluate and checkpoint
            t_eval = clock()  # rlpilot
            if iteration == args.num_iterations:  # rlpilot: the training workers are done: free them before the
                envs.close()  # final eval starts its own (3 runs at once ran out of RAM there, 2026-12-05)
            bar.set_description("eval")  # rlpilot
            best = run_eval(
                agent, norm, args, global_step, run_dir, best, suite, laps,  # rlpilot: agent: CPU; graphed: CUDA
                final=iteration == args.num_iterations, graphed=eval_policy,
            )
            bar.set_description("train")
            next_eval += args.eval_every
            spent["eval"] += clock() - t_eval  # rlpilot

    bar.close()  # rlpilot
    total = clock() - run_t0  # rlpilot: where the run's time went
    print(f"time: {total / 60:.1f} min = " + ", ".join(f"{k} {v / 60:.1f}" for k, v in spent.items())
          + f", other {(total - sum(spent.values())) / 60:.1f} (policy and env: the rollout's); "
          f"{global_step / max(total - spent['eval'], 1e-9):.0f} steps/s training", flush=True)
    envs.close()
    if suite is not None:  # rlpilot
        suite.close()
        laps.close()
    wandb.finish()  # rlpilot: waits for the last uploads
