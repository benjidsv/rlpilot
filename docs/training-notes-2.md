# Training notes 2

Continues [training-notes.md](training-notes.md) (sections 1-10: eval, optimizer, mistake starts, e4, conv encoder,
architecture round).

### Starting point (2026-12-06)

The architecture round (training-notes.md section 10) found that what pays is how the network reads the road ahead:
the 1D conv over the lookahead points gave +3 points of pace (median +5.1 vs +1.9) and about 27% fewer losses
(11.1 vs 15.2 /100km), with no slow seeds in 24. The privileged critic adds a mild gain on top (losses 9.6, val 1.0).
Body size, memory (LSTM, frame history), gamma and lambda did nothing or worse.

Today's road input: both edges at 21 points from -20 to 300 m (dense near the car), in the car's frame, forward x / 100
and left y / 50, then the trainer's running normalization per input (as every input except the gear one-hots and the
shift cooldown, obs.FIXED). Heights were tried once, on the MLP (`--obs-height centre`, 1 seed, 2026-12-04): 2.7%
slower on every kind of track, read as "21 more flat inputs, the MLP learns slower", left for the conv.

## 1. Observation round: plan (user, 2026-12-06)

Do steps 1-2 first and report back before launching any training.

1. **Horizon check (no training).** For the fastest car/track in the training set, compute
   braking distance = (v_top² - v_corner²) / (2 a_brake), with a_brake around 12-15 m/s² (estimate it from logs if
   possible). Target horizon >= that distance + 1.5 s of travel at v_top. If 300 m is short, propose extra far points
   (e.g. 350, 400, 450, 500 m) to add to the baseline.

2. **Failure diagnosis from existing eval logs (no training).** For losses of control, classify where they start:
   under braking / at turn-in (arriving too fast) vs mid-corner / on exit (already sliding). Also confirm the earlier
   finding that downhill approaches are over-represented. Give counts or proportions per category.

3. **Arm A, heights (top priority).** The existing height flag ("edges" variant) as 2 extra conv input channels:
   - height relative to the car's current z (never absolute), or slope;
   - banking = z_left - z_right.

   Requirements:
   - zero-initialise the first conv layer's weights for the new channels, so the run starts exactly at the baseline;
   - a fixed physical scale shared across all points (no running obs normalisation on road channels; running
     normalisation stays on for the car inputs only);
   - check that all road channels are on a sensible fixed scale (raw metres up to 300 are too large).

4. **Arm B, chosen from the step 2 result**, behind a flag:
   - if losses mostly start under braking / at turn-in: a time-to-reach channel s / max(v, 5 m/s) per point
     (s = distance along the centreline), fixed scale;
   - if losses mostly start mid-corner / on exit: a road-aligned frame. Rotate the road points so the x-axis follows
     the road tangent at the car's position instead of the car's heading, so yaw no longer swings far points.
     Heading-to-road and offset already stay in the car inputs.

5. **(Optional, scaffold only, don't launch) Equivariant left/right-mirror policy.** The policy mean is symmetrised
   (average f(s) with mirror(f(mirror(s)))), steering std is the same for left and right, and the critic is
   mirror-invariant. Mirroring rules:
   - road: swap left/right channels AND negate y;
   - car inputs: flip the sign of yaw rate, lateral accel, heading-to-road, offset, steering (action and last-steer
     input); pedals, rpm, gear and speed stay unchanged;
   - privileged critic inputs: swap left/right wheels, flip slip-angle signs, flip the bot line's lateral offset.

   Unit tests: mirror(mirror(s)) == s, and V(s) == V(mirror(s)).

**Protocol**: 6 seeds per arm, 20M steps, 3 runs in parallel on one GPU (desktop), same seeds across arms. If there's
a free slot, rerun a few baseline seeds in the same batch to control for drift. Report gap (mean and median), losses
train / val, clean rate. Don't change anything else in the baseline. Show the diffs and the results of steps 1-2 before
starting runs.

Notes for the build (mine, from the code as it is):
- the current x / 100, y / 50 scaling goes through the running normalization afterwards, so the conv sees a
  different scale per point and per channel; requirement 3 changes that for the road channels, which is itself a
  change to the baseline's inputs: a baseline arm with the fixed road scale and no heights may be needed to separate
  the two
- `.wt/arch` holds the round's code, not yet in the main tree; the new arms build on it

## 2. Steps 1-2 results (2026-12-06, no training)

### Horizon (step 1)

From the bot's fastest lap on every train and validation track (speed per metre, smoothed over 9 m). A braking zone
runs from a speed peak to the next minimum, with a drop of more than 8 m/s.
- Fastest tracks: ole-road-1 280 km/h, longjour 279, hidden-valley 271, kurpfalzring 267, spring 265.
- Deceleration (165 zones with more than a 72 km/h drop): over the whole zone, median 7.0 m/s² (p90 8.4); peak over
  10 m, median 9.6 (p90 11.5). So the car brakes at about 10-12 m/s², the low end of the 12-15 guess.
- Formula, worst zone (longjour 278 -> 85 km/h) plus 1.5 s at 278 km/h (116 m): a = 10 gives 387 m, a = 12 gives
  342 m, a = 15 gives 297 m. Zones over 300 m: 14 at a = 10, 7 at a = 12.
- The bot's own zones (it brakes more gently than flat out) plus 1.5 s: 38 of 165 need more than 300 m, 18 more
  than 350, 6 more than 400, 2 more than 450 (longjour 499, hidden-valley 464).

**300 m is short** on the fastest tracks. Proposal: add 350, 400, 450 m to the 21 points (24 points). That covers the
formula at a = 10 and all but 2 of the bot's zones. The agent is faster than the bot, so its own zones are a bit longer.
Script: `.wt/arch/scripts/analysis/horizon.py`.

### Where losses of control happen (step 2)

From the final drives eval (20M) of 12 baseline runs (conv 6 + conv-priv 6: 772 incidents) and the 12 m3 control
runs (1140). Each incident is recorded where its outcome starts: the first wall contact, facing backwards, or going far
off. That comes later than the mistake, so it's also classified at the point 1 s earlier (at the bot's speed there).
Corner phases come from the bot's speed and the centreline curvature:
- braking (straight): bot slowing, before turn-in
- turn-in: from where the curvature passes half its peak, until the bot is within 5% of its apex speed
- mid-corner: within 5% of the apex speed
- exit: speeding up again, up to 250 m

| | braking | turn-in | mid-corner | exit | bend without a braking zone* |
|---|---|---|---|---|---|
| baseline, at the loss | 5% | 7% | 10% | 38% | 40% |
| baseline, 1 s before | 16% | 1% | 37% | 17% | 28% |
| m3 control, at the loss | 6% | 11% | 7% | 33% | 43% |
| m3 control, 1 s before | 19% | 2% | 26% | 18% | 34% |

\* 95-98% of these are in bends tighter than 150 m radius where the bot slows by less than 8 m/s: sweepers, kinks,
chicanes.

- **Mostly in the corner, not on arrival.** Braking and turn-in are 11-18% at the loss and 17-22% one second
  before. Most incidents happen mid-corner, on exit, or in fast bends the bot barely brakes for.
- Caveat: the logs give where, not why. Running wide on exit can still come from arriving too fast; the eval doesn't
  log the car's speed, so this can't be told apart. An eval-only telemetry pass would settle it: the baseline
  checkpoints, recording speed against the bot's at the same point, brake and slip over the 3 s before each incident.
- **Downhill: not confirmed as a general effect.**
  - Incidents per pass of each braking corner, by the gradient of its braking zone: steeper than 3% uphill 27.5
    (x1000), -3 to +3% 32.4, +3 to +6% 30.1, steeper than 6% downhill 160.8 (baseline). The control looks alike.
  - But the steep-downhill figure is 2 corners of 11: allondaz (8.6%, 36 incidents) and inuksuk (16.1%, 47). The
    other 9, Corkscrew's two included, have none.
  - By apex-speed tercile, downhill corners lose more only in the middle third (48 vs 32 per 1000 passes).
- Arm B by the plan's rule, from the logs alone: road-aligned frame. **Overturned by the telemetry below.**

Script: `.wt/arch/scripts/analysis/loss_phases.py <runs_root> <group>...` (group = run-name prefix; the 12 baseline and 12 control runs were pooled under one prefix each by symlinks).

### Telemetry: why (step 2b, 2026-12-06, eval only)

`scripts/analysis/loss_telemetry.py` replays the final drives eval (deterministic: the same incidents as the run's own eval,
14/15/17/17 vs 14/15/17/16 on conv s1) and records every step: the car's state, the 4 tyres' slip against their
peak-grip slip, the actions. Run on the 12 baseline checkpoints (6 conv, 6 conv-priv, 20M), about 35 s each on the
desktop. `scripts/analysis/telemetry_report.py` reads the traces: 766 incidents (contact 460, far off 277, backwards
29).

**The slide starts well before the loss** (90% of incidents have one; median lead 1.55 s, p90 2.9 s). Slide start =
going back from the loss while a tyre is past its peak-grip slip.

| where the slide starts | share | speed / bot's there (median) | pedal: braking / coast / throttle |
|---|---|---|---|
| braking (straight) | 33% | 1.38 | 224 / 1 / 4 |
| turn-in | 7% | 1.10 | 27 / 11 / 12 |
| mid-corner | 22% | 1.36 | 67 / 26 / 58 |
| exit | 13% | 1.06 | 5 / 19 / 63 |
| bend without a braking zone | 25% | 1.05 | 91 / 16 / 67 |

- 64% of the slides start under braking or before the apex; 30% under throttle (exits, power slides).
- Two reasons to read this with care. Past-peak slip is common in hard braking (8.6% of clean driving is past it), so
  some "slides" under braking are the car braking at the limit. And a car that brakes later than the bot is far
  above the bot's speed in any braking zone.

**The fair test: each corner against itself.** Speed where the turn-in starts, on the passes that lost control
(between the braking point and the exit) against the clean passes of the same corner. 52 corners with both, 457 lost
passes, 15,437 passes in all.

| entry speed vs the corner's clean mean | lost passes | clean passes |
|---|---|---|
| median | +3.8% | 0 |
| faster by > 2% | 60% | 37% |
| faster by > 5% | 42% | 18% |
| faster by > 10% | 18% | 3% |
| slower by > 2% | 17% | 34% |

**Arriving too fast is the main cause**, not the minority the logs suggested: the logs place the loss where it lands
(exit, the wall), and the mistake is earlier. About half of the braking-corner losses come in faster than the car's
own clean passes; the rest (and the bends without a braking zone, 25%) are slides in the corner. By the plan's rule,
**arm B = time-to-reach channel**; the road-aligned frame would be second.

## 3. Build (2026-12-06): control, arm A, arm B

Worktree `.wt/arch`, uncommitted. The mirror and the road-aligned frame are left for later (user).
- obs.configure(far=, road_scale=, reach=), height "bank". train.py `--lookahead-far`, `--road-scale`, `--obs-reach`,
  `--obs-height bank`; eval.py reads them from checkpoints. Old checkpoints load unchanged.
- **Fixed road scale**: x and y / k(s), k = 5 m + |s| / 2; height 16 dz / k(s) (centreline against the road at the
  car); banking / 0.5 m; time to reach = clip(s / max(speed_x, 5 m/s), -4, 20 s) / 5. All road channels are FIXED (no
  running normalization); the car's and the critic's inputs keep it.
- **Zero-init** (train.first_conv): channels past the 4 edge channels start at zero weight, and the 4 are drawn from
  the same random numbers as a 4-channel layer. Checked: arm A and B networks equal the control's at init (all other
  parameters identical, actor mean and value identical with random values in the new channels).
- Sweep variants: `obs-control` (m3 + conv + privileged critic + points to 500 m + fixed scale), `obs-height` (+
  bank), `obs-reach` (+ reach).
- Smoke (desktop, 400k steps each, 3 at once): all 3 train and evaluate. Channel spreads from the runs' input stats
  (early, crashing driving): edges ~1.0-1.1 from 20 m to 500 m, up to 2 at the car's own point (the car off the road);
  height 0.8-1.0; banking 0.9; time to reach 0.2 (near) to 1.1, saturating at the 20 s clip far out at low speed.

## Runs

### Observation round (2026-12-06 20:02 to 12-07 00:17, desktop, 20M, 6 seeds, 3 at once)

Prefix `dk20m-`. Baseline = m3-conv-priv: Mac `tr20m-` 6 seeds plus 3 desktop drift seeds (`dk20m-m3-conv-priv` 1-3,
gap +6.3, losses 11.4: no drift against the Mac's +5.5, 9.6).

| arm | gap tr (mean / median) | losses /100km tr / va | clean tr |
|---|---|---|---|
| m3-conv-priv (baseline, one run per seed) | +5.9 / +6.0 | 10.5 / 2.8 | 0.69 |
| obs-control (+ points to 500 m, fixed road scale) | +5.3 / +5.5 | 18.0 / 6.1 | 0.53 |
| obs-height (control + height, banking) | +5.8 / +5.8 | 16.7 / 4.3 | 0.60 |
| obs-reach (control + time to reach) | +5.8 / +5.7 | 17.1 / 3.7 | 0.56 |

- **The control's input change costs safety**: about 70% more losses than the baseline (p 0.99 for "worse" by
  permutation), pace unchanged. obs-control seed 4 is a bad seed (30.6, gap +4.0), but without it the control is still
  at 15.5.
- **Heights and time to reach do nothing measurable on top of the control**: losses 16.7 and 17.1 vs 18.0 (p 0.37,
  0.40), pace +0.5 (p 0.09 both). Neither recovers the baseline.
- So arms A and B were tested on a worse base; they can't be ruled out on the baseline's inputs.
- Input stats at 20M (control s1 vs baseline s1): the fixed scale leaves each point's mean in (forward x: -1.2 at
  -20 m to 1.5 at 70 m) and its spread at 0.4-0.9, where the running normalization centred each point and set its
  spread to 1. The conv's weights are shared across points, so it can't take a per-point offset out with its bias.
  That's one candidate; the 4 far points are the other.

**Split (queue5, launched 12-07 00:18)**: `obs-far` (baseline + points to 500 m, running normalization) and
`obs-fixed` (baseline + fixed scale, 21 points), 6 seeds each.
Cut to 3 seeds each (user). Result (20M):

| arm (3 seeds) | gap tr (mean / median) | losses /100km tr / va | clean tr |
|---|---|---|---|
| m3-conv-priv (baseline, 6) | +5.9 / +6.0 | 10.5 / 2.8 | 0.69 |
| obs-far (+ points to 500 m) | +5.2 / +5.1 | 10.7 / 4.0 | 0.71 |
| obs-fixed (fixed road scale) | +5.7 / +5.7 | 18.5 / 4.2 | 0.49 |

- **The fixed scale is the cost**: all 3 seeds at 18.2-18.7, as the control. The far points leave the losses as they
  are and are 0.7 slower (p 0.9 for "faster"): they don't help, left out.

**Arms A and B on the baseline's inputs (queue6, launched 12-07 01:29)** (user): `obs-rms-height` and `obs-rms-reach`
= m3-conv-priv (21 points, running normalization on every channel) + heights and banking / + time to reach, zero-init.
6 seeds each, against the baseline's 9.

Result (12-07 03:49), against the baseline's 9 seeds (Mac 6 + desktop 3):

| arm | n | gap tr (mean / median) | losses /100km tr (mean / median) / va | clean tr |
|---|---|---|---|---|
| m3-conv-priv (baseline) | 9 | +5.7 / +5.8 | 10.2 / 9.9 / 2.2 | 0.70 |
| obs-rms-height (A) | 6 | +5.8 / +5.7 | 8.2 / 7.0 / 1.5 | 0.75 |
| obs-rms-reach (B) | 6 | +6.0 / +6.1 | 10.2 / 10.0 / 3.3 | 0.67 |

- **Heights: about 20% fewer losses, pace unchanged**: losses lower p 0.09, clean higher p 0.06. 5 of 6 seeds at or
  below the baseline mean (5.0-10.4); seed 1 at 14.2. Validation losses 1.5 vs 2.2, 4 seeds at 0. Promising, not yet
  conclusive at 6 seeds.
- **Time to reach: no effect on losses**, pace +0.3 (p 0.15).
- On the fixed scale both arms were invisible (losses ~17 for all): the scale's cost swamped them.

**Queue7 (12-07 03:50)**: `obs-rms-both` (heights + time to reach) 6 seeds, then `obs-rms-height` seeds 7-12 to settle
the heights' effect at 12 seeds.

`obs-rms-both` (12-07 05:01, 6 seeds): gap +6.4 / +6.5 (**p 0.01 faster than the baseline**, +0.7), losses 9.3 (p
0.24), validation losses 1.0 (4 seeds at 0), clean 0.70. Faster than either alone (+5.8, +6.0), losses between them.

`obs-rms-height` at 12 seeds (seeds 7-12 12-07 06:13): gap +6.0 / +6.2 (p 0.13), losses 9.2 (p 0.22), validation
losses 1.5 vs 2.2 (7 of 12 seeds at 0, baseline 3 of 9), clean 0.71. Seeds 7-12 alone average 10.2 losses, the
baseline's: **the first 6 seeds were lucky**; the heights' effect on losses is about 10% at most, not significant.
`obs-rms-both` seeds 7-12 queued (queue8, 06:15) to check its +0.7 pace the same way.

`obs-rms-both` at 12 seeds (12-07 07:26): gap +5.3 / +6.2 (p 0.45), losses 9.1 (p 0.19), validation losses 1.1, clean
0.71. Seed 8 is slow (-4.9%, the m3 slow mode; the first slow seed of 60 conv runs) with the fewest losses (4.6);
without it the gap is +6.2, and seeds 7-12 without it average +5.9, the baseline's. **The +0.7 pace at 6 seeds was
luck too.**

### Round summary (12-07)

| arm | n | gap tr (mean / median) | losses tr / va | clean tr |
|---|---|---|---|---|
| m3-conv-priv (baseline) | 9 | +5.7 / +5.8 | 10.2 / 2.2 | 0.70 |
| heights (running norm) | 12 | +6.0 / +6.2 | 9.2 / 1.5 | 0.71 |
| heights + time to reach | 12 | +5.3 / +6.2 | 9.1 / 1.1 | 0.71 |
| time to reach | 6 | +6.0 / +6.1 | 10.2 / 3.3 | 0.67 |
| far points to 500 m | 3 | +5.2 / +5.1 | 10.7 / 4.0 | 0.71 |
| fixed road scale | 3 | +5.7 / +5.7 | 18.5 / 4.2 | 0.49 |

- **Fixed road scale: harmful, the one clear result** (+80% losses, every seed). Keep the running normalization on the
  road channels.
- **Heights: at most a small gain.** The 24 seeds with heights against the baseline: losses 9.2 vs 10.2 (p 0.18),
  validation losses 1.3 vs 2.2 (p 0.16; 14 of 24 seeds at 0 vs 3 of 9), median pace +0.4. Consistent in direction,
  not significant; cheap (zero-init, same speed).
- **Time to reach and the far points: nothing.**
- Lesson: 6 seeds misled twice in a row (heights' losses, the combination's pace, both p < 0.1 at 6 and gone at 12).
  Effects under ~15% need 12+ seeds a side.

## 4. Next round: build (2026-12-07)

User decisions after the observation round:
- **The heights join the baseline**: `hb` = `obs-rms-height` (m3 + conv + privileged critic + heights and banking,
  running normalization; 12 seeds already).
- Next, each alone against hb: time-lost start weighting and an attention encoder first, then the road-aligned frame
  and the mirror. No per-corner metrics (user: watch the replays). The 100M check waits until these are tested.
- Reach: the network has the speed and each point's place, so s / v is something it can compute; and the even 5 m
  grid (conv5) did as well as the uneven one, so the spacing wasn't what held it back.

Built (all off by default; old checkpoints load unchanged):
- **Time-lost starts** (`--slow-share`, env.py `slow_weights`): per 25 m stretch of every training track, the
  policy's seconds through it against the bot's for the same metres (in-control driving only: no loss yet this
  episode, past its first 150 m, not crashed or disturbed starts), decayed with a half-life of 20k env steps (~1M agent
  steps). A stretch weighs max(car - R x bot, 0), R = the track's car / bot ratio: where the policy does worse than its
  own pace on that track (it's faster than the bot on most of the road). A share of the starts (not grid, not already
  mistake starts) goes 50-250 m before a stretch picked by weight. Logged as `4_driving/slow_start_share`.
- **Attention encoder** (`--encoder attention`, train.PointAttention): each point a token (its channels + its
  distance / 100, plus a learned embedding of its place), the car's inputs one more token, 2 pre-LayerNorm transformer
  layers (width 32, 4 heads), then the point tokens flattened to 128 features (as the conv's head) and the car token.
- **Road-aligned frame** (`--road-frame road`, obs.py): the road points from the car's position, x along the
  centreline's direction at the car (from 2 m behind to 2 m ahead). Test: the road inputs don't change with the car's
  heading.
- **Mirror** (`--mirror`, train.Agent): obs.mirror_map gives the mirror image of every input (swap the sides, flip
  the lateral signs: edges' y, banking, lateral speed / acceleration, yaw rate, heading, offset, steering; the critic's
  wheels left / right, side slip, the bot's line, the runoffs). Policy mean = average of f(s) and the mirror of
  f(mirror(s)), std / shift / value = plain averages; the running normalization is fed both images, so its statistics
  are symmetric and the mirror holds after it. Tests: exact equivariance for the mlp, conv and attention encoders.
  Doubles the network's work.
- Sweep variants: `hb-slow03`, `hb-attn`, `hb-frame`, `hb-mirror`. Smoke on the Mac (150k steps, all four at once):
  trains, checkpoints load in eval.py. Mac CPU: 1.0k steps/s with attention + mirror (the update 80% of it); the
  desktop's speed is still to measure.

### Runs (12-07 13:14-17:18, desktop, stopped early: desktop needed)

Against hb (`obs-rms-height`, 12 seeds). Queue `runs/sweep/dk-queue9.sh` (resume: rerun it, finished runs are skipped;
the 3 cut runs are in `runs/failed/stopped-*`).

| arm | n | gap tr (mean / median) | losses /100km tr / va | clean tr | speed (3 at once) |
|---|---|---|---|---|---|
| hb (baseline) | 12 | +6.0 / +6.2 | 9.2 / 1.5 | 0.71 | ~9.5k steps/s |
| hb-slow03 (time-lost starts) | 7 | +6.0 / +6.3 | 10.1 / 1.1 | 0.68 | ~8k |
| hb-attn (attention encoder) | 6 | +3.5 / +3.7 | 15.4 / 9.4 | 0.60 | ~6.5k |

- **Attention: clearly worse at 20M**, every seed: 2.5 points slower, 70% more losses, validation losses 9.4 vs 1.5
  (p 0.999 / 1.0). It may learn slower rather than worse, but at our budget it loses, and costs 30% more time. Dropped.
- **Time-lost starts: no measurable effect** at 7 seeds: pace and losses level (p 0.57 / 0.71). An effect of a few
  percent would need the remaining 5 seeds or more.

### Runs (12-07 20:32 to 12-08 01:22, desktop): road frame and mirror

Queue `runs/sweep/dk-queue10.sh`, 12 seeds each, 3 at once, against hb (same 12 seeds).

| arm | n | gap tr (mean / median) | losses /100km tr / va | clean tr | p losses lower | p gap higher | minutes per run |
|---|---|---|---|---|---|---|---|
| hb (baseline) | 12 | +6.0 / +6.2 | 9.2 / 1.5 | 0.71 | | | 34-36 |
| hb-mirror | 12 | +7.7 / +7.8 | 8.0 / 0.3 | 0.75 | 0.17 | 0.000 | 34-35 |
| hb-frame (road-aligned frame) | 12 | +1.7 / +1.7 (11 seeds) | 14.6 / 5.6 (11 seeds) | 0.58 | 0.996 | 0.000 | 34-37 |

- **Mirror: faster on every seed**, +7.7 against +6.0 (all 12 mirror seeds between +6.7 and +8.3, hb between +5.0 and
  +6.8). Losses a bit lower (8.0 vs 9.2, not significant), and validation losses 0.3 against 1.5: 11 of 12 seeds drive
  the validation tracks with no loss at all (hb: 7 of 12). Free in wall-clock: runs take as long as hb's (the sim
  dominates; the doubled network work doesn't show).
- **Road frame: clearly worse**: 4 points slower, ~60% more losses, and seed 12 never learned to drive (completion
  0.02; the other 11 seeds' means given above). Pointing the road along the centreline takes away the car's heading
  from the points' geometry, which the conv seems to use more than the single heading input. Dropped.

Then the last 5 time-lost seeds (8-12), done 02:26. **Time-lost starts at 12 seeds: still nothing**: gap +5.9 / +6.1,
losses 10.2 / 1.0 va, clean 0.69 (p 0.79 / 0.73 against hb). Dropped as a default; the code stays (off).

### Round summary (12-08)

| arm (each alone on hb) | verdict |
|---|---|
| mirror-equivariant policy | **kept**: +1.7 points of pace on every seed, validation almost loss-free, no time cost |
| time-lost starts | no effect at 12 seeds |
| attention encoder | worse (slower, more losses), 30% slower to train |
| road-aligned frame | worse; one seed of 12 never learned |

### Next: the 100M check (launched 12-08 03:35, desktop)

hb against hb + mirror on a full 100M schedule (`hb-long`, `hb-mirror-long`: the same variants, learning rate decayed
over 100M), 2 seeds each, 3 at once (`runs/sweep/dk-queue11.sh`, tmux `hb11`). Question: does the mirror's +1.7 hold
once both have had the full run (finished 20M runs are ~1.3% slower than 100M ones)?

Two false starts: at 03:35 the 3 runs ran the desktop out of memory at ~22M (04:44, OOM killer; tmux went with it), and
again on the relaunch at 09:14 (stopped before it). The simulator workers keep ~0.18 MB per in-process race restart
(measured: 200 resets, 4 workers) and were only replaced every 2000 resets: a training worker resets every ~4 s, so
they grew ~3 MB a minute, and the eval's workers (kept up between evals) more slowly; 402 workers reached 24 GB of the
26. 20M runs never got that far. Now `--recycle-resets` (train.py, env.RECYCLE_RESETS, the eval's envs included); the
long variants use 100: memory flat at 10-12 GB, workers under 50 MB, a respawn takes 0.15 s, steps/s unchanged
(9.5k per run). Relaunched 09:31; the first 3 done ~12:20, the 4th alone after.

Result (queue over 14:20):

| 100M | seed | gap tr / va | losses /100km tr / va | clean tr / va |
|---|---|---|---|---|
| hb-long | 1 | +7.9 / +7.6 | 7.1 / 0.9 | 0.72 / 0.96 |
| hb-long | 2 | +7.3 / +6.9 | 5.0 / 4.7 | 0.84 / 0.83 |
| hb-mirror-long | 1 | +8.9 / +8.5 | 6.1 / 0.9 | 0.74 / 0.96 |
| hb-mirror-long | 2 | +8.9 / +8.4 | 4.0 / 0.0 | 0.84 / 1.00 |

**The mirror's edge holds at 100M**: +8.9 against +7.6 (both mirror seeds ahead of both hb seeds, on training and
validation tracks), losses 5.1 against 6.1, validation losses 0.4 against 2.8. The gap narrows a little (1.3 points,
1.7 at 20M); both gain ~1.5-3 points from the longer schedule. 2 seeds a side: a direction, not a measurement, but it
agrees with the 12-seed 20M result.

### Round closed (12-08, user)

**New baseline: hm = `hb-mirror`** (m3 + conv + privileged critic + heights and banking, running normalization,
mirror-equivariant policy and value; `HM` in sweep.py). Its controls: `dk20m-hb-mirror` 1-12 at 20M (+7.7, losses
8.0 / 0.3) and `dk100m-hb-mirror-long` 1-2 at 100M (+8.9, losses 5.1 / 0.4). Dropped this round: attention encoder,
road-aligned frame, time-lost starts (code kept, off). Long runs need `--recycle-resets 100` (the `LONG` settings in
sweep.py) to fit 3 at once on the desktop.
