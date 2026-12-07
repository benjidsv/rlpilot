# Training notes
### Starting point (2026-12-03): finished 20M runs, the LR decay, and a new baseline

Gap = % faster than the bot (+ = faster), train / validation. All 4 drives per track (old eval: the grid lap + 3 jittered copies).

| run | gap | clean | finish | back ok |
|---|---|---|---|---|
| 100M (idle05-long), at 20M | -0.0 / +1.0 | 0.49 / 0.79 | 0.89 / 0.92 | - |
| 100M, final | **+4.9 / +4.3** | 0.56 / 0.46 | 0.96 / 0.83 | 0.00 |
| lin20 s1 (20M, LR decayed to 0 at 20M) | +3.5 / +3.0 | 0.39 / 0.83 | 0.95 / 1.00 | 0.84 |
| lin20 s2 | +3.7 / +2.8 | 0.53 / 0.83 | 0.98 / 1.00 | 0.49 |
| net crash25 lin20 s1 | +3.7 / +2.9 | **0.65** / 0.83 | 1.00 / 1.00 | 0.78 |

- a finished 20M run is the unit for experiments from now on: the 100M run sits at ~0 at 20M, the finished 20M runs at +3.6
- the 80M extra steps still buy ~1.3% pace (100M final vs lin20), but nothing on safety: survival / clean are flat
  from ~4-10M in every run, and the 100M final is not cleaner (val clean 0.46 vs 0.83)
- **new baseline: net crash25 lin20** (b20 below): best train clean, recovers backwards, same pace as lin20. seed 2 running

**What the decay does.** The policy's noise doesn't change during the decay: steer std ~0.10-0.13, pedal ~0.21, on their
floors before and after. What changes is how far each update moves the policy:

| sd20 (flat LR to 16M, then decay) | 4-16M (flat) | 18-20M (decay) |
|---|---|---|
| approx_kl per update | 0.22-0.58 | 0.12 |
| clipfrac | 0.30-0.35 | 0.18 |
| train gap | stuck around -1% | -0.9 -> +3.0 |

lin20 goes 0.13 -> 0.015 KL over its decay. PPO usually runs at ~0.01-0.02. So with the flat LR the policy is jumping
around the good behaviour at every update (10-30x the usual step), and the decay is what lets it settle on it. Not
exploration around the trajectory: the optimizer calming down. -> optimizer round (2.)

## 1. Eval: getting value out of the 4 drives

The 4 drives (grid lap + 3 copies with 1e-5 action noise) agreed with each other on 93.5% of track evals (629 of 9652
over every checkpoint of the pi runs disagreed). The car fails at the same corner every time, so 3 of the 4 drives were
mostly copies, and validation clean was really 6 yes/no answers (0.83 = 5 of 6 tracks).

What changed (evaluate.drives):
- **drive 0** = the grid lap, unchanged (reproduces the 2026-12-01 runs' CSVs bit for bit)
- **drives 1-3 start flying** at 25 / 50 / 75% of the lap, on the bot's line at the bot's speed, and drive the same
  distance. They drive the road a grid lap never sees after its crash, and reach every corner from a different place
- **every drive counts its incidents** (a loss of control: wall, backwards, far off; 100 m apart at least, so one spin
  = one incident) and where they happened
- new headline metrics, `3_eval/<split>/drives/...`:
  - `losses_100km`: incidents per 100 km driven. a count: it moves when one corner is fixed
  - `spots`: distinct places where control was lost (incidents of all drives merged within 150 m)
  - `gap_flying`: the gap on the flying drives, vs the bot's fastest lap (stricter than `gap`, which is drive 0 vs the
    bot's own race)
  - clean_rate / finish_rate: same definition, now over 4 different drives
- action jitter off (0) by default

**Probe** (final checkpoints, new drives, all 38 tracks)

| run | clean tr / va | losses /100km tr / va | spots tr / va | gap tr / va | gap flying tr / va | tracks where drives disagree |
|---|---|---|---|---|---|---|
| 100M | 0.51 / 0.54 | 19.3 / 15.2 | 41 / 9 | +4.8 / +3.1 | +4.5 / +2.3 | 9 / 38 |
| lin20 s1 | 0.37 / 0.71 | 29.6 / 7.1 | 56 / 5 | +3.7 / +3.2 | +3.9 / +2.7 | 9 / 38 |
| lin20 s2 | 0.45 / 0.79 | 24.1 / 5.4 | 47 / 3 | +3.7 / +2.8 | +3.5 / +1.3 | 9 / 38 |
| net crash25 lin20 | **0.62 / 0.92** | **15.9 / 3.6** | **35 / 3** | +3.6 / +2.9 | +3.5 / +2.8 | 9 / 38 |

- drives disagree on 9 tracks of 38 instead of ~2-4
- same ranking as before (net crash25 cleanest), with much more room: losses/100km 16 vs 24-30, spots 35 vs 47-56
- eval time unchanged (~28 s for the 4 x 38 drives)
- caveats:
  - spots favours a run that fails early (a drive that stops sees fewer corners). read it with finish_rate
  - the 100M and lin20 s1 checkpoints don't reproduce their own old CSVs exactly (cm to a second of lap time, every
    track), while the 2026-12-01 runs do bit for bit. No commit in between (repo or engine). Cause unknown; old in-run
    numbers vs new ones can differ a little for that reason
- the two baseline seeds are re-evaluated with the new drives (runs tr20m-b20-re__1 / __2), so their W&B curves have the new metrics

## 2. Optimizer round

Question: if smaller updates from the start reach the decayed pace earlier, the 20M run gets more out of its steps
(maybe the 100M's last 1.3%), and rare skills (backwards escapes) may stop getting overwritten. Hint for the last
part: the lin20 controls kept backwards escapes (0.84, 0.49) while the 30M-schedule controls at 10M (higher LR) had ~0.

All on b20, 20M, linear decay, 1 seed first (runs tr20m-b20-*):

| arm | change | flag |
|---|---|---|
| lr1e4 | base LR 3e-4 -> 1e-4 | `--learning-rate 1e-4` |
| ep4 | 10 -> 4 epochs per batch | `--update-epochs 4` |
| kl02 | stop an update's epochs once KL > 0.02 | `--target-kl 0.02` |

What to read: `2_ppo/approx_kl` (is it actually lower), the gap at 8-12M (earlier pace?), the final gap,
losses_100km / spots / clean, back ok. Risk: too small and the run is just slower to learn (the gap at 20M drops).

**Results**

The two baseline seeds first (re-evaluated with the new drives): losses/100km 15.9 vs 24.5, spots 35 vs 50, train clean
0.62 vs 0.48. Same config, same pace, ~50% apart on the safety counts. So one seed per arm only shows big effects: an
arm has to land outside 16-25 losses/100km (or 35-50 spots) before it means anything.

**lr1e4: neutral.** It does what it says on the optimizer side, and nothing at the end:

| | 0-4M | 4-8M | 8-12M | 12-16M | 16-20M |
|---|---|---|---|---|---|
| approx_kl b20 (s1 / s2) | 0.09 / 0.12 | 0.10 / 0.09 | 0.10 / 0.08 | 0.06 / 0.05 | 0.017 / 0.016 |
| approx_kl lr1e4 | 0.04 | 0.04 | 0.03 | 0.018 | 0.008 |

- slow start: train gap -12.6 at 4M (b20 -3.2 / -0.4), level only from ~12M (+3.6 vs +1.6 / +3.8)
- end: +3.7 / +2.9, losses 20.9, spots 45, clean 0.48: inside the two seeds on everything
- backwards 0.84 / 0.85, at the top of the seeds (0.78-0.83 / 0.77-0.92): maybe a little better kept, not a clear signal
- b20's KL is already 0.08-0.12 early (not the 0.2-0.6 of the flat-LR sd20): the linear decay from step 0 already does
  most of the calming. Smaller steps from the start just cost the first ~8M
- so the "updates too big" story was about the flat LR. With the decay, the base LR isn't the lever: keep 3e-4

**ep4: best of the round so far, needs seed 2.** 4 epochs per batch instead of 10:

- end: gap +4.1 / +4.1 (validation +4.1 vs +2.9 / +3.3: the best validation pace of any 20M run), losses 15.8 / 0.9
  (as low as the best b20 seed on train, lowest on validation), spots 36 / 1, val clean 0.96 (23 of 24 drives), backwards
  0.92 / 0.85
- 36 min instead of ~50: 2.5x less gradient work per batch
- noisier start (train gap -23 at 2M, a dip to -10 at 6M), level with b20 from ~10M (+3.2)
- odd: approx_kl is *higher* early (0.18 at 0-4M vs 0.09-0.12), though each batch gets fewer passes. Same at the end
  (0.011). Not read into yet
- on train it's inside the seeds (16-25) at their good end; validation is where it stands out, and validation is 6
  tracks. One seed: seed 2 queued (tr-queue4.sh, after beta025). If it holds, ep4 becomes the baseline: as good and
  30% cheaper either way

**ep4 seed 2 (2026-12-04): holds. ep4 = the new baseline (e4).** (seed 3 takes the "better" part back: see section 5)

| 2 seeds each | gap tr / va | losses /100km tr / va | spots tr | clean tr / va | back tr / va |
|---|---|---|---|---|---|
| b20 | +3.6, +4.7 / +2.9, +3.3 | 15.9, 24.5 / 3.6, 8.3 | 35, 50 | 0.62, 0.48 / 0.92, 0.75 | 0.78, 0.83 / 0.77, 0.92 |
| ep4 | +4.1, +4.5 / +4.1, +2.3 | 15.8, 19.8 / 0.9, 1.9 | 36, 46 | 0.54, 0.47 / 0.96, 0.83 | 0.92, 0.87 / 0.85, 0.79 |

- validation losses: both ep4 seeds (0.9, 1.9) below both b20 seeds (3.6, 8.3): the one clear separation
- train: same or a bit better (losses 16-20 vs 16-25), pace the same (seed 1's +4.1 validation didn't repeat: +2.3)
- backwards: as good or better on the train suite (0.87-0.92 vs 0.78-0.83)
- 36 min of compute instead of ~50
- so: at least as good, cheaper. Not a big jump, but the cheapest baseline we've had, and more room for a bigger net

**kl02: worse, and not the test I meant.** Stop a batch's epochs once KL > 0.02:

- end: -2.6 / -4.6 gap, losses 30.9 / 12.5, spots 64 / 5, backwards 0.68 / 0.79: worse than both b20 seeds on everything
- the check runs after each full epoch (CleanRL), and one epoch already moves the policy past 0.02 (the logged KL is
  0.15-0.2 early). From the run time (31.7 min; R + n x 2.3 min per epoch, with ep4 / ep10 giving R ~27 min), it ran
  ~2 epochs per batch on average: so it tested "1-2 epochs", not "small steps". That's too little reuse of each batch
- read with ep4: 10 epochs = fine, 4 = as good or better and cheaper, ~2 = clearly undertrained. The sweet spot is
  somewhere around 4-6
- the logged approx_kl isn't a clean "step size" reading across arms: it's one minibatch, measured before its own step,
  on the last epoch run. kl02 (~2 epochs) and ep4 log more KL than ep10, which can't mean bigger total moves. Don't
  compare it across epoch counts
- added (logging only, no training change): `2_ppo/kl_start` (first minibatch before any step: must be ~0, else the
  rollout and the update disagree on log-probs = a bug), `kl_first_epoch`, `kl_last_epoch` (means over an epoch's
  minibatches), `epochs_done`. From beta025 on (mistake03 started on the old code)
- **first reading (beta025, 0-1.7M): kl_start = 0 exactly** on every update. The rollout and the update agree: no
  log-prob bug. What it does show: one epoch already averages 0.01-0.10 KL, the last epoch's mean is sometimes *below*
  the first (0.07 -> 0.05: the clipped objective doesn't anchor to the old policy, the policy can wander back), and
  there are spikes: 0.94, 0.45, 0.58 on single updates. Those spikes are the thing to watch (do they line up with the
  gap / clean dips?)
- **whole run (beta025, 1627 updates):** kl_start max = 0. Last-epoch KL, median per 2M: 0.05-0.095 to 4M, ~0.05 to
  12M, 0.03 -> 0.007 over the decay. Heavy tail: the 90th percentile is 0.2-0.6 to 4M and ~0.2 to 14M, and 7-22 updates
  per 2M (of ~160, ~5%) go past 0.3. They stop only once the LR is down (1 at 16-18M, 0 after). The spikes don't line
  up cleanly with the eval dips (10M and 14M dips: 10 spikes each, like 8M or 12M)
- next arm idea, if the optimizer gets another round: cut the tail only. Stop the epochs once one *minibatch* is past
  ~0.1 (a per-minibatch check, a few lines in train.py), which leaves the median update alone. kl02 failed because
  the median update is already past 0.02

## 3. Mistake starts (more relevant experience)

"Lots of samples, most of them garbage": the training starts are uniform along the lap, so most of the batch is road
the policy already drives well, while a dozen train tracks are never clean at the same few corners. Practice is what
fixed backwards (crashed share 0.25), so: practice the corners where it loses control. Sophy's mistake learning, done
with launches (the v1 plan from 2026-11-04: "launches weighted towards crash clusters, snapshots only after that").

How it works (`--mistake-share q`, env.py):
- every loss of control in training (wall, backwards, far off; at most one per 100 m of an episode, so a spin scraping
  a wall is one mistake) is remembered per track: the last 32 (`--mistake-memory`), ~10 min of training per track,
  so a fixed corner drops out and new ones come in
- only from grid / nominal / mild / perturbed starts: crashed starts begin out of control, disturbed ones get kicked
- a share q of the random starts is moved to 50-400 m before one of them (`--mistake-back 50 400`): the run-up to the
  mistake, not the crash itself. The start's kind (nominal, perturbed, crashed...) is drawn as usual, only the place
  changes. The rest stay uniform, so the easy road doesn't get forgotten
- q = 0: off, and the random draws are the same as before (old runs reproduce)
- W&B: `4_driving/spot_start_share` = share of starts actually moved (lower than q early on, and for grid starts)
- smoke-tested on 8 tracks with a crashing scripted driver: spots land on distinct corners, starts move

Run queued: b20-mistake03 (q = 0.3), 20M seed 1, vs the b20 seeds. Read losses_100km / spots / clean first, then the
gap (fewer laps of easy road may cost a bit of pace).

**Result (1 seed): no win.**

- spot_start_share 0.27-0.30 the whole run: the memory fills early, the starts move as designed
- train: losses 16.6, spots 39, clean 0.58: at the good end of the b20 seeds (15.9-24.5, 35-50, 0.48-0.62), not outside
- validation worse: gap +1.8 (b20 +2.9 / +3.3), losses 9.4, spots 6, finish 0.92 (one drive didn't finish), clean
  0.67. Validation is 6 tracks and b20 s2 had 8.3 / 7 spots, so it's weak evidence, but it points the wrong way
- backwards 0.90 / 0.94: best of any run (b20 0.78-0.83 / 0.77-0.92). Plausible side effect: more starts near spins
- the in-run train losses curve looks like the others' (~21-26 from 6M, 17 at the end): practising the spots didn't
  bend it
- my reading: 30% of starts on the run-up to the last 32 incidents of each track isn't focused enough. Most
  incidents are wall touches (contact), spread over many corners, and the eval's spots are few and fixed. Before another
  run: check whether the remembered spots line up with the eval's spots (per track, from the drives CSV vs a dump of
  the memory). If they don't, the target is wrong (e.g. count only backwards / far off, or weight by how often a spot
  recurs), not the idea

**Seeds 2-3 (2026-12-04): a small, consistent gain on train.** Control = b20 (same 10 epochs) and ep4 (= b20 within
seeds), 5 seeds pooled:

| | gap tr | losses tr | spots tr | losses va | backwards tr |
|---|---|---|---|---|---|
| no mistake starts (5) | 2.1-4.7, mean 3.8 | 15.8, 15.9, 19.8, 20.2, 24.5 (19.2) | 35-50 (43) | 0.9-8.3 (4.2) | 0.75-0.92 |
| mistake03 (3) | 3.8, 3.9, 4.8 (4.2) | 14.9, 16.6, 18.7 (16.7) | 31, 39, 42 (37) | 9.4, 2.7, 4.5 (5.5) | 0.90, 0.89, 0.66 |

- train losses -13%, spots -14%, at the same pace or a bit more. Seed 2's 14.9 is the only run under the ~16 floor
- two of its seeds are on the pace/safety edge: s2 (+3.9, 14.9) and s3 (+4.8, 18.7) beat b20 s1, b20 s2, ep4 s2,
  h512 s1 on both
- weak statistically: rank test on train losses, 3 vs 5, one-sided p ~ 0.2. Validation: no change (6 tracks, noisy)
- backwards: seed 3 0.66, so seed 1's 0.90 was luck
- next: a dose-response on e4 (cheaper), 3 seeds each of q 0.3 and 0.5 (tr-queue9.sh, overnight 2026-12-05). If
  0.5 lowers the losses further, the effect is real and the dose is a knob; if not, it's noise or saturated at 0.3

**Dose-response on e4 (2026-12-05 overnight, 3 seeds each; mistake05 s3 crashed, rerun):**

| | gap tr | losses tr | spots tr | losses va | clean tr |
|---|---|---|---|---|---|
| e4 (3) | 4.1, 4.5, 2.1 (3.6) | 15.8, 19.8, 20.2 (18.6) | 36, 46, 48 (43) | 0.9, 1.9, 6.3 | 0.54, 0.47, 0.55 |
| e4-mistake03 (3) | 3.8, 2.0, 1.3 (2.4) | 16.7, 14.6, 15.1 (15.5) | 35, 31, 38 (35) | 0.9, 3.6, 0.0 | 0.60, 0.59, 0.59 |
| e4-mistake05 (3) | 0.2, 1.5, 3.7 (1.8) | 27.0, 12.1, 15.3 (18.1) | 76, 29, 38 | 12.5, 8.0, 1.8 | 0.35, 0.73, 0.59 |

**mistake03, all 6 seeds (b20 + e4 bases) vs the 5 control seeds (b20 + ep4):** (superseded below: with 6 seeds per
base, the b20 half is nothing)
- train losses 14.6-18.7 (mean 16.1) vs 15.8-24.5 (19.2): permutation test on the means, one-sided **p = 0.04**
  (p = 0.008 against all 10 other runs of the round). 4 of the 6 are below every run without mistake starts
- spots 31-42 vs 35-50; train clean 0.51-0.60 vs 0.47-0.62
- pace: mean +3.3 vs +3.8. Not significant (p = 0.24), but the e4 seeds are slower (2.0, 1.3): fewer laps of easy
  road. Partly the pace/safety trade again, partly beyond it (b20-mistake03 s2 and s3 beat every control on both)
- validation: no change readable (6 tracks)
- **first change of the round with a measurable effect: fewer incidents.** Keep q 0.3 in the baseline candidates (on e4 only, see below)

**mistake05:** seed 1 bad the whole run (27 losses, 76 spots, nominal survival 0.54: worst since kl02), seed 2 the
lowest train losses of any run (12.1, clean 0.73) but slow (+1.5), seed 3 normal (+3.7, 15.3). Mean 18.1 losses
(median 15.3) at +1.8: no better than 0.3 on incidents, slower, and one seed in three bad. **0.3 is the dose.**

Open question for the baseline: mistake03 on b20 (10 epochs) gave +3.8 / +3.9 / +4.8, on e4 (4 epochs) +3.8 / +2.0 /
+1.3, same losses. Could be seeds. Seeds 4-6 of both queued (tr-queue11.sh, 2026-12-05 morning, ~4.5 h)

**6 seeds per base (2026-12-05): it only works on e4, and there it trades pace for safety.** This replaces the
"6 seeds pooled, p = 0.04" reading above: that pooled the two bases, and the b20 half turns out to be nothing.

| | gap tr (median) | losses tr (mean) | clean tr (mean) | spots tr |
|---|---|---|---|---|
| controls: b20 (2) + ep4 (3) | 2.1-4.7 (4.1) | 15.8-24.5 (19.2) | 0.47-0.62 (0.53) | 35-50 |
| b20-mistake03 (6) | -0.2-4.8 (4.1) | 14.9-23.7 (19.7) | 0.41-0.60 (0.51) | 31-59 |
| e4-mistake03 (6) | -7.0-3.8 (1.8) | 10.8-16.7 (**14.3**) | 0.59-0.74 (**0.63**) | 26-38 |

- **b20-mistake03: no effect.** Seeds 4-6 (23.7, 21.2, 22.8 losses) undo seeds 1-3. Losses vs controls p = 0.57.
  The first 3 seeds were luck
- **e4-mistake03: safer, cleaner, slower, all clear** (permutation tests vs the 5 controls, one-sided, each p = 0.011;
  vs the 3 e4 seeds alone p = 0.01-0.02): train losses -25% (14.3 vs 19.2), every seed under 16.7; train clean 0.63 vs
  0.53 (the user's metric); spots 26-38. But the gap median +1.8 vs +4.1, and seed 4 sits at -7%
- is it more than "slower = safer"? Probably: the slow runs without mistake starts (ep4 s3 +2.1, h512 s2 +1.7, height
  +1.4) had 16-20 losses; e4-mistake03 at the same pace has 13-15.4. But those slow controls aren't a designed
  comparison
- validation: clean 0.79-1.0, losses 0-6: same as the controls (6 tracks)
- why only with 4 epochs: unknown. A guess: with 10 epochs per batch, the policy fits the run-up starts and the uniform
  ones alike and the extra practice washes out; with 4, the batch mix shows more directly in what it learns, both the
  corners it practises (safer) and the easy road it drives less (slower). Not tested
- what's left to decide (user): is ~2% pace for 25% fewer incidents and +0.1 train clean the trade we want? If yes,
  e4-mistake03 is the baseline, and pace is the next thing to win back (more steps: the 100M run's +1.3%; or fade q to 0
  over the decay, so the last steps polish the normal line)

Open choices (mine, to revisit): q 0.3, the 50-400 m run-up, memory 32, all three causes count (contact included: wall
touches are most of the incidents).

## 4. Ideas (2026-12-03)

**Colored noise strength.** Only beta 0.5 and 1 were tried (0.5 kept; 0 = white, 1 = pink). The value was never tuned.
-> queued: b20-beta025 (20M seed 1). If 0.25 wins, try 0 (white, with today's floors) to see if the color matters at all.

**Result (1 seed): pace up, safety down. Keep 0.5.**
- gap +4.5 / +3.4 (b20 +3.6…+4.7 / +2.9…+3.3): at the fast end
- train losses 26.0, spots 55, clean 0.37, finish 0.92: just outside the b20 seeds on the bad side (16-25, 35-50,
  0.48-0.62, 0.95-1.0)
- backwards 0.61 / 0.63: worst of every 20M run (b20 0.78-0.83 / 0.77-0.92)
- the same trade as the std cap (crashed-tier-cap, 2026-11-26): less low-frequency noise -> faster, less practice at
  getting out of trouble. Colored noise earns its keep on recovery, not on pace
- so no white-noise run: the direction is clear enough. If anything, the other side (0.75) for safety, later

**Coverage-weighted starts** (user's idea). As exploration settles, the policy drives the same line every lap, so it
stops seeing (and may forget) everything off that line: always left on a straight -> never trains on the right. Remember
which part of each track's state space training visits, and launch more often where it rarely goes.
- how it could work: per track, counts of visited states in bins (50 m along the lap x ~8 across the road x speed vs
  the bot, maybe heading), from the policy's own driving, decaying so they follow the current policy. The perturbed and
  mild starts (today uniform: up to ±0.8 of the half width, ±30 deg, 0-1.2x the bot's speed) would draw their bin
  ∝ 1 / (count + 1), instead of uniformly. Mistake starts pick *where along the lap*; this picks *where across the road
  and how*: the two combine
- what we know: the final suite's perturbed survival (0.80-0.85) is close to nominal (0.85-0.87), so off-line launches
  aren't a big weakness today, at the end of a run. But perturbed isn't in the in-run eval (only nominal + crashed),
  so we can't see whether it's forgotten mid-run
- my take: good idea, and it fits the robustness goal. With opponents (v3) it becomes essential, because other cars push
  you off your line all the time. Cheap first step: add perturbed to the in-run eval tiers (~+10 s per eval) to see
  whether off-line recovery actually decays over a run. If it does, build this. After mistake03, since both change the
  start distribution

**A drive-to-a-target model for precise scenarios** (user's idea). A goal-conditioned policy ("get to this place,
heading and speed") that sets up exact situations, instead of scripting them.
- what a launch already does: any place along the lap, across the road, heading and speed, exactly. What it can't set
  is the car's dynamics: yaw rate, slip, weight transfer, rpm, i.e. "mid-slide in the braking zone". Today the disturbed
  tier gets those by launching and then kicking the controls for 0.3-0.8 s
- cheaper ways to get realistic dynamic states:
  - hand over from the bot: the Speed Dreams bot drives (bots move off their line to overtake, so an offset is likely
    settable: unchecked), and the agent takes over
    at a chosen point. Realistic, reproducible, no new model
  - launch + a short scripted controller to reach a slip state (fragile, as the user says)
  - snapshot/restore of the full sim state (v1 dropped it: complex, bug-prone)
- my take: a goal-reaching agent is a project of its own (sparse reward, needs something like hindsight relabelling to
  learn at all), and its scenarios are only as precise as that agent. Worth it in v3, where the scenarios are "car
  alongside on the inside at turn-in" and opponents need a controllable driver anyway. For v2, bot handover gets most of
  the value. Parked for v3

## 5. e4 round (2026-12-04)

On e4, 20M seed 1 each (runs tr20m-e4-*, runs/sweep/tr-queue5.sh):

| arm | change | flag | why |
|---|---|---|---|
| h512 | 2 x 512 hidden (was 2 x 256), actor and critic | `--hidden 512` | the "bigger MLP" check: is the net the limit? ep4 paid for it |
| height | the road's height at the 21 centre points | `--obs-height centre` | built 2026-11-24, never run: corkscrew / crests on the never-clean list |

Read: validation losses /100km first (e4's two seeds: 0.9, 1.9; b20: 3.6, 8.3), then train losses / spots, the gap.

**h512 seed 1: fastest 20M run, less safe.**
- gap +4.9 / +3.9: train equals the 100M run's +4.9, validation the best but one. And earlier: +2.5 at 8M, +3.9 at
  10M (e4: -0.4 / -0.0 at 8M)
- safety worse: losses 24.8 / 11.9 (e4 15.8-19.8 / 0.9-1.9), spots 52 / 5, val clean 0.67, val finish 0.96
- backwards fine (0.88 / 0.83)
- 50 min instead of 36 (the update is ~4x the matmuls)
- same direction as beta025: more pace, more incidents. Third time a change trades one for the other (cap05, beta025,
  h512): the reward may simply price pace above the incidents it costs, so any extra capacity goes to pace. If seed 2
  agrees, the next lever is the incident cost (or the eval should weigh both), not more net
- seed 2 queued (tr-queue6.sh, after height)

**height seed 1: slower, and the inputs aren't why it's safe.**
- gap +1.4 / +1.9 (e4 +4.1-4.5 / +2.3-4.1), flat from ~10M at +0-1.5
- safety: train losses 16.1, spots 31, clean 0.63 (best train clean of the round), val 0.9 / 1 spot. But e4 s1 had
  15.8 losses at +4.1: the same safety at full pace
- backwards worse on validation (0.65)
- is it slow where the road climbs? No. Flying-lap pace vs the two e4 seeds, per track: median -2.2% (seeds differ by
  0.7% on a median track). Rank correlation with climb per km 0.09, with the height range -0.11. Flattest third -1.9%,
  hilliest third -2.2%. Kurpfalzring (4 m of height) -9.1%, Spa -6.7%. It's slower everywhere, so not a use of the
  heights; more likely the same thing as with more lookahead points: 21 more inputs and the MLP learns slower
- incidents per track: cleared kurpfalzring, ole-road-1, torino, chemisay (e4: 5-9 each), worse on aalborg, peters,
  Spa. Corkscrew 0 (e4: 0 and 4). Consistent with "slower", nothing height-specific
- drop it for now. Worth revisiting with the conv encoder (the heights would go in as a channel of the lookahead points,
  not 21 more flat inputs)

**h512 seed 2: the opposite of seed 1. No.**
- gap +1.7 / +2.2, losses 18.6 / 0.0, val clean 1.00 (24 of 24), spots 39 / 0: slow and safe
- stuck around -10% to 10M, then +11% between 10M and 12M
- the two seeds: +4.9 vs +1.7 train gap, 24.8 vs 18.6 losses. Mean pace +3.3 vs e4's +4.3, for 35% more compute
- the bigger net isn't the limit at 20M; if anything it makes runs less predictable. Drop (maybe again with more steps
  or with the conv encoder, where the input layer shrinks)

**Pace vs safety, every finished 20M run of this round** (train gap, train losses /100km):

| run | gap | losses |
|---|---|---|
| h512 s1 | +4.9 | 24.8 |
| b20 s2 | +4.7 | 24.5 |
| ep4 s2 | +4.5 | 19.8 |
| ep4 s3 | +2.1 / +1.7 | 0.55 / 0.79 | 20.2 / 6.3 | 48 / 3 | 0.75 / 0.77 | weakest e4 seed |
| beta025 | +4.5 | 26.0 |
| ep4 s1 | +4.1 | 15.8 |
| mistake03 | +3.8 | 16.6 |
| lr1e4 | +3.7 | 20.9 |
| b20 s1 | +3.6 | 15.9 |
| h512 s2 | +1.7 | 18.6 |
| height | +1.4 | 16.1 |

- faster runs crash more, and seeds of one config land far apart along that line (h512: +4.9 / 24.8 and +1.7 / 18.6).
  So a single number (gap alone, losses alone) mostly reads where a seed landed, not the config
- the best trades (nothing both faster and safer): ep4 s1, ep4 s2, b20 s2, h512 s1, from safe to fast. Everything
  else is beaten on both by an ep4 seed (beta025 matched on pace, safer), so both ep4 seeds are on that edge
- nothing goes below ~16 losses /100km on train, at any pace. That floor looks like the thing to attack, not pace
- e4 seed 3 queued (tr-queue7.sh): the baseline needs it most

**e4 seed 3: weak, and it takes back the ep4 verdict.** +2.1 / +1.7, losses 20.2 / 6.3, spots 48 / 3, backwards
0.75 / 0.77. Over 3 seeds vs b20's 2:

| | gap tr | gap va | losses tr | losses va | backwards tr |
|---|---|---|---|---|---|
| b20 (2) | 3.6, 4.7 | 2.9, 3.3 | 15.9, 24.5 | 3.6, 8.3 | 0.78, 0.83 |
| ep4 (3) | 4.1, 4.5, 2.1 | 4.1, 2.3, 1.7 | 15.8, 19.8, 20.2 | 0.9, 1.9, 6.3 | 0.92, 0.87, 0.75 |

- the validation-losses separation is gone (6.3 > 3.6). ep4 = b20 within the seeds, on everything
- still the baseline: same quality for 30% less compute. But not an improvement, and the notes above that call it one
  are wrong
- the spread is training outcome, not eval noise: seed 3's own checkpoints at 16 / 18 / 20M read +1.7 / +1.5 / +2.1
- what this means for the whole round: one seed of a config spans ~+2 to +5 gap and 16 to 25 train losses. Every
  1-seed arm of this round (lr1e4, mistake03, beta025, height) sits inside that cloud. The only clear result is kl02
  (worse). Not "no effect", but "not measurable with one seed". From now on: 3 seeds per arm (~1.8 h on the Mac with
  ep4), or nothing is decided
- queued: mistake03 seeds 2-3 (tr-queue8.sh, ~2 x 48 min): the user's direction, and its seed 1 had the best
  backwards and a good train count

Also: the Mac stalled twice (beta025 paused 16 h overnight, ep4 s2 ten stalls of 10-37 min). The queue now runs under
`caffeinate -dis` (keeps the display and the system awake on power). A closed lid on battery still sleeps.

## 6. Decisions (user, 2026-12-05)

- **baseline = e4-mistake03 (m3)**: the pace trade is acceptable, pace to be won back alongside
- **3 seeds per arm** (~2 h per arm on the Mac at ~38 min a run)
- **next build: 1D conv over the lookahead points**
- incident cost in the reward: deferred (user expects it to only make the car slower)

Pace recovery, arm 1 (running, tr-queue12.sh): **m3-fade10**, `--mistake-fade 10000000`: the mistake share goes
0.3 -> 0 linearly over 10-20M, so the end of the run (the LR decay, where the pace is made) drives the normal starts.
W&B: `4_driving/mistake_share`. Arm 2 if needed: more steps.

**Result: no pace back. Drop.** Paired with the m3 seed of the same number (identical to 10M):

| seed | gap tr: m3 -> fade | losses tr: m3 -> fade | gap va: m3 -> fade |
|---|---|---|---|
| 1 | +3.8 -> +4.2 | 16.7 -> 21.0 | +3.1 -> +3.8 |
| 2 | +2.0 -> +2.3 | 14.6 -> 13.1 | +1.3 -> +1.8 |
| 3 | +1.3 -> +1.0 | 15.1 -> 17.0 | +2.4 -> +1.1 |

- pace +0.2 on average (+0.4, +0.3, -0.2): nothing like the ~2% m3 gave up
- losses +1.6 on average: some of the safety goes with the fade
- so the pace cost isn't made by the start mix at the end of the run; what the policy became in the first half stays.
  Arm 2 (m3-40m, 3 seeds, after m3-sev) tests whether steps buy it back

**Same seed = same run, on the Mac.** m3-fade10 seeds 1-2 match e4-mistake03 seeds 1-2 checkpoint for checkpoint up
to 10M, where the fade starts. So an arm that changes something late (a fade, a schedule) is a paired comparison
with the baseline's seed (the difference after the change point is the arm plus chaos from there). An arm that
changes step 0 (spot picking, the encoder) is not: chaos takes over within the first updates.

**Spot picking (m3-sev, tr-queue13.sh):** `--mistake-memory 128` (was 32: ~40 min of training
per track) and `--mistake-scrape-weight 0.25`: a spot is picked with probability proportional to its weight, 1 for a
spin or an off, 0.25 for a wall contact alone; a contact that turns into a spin within the same 100 m is upgraded to 1.
Uniform picking over entries already weighs a corner by how often it fails; this weighs by how badly. Smoke-tested
(8 tracks, a wobbly scripted driver: both weights recorded, starts move).

**Result: worse. Drop.** Not paired (the change acts from step 0), so against all 6 m3 seeds:

| | m3-sev s1 / s2 / s3 | m3 (6 seeds) |
|---|---|---|
| losses /100km tr | 17.5 / 27.3 / 17.9 | 10.8-16.7 (mean 14.3) |
| losses /100km va | 8.0 / 10.2 / 1.8 | 0-6.3 |
| clean tr | 0.59 / 0.38 / 0.60 | 0.59-0.74 |
| gap tr | +1.7 / +3.5 / +3.7 | median +1.8 |

- every sev seed has more train losses than every m3 seed (permutation p = 1/84 = 0.012): most of what mistake
  starts bought is gone, and no pace for it
- two changes at once, so no attribution. My suspect is the memory: 128 entries per track keep spots the policy has
  long fixed (~2.5 h of training at today's onset rates), so the starts drift away from the current mistakes. The
  weight only reshuffles within that. A later test, if any: memory 32 + weight 0.25 alone

## 8. Conv encoder (built 2026-12-05)

`--encoder conv` (train.PointEncoder), `--lookahead-step` (obs.configure):
- the lookahead points as a strip [channels, points]: left x, left y, right x, right y (+ heights with --obs-height).
  The car's 21 inputs pass by it
- 3 conv layers along the points, 32 filters, kernel 5 (the 2nd and 3rd stride 2), then a linear layer to 128
  features; car inputs + features -> the usual 2 x 256 MLP. One encoder for the actor, one for the critic (as the MLP
  has today)
- `--lookahead-step 5`: 65 points every 5 m from -20 to 300 (a conv wants an even grid). 0 = today's 21 uneven
  points. Heights fit as one more channel, not 21-42 more flat inputs
- inputs keep the running normalization per input, as today (so the conv doesn't see one scale per channel: a
  possible later change)
- old checkpoints load unchanged (the MLP path builds the same layers in the same order); eval.py reads the new args
- speed: torch's Conv1d on the Mac's CPU is pathological (690 ms for a [1536, 4, 65] minibatch fwd+bwd). Conv1dMM
  computes the same thing as unfold + one matmul (45 ms, identical results). Still, measured with a run going on: ~2
  h per run with 21 points, ~3 h with 65 (MLP: 38 min). The Mac GPU (MPS) does the update in ~10-15 ms per
  minibatch, but splitting rollout (CPU) and update (GPU) devices is a train.py change I left alone while the user
  works on the desktop speed. The desktop's CUDA makes this cheap
- plan (user, 2026-12-05): the conv arms go to the desktop, 3 seeds in parallel, updates on CUDA (rollouts stay on
  the CPU: faster there). The user is speeding up the desktop path now. The Mac takes pace recovery arm 2 instead:
  **m3-40m** (3 seeds, LR decay over 40M, ~75 min a run, tr-queue14.sh after m3-sev)

**Mac after the user's speed commit (6534101, 2026-12-05):** bench_speed.sh (m3 settings, 22 updates, idle Mac),
training steps/s: defaults 12.7k (old code ~9.4k), 8 update threads 12.9k, update-compile 10.5k (10.4k with 8
threads), update on MPS 12.3k, old spin values 12.7k (so spin 0 is right here too). Two runs at once: 11.5k + 11.4k =
22.9k (1.8x one run). torch 2.14.1, 6 ATen/OpenMP threads of 8. m3-40m then went 3 seeds at once (tr-queue15.sh).

## 9. Next (planned)

(Superseded: see section 10 and [training-notes-2.md](training-notes-2.md).)

- give more workers to the tracks with more spots (the other way to spend samples where they matter)

**Observation**
- 1D convolution over the lookahead points (many points made the MLP collapse before: with a conv, more points may
  work). 
- `--obs-height` (built, never run; corkscrew is on the never-clean list)

**Architecture** (Mac only for now): bigger MLP, frame stacking as a cheap memory test before RNNs.

**Speed** (2026-12-05): a 20M run takes 22 min on the desktop (was 35), 3 seeds at once ~27 min; heavy or
recurrent models go to the desktop. Details, settings per machine and what's left: [speed.md](speed.md).

## 10. Architecture round (2026-12-05 night to 12-06)

Asked (user, 2026-12-05): fewer incidents / more clean drives first, then pace, by changing the network rather than
the reward. 6 seeds per arm, 20M steps, the m3 settings otherwise. Desktop arms (prefix `dk20m-`) ran 3 at once
against a desktop m3 control; Mac arms (`tr20m-`) 2 at once against the 6 Mac m3 seeds.

**Code** (git worktree `.wt/arch`, branch `arch`, uncommitted; to move into the main tree): protocol 10 (tyre slip /
load / force / grip fields in the worker), `obs.configure(history=, privileged=)`, train.py `--critic-privileged`,
`--obs-history`, `--body residual --res-blocks`, `--recurrent lstm` (truncated BPTT over the 256-step rollout,
minibatches = groups of envs, state reset where an episode starts; evals through `StatefulPolicy`),
`scripts/analysis/arm_table.py` (per-run final drives metrics, arm means, permutation p vs a control).

| arm | flags | seeds | gap tr mean / median | losses /100km tr | losses va | clean tr | min/run | verdict |
|---|---|---|---|---|---|---|---|---|
| **conv + privileged critic** | `--encoder conv --critic-privileged` | 6 (Mac) | **+5.5 / +5.5** | **9.6** | **1.0** | **0.71** | 32 desktop | best |
| **conv** | `--encoder conv` | 6 | +5.2 / +5.1 | 11.1 | 2.6 | 0.68 | 32 | new baseline |
| conv5 | + `--lookahead-step 5` (65 points) | 6 | +5.2 / +5.1 | 10.5 | 2.5 | 0.71 | 37 | = conv, learns faster early |
| conv + history | + `--obs-history 1 3 7 15` | 6 (2 Mac, 4 desktop) | +5.2 / +5.4 | 12.7 | 2.4 | 0.62 | 35 | no gain over conv |
| m3 control | | 12 (6 + 6) | +0.3 / +1.9 | 15.2 | 3.5 | 0.63 | 33 | |
| LSTM | `--recurrent lstm` (256) | 6 | +3.9 / +4.2 | 16.2 | 6.1 | 0.57 | 95 | pace only, 3x the time |
| residual MLP | `--body residual --hidden 512 --res-blocks 2` | 6 | +2.5 / +2.3 | 17.1 | 5.2 | 0.57 | 46 | no |
| privileged critic (MLP) | `--critic-privileged` | 6 | -2.6 / +2.5 | 15.1 | 3.9 | 0.62 | 31 | no (s2 collapsed to -29%) |
| gamma 0.998 | `--gamma 0.998` | 6 (Mac) | +0.1 / -0.2 | 15.3 | 6.1 | 0.60 | 41 Mac | no |
| history (MLP) | `--obs-history 1 3 7 15` | 6 | +1.0 / +2.0 | 19.4 | 8.8 | 0.55 | 31 | worse |
| lambda 0.98 | `--gae-lambda 0.98` | 6 (Mac) | +1.7 / +2.1 | 19.5 | 8.8 | 0.54 | 41 Mac | worse |

- **Machines agree.** Desktop m3 vs Mac m3: p 0.53 (pace) / 0.86 (losses), so the two controls pool (12 seeds) and
  arms compare across machines (conv-priv on the Mac vs conv on the desktop). Same seed on the two machines is not the
  same run.
- **m3 is bimodal.** 3 of 12 control seeds (Mac s4, desktop s2 and s4) settle slow and safe at -6 to -7% with 11-14
  losses; the other 9 sit at +1.5 to +4.5. A 6-seed mean depends on how many slow seeds it draws: compare medians on
  pace. None of the 24 conv seeds (4 arms) went slow; the MLP arms still produce them (priv s2 -29%, hist s1 -6.5).
- **The conv encoder is the gain** (vs the desktop control: p 0.001 pace, 0.008 losses). conv and conv5 end equal,
  so it's the encoder, not the denser lookahead; conv5 is ahead early (+2.1 vs -1.2 at 6M). Even on the 21 uneven
  points. As fast as the MLP on the desktop's GPU; on the Mac's CPU a conv run took ~150 min per pair (2.3k steps/s).
- **The privileged critic helps on the conv, not on the MLP**: conv-priv vs conv losses 9.6 vs 11.1 (p 0.09), val
  1.0 vs 2.6 (3 seeds with none). The user (W&B): explained variance a bit higher and dips less, gain mild.
- **Memory doesn't pay at 20M.** LSTM: fastest pace early (+0.7 at 6M vs -6.1 control, -1.2 conv), plateaus ~+3.5
  from 12M; losses stay ~29 until 14M then drop late; its losses swing twice the control's between checkpoints (sd
  4.8 vs 2.0 over 12-20M). Frame history: neutral on conv, worse on the MLP.
- **Bigger body (residual, 8.5M parameters), gamma, lambda: no.** What moved the numbers is how the road ahead is read.

Incidents: the desktop queue waited on a pid that was the tmux server (never exits): relaunched by hand. The first
LSTM attempt crashed at its first eval (the drives grid has 38 envs, the suite 48: the policy kept a 48-env memory;
fixed in StatefulPolicy). A Windows Update reboot at 05:46 killed the first MLP-history attempt (rerun 12-06).
Failed attempts are in `.wt/arch/runs/failed/` on each machine.

**Next**: the observation round, plan in [training-notes-2.md](training-notes-2.md).

## Runs

| run | gap tr / va | clean tr / va | losses /100km tr / va | spots tr / va | back ok | notes |
|---|---|---|---|---|---|---|
| b20 s1 | +3.6 / +2.9 | 0.62 / 0.92 | 15.9 / 3.6 | 35 / 3 | 0.78 / 0.77 | re-eval, new drives |
| b20 s2 | +4.7 / +3.3 | 0.48 / 0.75 | 24.5 / 8.3 | 50 / 7 | 0.83 / 0.92 | re-eval, new drives |
| lr1e4 s1 | +3.7 / +2.9 | 0.48 / 0.83 | 20.9 / 3.6 | 45 / 1 | 0.84 / 0.85 | KL 3x lower, slow start, same end |
| ep4 s1 | **+4.1 / +4.1** | 0.54 / **0.96** | 15.8 / **0.9** | 36 / 1 | **0.92** / 0.85 | 36 min (vs ~50) |
| ep4 s2 | +4.5 / +2.3 | 0.47 / 0.83 | 19.8 / 1.9 | 46 / 1 | 0.87 / 0.79 | val finish 0.83; stalls 15:26-18:42 (Mac busy/asleep) |
| kl02 s1 | -2.6 / -4.6 | 0.33 / 0.67 | 30.9 / 12.5 | 64 / 5 | 0.68 / 0.79 | ~2 epochs per batch in practice: undertrained |
| mistake03 s1 | +3.8 / +1.8 | 0.58 / 0.67 | 16.6 / 9.4 | 39 / 6 | **0.90 / 0.94** | spot_start_share 0.27-0.30; val worse |
| mistake03 s2 | +3.9 / +3.4 | 0.60 / 0.88 | **14.9** / 2.7 | **31** / 1 | 0.89 / 0.81 | lowest train losses of any run |
| mistake03 s3 | +4.8 / +4.1 | 0.51 / 0.79 | 18.7 / 4.5 | 42 / 3 | 0.66 / 0.73 | |
| mistake03 s4 | +4.6 / +4.6 | 0.41 / 0.88 | 23.7 / 1.8 | 51 / 2 | 0.74 / 0.73 | |
| mistake03 s5 | -0.2 / -2.5 | 0.46 / 0.58 | 21.2 / 19.6 | 59 / 8 | 0.79 / 0.71 | |
| mistake03 s6 | +4.3 / +3.5 | 0.48 / 0.67 | 22.8 / 9.8 | 48 / 4 | 0.84 / 0.85 | |
| beta025 s1 | +4.5 / +3.4 | 0.37 / 0.79 | 26.0 / 4.5 | 55 / 2 | 0.61 / 0.63 | faster, less safe, backwards worst; paused 22:47-14:48 (Mac asleep) |
| e4-h512 s1 | **+4.9 / +3.9** | 0.49 / 0.67 | 24.8 / 11.9 | 52 / 5 | 0.88 / 0.83 | fastest 20M run, ahead from 8M; less safe; 50 min |
| e4-height s1 | +1.4 / +1.9 | **0.63** / 0.96 | 16.1 / 0.9 | **31** / 1 | 0.80 / 0.65 | 2.7% slower on every kind of track, not safer than e4 s1 |
| e4-mistake03 s1 | +3.8 / +3.1 | 0.60 / 0.96 | 16.7 / 0.9 | 35 / 1 | 0.80 / 0.81 | |
| e4-mistake03 s2 | +2.0 / +1.3 | 0.59 / 0.83 | 14.6 / 3.6 | 31 / 2 | 0.69 / 0.75 | |
| e4-mistake03 s3 | +1.3 / +2.4 | 0.59 / 1.00 | 15.1 / 0.0 | 38 / 0 | 0.93 / 0.88 | |
| e4-mistake03 s4 | -7.0 / -7.6 | **0.74** / 0.79 | **10.8** / 4.5 | 26 / 2 | 0.85 / 0.79 | very slow, very safe |
| e4-mistake03 s5 | +2.1 / +1.8 | 0.62 / 0.79 | 15.4 / 4.5 | 34 / 2 | 0.70 / 0.71 | |
| e4-mistake03 s6 | +1.5 / +1.3 | 0.63 / 0.79 | 13.0 / 6.3 | 31 / 2 | 0.85 / 0.83 | |
| e4-mistake05 s1 | +0.2 / +0.4 | 0.35 / 0.50 | 27.0 / 12.5 | 76 / 10 | 0.80 / 0.75 | bad all run (nominal survival 0.54) |
| e4-mistake05 s2 | +1.5 / +0.8 | **0.73** / 0.75 | **12.1** / 8.0 | 29 / 4 | 0.75 / 0.73 | lowest train losses of any run |
| e4-mistake05 s3 | +3.7 / +3.3 | 0.59 / 0.92 | 15.3 / 1.8 | 38 / 2 | 0.70 / 0.69 | rerun (1st try: worker crash at 10M, torino left the RACE state) |
| m3-fade10 s1 | +4.2 / +3.8 | 0.51 / 0.92 | 21.0 / 1.8 | 48 / 2 | 0.84 / 0.85 | = m3 s1 to 10M |
| m3-fade10 s2 | +2.3 / +1.8 | 0.67 / 0.75 | 13.1 / 7.1 | 30 / 3 | 0.79 / 0.85 | |
| m3-fade10 s3 | +1.0 / +1.1 | 0.59 / 0.79 | 17.0 / 4.5 | 33 / 2 | 0.89 / 0.90 | |
| m3-sev s1 | +1.7 / +1.4 | 0.59 / 0.79 | 17.5 / 8.0 | 39 / 3 | 0.79 / 0.69 | memory 128 + scrape weight 0.25 |
| m3-sev s2 | +3.5 / +1.4 | 0.38 / 0.54 | 27.3 / 10.2 | 56 / 6 | 0.88 / 0.85 | |
| m3-sev s3 | +3.7 / +3.1 | 0.60 / 0.92 | 17.9 / 1.8 | 39 / 2 | 0.80 / 0.81 | |
| e4-h512 s2 | +1.7 / +2.2 | 0.57 / **1.00** | 18.6 / **0.0** | 39 / 0 | 0.88 / 0.88 | stuck at -10 to 10M, then +11 in 2M; slow and safe |
