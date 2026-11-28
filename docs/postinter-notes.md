# Current state of the agent (metrics)
### sw100m idle05-long, final checkpoint (100M). Gap = how much faster than the bot (+ = faster).

**2 laps from the grid, one drive per track** (what the eval does now)

| split | finish | lap 2 gap vs bot's best (median) | range | fully clean |
|---|---|---|---|---|
| train | 28/32 | +4.2% | -5.0% .. +10.8% | 15/32 |
| validation | 5/6 (torino doesn't) | +2.7% | -1.9% .. +5.8% | 2/6 |
| test | 3/3 | +4.8% | nords +1.1%, pinabashi +6.6%, tuna +6.8% | - |

lap 1 (standing start) vs the bot's lap 1: +5.7% (median, train + validation)

**Same laps, 8 drives each with tiny action noise** (1e-5, nothing a driver would feel)

| split | finish rate | tracks always / sometimes / never | fully clean rate |
|---|---|---|---|
| train | 0.90 | 25 / 6 / 1 | 0.49 |
| validation | 0.75 | 4 / 1 / 1 (torino) | 0.38 |
| test | 0.79 | 2 / 1 / 0 | 0.54 |

- the "sometimes" tracks: nordschleife 3/8, salty 2/8, lombaro, ole-road-1, street-1 4/8, kurpfalzring 6/8, hidden-valley, longjour 7/8
- on those, the first loss of control is at the same spot every time (nords ~7.5 km). the coin flip is whether it recovers
- e.g. nordschleife alone: spins at 12.2 km, stops, then sits on full brake in 1st until the 10 s no-progress end. same freeze as the backwards starts

**Scenario suite** (500 m from a launch)

| | train | validation | test |
|---|---|---|---|
| nominal survival | 0.85 | 0.88 | 0.89 |
| nominal clean | 0.73 | 0.83 | 0.68 |
| crashed completion | 0.46 | 0.43 | 0.42 |

- crashed, by heading: facing forward (< 90 deg) 0.87, facing backwards (>= 120 deg) 0.00 (0 of 146)
- suite pace 1.003 vs lap pace 1.048: not a bug. each scenario starts with a launch (~0.25 s lost per 500 m), and a median over 500 m stints isn't a lap time

| pace, same checkpoint | vs bot |
|---|---|
| lap 2 time / bot's best lap (per track median) | 1.043 |
| same lap cut in 500 m windows | 1.040 |
| suite stints, driven flying (median over stints) | 1.028 |
| suite stints as they are (from a launch) | 1.005 |

**Standing start vs the bot** (median over 41 tracks)

| at | 50 m | 100 m | 200 m | 400 m | 800 m |
|---|---|---|---|---|---|
| delta | -0.25 s | -0.22 s | -0.15 s | -0.21 s | -0.58 s |

- (- = ahead of the bot.) the car is ahead from the first metres. worst track at 50 m: +0.03 s
- correction: a first version of this table said +0.5 s at 50 m. that probe had a bug (the car's distance counted from 4 m behind the line, the bot's from its own start)
- what looks slow in replays: the HUD delta (and watch.py's) compares against the bot's fastest *flying* lap, so lap 1 from the grid always shows the start as a loss. the bot itself is ~6 s slower on its own lap 1

**Bang bang example:** validation lap clean at 54M 0.50, 56M 1.00, 58M 0.85, 60M 0.61


## Notes from replay observations
All around, the agent is pretty good. It's reliable (survives most of the time) and fast (median lap 3-4% faster than the reference bot). There is no wide gap between train and validation tracks, so the model does seem to generalize.
It has a few weak points, like reversing (0% crashed completion when facing backwards). It's line isn't the most optimal one, but it is good enough. Still a bit of wall scraping, bumping, sometimes a bit of weaving on straights (vestige from colored noise). It also doesn't see elevation (for example, it flies off a bit in the downhill corkscrew, most likely because it doesn't know about the slope).
There are also a few problems with evaluation: it's bang bang (varies wildy ckpt to ckpt), which makes sense considering we only test one run per track. Some metrics also dont seem to track the actual car performance, probably because of this kind of noise (especially completion/clean).

So, we have clear three issues: better metrics, a fix for backwards recovery, and a fix for standing starts. Of course, anything that also improves the broader behavior of the model is a win.

### 1. Better metrics

Since some tracks are a coinflip, the first idea was to introduce white noise at eval, which would average the agent's failures - potentially changing the result; however, the policy is already robust to noise: it's metrics barely change from 1e-5 to 0.1.
*Noise ladder: 100M final, 2 laps on all 41 tracks, 4 drives per level, white noise on steer + pedal every step*

| noise sd | what it means | train finish | train fully clean | val finish | train gap |
|---|---|---|---|---|---|
| 1e-5 | float rounding | 0.88 | 0.46 | 0.83 | +4.6% |
| 1e-3 | invisible | 0.91 | 0.45 | 0.79 | +4.6% |
| 0.01 | 0.03 deg of wheel per step, 1% pedal | 0.88 | 0.45 | 0.71 | +4.7% |
| 0.03 | 0.08 deg per step, 3% pedal | 0.88 | 0.46 | 0.71 | +4.5% |
| 0.1 | 0.28 deg per step, 10% pedal (training's steer floor) | 0.88 | 0.45 | 0.83 | +4.4% |

- one drive per track swings ~±0.03 in finish rate between drives, K=4 ~±0.02 (aggregate only: per track, 4 drives is still noisy, e.g. nords 0/4 here vs 3/8 before)

So we will now measure the evals as follows: multiple runs (k=4 for now) with small action noise (1e-5), with the pace selected from the clean laps (caveat: biases towards faster laps by hiding the one it fails).

I will also change the gap metrics from a factor to a delta (before, 1=the bot, 0.5 = half the bot, 2 = twice as fast; now +5 is 5% faster and so on). This will make it more straightforward to interpret and read.

### 2. Backwards Recovery

The agent does learn to sometimes recover from facing backwards. But it forgets that baility later on. In most runs, the std ceiling at 0.5 seemingly makes that task much harder (makes sense - the chain of actions to reverse is pretty hard to find, and needs big amounts of action noise, while still being unlikely to happen randomly, + the fact that crashed scenarios in backwards are less than 3% of the data).
So, the std cap seems to make it harder, but not impossible, it is sometimes learned but forgotten, which makes me think it's more of a reward/exploration problem (the policy doesn't explore enough towards that option), so a few solutions come to mind:
- potential based reward shaping: pay for turning towards the road, cancel it so it doesn't affect the optimal policy. Hypothesis: this won't work because it's a local optimum problem. 
- actual reward: pay for best alignement since the spin/accident. More literal, this will slightly bias the optimal policy but may work
- std shaping: could also make the std cap disabled in those scenarios, but even the runs without a cap struggle to reach good crashed metrics. For reference, the means: 0.36 without cap vs 0.05 with

**How they work** (reward.py "heading"; align = (1 + cos(angle)) / 2: 1 = facing down the road, 0 = backwards)

| | reward per step | flag |
|---|---|---|
| A (pure) | γΦ(s') − Φ(s), Φ = −k (1 − align), Φ = 0 at a failure | `--heading-potential 5` |
| A2 (not pure) | the same, Φ kept at the failure | `--heading-potential 5 --no-heading-pure` |
| B | k × gain of the best align since the start or the last backwards onset | `--heading-best 5` |

- Φ is 0 facing forward, so normal driving pays ~0 (Φ = k cos would tax every forward step by (1 − γ) k, ~0.6/s at k 5)
- A can't be farmed: an episode's total is γ^T Φ(end) − Φ(start), whatever happens in between. So freezing and turning round both earn +k, only the timing differs: no pressure, only a critic hint
- A2's extra pressure is small: freezing backwards keeps a drift of (1 − γ) k per step, so it earns k (1 − γ^T) ≈ 0.71 k over the 10 s, vs ~k for turning round. The gap is only ~0.29 k (~1.4 at k 5)
- B: until the first gain, the best follows the align down (pays from the worst angle), after that it only goes up. At most k per backwards onset
- k = 5 = 50 m of progress for a full 180°. Under what a deliberate spin costs (3-5 s of lost progress, 10+ at speed), so a spin + recovery can't pay. About a third of what freezing costs (−10 terminal, ~−4.5 idle)
- runs: 10M on the 100M recipe (cap05 + gate05 + idle05, anneal 30M), vs the existing sw10m idle05 run re-evaluated. Read backwards ok + backwards_escape, then gap + clean rate for the cost
- order: A first. Helps a bit → A2. Nothing → B


### 3. Standing starts


### Deffered ideas

Some ideas do not fit this pass, but they may still be valuable:
- disturbing the policy (what the white noise was for in 1.): sensor noise, control delay, grip changes or one off disturbances (eg a car hits you)
