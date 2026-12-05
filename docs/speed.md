# Training speed

Measured 2026-12-05 on the desktop (Ryzen 7 7700X 8 cores / 16 threads, RTX 4070 Ti, WSL with 24 GB) and the Mac
(8 cores, 16 GB), on the m3 baseline (e4-mistake03, 20M steps, eval every 2M). Commits 6534101 and 98defc4.

## Where a run's time goes

| m3, 20M, desktop | before | after |
|---|---|---|
| rollout: policy | 10.8 min | 3.8 |
| rollout: env (sim + Python) | 9.6 | 9.3 |
| update | 3.3 | 0.6 |
| evals (9 at 2M + the final) | 6.2 | 6.1 |
| **wall clock** | **34.8 min** | **22.2** |

Training alone: 13.0k -> 23.6k steps/s on the desktop, ~9.4k -> 12.7k on the Mac. The old default ran the whole
thing on CUDA, where a 48-row policy call per step costs more in kernel launches than in maths (1.6 ms a step vs 0.6
on the CPU). What's left is mostly the sim (the 48 workers' wake-ups and resets) and the evals.

## What changed (and how it was checked)

| change | what it does | platform | gain | results |
|---|---|---|---|---|
| CPU rollout, `--update-device auto` | policy on the CPU, the batch to the GPU once per update | any | policy 1.6 -> 0.6 ms/step | rollout bit-identical |
| leaner CPU path | no distribution arg checks, no rollout entropy, speed computed once, no `.item()` per minibatch | any | policy -16% | bit-identical (weight checksum vs the old code) |
| `--cuda-graph` (default on CUDA) | each minibatch step (forward, losses, backward, clip, Adam) replayed as one CUDA graph | CUDA | update 103 -> 22 ms | graph = the same steps run eagerly, bit for bit; foreach Adam rounds unlike fused |
| no busy-waiting (`--spin-us 0 --client-spin-us 0`) | workers and trainer sleep on a futex / os_sync | any | 1 run: equal; 3 runs at once 39k -> 48k | identical |
| `sweep.py --parallel N` | N runs at once, staggered starts | any | desktop: 3 runs 58.5k steps/s in all (1 run ~22k); Mac: 2 runs 1.8x | identical (lockstep, deterministic engine) |
| vectorized eval drives | the drives' per-env Python loop in numpy | any | drives 17.5 -> 15.7 s | identical rows |
| workers freed before the final eval | training and regular eval workers closed first | any | peak RAM per run ~220 -> 86 workers | identical |
| `--rollout-device cuda` | the rollout's policy call as one CUDA graph | CUDA | 1 run 22.1k -> 24.9k; 3 runs 58.5k -> 54k (they queue for the GPU) | same distribution, GPU random stream |
| `--rollout-device auto` (default) | cuda when the update runs on CUDA, else cpu; the evals' policy as CUDA graphs too (one per batch size) | CUDA | see below | GPU random stream; evals repeat exactly on the GPU, differ at the coin-flip level from a CPU eval of the same checkpoint |
| `--eval-every 0`, `5_perf/*`, `time:` line | benchmarks without evals; where each run's time went | any | tooling | - |
| `scripts/bench_speed.sh` | short m3 runs per configuration, steps/s | any | tooling | - |

## Settings to use

- **Desktop:** defaults (since 2026-12-05 evening: rollout and evals on CUDA, CUDA-graph update), `--parallel 3` for
  several seeds (RAM: ~5.3 GB a run; 4 runs need the 26 GB WSL limit). The one place the CPU rollout is faster: the
  MLP with 3 runs at once (61.2k vs 57.4k steps/s, ~2 min more on a 6-seed 20M sweep); `--rollout-device cpu` gets it
  back, but its runs don't pair seed by seed with CUDA ones (another random stream).
- **Mac:** defaults (`auto` = CPU there: nothing changes), `--parallel 2` (16 GB: 3 runs would fill it). Not worth it
  there: `--update-compile` (12.7k -> 10.5k), `--update-threads 8` (12.9k), `--update-device mps` (12.3k).

## Conv encoder (`--encoder conv`), desktop, 2026-12-05

Training steps/s (scripts/bench_speed.sh, m3 settings, no evals; 3 at once = 3 copies 10 s apart, 2.5M steps each, the
sum):

| model | 1 run, CPU rollout | 1 run, CUDA rollout | 3 at once, CPU | 3 at once, CUDA |
|---|---|---|---|---|
| MLP | 21.6k | **24.6k** | **61.2k** | 57.4k |
| conv, 21 points | 15.0k | **22.8k** | 42.3k | **51.2k** |
| conv, 65 points (`--lookahead-step 5`) | 10.1k | **20.3k** | 28.2k | **42.2k** |

Per call (bare network): the rollout's policy for 48 envs on the CPU 372 µs (MLP), 1226 (conv 21), 2348 (conv 65); as
a CUDA graph ~220-280 µs for all three. Update minibatch [1536] as a CUDA graph 0.45 / 1.17 / 2.42 ms (14 / 37 / 77 ms
an update). `Conv1dMM` vs torch's `nn.Conv1d` here: torch's is 10-20% faster on the CPU rollout, Conv1dMM 30% faster
in the CUDA-graph update (1.17 vs 1.67 ms), equal in the CUDA-graph rollout: kept everywhere.

Evals (one regular eval of the same 600k checkpoint, policy on the CPU vs as CUDA graphs): conv 65 points 116.5 ->
56.6 s (policy 65.6 -> 11.2 s), MLP 29.3 -> ~26 s. Eagerly on CUDA (no graph) the policy is no faster than the CPU
(MLP 169 -> 256 µs a call, conv 21 points 550 -> 554).

## Heavier and recurrent policies (desktop, per rollout step for 48 envs, µs; update in ms)

| model | CPU 1 thread | CPU 4 threads | CUDA | CUDA graph | update CPU | update CUDA |
|---|---|---|---|---|---|---|
| MLP 256x2 (now) | 224 | 119 | 194 | 90 | 242 | 35 |
| MLP 512x3 | 1044 | 422 | 256 | 125 | 1077 | 45 |
| MLP 1024x3 | 3785 | 1407 | 250 | 146 | 3538 | 80 |
| GRU 256 | 377 | 186 | 246 | 80 | 1226 | 292 |
| LSTM 256 | 503 | 202 | 236 | 88 | 502 | 296 |
| LSTM 512 | 1909 | 608 | 233 | 94 | 1518 | 278 |

(bare networks; the update is 4 epochs x 8 minibatches, recurrent ones as BPTT over 6 envs' 256 steps.) Heavy or
recurrent models belong on the desktop, rollout and update on CUDA. `--rollout-device cuda` still needs the recurrent
state carried across steps inside its graph once a recurrent agent exists.

## Tried, not kept

- engine at -O3: identical results, no faster
- torch.compile of the rollout policy: 370 -> 278 µs a step, behind the CUDA graph (161 µs incl. copies)
- the 4 eval drives in parallel threads: identical rows but 2.5x slower (38 s vs 15 s), the threads contend
- worker / client spin values (0-50 / 0-3000 µs): ±3% for one run; spinning costs a lot with several runs
- more rollout threads: 370 -> 300 µs a step, but takes cores from parallel runs

## Levers left

- **evals, ~30% of a run now:** `--eval-every 4000000` saves ~3 min a run; grid drive only at intermediate evals
  another ~1.5 min. Fewer points on the curves: a research call.
- **engine restart, ~3 ms a reset holding every worker:** physics module reload 0.8 ms, car init (module loads, XML
  parsing) ~2 ms, the 1 s settle 0.7 ms. Caching the loads: ~5% of training, engine surgery with bit-identity checks.
  A shorter settle changes results (new baseline).
- **fewer seeds for the same confidence:** paired, scenario-by-scenario comparisons on the suite (`sign_test`).
