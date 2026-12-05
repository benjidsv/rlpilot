#!/usr/bin/env bash
# Training speed of the m3 baseline's settings under a few configurations: no evals, no W&B, ~20 updates each.
#
#     scripts/bench_speed.sh                      # the default set below
#     scripts/bench_speed.sh "--update-threads 8" "--update-device mps"   # your own, one quoted string each
#
# Each line: the configuration, wall minutes (startup and compiling included), then train.py's own summary: the split
# in minutes and the training steps/s (the loop only, startup excluded: compare these). Run it on an idle machine.
# The spin options never change results; the update's (device, threads, graph, compile) only change float rounding.
set -euo pipefail
cd "$(dirname "$0")/.."
STEPS=${STEPS:-270336}  # 22 updates of 48 x 256
M3="--seed 1 --lost-control-cost 5.0 --no-best-only-progress --terminal 10.0 --gamma 0.995 --progress-units metres
 --lost-control-causes backwards --steer-noise-power 0.0 --steer-noise-speed 20.0 --steer-noise-floor 0.1 --learned-std
 --obs-height none --gearbox auto --gae-lambda 0.95 --no-fixed-gear-inputs --pedal-std-floor 0.2 --steer-std-floor 0.1
 --steer-noise-straight 0.05 --weave-cost 0.0 --stuck-cost 0.0 --idle-cost 0.5 --wrong-way-cost 0.0 --crashed-share 0.25
 --mistake-share 0.3 --std-max 0.5 --noise-beta 0.5 --noise-dims steer pedal --wall-cost 1.0 --offroad-cost 0.01
 --width-bonus 0.0 --width-fade 0 --auto-upshift 0.92 --heading-best 5.0 --update-epochs 4"
if [ $# -eq 0 ]; then
  set -- "" "--update-threads 8" "--update-compile" "--update-compile --update-threads 8" "--update-device mps" \
         "--spin-us 50 --client-spin-us 1000"
fi
PY=${PY:-uv run python}
for cfg in "$@"; do
  t0=$(date +%s)
  line=$($PY scripts/train.py $M3 --exp-name "bench$$" --no-track --eval-every 0 --total-timesteps "$STEPS" \
         --anneal-timesteps 20000000 $cfg 2>&1 | tr '\r' '\n' | grep -a "^time:" || echo "time: failed")
  t=$(( $(date +%s) - t0 ))
  printf "%-40s wall %4.1f min   %s\n" "${cfg:-(defaults)}" "$(echo "$t/60" | bc -l)" "$line"
done
rm -rf "runs/bench$$"__*
