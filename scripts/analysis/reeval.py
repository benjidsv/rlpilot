"""Re-evaluate every checkpoint of a finished run with today's in-run eval, as a new run (W&B can't log into an old
run's past steps). Same as train.py's evals: the suite's eval tiers + K grid drives (1 lap, capped) at each
checkpoint; the last checkpoint plays the whole suite and K drives of 2 full laps too.

    uv run python scripts/analysis/reeval.py runs/sw100m-auto-both-pressure-gate05-cap05-idle05-long__1__1795648292 \
        --name pi-baseline-100m

Writes runs/<name>/eval/<step>{,-laps,-drives}.csv (+ -laps2, -laps2-drives at the end) and runs/<name>/args.json
(the source run's args, plus reeval_of), and logs 3_eval/* against global_step = the checkpoint's step to W&B
(project RLPilot, group = name). Resumable: checkpoints whose CSVs exist are skipped (and not logged again).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import wandb

sys.path.insert(0, str(Path(__file__).parent.parent))
from eval import load_policy  # noqa: E402

from rlpilot import evaluate  # noqa: E402
from rlpilot.tracks import load_split  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--name", required=True, help="the new run's name (folder, W&B run and group)")
    p.add_argument("--drives", type=int, default=evaluate.DRIVES)
    p.add_argument("--jitter", type=float, default=evaluate.JITTER)
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--no-track", action="store_true", help="CSVs only, no W&B")
    a = p.parse_args()

    ckpts = sorted(c for c in (a.run / "checkpoints").glob("*.pt") if c.stem.isdigit())
    src = json.loads((a.run / "args.json").read_text())
    out = Path("runs") / a.name
    (out / "eval").mkdir(parents=True, exist_ok=True)
    args = src | {"exp_name": a.name, "reeval_of": a.run.name, "eval_drives": a.drives, "eval_jitter": a.jitter}
    (out / "args.json").write_text(json.dumps(args, indent=2))
    todo = [c for c in ckpts if not (out / "eval" / f"{c.stem}-drives.csv").exists()]
    print(f"{len(ckpts)} checkpoints, {len(todo)} to evaluate -> {out}")
    if not todo:
        return

    wandb.init(project="RLPilot", name=a.name, group=a.name, config=args, dir=str(out), id=a.name.replace(".", "-"),
               resume="allow", mode="disabled" if a.no_track else None)
    wandb.define_metric("3_eval/*", step_metric="global_step")
    wandb.define_metric("5_perf/*", step_metric="global_step")
    split = load_split()
    split_of = {t: s for s in ("validation", "train") for t in split[s]}
    tiers = src.get("eval_tiers", ["nominal", "crashed"])
    suite = evaluate.Suite([r for r in evaluate.load_suite(("validation", "train")) if r["tier"] in tiers], a.workers)
    laps = evaluate.GridLaps(split["validation"] + split["train"], laps=1)
    try:
        for c in todo:
            policy, ckpt = load_policy(c)
            step, final = int(ckpt["step"]), c == ckpts[-1]
            t0 = time.time()
            if final:  # every tier, as train.py's last eval
                full = evaluate.Suite(evaluate.load_suite(("validation", "train")), a.workers)
                try:
                    rows = full.run(policy)
                finally:
                    full.close()
            else:
                rows = suite.run(policy)
            evaluate.write_results(rows, out / "eval" / f"{c.stem}.csv")
            drive_rows = evaluate.drives(laps, policy, a.drives, a.jitter)
            lap_rows = [r for r in drive_rows if r["drive"] == 0]
            evaluate.write_laps(lap_rows, out / "eval" / f"{c.stem}-laps.csv")
            metrics = evaluate.summarize(rows) | evaluate.summarize_laps(lap_rows, split_of) \
                | evaluate.summarize_drives(drive_rows, split_of)
            if final:
                full_laps = evaluate.GridLaps(laps.tracks, laps=2, cap=None)
                try:
                    d2 = evaluate.drives(full_laps, policy, a.drives, a.jitter)
                finally:
                    full_laps.close()
                evaluate.write_laps([r for r in d2 if r["drive"] == 0], out / "eval" / f"{c.stem}-laps2.csv")
                evaluate.write_laps(d2, out / "eval" / f"{c.stem}-laps2-drives.csv")
                metrics |= evaluate.summarize_laps([r for r in d2 if r["drive"] == 0], split_of, "laps2") \
                    | evaluate.summarize_drives(d2, split_of, "drives2")
            # written last: its presence marks the checkpoint as done
            evaluate.write_laps(drive_rows, out / "eval" / f"{c.stem}-drives.csv")
            wandb.log({f"3_eval/{k}": v for k, v in metrics.items()}
                      | {"5_perf/eval_seconds": time.time() - t0, "global_step": step})
            v = "validation"
            print(f"{step / 1e6:6.1f}M  gap {metrics[f'{v}/drives/gap']:+.1f}% / train "
                  f"{metrics['train/drives/gap']:+.1f}%   clean {metrics[f'{v}/drives/clean_rate']:.2f} / "
                  f"{metrics['train/drives/clean_rate']:.2f}   finish {metrics[f'{v}/drives/finish_rate']:.2f} / "
                  f"{metrics['train/drives/finish_rate']:.2f}   start {metrics['train/drives/start_delta']:+.2f} s   "
                  f"({time.time() - t0:.0f} s)", flush=True)
    finally:
        suite.close()
        laps.close()
        wandb.finish()


if __name__ == "__main__":
    main()
