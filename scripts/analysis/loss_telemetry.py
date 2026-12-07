"""Telemetry of the in-training drives eval (evaluate.drives: 4 drives per track, validation + train, 1 lap capped as in
train.py): every step's car state, tyre slip and actions, per drive, to see what happens before each loss of control.
Deterministic, so the drives (and their incidents) are the run's own final eval when given its final checkpoint.
usage: python scripts/analysis/loss_telemetry.py <checkpoint.pt> <out.npz>   (needs protocol 10 for the tyre fields)
out: per drive d, trace_d [steps, envs, len(FIELDS)] float32 and the drives' rows (json) for checking."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rlpilot import evaluate  # noqa: E402
from rlpilot.client import F  # noqa: E402
from rlpilot.tracks import load_split  # noqa: E402
from eval import load_policy  # noqa: E402

RAW = ("time", "dist_from_start", "dist_raced", "speed_x", "speed_y", "yaw_rate", "angle", "to_middle", "track_width",
       "damage", "wheels_off") + tuple(f"wheel_{k}{i}" for k in ("slip", "slip_opt", "slip_side", "slip_long")
                                         for i in range(4))
FIELDS = RAW + ("steer", "pedal", "lost", "raced")


def main():
    ckpt_path, out = Path(sys.argv[1]), Path(sys.argv[2])
    policy, ckpt = load_policy(ckpt_path)
    split = load_split()
    g = evaluate.GridLaps(split["validation"] + split["train"], laps=1)  # as train.py's eval
    cols = [F[k] for k in RAW]
    trace = []

    def recording(o):
        a = policy(o)
        env = g.env
        lost = env.reward.lost.any(axis=0).astype(np.float32)
        trace.append(np.column_stack([env._raw[:, cols], a[:, 0], a[:, 1], lost, env.reward.raced]).astype(np.float32))
        return a

    rows, saved = [], {}
    try:
        for d in range(evaluate.DRIVES):
            trace.clear()
            rows += [r | {"drive": d} for r in g.run(recording, 0.0, seed=d, offset=d / evaluate.DRIVES)]
            saved[f"trace_{d}"] = np.stack(trace)
            print(f"drive {d}: {len(trace)} steps, {sum(r['incidents'] for r in rows if r['drive'] == d)} incidents",
                  flush=True)
    finally:
        g.close()
    np.savez_compressed(out, fields=np.array(FIELDS), tracks=np.array(g.tracks), rows=json.dumps(rows, default=float),
                        step=ckpt["step"], **saved)


if __name__ == "__main__":
    main()
