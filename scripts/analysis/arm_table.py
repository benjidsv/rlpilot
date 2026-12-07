"""Per-run final metrics from eval CSVs, and arm means + permutation tests vs a control.
usage: python scripts/analysis/arm_table.py <runs_root> <group> [<group> ...] [--control <group>]
group = run-name prefix before __seed__ (e.g. tr20m-e4-mistake03). Prints markdown."""
import sys, glob, csv, itertools, re
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from rlpilot import evaluate
from rlpilot.tracks import load_split

split = load_split(); split_of = {t: s for s in ("validation", "train") for t in split[s]}

def load(p):
    rows = []
    for r in csv.DictReader(open(p)):
        d = {}
        for k, v in r.items():
            if k == "incident_s": d[k] = [float(x) for x in v.split()] if v else []
            elif k in ("track", "end"): d[k] = v
            elif k == "lost": d[k] = v in ("True", "1", "true")
            else:
                try: d[k] = float(v)
                except ValueError: d[k] = float("nan") if v in ("", "nan", "inf") else v
        d["incidents"] = int(d.get("incidents", 0)); d["drive"] = int(d.get("drive", 0))
        rows.append(d)
    return rows

def run_metrics(run):
    ev = Path(run) / "eval"
    drives = sorted(f for f in ev.glob("*-drives.csv") if "laps2" not in f.name)
    if not drives: return None
    last = drives[-1]; step = int(last.name.split("-")[0])
    m = evaluate.summarize_drives(load(last), split_of)
    out = {"step": step}
    for sp, s in (("train", "tr"), ("validation", "va")):
        for k in ("gap", "losses_100km", "clean_rate", "spots"):
            out[f"{k}_{s}"] = m.get(f"{sp}/drives/{k}", np.nan)
    suite = ev / f"{step:010d}.csv"
    if suite.exists():
        rows = list(csv.DictReader(open(suite)))
        for sp, s in (("train", "tr"), ("validation", "va")):
            b = [r["outcome"] != "failed" for r in rows if r["split"] == sp and r["tier"] == "crashed"
                 and r.get("yaw") not in (None, "") and abs(float(r["yaw"])) >= evaluate.BACKWARDS_YAW]
            out[f"back_{s}"] = float(np.mean(b)) if b else np.nan
    return out

def runs_of(root, group):
    res = {}
    for d in sorted(glob.glob(f"{root}/{group}__*__*")):
        seed = int(re.match(r".*__(\d+)__\d+$", d).group(1))
        m = run_metrics(d)
        if m: res[seed] = m
    top = max((m["step"] for m in res.values()), default=0)
    return {k: m for k, m in res.items() if m["step"] >= 0.99 * top}  # finished runs only

def perm_p(a, b, sign):  # one-sided: mean(a) - mean(b) in direction sign
    a, b = np.asarray(a), np.asarray(b); obs = sign * (a.mean() - b.mean()); pool = np.concatenate([a, b]); n = len(a)
    cnt = tot = 0
    for idx in itertools.combinations(range(len(pool)), n):
        m = np.zeros(len(pool), bool); m[list(idx)] = True
        tot += 1; cnt += sign * (pool[m].mean() - pool[~m].mean()) >= obs - 1e-12
    return cnt / tot

if __name__ == "__main__":
    args = sys.argv[1:]; control = None
    if "--control" in args:
        i = args.index("--control"); control = args[i + 1]; del args[i:i + 2]
    root, groups = args[0], args[1:]
    allg = groups + ([control] if control and control not in groups else [])
    data = {g: runs_of(root, g) for g in allg}
    print("| run | seed | gap tr / va | losses/100km tr / va | clean tr / va | spots tr | back tr | at |")
    print("|---|---|---|---|---|---|---|---|")
    for g in allg:
        for s, m in sorted(data[g].items()):
            print(f"| {g} | {s} | {m['gap_tr']:+.1f} / {m['gap_va']:+.1f} | {m['losses_100km_tr']:.1f} / {m['losses_100km_va']:.1f} | "
                  f"{m['clean_rate_tr']:.2f} / {m['clean_rate_va']:.2f} | {m['spots_tr']:.0f} | {m.get('back_tr', np.nan):.2f} | {m['step']/1e6:.0f}M |")
    print()
    print("| arm | n | gap tr (mean / median) | losses tr (mean) | clean tr (mean) | losses va | p losses lower | p gap higher |")
    print("|---|---|---|---|---|---|---|---|")
    for g in allg:
        ms = list(data[g].values())
        if not ms: continue
        f = lambda k: np.array([m[k] for m in ms])
        p1 = p2 = ""
        if control and g != control and data[control]:
            c = list(data[control].values()); fc = lambda k: np.array([m[k] for m in c])
            p1 = f"{perm_p(f('losses_100km_tr'), fc('losses_100km_tr'), -1):.3f}"
            p2 = f"{perm_p(f('gap_tr'), fc('gap_tr'), +1):.3f}"
        print(f"| {g} | {len(ms)} | {f('gap_tr').mean():+.1f} / {np.median(f('gap_tr')):+.1f} | {f('losses_100km_tr').mean():.1f} | "
              f"{f('clean_rate_tr').mean():.2f} | {f('losses_100km_va').mean():.1f} | {p1} | {p2} |")
