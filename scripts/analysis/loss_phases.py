"""Where losses of control happen relative to the corner (bot speed profile + centreline curvature), and whether
downhill braking corners lose more. usage: diagnose.py <runs_root> <group>..."""
import sys, glob, numpy as np
sys.path.insert(0, "python"); sys.path.insert(0, "scripts/analysis")
import arm_table as at
from rlpilot.tracks import Track, C, load_split
root, groups = sys.argv[1], sys.argv[2:]
split = load_split(); TRAIN = set(split["train"]) | set(split["validation"])

def smooth(v, w):
    k = np.ones(w) / w; p = np.concatenate([v[-w:], v, v[:w]]); return np.convolve(p, k, "same")[w:-w]

def corners(name):
    t = Track.load(name); tb = t.table[:-1].astype(float); n = len(tb); ds = t.spacing
    v = smooth(tb[:, C["bot_speed"]], 9)
    mid = 0.5 * (tb[:, [C["left_x"], C["left_y"]]] + tb[:, [C["right_x"], C["right_y"]]])
    d = np.roll(mid, -1, 0) - mid; th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    kap = smooth(np.gradient(th) / ds, 21)  # 1/m
    z = 0.5 * (tb[:, C["left_z"]] + tb[:, C["right_z"]])
    # apexes: local minima of v with a drop of > 8 m/s from the preceding max
    vv = np.concatenate([v, v, v]); out = []
    for j in range(n, 2 * n):
        if vv[j] < vv[j - 1] and vv[j] <= vv[j + 1]:
            p = j
            while p - 1 > 0 and vv[p - 1] >= vv[p]: p -= 1
            if vv[p] - vv[j] > 8:
                ti = j  # turn-in: going back from the apex, where |kappa| falls below half its apex-region peak
                kp = np.abs(kap[np.arange(j - 30, j + 30) % n]).max()
                while ti > p and abs(kap[ti % n]) > 0.5 * kp: ti -= 1
                e = j  # exit end: forward until the bot is back within 5% of its next peak or 250 m
                while e + 1 < 3 * n and vv[e + 1] >= vv[e] and (e - j) * ds < 250: e += 1
                out.append(dict(p=p - n, ti=ti - n, a=j - n, e=e - n, v1=vv[p], v2=vv[j],
                                grad=(z[p % n] - z[j % n]) / max((j - p) * ds, 1), kap=kp))
    return t, v, out

def phase(t, v, cs, s):
    i = int(round(s / t.spacing)) % len(v); best = ("other", None)
    for c in cs:
        for off in (-len(v), 0, len(v)):
            p, ti, a, e = c["p"] + off, c["ti"] + off, c["a"] + off, c["e"] + off
            if p <= i < ti: return "braking (straight)", c
            if ti <= i < a:
                return ("turn-in", c) if v[i % len(v)] > 1.05 * c["v2"] else ("mid-corner", c)
            if a <= i <= e:
                return ("mid-corner", c) if v[i % len(v)] <= 1.05 * c["v2"] else ("exit", c)
    return best

cache = {}
for g in groups:
    counts = {k: {} for k in ("at loss", "1 s before")}; per_corner = {}; passes = {}
    for d in sorted(glob.glob(f"{root}/{g}__*__*")):
        drives = sorted(f for f in __import__("pathlib").Path(d, "eval").glob("*-drives.csv") if "laps2" not in f.name)
        if not drives or int(drives[-1].name.split("-")[0]) < 19e6: continue
        for r in at.load(drives[-1]):
            name = r["track"]
            if name not in cache: cache[name] = corners(name)
            t, v, cs = cache[name]
            passes[name] = passes.get(name, 0) + r["distance"] / t.length
            for s in r["incident_s"]:
                ph, c = phase(t, v, cs, s)
                counts["at loss"][ph] = counts["at loss"].get(ph, 0) + 1
                sb = s - v[int(round(s / t.spacing)) % len(v)] * 1.0
                ph2, c2 = phase(t, v, cs, sb)
                counts["1 s before"][ph2] = counts["1 s before"].get(ph2, 0) + 1
                cc = c or c2
                if cc is not None:
                    key = (name, cc["a"]); per_corner[key] = per_corner.get(key, 0) + 1
    print(f"\n== {g}")
    for k, cnt in counts.items():
        tot = sum(cnt.values())
        order = ["braking (straight)", "turn-in", "mid-corner", "exit", "other"]
        print(f"{k:11} n={tot}: " + ", ".join(f"{o} {cnt.get(o,0)} ({100*cnt.get(o,0)/tot:.0f}%)" for o in order))
        a = cnt.get("braking (straight)", 0) + cnt.get("turn-in", 0); b = cnt.get("mid-corner", 0) + cnt.get("exit", 0)
        print(f"{'':11} arriving (braking + turn-in) {100*a/tot:.0f}%  vs  in the corner (mid + exit) {100*b/tot:.0f}%  other {100*(tot-a-b)/tot:.0f}%")
    # downhill: per braking corner, incidents per pass, by approach gradient
    rows = []
    for name, (t, v, cs) in cache.items():
        if name not in passes: continue
        for c in cs:
            rows.append((c["grad"], c["v2"], per_corner.get((name, c["a"]), 0) / passes[name], c["v1"] - c["v2"]))
    R = np.array(rows); gr = R[:, 0]
    for lo, hi, lab in ((-1, -0.03, "< -3% (steep uphill)"), (-0.03, 0.03, "-3..+3%"), (0.03, 0.06, "+3..+6%"), (0.06, 1, "> +6% (steep downhill)")):
        m = (gr >= lo) & (gr < hi)
        if m.sum(): print(f"  gradient {lab:22} corners {m.sum():3}  incidents/pass x1000 {1000*R[m,2].mean():5.1f}  median {1000*np.median(R[m,2]):4.1f}  with any {100*(R[m,2]>0).mean():3.0f}%")
    q = np.percentile(gr, [33.3, 66.7])
    bins = [("uphill", gr < q[0]), ("flat", (gr >= q[0]) & (gr < q[1])), ("downhill", gr >= q[1])]
    print(f"braking corners n={len(R)}; approach gradient terciles at {100*q[0]:+.1f}% / {100*q[1]:+.1f}% (+ = downhill)")
    for lab, m in bins:
        print(f"  {lab:8} corners {m.sum():3}  incidents per pass x1000 {1000*R[m,2].mean():5.1f}  share of corners with any {100*(R[m,2]>0).mean():3.0f}%  mean apex {3.6*R[m,1].mean():.0f} km/h")
    # control for corner speed: within apex-speed terciles
    vq = np.percentile(R[:, 1], [33.3, 66.7]); vb = np.digitize(R[:, 1], vq)
    print("  within apex-speed terciles (slow / mid / fast), downhill tercile vs the rest, incidents per pass x1000:")
    for b, lab in enumerate(("slow", "mid", "fast")):
        m = vb == b; dn = m & (gr >= q[1]); rest = m & (gr < q[1])
        print(f"    {lab:5}: downhill {1000*R[dn,2].mean():5.1f} (n {dn.sum()})  rest {1000*R[rest,2].mean():5.1f} (n {rest.sum()})")

