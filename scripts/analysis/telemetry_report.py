"""What happens before each loss of control, from loss_telemetry.py's traces: where the slide starts (the last stretch of
a tyre past its peak-grip slip before the loss), the corner phase there (the bot's speed profile + curvature), the
speed against the bot's at the same point, and the pedal.
usage: python scripts/analysis/telemetry_report.py <npz>..."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from rlpilot.tracks import C, Track  # noqa: E402

INCIDENT_GAP = 100.0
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


def main():
    cache, recs, sat_clean = {}, [], []
    for path in sys.argv[1:]:
        z = np.load(path, allow_pickle=False)
        fields = list(z["fields"]); ix = {k: i for i, k in enumerate(fields)}; tracks = list(z["tracks"])
        for key in [k for k in z.files if k.startswith("trace_")]:
            tr = z[key]  # [T, n, f]
            T, n, _ = tr.shape
            ratio = np.max(np.abs(tr[:, :, [ix[f"wheel_slip{i}"] for i in range(4)]]) /
                           np.maximum(np.abs(tr[:, :, [ix[f"wheel_slip_opt{i}"] for i in range(4)]]), 1e-3), axis=2)
            for e in range(n):
                name = tracks[e]
                if name not in cache: cache[name] = corners(name)
                t, v, cs = cache[name]
                lost = tr[:, e, ix["lost"]] > 0.5; raced = tr[:, e, ix["raced"]]
                moving = np.concatenate([[True], np.diff(tr[:, e, ix["time"]]) > 0])  # inactive envs freeze
                sat_clean.append(ratio[moving & ~lost, e])
                last = -np.inf
                for k in np.flatnonzero(lost[1:] & ~lost[:-1] & moving[1:]) + 1:
                    if raced[k] - last < INCIDENT_GAP: continue
                    last = raced[k]
                    j = k  # slide start: back from the loss while past peak (allow 2-step gaps), at most 3 s
                    while j - 1 >= max(k - 72, 0) and (ratio[j - 1, e] > 1.0 or ratio[max(j - 2, 0), e] > 1.0 or ratio[max(j - 3, 0), e] > 1.0):
                        j -= 1
                    slid = j < k or ratio[k, e] > 1.0
                    at = j if slid else max(k - 12, 0)  # no slide: look 0.5 s before the loss
                    s = float(tr[at, e, ix["dist_from_start"]]); vi = int(round(s / t.spacing)) % len(v)
                    ph, _ = phase(t, v, cs, s)
                    dmg = tr[k, e, ix["damage"]] - tr[max(k - 1, 0), e, ix["damage"]]
                    cause = "contact" if dmg > 0 else ("backwards" if np.cos(tr[k, e, ix["angle"]]) < 0 else "far off")
                    recs.append(dict(track=name, slid=slid, lead=(k - j) * 0.042, phase=ph,
                                     ratio_v=float(tr[at, e, ix["speed_x"]] / max(v[vi], 1.0)),
                                     pedal=float(tr[at, e, ix["pedal"]]), cause=cause,
                                     ratio_v_k=float(tr[k, e, ix["speed_x"]] / max(v[int(round(tr[k, e, ix["dist_from_start"]] / t.spacing)) % len(v)], 1.0))))
    sat = np.concatenate(sat_clean)
    print(f"slip/peak on clean driving: p50 {np.percentile(sat,50):.2f} p90 {np.percentile(sat,90):.2f} p99 {np.percentile(sat,99):.2f}; share > 1: {100*(sat>1).mean():.1f}%")
    R = recs; N = len(R)
    print(f"incidents: {N}; causes: " + ", ".join(f"{c} {sum(r['cause']==c for r in R)}" for c in ("contact", "backwards", "far off")))
    sl = [r for r in R if r["slid"]]
    print(f"slid before the loss: {len(sl)} ({100*len(sl)/N:.0f}%), slide lead median {np.median([r['lead'] for r in sl]):.2f} s (p90 {np.percentile([r['lead'] for r in sl],90):.2f})")
    order = ["braking (straight)", "turn-in", "mid-corner", "exit", "other"]
    def pedal_kind(p): return "braking" if p < -0.1 else ("throttle" if p > 0.1 else "coast")
    for lab, sub in (("slide start", sl), ("no slide (0.5 s before the loss)", [r for r in R if not r["slid"]])):
        if not sub: continue
        print(f"\n{lab}: n={len(sub)}")
        print(f"{'phase':20} {'n':>5} {'share':>6} {'speed/bot med':>14} {'>bot+5%':>8}   pedal: braking / coast / throttle")
        for o in order:
            g = [r for r in sub if r["phase"] == o]
            if not g: continue
            rv = np.array([r["ratio_v"] for r in g]); pk = [pedal_kind(r["pedal"]) for r in g]
            print(f"{o:20} {len(g):5} {100*len(g)/len(sub):5.0f}% {np.median(rv):14.2f} {100*(rv>1.05).mean():7.0f}%   "
                  f"{pk.count('braking'):4} / {pk.count('coast'):4} / {pk.count('throttle'):4}")
    rv = np.array([r["ratio_v"] for r in sl]); pk = np.array([pedal_kind(r["pedal"]) for r in sl])
    arrive = np.isin([r["phase"] for r in sl], ["braking (straight)", "turn-in"]) | (pk == "braking")
    print(f"\nslides that start under braking or before the apex: {100*arrive.mean():.0f}%; "
          f"slides that start at more than the bot's speed +5%: {100*(rv>1.05).mean():.0f}%; under throttle: {100*(pk=='throttle').mean():.0f}%")

def entry_speeds():
    """Per braking corner, the car's speed where the turn-in starts, on passes that lost control between the braking
    point and the exit vs passes that didn't, within the same corner (all traces pooled)."""
    cache, passes = {}, []
    for path in sys.argv[1:]:
        z = np.load(path, allow_pickle=False)
        ix = {k: i for i, k in enumerate(z["fields"])}; tracks = list(z["tracks"])
        for key in [k for k in z.files if k.startswith("trace_")]:
            tr = z[key]
            for e in range(tr.shape[1]):
                name = tracks[e]
                if name not in cache: cache[name] = corners(name)
                t, v, cs = cache[name]; L = len(v) * t.spacing
                moving = np.concatenate([[True], np.diff(tr[:, e, ix["time"]]) > 0])
                s = tr[:, e, ix["dist_from_start"]]; lost = tr[:, e, ix["lost"]] > 0.5
                onset = np.flatnonzero(lost[1:] & ~lost[:-1] & moving[1:]) + 1
                for c in cs:
                    sp, sti, se = (c["p"] % len(v)) * t.spacing, (c["ti"] % len(v)) * t.spacing, (c["e"] % len(v)) * t.spacing
                    d_ti = (s - sti + L / 2) % L - L / 2  # signed distance to the turn-in point
                    cross = np.flatnonzero((d_ti[:-1] < 0) & (d_ti[1:] >= 0) & moving[1:] & ~lost[:-1]) + 1
                    span = ((se - sp) % L) + 30
                    for k in cross:
                        # an incident on this pass: an onset within the corner (from the braking point to the exit)
                        hit = any(0 < o - k + 60 < 60 + 8 / 0.042 and ((s[o] - sp) % L) < span for o in onset)
                        passes.append((name, c["a"], float(tr[k, e, ix["speed_x"]]), float(v[c["ti"] % len(v)]), hit,
                                       float(tr[k, e, ix["pedal"]])))
    import collections
    by = collections.defaultdict(list)
    for p in passes: by[(p[0], p[1])].append(p)
    zs, rel_hit, rel_clean, n_c = [], [], [], 0
    for key, ps in by.items():
        clean = np.array([p[2] for p in ps if not p[4]]); hits = [p for p in ps if p[4]]
        if not hits or len(clean) < 3: continue
        n_c += 1; mu, sd = clean.mean(), max(clean.std(), 0.5)
        for p in hits: zs.append((p[2] - mu) / sd); rel_hit.append(p[2] / mu - 1)
        rel_clean += list(clean / mu - 1)
    zs = np.array(zs); rh = np.array(rel_hit)
    print(f"\nentry speed at turn-in, passes that lost control vs clean passes of the same corner ({n_c} corners, {len(zs)} lost passes, {sum(len(ps) for ps in by.values())} passes in all):")
    print(f"  lost passes vs the corner's clean mean: median {100*np.median(rh):+.1f}%, mean {100*rh.mean():+.1f}%; z median {np.median(zs):+.2f}")
    for th in (0.02, 0.05, 0.10):
        print(f"  faster than clean by > {100*th:.0f}%: lost passes {100*(rh>th).mean():3.0f}%   clean passes {100*(np.array(rel_clean)>th).mean():3.0f}%")
    print(f"  slower than clean by > 2%: lost passes {100*(rh<-0.02).mean():3.0f}%   clean passes {100*(np.array(rel_clean)<-0.02).mean():3.0f}%")


if __name__ == "__main__":
    main()
    entry_speeds()
