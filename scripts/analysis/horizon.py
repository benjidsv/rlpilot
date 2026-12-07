# usage (from the repo root): python scripts/analysis/horizon.py  -- braking zones from the bot laps, horizon needed (training-notes-2 section 2)
import sys, numpy as np
sys.path.insert(0, "python")
from rlpilot.tracks import Track, C, load_split
split = load_split()
rows = []
def smooth(v, w=9):
    k = np.ones(w) / w; p = np.concatenate([v[-w:], v, v[:w]]); return np.convolve(p, k, "same")[w:-w]
for sp in ("train", "validation"):
    for name in split[sp]:
        t = Track.load(name); v = smooth(t.table[:-1, C["bot_speed"]].astype(float)); n = len(v); ds = t.spacing
        # braking zones: from a local max to the next local min, speed drop > 8 m/s
        d = np.diff(np.concatenate([v, v[:1]]))
        i = 0; zones = []
        # walk the lap twice to handle wrap
        vv = np.concatenate([v, v]); 
        peaks = [j for j in range(1, 2 * n - 1) if vv[j] >= vv[j - 1] and vv[j] > vv[j + 1]]
        for a in peaks:
            if a >= n: break
            b = a
            while b + 1 < 2 * n and vv[b + 1] <= vv[b]: b += 1
            drop = vv[a] - vv[b]
            if drop > 8:
                dist = (b - a) * ds
                seg = vv[a:b + 1]; acc = -seg[:-1] * np.diff(seg) / ds  # v dv/ds
                accw = np.convolve(acc, np.ones(10) / 10, "valid") if len(acc) >= 10 else acc
                zones.append((vv[a], vv[b], dist, (vv[a] ** 2 - vv[b] ** 2) / (2 * dist), accw.max()))
        rows.append((sp, name, v.max(), zones))
print("track | split | v_top km/h | biggest braking zone: v1 -> v2 km/h, dist m, mean decel, peak decel m/s2")
allz = []
for sp, name, vt, zones in sorted(rows, key=lambda r: -r[2]):
    z = max(zones, key=lambda z: z[2]) if zones else None
    allz += [(name, sp, vt) + zz for zz in zones]
    if z: print(f"{name:15} {sp[:5]} {vt*3.6:6.0f}   {z[0]*3.6:4.0f} -> {z[1]*3.6:4.0f}  {z[2]:5.0f} m  mean {z[3]:5.1f}  peak {z[4]:5.1f}")
a = np.array([z[6] for z in allz if z[3] - z[4] > 20]); pk = np.array([z[7] for z in allz if z[3] - z[4] > 20])
print(f"\nzones with >72 km/h drop: n={len(a)}, mean decel median {np.median(a):.1f}, p10 {np.percentile(a,10):.1f}, p90 {np.percentile(a,90):.1f}; peak decel median {np.median(pk):.1f}, p90 {np.percentile(pk,90):.1f}")
dist = sorted(allz, key=lambda z: -z[5])[:8]
print("\nlongest braking zones (all splits): track, v1->v2 km/h, dist, + 1.5 s at v1 = needed horizon")
for z in dist: print(f"  {z[0]:15} {z[1][:5]} {z[3]*3.6:4.0f}->{z[4]*3.6:4.0f}  {z[5]:4.0f} m  +{1.5*z[3]:4.0f} m = {z[5]+1.5*z[3]:4.0f} m")
need = np.array([z[5] + 1.5 * z[3] for z in allz if z[3] - z[4] > 20]); pure = []
for z in allz:
    if z[3] - z[4] > 20:
        for a_ in (10.0, 12.0):
            pass
print(f"\nzones (>72 km/h drop, n={len(need)}) whose bot braking distance + 1.5 s exceeds 300 m: {np.sum(need>300)}, 350: {np.sum(need>350)}, 400: {np.sum(need>400)}, 450: {np.sum(need>450)}")
for a_ in (10, 12, 15):
    f = lambda v1, v2: (v1**2 - v2**2) / (2 * a_) + 1.5 * v1
    w = max(allz, key=lambda z: f(z[3], z[4]))
    print(f"formula, a={a_}: worst {w[0]} {w[3]*3.6:.0f}->{w[4]*3.6:.0f} km/h: {(w[3]**2-w[4]**2)/(2*a_):.0f} m braking + {1.5*w[3]:.0f} = {f(w[3],w[4]):.0f} m; zones over 300 m: {sum(f(z[3],z[4])>300 for z in allz if z[3]-z[4]>20)}")
