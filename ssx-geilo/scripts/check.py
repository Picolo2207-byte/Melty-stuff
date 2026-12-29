"""Independent checks on the finished files (re-reads the exports and .blend, not the generator's memory)."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent


def check(key):
    d = ROOT / "export_tricky" / key; bad = []
    J = json.loads((d / "Patches.json").read_text())["Patches"]
    P = np.array([p["Points"] for p in J]).reshape(-1, 4, 4, 3)
    names = [p["PatchName"] for p in J]
    if len(set(names)) != len(names): bad.append("duplicate patch names")
    if not np.isfinite(P).all(): bad.append("non-finite points")
    T = P[[n.startswith("Terrain") for n in names]]
    idx = {tuple(np.round(p[0, 0, :2]).astype(int)): i for i, p in enumerate(T)}
    step = T[0][3, 0, 0] - T[0][0, 0, 0]
    gap = kink = 0.0; joins = 0
    for i, p in enumerate(T):                    # neighbours must share an edge curve and its tangents
        x, y = np.round(p[0, 0, :2]).astype(int)
        for off, a, b, ta, tb in (((step, 0), p[3], 0, p[3] - p[2], "r"), ((0, step), p[:, 3], 0, p[:, 3] - p[:, 2], "c")):
            j = idx.get((int(round(x + off[0])), int(round(y + off[1]))))
            if j is None: continue
            q = T[j] if tb == "r" else T[j].transpose(1, 0, 2)
            gap = max(gap, np.abs(a - q[0]).max()); kink = max(kink, np.abs(ta - (q[1] - q[0])).max()); joins += 1
    if gap > .05 or kink > .1: bad.append(f"seams: gap {gap:.2f}, kink {kink:.2f}")
    up = np.cross(P[:, 3, 0] - P[:, 0, 0], P[:, 0, 3] - P[:, 0, 0])[:, 2]
    if (up[[not ("back" in n) for n in names]] <= 0).any(): bad.append(f"{int((up <= 0).sum())} patches face down")
    for p in J:
        if not (d / "Textures" / p["TexturePath"]).exists(): bad.append("missing " + p["TexturePath"]); break

    rails = json.loads((d / "Splines.json").read_text())["Splines"]
    aip = json.loads((d / "AIP.json").read_text())
    line = np.cumsum([aip["RaceLines"][0]["PathPos"], *aip["RaceLines"][0]["PathPoints"]], axis=0)
    climb = np.diff(line[:, 2]).max() / 100
    if climb > .05: bad.append(f"race line climbs {climb:.2f} m")
    cen = T.mean((1, 2))
    if cKDTree(cen[:, :2]).query(line[:, :2])[0].max() > step: bad.append("race line leaves the patches")

    R = json.loads((ROOT / "reports" / f"{key}.json").read_text())
    main = R["routes"]["main"]
    if any(r["stuck"] or r["slowest_kmh"] < 14 for r in R["routes"].values()): bad.append("rider stalls")
    steep = {n: v for n, v in R["steepest_climb_pct"].items() if v > 6}
    if steep: bad.append(f"runs go uphill {steep}")
    if sum(j["from_kicker"] for j in main["jumps"]) < R["kickers"] - (len(R["routes"]) - 1): bad.append("a kicker gives no air")
    if max(j["impact"] for j in main["jumps"]) > 14: bad.append("harsh landing")

    import bpy
    bpy.ops.wm.open_mainfile(filepath=str(ROOT / "maps" / f"{key}.blend"))
    O = bpy.data.objects
    miss = [i.name for i in bpy.data.images if i.source == "FILE" and not i.packed_file]
    if miss: bad.append(f"unpacked textures {miss}")
    if len(O["Course_Surface"].data.polygons) != 16 * len(T): bad.append("blend surface differs from export")
    runs = [np.array([p.co[:2] for p in o.data.splines[0].points]) for o in O if o.name.startswith("RaceLine_")]
    runs3 = [np.array([p.co[:3] for p in o.data.splines[0].points]) for o in O if o.name.startswith("RaceLine_")]
    solid = np.array([o.matrix_world.translation[:2] for o in O if o.name.split(".")[0] in ("Birch", "Spruce", "SnowLance") or o.name.startswith("Cabin_")])
    lift = np.concatenate([np.array([v.co[:2] for v in o.data.vertices if True]) for o in O if o.name.startswith("Lift_")] or [np.full((1, 2), 1e6)])
    low = 99.0
    for o in O:
        if o.name.startswith(("Carrier_", "Cable_")):
            pts = np.array([o.matrix_world.translation[:]]) if o.type == "MESH" else np.concatenate([np.array([p.co[:3] for p in q.points]) for q in o.data.splines])
            drop = -min(v.co.z for v in o.data.vertices) if o.type == "MESH" else 0
            for run in runs3:
                dist, i = cKDTree(run[:, :2]).query(pts[:, :2])
                if (dist < 20).any(): low = min(low, (pts[:, 2] - drop - run[i, 2])[dist < 20].min() + 1)
    if low < 5: bad.append(f"lift hangs {low:.1f} m above a run")
    clear_t = min(cKDTree(solid).query(r)[0].min() for r in runs); clear_l = min(cKDTree(lift).query(r)[0].min() for r in runs)
    if min(clear_t, clear_l) < 20: bad.append(f"obstacle on a run: trees {clear_t:.0f} m, lifts {clear_l:.0f} m")
    print(f"{'FAIL' if bad else 'PASS'} {key}: {len(J)} patches, {joins} joins (gap {gap/100:.4f} m), {len(rails)} rails, "
          f"nearest tree/cabin {clear_t:.0f} m, lift {clear_l:.0f} m, headroom {low:.0f} m, {main['time_s']} s ride, {len(main['jumps'])} jumps {bad or ''}")
    return not bad


if __name__ == "__main__":
    sys.exit(not all([check(k) for k in sys.argv[1:]]))
