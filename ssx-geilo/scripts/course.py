"""Turns real terrain + pistes into an SSX-style course. Pure numpy, no Blender needed.

Units: game metres (real metres * the area's xy / z scale), Z up, X east, Y north.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.optimize import isotonic_regression
from scipy.spatial import cKDTree

from areas import AREAS, CELL

SRC = Path(__file__).resolve().parent.parent / "source"
PATCH = 16.0          # game metres per terrain patch side
MAIN_HALF, ALT_HALF = 30.0, 21.0   # groomed half-width, game metres
SHOULDER = 22.0       # blend from groomed to natural terrain
G = 9.81


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


@dataclass
class Line:
    """A run, sampled every 2 m from top to bottom."""
    name: str
    p: np.ndarray            # (n, 2)
    half: float
    z: np.ndarray = None     # groomed centre-line height
    s: np.ndarray = None
    t: np.ndarray = None     # unit tangent
    n: np.ndarray = None     # unit normal, pointing to the rider's right

    def frame(self):
        d = np.gradient(self.p, axis=0)
        self.t = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.n = np.c_[self.t[:, 1], -self.t[:, 0]]
        self.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.p, axis=0), axis=1))]
        return self

    def at(self, s, lat=0.0):
        """xy at distance s along the run, `lat` metres to the rider's right."""
        f = lambda a: np.stack([np.interp(s, self.s, a[:, k]) for k in (0, 1)], -1)
        n = f(self.n)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        return f(self.p) + n * np.asarray(lat)[..., None]


@dataclass
class Course:
    key: str
    cfg: dict
    x: np.ndarray = None
    y: np.ndarray = None
    Z: np.ndarray = None
    main: Line = None
    alts: list = field(default_factory=list)
    pistes: list = field(default_factory=list)    # every mapped piste, for scenery
    lifts: list = field(default_factory=list)
    groom: np.ndarray = None
    patches: list = field(default_factory=list)
    kickers: list = field(default_factory=list)
    rails: list = field(default_factory=list)
    report: dict = field(default_factory=dict)

    @property
    def lines(self):
        return [self.main, *self.alts]

    def height(self, xy):
        xy = np.asarray(xy, float)
        return self.spl.ev(xy[..., 1], xy[..., 0])


def resample(p, step):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    keep = np.r_[True, np.diff(s) > 1e-6]
    q = np.linspace(0, s[-1], max(int(s[-1] / step) + 1, 2))
    return np.stack([np.interp(q, s[keep], p[keep, k]) for k in (0, 1)], 1)


def load(key):
    cfg = AREAS[key]
    c = Course(key, cfg)
    d = np.load(SRC / f"{key}_dem.npz")
    z = d["z"] / 100.0
    x0, y0 = d["origin"]
    c.x = np.arange(z.shape[1]) * CELL * cfg["xy"]
    c.y = np.arange(z.shape[0]) * CELL * cfg["xy"]
    c.z0 = float(z.min())
    c.origin = (float(x0), float(y0))
    c.Z = gaussian_filter((z - c.z0) * cfg["z"], 1.0)

    T = Transformer.from_crs(4326, 25833, always_xy=True)
    ways = {}
    for e in json.loads((SRC / "geilo_osm.json").read_text())["elements"]:
        lon, lat = [g["lon"] for g in e["geometry"]], [g["lat"] for g in e["geometry"]]
        X, Y = T.transform(lon, lat)
        ways[e["id"]] = (np.c_[np.array(X) - x0, np.array(Y) - y0] * cfg["xy"], e["tags"])

    def line(name, ids, half):
        p = np.concatenate([ways[i][0] for i in ids])
        p = resample(p, 2.0)
        ends = p[[0, -1]].copy()
        p = gaussian_filter1d(p, 12, axis=0, mode="nearest")   # GPS corners -> carvable bends
        p[0], p[-1] = ends
        return Line(name, resample(p, 2.0), half).frame()

    c.main = line("main", cfg["main"], MAIN_HALF)
    c.alts = [line(n, ids, ALT_HALF) for n, ids in cfg["alts"].items()]
    lim = np.array([c.x[-1], c.y[-1]])
    for p, tags in ways.values():
        if not ((p > 0) & (p < lim)).all():
            continue
        if tags.get("piste:type") in ("downhill", "snow_park"):
            c.pistes.append(resample(p, 4.0))
        elif "aerialway" in tags:
            c.lifts.append((tags["aerialway"], tags.get("name", ""), resample(p, 4.0)))
    return c


def groom(c):
    """Cut the runs into the terrain: flat across, always downhill along."""
    gx, gy = np.meshgrid(c.x, c.y)
    nodes = np.c_[gx.ravel(), gy.ravel()]
    natural = c.Z.copy()
    step = c.x[1]
    mask = np.zeros(nodes.shape[0])

    # other pistes: only smoothed, they are scenery
    if c.pistes:
        dist = cKDTree(np.concatenate(c.pistes)).query(nodes, distance_upper_bound=60)[0]
        m = (1 - smoothstep(12, 34, np.minimum(dist, 60))).reshape(natural.shape)
        natural = natural * (1 - m) + gaussian_filter(natural, 2.5) * m
        c.groom_scenery = m
    sample = lambda A, ln: map_coordinates(A, [ln.p[:, 1] / step, ln.p[:, 0] / step], order=1)

    def downhill(h, weight, ln):
        """Closest profile that always drops at least 9 %, bending least where weight is high."""
        tilt = 0.09 * ln.s
        fit = isotonic_regression(gaussian_filter1d(h, 14, mode="nearest") + tilt, weights=weight, increasing=False).x
        return gaussian_filter1d(fit - tilt, 8, mode="nearest")

    # the groomed width of a finished run is locked, its shoulder can still be reshaped by a run branching off
    core = lambda ln, d: 1 - smoothstep(ln.half * .75, ln.half + 8, d)
    lock = np.zeros_like(mask)
    Z = natural.ravel().copy()
    for k, ln in enumerate(c.lines):            # main run first; later runs join the ground it shaped
        fixed = np.zeros(len(ln.p))
        for q in c.lines[:k]:
            fixed = np.maximum(fixed, core(q, cKDTree(q.p).query(ln.p)[0]))
        ln.z = downhill(sample(Z.reshape(natural.shape), ln), 1 + 3000 * fixed, ln)
        dist, idx = cKDTree(ln.p).query(nodes, distance_upper_bound=ln.half + SHOULDER)
        ok = np.nonzero(np.isfinite(dist))[0]
        w = 1 - smoothstep(ln.half, ln.half + SHOULDER, dist[ok])
        Z[ok] += (ln.z[idx[ok]] - Z[ok]) * w * (1 - lock[ok])
        mask[ok] = np.maximum(mask[ok], w)
        lock[ok] = np.maximum(lock[ok], core(ln, dist[ok]))
    Z, m = Z.reshape(natural.shape), mask.reshape(natural.shape)
    for ln in c.lines:
        c.report.setdefault("earthworks_m", {})[ln.name] = round(float(np.abs(ln.z - sample(natural, ln)).max()), 1)
    soft = gaussian_filter(Z, 2.0)
    c.Z = Z * (1 - m) + soft * m
    c.groom = m
    c.spl = RectBivariateSpline(c.y, c.x, c.Z, kx=3, ky=3, s=0)


# ---------------------------------------------------------------- Bezier patches

def bezier_from_grid(P, Pu, Pv, Puv):
    """Hermite data on an (nu+1, nv+1) node grid -> (nu*nv, 4, 4, 3) Bezier control points.

    Derivatives are per patch (parameter 0..1). Row index follows u, column follows v.
    """
    def side(A, dA, axis):
        lo = [slice(None)] * A.ndim; hi = lo.copy()
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        lo, hi = tuple(lo), tuple(hi)
        return A[lo], A[lo] + dA[lo] / 3, A[hi] - dA[hi] / 3, A[hi]
    rows = side(P, Pu, 0)
    drow = side(Pv, Puv, 0)
    out = [np.stack(side(r, d, 1), 2) for r, d in zip(rows, drow)]
    return np.stack(out, 2).reshape(-1, 4, 4, 3)


def surface_patches(f, nu, nv):
    """Fit C1 patches to f(u, v) -> xyz with u in [0, nu], v in [0, nv]."""
    e = 1e-3
    u, v = np.meshgrid(np.arange(nu + 1.0), np.arange(nv + 1.0), indexing="ij")
    lo = lambda a: np.clip(a - e, 0, None)
    uh, ul, vh, vl = np.minimum(u + e, nu), lo(u), np.minimum(v + e, nv), lo(v)
    du, dv = (uh - ul)[..., None], (vh - vl)[..., None]
    return bezier_from_grid(f(u, v), (f(uh, v) - f(ul, v)) / du, (f(u, vh) - f(u, vl)) / dv,
                            (f(uh, vh) - f(uh, vl) - f(ul, vh) + f(ul, vl)) / (du * dv))


def add(c, ctrl, name, tex, surf, uv):
    for i, (k, w) in enumerate(zip(ctrl, uv)):
        c.patches.append(dict(name=f"{name}_{i}", ctrl=k, tex=tex if isinstance(tex, str) else tex[i],
                              surf=surf if np.isscalar(surf) else int(surf[i]), uv=w))


def grid_uv(nu, nv, su, sv):
    """Corner order (0,0) (1,0) (0,1) (1,1) in (row, column), as SSX Tricky stores them."""
    i, j = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    c = [np.stack([(j + b) * sv, (i + a) * su], -1) for a, b in ((0, 0), (1, 0), (0, 1), (1, 1))]
    return np.stack(c, 2).reshape(-1, 4, 2)


def terrain_patches(c):
    nx, ny = int(c.x[-1] // PATCH), int(c.y[-1] // PATCH)
    cx, cy = np.meshgrid((np.arange(nx) + .5) * PATCH, (np.arange(ny) + .5) * PATCH, indexing="ij")
    cen = np.stack([cx, cy], -1)
    inside = np.zeros((nx, ny), bool); near = np.full((nx, ny), np.inf)
    owner = np.zeros((nx, ny), int); idx = owner.copy()
    for k, ln in enumerate(c.lines):
        d, i = cKDTree(ln.p).query(cen)
        rel = d - ln.half
        inside |= rel < SHOULDER + PATCH
        better = rel < near
        near[better], owner[better], idx[better] = rel[better], k, i[better]
    c.cells, c.cell_near = inside, near

    X, Y = np.meshgrid(np.arange(nx + 1) * PATCH, np.arange(ny + 1) * PATCH, indexing="ij")
    ev = lambda dx, dy: c.spl.ev(Y, X, dx=dy, dy=dx)
    o, z = np.zeros_like(X), PATCH
    C = bezier_from_grid(np.stack([X, Y, ev(0, 0)], -1), np.stack([o + z, o, ev(1, 0) * z], -1),
                         np.stack([o, o + z, ev(0, 1) * z], -1), np.stack([o, o, ev(1, 1) * z * z], -1))
    C = C.reshape(nx, ny, 4, 4, 3)
    gi, gj = np.nonzero(inside)
    ctrl = C[gi, gj]

    # texture follows the run's direction on groomed snow
    corners = np.stack([np.stack([(gi + a) * PATCH, (gj + b) * PATCH], -1)
                        for a, b in ((0, 0), (1, 0), (0, 1), (1, 1))], 1)
    uv = corners / PATCH
    tex, surf = [], []
    for n, (i, j) in enumerate(zip(gi, gj)):
        r = near[i, j]
        if r < 1:
            ln = c.lines[owner[i, j]]; q = idx[i, j]
            d = corners[n] - ln.p[q]
            uv[n] = np.c_[d @ ln.n[q], d @ ln.t[q] + ln.s[q]] / 8.0
            tex.append("snow_groomed"); surf.append(1)
        elif r < SHOULDER * .75:
            tex.append("snow_soft"); surf.append(2)
        elif r < SHOULDER + PATCH * .35:
            tex.append("snow_powder"); surf.append(3)
        else:
            tex.append("snow_powder"); surf.append(0)       # out of bounds -> reset
    uv -= np.floor(uv.min(1, keepdims=True))
    add(c, ctrl, "Terrain", tex, surf, uv)
    c.n_terrain = len(ctrl)

    # how far the 16 m patches stray from the detailed surface, on the groomed runs
    err = []
    for ln in c.lines:
        for lat in (-.6, 0, .6):
            q = ln.at(ln.s, lat * ln.half)
            err.append(patch_height(c, q) - c.height(q))
    c.report["patch_fit_rms_m"] = round(float(np.sqrt(np.nanmean(np.concatenate(err) ** 2))), 3)


def patch_height(c, xy):
    """Height of the exported terrain patches (kickers not included)."""
    xy = np.atleast_2d(xy)
    ij = np.floor(xy / PATCH).astype(int)
    if not hasattr(c, "_lookup"):
        c._lookup = {(int(g[0]), int(g[1])): n for n, g in enumerate(np.argwhere(c.cells))}
        c._ctrl = np.array([p["ctrl"][..., 2] for p in c.patches[:c.n_terrain]])
    n = np.array([c._lookup.get((int(a), int(b)), -1) for a, b in ij])
    f = xy / PATCH - ij
    B = lambda t: np.stack([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3], -1)
    z = np.einsum("nr,nc,nrc->n", B(f[:, 0]), B(f[:, 1]), c._ctrl[n])
    return np.where(n >= 0, z, np.nan)


# ---------------------------------------------------------------- features

def straightness(ln, a, b):
    i, j = np.searchsorted(ln.s, [a, b])
    j = min(j, len(ln.s) - 1)
    return float(ln.t[i] @ ln.t[j])


def place_kickers(c):
    """Kickers go where the ground falls away most after the lip, so landings are downhill."""
    ln, n = c.main, c.cfg["kickers"]
    L = ln.s[-1]
    pipe = c.cfg["pipe"]
    cand = []
    for s in np.arange(130, L - 230, 6):
        if pipe and pipe[0] == "main" and pipe[1] * L - 90 < s < pipe[2] * L + 20:
            continue
        z = lambda q: np.interp(q, ln.s, ln.z)
        landing = (z(s + 25) - z(s + 95)) / 70
        bend = 1 - straightness(ln, s - 45, s + 90)
        cand.append((landing - 1.5 * bend, s))
    gap = 0.72 * L / (n + 1)
    chosen = []
    for score, s in sorted(cand, reverse=True):
        if len(chosen) < n and all(abs(s - q) > gap for q in chosen):
            chosen.append(s)
    chosen.sort()
    for i, s in enumerate(chosen):
        big = i % 3 == 1
        c.kickers.append(dict(s=float(s), run=22.0 if big else 16.0, h=4.6 if big else 3.0,
                              w=16.0 if big else 11.0, lat=0.0 if big else (-7.0, 7.0)[i % 2], line=ln))
    for alt in c.alts:                       # one hit on each alternate route
        s = alt.s[-1] * (0.62 if pipe and pipe[0] == alt.name else 0.45)
        c.kickers.append(dict(s=float(s), run=15.0, h=2.6, w=10.0, lat=0.0, line=alt))

    for k, kd in enumerate(c.kickers):
        ln, run, w = kd["line"], kd["run"], kd["w"]

        def top(u, v, k=kd, ln=ln, run=run, w=w):          # u along 0..3, v across 0..2
            f = u / 3
            xy = ln.at(k["s"] - run + f * run, k["lat"] + (1 - v) * w / 2)
            return np.concatenate([xy, (c.height(xy) + 0.05 + k["h"] * f ** 1.8)[..., None]], -1)

        def side(sgn):
            def g(u, v):                                    # skirts down to the snow
                f = u / 3; h = kd["h"] * f ** 1.8
                out = v if sgn > 0 else 1 - v
                xy = ln.at(kd["s"] - run + f * run, kd["lat"] + sgn * (-1) * (w / 2 + out * (.4 + h * .55)))
                return np.concatenate([xy, (c.height(xy) + 0.05 + h * (1 - out) - .4 * out)[..., None]], -1)
            return g

        def back(u, v):
            xy = ln.at(kd["s"] + u * .8, kd["lat"] + (1 - v) * w / 2)
            return np.concatenate([xy, (c.height(xy) + (0.05 + kd["h"]) * (1 - u) - .4 * u)[..., None]], -1)
        add(c, surface_patches(top, 3, 2), f"Kicker{k}_top", "kicker_deck", 1, grid_uv(3, 2, 1, 1))
        for sgn, nm in ((1, "L"), (-1, "R")):
            add(c, surface_patches(side(sgn), 3, 1), f"Kicker{k}_side{nm}", "snow_soft", 10, grid_uv(3, 1, 1, .5))
        add(c, surface_patches(back, 1, 2), f"Kicker{k}_back", "snow_soft", 10, grid_uv(1, 2, .5, 1))


def place_pipe(c):
    if not c.cfg["pipe"]:
        return
    name, a, b = c.cfg["pipe"]
    ln = next(l for l in c.lines if l.name == name)
    L = ln.s[-1]; s0, s1 = a * L, b * L
    n = int(round((s1 - s0) / 14)); half, R = 13.0, 6.5
    c.pipe = dict(line=ln, s0=s0, s1=s1, half=half, R=R)
    prof = lambda v: (np.where(v <= 2, R * np.sin(np.minimum(v, 2) * np.pi / 4), R + (v - 2) * 5),
                      np.where(v <= 2, R * (1 - np.cos(np.minimum(v, 2) * np.pi / 4)), R + 0 * v))

    for sgn, nm in ((1, "R"), (-1, "L")):
        def wall(u, v, sgn=sgn):                            # quarter pipe, then a flat deck
            s = s0 + u / n * (s1 - s0)
            v = v if sgn < 0 else 4 - v
            out, up = prof(v)
            up = up - np.clip(v - 3, 0, 1) * (R + 1.0)      # drop back to the slope behind the deck
            fade = smoothstep(0, 1.6, u) * smoothstep(0, 1.6, n - u)
            xy = ln.at(s, sgn * (half - R + out + 0.0))
            base = np.interp(s, ln.s, ln.z)
            return np.concatenate([xy, (np.maximum(base, c.height(xy) - 1.5) + 0.06 + up * fade - .3 * (1 - fade))[..., None]], -1)
        tex = ["ice"] * 2 + ["snow_soft"] * 2
        surf = [5, 5, 1, 10]
        if sgn > 0:
            tex, surf = tex[::-1], surf[::-1]
        add(c, surface_patches(wall, n, 4), f"Pipe{nm}", tex * n, surf * n, grid_uv(n, 4, 1.75, 1))


def place_rails(c):
    ln, n = c.main, c.cfg["rails"]
    L = ln.s[-1]
    ks = [(k["s"] - k["run"] - 15, k["s"] + 70) for k in c.kickers if k["line"] is ln]
    if c.cfg["pipe"] and c.cfg["pipe"][0] == "main":
        ks.append((c.pipe["s0"] - 20, c.pipe["s1"] + 20))
    cand = []
    for s in np.arange(70, L - 120, 5):
        ln_len = 48
        clash = sum(a < s + ln_len and s < b for a, b in ks)
        cand.append((clash * 10 + (1 - straightness(ln, s, s + ln_len)) * 5 + .001 * (s % 97), s))
    chosen = []
    for score, s in sorted(cand):
        if len(chosen) < n and all(abs(s - q) > 62 for q in chosen):
            chosen.append(s)
    kinds = ("rail", "log", "rail", "box")
    for i, s in enumerate(sorted(chosen)):
        kind = kinds[i % 4]
        lat = (-15, 16, -17, 14)[i % 4]                     # beside the racing line, not on it
        clash = any(a < s + 48 and s < b for a, b in ks)
        q = s + np.linspace(0, 48, 13)
        xy = ln.at(q, lat * (1.25 if clash else 1))
        base = c.height(xy)
        lift = {"rail": 1.0, "log": .75, "box": .7}[kind] + np.linspace(0, 1, 13) * (.9 if kind == "rail" else .2)
        z = gaussian_filter1d(base, 2, mode="nearest") + lift
        z = np.maximum(z, base + .35)
        pts = np.c_[xy, z]
        c.rails.append(dict(kind=kind, s=float(s), pts=pts, base=base))


def bezier_segments(pts):
    """Catmull-Rom through pts -> (n-1, 4, 3) cubic Bezier control points."""
    t = np.gradient(pts, axis=0)
    return np.stack([pts[:-1], pts[:-1] + t[:-1] / 3, pts[1:] - t[1:] / 3, pts[1:]], 1)


# ---------------------------------------------------------------- playability check

def ride(c, ln, v0=9.0, dt=1 / 120):
    """Point-mass rider going straight down a run, hitting every kicker on it."""
    s = np.arange(0, ln.s[-1], 0.25)
    z = patch_height(c, ln.at(s, 0 * s))
    z = np.where(np.isfinite(z), z, c.height(ln.at(s, 0 * s)))
    lip = []
    for k in c.kickers:
        if k["line"] is ln:
            on = (s >= k["s"] - k["run"]) & (s <= k["s"])
            z[on] += k["h"] * ((s[on] - k["s"] + k["run"]) / k["run"]) ** 1.8
            lip.append(k["s"])
    dz = np.r_[0, np.diff(z) / np.diff(s)]            # slope behind the board, so a lip keeps its angle
    X, H, vx, vz, air, t = 0.0, z[0], v0, 0.0, None, 0.0
    jumps, vmax, vmin, stuck = [], 0, 99, False
    while X < s[-1] - 1:
        t += dt
        if t > 400:
            stuck = True; break
        i = min(int(X / 0.25), len(s) - 2)
        h, sl = np.interp(X, s, z), (dz[i] if X - s[i] < 1e-9 else dz[i + 1])
        if any(q - .5 < X <= q for q in lip):
            sl = dz[int(round((min(lip, key=lambda q: abs(q - X)) - .5) / 0.25))]
        if air is None:
            v = np.hypot(vx, vz)
            a = -G * sl / np.sqrt(1 + sl * sl) - 0.035 * G - 0.005 * v * v
            v = max(v + a * dt, 3.0)
            nx = X + v / np.sqrt(1 + sl * sl) * dt
            vx, vz = v / np.sqrt(1 + sl * sl), v * sl / np.sqrt(1 + sl * sl)
            nh = np.interp(nx, s, z)
            if h + vz * dt - G * dt * dt / 2 > nh + 0.02:
                air = (t, X, v); H = h
            X = nx
        if air is not None:
            X += vx * dt; vz -= G * dt; H += vz * dt
            g = np.interp(X, s, z)
            if H <= g:
                sl = np.interp(X, s, dz)
                impact = (vx * sl - vz) / np.sqrt(1 + sl * sl)
                along = (vx + vz * sl) / np.sqrt(1 + sl * sl)
                if t - air[0] > .45:
                    jumps.append(dict(at=round(air[1]), air_s=round(t - air[0], 2), dist=round(X - air[1]),
                                      impact=round(float(impact), 1), from_kicker=any(abs(air[1] - q) < 6 for q in lip)))
                vx, vz = along / np.sqrt(1 + sl * sl), along * sl / np.sqrt(1 + sl * sl)
                air = None
        v = np.hypot(vx, vz)
        vmax = max(vmax, v)
        if t > 6:
            vmin = min(vmin, v)
    return dict(time_s=round(t, 1), top_kmh=round(vmax * 3.6), slowest_kmh=round(vmin * 3.6), stuck=stuck, jumps=jumps)


def make(key):
    c = load(key)
    groom(c)
    terrain_patches(c)
    place_kickers(c)
    place_pipe(c)
    place_rails(c)
    ln = c.main
    c.report.update(title=c.cfg["title"], difficulty=c.cfg["difficulty"], length_m=round(float(ln.s[-1])),
                    drop_m=round(float(ln.z[0] - ln.z[-1])), grade_pct=round(float(100 * (ln.z[0] - ln.z[-1]) / ln.s[-1])),
                    patches=len(c.patches), kickers=len(c.kickers), rails=len(c.rails), halfpipe=bool(c.cfg["pipe"]),
                    routes={l.name: ride(c, l) for l in c.lines},
                    steepest_climb_pct={l.name: round(float(100 * np.max(np.diff(c.height(l.at(l.s, 0 * l.s))) / np.diff(l.s))), 1) for l in c.lines})
    return c


if __name__ == "__main__":
    import sys
    for k in sys.argv[1:] or AREAS:
        r = make(k).report
        print(k, {a: b for a, b in r.items() if a != "routes"})
        for n, q in r["routes"].items():
            print("   ", n, {a: b for a, b in q.items() if a != "jumps"})
            for j in q["jumps"]:
                print("        ", j)
