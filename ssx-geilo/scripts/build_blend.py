"""Build one map as a .blend (and optional preview renders).

    python build_blend.py vestlia [--render] [--samples 24]

Runs with the `bpy` module, or inside Blender: blender -b -P build_blend.py -- vestlia
"""
import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bpy
import numpy as np
from mathutils import Matrix, Vector
from scipy.ndimage import gaussian_filter, map_coordinates, median_filter
from scipy.spatial import cKDTree

import course as C
from areas import BACKDROP
from areas import CELL

ROOT = HERE.parent
SUB = 4                                    # mesh cells per patch side


# ---------------------------------------------------------------- helpers

def collection(name, parent=None):
    c = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(c)
    return c


def material(name, color=(1, 1, 1), tex=None, rough=.6, metal=0.0, scrub=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Base Color"].default_value = (*color, 1)
    m.diffuse_color = (*color, 1)

    def image(t, x, y):
        n = nt.nodes.new("ShaderNodeTexImage"); n.location = (x, y)
        n.image = bpy.data.images.get(f"{t}.png") or bpy.data.images.load(str(ROOT / "textures" / f"{t}.png"))
        if not n.image.packed_file:
            n.image.pack()
        return n
    if tex:
        a = image(tex, -600, 300)
        out = a.outputs["Color"]
        if scrub:                                         # bare ground showing through, painted per vertex
            s = image("scrub", -600, 0)
            v = nt.nodes.new("ShaderNodeVertexColor"); v.layer_name = "scrub"; v.location = (-600, -300)
            mix = nt.nodes.new("ShaderNodeMixRGB"); mix.location = (-250, 200)
            nt.links.new(v.outputs["Color"], mix.inputs[0])
            nt.links.new(out, mix.inputs[1]); nt.links.new(s.outputs["Color"], mix.inputs[2])
            out = mix.outputs[0]
        nt.links.new(out, b.inputs["Base Color"])
    return m


def mesh_from(name, verts, faces, mats, col, uvs=None, mat_idx=None, smooth=False, color=None):
    verts, faces = np.asarray(verts, "f4"), np.asarray(faces, "i4")
    me = bpy.data.meshes.new(name)
    k = faces.shape[1]
    me.vertices.add(len(verts)); me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(faces.size); me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(len(faces)); me.polygons.foreach_set("loop_start", np.arange(len(faces)) * k)
    for m in mats:
        me.materials.append(m)
    if mat_idx is not None:
        me.polygons.foreach_set("material_index", np.asarray(mat_idx, "i4"))
    if uvs is not None:
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.asarray(uvs, "f4").ravel())
    if color is not None:
        a = me.color_attributes.new("scrub", "FLOAT_COLOR", "POINT")
        a.data.foreach_set("color", np.c_[color, color, color, np.ones_like(color)].astype("f4").ravel())
    me.update(calc_edges=True); me.validate()
    me.polygons.foreach_set("use_smooth", np.full(len(me.polygons), smooth))
    ob = bpy.data.objects.new(name, me); col.objects.link(ob)
    return ob


class Builder:
    """Collects simple solids into one mesh with several materials."""
    def __init__(self):
        self.v, self.f, self.m = [], [], []

    def quad(self, pts, m):
        n = len(self.v); self.v += [tuple(p) for p in pts]; self.f.append((n, n + 1, n + 2, n + 3)); self.m.append(m)

    def tube(self, a, b, r0, r1, m, n=6, cap=True):
        a, b = Vector(a), Vector(b); d = (b - a).normalized()
        u = d.orthogonal().normalized(); w = d.cross(u)
        ring = lambda c, r: [c + (u * math.cos(t) + w * math.sin(t)) * r for t in (2 * math.pi * i / n for i in range(n))]
        p, q = ring(a, r0), ring(b, r1)
        for i in range(n):
            j = (i + 1) % n
            self.quad((p[i], p[j], q[j], q[i]), m)
        if cap:
            for i in range(1, n - 1, 2):
                self.quad((q[0], q[i], q[i + 1], q[min(i + 2, n - 1)]), m)

    def box(self, c, size, m, rot=0.0):
        cx, cy, cz = c; sx, sy, sz = (s / 2 for s in size); R = Matrix.Rotation(rot, 3, "Z")
        P = [R @ Vector((x * sx, y * sy, 0)) + Vector((cx, cy, cz + z * sz)) for z in (-1, 1) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for f in ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
            self.quad([P[i] for i in f], m)

    def build(self, name, mats, col, smooth=False):
        return mesh_from(name, self.v, self.f, mats, col, mat_idx=self.m, smooth=smooth)


def instance(src, name, loc, col, rot=0.0, scale=1.0):
    o = bpy.data.objects.new(name, src); o.location = loc
    o.rotation_euler = (0, 0, rot); o.scale = (scale,) * 3 if np.isscalar(scale) else scale
    col.objects.link(o); return o


def curve(name, pts_list, col, mat, bevel):
    cu = bpy.data.curves.new(name, "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = bevel; cu.bevel_resolution = 1
    for pts in pts_list:
        s = cu.splines.new("POLY"); s.points.add(len(pts) - 1)
        s.points.foreach_set("co", np.c_[pts, np.ones(len(pts))].astype("f4").ravel())
    if mat:
        cu.materials.append(mat)
    o = bpy.data.objects.new(name, cu); col.objects.link(o); return o


# ---------------------------------------------------------------- map parts

def patch_mesh(name, patches, mats, col):
    """Exactly the surface that is exported: the Bezier patches, evaluated."""
    t = np.linspace(0, 1, SUB + 1)
    B = np.stack([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3], 1)
    ctrl = np.array([p["ctrl"] for p in patches])
    P = np.einsum("ur,vc,nrcd->nuvd", B, B, ctrl)
    uv = np.array([p["uv"] for p in patches])             # 00 10 01 11 in (row, col)
    r, c = t[:, None, None], t[None, :, None]
    U = ((1 - r) * (1 - c)) * uv[:, None, None, 0] + (r * (1 - c)) * uv[:, None, None, 1] + \
        ((1 - r) * c) * uv[:, None, None, 2] + (r * c) * uv[:, None, None, 3]
    n, k = len(patches), SUB + 1
    # weld shared patch edges so shading is seamless
    flat = P.reshape(-1, 3)
    _, first, inv = np.unique(np.round(flat * 200).astype("i8"), axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    i, j = np.meshgrid(np.arange(SUB), np.arange(SUB), indexing="ij")
    q = np.stack([i * k + j, (i + 1) * k + j, (i + 1) * k + j + 1, i * k + j + 1], -1).reshape(-1, 4)
    F = (np.arange(n)[:, None, None] * k * k + q[None]).reshape(-1, 4)
    names = list(mats)
    mi = np.repeat([names.index(p["tex"]) for p in patches], SUB * SUB)
    return mesh_from(name, flat[first], inv[F], list(mats.values()), col, U.reshape(-1, 2)[F], mi, smooth=True)


def forest_tint(alt, slope, x, y):
    """How dark the birch woods make the ground, from real altitude; the same for map and backdrop."""
    patchy = .62 + .38 * np.sin(x / 310 + 1.7 * np.sin(y / 420)) * np.sin(y / 270 + 1.1 * np.sin(x / 510))
    return (1 - C.smoothstep(985, 1100, alt)) * C.smoothstep(.02, .10, slope) * patchy * .95


def scenery(c, mats, col):
    """Natural terrain around the runs, 8 m grid, with a hole where the patches are."""
    st = 2
    xs, ys = c.x[::st], c.y[::st]
    X, Y = np.meshgrid(xs, ys); Z = c.spl(ys, xs)
    cell = xs[1]
    gx, gy = (xs[:-1] + cell / 2), (ys[:-1] + cell / 2)
    pi, pj = np.minimum((gx // C.PATCH).astype(int), c.cells.shape[0] - 1), np.minimum((gy // C.PATCH).astype(int), c.cells.shape[1] - 1)
    hole = c.cells[pi][:, pj].T
    nx = len(xs)
    a, b = np.nonzero(~hole)
    n = a * nx + b
    F = np.c_[n, n + 1, n + nx + 1, n + nx]
    dzx, dzy = np.gradient(Z, cell)
    slope = np.hypot(dzx, dzy)
    rng = np.random.default_rng(3)
    scrub = np.clip((slope - .62) * 1.3 + rng.normal(0, .08, slope.shape), 0, .75) * (1 - np.clip(c.groom[::st, ::st] * 2, 0, 1))
    s, k = c.cfg["xy"], c.cfg["z"]
    away = np.min([cKDTree(l.p).query(np.c_[X.ravel(), Y.ravel()])[0] - l.half for l in c.lines], axis=0).reshape(X.shape)
    open_ = np.clip(np.maximum(c.groom, c.groom_scenery)[::st, ::st] * 1.6, 0, 1)
    scrub = np.maximum(scrub, forest_tint(Z / k + c.z0, gaussian_filter(slope, 6) * s / k, X, Y) * (1 - open_))
    scrub *= C.smoothstep(C.SHOULDER + 14, C.SHOULDER + 75, away)      # no colour step along the patch edge
    V = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    used = np.zeros(len(V), bool); used[F] = True
    remap = np.cumsum(used) - 1
    UV = (V[:, :2] / 24)[F]
    ob = mesh_from("Scenery_Terrain", V[used], remap[F], [mats["snow_scenery"]], col, UV, smooth=True, color=scrub.ravel()[used])

    # skirt below the patch boundary, hides hairline gaps between the two meshes
    sk = Builder(); cells = np.pad(c.cells, 1)
    for i, j in np.argwhere(c.cells):
        for di, dj, e in ((-1, 0, ((0, 1), (0, 0))), (1, 0, ((1, 0), (1, 1))), (0, -1, ((0, 0), (1, 0))), (0, 1, ((1, 1), (0, 1)))):
            if cells[i + 1 + di, j + 1 + dj]:
                continue
            t = np.linspace(0, 1, SUB + 1)
            p = (np.array([i, j]) + np.outer(1 - t, e[0]) + np.outer(t, e[1])) * C.PATCH
            z = c.height(np.clip(p, 0, [c.x[-1], c.y[-1]]))
            for q in range(SUB):
                sk.quad(((*p[q], z[q] - 3), (*p[q + 1], z[q + 1] - 3), (*p[q + 1], z[q + 1] + .02), (*p[q], z[q] + .02)), 0)
    sk.build("Scenery_Skirt", [mats["snow_powder"]], col)
    return ob


def backdrop(c, mats, col):
    d = np.load(C.SRC / "backdrop_dem.npz")
    z = d["z"] / 100.0; o = np.array(d["origin"], float); s = c.cfg["xy"]
    med = median_filter(z, 5); z = np.where(abs(z - med) > 25, med, z)      # one-sample spikes look like holes
    step = float(d["cell"])
    x = (o[0] + np.arange(z.shape[1]) * step - c.origin[0]) * s
    y = (o[1] + np.arange(z.shape[0]) * step - c.origin[1]) * s
    X, Y = np.meshgrid(x, y)
    # same height scale near the map, relaxing to the horizontal scale far away
    edge = np.hypot(np.maximum(np.maximum(-X, X - c.x[-1]), 0), np.maximum(np.maximum(-Y, Y - c.y[-1]), 0))
    k = c.cfg["z"] + (s * 1.25 - c.cfg["z"]) * C.smoothstep(200, 4000, edge) if c.cfg["z"] > s * 1.25 else c.cfg["z"]
    Z = (z - c.z0) * k
    inner = (X > 0) & (X < c.x[-1]) & (Y > 0) & (Y < c.y[-1])
    inset = np.minimum(np.minimum(X, c.x[-1] - X), np.minimum(Y, c.y[-1] - Y))
    Z -= 4 * (inset > 0) + 60 * C.smoothstep(step * s, 3 * step * s, inset)     # sink it under the detailed map
    n = len(x)
    a, b = np.meshgrid(np.arange(z.shape[0] - 1), np.arange(n - 1), indexing="ij")
    q = (a * n + b).ravel(); sunk = inset > 3 * step * s; deep = (sunk[:-1, :-1] & sunk[1:, 1:]).ravel()
    F = np.c_[q, q + 1, q + n + 1, q + n][~deep]
    g = np.gradient(z, step); slope = np.hypot(*g)
    # forested valley sides below ~1050 m, white plateau above
    trees = forest_tint(z, slope, X, Y)
    V = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    mesh_from("Backdrop_Hallingdal", V, F, [mats["snow_scenery"]], col, (V[:, :2] / 400)[F], smooth=True, color=trees.ravel())


def birch(seed, mats, col, frost):
    """Bare mountain birch, twigs white with hoarfrost like the trees in the video."""
    r = np.random.default_rng(seed); b = Builder()

    def grow(p, d, L, rad, depth):
        q = p + d * L
        b.tube(p, q, rad, rad * .62, 0 if depth < 2 else 1, n=4 if depth < 2 else 3, cap=False)
        if depth == 3:
            return
        for _ in range((4, 3, 3)[depth]):
            nd = (d + Vector(r.normal(0, .55, 3)) + Vector((0, 0, .18))).normalized()
            grow(p + d * L * r.uniform(.45, 1), nd, L * r.uniform(.55, .75), rad * .5, depth + 1)
    for _ in range(1 + seed % 2):
        lean = Vector((r.normal(0, .16), r.normal(0, .16), 1)).normalized()
        grow(Vector((r.normal(0, .2), r.normal(0, .2), -.4)), lean, 2.5, .13, 0)
    return b.build(f"Birch_{seed}", [mats["bark"], mats["frost"] if frost else mats["twig"]], col).data


def spruce(seed, mats, col):
    r = np.random.default_rng(seed); b = Builder(); h = 8.5
    b.tube((0, 0, -.4), (0, 0, 1.5), .22, .2, 0, 5)
    for i in range(5):
        z = 1 + i * 1.45; R = 2.2 * (1 - i / 5.6) * r.uniform(.9, 1.1)
        b.tube((0, 0, z), (0, 0, z + 2.3), R, .12, 1, 8, cap=False)
        b.tube((0, 0, z + .75), (0, 0, z + 2.36), R * .66, .1, 2, 8, cap=False)
    return b.build(f"Spruce_{seed}", [mats["bark"], mats["needles"], mats["snow_plain"]], col).data


def forest(c, mats, col, lib):
    kinds = [birch(1, mats, lib, True), birch(2, mats, lib, True), birch(3, mats, lib, False), birch(4, mats, lib, True), spruce(5, mats, lib), spruce(6, mats, lib)]
    rng = np.random.default_rng(11)
    lim = np.array([c.x[-1], c.y[-1]])
    pts = rng.random((160000, 2)) * (lim - 40) + 20
    st = c.x[1]; samp = lambda A: map_coordinates(A, [pts[:, 1] / st, pts[:, 0] / st], order=1)
    near = np.min([cKDTree(l.p).query(pts)[0] - l.half for l in c.lines], axis=0)
    z = c.height(pts)
    ok = (near > 6) & (samp(c.groom_scenery) < .12)
    for _, _, l in c.lifts:
        ok &= cKDTree(l).query(pts)[0] > 13
    if hasattr(c, "cabins"):
        ok &= cKDTree(c.cabins).query(pts)[0] > 14
    alt = z / c.cfg["z"] + c.z0                             # real altitude decides the tree line
    clump = np.sin(pts[:, 0] / 47 + 1.3 * np.sin(pts[:, 1] / 61)) * np.sin(pts[:, 1] / 53) * .35 + .65
    dens = np.interp(near, [6, 20, 90, 200, 420], [.5, .95, .7, .22, .0]) * np.interp(alt, [1020, 1140], [1, .12]) * clump
    ok &= rng.random(len(pts)) < dens
    pts, z, alt = pts[ok], z[ok], alt[ok]
    keep = np.ones(len(pts), bool)                          # no two trunks closer than 5.5 m
    for a, b in cKDTree(pts).query_pairs(5.5):
        keep[max(a, b)] = False
    pts, z, alt = pts[keep][:7500], z[keep][:7500], alt[keep][:7500]
    for (x, y), h, A in zip(pts, z, alt):
        sp = rng.random() < np.interp(A, [780, 960], [.45, .08])
        k = kinds[rng.integers(4, 6) if sp else rng.integers(0, 4)]
        instance(k, "Spruce" if sp else "Birch", (x, y, h - .1), col, rng.random() * 6.28, float(rng.uniform(1.2, 2.0)) * np.interp(A, [900, 1100], [1.1, .7]))
    return len(pts)


def lifts(c, mats, col):
    for kind, name, p in c.lifts:
        if kind == "magic_carpet" or np.linalg.norm(p[0] - p[-1]) < 120:
            continue
        chair = kind == "chair_lift"; H = 11.0 if chair else 7.5
        L = np.linalg.norm(p[-1] - p[0]); d = (p[-1] - p[0]) / L; nrm = np.array([d[1], -d[0]]); ang = math.atan2(d[1], d[0])
        n = max(int(L // (95 if chair else 80)), 2)
        T = p[0] + np.outer(np.linspace(0, 1, n + 1), p[-1] - p[0]); g = c.height(T)
        b = Builder(); label = name or kind
        blocked = np.min([cKDTree(l.p).query(T)[0] - l.half for l in c.lines], axis=0)
        for i, (q, z) in enumerate(zip(T, g)):
            if blocked[i] < (10 if i in (0, n) else 3):                            # never build on a run
                c.report["lift_parts_skipped"] = c.report.get("lift_parts_skipped", 0) + 1
                continue
            if 0 < i < n:
                b.tube((*q, z - 1.5), (*q, z + H), .42 if chair else .26, .3 if chair else .2, 0, 8)
                b.box((*q, z + H), (.5, 6.4, .45), 0, ang)
                b.box((*q, z + 1.1), (1.5, 1.5, 2.0), 1, ang)                      # orange crash pad
            else:
                b.box((*q, z + 3.2), (12, 8, 6.4) if chair else (5, 4, 6.4), 2, ang)
                b.box((*q, z + 6.7), (13, 9, .7) if chair else (6, 5, .7), 3, ang)
        b.build(f"Lift_{label}", [mats["steel"], mats["orange"], mats["cabin_red"], mats["snow_plain"]], col)
        built = np.nonzero(~((blocked < 3) | (np.isin(np.arange(n + 1), (0, n)) & (blocked < 10))))[0]
        if len(built) < 2:
            continue
        cables = []
        for side in (-1, 1):
            t = np.linspace(0, 1, n * 8 + 1); t = t[built[0] * 8:built[-1] * 8 + 1]; f = (t * n) % 1     # only between real towers
            base = np.interp(t, np.linspace(0, 1, n + 1), g + H)
            cables.append(np.c_[p[0] + np.outer(t, p[-1] - p[0]) + nrm * 2.9 * side, base + .35 - 4 * f * (1 - f) * 1.6])
        curve(f"Cable_{label}", cables, col, mats["cable"], .05)
        cb = Builder()
        if chair:
            cb.tube((0, 0, 0), (0, 0, -2.6), .05, .05, 0, 4)
            cb.box((0, 0, -3.3), (.9, 3.6, .14), 1); cb.box((-.45, 0, -2.8), (.12, 3.6, 1.0), 1)
        else:
            cb.tube((0, 0, 0), (0, 0, -4.2), .03, .03, 0, 4); cb.box((0, 0, -4.2), (.1, 1.3, .1), 1)
        proto = cb.build(f"Carrier_{label}", [mats["steel"], mats["dark"]], col); me = proto.data; bpy.data.objects.remove(proto)
        for cable in cables:
            for q in cable[4:-4:7]:
                over_run = min(cKDTree(l.p).query(q[:2])[0] - l.half for l in c.lines) < 4
                if over_run and q[2] - (3.4 if chair else 4.3) - float(c.height(q[:2])) < 7:
                    continue                                                       # keep headroom above the runs
                instance(me, f"Carrier_{label}", q, col, ang)


def furniture(c, mats, col):
    """Start and finish gates, piste poles, snow lances, rails, safety nets."""
    ln = c.main
    for tag, s, colr in (("Start", 34, "red"), ("Finish", ln.s[-1] - 22, "blue")):
        i = np.searchsorted(ln.s, s); q = ln.p[i]; t, n = ln.t[i], ln.n[i]; ang = math.atan2(t[1], t[0])
        W = 17; b = Builder(); z = float(c.height(q))
        for sd in (-1, 1):
            f = q + n * W * sd; b.box((*f, float(c.height(f)) + 4.5), (1.6, 1.6, 11), 0, ang)
        b.box((*q, z + 10.6), (1.4, 2 * W + 1.6, 3.4), 0, ang)
        if tag == "Finish":
            for a in range(17):
                for r in range(2):
                    if (a + r) % 2:
                        b.box((*(q + n * (a - 8) * 2 - t * .75), z + 9.75 + r * 1.7), (.12, 2, 1.7), 1, ang)
        b.build(f"Gate_{tag}", [mats[colr], mats["dark"]], col)
        if tag == "Start":
            for face in (-1, 1):
                tx = bpy.data.curves.new("Banner", "FONT"); tx.body = c.cfg["title"].upper(); tx.size = 2.1
                tx.align_x = "CENTER"; tx.align_y = "CENTER"; tx.extrude = .04; tx.materials.append(mats["snow_plain"])
                o = bpy.data.objects.new("Banner", tx); col.objects.link(o)
                o.location = (*(q + t * .8 * face), z + 10.6)
                o.rotation_euler = (math.pi / 2, 0, ang + math.pi / 2 * face)

    pole = Builder(); pole.tube((0, 0, -.5), (0, 0, 2.3), .06, .06, 0, 5); pole.tube((0, 0, 1.75), (0, 0, 2.3), .1, .1, 1, 5)
    protos = {}
    for k in ("red", "orange"):
        o = pole.build(f"Pole_{k}", [mats["dark"], mats[k]], col); protos[k] = o.data; bpy.data.objects.remove(o)
    lance = Builder(); lance.tube((0, 0, -1), (.9, 0, 9), .09, .06, 0, 5); lance.tube((.9, 0, 9), (2.0, 0, 9.5), .1, .13, 0, 5); lance.tube((0, 0, -1), (0, 0, 1.3), .42, .42, 1, 8)
    o = lance.build("SnowLance", [mats["steel"], mats["blue"]], col); lm = o.data; bpy.data.objects.remove(o)
    tr = [(l, cKDTree(l.p)) for l in c.lines]
    for l in c.lines:
        for i, s in enumerate(np.arange(40, l.s[-1] - 30, 45)):
            for sd in (-1, 1):
                q = l.at(s, sd * (l.half + 1.5))
                if all(o is l or k.query(q)[0] > o.half + 1 for o, k in tr):          # never on another run
                    instance(protos["red" if sd < 0 else "orange"], "PistePole", (*q, float(c.height(q))), col)
            if i % 3 == 1:
                q = l.at(s + 20, -(l.half + 5))
                if all(o is l or k.query(q)[0] > o.half + 3 for o, k in tr):
                    j = np.searchsorted(l.s, s); instance(lm, "SnowLance", (*q, float(c.height(q))), col, math.atan2(l.n[j][1], l.n[j][0]))

    for i, r in enumerate(c.rails):
        P, base = r["pts"], r["base"]
        if r["kind"] == "box":
            b = Builder(); d = np.gradient(P[:, :2], axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); nn = np.c_[d[:, 1], -d[:, 0]] * .55
            for a in range(len(P) - 1):
                l0, r0, l1, r1 = ((*(P[a + e, :2] + sg * nn[a + e]), P[a + e, 2]) for e in (0, 1) for sg in (-1, 1))
                dn = lambda v, k: (v[0], v[1], base[k] - .4)
                b.quad((l0, r0, r1, l1), 0); b.quad((dn(l0, a), l0, l1, dn(l1, a + 1)), 1); b.quad((r0, dn(r0, a), dn(r1, a + 1), r1), 1)
            b.build(f"Rail_{i:02d}_box", [mats["blue"], mats["wood"]], col)
        else:
            log = r["kind"] == "log"
            curve(f"Rail_{i:02d}_{r['kind']}", [P - [0, 0, .32 if log else .09]], col, mats["wood" if log else "rail"], .32 if log else .09)
            b = Builder()
            for q, z in zip(P[::3], base[::3]):
                b.tube((*q[:2], z - .5), (*q[:2], q[2] - .1), .07, .07, 0, 5)
            b.build(f"Rail_{i:02d}_posts", [mats["steel"]], col)

    # orange netting on the outside of the sharpest bends
    turn = np.abs(np.gradient(np.unwrap(np.arctan2(ln.t[:, 1], ln.t[:, 0])), ln.s)); done = []
    for i in np.argsort(-turn):
        if len(done) >= 4:
            break
        s = ln.s[i]
        if s < 90 or s > ln.s[-1] - 90 or any(abs(s - d) < 160 for d in done):
            continue
        sgn = np.sign(np.cross(np.r_[ln.t[i - 5], 0], np.r_[ln.t[min(i + 5, len(ln.t) - 1)], 0])[2]) or 1
        q = ln.at(np.linspace(s - 40, s + 40, 21), sgn * (ln.half + 4))
        if any(o is not ln and k.query(q)[0].min() < o.half + 2 for o, k in tr):
            continue
        done.append(s); z = c.height(q); b = Builder()
        for a in range(20):
            for r in range(3):
                b.quad(((*q[a], z[a] + .25 + r * .6), (*q[a + 1], z[a + 1] + .25 + r * .6), (*q[a + 1], z[a + 1] + .6 + r * .6), (*q[a], z[a] + .6 + r * .6)), 0)
            b.tube((*q[a], z[a] - .4), (*q[a], z[a] + 2.2), .05, .05, 1, 4)
        b.build("SafetyNet", [mats["orange"], mats["dark"]], col)


def cabins(c, mats, col):
    rng = np.random.default_rng(8); lim = np.array([c.x[-1], c.y[-1]])
    end = c.main.p[-1]
    cand = end + rng.normal(0, 210, (900, 2)); cand = cand[((cand > 25) & (cand < lim - 25)).all(1)]
    ok = np.min([cKDTree(l.p).query(cand)[0] - l.half for l in c.lines], axis=0) > 26
    ok &= cKDTree(np.concatenate(c.pistes)).query(cand)[0] > 34
    for _, _, l in c.lifts:
        ok &= cKDTree(l).query(cand)[0] > 24
    e = 6.0; f = lambda dx, dy: c.height(np.clip(cand + [dx, dy], 0, lim))
    ok &= np.hypot(f(e, 0) - f(-e, 0), f(0, e) - f(0, -e)) / (2 * e) < .5
    out = []
    for q in cand[ok]:
        if len(out) < 22 and all(np.linalg.norm(q - o) > 30 for o in out):
            out.append(q)
    c.cabins = np.array(out) if out else np.array([[-1e4, -1e4]])
    for i, q in enumerate(out):
        w, d, h = rng.uniform(8, 13), rng.uniform(6.5, 8.5), 3.6; b = Builder(); a = rng.random() * 3.14
        hs = [float(c.height(np.clip(q + r, 0, lim))) for r in ((-5, -5), (5, -5), (5, 5), (-5, 5))]; z = max(hs); dp = z - min(hs) + 1
        b.box((0, 0, (h - dp) / 2), (w, d, h + dp), 0)
        ov, rh = .8, d * .36
        for sg in (-1, 1):
            e0, r0 = (sg * (d / 2 + ov), h - .35), (0, h + rh)
            for lift, mt in ((0, 1), (.55, 2)):
                P = [(-w / 2 - ov, e0[0], e0[1] + lift), (w / 2 + ov, e0[0], e0[1] + lift), (w / 2 + ov, 0, r0[1] + lift), (-w / 2 - ov, 0, r0[1] + lift)]
                b.quad(P if sg < 0 else P[::-1], mt)
            b.quad([(sg * w / 2, -d / 2, h), (sg * w / 2, d / 2, h), (sg * w / 2, .01, h + rh), (sg * w / 2, -.01, h + rh)], 0)
            for k in (-1, 1):
                b.box((k * w * .24, sg * d / 2, 1.9), (1.4, .12, 1.2), 3)
        b.box((w * .2, 0, h + rh), (.9, .9, 2.2), 1)
        o = b.build(f"Cabin_{i:02d}", [mats["cabin_red" if i % 3 else "cabin_brown"], mats["dark"], mats["snow_plain"], mats["window"]], col)
        o.location = (*q, z); o.rotation_euler[2] = a


# ---------------------------------------------------------------- light, cameras, output

def lighting(c, col):
    # low warm sun and deep blue sky as in the video, turned so it rakes across the run instead of leaving it in shade
    sun = bpy.data.lights.new("Sun", "SUN"); sun.energy = 5.2; sun.angle = .009; sun.color = (1, .86, .68)
    o = bpy.data.objects.new("Sun", sun); col.objects.link(o)
    d = c.main.p[-1] - c.main.p[0]; a = math.atan2(d[1], d[0]) + math.radians(62); e = math.radians(22)
    o.rotation_euler = Vector((math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e))).to_track_quat("Z", "Y").to_euler()
    w = bpy.data.worlds.new("Sky"); bpy.context.scene.world = w; w.use_nodes = True; nt = w.node_tree
    tc = nt.nodes.new("ShaderNodeTexCoord"); sp = nt.nodes.new("ShaderNodeSeparateXYZ"); r = nt.nodes.new("ShaderNodeValToRGB")
    nt.links.new(tc.outputs["Generated"], sp.inputs[0]); nt.links.new(sp.outputs["Z"], r.inputs[0])
    nt.links.new(r.outputs[0], nt.nodes["Background"].inputs[0]); nt.nodes["Background"].inputs[1].default_value = .7
    e = r.color_ramp.elements
    e[0].position, e[0].color = 0.0, (.80, .74, .66, 1); e[1].position, e[1].color = .75, (.035, .12, .38, 1)
    for p, k in ((.07, (.50, .66, .84, 1)), (.28, (.13, .33, .68, 1))):
        n = e.new(p); n.color = k


def camera(name, loc, target, lens, col):
    cam = bpy.data.cameras.new(name); cam.lens = lens; cam.clip_end = 40000; cam.clip_start = .1
    o = bpy.data.objects.new(name, cam); col.objects.link(o); o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); return o


def cameras(c, col):
    ln = c.main; L = ln.s[-1]; H = lambda q: float(c.height(q)); cams = []

    def rider(name, l, s, look, lat=0.0, up=4.5, lens=24):
        q, t = l.at(s, lat), l.at(s + look, lat * .3)
        return camera(name, (*q, H(q) + up), (*t, H(t) + 1.5), lens, col)
    top, bot = ln.p[0], ln.p[-1]; mid = ln.at(L * .5); d = (bot - top) / np.linalg.norm(bot - top)
    span = np.linalg.norm(bot - top)
    lo = bot + d * span * .30 + np.array([d[1], -d[0]]) * span * .30
    cams.append(camera("Cam_Overview", (*lo, H(bot) + span * .42), (*mid, H(mid) - 40), 28, col))
    cams.append(rider("Cam_Start", ln, 0.0, 130, up=6.5, lens=21))
    k = max((k for k in c.kickers if k["line"] is ln and k["s"] > L * .3), key=lambda k: k["h"])
    cams.append(rider("Cam_BigAir", ln, k["s"] - 62, 80, lat=9, up=5.5, lens=26))
    if hasattr(c, "pipe"):
        cams.append(rider("Cam_Halfpipe", c.pipe["line"], c.pipe["s0"] - 22, 110, up=8, lens=26))
    else:
        r = c.rails[len(c.rails) // 2]; q = r["pts"]
        cams.append(rider("Cam_Rail", ln, r["s"] - 20, 70, lat=-6 * np.sign(1), up=5, lens=26))
    return cams


def build(key, render, samples, size, only):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0     # no .blend1 copies
    sc = bpy.context.scene; sc.name = key
    sc.unit_settings.system = "METRIC"
    c = C.make(key)
    M = {k: material(k, tex=k, rough=.75 if k != "ice" else .22) for k in ("snow_groomed", "snow_soft", "snow_powder", "ice", "kicker_deck")}
    surf = dict(M)
    M["snow_scenery"] = material("snow_scenery", tex="snow_powder", rough=.85, scrub=True)
    for k, col, ro, me in (("snow_plain", (.86, .9, .96), .8, 0), ("bark", (.42, .37, .33), .9, 0), ("twig", (.20, .13, .10), .9, 0), ("frost", (.74, .77, .84), .8, 0),
                           ("needles", (.035, .075, .045), .9, 0), ("steel", (.42, .45, .48), .4, .7), ("rail", (.85, .16, .06), .3, .3), ("cable", (.05, .05, .06), .5, .5),
                           ("wood", (.30, .17, .08), .8, 0), ("dark", (.025, .027, .03), .6, 0), ("red", (.62, .03, .03), .5, 0), ("blue", (.02, .10, .48), .45, 0),
                           ("orange", (.9, .20, .02), .6, 0), ("cabin_red", (.30, .035, .025), .8, 0), ("cabin_brown", (.10, .05, .03), .85, 0), ("window", (.95, .62, .25), .2, 0)):
        M[k] = material(k, col, rough=ro, metal=me)

    play, look, guide = collection("1_PLAYABLE_SURFACE"), collection("2_SCENERY"), collection("3_GUIDES")
    groups = {}
    for p in c.patches:
        groups.setdefault(p["name"].rsplit("_", 1)[0] if p["name"].startswith("Pipe") or p["name"].startswith("Terrain") else p["name"].split("_")[0], []).append(p)
    kick = collection("Kickers_and_Pipe", play)
    for n, ps in groups.items():
        patch_mesh("Course_Surface" if n == "Terrain" else n, ps, surf, play if n == "Terrain" else kick)
    scenery(c, M, collection("Terrain", look)); backdrop(c, M, collection("Backdrop", look))
    lib = collection("_TreeLibrary", look)
    cabins(c, M, collection("Cabins", look))
    n_trees = forest(c, M, collection("Trees", look), lib)
    lib.hide_render = True; lib.hide_viewport = True
    lifts(c, M, collection("Lifts", look))
    furniture(c, M, collection("Gates_Rails_Poles", look))
    for l in c.lines:
        s = np.arange(0, l.s[-1], 10.0); q = l.at(s, 0 * s)
        o = curve(f"RaceLine_{l.name}", [np.c_[q, c.height(q) + 1]], guide, None, 0); o.hide_render = True
        o["length_m"] = float(l.s[-1])
    lighting(c, collection("Light", look)); cams = cameras(c, collection("Cameras", guide)); sc.camera = cams[0]

    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = samples; sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 4; sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"; sc.view_settings.exposure = -.3
    sc.render.resolution_x, sc.render.resolution_y = size; sc.render.image_settings.file_format = "JPEG"; sc.render.image_settings.quality = 90
    (ROOT / "maps").mkdir(exist_ok=True); (ROOT / "previews").mkdir(exist_ok=True)
    if not only:
        bpy.ops.wm.save_as_mainfile(filepath=str(ROOT / "maps" / f"{key}.blend"), compress=True)
    tris = sum(len(o.data.polygons) for o in play.all_objects) * 2
    print(f"BUILT {key}: {len(c.patches)} patches, {tris} playable tris, {n_trees} trees, {len(bpy.data.objects)} objects", flush=True)
    if render:
        for cam in cams:
            tag = cam.name[4:].lower()
            if only and tag not in only:
                continue
            sc.camera = cam; sc.render.filepath = str(ROOT / "previews" / f"{key}_{tag}.jpg")
            bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    a = argparse.ArgumentParser(); a.add_argument("area"); a.add_argument("--render", action="store_true")
    a.add_argument("--samples", type=int, default=24); a.add_argument("--size", type=int, nargs=2, default=(1280, 720))
    a.add_argument("--only", nargs="*", help="render just these views, without saving the .blend")
    o = a.parse_args(argv)
    build(o.area, o.render, o.samples, o.size, o.only)
