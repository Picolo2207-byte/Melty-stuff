"""Write each course as an SSX Tricky level project (the JSON layout SSX-Library / Multitool rebuild from).

100 game units = 1 metre. Field names follow SSX-Library's JsonFiles/Tricky classes.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import course as C
from areas import AREAS

ROOT = Path(__file__).resolve().parent.parent
UNITS = 100.0


def path(c, ln, lat):
    s = np.arange(0, ln.s[-1], 12.0)
    q = ln.at(s, np.full(len(s), float(lat)))
    p = np.c_[q, c.height(q)] * UNITS - c.shift
    return p[0].round(1).tolist(), np.diff(p, axis=0).round(2).tolist(), float(np.hypot(*np.diff(p[:, :2], axis=0).T).sum())


def export(key):
    c = C.make(key); out = ROOT / "export_tricky" / key
    for d in ("Textures", "Lightmaps", "Meshes", "Collision", "Skybox/Textures", "Skybox/Meshes"):
        (out / d).mkdir(parents=True, exist_ok=True)
    c.shift = np.array([c.x[-1] / 2, c.y[-1] / 2, 0]) * UNITS
    dump = lambda name, o: (out / name).write_text(json.dumps(o, separators=(",", ":")))

    dump("Patches.json", {"Patches": [dict(
        PatchName=p["name"], LightMapPoint=[0.0, 0.0, 0.0625, 0.0625], UVPoints=np.round(p["uv"], 4).tolist(),
        Points=(p["ctrl"].reshape(16, 3) * UNITS - c.shift).round(2).tolist(), SurfaceType=p["surf"],
        TrickOnlyPatch=False, TexturePath=p["tex"] + ".png", BumpPath="", LightmapID=0) for p in c.patches]})
    dump("Splines.json", {"Splines": [dict(
        SplineName=f"Rail_{i:02d}_{r['kind']}", U0=0, RailFlags=1, SplineStyle=12 if r["kind"] == "log" else 13,
        Segments=[{"Points": s.round(2).tolist()} for s in C.bezier_segments(r["pts"][::3] * UNITS - c.shift)])
        for i, r in enumerate(c.rails)]})

    ai, race = [], []
    for ln, lat in [(c.main, l) for l in (-12, -7, -2, 3, 8, 13)] + [(a, 0) for a in c.alts]:
        pos, steps, _ = path(c, ln, lat)
        ai.append(dict(Name=f"AI Path {len(ai)}", Rating=50, Respawnable=True, PathPos=pos, PathPoints=steps, PathEvents=[]))
    pos, steps, length = path(c, c.main, 0)
    race.append(dict(Name="Race Line 0", DistanceToFinish=length, PathPos=pos, PathPoints=steps,
                     PathEvents=[dict(EventType=9, EventValue=0, EventStart=length, EventEnd=length)]))
    for f in ("AIP.json", "SOP.json"):
        dump(f, dict(StartPosList=[0, 1, 2, 3, 4, 5], AIPaths=ai, RaceLines=race))

    # nothing from any original level: these lists start out empty
    for f, k in (("Instances", "Instances"), ("ParticleInstances", "Particles"), ("Materials", "Materials"), ("Lights", "Lights"),
                 ("Models", "Models"), ("ParticleModels", "ParticlePrefabs"), ("Cameras", "Cameras"),
                 ("Skybox/Materials", "Materials"), ("Skybox/Models", "Models")):
        dump(f + ".json", {k: []})
    dump("SSFLogic.json", dict(EffectSlots=[], PhysicsHeaders=[], Functions=[], EffectHeaders=[]))
    r = c.report
    dump("ConfigTricky.ssx", dict(Game=2, Version=3, LevelName=r["title"], Author="", LevelVersion="0.1", Difficulty=r["difficulty"],
                                  Location="Geilo, Norway", Vertical=f"{r['drop_m']} m", Length=f"{r['length_m']} m",
                                  Description="Built from real Geilo terrain", BBox=[[0, 0, 0], [0, 0, 0]]))
    for t in sorted({p["tex"] for p in c.patches}):
        shutil.copy(ROOT / "textures" / f"{t}.png", out / "Textures")
    Image.new("RGB", (128, 128), (255, 255, 255)).save(out / "Lightmaps" / "0000.png")
    for d in ("Meshes", "Collision", "Skybox/Textures", "Skybox/Meshes"):
        (out / d / ".gitkeep").touch()
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / f"{key}.json").write_text(json.dumps(r, indent=1))
    print(f"exported {key}: {len(c.patches)} patches, {len(c.rails)} rails")


if __name__ == "__main__":
    for k in sys.argv[1:] or AREAS:
        export(k)
