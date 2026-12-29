"""Download the source data: LiDAR terrain (Kartverket) and pistes/lifts (OpenStreetMap).

Results are cached in ../source, so this only needs re-running to change an area.
"""
import io, json, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
from pyproj import Transformer

from areas import AREAS, BACKDROP, CELL

SRC = Path(__file__).resolve().parent.parent / "source"
UA = {"User-Agent": "terrain-script/1.0"}
WCS = "https://wcs.geonorge.no/skwms1/wcs.hoyde-dtm-nhm-25833"
OVERPASS = ["https://overpass-api.de/api/interpreter",
            "https://overpass.private.coffee/api/interpreter",
            "https://overpass.kumi.systems/api/interpreter"]
QUERY = """[out:json][timeout:90];(way["piste:type"](60.47,8.05,60.60,8.32);
way["aerialway"](60.47,8.05,60.60,8.32););out geom;"""


def utm_bounds(area):
    s, w, n, e = area["bbox"]
    x, y = Transformer.from_crs(4326, 25833, always_xy=True).transform([w, e, w, e], [s, s, n, n])
    r = lambda v: int(round(v / 64.0) * 64)
    return r(min(x)), r(min(y)), r(max(x)), r(max(y))


def get_coverage(x0, y0, x1, y1, cell):
    """Heights on grid nodes, first row = south. Half a cell of margin puts pixel centres on nodes."""
    h, nx, ny = cell / 2, (x1 - x0) // cell + 1, (y1 - y0) // cell + 1
    q = dict(service="WCS", version="1.0.0", request="GetCoverage", coverage="nhm_dtm_topo_25833",
             crs="EPSG:25833", bbox=f"{x0-h},{y0-h},{x1+h},{y1+h}", width=nx, height=ny, format="GeoTIFF")
    req = urllib.request.Request(WCS + "?" + urllib.parse.urlencode(q), headers=UA)
    z = tifffile.imread(io.BytesIO(urllib.request.urlopen(req, timeout=110).read())).astype("f4")[::-1]
    assert z.shape == (ny, nx) and z.min() > 300 and z.max() < 2500, (z.shape, z.min(), z.max())
    return z


def save(name, z, x0, y0, cell):
    np.savez_compressed(SRC / f"{name}_dem.npz", z=(z * 100).round().astype("i4"), origin=(x0, y0), cell=cell)
    return f"{name}: {z.shape[1]}x{z.shape[0]} @ {cell} m, {z.min():.0f}-{z.max():.0f} m"


def fetch_dem(item):
    name, area = item
    x0, y0, x1, y1 = utm_bounds(area)
    return save(name, get_coverage(x0, y0, x1, y1, CELL), x0, y0, CELL)


def fetch_backdrop():
    lat, lon = BACKDROP["center"]
    x, y = Transformer.from_crs(4326, 25833, always_xy=True).transform(lon, lat)
    r, c = BACKDROP["radius"], BACKDROP["cell"]
    x0, y0 = int(round(x / 64) * 64) - r, int(round(y / 64) * 64) - r
    return save("backdrop", get_coverage(x0, y0, x0 + 2 * r, y0 + 2 * r, c), x0, y0, c)


def fetch_osm():
    body = urllib.parse.urlencode({"data": QUERY}).encode()
    for host in OVERPASS:
        try:
            raw = urllib.request.urlopen(urllib.request.Request(host, body, UA), timeout=100).read()
            json.loads(raw)
            (SRC / "geilo_osm.json").write_bytes(raw)
            return
        except Exception as e:
            print(host, e, file=sys.stderr)
    raise SystemExit("all Overpass servers failed; try again later")


if __name__ == "__main__":
    SRC.mkdir(exist_ok=True)
    if not (SRC / "geilo_osm.json").exists():
        fetch_osm()
    with ThreadPoolExecutor(4) as ex:
        for line in ex.map(fetch_dem, AREAS.items()):
            print(line)
    print(fetch_backdrop())
