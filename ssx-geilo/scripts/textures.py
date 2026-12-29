"""Small tileable textures, sized for a PS2-era game (256x256, no photo sources)."""
from pathlib import Path

import numpy as np
from PIL import Image

N = 256


def noise(seed, lo, hi):
    """Seamless noise containing `lo`..`hi` cycles per tile, scaled to about -1..1."""
    r = np.random.default_rng(seed)
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(N, 1 / N), np.fft.fftfreq(N, 1 / N)))
    a = np.fft.ifft2(np.fft.fft2(r.normal(size=(N, N))) * ((f >= lo) & (f <= hi))).real
    return a / np.abs(a).max()


def snow(seed, base, grain, drift):
    v = grain * noise(seed, 40, 128) + drift * noise(seed + 1, 1, 8)
    return np.array(base, float) + v[..., None] * np.array([1.0, .9, .7])


def make(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    x, y = np.meshgrid(np.arange(N) / N, np.arange(N) / N)
    t = {}
    ridge = np.sin(2 * np.pi * 32 * x)
    t["snow_groomed"] = snow(1, (226, 234, 246), 7, 5) + (ridge * 9)[..., None] * np.array([1, .85, .5])
    t["snow_soft"] = snow(5, (229, 236, 247), 10, 9)
    t["snow_powder"] = snow(9, (236, 241, 250), 6, 12)
    ice = snow(13, (182, 212, 238), 4, 14)
    crack = np.abs(noise(15, 2, 9)) < .012
    ice[crack] += 26
    t["ice"] = ice
    deck = snow(17, (222, 231, 245), 6, 4)
    dye = (np.abs(x - .5) > .47) | (np.abs((y * 2) % 1 - .5) < .05)     # blue dye lines, as on real park jumps
    deck[dye] = deck[dye] * .35 + np.array([28, 92, 200]) * .65
    t["kicker_deck"] = deck
    g = noise(21, 3, 60)
    t["scrub"] = np.array([112, 100, 92.0]) + g[..., None] * 46 + (noise(23, 6, 30) > .22)[..., None] * 70
    for k, a in t.items():
        Image.fromarray(np.clip(a, 0, 255).astype("u1")).save(out / f"{k}.png", optimize=True)
    return sorted(t)


if __name__ == "__main__":
    print(make(Path(__file__).resolve().parent.parent / "textures"))
