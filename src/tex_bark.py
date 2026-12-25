"""Procedural oak bark: macro tile (0.8 x 1.6 m) and micro tile (0.1 x 0.1 m). Height drives real geometry."""
import numpy as np, cv2, sys, os
from noise import *
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
C = lambda *c: np.array(c, np.float32)

def macro(H=4096, W=2048, SY=1.6, SX=0.8):
    h, w = H // 2, W // 2                                        # structure at half res, detail at full res
    wx = fbm(h, w, SY, SX, .30, 1, 2.6) * .016 + fbm(h, w, SY, SX, .06, 2, 2.4) * .0032
    wy = fbm(h, w, SY, SX, .25, 3, 2.4) * .020
    px = SX / w
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    n = band(h, w, SY, SX, 1 / .043, .42, 1 / .30, 4)            # interlacing vertical ridges
    n = sample(n, Y + wy / px, X + wx / px)
    n += .30 * fbm(h, w, SY, SX, .05, 5, 2.2)
    ridge = sstep(-1.25, .10, n)
    F1, F2, cid, off = voronoi(h, w, SY, SX, .085, .040, 6, (wy * 1.2, wx * 1.3 + .002 * fbm(h, w, SY, SX, .02, 7)))
    e = F2 - F1
    crack = 1 - sstep(.01, .16, e + .05 * fbm(h, w, SY, SX, .012, 8))
    r = np.random.default_rng(9); m = cid.max() + 1
    tilt = r.normal(0, .055, (m, 2)); lift = r.normal(0, .0016, m)
    brk = (1 - sstep(.0, .11, e + .05 * fbm(h, w, SY, SX, .012, 8))) * sstep(-.6, .5, fbm(h, w, SY, SX, .10, 41, 2.0))   # cross fissures cut the ridges into plates
    plate = lift[cid] + off[..., 0] * tilt[cid, 0] + off[..., 1] * tilt[cid, 1] * 2.2
    G1, G2, gid, goff = voronoi(h, w, SY, SX, .022, .013, 10, (wy * .6, wx * .9 + .0025 * fbm(h, w, SY, SX, .015, 11)))
    scale_e = G2 - G1
    lift2 = r.normal(0, .00055, gid.max() + 1); t2 = r.normal(0, .06, (gid.max() + 1, 2))
    scales = lift2[gid] + (goff * t2[gid]).sum(-1)
    base = ridge * .0125 + (plate - crack * .0034 - brk * .0052) * (.25 + .75 * ridge) + (scales - .0007 * (1 - sstep(0, .14, scale_e))) * ridge
    up = lambda a: cv2.resize(np.pad(a.astype(np.float32), 4, mode='wrap'), (W + 16, H + 16), interpolation=cv2.INTER_CUBIC)[8:-8, 8:-8]
    B = up(base); R = np.clip(up(ridge), 0, 1); K = np.clip(up(crack), 0, 1); PID = up(r.random(m)[cid].astype(np.float32))
    fib = fbm(H, W, SY, SX, .006, 12, 1.7, aniso=9)              # vertical fibres
    gra = fbm(H, W, SY, SX, .003, 13, 1.3)
    flk = fbm(H, W, SY, SX, .020, 14, 1.9, aniso=2.5)
    hgt = B + fib * .00042 * (.5 + .5 * R) + gra * .00020 + np.abs(flk) * .0006 * R
    # colour follows form: dark damp fissures, weathered grey crests, worn edges
    cav = hgt - wrapblur(hgt, 14); cav2 = hgt - wrapblur(hgt, 45)
    t = np.clip(sstep(.000, .0125, hgt) * .8 + cav2 * 42 + .1, 0, 1)
    tone = fbm(H, W, SY, SX, .25, 15, 2.2); tone2 = fbm(H, W, SY, SX, .04, 16, 1.8)
    deep, mid, top = C(.062, .040, .026), C(.108, .075, .052), C(.172, .142, .112)
    col = lerp(lerp(deep[None, None], mid[None, None], sstep(0, .5, t)), top[None, None], sstep(.42, 1.0, t))
    grey = col.mean(-1, keepdims=True) * C(1.06, 1.0, .92)
    col = lerp(col, grey, np.clip(.45 + .32 * tone, 0, .9))
    col = col * (1 + .16 * tone2 + .10 * gra + .13 * fib + .24 * (PID - .5) + np.clip(cav * 300, -.38, .40))[..., None]
    red = sstep(.9, 2.0, fbm(H, W, SY, SX, .05, 17, 1.9)) * R
    col = lerp(col, col * C(1.32, .97, .74), .45 * red)
    # algae film + crustose lichen
    alg = sstep(.1, 1.6, fbm(H, W, SY, SX, .35, 18, 2.4) + .5 * tone2) * (.35 + .65 * R)
    col = lerp(col, col * C(.72, 1.08, .42) + C(.004, .014, .0), .62 * alg)
    lf = fbm(H, W, SY, SX, .045, 19, 2.1) + .55 * fbm(H, W, SY, SX, .20, 20, 2.0) + .16 * fbm(H, W, SY, SX, .004, 21, 1.2)
    lich = sstep(1.36, 1.52, lf) * sstep(.25, .65, R)
    lcol = C(.27, .305, .225) * (1 + .17 * gra + .22 * fbm(H, W, SY, SX, .008, 22, 1.3))[..., None]
    col = lerp(col, lcol, .88 * lich); hgt = hgt + lich * (.00055 + .0004 * np.clip(gra, -1, 2))
    y2 = sstep(2.35, 2.5, fbm(H, W, SY, SX, .022, 23, 1.9)) * sstep(.4, .8, R)
    col = lerp(col, C(.42, .27, .035)[None, None] * (1 + .2 * gra)[..., None], .55 * y2)
    return np.clip(hgt - hgt.min(), 0, None), np.clip(col, .004, .8)

def micro(N=1024, S=.1):
    fib = fbm(N, N, S, S, .0035, 31, 1.6, aniso=7); gr = fbm(N, N, S, S, .0011, 32, 1.2); lo = fbm(N, N, S, S, .02, 33, 2)
    wy = .0016 * fbm(N, N, S, S, .01, 34); wx = .0010 * fbm(N, N, S, S, .008, 35)
    F1, F2, cid, _ = voronoi(N, N, S, S, .0048, .0021, 36, (wy, wx)); e = sstep(0, .22, F2 - F1)
    pl = np.random.default_rng(37).random(cid.max() + 1)[cid]
    hh = .00016 * fib + .00007 * gr + .00016 * e + .00020 * pl + .0001 * lo
    v = 1 + .15 * fib + .10 * gr + .22 * (pl - .5) + .30 * (e - .7) + .08 * lo
    return hh - hh.min(), np.clip(v, .3, 1.9)

if __name__ == '__main__':
    from concurrent.futures import ThreadPoolExecutor
    png_fast = [cv2.IMWRITE_PNG_COMPRESSION, 1]
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_mac = ex.submit(macro)
        f_mic = ex.submit(micro)
        hgt, col = f_mac.result()
        mh, mv = f_mic.result()
    res = hgt - wrapblur(hgt, 5.0)                              # sub-geometry relief for bump
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(np.save, f'{OUT}/bark_h.npy', hgt.astype(np.float32)),
            ex.submit(cv2.imwrite, f'{OUT}/bark_full.png', np.clip(hgt / .04 * 65535, 0, 65535).astype(np.uint16), png_fast),
            ex.submit(cv2.imwrite, f'{OUT}/bark_bump.png', np.clip((res / .004 + .5) * 65535, 0, 65535).astype(np.uint16), png_fast),
            ex.submit(cv2.imwrite, f'{OUT}/bark_col.png', (srgb(col)[..., ::-1] * 255 + .5).astype(np.uint8), png_fast),
            ex.submit(cv2.imwrite, f'{OUT}/bark_micro_h.png', np.clip(mh / mh.max() * 65535, 0, 65535).astype(np.uint16), png_fast),
            ex.submit(cv2.imwrite, f'{OUT}/bark_micro_v.png', (np.clip(mv / 2, 0, 1) * 255).astype(np.uint8), png_fast),
        ]
        for f in futs: f.result()
    print('height range (mm)', hgt.max() * 1e3, 'mean', hgt.mean() * 1e3, 'micro (mm)', mh.max() * 1e3, 'albedo', col.mean((0, 1)))
    if os.environ.get('SQUIRREL_PREVIEW') == '1' or '--preview' in sys.argv:
        gy, gx = np.gradient(hgt, 1.6 / 4096)
        nz = 1 / np.sqrt(1 + gx ** 2 + gy ** 2); L = np.array([-.55, -.35, .75]); L /= np.linalg.norm(L)
        sh = np.clip((-gx * L[0] - gy * L[1] + L[2]) * nz, 0, 1)
        pv = srgb(np.clip(col * (sh * 2.6 + .25)[..., None], 0, 1))
        a = cv2.resize((pv * 255).astype(np.uint8), (512, 1024), interpolation=cv2.INTER_AREA)
        b = (pv[1000:2024, 500:1524] * 255).astype(np.uint8)
        cv2.imwrite(f'{OUT}/_prev_bark.png', np.hstack([a, b])[..., ::-1], png_fast)
