"""Tree species, leafy twigs and saplings grown by a recursive branching model."""
import numpy as np, sys
from scipy.interpolate import PchipInterpolator, CubicSpline
from meshlib import *
OUT = sys.argv[1]; WHAT = sys.argv[2:]

def grow(p, d, L, r0, r1, seg, wander, trop, rng):
    n = max(3, int(L / seg)); P = [np.array(p, float)]; d = norm(np.array(d, float))
    for i in range(n):
        d = norm(d + rng.normal(0, wander, 3) + np.array(trop) * (seg)); P.append(P[-1] + d * (L / n))
    P = np.array(P); q = np.linspace(0, 1, len(P)); return P, r0 + (r1 - r0) * q ** .85

def side(d, ang, az, rng):
    d = norm(d); a = norm(np.cross(d, [0.31, .2, .93])); b = np.cross(d, a)
    return norm(d * np.cos(ang) + (a * np.cos(az) + b * np.sin(az)) * np.sin(ang))

def fine(S, seed, step=.022):
    """The same shoots drawn for a closer look: every limb runs on into the shoot at its tip in an arc, with buds and small crooks."""
    g = np.random.default_rng(seed); nxt = {s[-1]: i for i, s in enumerate(S) if s[-1] is not None}; W = []
    for i, (p, r, m, vs, us, tip) in enumerate(S):
        if tip is not None: continue
        while i in nxt:
            i = nxt[i]; q, w = S[i][:2]; t = np.linspace(0, 1, 9)[:, None]
            p = np.concatenate([p[:-2], (1 - t) ** 2 * p[-2] + 2 * t * (1 - t) * p[-1] + t * t * q[1], q[2:]]); r = np.concatenate([r[:-2], r[-2] + (w[1] - r[-2]) * t[:, 0], w[2:]])
        u = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]); x = np.linspace(0, u[-1], max(5, int(u[-1] / step))); a = np.interp(x, u, r)
        def rough(gap, k): q = np.arange(-1, u[-1] / gap + 3) * gap; return CubicSpline(q, g.normal(0, 1, (len(q), k)))(x)
        W.append(tube(PchipInterpolator(u, p, axis=0)(x) + rough(.065 if m < 9 else .19, 3) * np.minimum(.42 * a, .0036)[:, None], a + np.minimum(.13 * a, .0008) * np.clip(rough(.03, 1)[:, 0], -1, 2.4), m, vs, us))
    return merge(W)

def tree(seed, H=17, r=.26, crown=6.0, prim=26, plen=(2.4, 4.4), sec=9, slen=(.7, 1.5), tw=6, tlen=(.25, .5), nl=14, leaf_size=.125, rise=.55, tpl=None, cells=(0, 1, 2, 3), cw=(.5, .3, .15, .05), droop=0.0, lean=.012):
    g = np.random.default_rng(seed); S = []; LP, LA, LN = [], [], []
    def shoot(p, r, m, vs, us, tip=None): S.append((p, r, m, vs, us, tip)); return len(S) - 1
    P, R = grow([0, 0, -.3], [g.normal(0, .03), g.normal(0, .03), 1], H, r, r * .16, .55, lean, (0, 0, .06), g)
    R = R * (1 + .55 * np.exp(-np.clip(P[:, 2], 0, None) / .35)); shoot(P, R, 18, 1 / 1.6, 2)
    az = g.uniform(0, 6.28)
    zs = np.sort(g.uniform(crown ** .5, (H * .985) ** .5, prim) ** 2)
    for z in zs:
        i = np.clip(np.searchsorted(P[:, 2], z), 1, len(P) - 1); az += 2.4 + g.normal(0, .35)
        q = (z - crown) / (H - crown); L = g.uniform(*plen) * (1 - .62 * q ** 1.6) * (1 if q > .08 else .75)
        a = np.radians(g.uniform(58, 82) - 28 * q)
        p1, r1 = grow(P[i], side(P[i] - P[i - 1], a, az, g), L, R[i] * .42 + .006, .006, .22, .10, (0, 0, rise * .35 - droop), g)
        i1 = shoot(p1, r1, 8, 1 / 1.6, 1); k = len(p1); az2 = g.uniform(0, 6.28)
        for f in np.linspace(.22, 1.0, max(3, int(sec * L / plen[1]))):
            j = min(k - 1, max(1, int(f * (k - 1)))); az2 += 2.4 + g.normal(0, .4)
            d2 = side(p1[j] - p1[j - 1], np.radians(g.uniform(32, 62)), az2, g); d2 = norm(d2 * [1, 1, .6] + [0, 0, .05 - droop * .4])
            p2, r2 = grow(p1[j], d2, g.uniform(*slen) * (1.1 - .45 * f), r1[j] * .55 + .0015, .0022, .13, .15, (0, 0, .25 - droop), g)
            i2 = shoot(p2, r2, 5, 1 / 1.6, 1, i1 if j == k - 1 else None); k2 = len(p2); az3 = g.uniform(0, 6.28)
            for f3 in np.linspace(.25, 1, tw):
                j3 = min(k2 - 1, max(1, int(f3 * (k2 - 1)))); az3 += 2.4
                d3 = side(p2[j3] - p2[j3 - 1], np.radians(g.uniform(25, 60)), az3, g); d3 = norm(d3 * [1, 1, .55])
                p3, r3 = grow(p2[j3], d3, g.uniform(*tlen), .0022, .0011, .10, .16, (0, 0, .2 - droop), g)
                shoot(p3, r3, 3, 1, 1, i2 if j3 == k2 - 1 else None); m = len(p3)
                u = 1 - g.random(nl) ** 1.7 * .85; pos = np.stack([np.interp(u * (m - 1), np.arange(m), p3[:, c]) for c in range(3)], 1)
                o = g.normal(0, 1, (nl, 3)); LP.append(pos); LA.append(d3 * .55 + o * .62 + [0, 0, -.18]); LN.append(np.array([0, 0, 1.]) + g.normal(0, .42, (nl, 3)))
    LP, LA, LN = map(np.concatenate, (LP, LA, LN)); n = len(LP)
    t = tpl if tpl is not None else leaf(0, 0, 6, 2, .22, .5, .25, .15, 0, petiole=False)
    lv = place_leaves(t, LP + norm(LA) * .012, LA, LN, leaf_size * g.uniform(.72, 1.2, n), g.random(n), g.choice(cells, n, p=cw))
    return merge([tube(*s[:5]) for s in S]), lv, S

def spray(seed, L=.42, n2=6, nl=6, size=.105, cells=(0, 1, 2), cw=(.6, .25, .15), curved=.12):
    """Close-up leafy shoot: leaves in terminal whorls, detailed curled blades."""
    g = np.random.default_rng(seed); W, LV = [], []
    P, R = grow([0, 0, 0], [1, 0, .15], L, .0042, .0016, .02, .05, (0, 0, curved * 3), g); W.append(tube(P, R, 7, 6, 1)); ends = [(P, 1.0)]
    az = g.uniform(0, 6)
    for f in np.linspace(.25, .92, n2):
        j = int(f * (len(P) - 1)); az += 2.4 + g.normal(0, .3)
        d = norm(side(P[j] - P[j - 1], np.radians(g.uniform(35, 60)), az, g) * [1, 1, .5])
        p, r = grow(P[j], d, L * g.uniform(.25, .48) * (1.15 - .5 * f), .0026, .0012, .015, .07, (0, 0, .5), g); W.append(tube(p, r, 6, 6, 1)); ends.append((p, .8))
    for p, k in ends:
        d = norm(p[-1] - p[-4]); a = norm(np.cross(d, [0, 0, 1])); b = np.cross(a, d)
        for i in range(nl + g.integers(0, 3)):
            u = 1 - .30 * max(0, i - 4) / nl * g.uniform(.6, 1.2); j = max(1, int(u * (len(p) - 1))); th = i * 2.4 + g.uniform(-.3, .3)
            o = a * np.cos(th) + b * np.sin(th) * .55; ax = norm(d * g.uniform(.25, .8) + o * .95 + [0, 0, -.12]); nr = np.array([0, 0, 1.]) + d * -.15 + g.normal(0, .28, 3)
            m = leaf(int(g.integers(0, 8)), 0, 48, 8, g.uniform(.10, .32), g.uniform(-.15, .75), g.uniform(-.1, .35), g.uniform(-.4, .4), g.uniform(.01, .03), int(g.integers(1e6)))
            c = int(g.choice(cells, p=cw))
            LV.append(place_leaves(m, p[j][None] + ax * size * .12, ax[None], nr[None], np.array([size * k * g.uniform(.72, 1.18)]), np.array([g.random()]), np.array([c])))
    return merge(W), merge(LV)

far = leaf(0, 0, 4, 2, .22, .5, .25, .15, 0, petiole=False)
JOBS = dict(
    oakA=lambda: tree(11, sec=13, tw=8, nl=18, tpl=far), oakB=lambda: tree(23, H=19, r=.31, crown=7.5, prim=28, plen=(2.6, 4.8), sec=13, tw=8, nl=18, tpl=far, cells=(0, 1, 2, 3), cw=(.38, .22, .28, .12)),
    oakC=lambda: tree(37, H=15, r=.20, crown=4.5, prim=24, plen=(2.0, 3.6), sec=12, tw=8, nl=18, tpl=far, cells=(0, 2, 3, 4), cw=(.30, .34, .26, .10)),
    under=lambda: tree(41, H=7.0, r=.055, crown=1.4, prim=22, plen=(1.3, 2.3), sec=8, slen=(.4, .9), tw=5, tlen=(.15, .32), nl=9, leaf_size=.092, rise=.15, cells=(0, 2, 3), cw=(.55, .35, .10), lean=.03),
    under2=lambda: tree(43, H=4.2, r=.030, crown=.7, prim=17, plen=(.8, 1.5), sec=7, slen=(.3, .6), tw=4, tlen=(.12, .25), nl=8, leaf_size=.085, rise=.15, cells=(0, 2, 3), cw=(.45, .40, .15), lean=.04))
near = leaf(3, 0, 24, 4, .20, .55, .22, .2, .02, 5, petiole=True)
JOBS.update({f'br{i}': (lambda i=i: tree(80 + i, H=1.9 + .35 * i, r=.017, crown=.22, prim=13 + 2 * i, plen=(.45, .95), sec=5, slen=(.18, .42), tw=4, tlen=(.07, .16), nl=7, leaf_size=.108, rise=.25, tpl=near, cells=(0, 1, 2, 3), cw=[(.55, .25, .17, .03), (.40, .15, .33, .12), (.62, .28, .10, .0)][i], lean=.05)) for i in range(3)})
def _run_job(args):
    out, w = args
    if w == 'sprays':
        parts = {}
        for i in range(6):
            a, b = spray(60 + i, L=.34 + .05 * (i % 4), n2=5 + i % 3, cells=(0, 1, 2, 3), cw=(.52, .18, .22, .08) if i < 4 else (.15, .1, .4, .35)); parts[f'w{i}'] = a; parts[f'l{i}'] = b
        save(f'{out}/sprays.npz', **parts)
    else:
        a, b, S = JOBS[w](); save(f'{out}/{w}.npz', wood=a, leaf=b, **(dict(fine=fine(S, 900)) if w[:2] in ('un', 'br') else {}))

if __name__ == '__main__':
    import os
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(OUT, exist_ok=True)
    if len(WHAT) > 1:
        with ProcessPoolExecutor(max_workers=min(4, len(WHAT), os.cpu_count() or 2)) as ex:
            list(ex.map(_run_job, [(OUT, w) for w in WHAT]))
    else:
        for w in WHAT: _run_job((OUT, w))
