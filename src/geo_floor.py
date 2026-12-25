"""Forest-floor kit at squirrel scale."""
import numpy as np, sys
from meshlib import *
from noise import fbm, sample, sstep
from world import *
TEX, OUT = sys.argv[1], sys.argv[2]; WHAT = sys.argv[3:]

def ground():
    H = np.load(f'{TEX}/humus_h.npy'); H = H - H.mean()
    def mk(x, y, k):
        X, Y = np.meshgrid(x, y, indexing='ij'); z = ground_z(X, Y)
        z = z + k * sample(H, (Y % 1) * H.shape[0], (X % 1) * H.shape[1]) * 1.4
        return dict(v=np.stack([X, Y, z], -1).reshape(-1, 3), f=grid_faces(len(x), len(y))[:, ::-1], uv=np.stack([X, Y], -1).reshape(-1, 2), c=np.zeros(X.size))
    e = np.concatenate([-np.geomspace(210, 5.05, 90), np.linspace(-5, 5, 201), np.geomspace(5.05, 210, 90)])
    far = mk(e, e, 0); c = far['v'][far['f']].mean(1); far['f'] = far['f'][~((c[:, 0] > -.35) & (c[:, 0] < 4.35) & (c[:, 1] > -.75) & (c[:, 1] < 3.45))]
    far['v'][:, 2] -= .004
    save(f'{OUT}/ground.npz', near=mk(np.arange(-.45, 4.45, .0055), np.arange(-.85, 3.55, .0055), 1.0), far=far)

def litter():
    parts = {}; g = np.random.default_rng(5); i = 0
    for cell, n in ((2, 2), (3, 3), (4, 6), (5, 7), (6, 5), (7, 4)):
        for k in range(n):
            dry = cell >= 4
            parts[f'L{i:02d}'] = leaf(int(g.integers(0, 8)), cell, 72, 12, g.uniform(.05, .35), g.uniform(-1.3, 1.5) if dry else g.uniform(-.4, .7), g.uniform(-.9, 1.25) if dry else g.uniform(-.2, .5), g.uniform(-1.1, 1.1) if dry else g.uniform(-.4, .4), g.uniform(.02, .06) if dry else .02, int(g.integers(1e6)), tint=g.random()); i += 1
    save(f'{OUT}/litter.npz', **parts)
    # merged carpet tiles for the middle distance (T), and a finely cut twin of each (H) for the ones close to the squirrel's ground route
    T = {}
    for q in range(3):
        n = 620; lo, hi = [], []; pos = np.concatenate([g.uniform(-.75, .75, (n, 2)), np.zeros((n, 1))], 1)
        cl = g.choice([2, 3, 4, 5, 6, 7], n, p=[.04, .09, .25, .30, .17, .15]); pick = g.integers(0, 4, n)
        for v in range(4):
            m = pick == v; k = m.sum(); a = g.uniform(0, 6.28, k); sz = g.uniform(.075, .125, k)
            nr = np.array([0, 0, 1.]) + g.normal(0, .38, (k, 3)); p = pos[m]; p[:, 2] = g.uniform(.002, .03, k)
            shape = (.2, [-.9, .8, .3, 1.3][v], [.8, -.5, .9, .2][v], .4, .03, v); at = (p, np.stack([np.cos(a), np.sin(a), 0 * a], 1), nr, sz, g.random(k), cl[m])
            for ms, r, c in ((lo, 5, 2), (hi, 44, 8)): ms.append(place_leaves(leaf(v, 0, r, c, *shape, petiole=False), *at))
        T[f'T{q}'] = merge(lo); T[f'H{q}'] = merge(hi)
    save(f'{OUT}/carpet.npz', **T)

def fern():
    parts = {}
    for q in range(4):
        g = np.random.default_rng(70 + q); n = 40; f = np.linspace(0, 1, n); th = np.radians(8 + (92 + 14 * q) * f ** 1.25); d = np.stack([np.sin(th), .10 * np.sin(3 * f + q) * f, np.cos(th)], -1)
        P = np.cumsum(d, 0) / n; ms = [tube(P, np.linspace(.0052, .0008, n), 5, 4)]; uvc = LS.atlas_uv(np.array(.55), np.array(.06), 0)
        T, N, B = frames(P, (0, 1, 0)); V, F, UV, Cc = [], [], [], []; o = 0
        for fi in np.linspace(.17, .985, 30):
            j = fi * (n - 1); j0 = int(j); c = P[j0] + (P[min(j0 + 1, n - 1)] - P[j0]) * (j - j0); t = T[j0]
            u = (fi - .17) / .83; Lp = .235 * (np.sin(np.pi * (.17 + .83 * u) ** .80)) ** .8 * (1 - u * .18) + .004
            nup = norm(np.cross(t, [0, 1, 0])); nup = nup if nup[2] >= 0 or t[2] < 0 else -nup
            for sd in (1, -1):
                ax = norm(np.array([0, sd, 0.]) + t * (.22 + .5 * u) + g.normal(0, .05, 3)); m = max(4, int(17 * Lp / .235)); q2 = np.linspace(.05, 1, m); drp = -.22 * Lp
                C0 = c + ax * (q2 * Lp)[:, None] + nup * (drp * q2 ** 2)[:, None]; tint = g.random(); lat = norm(np.cross(ax, nup))
                wl = Lp * .185 * (1 - q2 ** 2.2 * .85) + .0012; hw = Lp / m * .47
                for s2 in (1, -1):
                    dirv = norm(lat * s2 + ax * .32); tip = C0 + dirv * wl[:, None] - nup * (.18 * wl)[:, None]; mid = C0 + dirv * (.62 * wl)[:, None]
                    quad = np.stack([C0 - ax * hw * .9, mid - ax * hw * 1.02, tip + ax * hw * .1, C0 + ax * hw * .95 + dirv * (.35 * wl)[:, None]], 1)
                    V.append(quad.reshape(-1, 3)); F.append(np.arange(4 * m).reshape(-1, 4) + o); o += 4 * m
                    UV.append(np.tile(np.array([[0, 0], [.012, .004], [.02, .012], [.008, .014]]) + np.array(uvc), (m, 1))); Cc.append(np.full(4 * m, tint))
        ms.append(dict(v=np.concatenate(V), f=np.concatenate(F), uv=np.concatenate(UV), c=np.concatenate(Cc))); ms[0]['uv'][:] = uvc
        parts[f'F{q}'] = merge(ms)
    save(f'{OUT}/fern.npz', **parts)

def sorrel():
    parts = {}
    for q in range(5):
        g = np.random.default_rng(90 + q); h = g.uniform(.045, .080); b = g.uniform(-.02, .02, 2); s = np.linspace(0, 1, 9); P = np.stack([b[0] * s ** 1.6, b[1] * s ** 1.6, h * s], -1)
        ms = [tube(P, np.linspace(.0009, .0006, 9), 5, 1)]; ms[0]['c'][:] = 1.5; a0 = g.uniform(0, 6)
        for k in range(3):
            t, w = np.meshgrid(np.linspace(0, 1, 8), np.linspace(-1, 1, 7), indexing='ij'); R = .0135 * g.uniform(.85, 1.15)
            half = (.10 + .92 * t ** .85) * np.sqrt(np.clip(1 - (np.clip(t - .55, 0, 1) / .62) ** 2, 0, 1)); x = R * (t * 1.18 - .20 * (1 - np.abs(w)) ** 2 * t ** 3); y = R * w * half
            z = .42 * np.abs(y) - x * g.uniform(.25, .75) - 9 * x ** 2; m = dict(v=np.stack([x + .0006, y, z], -1).reshape(-1, 3), f=grid_faces(8, 7), uv=np.stack([t, w * .5 + .5], -1).reshape(-1, 2), c=np.full(56, g.random() * .8))
            ms.append(xform(m, rot([0, 0, 1], a0 + k * 2.094 + g.normal(0, .08)), P[-1]))
        parts[f'S{q}'] = merge(ms)
    save(f'{OUT}/sorrel.npz', **parts)

def moss():
    parts = {}
    for q in range(5):
        g = np.random.default_rng(120 + q); V, UV, Cc = [], [], []; ns = 95; nl = 20
        for i in range(ns):
            rr = .0135 * np.sqrt((i + .5) / ns); a = i * 2.39996; b = np.array([rr * np.cos(a), rr * np.sin(a), 0]) + g.normal(0, .0009, 3) * [1, 1, 0]
            L = g.uniform(.0065, .0125) * (1 - .35 * (rr / .0135) ** 2); d = norm(np.array([b[0] * 38, b[1] * 38, 1.0]) + g.normal(0, .22, 3)); bend = g.normal(0, .25, 3)
            s = np.linspace(.12, 1, nl)[:, None]; C0 = b + d * L * s + bend * L * .35 * s ** 2; th = np.arange(nl) * 2.39996 + g.uniform(0, 6); e1 = norm(np.cross(d, [.3, .9, .1])); e2 = np.cross(d, e1)
            o = e1 * np.cos(th)[:, None] + e2 * np.sin(th)[:, None]; up = .55 + 1.6 * s ** 3; ld = norm(o + d * up); w = np.cross(ld, d); w = norm(w); ll = (.0021 * (1.15 - .45 * s)) * g.uniform(.8, 1.2, (nl, 1)); hw = ll * .165
            quad = np.stack([C0, C0 + ld * ll * .45 + w * hw, C0 + ld * ll + d * ll * .15, C0 + ld * ll * .45 - w * hw], 1); V.append(quad.reshape(-1, 3))
            UV.append(np.stack([np.repeat(s[:, 0], 4), np.tile([0, .5, 1, .5], nl)], -1)); Cc.append(np.full(4 * nl, g.random()))
        V = np.concatenate(V); parts[f'M{q}'] = dict(v=V, f=np.arange(len(V)).reshape(-1, 4), uv=np.concatenate(UV), c=np.concatenate(Cc))
    save(f'{OUT}/moss.npz', **parts)

def lathe(prof, m=48, wob=0, seed=0, u=1):
    prof = np.asarray(prof, float); a = np.linspace(0, 2 * np.pi, m, endpoint=False); g = np.random.default_rng(seed)
    w = 1 + wob * (np.sin(2 * a + g.uniform(0, 6)) * .6 + np.sin(3 * a + g.uniform(0, 6)) * .4 + np.sin(5 * a + g.uniform(0, 6)) * .25); r = prof[:, 0:1] * w; k = np.linspace(0, 1, len(prof))
    V = np.stack([r * np.cos(a), r * np.sin(a), np.broadcast_to(prof[:, 1:2], r.shape)], -1); UV = np.stack(np.broadcast_arrays(a / (2 * np.pi) * u, k[:, None]), -1)
    return dict(v=V.reshape(-1, 3), f=grid_faces(len(prof), m, True), uv=UV.reshape(-1, 2), c=np.zeros(r.size))

def smooth(K, n):
    from scipy.interpolate import PchipInterpolator, make_interp_spline
    K = np.array(K, float); d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(K, axis=0), axis=1))]); d /= d[-1]; q = np.linspace(0, 1, n); return np.stack([PchipInterpolator(d, K[:, i])(q) for i in range(2)], -1)

def gills(r0, r1, z0, z1, n, dep, dz=.0):
    ms = []
    for i in range(n):
        a = 2 * np.pi * i / n; s = np.linspace(0, 1, 5)[:, None]; r = r0 + (r1 - r0) * s; z = z0 + (z1 - z0) * s ** 1.6; d = np.array([np.cos(a), np.sin(a), 0]); top = d * r + [0, 0, 1] * z; bot = top - [0, 0, 1] * (dep * np.sin(np.pi * np.clip(s * .86 + .12, 0, 1)) + dz)
        ms.append(dict(v=np.concatenate([top, bot]), f=np.array([[k, k + 1, k + 6, k + 5] for k in range(4)]), uv=np.zeros((10, 2)) + [i / n, .5], c=np.ones(10)))
    return merge(ms)

def shroom():
    parts = {}; g = np.random.default_rng(3)
    for q in range(4):                                            # Mycena: translucent bell caps
        R = [.0125, .0100, .0145, .0085][q]; H = R * [1.0, 1.25, .75, 1.35][q]; h = [.052, .043, .060, .034][q]
        cap = lathe(smooth([[1e-5, H * 1.02], [R * .20, H * 1.0], [R * .55, H * .74], [R * .86, H * .33], [R, .0002], [R * .965, -.0002], [R * .80, H * .27], [R * .45, H * .62], [R * .1, H * .82]], 46), 72, .03, q)
        a = cap['uv'][:, 0] * 2 * np.pi; k = np.clip((np.hypot(cap['v'][:, 0], cap['v'][:, 1]) / R - .35) / .65, 0, 1); cap['v'][:, 2] -= .00028 * k * (np.cos(a * 30) * .5 + .5); cap['c'] = np.clip(1 - np.hypot(cap['v'][:, 0], cap['v'][:, 1]) / R, 0, 1)
        s = np.linspace(0, 1, 16); b = g.uniform(-.010, .010, 2); P = np.stack([b[0] * np.sin(s * 2.2), b[1] * np.sin(s * 2.0), h * s], -1); st = tube(P, .0010 + .0005 * (1 - s) ** 2, 10, 1); st['c'] = np.repeat(s, 10); T = norm(P[-1] - P[-2] + [0, 0, .0])
        ax = np.cross([0, 0, 1], T); an = np.arcsin(np.clip(np.linalg.norm(ax), 0, 1)); Rm = rot(ax if np.linalg.norm(ax) > 1e-6 else [1, 0, 0], an + g.uniform(-.1, .1)); off = P[-1] - T * H * .72
        parts[f'mycap{q}'] = xform(cap, Rm, off); parts[f'mygill{q}'] = xform(gills(.0009, R * .955, H * .74, H * .03, 30, H * .16), Rm, off); parts[f'mystem{q}'] = st
    R = .046; cap = lathe(smooth([[1e-5, .036], [R * .45, .0325], [R * .82, .019], [R * 1.0, .0035], [R * .985, -.002], [R * .9, -.0045], [R * .5, -.006], [R * .28, -.003]], 80), 128, .035, 9)
    parts['bcap'] = cap; s = np.linspace(0, 1, 40); parts['bstem'] = lathe(np.stack([.0125 + .0095 * np.exp(-((s - .18) / .28) ** 2) + .001 * s, -.074 + .074 * s], -1), 64, .03, 4)
    R = .040; cap = lathe(smooth([[1e-5, .021], [R * .45, .0185], [R * .85, .009], [R, .0005], [R * .985, -.0012], [R * .8, .003], [R * .3, .010]], 60), 128, .02, 6); parts['acap'] = cap
    parts['agill'] = gills(.006, R * .97, .0085, .0005, 90, .0055); s = np.linspace(0, 1, 40)
    parts['astem'] = lathe(np.stack([.0066 + .0052 * np.exp(-(s / .16) ** 2) + .0009 * np.sin(s * 60) * np.exp(-(s / .2) ** 2) + .010 * np.exp(-((s - .74) / .012) ** 2), -.082 + .092 * s], -1), 48, .03, 8)
    w = []; n = 0
    from scipy.interpolate import interp1d
    pr = smooth([[1e-5, .021], [R * .45, .0185], [R * .85, .009], [R, .0005]], 60)
    pr_fn = interp1d(pr[:, 0], pr[:, 1], bounds_error=False, fill_value='extrapolate')
    for i in range(300):
        a = i * 2.39996; r = R * np.sqrt((i + .5) / 300) * .97
        if g.random() < .45: continue
        z = pr_fn(r); sz = g.uniform(.0010, .0032) * (1.1 - .5 * r / R); t, p = np.meshgrid(np.linspace(0, np.pi / 2, 4), np.linspace(0, 2 * np.pi, 7, endpoint=False), indexing='ij'); v = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t) * .55], -1).reshape(-1, 3) * sz * g.uniform(.75, 1.25, (28, 1))
        slope = np.interp(r, [0, R * .45, R * .85, R], [0, .28, .85, 1.4]); w.append(dict(v=v @ rot([-np.sin(a), np.cos(a), 0], np.arctan(slope)).T + [r * np.cos(a), r * np.sin(a), z - .0003], f=grid_faces(4, 7, True), uv=np.zeros((28, 2)), c=np.zeros(28)))
    parts['awart'] = merge(w); save(f'{OUT}/shroom.npz', **parts)

def ico(n):
    """Unit icosphere: vertices, triangles."""
    p = (1 + 5 ** .5) / 2; V = [norm(np.array(v, float)) for v in ((-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0), (0, -1, p), (0, 1, p), (0, -1, -p), (0, 1, -p), (p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1))]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(n):
        mid, G = {}, []
        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid: mid[k] = len(V); V.append(norm(V[a] + V[b]))
            return mid[k]
        for a, b, c in F: x, y, z = m(a, b), m(b, c), m(c, a); G += [(a, x, z), (b, y, x), (c, z, y), (x, y, z)]
        F = G
    return np.array(V), np.array(F)

def crumbs():
    """Bare soil at arm's length: C = blocky humus crumbs, K = torn flakes of rotting leaf (both of unit size)."""
    parts = {}; V, F = ico(3)
    for q in range(10):
        g = np.random.default_rng(300 + q); k = 10 + q % 5; N = norm(g.normal(0, 1, (k, 3))); c = np.clip(V @ N.T, 0, None) / g.uniform(.60, 1.0, k); r = np.minimum((c ** 9).sum(1) ** (-1 / 9), 1.35)       # polyhedron with worn edges
        for f, a in ((3.2, .080), (7.5, .055), (16., .035)): r = r * (1 + a * sum(np.sin(V @ norm(g.normal(0, 1, 3)) * f * g.uniform(.7, 1.4) + g.uniform(0, 6.28)) for _ in range(7)) / 2.2)
        parts[f'C{q}'] = dict(v=V * (r / r.mean())[:, None], f=F, uv=np.zeros((len(V), 2)), c=np.full(len(V), g.random()))
    n = 24; a = np.arange(n) * 2 * np.pi / n; T = np.array([[0, 1 + i, 1 + (i + 1) % n] for i in range(n)] + [t for i in range(n) for t in ((1 + i, 1 + n + i, 1 + n + (i + 1) % n), (1 + i, 1 + n + (i + 1) % n, 1 + (i + 1) % n))])
    for q in range(10):
        g = np.random.default_rng(340 + q); k = 7; R = np.interp(a, np.arange(k + 1) * 2 * np.pi / k, (lambda h: np.append(h, h[0]))(g.uniform(.5, 1.15, k))) + g.normal(0, .045, n); e = np.stack([np.cos(a), np.sin(a)], 1) * R[:, None]; p = np.concatenate([[[0, 0]], e * .52, e])
        x, y = p.T; z = g.uniform(-.38, .38) * x ** 2 + g.uniform(-.3, .3) * y ** 2 + g.uniform(-.3, .3) * x * y; b = g.uniform(0, 6.28); u = g.uniform(.32, .70) + .045 * (x * np.cos(b) - y * np.sin(b)); w = g.uniform(-.06, .06) + .045 * (x * np.sin(b) + y * np.cos(b))
        parts[f'K{q}'] = dict(v=np.stack([x, y, z], 1), f=T, uv=np.stack(LS.atlas_uv(u, w, 4 + q % 4), -1), c=np.full(len(x), g.random()))
    save(f'{OUT}/crumbs.npz', **parts)

def acorn():
    R, L = .0084, .0262
    nut = lathe(smooth([[1e-6, L * .545], [.0004, L * .538], [.0009, L * .505], [.0030, L * .470], [R * .70, L * .36], [R * .94, L * .18], [R, 0], [R * .97, -L * .16], [R * .80, -L * .33], [R * .4, -L * .42], [1e-6, -L * .43]], 120), 128, .006, 2)
    t, a = np.meshgrid(np.linspace(0, 1, 230), np.linspace(0, 2 * np.pi, 360, endpoint=False), indexing='ij')   # cup, imbricate scales on a phyllotactic spiral
    pr = smooth([[1e-6, -.0110], [.0035, -.0108], [.0078, -.0078], [.0098, -.0022], [.0099, .0012], [.0093, .0017], [.0086, .0010], [.0084, -.004]], 230); r = np.broadcast_to(pr[:, 0:1], t.shape).copy(); z = np.broadcast_to(pr[:, 1:2], t.shape).copy(); tq = np.clip(t / .72, 0, 1.0)
    n = 210; i = np.arange(n); si = np.sqrt((i + .5) / n); ai = i * 2.39996; rel = np.zeros_like(t)
    for s0, a0 in zip(si, ai):
        ds = (tq - s0) * 10.5; da = ((a - a0 + np.pi) % (2 * np.pi) - np.pi) * np.maximum(s0, .06) * 9.0; q = ds ** 2 + da ** 2 * (1 + .5 * np.clip(-ds, -1, 1)); rel = np.maximum(rel, np.clip(1 - q * .85, 0, 1) ** .6 * (.55 + .45 * np.clip(-ds + .4, 0, 1)))
    k = np.clip((.76 - t) / .05, 0, 1); d = rel * .00085 * k; ln = np.hypot(r, z + .001) + 1e-9; r = r + d * r / ln; z = z + d * (z + .001) / ln
    cup = dict(v=np.stack([r * np.cos(a), r * np.sin(a), z], -1).reshape(-1, 3), f=grid_faces(230, 360, True), uv=np.stack([a / 6.2832, t], -1).reshape(-1, 2), c=(rel * k).reshape(-1))
    s = np.linspace(0, 1, 14); C = np.stack([.0022 * s ** 2, .0010 * s ** 2, -.0104 - .0085 * s], -1); e = norm(C[-1] - C[-2]); r = .00125 + .0005 * np.exp(-((1 - s) / .12) ** 2)
    stalk = tube(np.concatenate([C, C[-1] + e * np.array([.00022, .00030, .00031, .00032])[:, None]]), np.concatenate([r, [.00155, .0010, .0005, 1e-5]]), 16, 1); stalk['c'][:] = .5      # closed by the abscission scar
    save(f'{OUT}/acorn.npz', nut=nut, cup=cup, stalk=stalk)

def twigs():
    parts = {}
    for q in range(8):
        g = np.random.default_rng(150 + q); L = g.uniform(.09, .34); n = int(L / .004); P = np.cumsum(norm(np.array([1, 0, 0.]) + np.cumsum(g.normal(0, .055, (n, 3)), 0) * .6 + g.normal(0, .05, (n, 3))), 0) * .004; r = np.linspace(1, .55, n) * g.uniform(.0016, .0046); r = r * (1 + .10 * np.random.default_rng(q).normal(0, 1, n)); ms = [tube(P, r, 9, 3)]
        for j in g.integers(4, n - 4, 2 + q % 3):
            d = norm(P[j + 1] - P[j - 1] + g.normal(0, .9, 3)); k = int(g.integers(4, 22)); ms.append(tube(P[j] + np.cumsum(norm(d + g.normal(0, .12, (k, 3))), 0) * .004, np.linspace(.6, .3, k) * r[j], 6, 3))
        parts[f'W{q}'] = merge(ms); parts[f'W{q}']['v'] -= P.mean(0)
    for q in range(3):
        g = np.random.default_rng(170 + q); ms = []
        for b in range(26):                                       # grass tuft
            h = g.uniform(.05, .17); a = g.uniform(0, 6.28); ln = g.uniform(.15, .95); s = np.linspace(0, 1, 9); d = np.array([np.cos(a), np.sin(a), 0]); c = d * (ln * h * s ** 2)[:, None] + [0, 0, 1] * (h * s * (1 - .28 * ln * s))[:, None] + d * g.uniform(0, .012); w = np.array([-np.sin(a), np.cos(a), 0]) * (.0017 * (1 - s ** 2.2) + .00008)[:, None]
            ms.append(dict(v=np.stack([c - w, c + [0, 0, 0] - d * .0004, c + w], 1).reshape(-1, 3), f=grid_faces(9, 3), uv=np.stack([np.repeat(s, 3), np.tile([0, .5, 1], 9)], -1), c=np.full(27, g.random())))
        parts[f'G{q}'] = merge(ms)
    save(f'{OUT}/twigs.npz', **parts)

def _run_floor(w):
    globals()[w]()

if __name__ == '__main__':
    import os
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(OUT, exist_ok=True)
    if len(WHAT) > 1:
        with ProcessPoolExecutor(max_workers=min(4, len(WHAT), os.cpu_count() or 2)) as ex:
            list(ex.map(_run_floor, WHAT))
    else:
        for w in WHAT: _run_floor(w)
