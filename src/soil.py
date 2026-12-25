"""Bare soil at arm's length around the acorn: millimetre relief that leaves, nut and hands have pressed, strewn with crumbs, leaf scraps and rootlets."""
from floor import *
from pawpose import Paw, rotm
D, HALF = .00125, .36; C0 = ACORN - U * .04; N = 2 * int(HALF / D) + 1; X_, Y_ = [C0[q] + (np.arange(N) - N // 2) * D for q in (0, 1)]; FAR = 9.

def blur(a, s):
    """Gaussian, s in metres."""
    r = int(3 * s / D) + 1; k = np.exp(-.5 * (np.arange(-r, r + 1) * D / s) ** 2); k /= k.sum(); f = lambda q: np.convolve(np.pad(q, r, 'edge'), k, 'valid'); return np.apply_along_axis(f, 1, np.apply_along_axis(f, 0, a))
def ring(a, f, step=0.):
    """a against its eight neighbours: f(own, neighbour + step x distance)."""
    b = np.pad(a, 1, 'edge'); o = a
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            if i or j: o = f(o, b[1 + i:N + 1 + i, 1 + j:N + 1 + j] + step * math.hypot(i, j))
    return o
def raster(V, Q, lo, hi, k=6):
    """Enter a quad or triangle mesh into the maps of lowest and highest surface per cell."""
    t = (np.arange(k) + .5) / k; a, b = [q.ravel() for q in np.meshgrid(t, t)]; W = np.stack([(1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b], 1); p = np.einsum('kq,nqd->nkd', W, V[Q if Q.shape[1] == 4 else Q[:, [0, 1, 2, 2]]]).reshape(-1, 3)
    i, j = np.rint((p[:, :2] - [X_[0], Y_[0]]) / D).astype(int).T; m = (i >= 0) & (i < N) & (j >= 0) & (j < N); np.minimum.at(lo, (i[m], j[m]), p[m, 2]); np.maximum.at(hi, (i[m], j[m]), p[m, 2])
def maps(): return np.full((N, N), FAR), np.full((N, N), -FAR)

def leaves():
    lo, hi = maps(); d = npz('litter'); p = LIT['pos']
    for q in np.nonzero(np.abs(p[:, :2] - C0).max(1) < HALF + .13)[0]:
        a, b, c = LIT['eul'][q]; k = f"L{LIT['ix'][q]:02d}"; raster(LIT['scl'][q] * d[k + '_v'] @ (rotm([0, 0, 1], c) @ rotm([0, 1, 0], b) @ rotm([1, 0, 0], a)).T + p[q], d[k + '_f'], lo, hi)
    return lo, hi
def nut():
    lo, hi = maps(); d = npz('acorn'); M = np.array(acorn_rest())
    for k in ('nut', 'cup', 'stalk'): raster(d[k + '_v'] @ M[:3, :3].T + M[:3, 3], d[k + '_f'], lo, hi)
    return lo
def hands(frames=range(505, 544, 6)):
    """Underside of both hands as they rest beside the nut (typical height while the fingers shift)."""
    T = np.load(ROOT + '/build/track.npz'); L = []
    paws = {n: Paw(GEO + 'paw.npz', s, skin_only=True) for n, s in (('L', 1), ('R', -1))}
    for i in frames:
        lo, hi = maps()
        for n, p in paws.items(): raster(p.pose(*[T[f'{k}{n}'][i, 1] for k in 'wRefsh'], need_fur=False)[0], p.F, lo, hi, 3)
        L.append(lo)
    return np.sort(np.array(L), 0)[len(L) // 3]
def bed(S, Z, sink, s, cap, reach=.0032):
    """Let the soil carry an object: under its lowest parts it rises towards the underside, by cap at most."""
    f = Z < FAR; low = np.where(f, Z, 1.)
    for _ in range(9): low = ring(low, np.minimum)
    w = blur((f & (Z < low + reach)).astype(float), s); t = blur(np.where(f & (Z < low + reach), Z + sink, 0.), s) / np.maximum(w, 1e-9); return S + np.clip(t - blur(S, s), -.001, cap) * ss(.02, .30, w)

def relief():
    x, y = np.meshgrid(X_, Y_, indexing='ij'); G = gz(x, y); M = blur(G, .009); h = np.load(TEX + 'humus_h.npy').astype(float); h = sum(np.roll(h, (i, j), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)) / 9; k = len(h); H = blur(h[(y % 1 * k).astype(int) % k, (x % 1 * k).astype(int) % k], .0014)
    S = M + .30 * (H - blur(H, .009)); Zl, Zt = leaves(); lo = ring(Zl, np.minimum); d = (1 - ss(.0065, .0125, M - lo)) * np.maximum(0, S - lo + .0007); q = d          # leaves lie in shallow bowls; deep ones stay buried
    for _ in range(5): q = ring(q, np.maximum)
    S -= np.maximum(d, blur(q, .004))
    A, P = nut(), hands(); S = bed(bed(S, P, .0009, .009, .004), A, .0011, .006, .003); O = np.minimum(A, P); S = np.minimum(S, np.minimum(ring(A, np.minimum), ring(P, np.minimum)) - .0003)
    for _ in range(28): S = ring(S, np.minimum, 1.3 * D)
    e = ss(0, .04, HALF - np.maximum(np.abs(x - C0[0]), np.abs(y - C0[1]))); return dict(x=x, y=y, G=G, M=M, S=G + (S - G) * e, Zl=Zl, Zt=Zt, O=O, A=A, P=P)

def at(a, x, y):
    fx, fy = np.clip((x - X_[0]) / D, 0, N - 1.001), np.clip((y - Y_[0]) / D, 0, N - 1.001); i, j = fx.astype(int), fy.astype(int); p, q = fx - i, fy - j; return (a[i, j] * (1 - p) + a[i + 1, j] * p) * (1 - q) + (a[i, j + 1] * (1 - p) + a[i + 1, j + 1] * p) * q
def near(a, x, y): return a[np.rint((x - X_[0]) / D).astype(int), np.rint((y - Y_[0]) / D).astype(int)]

def strew(R, seed=81):
    """Crumbs, scraps of leaf, rootlets; thickest where the eye comes closest."""
    g = np.random.default_rng(seed); c1 = ACORN - U * .05; S = R['S']; cover = np.where(R['Zl'] > S - .0006, R['Zl'], np.where(R['Zt'] > S - .0006, R['Zt'], FAR))
    def spots(n, inner, s):
        k = int(n * inner); p = np.concatenate([c1 + g.normal(0, s, (k, 2)), C0 + g.uniform(-HALF, HALF, (n - k, 2)) * .985]); return p[np.abs(p - C0).max(1) < HALF - .004].T
    def free(x, y, r, gap): return (g.random(len(x)) > ss(.64, .76, nz2(x, y, 5.5, 3))) & (near(cover, x, y) - at(S, x, y) > gap * r) & (near(R['O'], x, y) - at(S, x, y) > 1.3 * gap * r)
    x, y = spots(46000, .62, .105); r = np.clip(.00074 * np.exp(g.normal(0, .60, len(x))), .00026, .0042); m = free(x, y, r, 1.7); x, y, r = x[m], y[m], r[m]; n = len(x)
    scatter('crumbs', [part('crumbs', f'C{i}', MT.crumb()) for i in range(10)], np.stack([x, y, at(S, x, y) + r * g.uniform(.05, .55, n)], 1), g.uniform(0, 6.28, (n, 3)), r[:, None] * np.stack([g.uniform(.85, 1.2, n), g.uniform(.7, 1.05, n), g.uniform(.6, .95, n)], 1), g.integers(0, 10, n))
    x, y = spots(4200, .5, .12); r = np.clip(.0021 * np.exp(g.normal(0, .45, len(x))), .0009, .0062); m = free(x, y, r, .5); x, y, r = x[m], y[m], r[m]; n = len(x)
    scatter('scraps', [part('crumbs', f'K{i}', MT.leaf()) for i in range(10)], np.stack([x, y, at(S, x, y) + .0004 + r * g.uniform(.05, .30, n)], 1), frames_up(g, n, .24), r, g.integers(0, 10, n))
    x, y = spots(420, .5, .12); k = g.uniform(.05, .15, len(x)); m = free(x, y, k * .02, 1); x, y, k = x[m], y[m], k[m]; n = len(x)
    scatter('rootlets', [part('twigs', f'W{i}', MT.bark(False)) for i in range(8)], np.stack([x, y, at(S, x, y) + g.uniform(.0004, .0022, n)], 1), frames_up(g, n, .09), k, g.integers(0, 8, n))
    x, y = spots(2600, .5, .12); r = np.clip(.00042 * np.exp(g.normal(0, .5, len(x))), .0002, .0013); z = near(R['Zt'], x, y); m = (z > at(S, x, y) + .0005) & (near(R['O'], x, y) - z > 4 * r); x, y, r, z = x[m], y[m], r[m], z[m]; n = len(x)
    scatter('specks', [part('crumbs', f'C{i}', MT.crumb()) for i in range(10)], np.stack([x, y, z + .4 * r], 1), g.uniform(0, 6.28, (n, 3)), r, g.integers(0, 10, n))

def build():
    R = relief(); FINE.update(x0=X_[0], y0=Y_[0], S=R['S']); obj(mesh('ground_fine', np.stack([R['x'], R['y'], R['S']], -1).reshape(-1, 3), grid_faces(N, N)[:, ::-1], np.stack([R['x'], R['y']], -1).reshape(-1, 2), dict(c=np.zeros(N * N)), MT.humus()))
    d = npz('ground'); v, f = d['near_v'], d['near_f']; k = (np.abs(v[:, :2] - C0).max(1) > HALF - .006)[f].any(1); bpy.data.objects['ground_near'].data = mesh('ground_open', v, f[k], d['near_uv'], dict(c=d['near_c']), MT.humus()); strew(R); return R
