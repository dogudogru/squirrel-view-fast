"""Hero oak: displaced trunk with hollow, mossy limb, landing limb, cavity interior. Real relief from the bark height tile."""
import numpy as np, sys
from meshlib import *
from noise import fbm, sample, sstep, gn3
TEX, OUT = sys.argv[1], sys.argv[2]; WHAT = sys.argv[3:]
BH = np.load(f'{TEX}/bark_h.npy'); BHm = float(BH.mean())
def bark(u, v):                                                  # u,v in tile units, returns metres
    return sample(BH, (v % 1) * BH.shape[0], (u % 1) * BH.shape[1]) - BHm
def lump(seed, scale, u, v, S=4.0, N=512):
    n = fbm(N, N, S, S, scale, seed, 2.4); return sample(n, (v / S % 1) * N, (u / S % 1) * N)

def wrap(a, c=np.pi): return np.where(a > c, a - 2 * np.pi, a)       # angle for non-periodic noise: puts the seam where nobody looks
HOLE = dict(az=0.0, z=6.56, ry=.050, rz=.060)                    # hollow mouth on the trunk (+x side)
def axis(z): return np.stack([.030 * np.sin(z * .55 + .4) - .030 * np.sin(.55 * 6.56 + .4), .035 * np.sin(z * .42 + 2) - .035 * np.sin(.42 * 6.56 + 2)], -1)
def radius(z): return .305 - .0065 * z
ROOTS = [(0.62, 1.0, .17), (1.75, .8, .20), (2.75, 1.0, .16), (3.75, .75, .20), (4.65, 1.05, .17), (5.65, .8, .19)]
def trunk_r(th, z, relief=True):
    r = radius(z).copy(); f = np.exp(-np.clip(z, 0, None) / .15) * .30 + np.exp(-np.clip(z, 0, None) / .5) * .055
    b = np.zeros_like(r)
    for a, amp, w in ROOTS: d = (th - a + np.pi) % (2 * np.pi) - np.pi; b += amp * np.exp(-(d / (w * 1.25)) ** 2)
    r = r + f * (.28 + 1.0 * b) + .012 * lump(1, .5, wrap(th, 3.74) * .3, z)
    if relief: r = r + bark(th / (2 * np.pi) * 2, z / 1.75) * .66
    return r

def trunk():
    fine = np.arange(-.75, 1.95, .0078); co = np.linspace(1.95, 2 * np.pi - .75, 135)[1:-1]
    th = np.concatenate([fine, co]); z = np.concatenate([np.arange(-.12, 7.5, .0026), np.linspace(7.5, 15, 500)[1:]])
    Z, T = np.meshgrid(z, th, indexing='ij'); r = trunk_r(T, Z)
    # smooth callus swelling around the mouth, bark fades there
    dy = np.sin(T - HOLE['az']) * .27; dz = Z - HOLE['z']; q = np.sqrt((dy / HOLE['ry']) ** 2 + (dz / HOLE['rz']) ** 2); q = np.where(np.cos(T) > 0, q, 9)
    rs = trunk_r(T, Z, False); m = 1 - sstep(1.15, 1.9, q); r = r * (1 - m) + (rs + .004) * m
    ax = axis(Z); V = np.stack([ax[..., 0] + r * np.cos(T), ax[..., 1] + r * np.sin(T), Z], -1); n, k = Z.shape
    F = grid_faces(n, k, True); qf = q.reshape(-1)[F].min(1); F = F[qf > 1.0]
    U = np.stack([T / (2 * np.pi) * 2, Z / 1.75], -1).reshape(-1, 2)
    h = bark(U[:, 0], U[:, 1])
    # wrap seam: duplicate not needed, uv.x runs 0..2 tiles; faces crossing the seam are fixed at load time
    moss = np.clip(.9 * np.exp(-np.clip(Z, 0, None) / .55) + .30 * lump(3, .35, wrap(T, 3.74) * .3, Z) + .16 * lump(4, .08, wrap(T, 3.74) * .3, Z) + .32 * np.cos(T - 2.5) - .28, 0, 1).reshape(-1)
    return dict(v=V.reshape(-1, 3), f=F, uv=U, c=moss, h=h)

def limb_axis(s):                                                # s = metres from trunk axis
    x = s; y = .10 * np.sin(s * 1.15 + .2) * sstep(.2, 1.6, s) + .02 * np.sin(s * 3.7); z = 6.395 + .070 * s + .055 * np.sin(s * 1.55 - .6) * sstep(.2, 1.4, s) + .012 * np.sin(s * 5.1)
    return np.stack([x, y, z], -1)
def limb_r(s):
    r = .084 * (1 - s / 5.35) ** .72 + .030 * np.exp(-((s - .24) / .10) ** 2)
    for k, a in ((1.15, .010), (2.05, .008), (2.95, .009), (3.75, .006)): r = r + a * np.exp(-((s - k) / .05) ** 2)
    return np.maximum(r, .007)
def limb():
    s = np.concatenate([np.arange(.16, 4.75, .0017)]); a = np.linspace(0, 2 * np.pi, 330, endpoint=False); P = limb_axis(s)
    T, N, B = frames(P, (0, 0, 1)); S, A = np.meshgrid(s, a, indexing='ij'); r0 = limb_r(S)
    U = np.stack([A / (2 * np.pi), S / 1.1], -1); h = bark(U[..., 0], U[..., 1] + .37)
    amp = .30 * np.clip(r0 / .08, .25, 1.1); lp = lump(5, .12, wrap(A) * .08, S)
    r = r0 + h * amp + .0030 * lp
    V = P[:, None] + r[..., None] * (np.cos(A)[..., None] * N[:, None] + np.sin(A)[..., None] * B[:, None])
    x = V[..., 0]; cap = 6.428 + .066 * sstep(.212, .252, x) + .062 * sstep(.262, .375, x) + 1.5 * sstep(.45, 1., x) + .0022 * lp; ov = np.clip(V[..., 2] - cap + .014, 0, None); V[..., 2] = np.where(ov > 0, cap - .014 + .014 * (1 - np.exp(-ov / .014)), V[..., 2])      # saddle: the limb meets the lower lip of the hole
    up = np.cos(A)
    mo = sstep(.28, .62, .45 * up + .30 * lump(7, .28, wrap(A) * .08, S) + .20 * lump(8, .06, wrap(A) * .08, S) + .30 - .10 * S / 2.4 - .5 * (h / .012).clip(-.2, .6) * .4)
    return dict(v=V.reshape(-1, 3), f=grid_faces(len(s), len(a), True), uv=np.stack([U[..., 0], U[..., 1] + .37], -1).reshape(-1, 2), c=mo.reshape(-1), h=h.reshape(-1))

def land_axis(s):                                                # neighbour's limb: s=0 at its tip (towards the gap)
    x = 6.55 + s; y = -.10 + .16 * np.sin(s * .9 + .3) + .015 * np.sin(s * 4.3); z = 6.02 + .10 * s + .03 * np.sin(s * 2.2)
    return np.stack([x, y, z], -1)
def land():
    s = np.arange(0, 3.4, .0024); a = np.linspace(0, 2 * np.pi, 180, endpoint=False); P = land_axis(s); T, N, B = frames(P, (0, 0, 1))
    S, A = np.meshgrid(s, a, indexing='ij'); r0 = .010 + .050 * (S / 3.4) ** .7; U = np.stack([A / (2 * np.pi), S / 1.0 + .11], -1); h = bark(U[..., 0], U[..., 1])
    r = r0 + h * .26 * np.clip(r0 / .06, .1, 1) + .002 * lump(9, .1, wrap(A) * .06, S)
    V = P[:, None] + r[..., None] * (np.cos(A)[..., None] * N[:, None] + np.sin(A)[..., None] * B[:, None])
    mo = sstep(.45, .75, .5 * np.cos(A) + .35 * lump(10, .25, wrap(A) * .06, S) + .15)
    return dict(v=V.reshape(-1, 3), f=grid_faces(len(s), len(a), True), uv=U.reshape(-1, 2), c=mo.reshape(-1), h=h.reshape(-1))

def cavity():
    """Surface of revolution about -x (into the trunk) from outer callus lip, through the mouth, to the closed back."""
    R0 = float(trunk_r(np.array([0.]), np.array([HOLE['z']]), False)[0]) + float(axis(np.array([HOLE['z']]))[0, 0])
    #  depth(m, + = inwards), q = radius multiple in y, in z(up), z(down)
    K = np.array([[.022, 1.95, 1.9, 1.9], [.004, 1.72, 1.66, 1.66], [-.008, 1.42, 1.38, 1.38], [-.0115, 1.16, 1.15, 1.15], [-.004, .98, .98, .98], [.012, .90, .92, .92], [.030, .96, 1.0, 1.02], [.050, 1.45, 1.6, 1.5],
                  [.080, 2.05, 2.5, 1.70], [.120, 2.40, 3.2, 1.75], [.170, 2.50, 3.5, 1.75], [.220, 2.35, 3.3, 1.7], [.265, 1.9, 2.7, 1.55], [.300, 1.2, 1.7, 1.1], [.316, .5, .7, .5], [.319, .001, .001, .001]])
    from scipy.interpolate import PchipInterpolator
    p = np.linspace(0, 1, len(K)); q = np.linspace(0, 1, 420); D, QY, QU, QD = PchipInterpolator(p, K)(q).T
    a = np.linspace(0, 2 * np.pi, 420, endpoint=False); Q, A = np.meshgrid(q, a, indexing='ij'); D = np.broadcast_to(D[:, None], A.shape)
    ca, sa = np.cos(A), np.sin(A); w = .5 + .5 * np.tanh(sa * 3); qz = QU[:, None] * w + QD[:, None] * (1 - w)
    y = ca * QY[:, None] * HOLE['ry']; z = sa * qz * HOLE['rz']; x = -D
    ins = sstep(.36, .50, Q); V = np.stack([R0 + x, y, HOLE['z'] + z], -1)
    # solid wood: fibres run up the trunk, so the noise is stretched along z and the relief follows the true surface normal
    N = np.cross(np.gradient(V, axis=0), np.roll(V, -1, 1) - np.roll(V, 1, 1)); N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-12; N[-14:] = [1., 0, 0]
    if N[300, :, 0].mean() < 0: N = -N; N[-14:] = [1., 0, 0]
    w = lambda k, kz, sd: gn3(V * [k, k, kz] + 40, sd)
    side = 1 - sstep(.55, .9, np.abs(N[..., 2])); wall = .0040 * w(32, 9, 1) + .0055 * w(17, 13, 12) + .0034 * w(90, 19, 2) + .0019 * w(260, 40, 3) - .0042 * sstep(.30, .62, w(64, 12, 6)) * sstep(-.1, .4, w(14, 14, 13)); crumb = .0050 * w(40, 40, 4) + .0022 * w(120, 120, 5) + .0009 * w(330, 330, 7)
    lip = .0050 * w(38, 30, 8) + .0024 * w(120, 90, 9) + .0010 * w(330, 300, 10)
    rel = ((1 - ins) * lip + ins * (side * wall + (1 - side) * crumb)) * np.clip((1 - Q) / .03, 0, 1); V = V + N * rel[..., None]
    U = np.stack([A / (2 * np.pi) * 1.0, Q * .8], -1)
    return dict(v=V.reshape(-1, 3), f=grid_faces(len(q), len(a), True), uv=U.reshape(-1, 2), c=ins.reshape(-1), h=rel.reshape(-1))

if __name__ == '__main__':
    import os
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(OUT, exist_ok=True)
    def _run(w): save(f'{OUT}/{w}.npz', m=globals()[w]())
    if len(WHAT) > 1:
        with ThreadPoolExecutor(max_workers=min(len(WHAT), os.cpu_count() or 4)) as ex:
            list(ex.map(_run, WHAT))
    else:
        for w in WHAT: _run(w)
