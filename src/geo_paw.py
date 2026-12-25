"""Red-squirrel forelimb: signed-distance anatomy -> marching cubes -> skin weights -> clumped fur roots. Rest pose: wrist at 0, digits +x, dorsal +z, elbow bent 130 deg, metres."""
import numpy as np, sys
from skimage.measure import marching_cubes
from scipy.spatial import cKDTree
OUT = sys.argv[1]; mm = 1e-3
def unit(v): return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
# ---- skeleton (mm): (head, tail, r0, r1); digits 1..4 are index..little on the LEFT limb (+y = thumb side); bone 17 = upper arm, elbow -> shoulder
KN = np.array([[11.4, 4.1, .9], [12.6, 1.35, 1.25], [12.3, -1.5, 1.2], [10.6, -4.1, .7]]); SPL = np.radians([13, 3.5, -5, -17]); LEN = np.array([[4.9, 3.7, 2.7], [5.7, 4.4, 2.9], [5.8, 4.5, 2.9], [4.7, 3.5, 2.6]])
EL = np.array([-50, 0, 2.6]); UD = np.array([np.cos(np.radians(130)), 0, np.sin(np.radians(130))]); UN = np.array([-UD[2], 0, UD[0]]) * -1; SHO = EL + UD * 40
BONES = [(tuple(EL), (0, 0, 0), 5.0, 2.85)]; PAR = [-1]
for i in range(4): BONES.append(((1.0, KN[i, 1] * .30, .1), tuple(KN[i]), 2.2, 1.75)); PAR.append(0)
for i in range(4):
    p = KN[i].copy(); a = SPL[i]; pitch = np.radians([-8, -20, -30]); par = 1 + i
    for j in range(3):
        d = np.array([np.cos(a) * np.cos(pitch[j]), np.sin(a) * np.cos(pitch[j]), np.sin(pitch[j])]); q = p + d * LEN[i, j]; r = (1.55, 1.33, 1.16, 1.06); BONES.append((tuple(p), tuple(q), r[j], r[j + 1])); PAR.append(par); par = len(BONES) - 1; p = q
BONES.append((tuple(EL), tuple(SHO), 5.2, 8.4)); PAR.append(0)
H = np.array([b[0] for b in BONES], float); T = np.array([b[1] for b in BONES], float); R0 = np.array([b[2] for b in BONES]); R1 = np.array([b[3] for b in BONES])
def seg(P, a, b): ab = b - a; t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1); return np.linalg.norm(P - a - t[..., None] * ab, axis=-1), t
def smin(a, b, k): h = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b + (a - b) * h - k * h * (1 - h)
def cubes(S, ax, h): V, F, _, _ = marching_cubes(S, 0, spacing=(h, h, h)); return V + [a[0] for a in ax], F[:, ::-1]
h = .30; ax = [np.arange(-30, 28.5, h), np.arange(-9.5, 9.5, h), np.arange(-9.5, 9.5, h)]; G = np.stack(np.meshgrid(*ax, indexing='ij'), -1).astype(np.float32)
def armsdf(G):
    d, t = seg(G, H[0], T[0]); e = d - (R0[0] + (R1[0] - R0[0]) * t + .75 * np.sin(np.pi * np.clip(t * 1.5, 0, 1)) ** 2); d, t = seg(G, H[17], T[17]); e = smin(e, d - (R0[17] + (R1[17] - R0[17]) * t), 3.0); return smin(e, np.linalg.norm(G - (EL + [-1.6, 0, -1.8]), axis=-1) - 3.9, 2.0)
pm = None
for b in range(1, 5): d, t = seg(G, H[b], T[b]); d = d - (R0[b] + (R1[b] - R0[b]) * t); pm = d if pm is None else smin(pm, d, 1.6)
hand = smin(armsdf(G), pm, 4.2)                                                                                                                       # carpus: long soft blend, no collar
for c, r in (((3.0, 3.6, -.7), 1.35), ((5.2, 4.7, -.9), 1.05)): hand = smin(hand, np.linalg.norm(G - np.array(c), axis=-1) - r, .8)          # vestigial thumb
for c, r in (((3.2, 2.1, -1.9), 1.75), ((3.0, -2.2, -1.9), 1.85), ((10.4, 3.1, -1.25), 1.55), ((11.4, 0, -1.2), 1.7), ((10.0, -3.0, -1.25), 1.55)): hand = smin(hand, np.linalg.norm(G - np.array(c), axis=-1) - r, .6)
S = hand
for i in range(4):
    f = None
    for j in range(3):
        b = 5 + 3 * i + j; d, t = seg(G, H[b], T[b]); e = d - (R0[b] + (R1[b] - R0[b]) * t) + .10 * np.cos(np.clip(t, 0, 1) * 2 * np.pi) * -1; f = e if f is None else smin(f, e, .45)
    tip = T[7 + 3 * i]; f = smin(f, np.linalg.norm(G - (tip + [-.7, 0, -.62]), axis=-1) - 1.12, .4); S = smin(S, f, .55)                     # digital pad
V1, F1 = cubes(S, ax, h); h2 = .75; a2 = [np.arange(-88, -28.6, h2), np.arange(-12, 12.1, h2), np.arange(-10, 47, h2)]; V2, F2 = cubes(armsdf(np.stack(np.meshgrid(*a2, indexing='ij'), -1)), a2, h2)
def clip(V, F, k): F = F[k[F].all(1)]; u = np.unique(F); r = np.zeros(len(V), int); r[u] = np.arange(len(u)); return V[u], r[F]
V1, F1 = clip(V1, F1, V1[:, 0] > -29.6); V = np.concatenate([V1, V2]); F = np.concatenate([F1, F2 + len(V1)]); n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); cen = V[F].mean(1)
m = cen[:, 0] > -29
for q in (np.arange(len(F1)), np.arange(len(F1), len(F))):
    c = cen[q]; on = np.where((c[:, 0] < EL[0])[:, None], EL + UD * ((c - EL) @ UD)[:, None], np.stack([c[:, 0], 0 * c[:, 0], EL[2] * np.clip(c[:, 0] / EL[0], 0, 1)], 1))
    if (n[q] * (c - on)).sum(1).mean() < 0: F[q] = F[q][:, ::-1]
# ---- weights: smooth partition over the bone chain of the closest digit; the elbow blends over 1 cm
D = np.stack([seg(V, H[b], T[b])[0] - .5 * (R0[b] + R1[b]) for b in range(18)], 1); W = np.zeros_like(D); dig = np.stack([D[:, 5 + 3 * i:8 + 3 * i].min(1) for i in range(4)], 1); own = dig.argmin(1)
for v0 in range(4):
    m = own == v0; al = [1, 2, 3, 4] + [5 + 3 * v0 + j for j in range(3)]; d = D[np.ix_(m, al)]; w = np.exp(-(d - d.min(1, keepdims=True)) / .42); w[w < .02] = 0; W[np.ix_(m, al)] = w / w.sum(1, keepdims=True)
ww = ss(-6.0, 5.0, V[:, 0]); W = W * ww[:, None]; W[:, 0] = 1 - ww                                                                       # the wrist bends over 11 mm
bis = unit(UD - np.array([1., 0, 0])); wu = ss(-5.5, 5.5, (V - EL) @ unit(UD - unit(T[0] - EL))) * (V[:, 0] < -30); W = W * (1 - wu[:, None]); W[:, 17] = wu
print('skin', len(V), len(F), 'weights ok', np.allclose(W.sum(1), 1))
# ---- claws: laterally compressed hooks on the last phalanx
CV, CF, CB, CC = [], [], [], []; o = 0
for i in range(4):
    b = 7 + 3 * i; d = unit(T[b] - H[b]); side = unit(np.cross([0, 0, 1.], d)); up = np.cross(d, side); L = (6.0, 6.9, 7.0, 5.9)[i]; m, k = 26, 14; s = np.linspace(0, 1, m); ang = np.radians(18 - 108 * s ** 1.05); st = L / m
    c = T[b] + up * .38 + np.concatenate([np.zeros((1, 3)), np.cumsum((np.cos(ang)[:, None] * d + np.sin(ang)[:, None] * up) * st, 0)[:-1]]); tg = np.cos(ang)[:, None] * d + np.sin(ang)[:, None] * up; nu = -np.sin(ang)[:, None] * d + np.cos(ang)[:, None] * up
    rad = (1 - s) ** .72 + .02; th = np.linspace(0, 2 * np.pi, k, endpoint=False); P = c[:, None] - tg[:, None] * .9 + (side * np.cos(th)[:, None])[None] * (.52 * rad)[:, None, None] + nu[:, None] * (np.sin(th)[None, :, None] * (.95 * rad)[:, None, None])
    q = np.arange(m * k).reshape(m, k); f = np.stack([q[:-1], np.roll(q, -1, 1)[:-1], np.roll(q, -1, 1)[1:], q[1:]], -1).reshape(-1, 4); CV.append(P.reshape(-1, 3)); CF.append(f + o); o += m * k; CB += [b] * (m * k); CC.append(np.repeat(s, k))
CV = np.concatenate(CV); CF = np.concatenate(CF); CB = np.array(CB); CC = np.concatenate(CC)
# ---- fur: combed towards the hand, tips drawn together in locks, a few long guard hairs
g = np.random.default_rng(5); a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; N = np.cross(b - a, c - a); A = np.linalg.norm(N, axis=1) / 2; N = unit(N); cc = (a + b + c) / 3; wf = W[F, 17].mean(1)
lx = cc[:, 0] * (1 - wf) + (EL[0] - np.clip((cc - EL) @ UD, 0, None)) * wf                                                                    # arc length along the limb, wrist = 0
dors = ss(-.55, .15, N[:, 2]); onfin = ss(11.5, 14.5, cc[:, 0]); dens = np.where(cc[:, 0] < 0, 1.0, dors * (1.0 - .35 * onfin)); of = np.concatenate([own[F[:, 0]]]); dens = dens * (1 - ss(-1.6, .2, cc[:, 0] - np.array([T[7 + 3 * k][0] for k in range(4)])[of] + 1.0) * .9) * np.where(lx < -62, .6, 1)
import os
nh = int(os.environ.get('SQUIRREL_FUR_COUNT', '52000' if os.environ.get('SQUIRREL_FAST', '1') != '0' else '98000'))
cs = np.cumsum(A * dens); ti = np.searchsorted(cs, g.random(nh) * cs[-1]); u = g.random((nh, 2)); fl = u.sum(1) > 1; u[fl] = 1 - u[fl]; ba = np.stack([1 - u.sum(1), u[:, 0], u[:, 1]], 1); root = (V[F[ti]] * ba[..., None]).sum(1); nr = N[ti]; w = wf[ti]; x = lx[ti]; guard = g.random(nh) < .07
ln = 1.1 + 1.6 * (1 - ss(6, 14, x)) + 2.3 * (1 - ss(-9, 4, x)) + 3.4 * (1 - ss(-34, -4, x)) + 2.0 * (1 - ss(-60, -36, x)); ln = ln * g.uniform(.62, 1.15, nh) * np.where(guard, 1.42, 1); lift = (.17 + .30 * (1 - ss(-22, 3, x))) * np.where(guard, 1.30, 1) * g.uniform(.7, 1.3, nh)
ax0 = np.array([1., 0, 0])[None] * (1 - w[:, None]) - UD[None] * w[:, None]; di = ax0 - nr * (nr * ax0).sum(1, keepdims=True); di = unit(di + g.normal(0, .13, (nh, 3))); di = unit(di - nr * (di * nr).sum(1, keepdims=True))
nc = 3600; ci = g.choice(nh, nc, False); cl = cKDTree(root[ci]).query(root, workers=-1)[1]; cg = g.normal(0, 1, (nc, 3)); jit = cg[cl] * .24 + g.normal(0, .10, (nh, 3)); pull = root[ci][cl] - root; pull -= nr * (pull * nr).sum(1, keepdims=True); pull = np.where(guard[:, None], 0, pull) * (.72 * (1 - ss(2, 10, x)))[:, None]
s = np.array([0, .3, .65, 1.])[None, :, None]; off = (di[:, None] * s + nr[:, None] * (lift[:, None, None] * s * (1.55 - .75 * s)) + jit[:, None] * s ** 2 * .55) * ln[:, None, None] + pull[:, None] * s ** 1.3
e1 = unit(b - a); e2 = np.cross(N, e1); Lf = np.stack([e1, e2, N], 1)[ti]; loc = np.einsum('nij,nkj->nki', Lf, off)                    # offsets in the triangle frame
hz = nr[:, 2] * (1 - w) + (nr @ UN) * w; hue = np.clip(.62 * g.random(nh) + .38 * g.random(nc)[cl], 0, 1); hue = np.where(guard & (g.random(nh) < .55), 1.5, hue); print('hairs', nh, 'len mm', np.round([ln.min(), ln.mean(), ln.max()], 2), 'reach x', V[:, 0].min(), 'UN', UN)
np.savez(OUT + '/paw.npz', V=(V * mm).astype(np.float32), F=F.astype(np.int32), W=W.astype(np.float32), H=H * mm, T=T * mm, PAR=np.array(PAR), CV=(CV * mm).astype(np.float32), CF=CF.astype(np.int32), CB=CB, CC=CC, ti=ti.astype(np.int32), ba=ba.astype(np.float32), loc=(loc * mm).astype(np.float32), hx=(x).astype(np.float32) * np.float32(mm), hz=hz.astype(np.float32), hue=hue.astype(np.float32), lx=(V[:, 0] * mm).astype(np.float32))
