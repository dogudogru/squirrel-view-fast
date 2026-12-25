"""The squirrel's 30 seconds: eye path, gaze, focus, exposure, eyelids, footfalls and the acorn, for 900 frames x 3 shutter times.
Run with the numpy/scipy interpreter:  film.py BUILD_DIR   ->  BUILD_DIR/track.npz"""
import numpy as np, sys
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, gaussian_filter
from scipy.spatial import cKDTree
from pawpose import unit, flexes, frame, elbow_ik, scapula
from geo_consts import limb_axis, limb_r, land_axis
from world import ground_z, PATH_A, ACORN
FPS, NF, DT = 30, 900, 1 / 480; CUTS = (12.80, 26.0); END = 30.0
GEO = sys.argv[1] + '/geo/' if len(sys.argv) > 1 else '../build/geo/'
U = (ACORN - PATH_A) / np.linalg.norm(ACORN - PATH_A); Vn = np.array([-U[1], U[0]]); LEN = float(np.linalg.norm(ACORN - PATH_A)); Z = np.array([0, 0, 1.])
# ------------------------------------------------------------------ small maths
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def mj(x): x = np.clip(x, 0, 1); return x ** 3 * (10 - 15 * x + 6 * x * x)
def keys(T, K, smooth=0.):                                         # monotone cubic through (t, value) keys
    t = np.array([k[0] for k in K], float); v = np.array([k[1] for k in K], float); o = PchipInterpolator(t, v, axis=0)(np.clip(T, t[0], t[-1])); return gaussian_filter1d(o, smooth / DT, axis=0, mode='nearest') if smooth else o
def sacc(T, K, v0=0.):                                              # saccades: (start, new value, duration)
    o = np.zeros((len(T),) + np.shape(v0)) + v0; prev = np.asarray(v0, float)
    for t, v, d in K: e = mj((T - t) / d); o = o + (e[(...,) + (None,) * np.ndim(v0)] * (np.asarray(v, float) - prev)); prev = np.asarray(v, float)
    return o
def leg(T, t0, t1, u0, u1, up=.22, dn=.22):                         # travel with smooth start / stop (fractions of the leg)
    x = np.linspace(0, 1, 2001); v = (ss(0, up, x) if up else 1 + 0 * x) * (1 - (ss(1 - dn, 1, x) if dn else 0 * x)); c = np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2)]); return u0 + (u1 - u0) * np.interp(np.clip((T - t0) / (t1 - t0), 0, 1), x, c / c[-1])
def wob(T, f, seed, n=4): g = np.random.default_rng(seed); return sum(np.sin(2 * np.pi * f * g.uniform(.6, 1.5) * T + g.uniform(0, 6.28)) for _ in range(n)) / n ** .5
def perp(v, n): return unit(v - n * (v * n).sum(-1, keepdims=True))
def turn(f, u, yaw, pitch):                                         # look direction from a body frame, yaw to the left, pitch up
    l = np.cross(u, f); c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]; h = f * c + l * s; return h * np.cos(pitch)[:, None] + u * np.sin(pitch)[:, None]
D = np.radians
# ------------------------------------------------------------------ surfaces for feet and eyes
def load(n, k='m_v'): d = np.load(GEO + n + '.npz'); v = d[k]; return v[np.unique(d['m_f'])] if k == 'm_v' else v     # drop vertices no face uses
class Top:                                                          # upper skin of a near-horizontal limb: z(x, y)
    def __init__(s, file, ax): v = load(file); a = np.interp(v[:, 0], *ax); v = v[v[:, 2] > a]; s.k = cKDTree(v[:, :2]); s.z = v[:, 2]
    def __call__(s, x, y): d, i = s.k.query(np.stack([x, y], -1), k=8, workers=-1); return s.z[i].max(-1)
_s = np.linspace(0, 5, 2000); LIMB = Top('limb', (limb_axis(_s)[:, 0], limb_axis(_s)[:, 2])); LAND = Top('land', (land_axis(_s)[:, 0], land_axis(_s)[:, 2]))
_t = load('trunk'); _t = _t[_t[:, 2] < 6.9]; _a = np.arctan2(_t[:, 1], _t[:, 0]); _r = np.hypot(_t[:, 0], _t[:, 1]); TK = cKDTree(np.stack([_a * .33, _t[:, 2]], 1))
def trunk_fine(a, z): d, i = TK.query(np.stack([np.asarray(a) * .33, z], -1), k=10, workers=-1); return _r[i].max(-1) - .001
_hb, _ea, _ez = np.histogram2d(_a, _t[:, 2], bins=(120, 350), range=((-np.pi, np.pi), (0, 7)), weights=_r); _hn = np.histogram2d(_a, _t[:, 2], bins=(120, 350), range=((-np.pi, np.pi), (0, 7)))[0]
_g = (gaussian_filter(_hb, (1.6, 2.2), mode=('wrap', 'nearest')) / (gaussian_filter(_hn, (1.6, 2.2), mode=('wrap', 'nearest')) + 1e-9))
from scipy.interpolate import RegularGridInterpolator
_ri = RegularGridInterpolator(((_ea[1:] + _ea[:-1]) / 2, (_ez[1:] + _ez[:-1]) / 2), _g, bounds_error=False, fill_value=None)
def trunk_soft(a, z): return _ri(np.stack(np.broadcast_arrays(a, z), -1))
_n = np.load(GEO + 'ground.npz')['near_v'][:, 2].reshape(len(np.arange(-.45, 4.45, .0055)), -1)
def gz(x, y):
    fx = np.clip((np.asarray(x, float) + .45) / .0055, 0, _n.shape[0] - 1.001); fy = np.clip((np.asarray(y, float) + .85) / .0055, 0, _n.shape[1] - 1.001); i, j = fx.astype(int), fy.astype(int); a, b = fx - i, fy - j; return (_n[i, j] * (1 - a) + _n[i + 1, j] * a) * (1 - b) + (_n[i, j + 1] * (1 - a) + _n[i + 1, j + 1] * a) * b
# trunk -> root -> forest floor as one profile curve, w = metres (negative on the trunk, 0 at the foot of the root)
AZ0 = D(36.5); zz = np.arange(2.9, .075, -.005); rr = trunk_soft(np.full(len(zz), AZ0), zz); P0 = np.stack([rr * np.cos(AZ0), rr * np.sin(AZ0), zz], 1); sg = np.arange(.10, LEN + .5, .005); pg = PATH_A + U * sg[:, None]; P1 = np.column_stack([pg, gaussian_filter1d(gz(*pg.T), 12) + .008]); PP = np.concatenate([P0, P1]); q = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(PP, axis=0), axis=1))]); wq = np.arange(0, q[-1], .004); B = np.stack([np.interp(wq, q, PP[:, i]) for i in range(3)], 1); B = gaussian_filter1d(B, 9, axis=0, mode='nearest'); W0 = q[len(P0)] - .10; wq = wq - W0
BT = unit(gaussian_filter1d(np.gradient(B, axis=0), 9, axis=0, mode='nearest')); BL = unit(np.cross(Z, np.array([np.cos(AZ0), np.sin(AZ0), 0])))[None] + 0 * B; BL = unit(gaussian_filter1d(np.where(wq[:, None] < 0, BL, np.append(Vn, 0)[None]), 20, axis=0)); BN = unit(np.cross(BT, BL)); wA = float(np.interp(LEN, sg, wq[-1] - (sg[-1] - sg)))
def prof(w): f = lambda A: np.stack([np.interp(w, wq, A[:, i]) for i in range(3)], -1); return f(B), unit(f(BT)), unit(f(BN)), unit(f(BL))
def surf_run(w, lat):                                               # exact foot surface along that curve
    p, t, n, l = prof(w); p = p + l * np.asarray(lat)[..., None]; a, z = np.arctan2(p[..., 1], p[..., 0]), p[..., 2]; r = trunk_fine(a, z); tr = np.stack([r * np.cos(a), r * np.sin(a), z], -1); g = np.stack([p[..., 0], p[..., 1], gz(p[..., 0], p[..., 1]) + .011], -1); k = ss(-.16, -.02, np.asarray(w))[..., None]; return tr * (1 - k) + g * k, n, t
def surf_limb(s, lat): a = limb_axis(np.asarray(s, float)); r = limb_r(np.asarray(s, float)); y = a[..., 1] + lat; z = LIMB(a[..., 0], y); n = unit(np.stack([0 * r, np.asarray(lat) / r, np.sqrt(np.clip(1 - (lat / r) ** 2, .1, 1))], -1)); return np.stack([a[..., 0], y, z], -1), n, np.array([1., 0, .07]) + 0 * n
def surf_land(s, lat): a = land_axis(np.asarray(s, float)); r = .012 + .05 * (np.asarray(s, float) / 3.4) ** .7; y = a[..., 1] + lat; z = LAND(a[..., 0], y); n = unit(np.stack([0 * r, np.clip(np.asarray(lat) / r, -.8, .8), .75 + 0 * r], -1)); return np.stack([a[..., 0], y, z], -1), n, np.array([1., 0, .1]) + 0 * n
# ------------------------------------------------------------------ feet
FX = {k: flexes(k) for k in ('land', 'press', 'reach', 'tuck', 'relax', 'grip', 'hook')}
def fmix(*kw):                                                      # weighted mixture of named finger poses
    s = sum(w for _, w in kw) + 1e-9; return sum(FX[k][0] * (w / s)[:, None, None] for k, w in kw), sum(FX[k][1] * (w / s)[:, None] for k, w in kw)
def feet(T, ev, surf, sd, arc=.030, stance='press'):
    """ev: footfalls (touch, lift, u, lat); between them the paw swings forward with an arc and unfolds before contact."""
    ev = sorted(ev); n = len(T); t0 = np.array([e[0] for e in ev]); t1 = np.array([e[1] for e in ev]); u = np.array([e[2] for e in ev]); la = np.array([e[3] for e in ev]); k = np.clip(np.searchsorted(t0, T, 'right') - 1, 0, len(ev) - 1); k2 = np.minimum(k + 1, len(ev) - 1); sw = np.clip((T - t1[k]) / np.maximum(t0[k2] - t1[k], 1e-3), 0, 1) * (k2 > k); e = ss(0, .88, sw)
    uu = u[k] + (u[k2] - u[k]) * e; ll = la[k] + (la[k2] - la[k]) * e; p, nn, tt = surf(uu, ll); dst = np.abs(u[k2] - u[k]); h = np.minimum(arc, .22 * dst + .004) * np.sin(np.pi * sw ** .8) ** 1.2; tt = perp(tt, nn); lt = np.cross(nn, tt); dr = np.where(np.gradient(uu) < 0, -1, 1); sgn = np.sign(np.median(np.diff(u))) if len(u) > 1 else 1
    f = tt * sgn; lt = np.cross(nn, f); pit = D(-38) * np.exp(-((sw - .12) / .13) ** 2) + D(20) * np.exp(-((sw - .74) / .17) ** 2); pit = np.where(sw > 0, pit, 0); x = unit(f + lt * sd * -.10); x = x * np.cos(pit)[:, None] + nn * np.sin(pit)[:, None]; z = nn * np.cos(pit)[:, None] - f * np.sin(pit)[:, None]
    F, S = fmix((stance, np.where((sw <= 0) | (sw >= 1), 1., 0) + ss(.90, 1, sw)), ('tuck', ss(.02, .22, sw) * (1 - ss(.38, .62, sw))), ('reach', ss(.40, .66, sw) * (1 - ss(.92, 1, sw))), ('relax', ss(0, .08, sw) * (1 - ss(.1, .25, sw)) + .02)); return dict(w=p + nn * (.0042 + h[:, None]), x=x, z=z, F=F, S=S)
def gait(T, u, L, a0, a1, off, duty, reach, lat, g, ph0=0.):
    """Footfalls of a bounding run while u(t) moves (either direction). off: phase of this paw; returns events and phase."""
    sg = np.sign(u[a1] - u[a0]); du = np.abs(u - u[a0]); du[:a0] = 0; ph = ph0 + np.maximum.accumulate(du) / L; m = slice(a0, a1); tp, uu = T[m], u[m]; pp = ph[m] + 1e-9 * np.arange(a1 - a0); E = []
    for k in range(int(np.floor(pp[0] - off)) + 1, int(np.floor(pp[-1] - off)) + 1): tk = np.interp(k + off, pp, tp); tl = np.interp(k + off + duty, pp, tp); E.append((tk, max(tl, tk + .035), np.interp(tk, tp, uu) + sg * (reach + g.normal(0, .006)), lat + g.normal(0, .003)))
    return E, ph
def mixp(a, b, w): w = np.asarray(w); q = {k: a[k] * (1 - (v := w[(...,) + (None,) * (a[k].ndim - 1)])) + b[k] * v for k in a}; return q
def body(eye, f, u, sd, fw, la, up, x, z, F, S):                    # paw pose given in the body frame of the eye
    l = np.cross(u, f); c = lambda v: f * v[:, :1] + l * v[:, 1:2] * sd + u * v[:, 2:]; n = len(eye); a = lambda v: np.broadcast_to(np.asarray(v, float), (n, 3)); return dict(w=eye + c(np.stack(np.broadcast_arrays(fw, la, up, np.zeros(n))[:3], 1)), x=unit(c(a(x))), z=unit(c(a(z))), F=F, S=S)
one = lambda T: np.ones(len(T))
# ================================================================== part 1: hollow -> limb -> leap -> landing
def part1():
    T = np.arange(0, CUTS[0] + .05, DT); g = np.random.default_rng(1); n = len(T); i = lambda t: int(round(t / DT))
    ax = lambda s, h: limb_axis(s) + Z * (limb_r(s) + h)[:, None]
    # --- along the limb
    s = np.where(T < 5.85, leg(T, 4.05, 5.80, .40, 2.34, .20, .20), leg(T, 6.10, 7.90, 2.34, 4.37, .20, .22)); h = keys(T, [(3.2, .056), (4.1, .063), (5.9, .068), (6.0, .068), (7.9, .062), (9.05, .060), (9.45, .040), (9.56, .052)]); spd = gaussian_filter1d(np.gradient(s, DT), 20); en = np.clip(spd / 1.1, 0, 1)
    eL, ph1 = gait(T, s, 1.94 / 6, i(4.05), i(5.82), .02, .34, .106, .021, g); eR, _ = gait(T, s, 1.94 / 6, i(4.05), i(5.82), .10, .34, .101, -.022, g); eL2, ph2 = gait(T, s, 2.03 / 6, i(6.08), i(7.92), .02, .34, .106, .017, g); eR2, _ = gait(T, s, 2.03 / 6, i(6.08), i(7.92), .10, .34, .101, -.018, g); ph = np.where(T < 5.9, ph1, ph2)
    bob = -.0115 * np.cos(2 * np.pi * (ph - .15)) * en; run = ax(np.minimum(s + keys(T, [(7.9, 0), (8.6, .03), (9.3, .015), (9.52, .055), (9.6, .06)]), 4.6), h + bob); run[:, 1] = gaussian_filter1d(run[:, 1], 40) + .019 * np.sin(2 * np.pi * 1.75 * (T - 8.42)) * ss(8.42, 8.55, T) * (1 - ss(9.10, 9.32, T))
    # --- hollow
    hol = keys(T, [(0, (.045, .046, 6.499)), (1.35, (.045, .046, 6.499)), (1.62, (.047, .040, 6.522)), (1.95, (.058, .026, 6.541)), (2.30, (.072, .020, 6.545)), (2.62, (.125, .008, 6.556)), (2.90, (.190, .000, 6.566)), (3.04, (.235, -.005, 6.567)), (3.15, (.272, -.005, 6.569)), (3.29, (.316, .000, 6.576)), (3.55, tuple(ax(np.array([.375]), np.array([.057]))[0])), (4.06, tuple(ax(np.array([.40]), np.array([.063]))[0]))], .03)
    sn = ss(1.7, 1.8, T) * (1 - ss(2.35, 2.45, T)); hol[:, 2] += .0011 * np.sin(2 * np.pi * 7.5 * T) * sn + .0012 * np.sin(2 * np.pi * .9 * T) * (1 - ss(1.3, 1.7, T))
    # --- ballistic leap in slow motion
    tl, tf = 9.56, 12.16; dur = tf - tl; A = run[i(tl)]; G1 = land_axis(np.array([.42]))[0] + Z * (.022 + .050); Tf = .655; x = np.linspace(0, dur, 4001); a = .145; wsp = a + (1 - a) * ((1 - ss(.03, .34, x)) + ss(dur - .24, dur - .02, x)); I = np.concatenate([[0], np.cumsum((wsp[1:] + wsp[:-1]) / 2) * (x[1] - x[0])]); I *= Tf / I[-1]; p = np.interp(T - tl, x, I); v0 = (G1 - A) / Tf + Z * .5 * 9.81 * Tf; fl = A + v0 * p[:, None] - Z * (.5 * 9.81 * p ** 2)[:, None]; slow = np.where((T > tl) & (T < tf), np.interp(T - tl, x, wsp * Tf / np.trapezoid(wsp, x)), 1.)
    # --- landing: the limb gives way and swings back
    td = np.clip(T - tf, 0, None); sag = -.055 * np.exp(-td * 3.6) * np.sin(2 * np.pi * 3.1 * td); la = land_axis(.42 + .17 * (1 - np.exp(-td * 9))); lnd = la + Z * (.030 + .044 - .020 * np.exp(-((td - .07) / .06) ** 2) + sag)[:, None]
    eye = np.where((T < 4.05)[:, None], hol, np.where((T < tl)[:, None], run, np.where((T < tf)[:, None], fl, lnd))); eye = gaussian_filter1d(eye, .011 / DT, axis=0, mode='nearest')
    f0 = np.array([1., 0, 0]) + 0 * eye; tg = unit(gaussian_filter1d(np.gradient(limb_axis(s + .06), axis=0) + np.array([1e-7, 0, 0]), 60, axis=0)); k = ss(4.0, 4.4, T) * (1 - ss(9.3, 9.8, T)); tg[:, 2] *= .6; f0 = unit(f0 * (1 - k[:, None]) + tg * k[:, None]); u0 = perp(Z + 0 * eye, f0)
    yaw = sacc(T, [(1.40, 2, .5), (1.98, 26, .16), (2.26, -5, .20), (3.20, 40, .20), (3.44, 34, .1), (3.62, -36, .22), (3.94, -2, .17), (4.62, 5, .10), (5.12, -4, .10), (5.72, -48, .18), (6.02, -40, .08), (6.13, 3, .17), (6.75, -5, .10), (7.30, 4, .10), (7.98, 34, .18), (8.34, 0, .19), (8.9, -2, .1), (10.35, 5, .55), (11.2, -3, .5), (12.24, 9, .12), (12.52, -7, .12)], -12.)
    pit = sacc(T, [(1.40, 4, .5), (1.98, -8, .16), (2.26, 0, .2), (3.20, -8, .2), (3.62, -14, .22), (3.94, -15, .17), (5.72, -20, .18), (6.02, -26, .08), (6.13, -15, .17), (7.98, -46, .18), (8.34, -9, .19), (8.98, -11, .12), (9.40, -4, .14), (9.85, -14, .6), (10.6, -27, .8), (11.55, -17, .5), (12.14, -31, .07), (12.24, -13, .16), (12.52, -20, .1)], -3.)
    rol = sacc(T, [(1.36, 6, .55), (1.98, -5, .16), (2.26, 1, .2), (3.20, -4, .2), (3.62, 4, .22), (3.94, 0, .17), (5.72, 6, .18), (6.13, 0, .17), (7.98, -7, .18), (8.34, 0, .19), (9.65, 5, .7), (10.9, -5, .9), (12.05, 3, .1), (12.24, -6, .12), (12.5, 2, .2)], 27.)
    pit = pit + en * 1.3 * np.sin(2 * np.pi * (ph - .05)) + .10 * wob(T, 1.3, 3) + en * .22 * wob(T, 15, 4) - 4.5 * np.exp(-td * 12) * np.sin(2 * np.pi * 9 * td) * (td > 0); yaw = yaw + .15 * wob(T, 1.1, 5) + en * .25 * wob(T, 13, 6) + (td > 0) * 1.2 * np.exp(-td * 6) * wob(T, 8, 9); rol = rol + en * .9 * np.sin(np.pi * ph) + .15 * wob(T, .9, 7)
    foc = np.exp(sacc(T, [(1.12, np.log(.24), .55), (1.98, np.log(.13), .2), (2.26, np.log(.9), .25), (3.20, np.log(2.6), .35), (3.62, np.log(3.0), .3), (3.94, np.log(.40), .3), (5.75, np.log(2.6), .25), (6.13, np.log(.40), .25), (7.98, np.log(6.), .28), (8.34, np.log(.17), .25), (8.72, np.log(2.55), .38), (9.9, np.log(1.6), .5), (10.40, np.log(.125), .45), (11.35, np.log(.50), .45), (11.95, np.log(.17), .3)], np.log(.056)))
    fst = keys(T, [(0, 22.), (1.15, 20.), (1.75, 10.), (3.1, 11.), (3.9, 18), (4.3, 26), (5.6, 26), (6.0, 13), (6.3, 26), (7.8, 24), (8.2, 11), (9.4, 11), (9.9, 24), (10.35, 80), (11.2, 80), (11.7, 60), (12.1, 50), (12.8, 45)]); ev = keys(T, [(0, 3.6), (1.2, 3.5), (2.2, 2.9), (2.75, 2.2), (3.12, 1.3), (3.35, .35), (3.7, -.10), (4.2, -.10), (5.6, -.05), (8., 0), (9.5, 0), (11, .05), (12.8, .0)])
    lid = keys(T, [(0, 1), (.22, 1), (.62, .50), (.78, .52), (.95, 1), (1.02, 1), (1.34, .10), (1.6, 0), (2.10, 0), (2.17, 1), (2.27, 0), (6.02, 0), (6.08, .95), (6.16, 0), (12.62, 0), (12.78, 1), (12.9, 1)])
    # --- paws
    cr = [((2.80, 3.34, .298, -.020), (3.46, 9e9, .478, -.022)), ((2.97, 3.52, .316, .021), (3.66, 9e9, .492, .021))]; P = {}
    for sd, c, e1, e2, ph_, u2 in ((-1, cr[0], eR, eR2, .04, 4.452), (1, cr[1], eL, eL2, 0., 4.465)):
        E = sorted([c[0], (c[1][0], e1[0][0] - .10, c[1][2], c[1][3])] + e1 + [(5.71 + ph_, 6.12 + ph_, 2.34 + .072 - ph_ * .2, .021 * sd)] + e2 + [(7.75 + ph_, 9.63, u2, .013 * sd)]); E = [e if j == len(E) - 1 else (e[0], min(e[1], E[j + 1][0] - .05), e[2], e[3]) for j, e in enumerate(E)]
        L = feet(T, E, surf_limb, sd); F, S = fmix(('tuck', one(T))); hid = body(eye, f0, u0, sd, .012, .020, -.066, (.8, 0, -.5), (.4, 0, .9), F, S); w = ss(2.46, 2.80 if sd < 0 else 2.97, T); L = mixp(hid, L, w)
        F, S = fmix(('tuck', 1 - ss(9.95, 10.45, T)), ('reach', ss(9.95, 10.45, T)), ('land', ss(11.8, 12.1, T))); e = ss(9.80, 10.55, T); r2 = keys(T, [(9.8, 0), (10.6, 1), (11.5, .82), (12.1, 1.1)]); d = .0025 * wob(T, .9, 20 + sd); air = body(eye, f0, u0, sd, .030 + .066 * r2 + d + (.006 if sd > 0 else 0), .021 + .011 * r2, -.058 + .024 * r2 + d - .020 * ss(11.7, 12.16, T), (.95, .10, .20), (-.18, .16, .95), F, S); L = mixp(L, air, ss(9.60, 9.72, T))
        H = feet(T, [(tf + (.0 if sd < 0 else .03), 9e9, .512 if sd < 0 else .530, .010 * sd)], surf_land, sd, stance='hook'); H['w'] = H['w'] + Z * sag[:, None]; L = mixp(L, H, ss(tf - .10, tf + (.0 if sd < 0 else .03), T)); P[sd] = L
    return dict(T=T, eye=eye, fwd=turn(f0, u0, D(yaw), D(pit)), up=u0, roll=D(rol), foc=foc, fst=fst, ev=ev, lid=lid, fb=f0, ub=u0, P=P, slow=slow, sag=sag, hop=0 * T, sync=np.array([[0, 0, 0, 0]]), steps=[(t, 0) for t in [e[0] for e in eL + eL2 + eR + eR2] + [2.80, 2.97, 3.46, 3.66, 5.71, 5.75, 7.75, 7.79, tf, tf + .03]])
# ================================================================== part 2: down the trunk, the forest floor, the acorn, the hawk, home
def part2():
    T = np.arange(CUTS[0] - .05, CUTS[1] + .12, DT); g = np.random.default_rng(2); i = lambda t: int(round((t - T[0]) / DT)); wS = wA - .150; w0 = float(np.interp(-2.12, -B[:, 2], wq)); wl = wA - LEN + 1.34
    w = np.where(T < 14.30, leg(T, 12.72, 14.30, w0, .12, .10, 0), np.where(T < 20., leg(T, 14.30, 16.72, .12, wS, 0, .24), np.where(T < 24.86, leg(T, 23.62, 24.86, wS - .02, .02, .16, 0), leg(T, 24.86, 26.1, .02, -2.62, 0, 0)))); w = gaussian_filter1d(w, .035 / DT); spd = np.gradient(w, DT); en = np.clip(np.abs(spd) / 1.3, 0, 1)
    eL, p1 = gait(T, w, .262, 0, i(14.25), .02, .42, .112, .025, g); eR, _ = gait(T, w, .262, 0, i(14.25), .40, .42, .107, -.025, g); n2 = round((wS - .12) / .41); L2 = (w[i(16.74)] - w[i(14.25)]) / (n2 + .10); eL2, p2 = gait(T, w, L2, i(14.25), i(16.76), .02, .30, .108, .022, g); eR2, _ = gait(T, w, L2, i(14.25), i(16.76), .10, .30, .100, -.024, g); L3 = .52; eL3, p3 = gait(T, w, L3, i(23.62), i(24.86), .30, .26, .114, -.022, g); eR3, _ = gait(T, w, L3, i(23.62), i(24.86), .40, .26, .106, .024, g); eL4, p4 = gait(T, w, .36, i(24.86), i(26.08), .25, .36, .118, -.025, g); eR4, _ = gait(T, w, .36, i(24.86), i(26.08), .62, .36, .113, .025, g)
    ph = np.where(T < 14.25, p1, np.where(T < 20, p2, np.where(T < 24.86, p3, p4))); amp = np.where(T < 14.25, .007, np.where(T < 20, .026, np.where(T < 24.86, .030, .008))); amp = gaussian_filter1d(amp, 60); off = np.where((T > 14.25) & (T < 24.86), np.where(T < 20, .12, .42), .15)
    p, t, n, l = prof(w); h = keys(T, [(12.7, .066), (14.2, .064), (14.5, .072), (16.3, .072), (16.75, .068), (23.5, .068), (23.8, .074), (24.8, .074), (25.0, .066), (26.1, .066)]); bob = -amp * np.cos(2 * np.pi * (ph - off)) * en + .7 * amp * en * (T > 14.25) * (T < 24.86)
    jump = .062 * np.exp(-((w - wl) / .17) ** 2) * (np.abs(spd) > .3); jump = gaussian_filter1d(jump, 25); ret = ss(23.5, 23.8, T) * (1 - ss(24.7, 25., T)); lat = .030 * np.sin((w + .4) * 2.4) * ss(.1, .5, w) * (1 - ss(wS - .5, wS, w)) * (1 - ret) + .045 * ret * ss(.1, .6, w); eye = p + n * (h + bob + jump)[:, None] + l * lat[:, None]
    # --- at the acorn: offsets (forward, left, up) from the stop
    f, lf, up = t[i(16.8)], l[i(16.8)], n[i(16.8)]; f = unit(np.append(U, 0)); lf = np.append(Vn, 0); up = Z; o = keys(T, [(16.70, (0, 0, 0)), (17.0, (.006, 0, .004)), (17.35, (.055, .012, -.012)), (17.62, (.064, .010, -.016)), (17.95, (.050, -.006, -.010)), (18.22, (.030, 0, .004)), (18.72, (.028, 0, .006)), (19.35, (.000, 0, .040)), (19.9, (-.004, .002, .044)), (21.2, (-.006, 0, .043)), (21.55, (-.008, 0, .040)), (21.85, (-.022, 0, .018)), (23.4, (-.024, 0, .016)), (23.62, (0, 0, 0))], .035)
    sn = ss(17.3, 17.4, T) * (1 - ss(18.05, 18.15, T)); fr = ss(21.5, 21.6, T) * (1 - ss(23.4, 23.5, T)); o[:, 0] += .0016 * np.sin(2 * np.pi * 7.2 * T) * sn; o[:, 2] += .0010 * np.sin(2 * np.pi * 7.2 * T + 1) * sn + .0009 * np.sin(2 * np.pi * 1.1 * T) * ss(18.8, 19.2, T) * (1 - ss(21.3, 21.5, T)) + .00035 * wob(T, 14, 31) * fr; eye = eye + f * o[:, :1] + lf * o[:, 1:2] + up * o[:, 2:]; eye = gaussian_filter1d(eye, .010 / DT, axis=0, mode='nearest')
    a = np.pi * mj((T - 23.46) / .34); f0 = unit(gaussian_filter1d(t, 22, axis=0)); u0 = perp(unit(gaussian_filter1d(n, 22, axis=0)), f0); l0 = np.cross(u0, f0); fb = f0 * np.cos(a)[:, None] - l0 * np.sin(a)[:, None]; fb = np.where((T > 23.82)[:, None], -f0, fb)
    pit = sacc(T, [(13.55, 9, .4), (14.02, 2, .3), (14.42, -14, .22), (15.2, -11, .12), (15.45, -15, .14), (16.45, -20, .2), (16.98, -26, .14), (17.30, -33, .25), (17.70, -30, .1), (18.12, -27, .2), (18.75, -22, .5), (19.4, -18, .4), (20.3, -20, .3), (21.42, -15, .10), (21.86, 38, .17), (22.18, 55, .45), (22.62, 67, .35), (23.40, 0, .22), (23.72, -13, .14), (24.55, -7, .2), (24.86, 2, .2), (25.3, 6, .2)], -9.)
    yaw = sacc(T, [(13.35, 7, .11), (13.75, -4, .11), (14.42, 0, .16), (14.95, -5, .10), (15.55, 6, .10), (16.0, 0, .12), (16.98, 5, .12), (17.30, -2, .2), (18.12, 1, .15), (19.55, 5, .15), (20.25, -4, .16), (20.8, 0, .13), (21.42, 9, .10), (21.86, -5, .17), (22.18, 0, .3), (22.62, 7, .5), (23.44, 0, .2), (24.2, -4, .1), (25.0, 5, .12), (25.5, -3, .12)], 3.)
    rol = sacc(T, [(13.35, 3, .2), (14.3, 0, .3), (16.98, 5, .14), (17.7, -4, .16), (18.12, 0, .2), (19.55, -3, .2), (20.25, 4, .2), (21.42, 0, .12), (21.86, -4, .17), (22.62, 4, .5), (23.44, 9, .12), (23.72, 0, .2)], 0.)
    pit = pit + en * 1.5 * np.sin(2 * np.pi * (ph - .05)) + .10 * wob(T, 1.2, 33) + en * .25 * wob(T, 14, 34) + .05 * wob(T, 13, 36) * fr; yaw = yaw + .15 * wob(T, 1.0, 35) + en * .28 * wob(T, 12, 37) + .05 * wob(T, 12, 38) * fr; rol = rol + en * 1.1 * np.sin(np.pi * ph) + .15 * wob(T, .8, 39)
    foc = np.exp(sacc(T, [(13.6, np.log(.9), .4), (14.4, np.log(.45), .3), (16.4, np.log(.17), .35), (17.3, np.log(.092), .28), (18.12, np.log(.115), .2), (18.8, np.log(.066), .5), (20.62, np.log(.40), .3), (20.98, np.log(.064), .25), (21.42, np.log(.30), .14), (21.86, np.log(7.), .25), (23.45, np.log(.5), .25)], np.log(.55))); fst = keys(T, [(12.7, 26), (14.3, 26), (16.4, 24), (16.9, 17), (17.4, 20), (18.15, 34), (18.6, 34), (19.4, 20), (21.4, 18), (21.9, 11), (23.4, 14), (23.8, 26), (26.1, 26)])
    ev = keys(T, [(12.7, -.15), (13.9, -.05), (14.5, .25), (16.2, .35), (17.2, .32), (18.6, .36), (19.4, .52), (21.3, .52), (21.5, .42), (21.9, -.35), (23.3, -.45), (23.6, .1), (24.2, .1), (25., -.05), (26.1, -.1)]); lid = keys(T, [(12.6, 1), (12.80, 1), (12.90, 0), (17.02, 0), (17.08, .95), (17.17, 0), (20.18, 0), (20.24, .95), (20.33, 0), (25.86, 0), (25.98, 1), (26.2, 1)])
    # --- acorn and paws
    q = np.array([ACORN[0], ACORN[1], float(gz(*ACORN)) + .0125]); hold = eye + f * .0605 - Z * .0235; li = ss(18.74, 19.32, T); ac = q * (1 - li[:, None]) + hold * li[:, None] + Z * (.010 * np.sin(np.pi * li))[:, None]; mo = ss(21.72, 22.0, T); ac = ac * (1 - mo[:, None]) + (eye - Z * .055 + f * .012) * mo[:, None]; gone = T > 23.0; P = {}
    r1 = sacc(T, [(18.76, -30, .55), (19.62, 12, .40), (20.36, 48, .42), (20.92, 20, .3)], 0.); r2 = sacc(T, [(19.62, 70, .45), (20.36, 150, .5)], 0.); tip = sacc(T, [(19.62, 6, .42), (20.36, -21, .46)], 38.)         # nut turned over towards the face in two quick grips
    for sd, e in ((1, eL + eL2), (-1, eR + eR2)):
        e = sorted(e); e = [v if j == len(e) - 1 else (v[0], min(v[1], e[j + 1][0] - .045), v[2], v[3]) for j, v in enumerate(e)]; e[-1] = (e[-1][0], 18.20, wS + .083 + (.006 if sd > 0 else 0), .023 * sd); L = feet(T, e, surf_run, sd, arc=.040)
        x0, z0 = unit(f * .86 - Z * .42 - lf * sd * .10), unit(lf * sd * .78 + Z * .60 + f * .1); x1, z1 = unit(f * .60 + Z * .64 - lf * sd * .16), unit(lf * sd * .93 - f * .30 + Z * .12); k = ss(18.74, 19.32, T)[:, None]; x = unit(x0 * (1 - k) + x1 * k); z = unit(z0 * (1 - k) + z1 * k); wg = sum(np.exp(-((T - c) / .085) ** 2) for c in ((19.70, 20.42) if sd > 0 else (19.86, 20.60, 21.0))); opn = 1 - ss(18.52, 18.70, T) + .55 * wg
        F, S = fmix(('grip', 1.02 - np.clip(opn, 0, 1)), ('reach', np.clip(opn, 0, 1) * .75), ('relax', np.clip(opn, 0, 1) * .25)); rch = np.sin(np.pi * ss(18.14, 18.60, T)); G = dict(w=ac + lf * sd * (.0137 + .0085 * np.clip(opn, 0, 1))[:, None] - x * (.0085 - .004 * wg[:, None]) + z * .0018 + Z * (.016 * rch)[:, None], x=x + 0 * eye, z=z + 0 * eye, F=F, S=S); L = mixp(L, G, ss(18.20, 18.56, T))
        e3 = sorted((eL3 + eL4) if sd < 0 else (eR3 + eR4)); e3 = [v if j == len(e3) - 1 else (v[0], min(v[1], e3[j + 1][0] - .045), v[2], v[3]) for j, v in enumerate(e3)]; e3 = [(23.45, 23.66, wS - .06, -.022 * sd)] + e3; H = feet(T, e3, surf_run, sd, arc=.040); L = mixp(L, H, (T > 22.6) * 1.); P[sd] = L
    # with the body turned round, the left paw is on the other side of the path: swap by sign of lat (handled above)
    return dict(T=T, eye=eye, fwd=turn(fb, u0, D(yaw), D(pit)), up=u0, roll=D(rol), foc=foc, fst=fst, ev=ev, lid=lid, fb=fb, ub=u0, P=P, slow=one(T), sag=0 * T, ac=ac, r1=D(r1), r2=D(r2), tip=D(tip), acon=(T > 18.6) * 1., gone=gone * 1., steps=[(v[0], 1 if v[0] < 14.25 else 2) for v in eL + eR + eL2 + eR2] + [(v[0], 2) for v in eL3 + eR3] + [(v[0], 1) for v in eL4 + eR4])
# ================================================================== part 3: up the last metre, into the hollow, sleep
def part3():
    T = np.arange(CUTS[1] - .05, END + .05, DT); g = np.random.default_rng(3); i = lambda t: int(round((t - T[0]) / DT)); t1 = 26.98
    z = leg(T, 25.9, t1, 4.92, 6.50, 0, .16); az = D(keys(T, [(25.9, 47), (26.4, 41), (26.8, 36), (27.0, 33)], .03)); dz = .01; r = trunk_soft(az, z); drz = (trunk_soft(az, z + dz) - trunk_soft(az, z - dz)) / (2 * dz); er = np.stack([np.cos(az), np.sin(az), 0 * az], 1); n = unit(er - Z * drz[:, None]); n = unit(gaussian_filter1d(n, 40, axis=0)); s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(z), .3 * np.diff(az)))]); sp = np.gradient(s, DT); en = np.clip(sp / 1.4, 0, 1)
    tr = np.stack([r * np.cos(az), r * np.sin(az), z], 1) + n * .064
    ho = keys(T, [(26.90, tuple(tr[i(26.90)])), (27.03, (.342, .108, 6.576)), (27.15, (.306, .026, 6.574)), (27.23, (.268, -.004, 6.569)), (27.34, (.222, -.004, 6.566)), (27.48, (.176, .000, 6.550)), (27.62, (.160, .000, 6.540)), (28.40, (.158, .000, 6.538)), (28.62, (.120, .012, 6.545)), (28.90, (.070, .030, 6.535)), (29.35, (.058, .038, 6.512)), (30.1, (.056, .040, 6.507))], .028); k = ss(26.88, 26.98, T)[:, None]
    surf = lambda u, la: (lambda zz, aa: (np.stack([(q := trunk_fine(aa, zz)) * np.cos(aa), q * np.sin(aa), zz], -1), np.stack([np.cos(aa), np.sin(aa), 0 * aa], -1), np.stack([0 * aa, 0 * aa, 1 + 0 * aa], -1)))(np.interp(u, s, z) + np.clip(np.asarray(u) - s[-1], 0, None), np.interp(u, s, az) + np.asarray(la) / .32)
    eL, ph = gait(T, s, .345, 0, i(26.9), .22, .36, .118, -.025, g); eR, _ = gait(T, s, .345, 0, i(26.9), .60, .36, .113, .025, g); tr = tr + n * (-.008 * np.cos(2 * np.pi * (ph - .15)) * en)[:, None]; eye = tr * (1 - k) + ho * k; eye[:, 2] += .0010 * np.sin(2 * np.pi * .85 * T) * ss(27.6, 28., T); eye = gaussian_filter1d(eye, .011 / DT, axis=0, mode='nearest')
    f0 = perp(Z + 0 * eye, n); pt = np.load(GEO + 'nest.npz')['M'][-1][:3, 3].astype(float); L = [(25.9, None), (26.75, (-.90, -.42, .10)), (27.18, (-1., -.12, -.22)), (27.48, unit(pt - np.array([.16, 0, 6.54]))), (28.17, (.30, -.88, .03)), (28.31, (1., -.10, .06)), (29.0, (1., -.09, .02))]
    fw = turn(f0, n, D(sacc(T, [(26.3, 6, .12), (26.62, 14, .14)], -3.)) + D(.2) * wob(T, 12, 41) * en, D(sacc(T, [(26.35, 9, .2), (26.7, 12, .15)], 4.)) + D(1.4) * np.sin(2 * np.pi * (ph - .05)) * en)
    for (t, v), d in zip(L[1:], (.32, .20, .22, .36, .42, .4)): e = mj((T - t) / d)[:, None]; fw = unit(fw * (1 - e) + unit(np.array(v, float)) * e)
    q = ss(27.3, 27.7, T); fw = unit(turn(fw, Z + 0 * eye, D(.35) * wob(T, 1.1, 51) * q, (D(.40) * np.sin(2 * np.pi * .85 * T + 1.) + D(.22) * wob(T, 2.1, 53)) * q))    # it never holds perfectly still
    upv = unit(n * (1 - (e := mj((T - 26.75) / .32)[:, None])) + Z * e); upv = perp(upv, fw); rol = sacc(T, [(27.5, -4, .2), (28.2, 7, .3), (28.45, 0, .32), (29.05, 16, .8)], 0.) + .2 * wob(T, .8, 43) + en * np.sin(np.pi * ph)
    foc = np.exp(sacc(T, [(26.8, np.log(.3), .2), (27.5, np.log(.104), .25), (28.30, np.log(.9), .40), (29.1, np.log(.2), .7)], np.log(.55))); fst = keys(T, [(25.9, 26), (26.8, 20), (27.4, 20), (28.2, 18), (28.65, 9), (30, 9)]); ev = keys(T, [(25.9, -.1), (26.9, .05), (27.12, .55), (27.38, 1.5), (27.62, 2.2), (28.15, 2.52), (28.6, 2.2), (29.2, 2.3), (30, 2.4)]); lid = keys(T, [(25.9, 1), (26.0, 1), (26.10, 0), (27.42, 0), (27.49, .95), (27.58, 0), (28.92, 0), (29.12, .55), (29.28, .32), (29.42, .50), (29.72, 1), (30.1, 1)])
    # --- the acorn goes on the pile
    pw = ss(27.55, 28.02, T)[:, None]; bf = unit(pt - np.array([.16, 0, 6.54]) + np.array([0, 0, .055])); bl = np.cross(Z, bf); hd = eye + bf * .052 - Z * .036; ac = hd * (1 - pw) + pt * pw; P = {}
    for sd, e in ((-1, eL), (1, eR)):
        e = sorted(e); e = [v if j == len(e) - 1 else (v[0], min(v[1], e[j + 1][0] - .045), v[2], v[3]) for j, v in enumerate(e)]; A = feet(T, e, surf, sd); x = unit(bf * .80 - Z * .30 - bl * sd * .12); zv = unit(bl * sd * .88 + Z * .42); op = ss(28.06, 28.22, T); F, S = fmix(('grip', 1.01 - op), ('reach', op)); bk = ss(28.12, 28.40, T)[:, None]; G = dict(w=ac + bl * sd * (.0137 + .010 * op)[:, None] - x * .0085 + zv * .0018 - (bf * .055 - Z * .012) * bk, x=x + 0 * eye, z=zv + 0 * eye, F=F, S=S); A = mixp(A, G, ss(26.95, 27.20, T))
        F, S = fmix(('relax', one(T))); A = mixp(A, body(eye, np.array([1., 0, 0]) + 0 * eye, Z + 0 * eye, sd, .02, .02, -.08, (.8, 0, -.4), (.3, 0, .9), F, S), ss(28.36, 28.5, T)); P[sd] = A
    fb = unit(f0 * (1 - (e := mj((T - 26.84) / .3)[:, None])) + np.array([-1., 0, 0]) * e + 1e-4); m = T > 28.5; fb = np.where(m[:, None], np.array([1., 0, 0]), fb); ub = unit(n * (1 - e) + Z * e)
    return dict(T=T, eye=eye, fwd=fw, up=upv, roll=D(rol), foc=foc, fst=fst, ev=ev, lid=lid, fb=fb, ub=perp(ub, fb), P=P, slow=one(T), sag=0 * T, ac=ac, r1=0 * T + D(-20), r2=0 * T + 1., tip=0. * T, acon=(T > 27.25) * 1., gone=0. * T, steps=[(v[0], 1) for v in eL + eR])
# ================================================================== sample frames
def rotq(fwd, up, roll):                                            # camera matrix columns: right, up, -forward
    z = -unit(fwd); x = unit(np.cross(up, z)); y = np.cross(z, x); c, s = np.cos(roll)[..., None], np.sin(roll)[..., None]; return np.stack([x * c + y * s, y * c - x * s, z], -1)
def main():
    from scipy.spatial.transform import Rotation as Ro
    PT = [part1(), part2(), part3()]; b = [0, *CUTS, 1e9]; fr = np.arange(NF); tc = fr / FPS; seg = np.searchsorted(b, tc + 1e-6, 'right') - 1; tt = tc[:, None] + np.array([-.25, 0, .25]) / FPS; O = {}
    def S(k, sub=None):
        out = None
        for j, p in enumerate(PT):
            if (sub or {}).get('need') and k not in p: continue
            v = p[k] if sub is None or 'sd' not in sub else p['P'][sub['sd']][k]; m = seg == j; q = np.clip(tt[m], p['T'][0], p['T'][-1]); i = np.clip(((q - p['T'][0]) / DT), 0, len(p['T']) - 1.001); i0 = i.astype(int); a = (i - i0)[(...,) + (None,) * (v.ndim - 1)]; r = v[i0] * (1 - a) + v[i0 + 1] * a
            if out is None: out = np.zeros((NF, 3) + v.shape[1:])
            out[m] = r
        return out
    for k in ('eye', 'foc', 'fst', 'ev', 'lid', 'slow', 'sag', 'fb', 'ub'): O[k] = S(k)
    R = rotq(S('fwd'), S('up'), S('roll')); O['R'] = R; O['quat'] = Ro.from_matrix(R.reshape(-1, 3, 3)).as_quat(scalar_first=True).reshape(NF, 3, 4)
    for k in ('ac', 'r1', 'r2', 'tip', 'acon', 'gone'): O[k] = S(k, dict(need=True))
    hold = gaussian_filter1d(1. * (((tc > 18.10) & (tc < 21.75)) | ((tc > 27.15) & (tc < 28.25))), 3)               # both hands on the acorn: shoulders forward
    for sd, nm in ((1, 'L'), (-1, 'R')):
        w, x, z, F, Sp = (S(k, dict(sd=sd)) for k in ('w', 'x', 'z', 'F', 'S')); x = unit(x); y = unit(np.cross(z, x)); Rw = np.stack([x, y, np.cross(x, y)], -1); f, u, e = O['fb'], O['ub'], O['eye']; l = np.cross(u, f) * sd; sh = e + f * .002 + l * .018 - u * .044; pole = -f * .4 + l * .5 - u; E = np.zeros_like(w)
        dw = w - sh; dn = np.linalg.norm(dw, axis=-1); lim = np.where(dn > .108, .108 + .020 * (1 - np.exp(-(dn - .108) / .020)), dn); w = w + dw * ((lim / dn - 1) * (1 - hold[:, None]))[..., None]          # a paw never outruns the arm: it hangs at full reach until the ground arrives
        for i in np.ndindex(NF, 3): sh[i] = scapula(sh[i], w[i], f[i], u[i], 1 - hold[i[0]]); E[i] = elbow_ik(sh[i], w[i], pole[i])
        O['w' + nm], O['R' + nm], O['e' + nm], O['f' + nm], O['s' + nm], O['h' + nm] = w, Rw, E, F, Sp, sh
    O['tau'] = (np.cumsum(O['slow'][:, 1]) - O['slow'][0, 1])[:, None] / FPS + np.array([-.25, 0, .25]) / FPS * O['slow'][:, 1:2]; O['seg'] = seg
    O['steps'] = np.array(sorted(sum((p['steps'] for p in PT), []))); np.savez(sys.argv[1] + '/track.npz', **{k: v.astype(np.float64) for k, v in O.items()}); report(O)
def report(O):
    import os
    if os.environ.get('SQUIRREL_FAST') == '1':
        print('track baked (fast mode, 900 frames)', flush=True)
        return
    e = O['eye'][:, 1]; v = np.linalg.norm(np.diff(e, axis=0), axis=1) * FPS; R = O['R'][:, 1]; an = np.degrees(np.arccos(np.clip((np.einsum('nij,nij->n', R[1:], R[:-1]) - 1) / 2, -1, 1))); cut = [int(np.ceil(c * FPS)) - 1 for c in CUTS]; v[cut] = 0; an[cut] = 0
    print('speed max %.2f m/s at frame %d; turn max %.1f deg/frame at %d' % (v.max(), v.argmax(), an.max(), an.argmax()))
    K = cKDTree(np.concatenate([load(k)[::3] for k in ('trunk', 'limb', 'land', 'cavity')])); d = K.query(e, workers=-1)[0]; g = e[:, 2] - gz(e[:, 0], e[:, 1]); b = np.minimum(d, np.where((e[:, 0] > -.4) & (e[:, 0] < 4.4) & (e[:, 1] < 3.5) & (e[:, 2] < 1), g, 9)); print('closest wood/ground cm:', ' '.join('%d:%.1f' % (i, b[i] * 100) for i in np.argsort(b)[:12]))
    for nm in 'LR':
        c = np.einsum('nij,ni->nj', R, O['w' + nm][:, 1] - e); ang = np.degrees(np.arctan2(np.abs(c[:, 1]), -c[:, 2])); vis = (-c[:, 2] > .015) & (np.abs(np.arctan2(c[:, 0], -c[:, 2])) < D(50)) & (np.arctan2(c[:, 1], np.hypot(c[:, 0], c[:, 2])) > D(-28)) & (np.arctan2(c[:, 1], np.hypot(c[:, 0], c[:, 2])) < D(28)); s = ''.join('#' if q else '.' for q in vis[::5]); print('paw', nm, 'in frame %d/900' % vis.sum(), s)
if __name__ == '__main__': main()
