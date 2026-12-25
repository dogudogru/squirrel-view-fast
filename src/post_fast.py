"""GPU-accelerated (PyTorch CUDA) + parallel Numba CPU post-processor with zero-PNG direct FFmpeg streaming.
Usage:
  python post_fast.py EXRDIR --out-mp4 ../squirrel_view.mp4 --audio ../build/audio.wav
  python post_fast.py EXRDIR --out-dir ../build/frames [first last step]
"""
import sys, os, time, shutil, argparse, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
try:
    import cv2
except Exception:
    cv2 = None
try:
    import OpenEXR
except Exception:
    OpenEXR = None
try:
    import numba as nb
except Exception:
    class _DummyNB:
        @staticmethod
        def njit(*a, **kw):
            return lambda fn: fn
        prange = range
    nb = _DummyNB()
import scipy.fft as sfft

try:
    import torch
    import torch.nn.functional as F
    _cuda_ok = torch.cuda.is_available() and os.environ.get('SQUIRREL_POST_CPU', '0') != '1'
    if _cuda_ok:
        # Verify numpy<->torch bridge works (guards against NumPy 2 / old PyTorch ABI mismatch)
        import numpy as _np_chk
        _ = torch.from_numpy(_np_chk.zeros(1, dtype=_np_chk.float32)).cuda()
    HAS_CUDA = _cuda_ok
except Exception:
    torch = None
    F = None
    HAS_CUDA = False

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.abspath(os.path.join(HERE, '..', 'build'))
W, H, FPS = 1920, 1080, 30
K = 2 * 21. / 36. * W
PXR = K / 2
HOLLOW = ((-.055, -.135, 6.445), (.284, .135, 6.775))
SUNC = np.array([1.0, .83, .62], np.float32) * 9.5
GLINT = {1: 3., 2: .45}
LO, HI = -14., 8.

def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

def rays(w, h):
    k = W / w
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    X, Y = (x + .5) * k - W / 2, H / 2 - (y + .5) * k
    r = np.hypot(X, Y) + 1e-6; s = r / K; c = np.sqrt(1 - s * s)
    return np.stack([2 * s * c * X / r, 2 * s * c * Y / r, 2 * s * s - 1], -1).astype(np.float32)

# ------------------------------------------------------------------ Numba cached parallel kernels
@nb.njit(parallel=True, fastmath=True, cache=True)
def warp_nb(cam, m, e, Ri, ej, Rj, mx, my, dd):
    h, w = m.shape
    M = Rj.T.astype(np.float32) @ Ri.astype(np.float32)
    o = (Rj.T @ (e - ej)).astype(np.float32)
    k = np.float32(K)
    for y in nb.prange(h):
        for x in range(w):
            a, b, c = cam[y, x]; z = m[y, x]
            X = (M[0, 0] * a + M[0, 1] * b + M[0, 2] * c) * z + o[0]
            Y = (M[1, 0] * a + M[1, 1] * b + M[1, 2] * c) * z + o[1]
            Z = (M[2, 0] * a + M[2, 1] * b + M[2, 2] * c) * z + o[2]
            d = np.sqrt(X * X + Y * Y + Z * Z) + np.float32(1e-9)
            q = k * np.sqrt(max(np.float32(0.), np.float32(.5) * (np.float32(1.) + Z / d))) / (np.sqrt(X * X + Y * Y) + np.float32(1e-12))
            mx[y, x] = np.float32(960.) + q * X - np.float32(.5)
            my[y, x] = np.float32(540.) - q * Y - np.float32(.5)
            dd[y, x] = d

@nb.njit(fastmath=True, cache=True)
def lit_nb(x, y, z, smap, ax, c0, span, far):
    n = smap.shape[0]
    a, b, c = x - c0[0], y - c0[1], z - c0[2]
    u = int(((ax[0, 0] * a + ax[0, 1] * b + ax[0, 2] * c) / span + .5) * n)
    v = int((.5 - (ax[1, 0] * a + ax[1, 1] * b + ax[1, 2] * c) / span) * n)
    if u < 0 or v < 0 or u >= n or v >= n:
        return 0.
    return 1. if far - (ax[2, 0] * a + ax[2, 1] * b + ax[2, 2] * c) < smap[v, u] + .0015 else 0.

@nb.njit(parallel=True, fastmath=True, cache=True)
def shaft_nb(cam, m, e, R, smap, ax, c0, span, far, noi, drift, seed, steps=36):
    h, w = m.shape
    out = np.zeros((h, w), np.float32)
    lo0, lo1, lo2 = HOLLOW[0]; hi0, hi1, hi2 = HOLLOW[1]
    k = noi.shape[0]
    for y in nb.prange(h):
        # deterministic per-row LCG jitter for thread-safe parallel execution
        st = np.uint64(seed * 1315423911 + y * 2654435761 + 17)
        for x in range(w):
            c0x, c1x, c2x = cam[y, x, 0], cam[y, x, 1], cam[y, x, 2]
            d0 = R[0, 0] * c0x + R[0, 1] * c1x + R[0, 2] * c2x
            d1 = R[1, 0] * c0x + R[1, 1] * c1x + R[1, 2] * c2x
            d2 = R[2, 0] * c0x + R[2, 1] * c1x + R[2, 2] * c2x
            t0 = .003; t1 = float(m[y, x])
            for q in range(3):
                dq = d0 if q == 0 else (d1 if q == 1 else d2)
                eq = e[0] if q == 0 else (e[1] if q == 1 else e[2])
                lq = lo0 if q == 0 else (lo1 if q == 1 else lo2)
                hq = hi0 if q == 0 else (hi1 if q == 1 else hi2)
                g = dq if abs(dq) > 1e-6 else 1e-6
                ta, tb = (lq - eq) / g, (hq - eq) / g
                if ta < tb:
                    if ta > t0: t0 = ta
                    if tb < t1: t1 = tb
                else:
                    if tb > t0: t0 = tb
                    if ta < t1: t1 = ta
            if t1 <= t0 + .001:
                continue
            dt = (t1 - t0) / steps; s = 0.
            st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            j = float((st >> np.uint64(33)) & np.uint64(0x7fffffff)) / 2147483648.0
            for n in range(steps):
                t = t0 + (n + j) * dt
                X, Y, Z = e[0] + d0 * t, e[1] + d1 * t, e[2] + d2 * t
                f = .0055 * max(0., (c0[0] - X) / .73)
                st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                r1 = float((st >> np.uint64(33)) & np.uint64(0x7fffffff)) / 2147483648.0 - .5
                st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                r2 = float((st >> np.uint64(33)) & np.uint64(0x7fffffff)) / 2147483648.0 - .5
                if lit_nb(X, Y + r1 * f, Z + r2 * f, smap, ax, c0, span, far) > 0:
                    s += max(.15, 1. + .42 * noi[int((X * 9 + drift[0]) * k) % k, int((Y * 9 + drift[1]) * k) % k, int((Z * 9 + drift[2]) * k) % k])
            out[y, x] = s * dt
    return out

@nb.njit(fastmath=True, cache=True)
def lits_nb(P, smap, ax, c0, span, far):
    o = np.zeros(len(P))
    for n in range(len(P)):
        o[n] = lit_nb(P[n, 0], P[n, 1], P[n, 2], smap, ax, c0, span, far)
    return o

@nb.njit(fastmath=True, cache=True)
def dab_nb(img, m, x, y, d, r, I, col):
    h, w = m.shape; s2 = .42 + r * r / 4; g0 = 1 / (6.28319 * s2); b = min(1., max(0., (r - 1.2) / 1.8)); b = b * b * (3 - 2 * b); s = 1. + .24 * r; d0 = 1 / (3.14159 * (r * r + s * s / 5)); q = max(3.2 * np.sqrt(s2) * (b < 1), (r + s) * (b > 0))
    for v in range(max(0, int(y - q)), min(h - 1, int(y + q) + 1) + 1):
        for u in range(max(0, int(x - q)), min(w - 1, int(x + q) + 1) + 1):
            a2 = (u + .5 - x) ** 2 + (v + .5 - y) ** 2
            if a2 > q * q: continue
            k = 0.
            if b < 1: k += (1 - b) * g0 * np.exp(-a2 / (2 * s2))
            if b > 0: e = min(1., max(0., (r + s - np.sqrt(a2)) / (2 * s))); k += b * d0 * e * e * (3 - 2 * e) * (.84 + .32 * min(1.3, a2 / (r * r)))
            z = m[v, u]
            if z < d: k *= max(0., 1 - (d - z) / (.12 * d + .002))
            for c in range(3): img[v, u, c] += I * k * col[c]

@nb.njit(fastmath=True, cache=True)
def grains_nb(img, m, X, Y, D, R, L, col):
    h, w = m.shape; ns, n = X.shape
    for i in range(n):
        if L[:, i].max() <= 0: continue
        r = R[:, i].max() + 4
        if X[:, i].max() < -r or X[:, i].min() > w + r or Y[:, i].max() < -r or Y[:, i].min() > h + r: continue
        for k in range(ns - 1):
            dx, dy = X[k + 1, i] - X[k, i], Y[k + 1, i] - Y[k, i]
            q = max(1, int(np.ceil(np.sqrt(dx * dx + dy * dy) / max(.5, .22 * R[k, i]))))
            for j in range(q):
                f = (j + .5) / q; u = (k + f) / (ns - 1); t = min(1., min(u, 1 - u) / .25)
                I = (L[k, i] * (1 - f) + L[k + 1, i] * f) * t * t * (3 - 2 * t) / .75 / (ns - 1) / q
                if I > 0: dab_nb(img, m, X[k, i] + dx * f, Y[k, i] + dy * f, D[k, i] * (1 - f) + D[k + 1, i] * f, R[k, i] * (1 - f) + R[k + 1, i] * f, I, col)

@nb.njit(parallel=True, fastmath=True, cache=True)
def agx_cpu(c, lut, lo, hi, gain):
    h, w, _ = c.shape; out = np.empty_like(c); n = lut.shape[0] - 1; f0 = np.float32(n / (hi - lo)); mn = np.float32(2. ** lo)
    for y in nb.prange(h):
        for x in range(w):
            v0 = min(max((np.log2(max(c[y, x, 0] * gain, mn)) - lo) * f0, np.float32(0.)), np.float32(n - 1e-3))
            v1 = min(max((np.log2(max(c[y, x, 1] * gain, mn)) - lo) * f0, np.float32(0.)), np.float32(n - 1e-3))
            v2 = min(max((np.log2(max(c[y, x, 2] * gain, mn)) - lo) * f0, np.float32(0.)), np.float32(n - 1e-3))
            i, j, k = int(v0), int(v1), int(v2)
            a, b, d = v0 - i, v1 - j, v2 - k
            for z in range(3):
                e = (lut[i, j, k, z] * (1 - a) + lut[i + 1, j, k, z] * a) * (1 - b) + (lut[i, j + 1, k, z] * (1 - a) + lut[i + 1, j + 1, k, z] * a) * b
                g = (lut[i, j, k + 1, z] * (1 - a) + lut[i + 1, j, k + 1, z] * a) * (1 - b) + (lut[i, j + 1, k + 1, z] * (1 - a) + lut[i + 1, j + 1, k + 1, z] * a) * b
                out[y, x, z] = e * (1 - d) + g * d
    return out

# ------------------------------------------------------------------ GPU primitives (exact parity with CPU)
def agx_torch(c_t, lut_5d, lo, hi, gain):
    """Exact 3D trilinear LUT lookup on GPU/CPU tensor.
    c_t: (H, W, 3) float32; lut_5d: (1, 3, N_r, N_g, N_b) float32."""
    n = lut_5d.shape[-1] - 1
    mn = 2.0 ** lo
    v = (torch.log2(torch.clamp(c_t * gain, min=mn)) - lo) * (n / (hi - lo))
    v = torch.clamp(v, 0.0, n - 1e-3)
    # grid_sample 5D expects (x=W=B, y=H=G, z=D=R) normalized to [-1, 1]
    gn = v / n * 2.0 - 1.0
    grid = torch.stack([gn[..., 2], gn[..., 1], gn[..., 0]], dim=-1)[None, None]  # (1, 1, H, W, 3)
    out = F.grid_sample(lut_5d, grid, mode='bilinear', padding_mode='border', align_corners=True)
    return out[0, :, 0].permute(1, 2, 0)

def _gauss_kernel_1d(sigma, dev):
    rad = max(1, int(round(3.0 * sigma)))
    x = torch.arange(-rad, rad + 1, dtype=torch.float32, device=dev)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()

def _gauss_blur_2d(img_nchw, sigma, cache):
    dev = img_nchw.device
    key = (round(float(sigma), 3), dev)
    if key not in cache:
        k = _gauss_kernel_1d(sigma, dev)
        cache[key] = (k.view(1, 1, 1, -1), k.view(1, 1, -1, 1), k.numel() // 2)
    kx, ky, rad = cache[key]
    C = img_nchw.shape[1]
    x = F.pad(img_nchw, (rad, rad, 0, 0), mode='replicate')
    x = F.conv2d(x, kx.expand(C, 1, 1, -1), groups=C)
    x = F.pad(x, (0, 0, rad, rad), mode='replicate')
    x = F.conv2d(x, ky.expand(C, 1, -1, 1), groups=C)
    return x

def psf_np(h, w, seed=8):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32); y -= h // 2; x -= w // 2; r2 = x * x + y * y; a = np.arctan2(y, x); g = np.random.default_rng(seed); ray = np.zeros_like(a)
    for n in (7, 11, 17, 26, 41, 63, 90): ray += np.cos(n * a + g.uniform(0, 6.28)) * g.uniform(.5, 1.)
    ray = np.exp(.55 * ray / ray.std() * np.clip(np.sqrt(r2) / 14, 0, 1))
    return np.fft.ifftshift(.030 / (r2 + 60.) * ray / ray.mean() * np.exp(-np.sqrt(r2) / 420)).astype(np.float32)

def read_exr(path):
    if not os.path.exists(path):
        return None
    q = {}
    for part in OpenEXR.File(path).parts:
        n = part.name()
        if 'Combined' in n:
            q['c'] = np.nan_to_num(np.asarray(next(iter(part.channels.values())).pixels, np.float32)[..., :3], posinf=1200).clip(0, 4000)
        elif 'Mist' in n:
            q['m'] = np.asarray(next(iter(part.channels.values())).pixels, np.float32) * 250.
    c, m = q['c'], q['m']
    # Temporal super-resolution support: if Cycles rendered at <100% scale, upscale cleanly to 1080p before temporal fusion
    if c.shape[0] != H or c.shape[1] != W:
        c = np.maximum(cv2.resize(c, (W, H), interpolation=cv2.INTER_LANCZOS4), 0.0)
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
    return c, m

class PostEngine:
    def __init__(self, build_dir=B, use_cuda=HAS_CUDA):
        self.B = build_dir
        self.use_cuda = bool(use_cuda and torch is not None and torch.cuda.is_available())
        self.TR = dict(np.load(os.path.join(build_dir, 'track.npz')))
        self.EYE, self.ROT = self.TR['eye'], self.TR['R']
        self.EV, self.LID = self.TR['ev'][:, 1], self.TR['lid'][:, 1]
        self.CAM = rays(W, H); self.CAM2 = rays(W // 2, H // 2)
        self.HC = np.mean(HOLLOW, 0)
        self.BY = np.linalg.norm(self.EYE[:, 1] - self.HC, axis=1) < .75
        self.IN = (np.abs(self.EYE[:, 1] - self.HC) < (np.array(HOLLOW[1]) - HOLLOW[0]) / 2 + (.02, .02, .02)).all(1)
        smap_axes = os.path.join(build_dir, 'sunmap_axes.npz')
        if os.path.exists(smap_axes):
            SUN = np.load(smap_axes)
            for part in OpenEXR.File(os.path.join(build_dir, 'sunmap.exr')).parts:
                if 'Mist' in part.name():
                    self.SMAP = np.asarray(next(iter(part.channels.values())).pixels, np.float32) * 250.
            self.AX = np.stack([SUN['x'], SUN['y'], SUN['s']]).astype(np.float64)
            self.C0 = SUN['c0'].astype(np.float64)
            self.SPAN, self.FAR = float(SUN['span']), float(SUN['far'])
        else:
            self.SMAP = np.zeros((2, 2), np.float32); self.AX = np.eye(3); self.C0 = np.zeros(3); self.SPAN, self.FAR = 1., 1.
        self.SV = self.AX[2]
        _g = np.random.default_rng(3); _n = _g.normal(size=(48, 48, 48)); _f = np.fft.fftfreq(48) * 48
        _r = np.sqrt(_f[:, None, None] ** 2 + _f[None, :, None] ** 2 + _f[None, None, :] ** 2)
        NOI = np.real(np.fft.ifftn(np.fft.fftn(_n) * (_r > 0) / np.maximum(_r, 1) ** 1.9 * (_r < 16))).astype(np.float32)
        self.NOI = NOI / NOI.std()
        self.LUT = np.load(os.path.join(build_dir, 'agx.npz'))['mhc'].astype(np.float32)
        self.YY, self.XX = np.mgrid[0:H, 0:W].astype(np.float32)
        self.XN = (self.XX - W / 2) / (W / 2)
        RR = np.sqrt(((self.XX - W / 2) ** 2 + (self.YY - H / 2) ** 2)) / np.hypot(W / 2, H / 2)
        self.VIG = (1 - .30 * ss(.35, 1.12, RR) ** 1.2)[..., None].astype(np.float32)
        GR = [cv2.GaussianBlur(np.random.default_rng(90 + k).normal(size=(H, W, 3)).astype(np.float32), (0, 0), .62) for k in range(6)]
        GR = [.72 * g.mean(-1, keepdims=True) * 1.7 + .28 * g for g in GR]
        self.GR = [g / g.std() for g in GR]
        self._init_dust()
        self.PSF_CPU = None
        self.STORE = {}
        self._gauss_cache = {}
        if self.use_cuda:
            self.dev = torch.device('cuda')
            self.LUT_GPU = torch.from_numpy(self.LUT).permute(3, 0, 1, 2).unsqueeze(0).contiguous().to(self.dev)
            self.VIG_GPU = torch.from_numpy(self.VIG).to(self.dev)
            self.YY_GPU = torch.from_numpy(self.YY).to(self.dev)
            self.XN_GPU = torch.from_numpy(self.XN).to(self.dev)
            self.GR_GPU = [torch.from_numpy(g).to(self.dev) for g in self.GR]
            h2, w2 = H // 2, W // 2
            self.fh, self.fw = sfft.next_fast_len(h2 + 700), sfft.next_fast_len(w2 + 700)
            self.PSF_GPU = torch.fft.rfft2(torch.from_numpy(psf_np(self.fh, self.fw)).to(self.dev))
            # Precompute fringe sampling grids (R and B channel radial zoom)
            gy = torch.linspace(-1, 1, H, device=self.dev)
            gx = torch.linspace(-1, 1, W, device=self.dev)
            yy_g, xx_g = torch.meshgrid(gy, gx, indexing='ij')
            base_grid = torch.stack([xx_g, yy_g], dim=-1).unsqueeze(0)
            self.FRINGE_R = base_grid * (1.0 - 0.00055)
            self.FRINGE_B = base_grid * (1.0 + 0.00055)
            self.CAM_GPU = torch.from_numpy(self.CAM).to(self.dev)
            self.CAM2_GPU = torch.from_numpy(self.CAM2).to(self.dev)
            self.SMAP_GPU = torch.from_numpy(self.SMAP).to(self.dev)
            self.AX_GPU = torch.from_numpy(self.AX.astype(np.float32)).to(self.dev)
            self.C0_GPU = torch.from_numpy(self.C0.astype(np.float32)).to(self.dev)
            self.NOI_GPU = torch.from_numpy(self.NOI).to(self.dev)
            self.SV_GPU = torch.from_numpy(self.SV.astype(np.float32)).to(self.dev)
            self.SUNC_GPU = torch.from_numpy(SUNC).to(self.dev)

    def _init_dust(self, n=4200, m=5200, seed=21):
        g = np.random.default_rng(seed)
        self.dp = np.stack([g.uniform(-.05, .28, n), g.uniform(-.105, .105, n), g.uniform(6.46, 6.75, n)], 1)
        self.dv = np.stack([g.normal(-.0015, .0035, n), g.normal(0, .0035, n), g.normal(-.0012, .0030, n)], 1)
        self.da = g.uniform(0, 6.283, (n, 4)); self.df = g.uniform(.15, .55, (n, 3)); self.dw = g.uniform(1.5, 7, n)
        self.dI = 10 ** g.normal(0, .42, n); self.dI[g.random(n) < .7] *= .22
        i = np.sort(g.integers(100, 806, m)); f = -self.ROT[i, 1, :, 2]; r = g.uniform(.10, 1., m) ** .8 * 2.6; q = g.normal(size=(m, 3))
        self.dq = self.EYE[i, 1] + f * r[:, None] + q * (.42 * r)[:, None]; self.dqt = self.TR['tau'][i, 1]
        self.dqv = np.stack([g.normal(.05, .05, m), g.normal(.02, .05, m), g.normal(-.012, .03, m)], 1)
        self.dqa = g.uniform(0, 6.283, (m, 3)); self.dqI = 10 ** g.normal(0, .40, m); self.dqw = g.uniform(1, 9, m)

    def _load(self, d, i):
        if i not in self.STORE:
            self.STORE[i] = read_exr(os.path.join(d, f'f{i:04d}.exr'))
            for k in [k for k in self.STORE if abs(k - i) > 4]:
                del self.STORE[k]
        return self.STORE[i]

    def _turn(self, i, j):
        return np.degrees(np.arccos(np.clip((np.trace(self.ROT[i, 1].T @ self.ROT[j, 1]) - 1) / 2, -1, 1))), np.linalg.norm(self.EYE[i, 1] - self.EYE[j, 1])

    def _temporal_cpu(self, d, i, reach=3):
        c, m = self._load(d, i)
        near = [j for n in range(1, reach + 1) for j in (i - n, i + n) if 0 <= j < len(self.EV)]
        todo = [j for j in near if (lambda a, s: a < 1.4 * abs(i - j) and s < .035 * abs(i - j) and a < 3)(*self._turn(i, j)) and self._load(d, j) is not None]
        if not todo: return c, m, 0
        acc = c.copy(); wt = np.ones((H, W), np.float32); ref = cv2.GaussianBlur(c / (c + .25), (0, 0), 1.4)
        mx, my, dd = (np.empty((H, W), np.float32) for _ in range(3))
        for j in todo:
            cj, mj = self._load(d, j)
            warp_nb(self.CAM, m, self.EYE[i, 1], self.ROT[i, 1], self.EYE[j, 1], self.ROT[j, 1], mx, my, dd)
            g = np.float32(2. ** (self.EV[i] - self.EV[j]))
            q = np.maximum(cv2.remap(cj, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(-9, -9, -9)), -1)
            z = cv2.remap(mj, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-9)
            bad = (q.min(-1) < -.05) | (z < 0) | (mx < 1) | (my < 1) | (mx >= W - 2) | (my >= H - 2)
            q = np.maximum(q * g, 0)
            sq = cv2.GaussianBlur(q / (q + .25), (0, 0), 1.4)
            w = np.exp(-((z - dd) / (.05 * dd + .004)) ** 2 - (np.abs(sq - ref).max(-1) / .035) ** 2) * (.9 - .08 * abs(i - j))
            w[bad] = 0; acc += q * w[..., None]; wt += w
        return acc / wt[..., None], m, float(wt.mean())

    def _temporal_gpu(self, d, i, reach=3):
        c_np, m_np = self._load(d, i)
        near = [j for n in range(1, reach + 1) for j in (i - n, i + n) if 0 <= j < len(self.EV)]
        todo = [j for j in near if (lambda a, s: a < 1.4 * abs(i - j) and s < .035 * abs(i - j) and a < 3)(*self._turn(i, j)) and self._load(d, j) is not None]
        if not todo:
            return c_np, m_np, 0
        dev = self.dev
        c = torch.from_numpy(c_np).to(dev); m = torch.from_numpy(m_np).to(dev)
        acc = c.clone(); wt = torch.ones((H, W), dtype=torch.float32, device=dev)
        ref = _gauss_blur_2d((c / (c + 0.25)).permute(2, 0, 1).unsqueeze(0), 1.4, self._gauss_cache)[0].permute(1, 2, 0)
        Ri = torch.from_numpy(self.ROT[i, 1].astype(np.float32)).to(dev)
        ei = torch.from_numpy(self.EYE[i, 1].astype(np.float32)).to(dev)
        pts_i = self.CAM_GPU * m.unsqueeze(-1)
        for j in todo:
            cj_np, mj_np = self._load(d, j)
            cj = torch.from_numpy(cj_np).to(dev).permute(2, 0, 1).unsqueeze(0)
            mj = torch.from_numpy(mj_np).to(dev).unsqueeze(0).unsqueeze(0)
            Rj = torch.from_numpy(self.ROT[j, 1].astype(np.float32)).to(dev)
            ej = torch.from_numpy(self.EYE[j, 1].astype(np.float32)).to(dev)
            M = Rj.T @ Ri; o = Rj.T @ (ei - ej)
            P = torch.matmul(pts_i, M.T) + o
            dd = torch.linalg.norm(P, dim=-1) + 1e-9
            xy = torch.hypot(P[..., 0], P[..., 1]) + 1e-12
            q_scale = K * torch.sqrt(torch.clamp(0.5 * (1.0 + P[..., 2] / dd), min=0.0)) / xy
            mx = 960.0 + q_scale * P[..., 0] - 0.5
            my = 540.0 - q_scale * P[..., 1] - 0.5
            gx = (mx + 0.5) / W * 2.0 - 1.0
            gy = (my + 0.5) / H * 2.0 - 1.0
            grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
            q_s = F.grid_sample(cj, grid, mode='bicubic', padding_mode='zeros', align_corners=False)[0].permute(1, 2, 0)
            z_s = F.grid_sample(mj, grid, mode='bilinear', padding_mode='zeros', align_corners=False)[0, 0]
            bad = (mx < 1.0) | (my < 1.0) | (mx >= W - 2.0) | (my >= H - 2.0) | (z_s <= 0.0)
            g = float(2.0 ** (self.EV[i] - self.EV[j]))
            q_s = torch.clamp(q_s * g, min=0.0)
            sq = _gauss_blur_2d((q_s / (q_s + 0.25)).permute(2, 0, 1).unsqueeze(0), 1.4, self._gauss_cache)[0].permute(1, 2, 0)
            w = torch.exp(-((z_s - dd) / (0.05 * dd + 0.004)) ** 2 - (torch.abs(sq - ref).amax(dim=-1) / 0.035) ** 2) * (0.9 - 0.08 * abs(i - j))
            w = torch.where(bad, torch.zeros_like(w), w)
            acc = acc + q_s * w.unsqueeze(-1); wt = wt + w
        out = (acc / wt.unsqueeze(-1)).cpu().numpy()
        return out, m_np, float(wt.mean().item())

    def _hg(self, c, g):
        return (1 - g * g) / (4 * np.pi * (1 + g * g - 2 * g * c) ** 1.5)

    def _beam_gpu(self, i, m_np, dens=.36, steps=36):
        if not self.BY[i]:
            return None
        dev = self.dev
        h2, w2 = H // 2, W // 2
        m2 = torch.from_numpy(cv2.resize(m_np, (w2, h2), interpolation=cv2.INTER_NEAREST)).to(dev)
        t = i / FPS
        dr = torch.tensor([.011 * t, .004 * t + .02 * np.sin(.7 * t), .007 * t], dtype=torch.float32, device=dev)
        lo = torch.tensor(HOLLOW[0], dtype=torch.float32, device=dev)
        hi = torch.tensor(HOLLOW[1], dtype=torch.float32, device=dev)
        n_sm = self.SMAP_GPU.shape[0]
        k_noi = self.NOI_GPU.shape[0]
        ax0, ax1, ax2 = self.AX_GPU[0], self.AX_GPU[1], self.AX_GPU[2]
        c0 = self.C0_GPU
        s_acc = torch.zeros((h2, w2), dtype=torch.float32, device=dev)
        gen = torch.Generator(device=dev); gen.manual_seed(int(i * 3 + 17))
        for k_sh in range(3):
            e = torch.from_numpy(self.EYE[i, k_sh].astype(np.float32)).to(dev)
            R = torch.from_numpy(self.ROT[i, k_sh].astype(np.float32)).to(dev)
            D = torch.matmul(self.CAM2_GPU, R.T)
            t0 = torch.full((h2, w2), .003, dtype=torch.float32, device=dev)
            t1 = m2.clone()
            for q in range(3):
                dq = D[..., q]
                g = torch.where(torch.abs(dq) > 1e-6, dq, torch.full_like(dq, 1e-6))
                ta = (lo[q] - e[q]) / g
                tb = (hi[q] - e[q]) / g
                t0 = torch.maximum(t0, torch.minimum(ta, tb))
                t1 = torch.minimum(t1, torch.maximum(ta, tb))
            valid = t1 > (t0 + .001)
            dt = torch.where(valid, (t1 - t0) / float(steps), torch.zeros_like(t0))
            j = torch.rand((h2, w2), generator=gen, device=dev, dtype=torch.float32)
            acc = torch.zeros((h2, w2), dtype=torch.float32, device=dev)
            for st_i in range(steps):
                ts = t0 + (float(st_i) + j) * dt
                X = e[0] + D[..., 0] * ts
                Y = e[1] + D[..., 1] * ts
                Z = e[2] + D[..., 2] * ts
                f_jit = .0055 * torch.clamp((c0[0] - X) / .73, min=0.0)
                Y2 = Y + (torch.rand((h2, w2), generator=gen, device=dev) - .5) * f_jit
                Z2 = Z + (torch.rand((h2, w2), generator=gen, device=dev) - .5) * f_jit
                a, b, c_ = X - c0[0], Y2 - c0[1], Z2 - c0[2]
                u = (((ax0[0] * a + ax0[1] * b + ax0[2] * c_) / self.SPAN + .5) * n_sm).to(torch.long)
                v = ((.5 - (ax1[0] * a + ax1[1] * b + ax1[2] * c_) / self.SPAN) * n_sm).to(torch.long)
                in_b = valid & (u >= 0) & (v >= 0) & (u < n_sm) & (v < n_sm)
                uc = torch.clamp(u, 0, n_sm - 1); vc = torch.clamp(v, 0, n_sm - 1)
                depth_sun = self.FAR - (ax2[0] * a + ax2[1] * b + ax2[2] * c_)
                is_lit = in_b & (depth_sun < (self.SMAP_GPU[vc, uc] + .0015))
                ix = torch.remainder(((X * 9.0 + dr[0]) * k_noi).to(torch.long), k_noi)
                iy = torch.remainder(((Y2 * 9.0 + dr[1]) * k_noi).to(torch.long), k_noi)
                iz = torch.remainder(((Z2 * 9.0 + dr[2]) * k_noi).to(torch.long), k_noi)
                val = torch.clamp(1.0 + .42 * self.NOI_GPU[ix, iy, iz], min=.15)
                acc = acc + torch.where(is_lit, val, torch.zeros_like(val))
            s_acc = s_acc + acc * dt
        s_avg = _gauss_blur_2d((s_acc / 3.0).unsqueeze(0).unsqueeze(0), 1.6, self._gauss_cache)[0, 0]
        R1 = torch.from_numpy(self.ROT[i, 1].astype(np.float32)).to(dev)
        cs = torch.matmul(torch.matmul(self.CAM2_GPU, R1.T), self.SV_GPU)
        hg1 = (1.0 - .62 * .62) / (4.0 * np.pi * torch.clamp(1.0 + .62 * .62 - 2.0 * .62 * cs, min=1e-6) ** 1.5)
        hg2 = (1.0 - .15 * .15) / (4.0 * np.pi * torch.clamp(1.0 + .15 * .15 + 2.0 * .15 * cs, min=1e-6) ** 1.5)
        L2 = s_avg * dens * (.72 * hg1 + .28 * hg2)
        L = F.interpolate(L2.unsqueeze(0).unsqueeze(0), size=(H, W), mode='bilinear', align_corners=False)[0, 0]
        return (L.unsqueeze(-1) * (self.SUNC_GPU * float(2.0 ** self.EV[i]))).cpu().numpy()

    def _beam(self, i, m, dens=.36):
        if self.use_cuda:
            return self._beam_gpu(i, m, dens)
        if not self.BY[i]: return None
        m2 = cv2.resize(m, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
        t = i / FPS; dr = np.array([.011 * t, .004 * t + .02 * np.sin(.7 * t), .007 * t])
        s = sum(shaft_nb(self.CAM2, m2, self.EYE[i, k].astype(np.float64), self.ROT[i, k].astype(np.float64), self.SMAP, self.AX, self.C0, self.SPAN, self.FAR, self.NOI, dr, i * 3 + k) for k in range(3)) / 3
        s = cv2.GaussianBlur(s, (0, 0), 1.6)
        cs = np.einsum('ijk,k->ij', self.CAM2 @ self.ROT[i, 1].T.astype(np.float32), self.SV.astype(np.float32))
        L = cv2.resize((s * dens * (.72 * self._hg(cs, .62) + .28 * self._hg(cs, -.15))).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        return L[..., None] * (SUNC * 2. ** self.EV[i]).astype(np.float32)

    def _dust(self, img, m, i, k_in=1., k_out=1., moments=9):
        t0 = i / FPS; inside = self.BY[i]; ex = 2. ** self.EV[i]; A = .050 / self.TR['fst'][i, 1]; foc = self.TR['foc'][i, 1]; way = {}
        tau = self.TR['tau'][i, 1]
        for b in range(moments):
            u = b / (moments - 1) * 2 - 1; j, w = (0, -u) if u < 0 else (2, u)
            e = self.EYE[i, 1] * (1 - w) + self.EYE[i, j] * w
            R = self.ROT[i, 1] * (1 - w) + self.ROT[i, j] * w; R = R / np.linalg.norm(R, axis=0)
            t = t0 + u * .21 / FPS
            sets = []
            if inside:
                P = self.dp + self.dv * t + .006 * np.sin(self.df * t * 2 + self.da[:, :3])
                sets.append((P, self.dI * 7.5e-2, 1 + .75 * np.sin(self.dw * t + self.da[:, 3]), 1))
            near = np.abs(self.dqt - tau) < 1.6
            if near.any():
                d = (tau - self.dqt[near])[:, None]
                P = self.dq[near] + self.dqv[near] * d + .02 * np.sin(1.3 * d + self.dqa[near])
                sets.append((P, self.dqI[near] * 7.0e-1, (1 + .6 * np.sin(self.dqw[near] * tau + self.dqa[near][:, 0])) * (.5 + .5 * np.sin(P[:, 0] * 5.1 + 1.3) * np.sin(P[:, 1] * 6.3 + P[:, 2] * 4.)) ** 2 * (P[:, 0] > .36), 2))
            for P, I, tw, on in sets:
                c = (P - e) @ R; d = np.linalg.norm(c, axis=1); cz = c[:, 2] / d
                q = K * np.sqrt(np.clip((1 + cz) / 2, 0, 1)) / (np.hypot(c[:, 0], c[:, 1]) + 1e-9)
                r = .5 * A * np.abs(1 / d - 1 / foc) * PXR
                cs = (P - e) @ self.SV / d; ph = .72 * self._hg(cs, .62) + .28 * self._hg(cs, -.15); r1 = np.maximum(r, .55)
                L = I * np.maximum(tw, 0) * ph * (k_in if on == 1 else k_out) * ex / d ** 2 * r1 ** 2 / (r1 + .35) ** 2 * (lits_nb(P, self.SMAP, self.AX, self.C0, self.SPAN, self.FAR) if on == 1 else 1.)
                way.setdefault(on, []).append((W / 2 + q * c[:, 0], H / 2 - q * c[:, 1], d, r, L, (cz < -.05) & (d > .012) & (r < 120)))
        for on, a in way.items():
            X, Y, D, R, L, ok = (np.array([k[n] for k in a]) for n in range(6))
            g = ok.all(0) & (L.max(0) > 0)
            if not g.any(): continue
            lay = np.zeros_like(img)
            grains_nb(lay, m, X[:, g], Y[:, g], D[:, g], R[:, g], L[:, g], SUNC)
            img = img + lay / (1 + lay.max(-1, keepdims=True) / GLINT[on])
        return img

    def _finish_gpu_tail(self, c_np, i, k, t, do_glare=True):
        dev = self.dev
        c = torch.from_numpy(c_np.astype(np.float32)).to(dev)
        if k < .999:
            # wake blur
            wake_r = float(15 * (1 - ss(.55, 1.55, t)) + 13 * ss(28.75, 29.6, t))
            if wake_r >= .6:
                c_np_blur = cv2.filter2D(np.minimum(c_np, 60), -1, self._disc_kernel(wake_r), borderType=cv2.BORDER_REPLICATE)
                c = torch.from_numpy(c_np_blur).to(dev)
            if do_glare:
                h2, w2 = H // 2, W // 2
                c_nchw = c.permute(2, 0, 1).unsqueeze(0)
                s = F.interpolate(c_nchw, size=(h2, w2), mode='area')
                hot = torch.clamp(s - 22.0, 0.0, 900.0)
                out = torch.zeros_like(s)
                if float(hot.max().item()) > 0.0:
                    conv_s = torch.fft.irfft2(torch.fft.rfft2(hot[0], s=(self.fh, self.fw)) * self.PSF_GPU, s=(self.fh, self.fw))[:, :h2, :w2]
                    out = torch.clamp(conv_s, min=0.0).unsqueeze(0) * torch.tensor([1.0, .86, .68], device=dev).view(1, 3, 1, 1)
                q = torch.clamp(s, max=60.0)
                lo = F.interpolate(q, size=(H // 8, W // 8), mode='area')
                b_lo = 0.011 * _gauss_blur_2d(lo, 6.5, self._gauss_cache) + 0.011 * _gauss_blur_2d(lo, 24.0, self._gauss_cache)
                b = 0.016 * _gauss_blur_2d(q, 1.6, self._gauss_cache) + 0.012 * _gauss_blur_2d(q, 6.0, self._gauss_cache) + F.interpolate(b_lo, size=(h2, w2), mode='bilinear', align_corners=False)
                c = c * 0.95 + F.interpolate(out + b, size=(H, W), mode='bilinear', align_corners=False)[0].permute(1, 2, 0)
            if k > 0.0:
                c = self._lids_gpu(c, k, .3 if self.IN[i] else 1.)
        else:
            c = self._lids_gpu(c, 1.0, (.3 if self.IN[i] else 1.) * (t < 29))
        # vignette + fringe
        cv_t = (c * self.VIG_GPU).permute(2, 0, 1).unsqueeze(0)
        r_ch = F.grid_sample(cv_t[:, 0:1], self.FRINGE_R, mode='bicubic', padding_mode='border', align_corners=False)
        b_ch = F.grid_sample(cv_t[:, 2:3], self.FRINGE_B, mode='bicubic', padding_mode='border', align_corners=False)
        fr = torch.clamp(torch.cat([r_ch, cv_t[:, 1:2], b_ch], dim=1)[0].permute(1, 2, 0), min=0.0)
        lift = float(.3 * ss(9.9, 10.9, t) + .35 * ss(14.2, 15.4, t) - .25 * ss(18.0, 19.1, t) - .4 * ss(21.9, 22.5, t))
        x = agx_torch(fr, self.LUT_GPU, LO, HI, float(2.0 ** (.35 + lift)))
        # grade
        luma = (x * torch.tensor([.2627, .678, .0593], device=dev)).sum(dim=-1, keepdim=True)
        x = luma + (x - luma) * 1.07
        hi_w = torch.clamp((luma - 0.35) / 0.60, 0.0, 1.0); hi_w = hi_w * hi_w * (3 - 2 * hi_w)
        lo_w = 1.0 - torch.clamp(luma / 0.40, 0.0, 1.0); lo_w = lo_w * lo_w * (3 - 2 * lo_w)
        x = x + hi_w * torch.tensor([.010, .002, -.012], device=dev) + lo_w * torch.tensor([-.003, .000, .006], device=dev)
        # grain
        g = np.random.default_rng(i)
        n_t = self.GR_GPU[i % 6]
        if g.choice([1, -1]) == -1: n_t = torch.flip(n_t, [0])
        if g.choice([1, -1]) == -1: n_t = torch.flip(n_t, [1])
        n_t = torch.roll(n_t, shifts=(int(g.integers(H)), int(g.integers(W))), dims=(0, 1))
        lm = torch.clamp(x.mean(dim=-1, keepdim=True), 0.0, 1.0)
        x = x + n_t * (.0035 + .0125 * torch.sqrt(lm) * (1.0 - .75 * lm)) * (1.0 if k < .999 else .4)
        x = x * float(1.0 - ss(29.72, 29.86, t))
        return (torch.clamp(x, 0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()

    def _lids_gpu(self, c, k, warm):
        s = 105.; o = (1 - k) ** .85; mid = H * (.50 + .17 * k); h = -s + o * (H * .80 + s)
        arch = 1.0 - .30 * (self.XN_GPU ** 2) * o
        up = mid - h * arch * 1.06; lo = mid + h * arch * .86
        t1 = torch.clamp((self.YY_GPU - (up - s)) / (2 * s), 0.0, 1.0); t1 = t1 * t1 * (3 - 2 * t1)
        t2 = torch.clamp((self.YY_GPU - (lo - s)) / (2 * s), 0.0, 1.0); t2 = t2 * t2 * (3 - 2 * t2)
        M = ((t1 * (1.0 - t2)) ** 1.5).unsqueeze(-1)
        return c * M + (1.0 - M) * torch.tensor([.020, .0042, .0016], device=self.dev) * float(warm)

    def _disc_kernel(self, r):
        n = int(np.ceil(r)) + 1; y, x = np.mgrid[-n:n + 1, -n:n + 1]
        k = np.clip(r + .5 - np.hypot(x, y), 0, 1).astype(np.float32)
        return k / k.sum()

    def _finish_cpu_tail(self, c, i, k, t, do_glare=True):
        if k < .999:
            wake_r = 15 * (1 - ss(.55, 1.55, t)) + 13 * ss(28.75, 29.6, t)
            if wake_r >= .6:
                c = cv2.filter2D(np.minimum(c, 60), -1, self._disc_kernel(wake_r), borderType=cv2.BORDER_REPLICATE)
            if do_glare:
                h2, w2 = H // 2, W // 2; s = cv2.resize(c, (w2, h2), interpolation=cv2.INTER_AREA); hot = np.clip(s - 22, 0, 900); out = np.zeros_like(s)
                if hot.max() > 0:
                    fh, fw = sfft.next_fast_len(h2 + 700), sfft.next_fast_len(w2 + 700)
                    if self.PSF_CPU is None: self.PSF_CPU = sfft.rfft2(psf_np(fh, fw), workers=-1)
                    for ch in range(3): out[..., ch] = np.maximum(sfft.irfft2(sfft.rfft2(hot[..., ch], (fh, fw), workers=-1) * self.PSF_CPU, (fh, fw), workers=-1)[:h2, :w2], 0)
                    out *= np.array([1.0, .86, .68], np.float32)
                q = np.minimum(s, 60); lo = cv2.resize(q, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
                b = .016 * cv2.GaussianBlur(q, (0, 0), 1.6) + .012 * cv2.GaussianBlur(q, (0, 0), 6) + cv2.resize(.011 * cv2.GaussianBlur(lo, (0, 0), 6.5) + .011 * cv2.GaussianBlur(lo, (0, 0), 24, borderType=cv2.BORDER_REPLICATE), (w2, h2), interpolation=cv2.INTER_LINEAR)
                c = c * .95 + cv2.resize(out + b, (W, H), interpolation=cv2.INTER_LINEAR)
            if k > 0:
                c = self._lids_cpu(c, k, .3 if self.IN[i] else 1.)
        else:
            c = self._lids_cpu(c, 1., (.3 if self.IN[i] else 1.) * (t < 29))
        cv_img = (c * self.VIG).astype(np.float32)
        fr = cv_img.copy()
        for ch, sc_ in ((0, 1 - .00055), (2, 1 + .00055)):
            fr[..., ch] = cv2.warpAffine(cv_img[..., ch], np.float32([[sc_, 0, (1 - sc_) * W / 2], [0, sc_, (1 - sc_) * H / 2]]), (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        fr = np.maximum(fr, 0)
        lift = .3 * ss(9.9, 10.9, t) + .35 * ss(14.2, 15.4, t) - .25 * ss(18.0, 19.1, t) - .4 * ss(21.9, 22.5, t)
        x = agx_cpu(np.ascontiguousarray(fr), self.LUT, LO, HI, np.float32(2 ** (.35 + lift)))
        l = (x @ np.array([.2627, .678, .0593], np.float32))[..., None]; x = l + (x - l) * 1.07
        x = x + (np.array([.010, .002, -.012], np.float32) * ss(.35, .95, l) + np.array([-.003, .000, .006], np.float32) * (1 - ss(.0, .40, l))).astype(np.float32)
        g = np.random.default_rng(i); n = self.GR[i % 6][::g.choice([1, -1]), ::g.choice([1, -1])]
        n = np.roll(n, (int(g.integers(H)), int(g.integers(W))), (0, 1))
        lm = x.mean(-1, keepdims=True)
        x = x + n * (.0035 + .0125 * np.sqrt(np.clip(lm, 0, 1)) * (1 - .75 * np.clip(lm, 0, 1))) * (1 if k < .999 else .4)
        x = x * float(1 - ss(29.72, 29.86, t))
        return (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)

    def _lids_cpu(self, c, k, warm):
        s = 105.; o = (1 - k) ** .85; mid = H * (.50 + .17 * k); h = -s + o * (H * .80 + s)
        arch = 1 - .30 * self.XN ** 2 * o; up = mid - h * arch * 1.06; lo = mid + h * arch * .86
        M = (ss(up - s, up + s, self.YY) * (1 - ss(lo - s, lo + s, self.YY))) ** 1.5
        M = M[..., None].astype(np.float32)
        return c * M + (1 - M) * np.array([.020, .0042, .0016], np.float32) * warm

    def finish(self, d, i, parts=('tf', 'beam', 'dust', 'glare')):
        k = float(self.LID[i]); t = i / FPS
        if k >= .999:
            c = np.zeros((H, W, 3), np.float32); info = 0
        else:
            if 'tf' in parts:
                c, m, info = self._temporal_gpu(d, i) if self.use_cuda else self._temporal_cpu(d, i)
            else:
                (c, m), info = self._load(d, i), 0
            if 'beam' in parts:
                b = self._beam(i, m)
                if b is not None: c = c + b
            if 'dust' in parts:
                c = self._dust(c.astype(np.float32), m, i)
        if self.use_cuda:
            return self._finish_gpu_tail(c, i, k, t, do_glare=('glare' in parts)), info
        return self._finish_cpu_tail(c, i, k, t, do_glare=('glare' in parts)), info

def _detect_nvenc():
    try:
        r = subprocess.run(['ffmpeg', '-hide_banner', '-encoders'], capture_output=True, text=True, timeout=5)
        if 'h264_nvenc' not in r.stdout:
            return False
        t = subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-f', 'lavfi', '-i', 'color=c=black:s=64x64:d=0.1', '-c:v', 'h264_nvenc', '-f', 'null', '-'], capture_output=True, timeout=8)
        return t.returncode == 0
    except Exception:
        return False

def _wait_for_files(paths, done_sentinel=None, fail_sentinel=None):
    while True:
        if fail_sentinel and os.path.exists(fail_sentinel):
            raise RuntimeError('Render failed while post_fast --follow was waiting')
        if all(os.path.exists(p) for p in paths):
            return
        if done_sentinel and os.path.exists(done_sentinel):
            return
        time.sleep(0.1)

def run_pipeline(exr_dir, out_mp4=None, audio_path=None, out_dir=None, lo=0, hi=899, step=1,
                 follow=False, done_sentinel=None, fail_sentinel=None):
    t0 = time.time()
    if follow:
        wait_init = [os.path.join(B, 'sunmap_axes.npz')]
        if audio_path and step == 1:
            wait_init.append(audio_path)
        _wait_for_files(wait_init, done_sentinel, fail_sentinel)
    eng = PostEngine(B, use_cuda=HAS_CUDA)
    ids = list(range(lo, hi + 1, step))
    mode = 'CUDA' if eng.use_cuda else 'CPU-Numba'
    print(f'@@ post_fast mode={mode} frames={len(ids)} pipe_mp4={bool(out_mp4)} follow={follow}', flush=True)

    ff = None
    if out_mp4:
        use_nvenc = _detect_nvenc()
        vcodec = ['-c:v', 'h264_nvenc', '-preset', 'p4', '-rc', 'vbr', '-cq', '19', '-b:v', '0'] if use_nvenc else ['-c:v', 'libx264', '-preset', 'fast', '-crf', '19', '-profile:v', 'high', '-level', '4.2']
        use_audio = bool(audio_path and os.path.exists(audio_path) and step == 1)
        cmd = ['ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', 'pipe:0']
        if use_audio:
            cmd += ['-i', audio_path]
        cmd += ['-frames:v', str(len(ids)), '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv']
        cmd += vcodec
        if use_audio:
            cmd += ['-c:a', 'aac', '-b:a', '320k']
        cmd += ['-movflags', '+faststart', out_mp4]
        print(f'@@ ffmpeg encoder={"h264_nvenc" if use_nvenc else "libx264"} -> {out_mp4}', flush=True)
        ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    elif out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # Async EXR prefetch ahead by 4 frames so disk reads overlap GPU compute
    with ThreadPoolExecutor(max_workers=2) as pre:
        inflight = {}
        def prefetch(idx):
            for j in range(max(0, idx - 3), min(len(eng.EV), idx + 5)):
                if j not in eng.STORE and j not in inflight and eng.LID[j] < .999:
                    p_j = os.path.join(exr_dir, f'f{j:04d}.exr')
                    if os.path.exists(p_j):
                        inflight[j] = pre.submit(read_exr, p_j)
        for n, i in enumerate(ids):
            if follow and eng.LID[i] < .999:
                need = [os.path.join(exr_dir, f'f{j:04d}.exr') for j in range(max(0, i - 3), min(len(eng.EV), i + 4)) if eng.LID[j] < .999]
                _wait_for_files(need, done_sentinel, fail_sentinel)
            prefetch(i)
            for j in list(inflight.keys()):
                if j <= i + 3:
                    eng.STORE[j] = inflight.pop(j).result()
            if eng.LID[i] < .999 and eng._load(exr_dir, i) is None:
                raise FileNotFoundError(f'Missing EXR frame: f{i:04d}.exr')
            rgb, _ = eng.finish(exr_dir, i)
            if ff is not None:
                ff.stdin.write(rgb.tobytes())
            elif out_dir:
                cv2.imwrite(os.path.join(out_dir, f'p{i:04d}.png'), rgb[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if (n + 1) % 50 == 0 or n + 1 == len(ids):
                el = time.time() - t0
                print(f'@@ post {n + 1}/{len(ids)}  {el:.1f}s ({(n + 1) / max(el, 1e-3):.1f} fps)', flush=True)

    if ff is not None:
        ff.stdin.close()
        rc = ff.wait()
        if rc != 0:
            raise RuntimeError(f'ffmpeg exited with status {rc}')
    print(f'@@ post_fast done in {time.time() - t0:.1f}s', flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('exr_dir')
    ap.add_argument('--out-mp4', default=None)
    ap.add_argument('--audio', default=None)
    ap.add_argument('--out-dir', default=None)
    ap.add_argument('--first', type=int, default=0)
    ap.add_argument('--last', type=int, default=899)
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--follow', action='store_true')
    ap.add_argument('--done-sentinel', default=None)
    ap.add_argument('--fail-sentinel', default=None)
    args = ap.parse_args()
    run_pipeline(args.exr_dir, args.out_mp4, args.audio, args.out_dir, args.first, args.last, args.step,
                 follow=args.follow, done_sentinel=args.done_sentinel, fail_sentinel=args.fail_sentinel)
