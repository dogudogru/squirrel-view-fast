"""Tileable procedural noise primitives (multi-core scipy.fft + optional Numba gn3)."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
try:
    from scipy import fft as _sfft
    def _rfft2(a): return _sfft.rfft2(a, workers=-1)
    def _irfft2(a, s): return _sfft.irfft2(a, s=s, workers=-1)
except Exception:
    def _rfft2(a): return np.fft.rfft2(a)
    def _irfft2(a, s): return np.fft.irfft2(a, s=s)

try:
    import numba as _nb
    @_nb.njit(parallel=True, fastmath=True, cache=True)
    def _gn3_kernel(p, G, pm):
        n = p.shape[0]
        out = np.empty(n, np.float32)
        for idx in _nb.prange(n):
            px, py, pz = p[idx, 0], p[idx, 1], p[idx, 2]
            ix = int(np.floor(px)); iy = int(np.floor(py)); iz = int(np.floor(pz))
            fx = px - ix; fy = py - iy; fz = pz - iz
            ix &= 255; iy &= 255; iz &= 255
            ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
            uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
            uz = fz * fz * fz * (fz * (fz * 6.0 - 15.0) + 10.0)
            acc = np.float32(0.0)
            for a in range(2):
                wx = ux if a else (1.0 - ux)
                p0 = pm[ix + a]
                dx = fx - a
                for b in range(2):
                    wy = uy if b else (1.0 - uy)
                    p1 = pm[p0 + ((iy + b) & 255)]
                    dy = fy - b
                    for c in range(2):
                        wz = uz if c else (1.0 - uz)
                        h = pm[p1 + ((iz + c) & 255)]
                        dz = fz - c
                        dot = G[h, 0] * dx + G[h, 1] * dy + G[h, 2] * dz
                        acc += wx * wy * wz * dot
            out[idx] = acc * np.float32(1.6)
        return out
except Exception:
    _gn3_kernel = None

def _freq(h, w, size_y, size_x):
    fy = np.fft.fftfreq(h, d=size_y / h)[:, None].astype(np.float32)
    fx = np.fft.rfftfreq(w, d=size_x / w)[None, :].astype(np.float32)
    return fy, fx

def spectral(h, w, sy, sx, filt, seed):
    """Gaussian random field with amplitude spectrum filt(fy,fx) (cycles/metre). Tileable, unit variance."""
    r = np.random.default_rng(seed)
    n = _rfft2(r.standard_normal((h, w), dtype=np.float32))
    fy, fx = _freq(h, w, sy, sx)
    a = filt(fy, fx).astype(np.float32)
    a[0, 0] = 0
    out = _irfft2(n * a, s=(h, w)).astype(np.float32)
    return (out - out.mean()) / (out.std() + 1e-9)

def fbm(h, w, sy, sx, scale, seed, beta=1.8, aniso=1.0, lo=None):
    """1/f^beta noise whose largest features are ~scale metres. aniso>1 stretches along y."""
    f0 = 1.0 / scale
    def filt(fy, fx):
        f = np.sqrt(fx ** 2 + (fy * aniso) ** 2)
        a = 1.0 / (f0 ** 2 + f ** 2) ** (beta / 2)
        if lo is not None:
            a = a * np.exp(-(f * lo) ** 2)
        return a
    return spectral(h, w, sy, sx, filt, seed)

def band(h, w, sy, sx, fx0, bw, fy_sigma, seed):
    """Band-passed (Gabor-like) noise: elongated, interlacing stripes with spacing 1/fx0 metres."""
    def filt(fy, fx):
        return np.exp(-((fx - fx0) / (bw * fx0)) ** 2 / 2) * np.exp(-(fy / fy_sigma) ** 2 / 2)
    return spectral(h, w, sy, sx, filt, seed)

def sample(img, y, x):
    """Bilinear wrap-around lookup; y,x in pixels."""
    h, w = img.shape[:2]
    y0 = np.floor(y).astype(np.int64); x0 = np.floor(x).astype(np.int64)
    fy = (y - y0).astype(np.float32); fx = (x - x0).astype(np.float32)
    y1 = (y0 + 1) % h; x1 = (x0 + 1) % w; y0 %= h; x0 %= w
    if img.ndim == 3: fy = fy[..., None]; fx = fx[..., None]
    return (img[y0, x0] * (1 - fy) * (1 - fx) + img[y0, x1] * (1 - fy) * fx
            + img[y1, x0] * fy * (1 - fx) + img[y1, x1] * fy * fx)

def voronoi(h, w, sy, sx, cell_y, cell_x, seed, warp=None, jitter=0.9, k=2):
    """Anisotropic tileable Voronoi. Returns F1, F2 (in units of cell size), id, and offset to the site (m)."""
    r = np.random.default_rng(seed)
    ny, nx = max(1, round(sy / cell_y)), max(1, round(sx / cell_x))
    cy, cx = sy / ny, sx / nx
    gy, gx = np.mgrid[0:ny, 0:nx]
    py = (gy + .5 + (r.random((ny, nx)) - .5) * jitter) * cy
    px = (gx + .5 + (gy % 2) * .5 + (r.random((ny, nx)) - .5) * jitter) * cx % sx
    pts = np.stack([py.ravel(), px.ravel()], 1); ids = np.arange(len(pts))
    P, I = [], []
    for oy in (-sy, 0, sy):
        for ox in (-sx, 0, sx):
            q = pts + [oy, ox]
            m = (q[:, 0] > -2 * cy) & (q[:, 0] < sy + 2 * cy) & (q[:, 1] > -2 * cx) & (q[:, 1] < sx + 2 * cx)
            P.append(q[m]); I.append(ids[m])
    P = np.concatenate(P); I = np.concatenate(I)
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    Y *= sy / h; X *= sx / w
    if warp is not None: Y = Y + warp[0]; X = X + warp[1]
    s = np.array([1 / cy, 1 / cx])
    d, i = cKDTree(P * s).query(np.stack([Y.ravel(), X.ravel()], 1) * s, k=k, workers=-1)
    d = d.astype(np.float32).reshape(h, w, k); i = i.reshape(h, w, k)
    off = np.stack([Y - P[i[..., 0], 0], X - P[i[..., 0], 1]], -1).astype(np.float32)
    return d[..., 0], d[..., 1], I[i[..., 0]], off

def gn3(p, seed=0):
    """Solid gradient noise, about -1..1, for points p (..., 3) in cell units."""
    r = np.random.default_rng(seed); G = r.normal(0, 1, (256, 3)); G /= np.linalg.norm(G, axis=1, keepdims=True); pm = np.concatenate([r.permutation(256)] * 3)
    if _gn3_kernel is not None:
        arr = np.ascontiguousarray(p, dtype=np.float32)
        orig_shape = arr.shape[:-1]
        out = _gn3_kernel(arr.reshape(-1, 3), np.ascontiguousarray(G, dtype=np.float32), np.ascontiguousarray(pm, dtype=np.int32))
        return out.reshape(orig_shape)
    i = np.floor(p).astype(np.int64); f = p - i; i &= 255; u = f * f * f * (f * (f * 6 - 15) + 10); o = 0.
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                h = pm[pm[pm[i[..., 0] + a] + ((i[..., 1] + b) & 255)] + ((i[..., 2] + c) & 255)]; w = (u[..., 0] if a else 1 - u[..., 0]) * (u[..., 1] if b else 1 - u[..., 1]) * (u[..., 2] if c else 1 - u[..., 2]); o = o + w * (G[h] * (f - [a, b, c])).sum(-1)
    return o * 1.6

def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def wrapblur(img, sig):
    return gaussian_filter(img, sig if img.ndim == 2 else (*([sig] * 2 if np.isscalar(sig) else sig), 0), mode='wrap')

def lerp(a, b, t):
    if np.ndim(a) and np.ndim(a) > np.ndim(t) or np.ndim(b) > np.ndim(t): t = np.asarray(t)[..., None]
    return a * (1 - t) + b * t

def srgb(x):
    x = np.clip(x, 0, 1); return np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)
