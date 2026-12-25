"""Pure numpy forelimb posing: two-bone arm IK, digit flexion, linear-blend skin, Numba-accelerated fur posing."""
import numpy as np
try:
    import numba as _nb
    @_nb.njit(parallel=True, fastmath=True, cache=True)
    def _fur_pose_kernel(X, F, ti, ba, loc):
        nh = ti.shape[0]
        k = loc.shape[1]
        out = np.empty((nh, k, 3), np.float32)
        for i in _nb.prange(nh):
            f0 = F[ti[i], 0]; f1 = F[ti[i], 1]; f2 = F[ti[i], 2]
            ax, ay, az = X[f0, 0], X[f0, 1], X[f0, 2]
            bx, by, bz = X[f1, 0], X[f1, 1], X[f1, 2]
            cx, cy, cz = X[f2, 0], X[f2, 1], X[f2, 2]
            b0, b1, b2 = ba[i, 0], ba[i, 1], ba[i, 2]
            rx = ax * b0 + bx * b1 + cx * b2
            ry = ay * b0 + by * b1 + cy * b2
            rz = az * b0 + bz * b1 + cz * b2
            e0x, e0y, e0z = bx - ax, by - ay, bz - az
            d1x, d1y, d1z = cx - ax, cy - ay, cz - az
            ln = np.sqrt(e0x * e0x + e0y * e0y + e0z * e0z) + np.float32(1e-12)
            ex, ey, ez = e0x / ln, e0y / ln, e0z / ln
            nx = e0y * d1z - e0z * d1y
            ny = e0z * d1x - e0x * d1z
            nz = e0x * d1y - e0y * d1x
            nn = np.sqrt(nx * nx + ny * ny + nz * nz) + np.float32(1e-12)
            nx /= nn; ny /= nn; nz /= nn
            tx = ny * ez - nz * ey
            ty = nz * ex - nx * ez
            tz = nx * ey - ny * ex
            for j in range(k):
                lx, ly, lz = loc[i, j, 0], loc[i, j, 1], loc[i, j, 2]
                out[i, j, 0] = rx + lx * ex + ly * tx + lz * nx
                out[i, j, 1] = ry + lx * ey + ly * ty + lz * ny
                out[i, j, 2] = rz + lx * ez + ly * tz + lz * nz
        return out
except Exception:
    _fur_pose_kernel = None

def unit(v): return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
def rotm(ax, a):
    x, y, z = unit(np.asarray(ax, float)); c, s = np.cos(a), np.sin(a); C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s], [y * x * C + z * s, c + y * y * C, y * z * C - x * s], [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])
def frame(x, z):
    """Right-handed frame (columns) with x-axis x and z-axis close to z."""
    x = unit(np.asarray(x, float)); y = unit(np.cross(z, x)); return np.stack([x, y, np.cross(x, y)], 1)
def arc(a, b):
    """Shortest rotation that takes unit vector a to b."""
    c = np.cross(a, b); k = np.linalg.norm(c); return rotm(c / k, np.arctan2(k, a @ b)) if k > 1e-6 else np.eye(3)
UPPER, FORE = .042, .050
def scapula(S, W, f, u, w=1.):
    """The shoulder blade slides after a far-reaching paw, and swings back and up out of the way of one that passes close beneath it."""
    q = np.clip((.090 - np.linalg.norm(W - S)) / .060, 0, 1); S = S + w * q * q * (3 - 2 * q) * (u * .024 - f * .032); d = W - S; L = np.linalg.norm(d); return S + d / (L + 1e-9) * .020 * (1 - np.exp(-max(L - .070, 0) / .035))
def elbow_ik(S, W, pole):
    """Two bones; beyond full reach both give in proportion, so the arm always spans shoulder to wrist."""
    d = W - S; L = np.linalg.norm(d); k = max(1., L / (.965 * (UPPER + FORE))); U, F = UPPER * k, FORE * k; L2 = min(max(L, abs(U - F) + 1e-4), U + F - 1e-4); u = d / (L + 1e-9); a = (U ** 2 - F ** 2 + L2 ** 2) / (2 * L2); h = np.sqrt(max(U ** 2 - a * a, 0)); p = pole - u * (pole @ u); return S + u * a + unit(p) * h
def stretch(x, k): return np.eye(3) + (k - 1) * np.outer(x, x)
FLEX = dict(land=[(-4, 14, 12)] * 4, press=[(-10, 22, 20)] * 4, reach=[(-14, 6, 6), (-16, 5, 5), (-15, 6, 5), (-12, 8, 6)], tuck=[(30, 42, 26)] * 4, relax=[(12, 24, 16)] * 4, grip=[(34, 40, 34), (40, 44, 34), (40, 44, 34), (34, 40, 32)], hook=[(4, 30, 34)] * 4)
SPLAY = dict(land=(5, 1.5, -2, -7), press=(7, 2, -3, -9), reach=(11, 3, -4, -14), tuck=(-4, -1, 1, 5), relax=(0, 0, 0, 0), grip=(3, 1, -1, -4), hook=(4, 1, -2, -6))
def flexes(k): return np.radians(np.array(FLEX[k], float)), np.radians(np.array(SPLAY[k], float))

class Paw:
    def __init__(s, path, side, skin_only=False):
        d = dict(np.load(path)); s.side = side; s.skin_only = skin_only; m = np.array([1, side, 1.])
        V, F = d['V'].astype(float), d['F']
        s.V = V * m; s.F = np.ascontiguousarray((F if side > 0 else F[:, ::-1]).astype(np.int32))
        s.W = d['W'].astype(float); s.H, s.T, s.PAR = d['H'] * m, d['T'] * m, d['PAR']
        s.CV = d['CV'] * m; s.CF = d['CF'] if side > 0 else d['CF'][:, ::-1]; s.CB = d['CB']; s.CC = d['CC']
        s.nz = [np.nonzero(s.W[:, b] > 0)[0] for b in range(18)]
        if skin_only:
            s.ti = s.ba = s.loc = s.hx = s.hz = s.hue = None
        else:
            ti, ba, loc = d['ti'], d['ba'].astype(float), d['loc'].astype(float)
            L = s._tri(V, F, ti); root = (V[F[ti]] * ba[..., None]).sum(1); pts = root[:, None] + np.einsum('nki,nij->nkj', loc, L)
            s.ba = np.ascontiguousarray((ba if side > 0 else ba[:, ::-1]).astype(np.float32)); s.ti = np.ascontiguousarray(ti.astype(np.int32))
            L = s._tri(s.V, s.F, ti); root = (s.V[s.F[ti]] * s.ba[..., None]).sum(1)
            s.loc = np.ascontiguousarray(np.einsum('nkj,nij->nki', pts * m - root[:, None], L).astype(np.float32))
            s.hx, s.hz, s.hue = d['hx'], d['hz'], d['hue']
    @staticmethod
    def _tri(V, F, ti):
        a, b, c = V[F[ti, 0]], V[F[ti, 1]], V[F[ti, 2]]; e = unit(b - a); n = unit(np.cross(b - a, c - a)); return np.stack([e, np.cross(n, e), n], 1)
    @staticmethod
    def _tri32(V, F, ti):
        a = V[F[ti, 0]]; ba = V[F[ti, 1]] - a; ca = V[F[ti, 2]] - a
        e = ba / (np.linalg.norm(ba, axis=-1, keepdims=True) + np.float32(1e-12))
        n = np.cross(ba, ca)
        n /= (np.linalg.norm(n, axis=-1, keepdims=True) + np.float32(1e-12))
        return np.stack([e, np.cross(n, e), n], 1)
    def bones(s, wrist, R, elbow, flex, splay, shoulder=None):
        """Bone matrices; forearm and upper arm are fitted between the joints. s.rot, s.mid: their pure rotations and centres (for motion blur)."""
        A = np.zeros((18, 3, 3)); t = np.zeros((18, 3)); x0, x7 = s.T[0] - s.H[0], s.T[17] - s.H[17]; l0, l7 = np.linalg.norm(x0), np.linalg.norm(x7); Q = arc(R @ (x0 / l0), unit(wrist - elbow)) @ R; A[0] = Q @ stretch(x0 / l0, np.linalg.norm(wrist - elbow) / l0); t[0] = wrist - A[0] @ s.T[0]
        J = elbow; e = J + unit(J - wrist) * l7 if shoulder is None else np.asarray(shoulder, float); a = Q @ (x7 / l7); b = unit(e - J); Q7 = arc(a, b) @ Q; A[17] = Q7 @ stretch(x7 / l7, np.linalg.norm(e - J) / l7); t[17] = J - A[17] @ s.H[17]
        s.rot, s.mid = {0: Q, 1: R, 17: Q7}, {0: (wrist + J) / 2, 1: wrist + R[:, 0] * .008, 17: (J + e) / 2}
        for i in range(4):
            A[1 + i] = R; t[1 + i] = wrist
            for j in range(3):
                b = 5 + 3 * i + j; p = s.PAR[b]; d = s.T[b] - s.H[b]; ax = unit(np.cross([0, 0, 1.], d)); L = rotm(ax, flex[i, j])
                if j == 0: L = rotm([0, 0, 1.], splay[i] * s.side) @ L
                A[b] = A[p] @ L; J = A[p] @ s.H[b] + t[p]; t[b] = J - A[b] @ s.H[b]
        return A, t
    def pose(s, wrist, R, elbow, flex, splay, shoulder=None, need_fur=True):
        A, t = s.bones(np.asarray(wrist, float), R, np.asarray(elbow, float), flex, splay, shoulder); X = np.zeros_like(s.V)
        for b, i in enumerate(s.nz): X[i] += s.W[i, b][:, None] * (s.V[i] @ A[b].T + t[b])
        if not need_fur or s.skin_only:
            C = np.einsum('nij,nj->ni', A[s.CB], s.CV) + t[s.CB]
            return X, C, None
        C = np.einsum('nij,nj->ni', A[s.CB], s.CV) + t[s.CB]
        X32 = np.ascontiguousarray(X, dtype=np.float32)
        if _fur_pose_kernel is not None:
            return X, C, _fur_pose_kernel(X32, s.F, s.ti, s.ba, s.loc)
        # Fast float32 BLAS matmul fallback (3-4x faster than float64 einsum inside Blender's Python)
        L = s._tri32(X32, s.F, s.ti)
        r = (X32[s.F[s.ti]] * s.ba[..., None]).sum(1)
        return X, C, r[:, None] + np.matmul(s.loc, L)
