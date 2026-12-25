"""python audio.py OUT.wav [STEMDIR]
The sound of the film, computed from scratch with numpy: no samples. Everything is driven by the same track as the pictures: paw touches, camera speed,
head turns, slow motion. Birds and hawk have places in the forest, so they swing round when the squirrel turns its head."""
import sys, os, wave, numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy import fft as _sfft
from scipy.signal import fftconvolve
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
HERE = os.path.dirname(os.path.abspath(__file__)); TR = dict(np.load(HERE + '/../build/track.npz')); SR = 48000; DUR = 30.; N = int(SR * DUR); t = np.arange(N) / SR; FR = np.arange(900) / 30.
def tk(x, sm=0.): x = np.asarray(x, float); x = gaussian_filter1d(x, sm, axis=0) if sm else x; return np.interp(t, FR, x) if x.ndim == 1 else np.stack([np.interp(t, FR, x[:, k]) for k in range(x.shape[1])], 1)
def ss(a, b, x): q = np.clip((x - a) / (b - a), 0, 1); return q * q * (3 - 2 * q)
def rng(s): return np.random.default_rng(s)
def filt(x, fn): f = _sfft.rfftfreq(len(x), 1 / SR); return _sfft.irfft(_sfft.rfft(x, workers=-1) * fn(f), len(x), workers=-1)
def band(lo, hi, s=2): return lambda f: 1 / np.sqrt((1 + (lo / np.maximum(f, 1.)) ** (2 * s)) * (1 + (f / hi) ** (2 * s)))
def noise(n, seed, fn): y = filt(rng(seed).normal(size=n), fn); return y / y.std()
def drift(seed, fc, n=N): m = int(n / SR * fc * 8) + 16; y = gaussian_filter1d(rng(seed).normal(size=m), 3.2, mode='wrap'); return np.interp(np.arange(n) / SR * fc * 8, np.arange(m), y / y.std())
def add(bus, at, x, g=1., pan=0.):
    i = int(at * SR); n = min(len(x), N - i)
    if n > 0 and i >= 0: bus[i:i + n, 0] += x[:n] * g * np.sqrt(.5 * (1 - pan)); bus[i:i + n, 1] += x[:n] * g * np.sqrt(.5 * (1 + pan))
flut = lambda n, seed, lo, hi, k, o=1: np.exp(k * np.clip(noise(n, seed, band(lo, hi, o)), -2.6, 1.9) - .5 * k * k)      # uneven rustling, free of freak peaks
new = lambda: np.zeros((N, 2)); st = lambda a: a[:, None] * np.ones(2)

# ---------------------------------------------------------------- what the camera is doing
E, R = TR['eye'][:, 1], TR['R'][:, 1]; TAU = tk(TR['tau'][:, 1]); SLOW = np.interp(t, FR, TR['slow'].reshape(900, -1)[:, -1]); v = np.linalg.norm(np.gradient(E, axis=0), axis=1) * 30
for c in (384, 780): v[c - 2:c + 3] = np.interp(np.arange(c - 2, c + 3), [c - 3, c + 3], [v[c - 3], v[c + 3]])
w = np.r_[0, np.degrees(np.arccos(np.clip((np.einsum('nij,nij->n', R[1:], R[:-1]) - 1) / 2, -1, 1))) * 30]; w[[384, 385, 780, 781]] = 0
OPEN = tk(ss(-.02, .40, E[:, 0]), 1.2); IN = 1 - OPEN                                          # 0 deep in the hollow, 1 outside
MUTE = 1 - ss(21.30, 21.55, t) * (1 - .55 * ss(28.3, 29.3, t))                                 # the forest holds its breath when the hawk comes
FADE = ss(0, .55, t) * (1 - ss(29.05, 29.95, t))

# ---------------------------------------------------------------- building blocks
def ring(fs, ds, am, dur, g): q = np.arange(int(dur * SR)) / SR; return sum(a * np.sin(2 * np.pi * f * q + g.uniform(0, 6.283)) * np.exp(-q / d) for f, d, a in zip(fs, ds, am)) * (1 - np.exp(-q / .0002))
def burst(dur, lo, hi, g, a=.001, d=.02, s=2): n = int(dur * SR); q = np.arange(n) / SR; x = filt(g.normal(size=n), band(lo, hi, s)); return x / (x.std() + 1e-9) * (1 - np.exp(-q / a)) * np.exp(-q / d)
def put(o, at, x, g=1.): i = int(at * SR); n = min(len(x), len(o) - i); o[i:i + n] += x[:n] * g if n > 0 else 0
def thump(g, f, d=.024, a=1.): return ring([f, f * 1.9, f * 3.1], [d, d * .55, d * .3], [a, .42 * a, .2 * a], .22, g)
def claws(g, hard=1., n=None):
    """A paw with four sharp nails landing on bark."""
    o = np.zeros(int(.20 * SR))
    for _ in range(n or g.integers(4, 8)): f = g.uniform(1900, 6200); put(o, g.exponential(.0065), ring([f, f * 1.47, f * 2.13], [.0024, .0016, .0009], [1, .6, .45], .02, g), g.uniform(.25, 1.) * .5)
    r = burst(.11, 1700, 8500, g, .002, .020) * (.25 + np.abs(noise(int(.11 * SR), g.integers(1 << 30), band(60, 420)))) ** 1.4; put(o, .002, r, .13 * hard); put(o, 0, thump(g, g.uniform(190, 270), .010, .22)); return o
def moss(g): o = claws(g, .4, 3) * .42; put(o, 0, burst(.14, 260, 2100, g, .003, .024), .24); put(o, 0, thump(g, g.uniform(135, 180), .017, .30)); return o
def crunch(g, size=1.):
    """Dry leaves: many tiny brittle cracks, then the rustle of what was pushed aside."""
    o = np.zeros(int(.42 * SR)); n = int(g.poisson(58 * size))
    for a in np.minimum(g.gamma(1.25, .026, n), .36): f = float(np.clip(g.lognormal(np.log(3300), .45), 900, 11000)); d = g.uniform(.0004, .0021); put(o, a, ring([f, f * 1.63], [d, d * .6], [1, .5], .012, g), min(1.3, 10 ** g.normal(-.62, .34)))
    r = burst(.36, 1300, 7500, g, .010, .062) * (.2 + np.abs(noise(int(.36 * SR), g.integers(1 << 30), band(30, 260)))) ** 1.3; put(o, .004, r, .085 * size); put(o, 0, thump(g, g.uniform(120, 160), .015, .20 * size)); return o
def tone(f, amp, h2=.06, h3=.015): ph = 2 * np.pi * np.cumsum(f) / SR; return (np.sin(ph) + h2 * np.sin(2 * ph + .7) + h3 * np.sin(3 * ph)) * amp
def hump(n, a=.18, b=.35): q = np.linspace(0, 1, n); return ss(0, a, q) * (1 - ss(1 - b, 1, q))

# ---------------------------------------------------------------- birds, sung in world time
WN = int((TR['tau'].max() + 9.) * SR)
def note(f0, f1, dur, bend=0., h2=.05, trem=0., g=None): n = int(dur * SR); q = np.linspace(0, 1, n); f = f0 + (f1 - f0) * q + bend * np.sin(np.pi * q); a = hump(n) * (1 - trem * (.5 + .5 * np.sin(2 * np.pi * 62 * q * dur))); return tone(f, a, h2)
def tit(g): return [(k * .335 + o, note(f * (1 + g.normal(0, .004)), f * .985, d, 40, .04) * a) for k in range(g.integers(4, 7)) for o, f, d, a in ((0, 4250, .105, 1.), (.15, 3270, .135, .85))]
def chaffinch(g):
    o, at, f = [], 0., 4700.
    for k in range(12): d = .085 - .003 * k; o.append((at, note(f * 1.12, f * .82, d * .82, 220, .05) * (.55 + .04 * k))); at += d + .022; f *= .955 if k != 5 else .84
    return o + [(at + .01, note(2600, 4700, .07, 0) * .9), (at + .10, note(4900, 2500, .16, 500) * 1.)]
def robin(g):
    o, at = [], 0.
    for k in range(g.integers(9, 15)):
        f = g.uniform(2700, 6300); d = g.uniform(.035, .19); o.append((at, note(f, f * g.uniform(.72, 1.3), d, g.uniform(-700, 700), .035, g.uniform(0, .5)) * g.uniform(.35, 1.))); at += d + g.choice([.012, .03, .09], p=[.5, .35, .15])
    return o
def nuthatch(g): return [(k * .235, note(1750, 2950, .15, 180, .12) * (.7 + .05 * k)) for k in range(5)]
def goldcrest(g): return [(k * .115 + o, note(f, f * 1.03, .045, 0, .01) * a) for k in range(7) for o, f, a in ((0, 6900, .8), (.05, 6050, .6))] + [(.84, note(6300, 7300, .16, -600, .01))]
def pigeon(g): return [(at, note(f, f * .94, d, 14, .22) * a) for at, f, d, a in ((0, 455, .26, .7), (.36, 510, .58, 1.), (1.05, 470, .48, .8), (1.66, 480, .20, .6), (1.92, 455, .22, .55))]
def drum(g): return [(.058 * k * (1 - .012 * k), ring([1080, 1730, 640, 2600], [.011, .007, .016, .004], [1, .6, .5, .35], .06, g) * (1 - .038 * k)) for k in range(15)]
BIRDS = [  # who, first song (s), pause between songs, place in the forest, level
    (robin, .05, 3.3, (17, -7, 9.), .50, 1), (tit, .75, 4.1, (9, 14, 12.), .42, 2), (chaffinch, 1.9, 6.1, (26, 9, 14.), .60, 3), (goldcrest, 2.7, 3.9, (7, -12, 13.), .20, 4), (nuthatch, 5.2, 7.3, (-6, 8, 10.), .36, 5), (pigeon, .15, 7.2, (38, 26, 15.), .62, 6),
    (drum, 4.9, 9.5, (-30, 34, 13.), .62, 7), (robin, 2.4, 4.6, (3, 19, 7.), .30, 8), (tit, 3.6, 5.3, (30, -22, 11.), .38, 9), (chaffinch, 5.0, 7.7, (-22, -16, 13.), .46, 10), (robin, 1.2, 4.3, (44, 6, 12.), .62, 11), (goldcrest, .6, 5.6, (20, 21, 15.), .30, 12)]
def sung(fn, first, gap, seed):
    g = rng(200 + seed); o = np.zeros(WN); at = first
    while at < WN / SR - 3: [put(o, at + a, x) for a, x in fn(g)]; at += gap * g.uniform(.75, 1.3)
    return o
def place(s, pos, near=10., spread=.72, smooth=2.5):
    """A mono sound heard from a point in the forest by a moving, turning head."""
    p = np.asarray(pos, float); rel = (p if p.ndim == 2 else p[None]) - E; c = np.einsum('nij,ni->nj', R, rel); d = np.linalg.norm(rel, axis=1); h = np.hypot(c[:, 0], c[:, 2]) + .3; s_ = tk(c[:, 0] / h, smooth); f = tk(-c[:, 2] / h, smooth); d = tk(d, 4); g = near / np.maximum(d, 2.) * (.82 + .18 * f); o = np.empty((N, 2))
    for k, e in ((0, -1), (1, 1)): o[:, k] = np.interp(t - d / 343. + e * .00030 * s_, t, s, left=0, right=0) * g * np.sqrt(np.clip(.5 * (1 + e * spread * s_), .02, 1))
    return o
def far_ir(seed, rt=1.0, n=1.5):
    m = int(n * SR); q = np.arange(m) / SR; o = np.empty((m, 2))
    for k in range(2):
        g = rng(seed + k); a = noise(m, seed + 10 + k, band(250, 5200, 1)) * np.exp(-6.9 * q / rt) * .65 + noise(m, seed + 20 + k, band(180, 1500, 1)) * np.exp(-6.9 * q / (rt * 1.35)) * .5; e = np.zeros(m)
        for _ in range(26): e[int(g.uniform(.012, .16) * SR)] += g.choice([-1, 1]) * g.uniform(.3, 1.) * 9
        o[:, k] = a * ss(.004, .03, q) + filt(e, band(200, 4200, 1)) * np.exp(-q / .07)
    return o / np.sqrt((o ** 2).sum(0).mean())
def den_ir(seed=70):
    """The hollow: a small wooden room, 26 x 26 x 33 cm."""
    m = int(.22 * SR); q = np.arange(m) / SR; o = np.empty((m, 2))
    for k in range(2): g = rng(seed + k); o[:, k] = sum(a * np.sin(2 * np.pi * f * q + g.uniform(0, 6.28)) * np.exp(-q / d) for f, a, d in ((512, 1., .0062), (655, .9, .0056), (668, .8, .0056), (838, .6, .0050), (1090, .45, .0040), (1320, .4, .0036))) + noise(m, seed + 5 + k, band(400, 5000, 1)) * np.exp(-q / .008) * .9
    return o / np.sqrt((o ** 2).sum(0).mean())
conv = lambda x, ir: np.stack([fftconvolve(x[:, k], ir[:, k])[:N] for k in range(2)], 1)
FAR, DEN = far_ir(40), den_ir()

# ---------------------------------------------------------------- far away: wind, leaves, birds
def ambience():
    o = new(); wt = np.arange(WN) / SR; gust = np.exp(.30 * drift(11, .16, WN) + .13 * drift(12, .6, WN)); gust /= gust.mean()
    for k in range(2):
        a = noise(WN, 20 + k, lambda f: band(70, 420, 1)(f)) * gust * .60 + noise(WN, 22 + k, band(350, 1500, 1)) * gust ** 1.4 * .28; fl = flut(WN, 24 + k, 4, 38, .85); fl2 = flut(WN, 26 + k, 9, 70, .95)
        a = a + noise(WN, 28 + k, band(1900, 6800, 1)) * gust ** 1.9 * fl * .20 + noise(WN, 30 + k, band(4200, 11000, 1)) * gust ** 2.1 * fl2 * .085; o[:, k] = np.interp(TAU, wt, a)
    return o * .025
def birds():
    dry = new(); wt = np.arange(WN) / SR
    for fn, first, gap, pos, lev, seed in BIRDS: s = np.interp(TAU, wt, sung(fn, first, gap, seed)); dry += place(s * lev, np.array(pos))
    return (dry * .42 + conv(dry, FAR) * .95) * .200 * st(MUTE ** 2)
def outside(x):
    """What the wooden wall lets through when the listener is inside."""
    m = np.stack([filt(x[:, k], lambda f: band(60, 900, 1)(f) * .80 + band(40, 5000, 1)(f) * .22) for k in range(2)], 1); m = m * .8 + conv(m, DEN) * .30; return x * st(OPEN) + m * st(IN)

# ---------------------------------------------------------------- near: paws, breath, heart, the acorn
def paws():
    o = new(); S = TR['steps']; g = rng(5); side = -1; last = -9
    for a, k in S:
        side = -side if a - last < .115 else g.choice([-1, 1]); hard = .55 if a < 3.8 else 1.; hard *= g.uniform(.75, 1.15)
        if abs(a - 12.16) < .06: last = a; continue
        x = (moss, claws, crunch)[int(k)](g); add(o, a, x, .50 * hard * (1.15, .95, .85)[int(k)], .28 * side)
        nx = S[S[:, 0] > a + .10][:, 0]; gap = nx[0] - a if len(nx) else 9
        if .14 < gap < .42 and (a - last > .09 or k == 1) and a > 3.9: x = (moss, claws, crunch)[int(k)](g); add(o, a + gap * .52, x, .50 * hard * .72, -.15 * side); add(o, a + gap * .52 + g.uniform(.008, .02), (moss, claws, crunch)[int(k)](g), .34 * hard, .2 * side)   # hind feet push between the front touches
        last = a
    return o
def rustle(dur, g, lo=1500, hi=7600, rate=300, dens=1.):
    n = int(dur * SR); x = noise(n, g.integers(1 << 30), band(lo, hi, 1)) * flut(n, g.integers(1 << 30), 6, 60, 1.0) * .10
    for a in g.uniform(0, dur - .02, int(rate * dens * dur)): f = g.uniform(1800, 8200); put(x, a, ring([f], [g.uniform(.0004, .0016)], [1], .009, g), min(.42, 10 ** g.normal(-1.10, .30)))
    return x
def events():
    o = new(); g = rng(77); q = lambda d: np.arange(int(d * SR)) / SR
    for a, l in ((3.05, .10), (3.22, .13), (3.40, .09), (27.06, .16), (27.22, .14)): add(o, a, burst(.30, 350, 3200, g, .05, .09) * (.4 + np.abs(noise(int(.3 * SR), g.integers(1 << 30), band(20, 150)))), l * .6)       # fur brushing the wooden throat
    for a in (9.545, 9.575, 9.60): add(o, a, claws(g, 1.7, 9), .42, g.uniform(-.3, .3))                                                                                                                                 # push-off
    d = 1.15; n = int(d * SR); z = np.linspace(0, 1, n); add(o, 9.56, rustle(d, g) * (1 - z) ** 1.6, .42)
    creak = sum(np.sin(2 * np.pi * np.cumsum(f0 * (1 + .10 * np.sin(2 * np.pi * 1.3 * q(.7)[:int(.7 * SR)])) * (1 + .05 * noise(int(.7 * SR), 60 + j, band(5, 40)))) / SR) * a for j, (f0, a) in enumerate(((172, 1.), (346, .6), (517, .45), (694, .25)))) * np.clip(noise(int(.7 * SR), 66, band(18, 55, 1)), 0, 3) ** 1.5 * hump(int(.7 * SR), .1, .6); creak /= np.abs(creak).max()
    add(o, 9.62, creak, .05, -.2); L = 12.155                                                                                                                                                                                 # landing on the sagging limb
    x = np.zeros(int(1.6 * SR)); f = 58 + 92 * np.exp(-q(.5) / .035); put(x, 0, np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-q(.5) / .085), 1.); put(x, 0, burst(.3, 90, 900, g, .001, .035), .30); put(x, .0, burst(.2, 900, 6000, g, .001, .014), .10); add(o, L, x, .62)
    for a in (0, .012, .031, .052, .085): add(o, L + a, claws(g, 1.3), .34, g.uniform(-.4, .4))
    z = np.linspace(0, 1, int(1.5 * SR)); add(o, L + .02, rustle(1.5, g, dens=1.7) * (1 - z) ** 2 * (1 + .5 * np.sin(2 * np.pi * 3.1 * z * 1.5)), .75); add(o, L + .05, creak, .13, .1); add(o, L + .30, creak[::-1], .05, -.1)
    for a in np.arange(12.35, 13.9, .11): add(o, a + g.uniform(-.03, .03), ring([g.uniform(2500, 7000)], [.0012], [1], .01, g), .06 * g.uniform(.2, 1), g.uniform(-.8, .8))                                               # bits of bark trickling down
    add(o, 15.98, thump(g, 110, .03, 1.), .22); add(o, 16.05, crunch(g, 2.0), .20)                                                                                                                                         # off the log
    z = np.linspace(0, 1, int(.62 * SR)); add(o, 18.18, rustle(.62, g, dens=.9) * hump(len(z), .3, .4), .26)                                                                                                             # hands in the leaves
    for a, l in ((18.66, 1.), (18.70, .6), (18.74, .5)): add(o, a, shell(g), .20 * l, .1)
    add(o, 18.76, rustle(.35, g) * hump(int(.35 * SR), .1, .7), .22)
    for a in np.sort(g.uniform(19.60, 20.95, 24)): add(o, a, shell(g) * .5 + np.pad(burst(.03, 2500, 9000, g, .002, .006), (0, int(.12 * SR) - int(.03 * SR))) * .12, .085 * g.uniform(.3, 1.), g.uniform(-.35, .35))         # nails turning the nut
    add(o, 23.60, crunch(g, 1.6), .34, -.2); add(o, 23.68, crunch(g, 1.5), .30, .2)                                                                                                                                       # kicking off into the sprint
    add(o, 27.62, burst(.5, 250, 2600, g, .06, .12) * (.4 + np.abs(noise(int(.5 * SR), 91, band(12, 90)))), .055)
    for a, l, p in ((28.02, 1., 0), (28.075, .42, .15), (28.13, .55, -.2), (28.165, .25, .1), (28.25, .30, .25), (28.33, .12, .3)): x = shell(g, True); add(o, a, x, .36 * l, p)
    return o
def shell(g, wood=False):
    f = g.uniform(1850, 2500); x = ring([f, f * 1.71, f * 2.62, f * 3.9], [.0075, .005, .003, .0018], [1, .7, .5, .3], .12, g) * .6
    if wood: x = x + ring([g.uniform(560, 760), g.uniform(980, 1250)], [.016, .010], [.9, .6], .12, g)
    return x
def breath():
    o = new(); g = rng(31); S = TR['steps'][:, 0]
    def puff(a, d, lev, out=True, sharp=False):
        n = int(d * SR); x = noise(n, g.integers(1 << 30), (lambda f: band(320, 1500, 1)(f) + .55 * band(1300, 2400, 2)(f)) if out else (lambda f: .6 * band(700, 2100, 1)(f) + .7 * band(2300, 4600, 2)(f))) * (hump(n, .10, .55) if sharp else hump(n, .38, .5)) ** 1.4; add(o, a, x * (1 + .25 * noise(n, g.integers(1 << 30), band(20, 90, 1))), lev * .040)
    calm = [(.30, .42, .55, 0), (.80, .52, .6, 1), (1.42, .22, .4, 0)]; [puff(a, d, l, bool(k)) for a, d, l, k in calm]
    for a in (1.72, 1.855, 1.985, 2.29, 2.41, 17.33, 17.46, 17.595, 17.735, 17.90, 18.03): puff(a, .085, 1.25, False, True); puff(a + .075, .045, .45, True)
    def pant(a, b, r0, r1, l0, l1):
        x = a
        while x < b: q = (x - a) / (b - a); r = r0 + (r1 - r0) * q; l = (l0 + (l1 - l0) * q) * g.uniform(.8, 1.15); puff(x, .46 / r, .8 * l, False); puff(x + .47 / r, .50 / r, l, True); x += 1 / r
    pant(2.6, 4.0, 1.7, 2.2, .5, .7); pant(4.1, 5.8, 4., 4., .8, .9); pant(5.85, 7.9, 3.8, 4.2, .9, 1.); pant(7.95, 9.2, 2.9, 2.4, .9, .7); puff(9.22, .33, 1.3, False); pant(12.28, 12.8, 3.4, 3.6, 1.1, 1.); pant(12.85, 16.75, 4., 3.7, .8, 1.); pant(16.8, 17.25, 3., 2.8, 1., .8); pant(18.2, 21.25, 2.2, 2., .55, .5); puff(21.40, .13, 1.7, False, True); pant(23.7, 26., 4.4, 4.6, 1., 1.25); pant(26., 27.6, 4.6, 4.4, 1.25, 1.4); pant(27.6, 28.95, 4.2, 2.1, 1.4, .9); puff(29.02, .82, 1.0, True); return o
def heart():
    o = new(); g = rng(8)
    def beat(a, l, s=1.):
        for off, f, k in ((0, 62, 1.), (.105 / s, 78, .62)): q = np.arange(int(.30 / s * SR)) / SR; ph = 2 * np.pi * np.cumsum(f * s * (1 + .9 * np.exp(-q * s / .018))) / SR; x = np.tanh(2.2 * np.sin(ph) * np.exp(-q * s / .045) * (1 - np.exp(-q / .003))); add(o, a + off, x + .10 * burst(len(q) / SR, 90, 420, g, .003, .016), l * k * .25)
    a = 21.52
    while a < 23.62: z = (a - 21.52) / 2.1; beat(a, .35 + .75 * ss(0, .5, z)); a += 1 / (3.0 + 1.5 * z)
    a = 23.62
    while a < 24.6: beat(a, .55 * (1 - (a - 23.62) / 1.05)); a += .21
    a = 27.66
    while a < 29.5: z = (a - 27.66) / 1.84; beat(a, .55 * (1 - z) ** .8); a += .235 + .20 * z
    for a in (9.98, 11.28): beat(a, .95, .42)
    return o
def rush():
    """Air in the ears: louder and brighter with speed; and the swish of quick turns of the head."""
    o = new(); vv = tk(v, 1.6); ww = tk(np.minimum(w, 1500), 1.); real = vv / np.maximum(SLOW, .15); sl = np.where(SLOW < .9, 1, 0.); sl = gaussian_filter1d(sl, .10 * SR); hush = .30 + 1.05 * np.exp(-((t - 9.70) / .24) ** 2) + .85 * ss(11.35, 12.10, t)      # push-off, a deep hush, and the branch rushing up
    for k in range(2):
        for f, sd in ((90, 0), (180, 1), (360, 2), (720, 3), (1440, 4), (2900, 5), (5800, 6)):
            n = noise(N, 300 + 10 * k + sd, band(f * .7, f * 1.4, 2)) * flut(N, 600 + 10 * k + sd, 1.5 + f / 400, 9 + f / 90, .50 if f < 1000 else .34); fc = 160 + 260 * real; run = (real / 3.) ** 1.6 / (1 + (f / fc) ** 1.5) * (1 - .78 * sl); fl = f / .22; fly = sl * (real / 5.) ** 1.2 / (1 + (fl / 1450.) ** 2) * (1 + .30 * np.clip(drift(400 + 10 * k + sd, 1.2), -2, 2)); swish = (ww / 700.) ** 1.6 / (1 + ((np.log2(f / 900.)) / 1.5) ** 2)
            o[:, k] += n * (run * .026 + np.maximum(fly, 0) * hush * .056 + np.minimum(swish, 2.2) * .030)
    q = np.clip((t - 9.55) / 2.62, 0, 1); f = 46 - 10 * q; sub = np.sin(2 * np.pi * np.cumsum(f) / SR) * ss(9.56, 9.9, t) * (1 - ss(11.7, 12.15, t)) * .055; return (o + st(sub)) * st(.35 + .65 * OPEN)
def raptor():
    """A jay screams, the woods fall silent, wings, and the call from above."""
    dry = new(); g = rng(64); o = new()
    def scream(d, f0, seed): n = int(d * SR); q = np.linspace(0, 1, n); f = f0 * (1 + .10 * np.sin(np.pi * q) - .14 * q) * (1 + .035 * noise(n, seed, band(40, 260, 1))); ph = 2 * np.pi * np.cumsum(f) / SR; x = sum(np.sin(k * ph + k) * a for k, a in ((1, .5), (2, 1.), (3, .8), (4, .45), (5, .25))); return (x * (.55 + .45 * np.sin(2 * np.pi * 118 * q * d) ** 2) * .5 + noise(n, seed + 1, band(1400, 5200, 1)) * .42) * hump(n, .06, .25)
    s = np.zeros(N)
    for a, d, f, l in ((21.33, .40, 1080, 1.), (21.86, .36, 1130, .8), (22.95, .34, 1060, .30)): put(s, a, scream(d, f, int(a * 100)), l)
    dry += place(s, np.array((-2., 16., 9.)), 9.) * .20; s = np.zeros(N)
    for k in range(6): put(s, 22.05 + .155 * k + g.uniform(-.012, .012), ring([3350, 5050, 6900], [.012, .008, .004], [1, .5, .3], .07, g) + note(3700, 3100, .07) * np.exp(-np.linspace(0, 5, int(.07 * SR))) * .6, .30 * (1 - .10 * k))
    dry += place(s, np.array((14., 2., 5.)), 9.) * .16; n = int(1.02 * SR); q = np.linspace(0, 1, n); f = (2350 + 900 * ss(0, .10, q) - 1130 * q ** 1.25) * (1 + .012 * noise(n, 71, band(50, 170, 1))); ph = 2 * np.pi * np.cumsum(f) / SR; x = (np.sin(ph) + .55 * np.sin(2 * ph + .4) + .28 * np.sin(3 * ph) + .10 * np.sin(4 * ph)) * (.8 + .2 * noise(n, 72, band(60, 300, 1))) * hump(n, .07, .55); s = np.zeros(N); put(s, 22.40, x); dry += place(s, np.array((9., 5., 22.)), 11.) * .30
    o += dry * .75 + conv(dry, FAR) * .80
    for a, l in ((22.03, .8), (22.33, 1.)):
        m = int(.36 * SR); z = np.linspace(0, 1, m); e = ss(0, .32, z) * (1 - ss(.36, 1, z)); x = noise(m, int(a * 77), band(55, 330, 2)) * e + noise(m, int(a * 78), band(500, 1900, 1)) * e ** 1.6 * .28; add(o, a, x, .105 * l, .05); add(o, a + .012, x, .04 * l, -.3)
    z = np.clip((t - 21.12) / .55, 0, 1); o += np.stack([noise(N, 81, band(110, 700, 1)), noise(N, 82, band(110, 700, 1))], 1) * st(np.sin(np.pi * z) ** 2 * .050); z = ss(21.25, 22.3, t) * (1 - ss(23.35, 23.75, t)); drone = (np.sin(2 * np.pi * 41 * t) + .6 * np.sin(2 * np.pi * 43.3 * t) + .22 * np.sin(2 * np.pi * 87 * t)) * z * .036; return o + st(drone)

GAIN = 1.75
if __name__ == '__main__':
    out = sys.argv[1]
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        f_paws = ex.submit(paws)
        f_ev = ex.submit(events)
        f_br = ex.submit(breath)
        f_ht = ex.submit(heart)
        f_amb = ex.submit(lambda: outside(ambience() * st(1 - .45 * ss(21.35, 21.8, t) * (1 - ss(23.4, 24.2, t)))))
        f_brd = ex.submit(lambda: outside(birds()))
        f_hwk = ex.submit(lambda: outside(raptor()))
        f_rsh = ex.submit(rush)
        self_ = f_paws.result() * .95 + f_ev.result() + f_br.result() + f_ht.result()
        room = conv(self_, DEN) * st(IN) * .55 + conv(self_, FAR) * st(OPEN) * .10
        stems = dict(ambience=f_amb.result(), birds=f_brd.result(), hawk=f_hwk.result(), near=self_ + room, rush=f_rsh.result())
    mix = sum(stems.values()) * st(FADE)
    mix = mix * GAIN; pk = np.abs(mix).max(1); lim = .80; g = np.minimum(1, lim / np.maximum(pk, 1e-9)); g = gaussian_filter1d(minimum_filter1d(g, int(.012 * SR)), .004 * SR); mix = mix * st(g); mix = np.tanh(mix * 1.05) / 1.05
    print('peak %.3f  rms %.4f  strongest limiting %.2f' % (np.abs(mix).max(), np.sqrt((mix ** 2).mean()), g.min()))
    for k, x in stems.items(): print('%-9s rms %.4f  peak %.3f' % (k, np.sqrt((x ** 2).mean()), np.abs(x).max()))
    d = rng(1).triangular(-1, 0, 1, mix.shape) / 32767; y = (np.clip(mix * .97 + d, -1, 1) * 32767).astype('<i2'); tmp_wav = out + '.part.wav'; W = wave.open(tmp_wav, 'wb'); W.setnchannels(2); W.setsampwidth(2); W.setframerate(SR); W.writeframes(y.tobytes()); W.close(); os.replace(tmp_wav, out)
    if len(sys.argv) > 2: np.savez(sys.argv[2] + '/stems.npz', **{k: x.astype(np.float32) for k, x in stems.items()})
