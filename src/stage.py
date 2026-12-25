"""The set: home oak with hollow and limb, the gap, the neighbour's limb, forest, floor. All layout is seeded."""
from bl import *
from mathutils import Euler
import mats as MT
import sys; sys.path.insert(0, ROOT + '/src')
from world import ground_z, path_dist, ACORN, PATH_A
from geo_consts import axis, radius
from meshlib import grid_faces, rooted
SUN_AZ, SUN_EL = math.radians(35), math.radians(27)
def sun_vec(az=SUN_AZ, el=SUN_EL): return np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])

def light(az=SUN_AZ, el=SUN_EL, sun=5.2, sky=.16, col=(1.0, .86, .68)):
    sc = bpy.context.scene; L = bpy.data.lights.new('sun', 'SUN'); L.energy = sun; L.angle = .0093; L.color = col; o = obj(L, 'sun'); o.rotation_mode = 'QUATERNION'; o.rotation_quaternion = Vector(sun_vec(az, el)).to_track_quat('Z', 'Y')
    w = bpy.data.worlds.new('sky'); sc.world = w; w.use_nodes = True; t = NT(w.node_tree)
    baked = ROOT + '/build/sky_env.exr'
    if os.path.exists(baked) and os.environ.get('SQUIRREL_BAKE_SKY', '1') != '0':
        im = bpy.data.images.load(baked, check_existing=True); im.colorspace_settings.name = 'Linear Rec.709' if 'Linear Rec.709' in [x.identifier for x in im.colorspace_settings.bl_rna.properties['name'].enum_items] else 'Linear'
        env = t.n('ShaderNodeTexEnvironment', image=im)
        t.n('ShaderNodeOutputWorld', {0: t.n('ShaderNodeBackground', {0: env.outputs[0], 1: sky / .21})})
    else:
        s = t.n('ShaderNodeTexSky'); s.sky_type = 'MULTIPLE_SCATTERING'; s.sun_disc = False; s.sun_elevation = el; s.sun_rotation = math.pi / 2 - az; s.altitude = 200; s.air_density = 1.0; s.aerosol_density = 2.2
        dv = t.n('ShaderNodeSeparateXYZ', {0: t.n('ShaderNodeTexCoord').outputs['Generated']}).outputs; zz = t.m('MAXIMUM', dv[2], .06); q = t.n('ShaderNodeCombineXYZ', {0: t.m('DIVIDE', dv[0], zz), 1: t.m('MULTIPLY', t.m('DIVIDE', dv[1], zz), 2.6), 2: 3.7}); cl = t.rng(t.noise(q, 1.15, 7, .62, .9), .47, .78, 0, .62, True); col_ = t.mix(cl, s, (6.6, 6.8, 7.1, 1)); t.n('ShaderNodeOutputWorld', {0: t.n('ShaderNodeBackground', {0: col_, 1: sky})})
    w.cycles.sampling_method = 'MANUAL'; w.cycles.sample_map_resolution = 512; return o

_tree = {}
def tree_mesh(k):
    if k not in _tree: _tree[k] = (part(k[:-1], 'fine', MT.bark(False), seam=True), tree_mesh(k[:-1])[1]) if k[-1] == '+' else (part(k, 'wood', MT.bark(False), seam=True), part(k, 'leaf', MT.leaf()))
    return _tree[k]
def put_tree(k, x, y, s=1., a=0., z=None, name=None):
    M = Matrix.Translation((x, y, float(ground_z(x, y)) - .05 if z is None else z)) @ Matrix.Rotation(a, 4, 'Z') @ Matrix.Scale(s, 4); w, l = tree_mesh(k); n = name or f'tr_{k}_{x:.1f}_{y:.1f}'
    ow = obj(w, n + '_w', M); ol = obj(l, n + '_l', M); return ow, ol

def home(hero=True, top=True):
    """Home oak and its limb."""
    o = [obj(part('trunk', mat=MT.bark(), seam=True)), obj(part('limb', mat=MT.bark(), seam=True)), obj(part('cavity', mat=MT.hollow(), seam=True))]
    if top:
        M = Matrix.Translation((0, 0, 1.6)) @ Matrix.Rotation(2.2, 4, 'Z') @ Matrix.Scale(.98, 4); obj(crown(M), 'crown_w', M); obj(tree_mesh('oakB')[1], 'crown_l', M)
    return o
def crown(M, n=18, k=36):
    """Wood of a forest oak's crown on the hollow trunk. Its stem stands a hand's breadth beside the trunk's axis, so its foot is led out of the trunk over a metre and a half: a swelling instead of a step."""
    d = npz('oakB'); v, f, uv, c = (d['wood_' + q] for q in ('v', 'f', 'uv', 'c')); S = v[:35 * n].reshape(-1, n, 3).astype(float); zl = S[:, :, 2].mean(1); j = int((zl < 7.3).sum()); A = np.array(M); W = S @ A[:3, :3].T + A[:3, 3]; C = W.mean(1); r = np.linalg.norm(W - C[:, None], axis=2).mean(1)
    z = np.linspace(7.2, C[j, 2], k + 1)[:-1]; at = lambda q: np.interp(z, C[:, 2], q); t = ss(7.5, C[j, 2] - .05, z)[:, None]; ce = np.column_stack([axis(z), z]) * (1 - t) + np.column_stack([at(C[:, 0]), at(C[:, 1]), z]) * t; ra = (radius(z) - .035) * (1 - t[:, 0]) + at(r) * t[:, 0]
    V = (ce[:, None] + ra[:, None, None] * ((W[j] - C[j]) / r[j])[None] - A[:3, 3]) @ np.linalg.inv(A[:3, :3]).T; U_ = np.stack(np.broadcast_arrays(uv[j * n:j * n + n, 0][None], np.interp(z, C[:, 2], uv[:35 * n:n, 1])[:, None]), -1); m = j * n; f = f[(f >= m).all(1)] - m + k * n
    return mesh('crown', np.concatenate([V.reshape(-1, 3), v[m:]]), np.concatenate([grid_faces(k + 1, n, True), f]), np.concatenate([U_.reshape(-1, 2), uv[m:]]), dict(c=np.concatenate([np.zeros(k * n), c[m:]])), MT.bark(False), seam=True)

def neighbour():
    obj(part('land', mat=MT.bark(), seam=True)); put_tree('oakB', 10.22, -.12, 1.0, .9)

def in_wedge(x, y, x0, y0, az, half, rmax):
    d = math.hypot(x - x0, y - y0); a = (math.atan2(y - y0, x - x0) - az + math.pi) % (2 * math.pi) - math.pi; return d < rmax and abs(a) < half

def forest(seed=4, n=190, sun_gap=19, under=130, ring=1700):
    g = np.random.default_rng(seed); P = [(0, 0, 3.2), (10.22, -.12, 3.2)]; out = 0; tries = 0
    while out < n and tries < 20000:
        tries += 1; r = 5.5 + 72 * g.random() ** .72; a = g.uniform(0, 2 * math.pi); x, y = 4 + r * math.cos(a), .5 + r * math.sin(a); s = g.uniform(.82, 1.22); dm = 3.3 if r < 25 else 3.9
        if any((x - q[0]) ** 2 + (y - q[1]) ** 2 < dm ** 2 for q in P): continue
        if in_wedge(x, y, 0, 0, SUN_AZ, .20, sun_gap) or in_wedge(x, y, 5, 0, SUN_AZ, .20, sun_gap) or in_wedge(x, y, 0, 0, 0, .20, 24) or in_wedge(x, y, 2.8, 1.9, SUN_AZ, .12, 26): continue
        if abs(y) < 3.2 and -2 < x < 12: continue
        P.append((x, y, dm)); put_tree(g.choice(['oakA', 'oakB', 'oakC']), x, y, s, g.uniform(0, 6.28)); out += 1
    m = 0; tries = 0; U = []
    while m < under and tries < 8000:
        tries += 1; r = 4 + 34 * g.random() ** .8; a = g.uniform(0, 2 * math.pi); x, y = 4 + r * math.cos(a), .5 + r * math.sin(a)
        if any((x - q[0]) ** 2 + (y - q[1]) ** 2 < 1.6 for q in P + U) or (-1 < x < 11 and abs(y) < 1.9) or path_dist(np.array(x), np.array(y)) < 2.6 or in_wedge(x, y, 2.8, 1.9, SUN_AZ, .22, 13) or in_wedge(x, y, 0, 0, SUN_AZ, .16, 9): continue
        U.append((x, y)); k = g.choice(['under', 'under', 'under2']); sz, ro = g.uniform(.95, 1.5) if k == 'under' else g.uniform(.7, 1.2), g.uniform(0, 6.28); m += 1
        if not in_wedge(x, y, 2.8, 1.9, SUN_AZ, .28, 22): put_tree(k + '+' * (math.hypot(x - 2.8, y - 1.9) < 9), x, y, sz, ro, name=f'tr_{k}_{x:.1f}_{y:.1f}')   # keep a shaft of sun on the run and the acorn
    far_trees(ring, seed + 1); far_under(1300, seed + 2)
    print('forest', out, m, flush=True)

def far_trees(n, seed):
    """Distant wood on rising ground: instanced trees, density falls with distance."""
    g = np.random.default_rng(seed); i = np.arange(n); r = np.sqrt(60 ** 2 + (176 ** 2 - 60 ** 2) * ((i + .5) / n) ** 1.15); a = i * 2.39996 + g.uniform(-.25, .25, n); x, y = 4 + r * np.cos(a), r * np.sin(a); pos = np.stack([x, y, ground_z(x, y) - .1], 1); eu = np.stack([0 * x, 0 * x, g.uniform(0, 6.28, n)], 1); sc = g.uniform(.85, 1.35, n); ix = g.integers(0, 3, n)
    for k, q in enumerate('wl'): scatter('far_' + q, [tree_mesh(o)[k] for o in ('oakA', 'oakB', 'oakC')], pos, eu, sc, ix)

def far_under(n, seed):
    """Hazel and holly between the distant trunks: closes the horizon below the canopy."""
    g = np.random.default_rng(seed); r = 33 + 92 * ((np.arange(n) + .5) / n) ** 1.25; a = np.arange(n) * 2.39996 + g.uniform(-.4, .4, n); x, y = 4 + r * np.cos(a), .5 + r * np.sin(a); eu = np.stack([0 * x, 0 * x, g.uniform(0, 6.28, n)], 1); sc = g.uniform(.95, 1.75, n); ix = g.integers(0, 2, n); sink = np.where(g.random(n) < .72, g.uniform(.75, 1.1, n), 0) * np.where(ix == 0, 1.57, .82) * sc; pos = np.stack([x, y, ground_z(x, y) - .1 - sink], 1)
    for k, q in enumerate('wl'): scatter('faru_' + q, [tree_mesh(o)[k] for o in ('under', 'under2')], pos, eu, sc, ix)

def floor_far():
    obj(part('ground', 'far', MT.humus())); obj(part('ground', 'near', MT.humus()))

def carpet(seed=8, rmax=44, keep=None):
    g = np.random.default_rng(seed); ms = [part('carpet', f'{k}{i}', MT.leaf()) for k in 'TH' for i in range(3)]; q = np.arange(-rmax, rmax, 1.18); X, Y = np.meshgrid(q + 4, q + 1); x = (X + g.uniform(-.25, .25, X.shape)).ravel(); y = (Y + g.uniform(-.25, .25, X.shape)).ravel()
    m = np.hypot(x - 4, y - 1) < rmax; m &= np.hypot(x, y) > .75
    if keep is not None: m &= keep(x, y)
    x, y = x[m], y[m]; e = .3; dzx = (ground_z(x + e, y) - ground_z(x - e, y)) / (2 * e); dzy = (ground_z(x, y + e) - ground_z(x, y - e)) / (2 * e); a = g.uniform(0, 6.28, len(x)); Z = np.stack([-dzx, -dzy, 1 + 0 * x], 1); X0 = np.stack([np.cos(a), np.sin(a), np.cos(a) * dzx + np.sin(a) * dzy], 1)
    sz = g.uniform(.9, 1.15, len(x)); ix = g.integers(0, 3, len(x)) + 3 * (np.hypot(x - 1.7, y - 1.16) < 4.2)          # finely cut tiles around the ground route
    return scatter('carpet', ms, np.stack([x, y, ground_z(x, y) + .012], 1), euler_from(X0, Z), sz, ix)

def camera(lens=21.0, fstop=5.6):
    c = bpy.data.cameras.new('eye'); c.type = 'PANO'; c.panorama_type = 'FISHEYE_EQUISOLID'; c.fisheye_lens = lens; c.fisheye_fov = math.pi; c.sensor_width = 36; c.sensor_height = 20.25; c.sensor_fit = 'HORIZONTAL'; c.clip_start = .002; c.clip_end = 400
    c.dof.use_dof = True; c.dof.aperture_fstop = fstop; o = obj(c, 'eye'); bpy.context.scene.camera = o; return o
def aim(cam, pos, look, roll=0., focus=1.0, fstop=None):
    d = Vector(look) - Vector(pos); q = d.to_track_quat('-Z', 'Y').to_matrix().to_4x4(); cam.matrix_world = Matrix.Translation(pos) @ q @ Matrix.Rotation(roll, 4, 'Z'); cam.data.dof.focus_distance = focus
    if fstop: cam.data.dof.aperture_fstop = fstop

def sample_surface(file, n, seed, mask, key='m', lift=0.):
    """Random points + normals on a hero mesh, density ~ area x mask(c, v, normal)."""
    d = npz(file); v, f, c = d[key + '_v'], d[key + '_f'], d[key + '_c']; a, b, q = v[f[:, 0]], v[f[:, 1]], v[f[:, 3]]; N = np.cross(b - a, q - a); A = np.linalg.norm(N, axis=1); N /= A[:, None] + 1e-12; ctr = v[f].mean(1); w = A * mask(c[f].mean(1), ctr, N); g = np.random.default_rng(seed); cs = np.cumsum(w); i = np.searchsorted(cs, g.random(n) * cs[-1]); u = g.random((n, 2)); p = a[i] + (b[i] - a[i]) * u[:, :1] + (q[i] - a[i]) * u[:, 1:]; return p + N[i] * lift, N[i]
def rand_frame(N, g, tilt=.25):
    X = np.cross(N, g.normal(0, 1, N.shape)); return euler_from(X, N + g.normal(0, tilt, N.shape))
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def dress_moss():
    """Real tufts where the bark shader turns green."""
    moss_on('limb', 5200, 91, lambda c, x, N: ss(.45, .9, c), (.34, .78)); moss_on('land', 1500, 92, lambda c, x, N: ss(.45, .9, c), (.34, .75)); moss_on('trunk', 5200, 93, lambda c, x, N: ss(.40, .75, c) * (x[:, 2] < 2.7) * (np.abs((np.arctan2(x[:, 1], x[:, 0]) - .75)) < 1.5), (.36, .95))
def moss_on(file, n, seed, mask, size=(.75, 1.35)):
    g = np.random.default_rng(seed); p, N = sample_surface(file, n, seed, mask, lift=-.0012); N = N + [0, 0, .35]; N /= np.linalg.norm(N, axis=1, keepdims=True)
    ms = [part('moss', f'M{i}', MT.green('moss', (.020, .040, .006), (.172, .232, .040), .34, .6, 1.4, along=0)) for i in range(5)]; return scatter('moss_' + file, ms, p, rand_frame(N, g, .18), g.uniform(*size, n), g.integers(0, 5, n))

def twigs_near(seed=3):
    """Leafy shoots and branches around the limb and the gap; returns the objects for wind animation and, per branch, (object, plain wood, wood for near views)."""
    from geo_consts import limb_axis, limb_r, land_axis
    g = np.random.default_rng(seed); O = []; S = [(part('sprays', f'w{i}', MT.bark(False), seam=True), part('sprays', f'l{i}', MT.leaf())) for i in range(6)]; B = [(part(f'br{i}', 'wood', MT.bark(False), seam=True), part(f'br{i}', 'leaf', MT.leaf())) for i in range(3)]
    def add(pair, p, d, up, s, n):
        E = euler_from(np.array([d], float), np.array([up], float))[0]; M = Matrix.Translation(p) @ Euler(E).to_matrix().to_4x4() @ Matrix.Scale(s, 4)
        for me, k in zip(pair, 'wl'): o = obj(me, f'{n}_{k}', M); O.append(o)
    for i, (s, az, el, sc) in enumerate([(1.62, -1.9, -.1, .9), (2.12, 1.75, .15, 1.0), (2.60, -1.5, .05, 1.05), (3.02, 1.35, .25, 1.0), (3.38, -1.15, .2, 1.1), (3.72, 1.05, .1, 1.05), (4.02, -.95, .3, 1.0), (4.28, .85, .35, 1.0), (4.50, -.7, .05, 1.0), (4.62, .55, .28, .95), (4.72, -.25, .15, .95), (4.74, .1, -.25, .9)]):
        p = limb_axis(np.array([s]))[0]; r = float(limb_r(np.array([s]))[0]); d = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)]); add(S[i % 6], p + d * r * .8, d, (0, 0, 1), sc, f'sp{i}')
    for i, (s, az, el, sc) in enumerate([(.0, 2.7, .2, .9), (.05, -2.4, .1, .95), (.35, 2.2, .4, 1.0), (.6, -2.0, .3, 1.05), (.9, 1.7, .2, 1.0), (1.3, -1.6, .3, 1.0), (1.8, 1.4, .3, 1.0), (2.3, -1.3, .2, 1.0)]):
        p = land_axis(np.array([s]))[0]; d = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)]); add(S[(i + 3) % 6], p, d, (0, 0, 1), sc, f'la{i}')
    # branches: p, azimuth, elevation, scale, variant (mesh axis is +z, so tilt it over)
    z = np.linspace(4, 9, 60); w = npz('oakB')['wood_v'][:35 * 18].reshape(35, 18, 3).astype(float); c = w.mean(1); T = np.array(Matrix.Translation((10.22, -.12, float(ground_z(10.22, -.12)) - .05)) @ Matrix.Rotation(.9, 4, 'Z')); line = [np.column_stack([axis(z), z, radius(z)]), np.column_stack([c @ T[:3, :3].T + T[:3, 3], np.linalg.norm(w - c[:, None], axis=2).mean(1)])]; near = []          # centre lines of the home oak and its neighbour
    for i, (p, az, el, sc, k) in enumerate([((.15, .22, 7.35), 1.05, .25, .95, 0), ((.15, -.20, 7.55), -.95, .30, 1.0, 1), ((-.05, .25, 5.6), 1.75, .1, 1.0, 2), ((.05, -.25, 5.2), -1.35, .05, 1.1, 0), ((9.95, .1, 7.3), 2.55, .15, 1.15, 1), ((9.95, -.2, 7.1), -2.5, .15, 1.15, 0), ((9.9, -.1, 8.1), 3.1, .2, 1.1, 2), ((9.98, .15, 5.4), 2.7, .0, 1.1, 0), ((9.95, -.35, 5.2), -2.7, .05, 1.1, 1), ((2.95, .06, 6.55), 1.0, -.05, .62, 2), ((2.05, -.02, 6.50), -1.05, -.1, .62, 1)]):
        d = Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))); M = Matrix.Translation(p) @ d.to_track_quat('Z', 'Y').to_matrix().to_4x4() @ Matrix.Rotation(i * 1.7, 4, 'Z') @ Matrix.Scale(sc, 4)
        for me, q in zip(B[k], 'wl'): O.append(obj(me, f'br{i}_{q}', M))
        b = npz(f'br{k}'); v = b['fine_v']; R = np.array(M)
        if i < 9: v = rooted(v, R[:3, :3], R[:3, 3], line[i > 3])          # grown out of its trunk
        near.append((O[-2], B[k][0], mesh(f'br{i}_near', v, b['fine_f'], b['fine_uv'], dict(c=b['fine_c']), MT.bark(False), seam=True)))
    return O, near

def herbs(seed=12, n=520, rmax=30, clear=1.2):
    """Ferns, grass and seedlings that read from above and fill the middle distance."""
    g = np.random.default_rng(seed); r = 1.5 + rmax * g.random(n) ** .75; a = g.uniform(0, 6.28, n); cx, cy = 4 + r * np.cos(a), 1 + r * np.sin(a); keep = (path_dist(cx, cy) > clear) & (np.hypot(cx, cy) > .8); cx, cy = cx[keep], cy[keep]; pos, eu, sc, ix = [], [], [], []
    for x, y in zip(cx, cy):
        m = g.integers(5, 11); s = g.uniform(.38, .72); t0 = g.uniform(0, 6.28)
        for j in range(m): t = t0 + j * 2.4 + g.uniform(-.2, .2); lean = g.uniform(-.15, .45); X = np.array([[math.cos(t) * math.cos(lean), math.sin(t) * math.cos(lean), -math.sin(lean)]]); eu.append(euler_from(X, np.array([[0, 0, 1.]]))[0]); pos.append((x + .02 * math.cos(t), y + .02 * math.sin(t), float(ground_z(x, y)))); sc.append(s * g.uniform(.8, 1.15)); ix.append(g.integers(0, 4))
    ms = [part('fern', f'F{i}', MT.green('fern', (.050, .115, .014), (.075, .150, .018), .42, .6, 1.45, spec=.15)) for i in range(4)]; scatter('ferns', ms, pos, eu, sc, ix)
