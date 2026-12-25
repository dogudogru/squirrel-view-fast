"""The film set in motion: reads build/track.npz and drives eye, paws, acorn, hawk, wind and leaves for any frame."""
from floor import *
from rig import *
from bpy_extras import anim_utils
from geo_consts import land_axis
FPS, NF = 30, 900
TR = dict(np.load(ROOT + '/build/track.npz')); F3 = (np.arange(NF)[:, None] + np.array([-.25, 0, .25])).ravel(); TAU = TR['tau']

def animate(o, path, frames, vals):
    """Linear f-curves for a whole property at once (frames n, vals n x k)."""
    ad = o.animation_data or o.animation_data_create()
    if not ad.action: act = bpy.data.actions.new(o.name); slot = act.slots.new(id_type='OBJECT', name=o.name); ad.action = act; ad.action_slot = slot
    cb = anim_utils.action_ensure_channelbag_for_slot(ad.action, ad.action_slot); vals = np.asarray(vals, float).reshape(len(frames), -1)
    for k in range(vals.shape[1]):
        fc = cb.fcurves.new(path, index=k); fc.keyframe_points.add(len(frames)); fc.keyframe_points.foreach_set('co', np.stack([frames, vals[:, k]], 1).ravel()); fc.keyframe_points.foreach_set('interpolation', np.full(len(frames), 1, np.int32)); fc.extrapolation = 'CONSTANT'; fc.update()
def qcont(q):                                                       # neighbouring quaternions on the same hemisphere
    q = q.copy(); s = np.sign((q[1:] * q[:-1]).sum(1)); s[s == 0] = 1; q[1:] *= np.cumprod(s)[:, None]; return q
def drive(o, frames, loc=None, quat=None, scale=None):
    o.rotation_mode = 'QUATERNION'
    if loc is not None: animate(o, 'location', frames, loc)
    if quat is not None: animate(o, 'rotation_quaternion', frames, qcont(quat))
    if scale is not None: animate(o, 'scale', frames, scale)
def quats(M): return np.array([list(Matrix(m).to_quaternion()) for m in M])
def rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
def ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def slerp(a, b, t):
    q = Matrix(a).to_quaternion().slerp(Matrix(b).to_quaternion(), t); return np.array(q.to_matrix())

def pose(n, i, j): return tuple(TR[k + n][i, j] for k in ('w', 'R', 'e', 'f', 's', 'h'))                # limb L / R, frame, shutter time
def drive_camera(cam): drive(cam, F3, TR['eye'].reshape(-1, 3), TR['quat'].reshape(-1, 4))
def drive_acorn(A):
    """rest on the forest floor -> hands -> (mouth) -> pile"""
    rest = np.array(acorn_rest()); pile = npz('nest')['M'][-1][:3, :3].astype(float); n = NF * 3; seg = np.repeat(TR['seg'], 3); t = F3 / FPS; ac, r1, r2 = TR['ac'].reshape(-1, 3), TR['r1'].ravel(), TR['r2'].ravel(); loc = np.zeros((n, 3)); R = []
    for i in range(n):
        if seg[i] == 0: loc[i] = rest[:3, 3]; R.append(rest[:3, :3])
        elif seg[i] == 1: h = rz(math.radians(35) + r1[i]) @ ry(TR['tip'][i // 3, i % 3]) @ rz(r2[i]); k = float(ss(18.74, 19.30, t[i])); loc[i] = ac[i]; R.append(rest[:3, :3] if k <= 0 else h if k >= 1 else slerp(rest[:3, :3], h, k)); loc[i] += (0, 0, -30) if t[i] > 22.6 else (0, 0, 0)
        else: loc[i] = ac[i] if t[i] > 27.24 else ac[i] - [0, 0, 30]; k = 1 - float(ss(27.55, 28.02, t[i])); R.append(rz(.42 * k + .05 * k * math.sin(9 * t[i])) @ rx(.34 * k) @ pile)
    q = quats(R)
    for o in A: drive(o, F3, loc, q); o.cycles.use_motion_blur = True

def gust(tau, seed, f=.5):
    g = np.random.default_rng(seed); a = g.uniform(0, 6.28, 6); return .55 * np.sin(2 * np.pi * f * tau + a[0]) + .30 * np.sin(2 * np.pi * f * 2.3 * tau + a[1]) + .22 * np.sin(2 * np.pi * f * 4.1 * tau + a[2]) + .5 * np.sin(2 * np.pi * .11 * tau + a[3])
def wind(objs, amp, f=.5, seed=100):
    """Sway about each object's own origin; wood and leaves of one plant share the motion."""
    fr = np.arange(-1, NF + 1); tau = np.interp(fr, np.arange(NF), TAU[:, 1]); seen = {}
    for o in objs:
        M = np.array(o.matrix_world); key = tuple(np.round(M[:3, 3], 4)); j = seen.setdefault(key, len(seen)); s = np.linalg.norm(M[:3, 0]); R0 = M[:3, :3] / s; a, b = amp * gust(tau, seed + 2 * j, f), amp * gust(tau, seed + 2 * j + 1, f * .9); q0 = Matrix(R0).to_quaternion(); w, x, y, z = q0
        h = np.stack([np.ones_like(a), a / 2, b / 2, 0 * a], 1); h /= np.linalg.norm(h, axis=1, keepdims=True); q = np.stack([h[:, 0] * w - h[:, 1] * x - h[:, 2] * y, h[:, 0] * x + h[:, 1] * w + h[:, 2] * z, h[:, 0] * y + h[:, 2] * w - h[:, 1] * z, h[:, 0] * z + h[:, 1] * y - h[:, 2] * x], 1)
        o.rotation_mode = 'QUATERNION'; o.scale = (s,) * 3; o.location = M[:3, 3]; animate(o, 'rotation_quaternion', fr, qcont(q)); o.cycles.use_motion_blur = False

class Leaves:
    """Loose leaves in the air: one mesh, moved every frame with velocities. Passages (tau, point) are chosen in front of the eye."""
    def __init__(s, n=74, seed=77):
        g = np.random.default_rng(seed); d = npz('litter'); V, F, U_, C, own, rot = [], [], [], [], [], []; base = 0; t = np.sort(np.concatenate([g.uniform(3.3, 9.5, 18), g.uniform(9.3, 12.6, 26), g.uniform(14.2, 24., 30)])); s.n = len(t); i = np.clip((t * FPS).astype(int), 0, NF - 1); f = -TR['R'][i, 1, :, 2]; e = TR['eye'][i, 1]; r = g.uniform(.45, 3.2, s.n); side = np.cross(f, [0, 0, 1.]); side /= np.linalg.norm(side, axis=1, keepdims=True); s.p = e + f * r[:, None] + side * (g.normal(0, .42, s.n) * r)[:, None] + np.array([0, 0, 1.]) * (g.normal(.12, .28, s.n) * r)[:, None]; s.t = TAU[i, 1]
        s.v = np.stack([g.normal(-.12, .16, s.n), g.normal(-.08, .16, s.n), -g.uniform(.55, 1.05, s.n)], 1); s.ph = g.uniform(0, 6.28, (s.n, 3)); s.w = g.uniform(2.2, 5.2, s.n); s.sp = g.normal(0, 3.2, s.n); s.am = g.uniform(.05, .13, s.n); s.E = g.uniform(0, 6.28, s.n)
        for j in range(s.n):
            k = f'L{g.integers(5, 27):02d}'; v, fa, uv, c = (d[f'{k}_{q}'] for q in ('v', 'f', 'uv', 'c')); sc = g.uniform(.055, .10); v = v * sc; v = v - v.mean(0); V.append(v); F.append(fa + base); U_.append(uv); C.append(c); own.append(np.full(len(v), j)); base += len(v)
        s.V = np.concatenate(V); s.own = np.concatenate(own); s.o = obj(mesh('airleaves', s.V, np.concatenate(F), np.concatenate(U_), dict(c=np.concatenate(C)), MT.leaf()), 'airleaves')
    def at(s, tau):
        d = tau - s.t; th = s.w * d; P = s.p + s.v * d[:, None]; P[:, 0] += s.am * np.sin(th + s.ph[:, 0]) * np.cos(s.E); P[:, 1] += s.am * np.sin(th + s.ph[:, 0]) * np.sin(s.E); P[:, 2] += .35 * s.am * np.cos(2 * (th + s.ph[:, 0])); far = (np.abs(d) > 4) | (P[:, 2] < ground_z(P[:, 0], P[:, 1]) + .03); P[far, 2] = -40
        a, b, c = .85 * np.sin(th + s.ph[:, 0] + .6), .5 * np.sin(1.3 * th + s.ph[:, 1]), s.E + s.sp * d; R = np.stack([rz(c[j]) @ rx(a[j]) @ ry(b[j]) for j in range(s.n)]); return np.einsum('nij,nj->ni', R[s.own], s.V) + P[s.own]
    def set(s, i): A = s.at(TAU[i, 1]); B = s.at(TAU[i, 2]); upd_mesh(s.o, A, (B - A) / (.25 / FPS))

class Film:
    def __init__(s, spp=16, dress=True, hawk=True):
        for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)          # Blender's start-up cube, lamp and camera
        s.sc = sc = device(spp); sc.render.fps = FPS; sc.frame_start = 0; sc.frame_end = NF - 1; light(sun=9.5, sky=.21, col=(1.0, .83, .62)); s.cam = camera(); s.root = home(); neighbour(); dress_moss(); forest(); floor_far(); carpet(keep=outside); s.A, s.L = build(); s.tw, s.near = twigs_near()
        s.crumb = bpy.data.objects['specks'].data; s.crumb_z = s.crumb.vertices[752].co.z
        for o in bpy.data.objects: o.cycles.use_motion_blur = False
        s.fast = os.environ.get('SQUIRREL_FAST', '1') != '0'
        sc.cycles_curves.shape = 'RIBBONS'; sc.cycles_curves.subdivisions = 1 if s.fast else 2; s.P = {1: Limb(1), -1: Limb(-1)}; drive_camera(s.cam);
        for p in s.P.values(): p.sweep(F3, [[pose(p.n, i, j) for j in range(3)] for i in range(NF)], drive, quats)
        drive_acorn(s.A); wind(s.tw, math.radians(1.5), .55); s.fall = Leaves()
        import extras as X; X.nest(); X.hollow_light(); s.tail = X.tail(); s.body = X.body(); s.hawk = X.hawk() if hawk else []; s.belly = X.belly()
        s.trees = [o for o in bpy.data.objects if o.name.startswith('tr_') and math.hypot(o.matrix_world[0][3] - 4, o.matrix_world[1][3] - .8) < 15]; wind(s.trees, math.radians(.16), .28, 900); s.bend()
        for o in (s.fall.o, *[q for p in s.P.values() for q in p.parts]): o.cycles.use_motion_blur = True; o.cycles.use_deform_motion = not o.name.startswith('fur')
        s.cam.cycles.use_motion_blur = True; import air; air.haze(); air.sun_disc()
        r = sc.render; r.use_motion_blur = True; r.motion_blur_shutter = .42; r.motion_blur_position = 'CENTER'
        s._floor_micro = [bpy.data.objects[nm] for nm in ('crumbs', 'scraps', 'specks', 'gmoss', 'sorrel', 'rootlets', 'hfern', 'sticks', 'grass', 'litter') if nm in bpy.data.objects]
        s._paw_visible = {1: True, -1: True}
    def bend(s):
        """The landing limb gives way under the squirrel: rotation about its root in the neighbour oak."""
        root = land_axis(np.array([3.3]))[0]; o = bpy.data.objects['land_m']; h = root[0] - 7.05; a = -(TR['sag'].ravel()) / h; ob = [o, bpy.data.objects['moss_land']] + [q for q in s.tw if q.name.startswith('la')]
        for q in ob:
            if q.animation_data: q.animation_data_clear()
            M = q.matrix_world.copy(); L, Q = [], []
            for x in a: T_ = Matrix.Translation(root) @ Matrix.Rotation(-x, 4, 'Y') @ Matrix.Translation(-Vector(root)) @ M; L.append(tuple(T_.translation)); Q.append(tuple(T_.to_quaternion()))
            q.scale = M.to_scale(); drive(q, F3, np.array(L), np.array(Q)); q.cycles.use_motion_blur = True
    def _limb_needed(s, p, i):
        """Conservative frustum + ground-shadow check for 180-deg equisolid fisheye camera."""
        if not s.fast: return True
        e = TR['eye'][i, 1]; R = TR['R'][i, 1]; n = p.n
        pts = np.stack([TR['w' + n][i, 1], TR['e' + n][i, 1], TR['h' + n][i, 1]], 0)
        cam_z = ((pts - e) @ R)[:, 2]
        if cam_z.min() < .12:
            return True
        t = i / FPS
        if (12.75 <= t <= 26.6) and np.linalg.norm(pts[0] - e) < .28:
            return True
        return False
    def set(s, i):
        """Bring everything to frame i."""
        t = i / FPS
        k = 66 <= i < 384 or 712 <= i < 827          # branches in their finer wood while the eye passes among them; it changes in a blink, a cut or out of view
        for o, a, b in s.near:
            if o.data != (b if k else a): o.data = b if k else a
        z = s.crumb_z - (9 if 555 <= i <= 565 else 0)  # one crumb lies on a leaf tip just where the left hand comes down: it is brushed away
        if abs(s.crumb.vertices[752].co.z - z) > 1: s.crumb.vertices[752].co.z = z; s.crumb.update()
        sc = s.sc; sc.frame_set(i); d = s.cam.data.dof; d.focus_distance = float(TR['foc'][i, 1]); d.aperture_fstop = float(TR['fst'][i, 1]); s.fall.set(i); s.belly.at(i)
        if s.fast:
            in_hollow = (t < 3.25 or t > 26.95)
            c = sc.cycles
            c.max_bounces = 5 if in_hollow else 4
            c.diffuse_bounces = 3 if in_hollow else 2
            c.glossy_bounces = 2 if in_hollow else 1
            s.tail.hide_render = (2.35 < t < 28.65)
            hide_body = not ((12.75 < t < 16.80) or (23.40 < t < 26.60))
            for bo in s.body: bo.hide_render = hide_body
            hide_hawk = not (20.90 < t < 23.50)
            for ho in s.hawk: ho.hide_render = hide_hawk
            deep_hollow = (t < 2.80 or t > 27.30)
            for fo in s._floor_micro: fo.hide_render = deep_hollow
        for side, p in s.P.items():
            need = s._limb_needed(p, i)
            if need != s._paw_visible[side]:
                p.show(need); s._paw_visible[side] = need
            if need:
                p.set(pose(p.n, i, 1), pose(p.n, i, 2), .25 / FPS)
        sc.cycles.seed = i * 7 + 1
    def still(s, i, path, spp=None, ex=.35):
        """Preview through Blender's own view transform."""
        sc = s.sc; s.set(i); sc.cycles.samples = spp or sc.cycles.samples; sc.cycles.film_exposure = 2 ** float(TR['ev'][i, 1]); v = sc.view_settings; v.view_transform = 'AgX'; v.look = 'AgX - Medium High Contrast'; v.exposure = ex; r = sc.render; r.image_settings.file_format = 'PNG'; r.filepath = path; bpy.ops.render.render(write_still=True)
