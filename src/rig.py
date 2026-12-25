"""Blender objects for the squirrel's forelimbs, updated in place every frame with velocities for motion blur."""
from bl import *
import mats as MT
from pawpose import Paw
def fur_mat(name='fur', dark=1.0):
    """Agouti red-squirrel coat: slate base, russet band, dark or pale tip; cream underside."""
    m, t = material(name)
    if not t: return m
    hx, hz, hue = t.attr('hx'), t.attr('hz'), t.attr('hue'); ic = t.n('ShaderNodeHairInfo').outputs['Intercept']; h = t.m('MINIMUM', hue, 1.); black = t.m('GREATER_THAN', hue, 1.2)
    arm = t.ramp(h, [(0, (.026, .0085, .0035)), (.45, (.070, .0205, .0060)), (.8, (.118, .040, .0115)), (1, (.165, .072, .026))]); hand = t.ramp(h, [(0, (.017, .0070, .0036)), (.5, (.042, .0145, .0055)), (1, (.105, .042, .0150))]); fin = t.ramp(h, [(0, (.013, .0065, .0042)), (.5, (.030, .0125, .0065)), (1, (.070, .032, .0150))]); cream = t.mix(h, (.20, .145, .092, 1), (.40, .31, .215, 1))
    c = t.mix(t.rng(hx, -.020, .002, smooth=True), arm, hand); c = t.mix(t.rng(hx, .010, .016, smooth=True), c, fin); c = t.mix(t.m('MULTIPLY', t.rng(hz, -.22, -.70), t.rng(hx, .000, -.006)), c, cream)
    c = t.mix(t.rng(ic, .05, .50), t.hsv(c, .5, .38, .42), c); c = t.mix(t.m('MULTIPLY', t.rng(ic, .70, .92), t.m('GREATER_THAN', t.n('ShaderNodeMath', {0: hue, 1: 7.31}, operation='MULTIPLY').outputs[0], 3.2)), c, t.hsv(c, .512, .80, 1.7)); c = t.mix(t.m('MULTIPLY', black, t.rng(ic, .15, .5)), c, (.0095, .0060, .0045, 1)); c = t.hsv(c, .513, 1.08, 1.3 * dark)
    p = t.n('ShaderNodeBsdfHairPrincipled', model='CHIANG', parametrization='COLOR'); t.put(p.inputs['Color'], c); p.inputs['Roughness'].default_value = .34; p.inputs['Radial Roughness'].default_value = .48; p.inputs['IOR'].default_value = 1.36; p.inputs['Coat'].default_value = .0; p.inputs['Random Roughness'].default_value = .3
    t.n('ShaderNodeOutputMaterial', {0: p}); return m
def skin_mat():
    m, t = material('pawskin')
    if not t: return m
    ob = t.n('ShaderNodeTexCoord').outputs['Object']; g = t.n('ShaderNodeAttribute', attribute_name='rest').outputs['Vector']; n = t.noise(g, 1400, 4, .6); v = t.n('ShaderNodeTexVoronoi', {'Vector': g, 'Scale': 1500.}, feature='DISTANCE_TO_EDGE').outputs[0]; x = t.n('ShaderNodeSeparateXYZ', {0: g}).outputs[0]; z = t.n('ShaderNodeSeparateXYZ', {0: g}).outputs[2]
    c = t.mix(n, (.034, .022, .019, 1), (.088, .056, .046, 1)); c = t.mix(t.rng(z, -.0005, -.0025), c, (.125, .076, .064, 1)); c = t.hsv(c, .5, 1, t.rng(v, 0, .12, .55, 1.0)); b = t.bump(t.rng(v, 0, .15), .00012, .7); b = t.bump(n, .00010, .6, b)
    p = t.n('ShaderNodeBsdfPrincipled', {'Base Color': c, 'Roughness': .46, 'Specular IOR Level': .45, 'Normal': b, 'Subsurface Weight': .12, 'Subsurface Scale': .0012}); p.inputs['Subsurface Radius'].default_value = (1, .35, .2); t.n('ShaderNodeOutputMaterial', {0: p}); return m
def claw_mat():
    m, t = material('claw')
    if not t: return m
    c = t.attr('c'); col = t.ramp(c, [(0, (.030, .018, .013)), (.45, (.050, .030, .020)), (.85, (.17, .115, .075)), (1, (.32, .24, .17))]); p = t.n('ShaderNodeBsdfPrincipled', {'Base Color': col, 'Roughness': .24, 'Specular IOR Level': .55, 'Transmission Weight': 0}); t.n('ShaderNodeOutputMaterial', {0: p}); return m

def curves_obj(name, n, k, rad, attrs, mat):
    cu = bpy.data.hair_curves.new(name); cu.add_curves([k] * n); a = cu.attributes.get('radius') or cu.attributes.new('radius', 'FLOAT', 'POINT'); a.data.foreach_set('value', np.asarray(rad, np.float32).ravel())
    for q, v in attrs.items(): b = cu.attributes.new(q, 'FLOAT', 'CURVE'); b.data.foreach_set('value', np.asarray(v, np.float32))
    cu.materials.append(mat); o = bpy.data.objects.new(name, cu); bpy.context.scene.collection.objects.link(o); return o
def upd_curves(o, P):
    cu = o.data; cu.attributes['position'].data.foreach_set('vector', np.asarray(P, np.float32).ravel()); cu.update_tag(); o.update_tag()
def upd_mesh(o, V, vel=None):
    me = o.data; me.vertices.foreach_set('co', np.asarray(V, np.float32).ravel())
    if vel is not None: a = me.attributes.get('velocity') or me.attributes.new('velocity', 'FLOAT_VECTOR', 'POINT'); a.data.foreach_set('vector', np.asarray(vel, np.float32).ravel())
    me.update()

class Limb:
    """Skin and claws carry vertex velocities. Per-hair deformation blur is ruinously slow (every hair becomes a sheet), so the coat is cut at wrist and elbow
    and each piece is blurred rigidly with its bone: posed exactly at mid-shutter, swept by the object transform."""
    PARTS = (('hand', 1), ('fore', 0), ('upper', 17))
    def __init__(s, side):
        s.p = p = Paw(GEO + 'paw.npz', side); s.n = n = 'L' if side > 0 else 'R'; k = p.loc.shape[1]; s.skin = obj(mesh('paw' + n, p.V, p.F, None, dict(rest=p.V), skin_mat())); s.claw = obj(mesh('claw' + n, p.CV, p.CF, None, dict(c=p.CC), claw_mat()))
        rad_scale = math.sqrt(98000.0 / max(len(p.hx), 1))
        taper = np.array([1.0, .95, .62, .10]); r = np.where(p.hx > .010, .000030, np.where(p.hx > -.004, .000036, .000043)) * np.where(p.hue > 1.2, 1.35, 1) * rad_scale; s.ix = [np.nonzero(m)[0] for m in (p.hx > -.002, (p.hx <= -.002) & (p.hx > -.050), p.hx <= -.050)]
        s.fur = [curves_obj(f'fur_{q}{n}', len(i), k, r[i, None] * taper[None], dict(hx=p.hx[i], hz=p.hz[i], hue=p.hue[i]), fur_mat()) for (q, _), i in zip(s.PARTS, s.ix)]; s.parts = [s.skin, s.claw, *s.fur]
    def sweep(s, frames, poses, drive, quats):
        """poses[frame][-1, 0, +1]: pose tuples over the shutter -> transforms relative to mid-shutter, as f-curves."""
        L = [[] for _ in s.fur]; Q = [[] for _ in s.fur]
        for f in poses:
            B = []
            for q in f: s.p.bones(np.asarray(q[0], float), q[1], np.asarray(q[2], float), *q[3:]); B.append((s.p.rot, s.p.mid))
            for j, (_, b) in enumerate(s.PARTS):
                for Ro, c in B: L[j].append(c[b]); Q[j].append(Ro[b] @ B[1][0][b].T)                    # each piece turns about its own centre: Cycles blends place and turn separately, a far pivot would swing it out of its path
        for o, l, q in zip(s.fur, L, Q): drive(o, frames, np.array(l), quats(q))
    def set(s, a, b=None, h=None):
        """a, b = pose tuples at t and t+h: b gives velocities."""
        A = s.p.pose(*a); M = s.p.mid; vel = [None] * 2
        if b is not None: B = s.p.pose(*b); vel = [(y - x) / h for x, y in zip(A[:2], B)]
        upd_mesh(s.skin, A[0], vel[0]); upd_mesh(s.claw, A[1], vel[1])
        for o, i, (_, b) in zip(s.fur, s.ix, s.PARTS): upd_curves(o, A[2][i] - M[b])
    def show(s, on):
        for o in s.parts: o.hide_render = not on
