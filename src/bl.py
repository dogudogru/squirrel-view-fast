"""Thin Blender layer: npz -> mesh with seam repair, node helper, instancer, render device."""
import bpy, numpy as np, math, os
from mathutils import Matrix, Vector
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); GEO = ROOT + '/build/geo/'; TEX = ROOT + '/build/tex/'
_npz = {}
def npz(n):
    if n not in _npz: _npz[n] = dict(np.load(GEO + n + '.npz'))
    return _npz[n]

def mesh(name, v, f, uv=None, attrs=None, mat=None, seam=False, smooth=True):
    v = np.asarray(v, np.float32); f = np.asarray(f, np.int32); n = f.shape[1]; me = bpy.data.meshes.new(name)
    me.vertices.add(len(v)); me.vertices.foreach_set('co', v.ravel()); me.loops.add(f.size); me.loops.foreach_set('vertex_index', f.ravel())
    me.polygons.add(len(f)); me.polygons.foreach_set('loop_start', np.arange(0, f.size, n, dtype=np.int32))
    if uv is not None:
        q = np.asarray(uv, np.float32)[f]
        if seam:
            rg = q[..., 0].max(1) - q[..., 0].min(1); bad = rg > .5; per = np.where(rg > 1, 2., 1.); lo = (q[..., 0].max(1, keepdims=True) - q[..., 0]) > .5; q[..., 0] += (lo & bad[:, None]) * per[:, None]
        l = me.uv_layers.new(name='UVMap'); l.uv.foreach_set('vector', q.reshape(-1))
    for k, a in (attrs or {}).items():
        a = np.asarray(a, np.float32); t = 'FLOAT' if a.ndim == 1 else 'FLOAT_VECTOR'; at = me.attributes.new(k, t, 'POINT'); at.data.foreach_set('value' if a.ndim == 1 else 'vector', a.ravel())
    me.polygons.foreach_set('use_smooth', np.full(len(f), smooth, bool)); me.update()
    if mat: me.materials.append(mat)
    return me

def part(file, key='m', mat=None, seam=False, zcut=None, name=None):
    d = npz(file); v, f, uv, c = (d[f'{key}_{k}'] for k in ('v', 'f', 'uv', 'c'))
    if zcut:
        z = v[:, 2][f].mean(1); f = f[(z > zcut[0]) & (z < zcut[1])]; u = np.unique(f); r = np.zeros(len(v), np.int32); r[u] = np.arange(len(u)); f = r[f]; v, uv, c = v[u], uv[u], c[u]
    return mesh(name or f'{file}_{key}', v, f, uv, dict(c=c), mat, seam)

def obj(me, name=None, M=None, coll=None):
    o = bpy.data.objects.new(name or me.name, me); (coll or bpy.context.scene.collection).objects.link(o)
    if M is not None: o.matrix_world = M
    return o

class NT:
    def __init__(s, nt, clear=True):
        s.nt = nt
        if clear: nt.nodes.clear()
    def n(s, t, i=None, **p):
        d = s.nt.nodes.new(t)
        for k, v in p.items(): setattr(d, k, v)
        for k, v in (i or {}).items(): s.put(d.inputs[k], v)
        return d
    def put(s, sock, v):
        if isinstance(v, bpy.types.Node): v = v.outputs[0]
        if isinstance(v, bpy.types.NodeSocket): s.nt.links.new(v, sock)
        else: sock.default_value = v
    def m(s, op, a, b=0., c=0., clamp=False): return s.n('ShaderNodeMath', {0: a, 1: b, 2: c}, operation=op, use_clamp=clamp).outputs[0]
    def mix(s, f, a, b, t='MIX'):
        d = s.nt.nodes.new('ShaderNodeMix'); d.data_type = 'RGBA'; d.blend_type = t; s.put(d.inputs[0], f); s.put(d.inputs[6], a); s.put(d.inputs[7], b); return d.outputs[2]
    def ramp(s, v, stops, interp='LINEAR'):
        d = s.n('ShaderNodeValToRGB', {0: v}); e = d.color_ramp; e.interpolation = interp
        while len(e.elements) < len(stops): e.elements.new(.5)
        for q, (p, c) in zip(e.elements, stops): q.position = p; q.color = (*c, 1) if len(c) == 3 else c
        return d.outputs[0]
    def rng(s, v, a, b, c=0., d=1., smooth=False): return s.n('ShaderNodeMapRange', {0: v, 1: a, 2: b, 3: c, 4: d}, interpolation_type='SMOOTHSTEP' if smooth else 'LINEAR').outputs[0]
    def attr(s, k): return s.n('ShaderNodeAttribute', attribute_name=k).outputs['Fac']
    def img(s, f, uv, cs='sRGB', interp='Linear', ext='REPEAT'):
        im = bpy.data.images.get(f) or bpy.data.images.load(TEX + f); im.colorspace_settings.name = cs; return s.n('ShaderNodeTexImage', {0: uv}, image=im, interpolation=interp, extension=ext).outputs[0]
    def noise(s, uv, scale, detail=3., rough=.55, dist=0., dim='3D'): return s.n('ShaderNodeTexNoise', {'Vector': uv, 'Scale': scale, 'Detail': detail, 'Roughness': rough, 'Distortion': dist}, noise_dimensions=dim).outputs[0]
    def scl(s, uv, k): return s.n('ShaderNodeVectorMath', {0: uv, 1: k}, operation='MULTIPLY').outputs[0]
    def hsv(s, c, h=.5, sa=1., v=1.): return s.n('ShaderNodeHueSaturation', {'Hue': h, 'Saturation': sa, 'Value': v, 'Color': c}).outputs[0]
    def bump(s, h, dist, strength=1., normal=None):
        i = {'Height': h, 'Distance': dist, 'Strength': strength}
        if normal: i['Normal'] = normal
        return s.n('ShaderNodeBump', i).outputs[0]

def material(name):
    m = bpy.data.materials.get(name)
    if m: return m, None
    m = bpy.data.materials.new(name); m.use_nodes = True; return m, NT(m.node_tree)

_gn = None
def _inst_tree():
    """Geometry node group: instance a collection's children on points using attributes rot (euler), scl, idx."""
    global _gn
    if _gn: return _gn
    g = bpy.data.node_groups.new('scatter', 'GeometryNodeTree'); g.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); g.interface.new_socket('Set', in_out='INPUT', socket_type='NodeSocketCollection'); g.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    t = NT(g, False); gi = t.n('NodeGroupInput'); go = t.n('NodeGroupOutput')
    ci = t.n('GeometryNodeCollectionInfo', {'Collection': gi.outputs[1]}); ci.inputs['Separate Children'].default_value = True; ci.inputs['Reset Children'].default_value = True
    na = lambda k, ty: t.n('GeometryNodeInputNamedAttribute', {'Name': k}, data_type=ty).outputs[0]
    e = t.n('FunctionNodeEulerToRotation', {0: na('rot', 'FLOAT_VECTOR')}); ip = t.n('GeometryNodeInstanceOnPoints', {'Points': gi.outputs[0], 'Instance': ci.outputs[0], 'Pick Instance': True, 'Instance Index': na('idx', 'INT'), 'Rotation': e.outputs[0], 'Scale': na('scl', 'FLOAT_VECTOR')})
    t.put(go.inputs[0], ip.outputs[0]); _gn = g; return g

def scatter(name, meshes, pos, eul, scl, idx):
    """meshes must be given in index order; children of a collection are sorted by name."""
    co = bpy.data.collections.new(name + '_set')
    for i, me in enumerate(meshes): co.objects.link(bpy.data.objects.new(f'{name}_{i:03d}', me))
    pos = np.asarray(pos, np.float32); n = len(pos); scl = np.asarray(scl, np.float32); scl = np.repeat(scl[:, None], 3, 1) if scl.ndim == 1 else scl
    me = bpy.data.meshes.new(name + '_pts'); me.vertices.add(n); me.vertices.foreach_set('co', pos.ravel())
    a = me.attributes.new('rot', 'FLOAT_VECTOR', 'POINT'); a.data.foreach_set('vector', np.asarray(eul, np.float32).ravel()); a = me.attributes.new('scl', 'FLOAT_VECTOR', 'POINT'); a.data.foreach_set('vector', scl.ravel())
    a = me.attributes.new('idx', 'INT', 'POINT'); a.data.foreach_set('value', np.asarray(idx, np.int32)); me.update(); o = obj(me, name)
    m = o.modifiers.new('s', 'NODES'); m.node_group = _inst_tree(); m[[s for s in m.node_group.interface.items_tree if s.name == 'Set'][0].identifier] = co; return o

def euler_from(X, Z):
    """XYZ euler angles of the frame with x-axis X and z-axis ~Z (n x 3 arrays)."""
    X = X / np.linalg.norm(X, axis=1, keepdims=True); Y = np.cross(Z, X); Y /= np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12; Zz = np.cross(X, Y)
    return np.stack([np.arctan2(Y[:, 2], Zz[:, 2]), -np.arcsin(np.clip(X[:, 2], -1, 1)), np.arctan2(X[:, 1], X[:, 0])], 1)

def _pick_backend(prefs):
    req = os.environ.get('SQUIRREL_DEVICE', '').upper().strip()
    order = [req] if req else ['OPTIX', 'CUDA', 'HIP', 'ONEAPI', 'METAL']
    for kind in order:
        if kind == 'CPU':
            return 'CPU', []
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
        except Exception:
            continue
        gpus = [d for d in prefs.devices if d.type == kind]
        if gpus:
            for d in prefs.devices:
                d.use = (d.type == kind)
            return kind, [d.name for d in gpus]
    try:
        prefs.compute_device_type = 'NONE'
        prefs.get_devices()
    except Exception:
        pass
    return 'CPU', []

def device(spp=32, denoise=True, w=1920, h=1080):
    p = bpy.context.preferences.addons['cycles'].preferences
    backend, names = _pick_backend(p)
    sc = bpy.context.scene; r = sc.render; r.engine = 'CYCLES'; c = sc.cycles
    c.device = 'GPU' if backend != 'CPU' else 'CPU'
    c.samples = spp
    use_adapt = os.environ.get('SQUIRREL_ADAPTIVE', '1') != '0'
    c.use_adaptive_sampling = use_adapt
    if use_adapt:
        c.adaptive_threshold = float(os.environ.get('SQUIRREL_ADAPTIVE_THRESH', '0.04'))
        c.adaptive_min_samples = int(os.environ.get('SQUIRREL_MIN_SAMPLES', '6'))
    c.use_denoising = denoise
    den_req = os.environ.get('SQUIRREL_DENOISER', '').upper().strip()
    valid_den = {x.identifier for x in c.bl_rna.properties['denoiser'].enum_items}
    optix_weights_ok = (os.name == 'nt') or os.path.exists('/usr/share/nvidia/nvoptix.bin')
    if den_req and den_req in valid_den:
        c.denoiser = den_req
    elif backend == 'OPTIX' and 'OPTIX' in valid_den and optix_weights_ok:
        c.denoiser = 'OPTIX'
    else:
        c.denoiser = 'OPENIMAGEDENOISE'
    if hasattr(c, 'denoising_use_gpu'):
        c.denoising_use_gpu = (backend != 'CPU')
    c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    if hasattr(c, 'auto_scrambling_distance'):
        c.auto_scrambling_distance = True
    fast = os.environ.get('SQUIRREL_FAST', '1') != '0'
    c.max_bounces = 5 if fast else 7
    c.diffuse_bounces = 3
    c.glossy_bounces = 2
    c.transmission_bounces = 0 if fast else 5
    c.transparent_max_bounces = 0 if fast else 6
    c.volume_bounces = 0
    c.caustics_reflective = False; c.caustics_refractive = False
    c.sample_clamp_indirect = 6; c.blur_glossy = .5; c.use_light_tree = False
    res_pct = int(os.environ.get('SQUIRREL_RES_PCT', '100'))
    r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, res_pct
    r.use_persistent_data = True; r.film_transparent = False
    sc['_squirrel_backend'] = backend
    print(f'@@ device {backend} {names} denoiser={c.denoiser} adapt={use_adapt} res={res_pct}%', flush=True)
    return sc
