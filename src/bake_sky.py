"""blender -b --factory-startup -P bake_sky.py -- OUT.exr
Bakes the static Nishita MULTIPLE_SCATTERING sky + 7-octave procedural clouds once into a 2048x1024 half-float EXR
so Cycles evaluates a single Environment Texture lookup instead of procedural sky/noise on every sky ray across 900 frames."""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
from bl import NT, device, obj
from stage import SUN_AZ, SUN_EL

def bake_sky(out_path, w=2048, h=1024, az=SUN_AZ, el=SUN_EL, sky=.21):
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    sc = device(spp=1, denoise=False, w=w, h=h)
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.samples = 1
    sc.cycles.max_bounces = 0
    wld = bpy.data.worlds.new('sky_bake')
    sc.world = wld
    wld.use_nodes = True
    t = NT(wld.node_tree)
    s = t.n('ShaderNodeTexSky')
    s.sky_type = 'MULTIPLE_SCATTERING'
    s.sun_disc = False
    s.sun_elevation = el
    s.sun_rotation = math.pi / 2 - az
    s.altitude = 200
    s.air_density = 1.0
    s.aerosol_density = 2.2
    dv = t.n('ShaderNodeSeparateXYZ', {0: t.n('ShaderNodeTexCoord').outputs['Generated']}).outputs
    zz = t.m('MAXIMUM', dv[2], .06)
    q = t.n('ShaderNodeCombineXYZ', {0: t.m('DIVIDE', dv[0], zz), 1: t.m('MULTIPLY', t.m('DIVIDE', dv[1], zz), 2.6), 2: 3.7})
    cl = t.rng(t.noise(q, 1.15, 7, .62, .9), .47, .78, 0, .62, True)
    col_ = t.mix(cl, s, (6.6, 6.8, 7.1, 1))
    t.n('ShaderNodeOutputWorld', {0: t.n('ShaderNodeBackground', {0: col_, 1: sky})})

    cd = bpy.data.cameras.new('envcam')
    cd.type = 'PANO'
    cd.panorama_type = 'EQUIRECTANGULAR'
    cam = obj(cd, 'envcam')
    cam.rotation_euler = (math.pi / 2, 0.0, -math.pi / 2)
    sc.camera = cam

    r = sc.render
    r.resolution_x = w; r.resolution_y = h; r.resolution_percentage = 100
    r.use_motion_blur = False; r.use_file_extension = False
    img = r.image_settings
    if hasattr(img, 'media_type'): img.media_type = 'IMAGE'
    img.file_format = 'OPEN_EXR'; img.color_depth = '16'; img.exr_codec = 'DWAA'; img.color_mode = 'RGB'
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    r.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f'@@ sky baked -> {out_path} ({w}x{h})', flush=True)

if __name__ == '__main__':
    args = sys.argv[sys.argv.index('--') + 1:]
    bake_sky(args[0])
