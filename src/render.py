"""blender -b -P render.py -- OUTDIR FIRST LAST STEP SPP [WORKER]
Renders frames to half-float EXR (beauty and mist = distance / 250 m). Finished frames are skipped, so jobs resume cleanly.
WORKER (optional, or SQUIRREL_WORKER=k/n) shards frames deterministically across N GPUs/workers.
On NVIDIA OptiX/CUDA/HIP, renders all assigned frames in ONE persistent Blender session (zero 50-frame restart penalty).
On Apple Metal, keeps LOT=50 + black-hole guard by default."""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene import *

QUALITY = os.environ.get('SQUIRREL_QUALITY', 'fast').lower()

def plan(i):
    """Temporal-aware per-frame SPP budget. post.py averages up to 6 neighbours, multiplying effective SPP on slow/static passages."""
    t = i / FPS
    if QUALITY == 'ultra':
        if t < 3.2 or t > 27.0: return 56
        if 18.6 < t < 21.45: return 52
        if 21.45 <= t < 23.45: return 30
        if 5.8 < t < 6.5 or 7.9 < t < 12.8 or 17.0 < t <= 18.6: return 42
        return 26
    if QUALITY == 'balanced':
        if t < 3.2 or t > 27.0: return 40
        if 18.6 < t < 21.45: return 36
        if 21.45 <= t < 23.45: return 22
        if 5.8 < t < 6.5 or 7.9 < t < 12.8 or 17.0 < t <= 18.6: return 30
        return 20
    # default: 'fast' (designed for adaptive sampling + GPU OIDN + 6-frame temporal accumulation)
    if t < 3.2 or t > 27.0: return 24
    if 18.6 < t < 21.45: return 22
    if 21.45 <= t < 23.45: return 14
    if 5.8 < t < 6.5 or 7.9 < t < 12.8 or 17.0 < t <= 18.6: return 18
    return 12

def passes(sc):
    vl = sc.view_layers[0]; vl.use_pass_z = False; vl.use_pass_mist = True; m = sc.world.mist_settings; m.start, m.depth, m.falloff = 0., 250., 'LINEAR'
    f = sc.render.image_settings
    if hasattr(f, 'media_type'): f.media_type = 'MULTI_LAYER_IMAGE'
    exr_codec = os.environ.get('SQUIRREL_EXR_CODEC', 'RLE' if os.environ.get('SQUIRREL_FAST', '1') != '0' else 'DWAA')
    f.file_format = 'OPEN_EXR_MULTILAYER'; f.color_depth = '16'; f.exr_codec = exr_codec; f.color_mode = 'RGB'

def render_sunmap_inplace(F):
    """Renders build/sunmap.exr inside the already-loaded Film scene (saves an entire Blender boot)."""
    smap_path = ROOT + '/build/sunmap.exr'
    axes_path = ROOT + '/build/sunmap_axes.npz'
    if os.path.exists(smap_path) and os.path.exists(axes_path):
        return
    t_sm = time.time()
    C0, SPAN, RES, FAR = (.29, 0., 6.56), .24, 1500, 60.
    sc = F.sc; prev_cam = sc.camera; r = sc.render
    prev_res = (r.resolution_x, r.resolution_y, r.resolution_percentage)
    prev_mb, prev_den, prev_spp = r.use_motion_blur, sc.cycles.use_denoising, sc.cycles.samples
    prev_hawk = [o.hide_render for o in F.hawk]
    for o in F.hawk: o.hide_render = True
    F.set(72)
    s = np.array(sun_vec())
    cd = bpy.data.cameras.new('sunview'); cd.type = 'ORTHO'; cd.ortho_scale = SPAN; cd.clip_start = .01; cd.clip_end = 200
    o = obj(cd, 'sunview'); q = Vector(s).to_track_quat('Z', 'Y')
    o.rotation_mode = 'QUATERNION'; o.rotation_quaternion = q; o.location = Vector(C0) + Vector(s) * FAR
    sc.camera = o; r.resolution_x = r.resolution_y = RES; r.resolution_percentage = 100
    r.use_motion_blur = False; sc.cycles.use_denoising = False; sc.cycles.samples = 16
    tmp_sm = smap_path + '.part.exr'
    r.filepath = tmp_sm; bpy.ops.render.render(write_still=True); os.replace(tmp_sm, smap_path)
    M = np.array(q.to_matrix())
    tmp_ax = axes_path + '.part.npz'
    np.savez(tmp_ax, c0=np.array(C0), x=M[:, 0], y=M[:, 1], s=s, span=SPAN, res=RES, far=FAR)
    os.replace(tmp_ax, axes_path)
    sc.camera = prev_cam; bpy.data.objects.remove(o, do_unlink=True); bpy.data.cameras.remove(cd)
    r.resolution_x, r.resolution_y, r.resolution_percentage = prev_res
    r.use_motion_blur, sc.cycles.use_denoising, sc.cycles.samples = prev_mb, prev_den, prev_spp
    for o, h in zip(F.hawk, prev_hawk): o.hide_render = h
    print(f'@@ sunmap inplace {time.time() - t_sm:.2f}s', flush=True)

def shot(F, i, path, spp):
    sc = F.sc; F.set(i); sc.cycles.samples = spp; sc.cycles.film_exposure = 2 ** float(TR['ev'][i, 1]); tmp = path + '.part.exr'; sc.render.filepath = tmp; bpy.ops.render.render(write_still=True); os.replace(tmp, path)

def hole(path):
    """Share of exactly black pixels (Apple Metal GPU memory-loss guard)."""
    import OpenImageIO as oiio
    f = oiio.ImageInput.open(path); n = f.spec().channelnames; a = f.read_image(0, 0, 0, len(n), 'float'); f.close(); return float((a[..., [j for j, c in enumerate(n) if c[-2:] in ('.R', '.G', '.B')]].max(-1) <= 0).mean())

if __name__ == '__main__':
    t_boot = time.time()
    a = sys.argv[sys.argv.index('--') + 1:]
    out = a[0]; spp = int(a[4]); os.makedirs(out, exist_ok=True)
    worker_spec = a[5] if len(a) > 5 else os.environ.get('SQUIRREL_WORKER', '0/1')
    w_idx, w_cnt = (int(x) for x in worker_spec.split('/')) if '/' in worker_spec else (0, 1)

    F = Film(max(spp, 16)); passes(F.sc); F.sc.render.use_file_extension = False
    boot_sec = time.time() - t_boot
    print(f'@@ scene boot {boot_sec:.2f}s  worker={w_idx}/{w_cnt}  quality={QUALITY}', flush=True)

    if w_idx == 0 and os.environ.get('SQUIRREL_INPLACE_SUNMAP', '1') != '0':
        render_sunmap_inplace(F)

    backend = F.sc.get('_squirrel_backend', 'CPU')
    lot_env = os.environ.get('SQUIRREL_LOT', '')
    LOT = int(lot_env) if lot_env else (50 if backend == 'METAL' else 0)
    check_holes = (backend == 'METAL') or (os.environ.get('SQUIRREL_CHECK_HOLES', '0') == '1')

    lo, hi, st = map(int, a[1:4]) if ',' not in a[1] else (0, 0, 1)
    seq = [int(v) for v in a[1].split(',')] if ',' in a[1] else [i for q in ((0,), (2,), (1, 3)) for i in range(lo, hi + 1) if (i - lo) % 4 in q] if st == 0 else list(range(lo, hi + 1, st))
    todo = [i for i in seq if not os.path.exists(f'{out}/f{i:04d}.exr') and TR['lid'][i, 1] < .999]
    if w_cnt > 1:
        todo = [i for k, i in enumerate(todo) if k % w_cnt == w_idx]
    batch = todo[:LOT] if LOT > 0 else todo

    t0 = time.time(); n = 0; frame_times = []
    for i in batch:
        t1 = time.time()
        shot(F, i, f'{out}/f{i:04d}.exr', spp or plan(i))
        dt = time.time() - t1; frame_times.append(dt); n += 1
        avg = (time.time() - t0) / n
        if n <= 5 or n % 10 == 0 or n == len(batch):
            print(f'@@ w{w_idx} f{i:04d} {dt:.2f}s  avg={avg:.2f}s  {n}/{len(todo)}  eta {avg * (len(todo) - n) / 60:.1f} min', flush=True)
        if check_holes and hole(f'{out}/f{i:04d}.exr') > 2e-5:
            for j in batch[:n]: os.remove(f'{out}/f{j:04d}.exr')
            print(f'@@ black hole in frame {i}: the {n} frames of this run are thrown away', flush=True); sys.exit(3)

    stats = dict(worker=f'{w_idx}/{w_cnt}', backend=backend, quality=QUALITY, boot_sec=round(boot_sec, 2),
                 rendered=n, render_sec=round(time.time() - t0, 2),
                 avg_sec=round(sum(frame_times) / max(len(frame_times), 1), 3))
    try:
        with open(os.path.join(os.path.dirname(out.rstrip('/\\')), f'render_stats_w{w_idx}.json'), 'w') as fp:
            json.dump(stats, fp, indent=2)
    except Exception:
        pass
    sys.exit(3 if (LOT > 0 and len(todo) > LOT) else 0)
