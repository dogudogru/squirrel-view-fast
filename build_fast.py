"""Parallel DAG build orchestrator for Squirrel View (<10 min end-to-end target).
Replaces sequential make.sh with a dependency-scheduled multi-core + multi-GPU + GPU-post streaming pipeline.

Usage:
  python build_fast.py --quality fast --res-pct auto --out squirrel_view.mp4
  python build_fast.py --preview              # 30-keyframe look-dev build (<60s)
  python build_fast.py --skip-render          # benchmark CPU waves 0-3 + audio only
"""
import os, sys, time, json, shutil, argparse, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, 'src')
BUILD = os.path.join(ROOT, 'build')

def detect_gpu_info():
    """Returns list of (index, name, mem_mib) for NVIDIA GPUs if nvidia-smi is available."""
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,name,memory.total', '--format=csv,noheader,nounits'],
            text=True, timeout=5
        ).strip()
        gpus = []
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 3:
                gpus.append((int(parts[0]), parts[1], int(float(parts[2]))))
        return gpus
    except Exception:
        return []

def choose_res_pct(res_arg, gpus):
    if res_arg != 'auto':
        return int(res_arg)
    if not gpus:
        return 75
    top_name = gpus[0][1].upper()
    top_mem = gpus[0][2]
    if top_mem >= 32000 or any(k in top_name for k in ('H100', 'H200', 'B100', 'B200', 'A100', 'BLACKWELL', 'RTX PRO', '4090', '5090', '5080', '4080', 'L40', 'RTX 6000', 'A6000')):
        return 100
    if len(gpus) >= 2:
        return 100
    # L4 / T4 / RTX 4050-4070: 80% native (1536x864) -> temporally super-resolved to 1080p in post_fast.py
    return 80

def run_cmd(label, cmd, env=None, cwd=SRC):
    t0 = time.time()
    e = os.environ.copy()
    if env:
        e.update({k: str(v) for k, v in env.items()})
    p = subprocess.run(cmd, cwd=cwd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    dt = time.time() - t0
    if p.returncode != 0:
        tail = '\n'.join((p.stdout or '').splitlines()[-40:])
        print(f'!!! [{label}] FAILED (code {p.returncode}) after {dt:.1f}s:\n{tail}', flush=True)
        raise RuntimeError(f'[{label}] failed with exit code {p.returncode} after {dt:.1f}s: {" ".join(cmd)}')
    print(f'[TIMING] {label:22s} {dt:6.2f}s', flush=True)
    return label, dt

def exists_all(paths):
    return all(os.path.exists(p) for p in paths)

def main():
    ap = argparse.ArgumentParser(description='Fast parallel build for Squirrel View (<10 min target)')
    ap.add_argument('--py', default=sys.executable, help='Python 3 executable with numpy/scipy/numba/cv2/OpenEXR/skimage')
    ap.add_argument('--blender', default=os.environ.get('BLENDER', 'blender'), help='Blender 5.1+ executable')
    ap.add_argument('--quality', choices=('fast', 'balanced', 'ultra'), default='fast')
    ap.add_argument('--res-pct', default='auto', help='Render resolution percentage: auto, 100, 80, 75')
    ap.add_argument('--workers', type=int, default=0, help='Parallel Blender render workers (0 = auto GPU count)')
    ap.add_argument('--out', default=os.path.join(ROOT, 'squirrel_view.mp4'))
    ap.add_argument('--preview', action='store_true', help='Fast 30-frame look-dev preview (step=30)')
    ap.add_argument('--skip-render', action='store_true', help='Run Waves 0-3 + audio only (no Cycles frame render)')
    ap.add_argument('--clean', action='store_true', help='Wipe build/ before starting')
    args = ap.parse_args()

    t_all = time.time()
    if args.clean and os.path.exists(BUILD):
        shutil.rmtree(BUILD)
    for sub in ('tex', 'geo', 'exr', 'frames'):
        os.makedirs(os.path.join(BUILD, sub), exist_ok=True)

    gpus = detect_gpu_info()
    res_pct = choose_res_pct(args.res_pct, gpus)
    if args.workers > 0:
        workers = args.workers
    elif len(gpus) >= 2:
        workers = len(gpus)
    elif len(gpus) == 1 and not args.preview:
        vram = gpus[0][2]
        # High-VRAM GPUs saturate RT cores better with concurrent Cycles workers hiding CPU/EXR gaps
        workers = 4 if vram >= 75000 else (3 if vram >= 38000 else (2 if vram >= 20000 else 1))
    else:
        workers = 1
    print(f'=== Squirrel View Fast Build ===')
    print(f'GPUs={gpus or "none/non-nvidia"}  quality={args.quality}  res_pct={res_pct}%  workers={workers}', flush=True)

    env_base = {
        'SQUIRREL_FAST': '1',
        'SQUIRREL_QUALITY': args.quality,
        'SQUIRREL_RES_PCT': str(res_pct),
        'CYCLES_METAL_GROW_PERCENT': '0',
    }
    timings = {}

    tex_dir = os.path.join(BUILD, 'tex')
    geo_dir = os.path.join(BUILD, 'geo')
    exr_dir = os.path.join(BUILD, 'exr')

    # ---------------- WAVE 0: Zero-dependency textures, trees, paw, LUT, sky HDRI ----------------
    t_w0 = time.time()
    wave0 = []
    if not exists_all([os.path.join(tex_dir, f) for f in ('bark_h.npy', 'bark_col.png', 'bark_bump.png', 'bark_micro_h.png', 'bark_micro_v.png')]):
        wave0.append(('tex_bark', [args.py, 'tex_bark.py', tex_dir]))
    if not exists_all([os.path.join(tex_dir, f) for f in ('leaf_col.png', 'leaf_vein.png', 'humus_h.npy', 'humus_col.png')]):
        wave0.append(('tex_leaf', [args.py, 'tex_leaf.py', tex_dir]))
    if not exists_all([os.path.join(geo_dir, f'{k}.npz') for k in ('oakA', 'oakB', 'oakC', 'under', 'under2', 'br0', 'br1', 'br2', 'sprays')]):
        wave0.append(('geo_trees', [args.py, 'geo_trees.py', geo_dir, 'oakA', 'oakB', 'oakC', 'under', 'under2', 'br0', 'br1', 'br2', 'sprays']))
    if not os.path.exists(os.path.join(geo_dir, 'paw.npz')):
        wave0.append(('geo_paw', [args.py, 'geo_paw.py', geo_dir]))
    if not args.skip_render:
        if not os.path.exists(os.path.join(BUILD, 'agx.npz')):
            wave0.append(('lut', [args.blender, '-b', '--factory-startup', '-P', 'lut.py', '--', os.path.join(BUILD, 'agx.npz')]))
        if not os.path.exists(os.path.join(BUILD, 'sky_env.exr')):
            wave0.append(('bake_sky', [args.blender, '-b', '--factory-startup', '-P', 'bake_sky.py', '--', os.path.join(BUILD, 'sky_env.exr')]))

    if wave0:
        with ThreadPoolExecutor(max_workers=min(2, len(wave0))) as ex:
            futs = [ex.submit(run_cmd, name, cmd, env_base) for name, cmd in wave0]
            for f in as_completed(futs):
                name, dt = f.result(); timings[name] = round(dt, 2)
    timings['wave0_wall'] = round(time.time() - t_w0, 2)

    # ---------------- WAVE 1: Texture-dependent hero & floor geometry ----------------
    t_w1 = time.time()
    wave1 = []
    if not exists_all([os.path.join(geo_dir, f'{k}.npz') for k in ('trunk', 'limb', 'land', 'cavity')]):
        wave1.append(('geo_hero', [args.py, 'geo_hero.py', tex_dir, geo_dir, 'trunk', 'limb', 'land', 'cavity']))
    if not exists_all([os.path.join(geo_dir, f'{k}.npz') for k in ('ground', 'litter', 'carpet', 'fern', 'sorrel', 'moss', 'shroom', 'acorn', 'twigs', 'crumbs')]):
        wave1.append(('geo_floor', [args.py, 'geo_floor.py', tex_dir, geo_dir, 'ground', 'litter', 'fern', 'sorrel', 'moss', 'shroom', 'acorn', 'twigs', 'crumbs']))
    if wave1:
        with ThreadPoolExecutor(max_workers=len(wave1)) as ex:
            futs = [ex.submit(run_cmd, name, cmd, env_base) for name, cmd in wave1]
            for f in as_completed(futs):
                name, dt = f.result(); timings[name] = round(dt, 2)
    timings['wave1_wall'] = round(time.time() - t_w1, 2)

    # ---------------- WAVE 2: Rigid-body nest pile -> track.npz ----------------
    t_w2 = time.time()
    if not os.path.exists(os.path.join(geo_dir, 'nest.npz')):
        if not args.skip_render:
            _, dt = run_cmd('geo_pile', [args.blender, '-b', '-P', 'geo_pile.py', '--', '17', '11'], env_base)
            timings['geo_pile'] = round(dt, 2)
            shutil.move(os.path.join(geo_dir, 'nest_17.npz'), os.path.join(geo_dir, 'nest.npz'))
    if os.path.exists(os.path.join(geo_dir, 'nest.npz')) and not os.path.exists(os.path.join(BUILD, 'track.npz')):
        _, dt = run_cmd('film', [args.py, 'film.py', BUILD], env_base)
        timings['film'] = round(dt, 2)
    timings['wave2_wall'] = round(time.time() - t_w2, 2)

    if args.skip_render:
        if os.path.exists(os.path.join(BUILD, 'track.npz')):
            _, dt = run_cmd('audio', [args.py, 'audio.py', os.path.join(BUILD, 'audio.wav')], env_base)
            timings['audio'] = round(dt, 2)
        timings['total_sec'] = round(time.time() - t_all, 2)
        with open(os.path.join(BUILD, 'benchmark_report.json'), 'w') as fp:
            json.dump(timings, fp, indent=2)
        print(f'=== CPU-only benchmark complete in {timings["total_sec"]:.2f}s ===')
        return

    # ---------------- WAVE 3+4: Audio + Multi-Worker Cycles + Streaming GPU Post/Encode ----------------
    t_w3 = time.time()
    step = 30 if args.preview else 1
    audio_path = os.path.join(BUILD, 'audio.wav')
    out_mp4 = args.out if not args.preview else os.path.join(ROOT, 'squirrel_view_preview.mp4')
    done_sent = os.path.join(BUILD, '.render_done')
    fail_sent = os.path.join(BUILD, '.render_failed')
    for sf in (done_sent, fail_sent):
        if os.path.exists(sf):
            os.remove(sf)

    def _run_render_worker(w_idx, w_cnt):
        w_env = dict(env_base)
        w_env['SQUIRREL_WORKER'] = f'{w_idx}/{w_cnt}'
        if len(gpus) >= w_cnt:
            w_env['CUDA_VISIBLE_DEVICES'] = str(gpus[w_idx][0])
        for _ in range(60):
            p = subprocess.Popen(
                [args.blender, '-b', '-P', 'render.py', '--', exr_dir, '0', '899', str(step), '0', f'{w_idx}/{w_cnt}'],
                cwd=SRC, env={**os.environ, **w_env},
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
            )
            recent = []
            for line in p.stdout:
                recent.append(line.rstrip('\n'))
                if len(recent) > 60:
                    recent.pop(0)
                if line.startswith('@@') or 'Error' in line or 'Traceback' in line or 'CUDA' in line or 'OPTIX' in line:
                    print(line, end='', flush=True)
            rc = p.wait()
            if rc == 0:
                return f'render_w{w_idx}', time.time() - t_w3
            if rc != 3:
                print(f'!!! [render_w{w_idx}] FAILED (code {rc}):\n' + '\n'.join(recent[-40:]), flush=True)
                raise RuntimeError(f'render worker {w_idx} failed with code {rc}')
        raise RuntimeError(f'render worker {w_idx} exceeded restart limit')

    def _run_post_stream():
        cmd_post = [
            args.py, '-u', 'post_fast.py', exr_dir,
            '--out-mp4', out_mp4, '--audio', audio_path,
            '--first', '0', '--last', '899', '--step', str(step),
            '--follow', '--done-sentinel', done_sent, '--fail-sentinel', fail_sent,
        ]
        p = subprocess.Popen(cmd_post, cwd=SRC, env={**os.environ, **env_base},
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        recent = []
        for line in p.stdout:
            recent.append(line.rstrip('\n'))
            if len(recent) > 60:
                recent.pop(0)
            if line.startswith('@@') or 'Error' in line or 'Traceback' in line:
                print(line, end='', flush=True)
        rc = p.wait()
        if rc != 0:
            print('!!! [post_stream] FAILED:\n' + '\n'.join(recent[-40:]), flush=True)
            raise RuntimeError(f'post_fast --follow failed with code {rc}')
        return 'post_stream_total', time.time() - t_w3

    with ThreadPoolExecutor(max_workers=workers + 2) as ex:
        render_futs = []
        audio_fut = ex.submit(run_cmd, 'audio', [args.py, 'audio.py', audio_path], env_base) if not os.path.exists(audio_path) else None
        for w_idx in range(workers):
            render_futs.append(ex.submit(_run_render_worker, w_idx, workers))
        post_fut = ex.submit(_run_post_stream)

        try:
            for f in as_completed(render_futs):
                name, dt = f.result(); timings[name] = round(dt, 2)
            if audio_fut is not None:
                name, dt = audio_fut.result(); timings[name] = round(dt, 2)
            open(done_sent, 'w').close()
        except Exception:
            open(fail_sent, 'w').close()
            raise

        t_render_end = time.time()
        timings['wave3_render_wall'] = round(t_render_end - t_w3, 2)
        name, dt = post_fut.result()
        timings[name] = round(dt, 2)
        timings['post_tail_after_render'] = round(time.time() - t_render_end, 2)

    total = round(time.time() - t_all, 2)
    timings['total_sec'] = total
    timings['total_min'] = round(total / 60.0, 2)
    timings['gpus'] = gpus
    timings['res_pct'] = res_pct
    timings['quality'] = args.quality
    with open(os.path.join(BUILD, 'benchmark_report.json'), 'w') as fp:
        json.dump(timings, fp, indent=2)
    print(f'\n=== DONE: {out_mp4} in {total:.1f}s ({total / 60:.2f} min) ===', flush=True)

if __name__ == '__main__':
    main()
