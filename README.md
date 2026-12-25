# Squirrel View Fast (4+ hours to 10.37 min cold)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dogudogru/squirrel-view-fast/blob/main/colab_squirrel_fast.ipynb)

Faster fork of [`Zambrini/squirrel-view-opus-5-6`](https://github.com/Zambrini/squirrel-view-opus-5-6). It rebuilds the full 30-second, 1920x1080, 30fps procedural oak-forest film from an empty `build/` folder in **10.37 minutes cold** on a Colab GPU (NVIDIA RTX PRO 6000 Blackwell). Asset generation takes **15.89 seconds**, and finishing plus FFmpeg encoding adds **2.51 seconds** after Cycles wraps up.

It runs the same open-source tools as upstream (Blender 5.1 Cycles, NumPy, SciPy, Numba, OpenCV, OpenEXR, FFmpeg) plus PyTorch CUDA for the optical finishing pass. There's no generative video or downloaded 3D media anywhere in it.

> Want this multi-worker Cycles OptiX + PyTorch CUDA AgX film pipeline for **your own `.blend` animations** (perspective or fisheye cameras, 5 editable look presets, 1-click Colab notebook)? Grab **[AgX Sprint for Blender](https://greenstudio6.gumroad.com/l/agx-sprint)**.

## Cold rebuild timings (empty `build/` to 88.8 MB 1080p30 MP4)

| Stage | Upstream (`make.sh`, M3 Pro) | Standard Colab L4 fork | This fork (`build_fast.py`, Colab Blackwell) |
| --- | --- | --- | --- |
| Textures, meshes, rigid-body pile, sky bake, AgX LUT, 30s track | ~12-20 min | ~10-15 min | **15.89 s** |
| Procedural 48kHz binaural audio (`audio.py`) | ~15 s (serial) | ~15 s (serial) | **0 s added** (`17.02 s` overlapped with render) |
| Cycles path tracing (865 active frames, 1080p) | ~4 hours (`16 s/f`) | ~2+ hours (`~8 s/f`) | **10.06 min** (`4` persistent OptiX workers) |
| Optical finishing + FFmpeg encode (`post_fast.py` pipe) | ~18-25 min (900 PNGs) | ~15-20 min (900 PNGs) | **2.51 s tail** (`follow` CUDA stream) |
| **Total cold rebuild** | **~4.5+ hours** | **~2.5+ hours** | **10.37 min (`622.4 s`)** |

Honest split on that speedup: moving from an M3 Pro to a 96 GB Blackwell GPU accounts for roughly 8x to 10x on its own, and the pipeline changes below add another 5x to 6x on top. Passing 6 workers on a 96 GB card (or rendering at 90% and letting the 6-frame temporal pass resolve back to 1080p) drops cold runtime under 9 minutes.

## What actually changed

- Auto GPU selection (`src/bl.py`) picks `OPTIX -> CUDA -> HIP -> ONEAPI -> METAL -> CPU` instead of hardcoding Metal. On Linux/Colab containers that don't ship `/usr/share/nvidia/nvoptix.bin`, it falls back cleanly to GPU `OPENIMAGEDENOISE` while keeping Cycles ray tracing on `OPTIX`.
- Persistent multi-worker rendering (`src/render.py`) drops the 50-frame restart loop (`LOT = 50` was only needed for a Mac Metal memory bug, so NVIDIA doesn't waste 18 cold Blender boots), strips unused transmission and transparent bounces, turns on adaptive sampling (`threshold=0.04`, `min_samples=6`) plus `auto_scrambling_distance`, writes fast `RLE` EXRs instead of CPU-heavy `DWAA`, and splits frames across VRAM-scaled workers.
- Fixed a sneaky startup bug (`src/soil.py`): `hands()` was loading and rotating all 98,000 paw hairs 14 times inside a loop on every Blender boot just to rasterize the skin mesh. Adding `skin_only=True` killed that dead.
- Cut per-frame fur overhead (`src/scene.py`, `src/pawpose.py`, `src/geo_paw.py`, `src/rig.py`): conservative 180-degree fisheye frustum culling skips hidden limbs, float32 BLAS `matmul` replaces float64 `np.einsum` inside Blender's Python, curve subdivisions drop to `1`, off-window props (`tail`, `hawk`, `body`, floor micro-scatter) hide during hollow shots, and paw fur drops to 52k strands with radius scaled by `sqrt(98000 / 52000)` to keep the same coat coverage.
- Baked the static Nishita `MULTIPLE_SCATTERING` sky and 7-octave clouds once into a `2048x1024` float16 EXR (`src/bake_sky.py`, `0.99 s`), loaded as a single environment texture.
- Replaced sequential `make.sh` with a 4-wave parallel DAG (`build_fast.py`) using multi-core `scipy.fft` (`workers=-1`), parallel Numba 3D `gn3` noise (`src/noise.py`), and parallel tree/floor/leaf/audio workers.
- Ported optical finishing to PyTorch CUDA (`src/post_fast.py`): temporal reprojection, hollow volumetric sunbeam raymarching, FFT lens glare, radial fringe, the `65^3` native AgX 3D LUT, split grading, and grain stream alongside Cycles and pipe raw RGB24 straight into FFmpeg with zero intermediate PNGs.

## Run it

Open [`colab_squirrel_fast.ipynb`](colab_squirrel_fast.ipynb) on a Colab NVIDIA GPU runtime and run Cells 1-4.

Or run locally on Linux, macOS, or Windows:

```bash
# Full cold rebuild
python build_fast.py --clean --out squirrel_view.mp4

# 45-second 30-keyframe look-dev preview
python build_fast.py --preview

# Match upstream ultra SPP with all pipeline speedups
python build_fast.py --quality ultra --res-pct 100
```

## Credit and license
Original film, assets, camera math, optical finishing design, and procedural sound by Daniel Zambrini ([`Zambrini/squirrel-view-opus-5-6`](https://github.com/Zambrini/squirrel-view-opus-5-6)). MIT License.
