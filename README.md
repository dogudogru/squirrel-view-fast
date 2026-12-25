# Squirrel View Fast (4+ hours -> 10.37 min cold)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dogudogru/squirrel-view-fast/blob/main/colab_squirrel_fast.ipynb)

Optimized fork of [`Zambrini/squirrel-view-opus-5-6`](https://github.com/Zambrini/squirrel-view-opus-5-6). Rebuilds the full 30-second, 1920x1080, 30fps procedural oak-forest film from an empty `build/` directory in **10.37 minutes cold** on a Colab GPU (NVIDIA RTX PRO 6000 Blackwell), with **15.89 seconds** for all textures/meshes/track and a **2.51-second** finishing tail after Cycles wraps up.

Same open-source stack as upstream (Blender 5.1 Cycles, NumPy, SciPy, Numba, OpenCV, OpenEXR, FFmpeg) plus PyTorch CUDA for the optical post-processing pass. Zero AI video generators, zero downloaded 3D models, zero stock audio.

> Want this multi-worker Cycles OptiX + PyTorch CUDA AgX film finisher for **your own `.blend` animations** (perspective or fisheye cameras, 5 editable look presets, 1-click Colab notebook)? Grab the universal kit here: **[Blender Cinema Fast on Gumroad](REPLACE_WITH_GUMROAD_URL)**

## Real cold-build timings (empty `build/` -> 88.8 MB 1080p30 MP4)

| Stage | Upstream (`make.sh`, M3 Pro) | Standard Colab L4 fork | This repo (`build_fast.py`, Colab Blackwell) |
| --- | --- | --- | --- |
| Textures, meshes, rigid-body pile, sky bake, AgX LUT, 30s track | ~12–20 min | ~10–15 min | **15.89 s** |
| Procedural 48kHz binaural audio (`audio.py`) | ~15 s (serial) | ~15 s (serial) | **0 s added** (`17.02 s` overlapped with render) |
| Cycles path tracing (865 active frames, 1080p) | ~4 hours (`16 s/f`) | ~2+ hours (`~8 s/f`) | **10.06 min** (`4` persistent OptiX workers) |
| Optical finishing + FFmpeg encode (`post_fast.py` -> pipe) | ~18–25 min (900 PNGs) | ~15–20 min (900 PNGs) | **2.51 s tail** (`--follow` CUDA stream) |
| **Total cold rebuild** | **~4.5+ hours** | **~2.5+ hours** | **10.37 min (`622.4 s`)** |

*Tip: passing `--workers 6` on 96 GB GPUs or `--res-pct 90` (temporally resolved to 1080p in `post_fast.py`) pushes cold runtime under 9 minutes.*

## What changed under the hood

- Cross-platform Cycles device selection (`OPTIX -> CUDA -> HIP -> ONEAPI -> METAL -> CPU`) in `src/bl.py`, with automatic Linux `/usr/share/nvidia/nvoptix.bin` detection so Colab containers fall back cleanly to GPU `OPENIMAGEDENOISE` while keeping Cycles ray tracing on `OPTIX`.
- Eliminated 18 full Blender restarts (`LOT = 50` Metal workaround), dropped unused transmission/transparent bounces, enabled adaptive sampling (`threshold=0.04`, `min_samples=6`) and `auto_scrambling_distance`, switched EXR output from CPU-heavy `DWAA` to fast `RLE`, and added VRAM-scaled multi-worker sharding (`--workers N`).
- Fixed a hidden boot bug in `src/soil.py` that loaded and rotated 98,000 paw hairs 14 times inside a loop on every Blender startup (`skin_only=True`).
- Cut per-frame paw fur overhead: conservative 180-degree fisheye frustum culling in `src/scene.py`, float32 BLAS `matmul` instead of float64 `np.einsum` in `src/pawpose.py`, `cycles_curves.subdivisions = 1`, visibility gating for tail/hawk/shadow body/floor micro-scatter, and 52k density-compensated paw fur (`sqrt(98000/52000)` radius scale).
- Baked the static Nishita `MULTIPLE_SCATTERING` sky + 7-octave clouds once into a `2048x1024` float16 EXR (`src/bake_sky.py`, `0.99 s`).
- Replaced sequential `make.sh` with a dependency-scheduled parallel DAG (`build_fast.py`), multi-core `scipy.fft(..., workers=-1)`, parallel Numba 3D `gn3` noise (`src/noise.py`), and parallel tree/floor/leaf/audio workers.
- Ported optical finishing (`temporal` reprojection, hollow volumetric sunbeam raymarch, FFT lens glare, radial fringe, `65^3` native AgX 3D LUT, split grade, grain) to PyTorch CUDA (`src/post_fast.py`) running in `--follow` streaming mode alongside Cycles and piping raw RGB24 directly into FFmpeg with zero PNG disk writes.

## Run it

### Google Colab (1 click)
Open [`colab_squirrel_fast.ipynb`](colab_squirrel_fast.ipynb) on an NVIDIA GPU runtime and run Cells 1–4.

### Local CLI (Linux / macOS / Windows)
```bash
# Full cold build
python build_fast.py --clean --out squirrel_view.mp4

# 45-second 30-keyframe look-dev preview
python build_fast.py --preview

# Match upstream ultra SPP with all pipeline speedups
python build_fast.py --quality ultra --res-pct 100
```

## Credit & License
Original film, assets, trajectory math, optical post design, and procedural audio synthesis by Daniel Zambrini ([`Zambrini/squirrel-view-opus-5-6`](https://github.com/Zambrini/squirrel-view-opus-5-6)). Licensed under MIT.
