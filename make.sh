#!/usr/bin/env bash
# Fast parallel rebuild of Squirrel View (<10 min target on NVIDIA OptiX GPU / Colab A100-H100).
# Uses build_fast.py (parallel DAG, multi-core FFT/Numba, baked sky HDRI, Cycles OptiX + adaptive sampling + culling, GPU post + direct FFmpeg pipe).
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-python3}"
export CYCLES_METAL_GROW_PERCENT=0
exec "$PY" "$DIR/build_fast.py" --py "$PY" "$@"
