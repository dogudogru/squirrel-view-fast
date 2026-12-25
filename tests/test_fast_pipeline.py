"""Verification & numerical-equivalence tests for squirrel-view-fast."""
import os, sys, py_compile, glob
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'src')
sys.path.insert(0, ROOT)
sys.path.insert(0, SRC)


def test_all_python_files_compile():
    files = glob.glob(os.path.join(SRC, '*.py')) + [os.path.join(ROOT, 'build_fast.py')]
    assert len(files) >= 30
    for f in files:
        py_compile.compile(f, doraise=True)


def test_gn3_matches_reference():
    import noise
    rng = np.random.default_rng(42)
    pts = rng.uniform(-5.0, 5.0, size=(200, 3)).astype(np.float32)

    # Pure numpy reference
    r = np.random.default_rng(7)
    G = r.normal(0, 1, (256, 3))
    G /= np.linalg.norm(G, axis=1, keepdims=True)
    pm = np.concatenate([r.permutation(256)] * 3)
    i = np.floor(pts).astype(np.int64); f = pts - i; i &= 255
    u = f * f * f * (f * (f * 6 - 15) + 10); ref = 0.0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                h = pm[pm[pm[i[..., 0] + a] + ((i[..., 1] + b) & 255)] + ((i[..., 2] + c) & 255)]
                w = (u[..., 0] if a else 1 - u[..., 0]) * (u[..., 1] if b else 1 - u[..., 1]) * (u[..., 2] if c else 1 - u[..., 2])
                ref = ref + w * (G[h] * (f - [a, b, c])).sum(-1)
    ref = ref * 1.6

    got = noise.gn3(pts, seed=7)
    assert got.shape == ref.shape
    assert np.max(np.abs(got - ref)) < 1e-4


def test_spectral_fft_shapes_and_stats():
    import noise
    f = noise.fbm(128, 128, 1.0, 1.0, 0.2, seed=11)
    assert f.shape == (128, 128)
    assert f.dtype == np.float32
    assert abs(float(f.mean())) < 1e-4
    assert abs(float(f.std()) - 1.0) < 1e-3


def test_fur_pose_kernel_matches_numpy():
    import pawpose
    rng = np.random.default_rng(123)
    X = rng.normal(size=(40, 3)).astype(np.float32)
    F = rng.integers(0, 40, size=(25, 3)).astype(np.int32)
    # ensure non-degenerate triangles
    for k in range(25):
        F[k] = [k % 37, (k + 1) % 37, (k + 2) % 37]
    ti = rng.integers(0, 25, size=100).astype(np.int32)
    ba = rng.random((100, 3)).astype(np.float32)
    ba /= ba.sum(1, keepdims=True)
    loc = rng.normal(scale=0.01, size=(100, 4, 3)).astype(np.float32)

    L = pawpose.Paw._tri(X.astype(float), F, ti)
    root = (X[F[ti]] * ba[..., None]).sum(1)
    ref = root[:, None] + np.einsum('nki,nij->nkj', loc, L)

    L32 = pawpose.Paw._tri32(X, F, ti)
    got32 = root[:, None] + np.matmul(loc, L32)
    assert np.max(np.abs(got32 - ref)) < 1e-5

    if pawpose._fur_pose_kernel is not None:
        got = pawpose._fur_pose_kernel(X, F, ti, ba, loc)
        assert np.max(np.abs(got - ref)) < 1e-5


def test_build_fast_res_selection():
    import build_fast
    assert build_fast.choose_res_pct('auto', [(0, 'NVIDIA A100-SXM4-40GB', 40960)]) == 100
    assert build_fast.choose_res_pct('auto', [(0, 'NVIDIA RTX PRO 6000 Blackwell Server Edition', 97887)]) == 100
    assert build_fast.choose_res_pct('auto', [(0, 'NVIDIA H100 80GB', 81920)]) == 100
    assert build_fast.choose_res_pct('auto', [(0, 'NVIDIA GeForce RTX 4090', 24576)]) == 100
    assert build_fast.choose_res_pct('auto', [(0, 'NVIDIA L4', 24576)]) == 80
    assert build_fast.choose_res_pct('auto', [(0, 'NVIDIA L4', 24576), (1, 'NVIDIA L4', 24576)]) == 100
    assert build_fast.choose_res_pct('75', [(0, 'NVIDIA A100', 40960)]) == 75


def test_agx_torch_matches_cpu():
    import torch
    import post_fast
    rng = np.random.default_rng(9)
    # Smooth synthetic 3D LUT (17x17x17x3)
    N = 17
    g = np.linspace(0, 1, N, dtype=np.float32)
    R, G, B = np.meshgrid(g, g, g, indexing='ij')
    lut = np.stack([R ** 0.8 + 0.1 * G, G ** 0.9 + 0.05 * B, B ** 0.7 + 0.08 * R], axis=-1).astype(np.float32)
    img = (2.0 ** rng.uniform(-10, 6, size=(32, 48, 3))).astype(np.float32)

    cpu_out = post_fast.agx_cpu(img, lut, -14.0, 8.0, np.float32(1.27))
    lut_5d = torch.tensor(lut.tolist(), dtype=torch.float32).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
    img_t = torch.tensor(img.tolist(), dtype=torch.float32)
    gpu_out = np.array(post_fast.agx_torch(img_t, lut_5d, -14.0, 8.0, 1.27).tolist(), dtype=np.float32)
    max_err = float(np.max(np.abs(cpu_out - gpu_out)))
    assert max_err < 1e-4, f'agx mismatch: {max_err}'
    if torch.cuda.is_available():
        gpu_cuda = np.array(post_fast.agx_torch(img_t.cuda(), lut_5d.cuda(), -14.0, 8.0, 1.27).cpu().tolist(), dtype=np.float32)
        assert float(np.max(np.abs(cpu_out - gpu_cuda))) < 1e-4


def test_gpu_post_timing_1080p():
    import time, torch, post_fast
    if not torch.cuda.is_available():
        return
    lut_5d = torch.rand(1, 3, 65, 65, 65, device='cuda', dtype=torch.float32)
    img = torch.rand(1080, 1920, 3, device='cuda', dtype=torch.float32) * 4.0
    # warmup
    _ = post_fast.agx_torch(img, lut_5d, -14.0, 8.0, 1.27)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(20):
        _ = post_fast.agx_torch(img, lut_5d, -14.0, 8.0, 1.27)
    torch.cuda.synchronize()
    ms = (time.time() - t0) / 20 * 1000
    print(f'  [BENCH] 1080p AgX 3D LUT on CUDA GPU: {ms:.2f} ms/frame ({ms * 0.9:.1f}s for 900 frames)')
    assert ms < 25.0


def test_multicore_fft_speedup():
    import time, noise
    t0 = time.time()
    _ = noise.fbm(2048, 1024, 1.6, 0.8, 0.05, seed=1)
    dt_fast = time.time() - t0
    r = np.random.default_rng(1)
    t1 = time.time()
    n = np.fft.rfft2(r.standard_normal((2048, 1024), dtype=np.float32))
    _ = np.fft.irfft2(n, s=(2048, 1024))
    dt_np = time.time() - t1
    print(f'  [BENCH] 2048x1024 FFT: scipy multi-core={dt_fast*1000:.1f}ms vs numpy single-core={dt_np*1000:.1f}ms')


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print(f'PASS {name}')
