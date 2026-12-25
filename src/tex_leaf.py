"""Oak leaf atlas: 8 ageing states, RGB albedo + A = vein mask. Also the humus ground tile."""
import numpy as np, cv2, sys
from noise import *
import leafshape as LS
OUT = sys.argv[1]
CW, CH = 1024, 640
C = lambda *c: np.array(c, np.float32)

def veins(v, W, H):
    k = 2; img = np.zeros((H * k, W * k), np.float32); fine = np.zeros_like(img)
    P = lambda x, y: (int(((x - LS.X0) / (LS.X1 - LS.X0)) * W * k * 16), int((y + LS.YR) / (2 * LS.YR) * H * k * 16))
    r = np.random.default_rng(100 + v)
    def line(dst, pts, w0, w1):
        n = len(pts)
        for i in range(n - 1):
            th = max(1, int(round((w0 + (w1 - w0) * i / (n - 1)) * k)))
            cv2.line(dst, P(*pts[i]), P(*pts[i + 1]), 1.0, th, cv2.LINE_AA, 4)
    line(img, [(x, 0) for x in np.linspace(-.13, 1.0, 40)], 9, 1.5)
    for side in (1, -1):
        off = .14 if side > 0 else -.06
        for j in np.arange(.5, LS.NL + .6, 1.0):                  # one lateral per lobe, tip = lobe apex
            tt = ((j - off) / LS.NL) ** (1 / 1.08) / .96
            for q, amp in ((0, 1.0), (.42, .62)):                 # main lateral + weaker sinus vein
                te = tt + q / LS.NL
                if te >= .985 or te <= .04: continue
                w = LS.width(np.array(te), side, v); ex, ey = te + LS.LEAN * w, side * w * .97 * (1 if q == 0 else .55)
                sx = max(.02, te - .62 * w - .015)
                s = np.linspace(0, 1, 16); cx = sx + (ex - sx) * s ** .88; cy = ey * s ** 1.06
                pts = list(zip(cx, cy)); line(img, pts, 3.6 * amp, 1.0)
                for m in range(3, 14, 2):                         # tertiaries leaving the lateral
                    for d in (1, -1):
                        a = np.arctan2(cy[m] - cy[m - 1], cx[m] - cx[m - 1]) + d * r.uniform(.7, 1.2)
                        l = r.uniform(.03, .07) * amp; q2 = np.linspace(0, 1, 5)
                        line(fine, [(cx[m] + np.cos(a - d * .35 * z) * l * z, cy[m] + np.sin(a - d * .35 * z) * l * z) for z in q2], 1.4, .8)
    d = lambda a: cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)
    SX, SY = LS.X1 - LS.X0, 2 * LS.YR
    warp = (.006 * fbm(H, W, SY, SX, .08, 3 + v), .006 * fbm(H, W, SY, SX, .08, 4 + v))
    a1, a2, _, _ = voronoi(H, W, SY, SX, .030, .024, 5 + v, warp); net = 1 - sstep(.02, .13, a2 - a1)
    b1, b2, cid, _ = voronoi(H, W, SY, SX, .0095, .0085, 6 + v, warp); net2 = 1 - sstep(.03, .30, b2 - b1)
    main = np.clip(d(img), 0, 1); main = np.maximum(main, .55 * gaussian_filter(main, 1.6))
    return main, np.clip(.62 * np.clip(d(fine), 0, 1) + .55 * net, 0, 1), net2, np.random.default_rng(7).random(cid.max() + 1)[cid]

def cell(v, st):
    W, H = CW, CH; SX, SY = LS.X1 - LS.X0, 2 * LS.YR
    y, x = np.mgrid[0:H, 0:W].astype(np.float32); x = LS.X0 + (x + .5) / W * SX; y = -LS.YR + (y + .5) / H * SY
    t = np.linspace(0, 1, 400); a = np.stack(LS.planform(t, np.ones_like(t), v), 1); b = np.stack(LS.planform(t[::-1], -np.ones_like(t), v), 1)
    poly = np.concatenate([a, b]); q = np.stack([(poly[:, 0] - LS.X0) / SX * W, (poly[:, 1] + LS.YR) / SY * H], 1)
    m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.int32(q * 16)], 255, cv2.LINE_AA, 4)
    dist = cv2.distanceTransform((m > 127).astype(np.uint8), cv2.DIST_L2, 5) / W * SX
    main, ter, net2, cr = veins(v, W, H)
    n1, n2, n3 = fbm(H, W, SY, SX, .35, 11 + v, 2.4), fbm(H, W, SY, SX, .07, 12 + v, 1.9), fbm(H, W, SY, SX, .012, 13 + v, 1.3)
    c0, c1, vc, edge, espread, spots, sc, dry = st
    mix = np.clip(.5 + .33 * n1 + .22 * n2, 0, 1)
    col = lerp(C(*c0)[None, None], C(*c1)[None, None], mix)
    # chlorophyll survives longest beside the veins
    near = gaussian_filter(np.maximum(main, .5 * ter), 9)
    col = lerp(col, C(*c0)[None, None], np.clip(near * 2.4, 0, .75))
    col = col * (1 + .10 * n3 + .13 * (cr - .5) - .10 * net2)[..., None]
    ed = np.clip(1 - dist / (espread * (1 + .55 * n2 + .4 * n1)).clip(.004), 0, 1) ** .8
    col = lerp(col, C(*edge)[None, None] * (1 + .16 * n3)[..., None], .92 * ed)
    sp = sstep(2.15 - spots, 2.35 - spots, fbm(H, W, SY, SX, .035, 14 + v, 1.8) + .22 * n3)
    halo = gaussian_filter(sp, 5)
    col = lerp(col, C(*sc)[None, None] * 1.7, .55 * np.clip(halo * 1.3 - sp, 0, 1)); col = lerp(col, C(*sc)[None, None], .88 * sp)
    vm = np.clip(np.maximum(main, .55 * ter), 0, 1)
    col = lerp(col, C(*vc)[None, None], np.clip(.80 * main + .30 * ter, 0, .85))
    return np.dstack([srgb(np.clip(col, .002, .9)), np.clip(vm + .22 * net2, 0, 1)])

#        inner/young          outer/aged           vein               edge colour       spread spots spotcolour
ST = [((.050, .110, .018), (.085, .150, .022), (.170, .215, .070), (.120, .100, .020), .012, .05, (.070, .045, .015), 0),
      ((.032, .078, .015), (.055, .110, .018), (.130, .170, .050), (.100, .085, .020), .010, .15, (.060, .035, .012), 0),
      ((.115, .165, .020), (.235, .235, .022), (.270, .260, .080), (.200, .105, .020), .022, .30, (.110, .055, .014), 0),
      ((.300, .230, .020), (.460, .285, .026), (.380, .300, .080), (.230, .095, .020), .030, .45, (.130, .060, .015), 0),
      ((.330, .135, .022), (.250, .085, .020), (.310, .170, .060), (.120, .050, .018), .040, .55, (.070, .030, .013), 1),
      ((.190, .092, .040), (.140, .064, .029), (.215, .125, .066), (.080, .040, .020), .035, .50, (.045, .023, .013), 1),
      ((.095, .052, .028), (.062, .034, .020), (.130, .078, .045), (.040, .022, .014), .040, .65, (.024, .014, .010), 1),
      ((.290, .185, .098), (.215, .125, .062), (.310, .210, .125), (.130, .070, .034), .030, .40, (.075, .040, .020), 1)]

def humus(N=2048, S=1.0):
    n1, n2, n3 = fbm(N, N, S, S, .20, 1, 2.2), fbm(N, N, S, S, .03, 2, 1.7), fbm(N, N, S, S, .006, 3, 1.3)
    F1, F2, cid, _ = voronoi(N, N, S, S, .014, .014, 4, (.004 * n2, .004 * n3)); rr = np.random.default_rng(5).random(cid.max() + 1)[cid]
    lump = np.clip(1 - F1 * 1.5, 0, 1) ** .7
    h = .0040 * n2 + .0014 * n3 + .0045 * lump * rr + .004 * n1
    col = lerp(C(.020, .0125, .0075)[None, None], C(.062, .039, .023)[None, None], np.clip(.45 + .25 * n1 + .22 * n2 + .3 * (rr - .5), 0, 1))
    frag = sstep(1.5, 1.7, fbm(N, N, S, S, .016, 6, 1.8, aniso=1.7) + .2 * n3)
    col = lerp(col, lerp(C(.14, .075, .035)[None, None], C(.22, .15, .08)[None, None], rr), .8 * frag) * (1 + .14 * n3)[..., None]
    return h - h.min(), np.clip(col, .004, .5)

if __name__ == '__main__':
    import os
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(OUT, exist_ok=True)
    png_fast = [cv2.IMWRITE_PNG_COMPRESSION, 1]
    A = np.zeros((CH * 2, CW * 4, 4), np.float32)
    with ThreadPoolExecutor(max_workers=min(9, os.cpu_count() or 4)) as ex:
        f_cells = [ex.submit(cell, i, st) for i, st in enumerate(ST)]
        f_hum = ex.submit(humus)
        for i, fut in enumerate(f_cells):
            A[(i // 4) * CH:(i // 4 + 1) * CH, (i % 4) * CW:(i % 4 + 1) * CW] = fut.result()
        h, c = f_hum.result()
    A = A[::-1]                                                  # image row 0 is v = 1
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(cv2.imwrite, f'{OUT}/leaf_col.png', (A[..., 2::-1] * 255 + .5).astype(np.uint8), png_fast),
            ex.submit(cv2.imwrite, f'{OUT}/leaf_vein.png', (A[..., 3] * 255).astype(np.uint8), png_fast),
            ex.submit(np.save, f'{OUT}/humus_h.npy', h.astype(np.float32)),
            ex.submit(cv2.imwrite, f'{OUT}/humus_col.png', (srgb(c)[..., ::-1] * 255 + .5).astype(np.uint8), png_fast),
            ex.submit(cv2.imwrite, f'{OUT}/humus_h.png', np.clip(h / h.max() * 65535, 0, 65535).astype(np.uint16), png_fast),
        ]
        for f in futs: f.result()
    if os.environ.get('SQUIRREL_PREVIEW') == '1' or '--preview' in sys.argv:
        pv = np.ones((CH * 2, CW * 4, 3), np.float32)
        t = np.linspace(0, 1, 400)
        for i in range(8):
            a = np.stack(LS.planform(t, np.ones_like(t), i), 1); b = np.stack(LS.planform(t[::-1], -np.ones_like(t), i), 1); p = np.concatenate([a, b])
            u, v = LS.atlas_uv(p[:, 0], p[:, 1], i); m = np.zeros(pv.shape[:2], np.uint8)
            cv2.fillPoly(m, [np.int32(np.stack([u * CW * 4, (1 - v) * CH * 2], 1) * 16)], 255, cv2.LINE_AA, 4); m = (m / 255.)[..., None]
            pv = pv * (1 - m) + A[..., :3] * m
        cv2.imwrite(f'{OUT}/_prev_leaf.png', cv2.resize((pv[..., ::-1] * 255).astype(np.uint8), (2048, 640), interpolation=cv2.INTER_AREA), png_fast)
