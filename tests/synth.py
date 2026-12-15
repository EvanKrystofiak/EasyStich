"""Synthetic Atlas region with known landing errors and drift."""
import os

import cv2
import numpy as np
import tifffile


def texture(h, w, rng):
    """Cell-like image: blobs and membranes at several scales."""
    out = np.zeros((h, w), np.float32)
    for s, g in ((2, 1.0), (6, 1.2), (25, 1.0), (90, 0.6)):
        n = cv2.GaussianBlur(rng.standard_normal((h // max(1, s // 2) + 8, w // max(1, s // 2) + 8)).astype(np.float32), (0, 0), 2)
        out += g * cv2.resize(n / n.std(), (w, h), interpolation=cv2.INTER_CUBIC)
    return out / out.std()


def make_region(folder, rows=3, cols=3, size=3000, overlap=600, seed=0, landing=120, drift=15,
                noise=0.35, polygon=True, exposure=2500):
    """Writes tiles and a .ve-mif. Returns {name: true world position function of tile pixels}."""
    rng = np.random.default_rng(seed)
    os.makedirs(folder, exist_ok=True)
    step, pad, px = size - overlap, 500, 5.0
    H, W = (rows - 1) * step + size + 2 * pad, (cols - 1) * step + size + 2 * pad
    world = texture(H, W, rng)
    exposed = np.zeros((H, W), np.uint8)
    poly = np.full((H, W), 1, np.uint8)
    if polygon:
        poly[:] = 0
        p = np.array([[pad + 0.45 * step, pad], [W - pad, pad + 100], [W - pad - 0.3 * step, H - pad], [pad, H - pad - 200]])
        cv2.fillPoly(poly, [p.astype(np.int32)], 1)
    truth, tiles_xml = {}, []
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    for k in range(rows * cols):
        r = k // cols
        left_to_right = r % 2 == 0
        c = k % cols if left_to_right else cols - 1 - k % cols
        sgn = 1 if left_to_right else -1
        land = np.array([-sgn * landing, 0.0]) + rng.normal(0, 15, 2)
        amp, tau = rng.normal(0, drift, 2) + [sgn * drift, 0], rng.uniform(0.1, 0.5)
        bend = rng.normal(0, drift / 3, 2)

        def pos(p, r=r, c=c, land=land, amp=amp, tau=tau, bend=bend):
            p = np.asarray(p, float)
            u = p[..., 1:] / size
            return p + np.array([c * step, r * step]) + land + amp * np.exp(-u / tau) + bend * np.sin(2.5 * u)

        name = f"Tile_r{r + 1}-c{c + 1}_{os.path.basename(folder)}"
        truth[name] = pos
        w = pos(np.stack([xx, yy], -1)).astype(np.float32) + pad
        im = cv2.remap(world, w[..., 0], w[..., 1], cv2.INTER_CUBIC)
        seen = cv2.remap(exposed, w[..., 0], w[..., 1], cv2.INTER_NEAREST)
        m = cv2.remap(poly, np.float32(xx + c * step + pad), np.float32(yy + r * step + pad), cv2.INTER_NEAREST)
        im = 32000 + 5000 * (im + noise * rng.standard_normal(im.shape)) + exposure * seen.astype(np.float32)
        im = np.where(m > 0, np.clip(im, 1, 65534), 0).astype(np.uint16)
        wm = w[::2, ::2][m[::2, ::2] > 0].astype(int)
        hit = np.zeros_like(exposed)
        hit[np.clip(wm[:, 1], 0, H - 1), np.clip(wm[:, 0], 0, W - 1)] = 1
        exposed |= cv2.morphologyEx(hit, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        if not m.any():
            continue
        tifffile.imwrite(os.path.join(folder, name + ".tif"), im, compression="zlib", rowsperstrip=1)
        um = px / 1000
        tiles_xml.append(f'<Tile row="{r + 1}" col="{c + 1}"><StartTime>2026-01-01T{k // 60:02d}:{k % 60:02d}:00.000-06:00</StartTime>'
                         f"<StageX>{-66000 + c * step * um}</StageX><StageY>{-56000 - r * step * um}</StageY><WD>0.007</WD>"
                         f"<Filename>D:\\elsewhere\\{name}.tif</Filename></Tile>")
    with open(os.path.join(folder, "MosaicInfo_test.ve-mif"), "w") as fh:
        fh.write(f'<?xml version="1.0"?><MosaicInfo><ReferenceInfo><Name>{os.path.basename(folder)}</Name></ReferenceInfo>'
                 f"<PixelSize>{px}</PixelSize><TileInfo><TileWidth>{size}</TileWidth><TileHeight>{size}</TileHeight></TileInfo>"
                 f"<Tiles>{''.join(tiles_xml)}</Tiles></MosaicInfo>")
    return truth
