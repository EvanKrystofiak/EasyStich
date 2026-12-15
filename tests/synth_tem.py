"""Synthetic SerialEM montage with known lens distortion, tile warps and brightness changes."""
import os
import struct

import cv2
import numpy as np

from synth import texture


def make_montage(path, nx=4, ny=3, size=(1200, 1000), overlap=170, seed=0, landing=40, gains=(0.35, 2.2), noise=0.25, bar=True):
    """Writes path (.mrc) and path.mdoc. Returns {section: true world position function of top-down tile pixels}."""
    rng = np.random.default_rng(seed)
    W, H = size
    step, pad = (W - overlap, H - overlap), 200
    world = texture((ny - 1) * step[1] + H + 2 * pad, (nx - 1) * step[0] + W + 2 * pad, rng)
    bright = np.ones(world.shape, np.float32)
    if bar:                                                    # a dark grid bar across the first column
        bright[:, :pad + step[0] - 60] = 0.02
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    truth, stack, doc = {}, [], []
    for k in range(nx * ny):
        col, row = k // ny, k % ny                             # row counted from the bottom, as SerialEM does
        land = rng.normal(0, landing / 2, 2)
        warp = rng.normal(0, 0.004, (2, 2))
        origin = np.array([col * step[0], (ny - 1 - row) * step[1]], float)

        def pos(p, origin=origin, land=land, warp=warp):
            p = np.asarray(p, float)
            q = (p - [(W - 1) / 2, (H - 1) / 2]) / (W / 2)
            r2 = (q ** 2).sum(-1, keepdims=True)
            lens = 5.0 * q * r2 + 2.5 * np.stack([-q[..., 1], q[..., 0]], -1) * r2 + 1.5 * q[..., :1] * q[..., 1:]
            return p + origin + land + lens + q * (W / 2) @ warp.T

        truth[k] = pos
        w = pos(np.stack([xx, yy], -1)).astype(np.float32) + pad
        g = np.exp(rng.uniform(*np.log(gains)))
        im = 1 + 0.12 * cv2.remap(world, w[..., 0], w[..., 1], cv2.INTER_CUBIC)
        r2 = ((xx / W - 0.5) ** 2 + (yy / H - 0.5) ** 2) * 2
        im = im * cv2.remap(bright, w[..., 0], w[..., 1], cv2.INTER_LINEAR) * (1 - 0.12 * r2) + 0.12 * noise * rng.standard_normal(im.shape) * 0.5
        stack.append(np.clip(6000 * g * im, -200, 32000).astype("<i2")[::-1])
        doc.append(f"[ZValue = {k}]\nPieceCoordinates = {col * step[0]} {row * step[1]} 0\nMagnification = 2700\nExposureTime = 1\n"
                   f"StagePosition = {col} {row}\nDateTime = 25-Feb-22  15:{k:02d}:09\n")
    a = np.stack(stack)
    h = bytearray(1024)
    struct.pack_into("<10i", h, 0, W, H, len(a), 1, 0, 0, 0, W, H, len(a))
    struct.pack_into("<3f", h, 40, W * 20.0, H * 20.0, len(a) * 20.0)
    struct.pack_into("<3f", h, 76, float(a.min()), float(a.max()), float(a.mean()))
    h[208:212] = b"MAP "
    with open(path, "wb") as fh:
        fh.write(h)
        a.tofile(fh)
    with open(path + ".mdoc", "w") as fh:
        fh.write(f"PixelSpacing = 20\nVoltage = 100\nImageFile = {os.path.basename(path)}\nImageSize = {W} {H}\nMontage = 1\nDataMode = 1\n\n"
                 "[T = SerialEM: Acquired on Test Scope                   25-Feb-22  15:12:44    ]\n\n" + "\n".join(doc)
                 + "\n[MontSection = 0]\nStagePosition = 999 999\nFullMontSize = 1 1\n")
    return truth
