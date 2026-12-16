"""Synthetic Tomo5 search map with known stage errors, camera rotation, lens distortion and electron noise."""
import os
import struct

import cv2
import numpy as np

from synth import texture

A = "http://schemas.datacontract.org/2004/07/System.Drawing"
PX = 4.0            # nm


def _mrc(path, a):
    """As Tomo5 writes it: top row first, with a long extended header."""
    h, extra = bytearray(1024), 4096
    struct.pack_into("<10i", h, 0, a.shape[1], a.shape[0], 1, 6, 0, 0, 0, a.shape[1], a.shape[0], 1)
    struct.pack_into("<3f", h, 40, a.shape[1] * PX * 10, a.shape[0] * PX * 10, PX * 10)
    struct.pack_into("<3f", h, 76, float(a.min()), float(a.max()), float(a.mean()))
    struct.pack_into("<i", h, 92, extra)
    h[104:108], h[208:212] = b"FEI2", b"MAP "
    with open(path, "wb") as fh:
        fh.write(h + bytes(extra))
        a.astype("<u2").tofile(fh)


def make_search_map(folder, rows=3, cols=2, size=(1400, 1200), overlap=170, dose=20.0, per_electron=30.0, seed=0, landing=15, shrink=2):
    """Writes the tiles and SearchMap.dm. ``dose`` is in electrons per pixel where the beam passes freely.
    Returns {tile name: true world position function of tile pixels}."""
    rng = np.random.default_rng(seed)
    os.makedirs(folder, exist_ok=True)
    W, H = size
    step, pad = (W - overlap, H - overlap), 200
    world = texture((rows - 1) * step[1] + H + 2 * pad, (cols - 1) * step[0] + W + 2 * pad, rng)
    world = np.clip(0.55 + 0.15 * world, 0.02, 1)
    world[:pad + 350, :pad + 500] = 0.004                         # grid bar, nearly black
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    turn = 0.012 * np.array([[0, -1], [1, 0]])                    # the stage axes are not quite those of the camera
    truth, entries = {}, []
    for k in range(rows * cols):
        r = k // cols
        c = k % cols if r % 2 == 0 else cols - 1 - k % cols       # back and forth, as on the Krios
        origin = np.array([c * step[0], r * step[1]], float)
        land = origin @ turn.T + rng.normal(0, landing, 2)

        def pos(p, origin=origin, land=land):
            p = np.asarray(p, float)
            q = (p - [(W - 1) / 2, (H - 1) / 2]) / (W / 2)
            return p + origin + land + 4.0 * q * (q ** 2).sum(-1, keepdims=True)

        name = f"Tile_{9000 + 13 * k}_{k + 1}"
        truth[name] = pos
        w = pos(np.stack([xx, yy], -1)).astype(np.float32) + pad
        im = cv2.remap(world, w[..., 0], w[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        _mrc(os.path.join(folder, name + ".mrc"), np.clip(rng.poisson(dose * im) * per_electron, 0, 65535))
        with open(os.path.join(folder, name + ".xml"), "w") as fh:
            fh.write(f"""<MicroscopeImage xmlns="urn:fei" xmlns:a="urn:arrays"><CustomData>
<a:KeyValueOfstringanyType><a:Key>DoseOnCamera</a:Key><a:Value>{dose}</a:Value></a:KeyValueOfstringanyType>
<a:KeyValueOfstringanyType><a:Key>DetectorCommercialName</a:Key><a:Value>Test Camera</a:Value></a:KeyValueOfstringanyType></CustomData>
<SpatialScale><pixelSize><x><numericValue>{PX * 1e-9}</numericValue></x></pixelSize></SpatialScale>
<microscopeData><acquisition><acquisitionDateTime>2026-10-13T13:{k:02d}:00+02:00</acquisitionDateTime></acquisition>
<gun><AccelerationVoltage>300000</AccelerationVoltage></gun></microscopeData></MicroscopeImage>""")
        x, y = (origin / shrink).round().astype(int)
        entries.append(f"""<TileSetTileXml><Id>{k}</Id><AtlasPixelPosition xmlns:a="{A}"><a:height>{H // shrink}</a:height><a:width>{W // shrink}</a:width>
<a:x>{x}</a:x><a:y>{y}</a:y></AtlasPixelPosition><StagePosition xmlns:a="urn:fei"><a:X>{c * 1e-6}</a:X><a:Y>{r * 1e-6}</a:Y></StagePosition>
<TileImageReference xmlns:a="urn:fei"><a:BaseFileName>{name}</a:BaseFileName></TileImageReference></TileSetTileXml>""")
    with open(os.path.join(folder, "SearchMap.dm"), "w") as fh:
        fh.write('<TileSetXml xmlns="urn:tomo" xmlns:i="http://www.w3.org/2001/XMLSchema-instance"><Tiles><_items>' + "\n".join(entries)
                 + '<TileSetTileXml i:nil="true"/>' * 2 + "</_items></Tiles></TileSetXml>")
    return truth
