"""Small Leica .lif files with a known truth: a tilted sample seen through a focus stack."""
import struct

import cv2
import numpy as np

PX = 0.2e-6                 # m
TILE, OVERLAP, SLICES = 512, 100, 9


def world(h, w, seed=0):
    rng = np.random.default_rng(seed)
    a = np.zeros((h, w), np.float32)
    for _ in range(h * w // 900):
        x, y, t = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0, np.pi)
        d = 7 * np.array([np.cos(t), np.sin(t)])
        cv2.line(a, (int(x - d[0]), int(y - d[1])), (int(x + d[0]), int(y + d[1])), float(rng.uniform(600, 1500)), 2)
    return cv2.GaussianBlur(a, (0, 0), 0.8) + 300


def _block(name, data):
    n = name.encode("utf-16-le")
    return struct.pack("<IIBQBI", 0x70, 14 + len(n), 0x2A, len(data), 0x2A, len(name)) + n + data


def _dim(i, n, length, inc):
    return f'<DimensionDescription DimID="{i}" NumberOfElements="{n}" Origin="0" Length="{length}" Unit="m" BitInc="0" BytesInc="{inc}"/>'


def make_lif(path, nx=3, ny=2, confocal=False, lose=0, tilt=True):
    """Camera scans: one image per tile, 16 bit, stage axes swapped. Confocal scans: one image with all tiles,
    two channels, 8 bit. ``lose``: bytes at the end that a broken copy left as zeros. Returns the sharp truth and
    the true tile origins (x, y)."""
    step = TILE - OVERLAP
    H, W = ny * step + OVERLAP + 20, nx * step + OVERLAP + 20
    full = world(H, W)
    blurred = [cv2.GaussianBlur(full, (0, 0), s) if s else full for s in (0, 1.5, 3, 5, 7, 9, 11, 13, 15)]
    rng = np.random.default_rng(1)
    origin, stacks, stage = [], [], []
    for x in range(nx):
        for y in range(ny):
            o = np.array([x * step, y * step]) + rng.integers(0, 12, 2)
            origin.append(o)
            stage.append((x * step * PX, y * step * PX))
            focus = np.linspace(1.5, SLICES - 2.5, TILE) if tilt else np.full(TILE, SLICES // 2.0)
            s = []
            for z in range(SLICES):
                b = np.minimum(np.abs(np.rint(focus - z)).astype(int), len(blurred) - 1)
                im = np.empty((TILE, TILE), np.float32)
                for k in np.unique(b):
                    c = b == k
                    im[:, c] = blurred[k][o[1]:o[1] + TILE, o[0]:o[0] + TILE][:, c]
                im += rng.normal(0, 1, im.shape) * np.sqrt(im) * 0.5
                s.append(np.clip(im / 8, 0, 255).astype("u1") if confocal else np.clip(im, 0, 65535).astype("<u2"))
            stacks.append(np.array(s))
    size = (TILE - 1) * PX
    dims = lambda b: _dim(1, TILE, size, b) + _dim(2, TILE, size, b * TILE)
    blocks, elements = [], []
    if confocal:
        plane = TILE * TILE
        data = b"".join(np.stack([255 - s, s], 1).tobytes() for s in stacks)        # channels alternate slice by slice
        tiles = "".join(f'<Tile FieldX="0" FieldY="0" PosX="{a}" PosY="{b}" PosZ="0"/>' for a, b in stage)
        elements.append(f'''<Element Name="TileScan 1"><Data><Image><ImageDescription><Channels>
            <ChannelDescription Resolution="8" BytesInc="0"/><ChannelDescription Resolution="8" BytesInc="{plane}"/></Channels>
            <Dimensions>{dims(1)}{_dim(3, SLICES, -(SLICES - 1) * 1e-6, 2 * plane)}{_dim(10, len(stacks), 0, 2 * plane * SLICES)}</Dimensions></ImageDescription>
            <Attachment Name="HardwareSetting" DataSourceTypeName="Confocal" SystemTypeName="TEST"><ATLConfocalSettingDefinition ObjectiveName="HC  20x"/></Attachment>
            <Attachment Name="TileScanInfo" FlipX="0" FlipY="0" SwapXY="0">{tiles}</Attachment></Image></Data>
            <Memory Size="{len(data)}" MemoryBlockID="MemBlock_1"/></Element>''')
        blocks.append(_block("MemBlock_1", data))
    else:
        for k, (s, (a, b)) in enumerate(zip(stacks, stage)):
            elements.append(f'''<Element Name="X{k}"><Data><Image><ImageDescription><Channels><ChannelDescription Resolution="16" BytesInc="0"/></Channels>
                <Dimensions>{dims(2)}{_dim(3, SLICES, (SLICES - 1) * 1e-6, 2 * TILE * TILE)}</Dimensions></ImageDescription>
                <Attachment Name="HardwareSetting" DataSourceTypeName="Camera" SystemTypeName="TEST"/>
                <Attachment Name="TileScanInfo" FlipX="0" FlipY="0" SwapXY="1"><Tile FieldX="0" FieldY="0" PosX="{b}" PosY="{a}" PosZ="0"/></Attachment>
                </Image></Data><Memory Size="{s.nbytes}" MemoryBlockID="MemBlock_{k}"/></Element>''')
            blocks.append(_block(f"MemBlock_{k}", s.tobytes()))
    xml = f'<LMSDataContainerHeader Version="2"><Element Name="p"><Memory Size="0" MemoryBlockID="MemBlock_x"/><Children><Element Name="Scan"><Memory Size="0" MemoryBlockID="MemBlock_y"/><Children>{"".join(elements)}</Children></Element></Children></Element></LMSDataContainerHeader>'
    x = xml.encode("utf-16-le")
    raw = bytearray(struct.pack("<IIBI", 0x70, 5 + len(x), 0x2A, len(xml)) + x + b"".join(blocks))
    if lose:
        raw[-lose:] = bytes(lose)
    with open(path, "wb") as fh:
        fh.write(raw)
    return full, np.array(origin)
