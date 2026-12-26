"""The map every robot carries: field, sections, structures, and what a camera can see.

Local frame in metres. x points east, y points north, origin at the field's south-west corner.
The field is 300 x 100 ft, split into six 50 x 100 ft sections numbered west to east.

There are two maps on the same field: "field" is open ground, and "mountains" adds a range in the shape of a U.
use(name) picks one for the whole process, so every robot, the station and the world must use the same map.
"""
import math
import numpy as np

W, H = 91.44, 30.48
NX, NY = 90, 30
CELL = W / NX                       # 1.016 m
N_CELLS = NX * NY
CELL_AREA = CELL * CELL
SECTION_W = W / 6
SECTIONS = [1, 2, 3, 4, 5, 6]
FENCE = (-9.0, -1.5, 93.4, 32.0)    # geofence: x0, y0, x1, y1
BAY = (-5.0, 15.0)

# Solid things block driving and sight. "blocks_radio" marks where signal is likely lost.
STRUCTURES = [
    {"name": "bridge", "rect": (50.0, 10.0, 57.0, 19.0), "solid": False, "blocks_radio": True},
    {"name": "bridge pillar", "rect": (50.0, 14.0, 50.6, 15.0), "solid": True, "blocks_radio": False},
    {"name": "bridge pillar", "rect": (56.4, 14.0, 57.0, 15.0), "solid": True, "blocks_radio": False},
    {"name": "building", "rect": (70.0, 20.0, 74.5, 25.0), "solid": True, "blocks_radio": True},
]
MAPS = {
    "field": {"title": "Open field", "mountains": [], "note": ""},
    # West wall, south wall and east wall. The U opens to the north, and the bridge stands inside it.
    "mountains": {"title": "U-shaped mountains", "mountains": [(44.2, 7.5, 46.7, 25.0), (44.2, 7.5, 62.8, 9.5), (60.3, 7.5, 62.8, 25.0)],
                  "note": " MOUNTAINS in the shape of a U stand at x 44 to 63, y 7 to 25. No robot can climb them; radio passes. The inside, with the bridge, "
                          "can only be entered from the north, above y 25. So near in a straight line can be far to drive: trust the driving distances you are given."},
}
BRIDGE = STRUCTURES[0]["rect"]
ROAD = (0.0, 3.0, W, 7.0)           # the access road across the field
PLACES = {"bay": BAY, "bridge": (53.5, 14.5), "building": (72.2, 22.5)}

_i = np.arange(N_CELLS)
CX = (_i % NX + 0.5) * CELL
CY = (_i // NX + 0.5) * CELL
CELL_SECTION = (_i % NX) // 15 + 1


def use(name):
    """Pick the map. Mountains are solid: they block driving and sight, and the ground under them needs no survey."""
    global MAP, MOUNTAINS, SOLIDS, OBSERVABLE, UNDER
    MAP, MOUNTAINS = name, MAPS[name]["mountains"]
    SOLIDS = [s["rect"] for s in STRUCTURES if s["solid"]] + MOUNTAINS
    OBSERVABLE, UNDER = np.ones(N_CELLS, bool), np.zeros(N_CELLS, bool)
    for r in SOLIDS:
        cells = (CX > r[0]) & (CX < r[2]) & (CY > r[1]) & (CY < r[3])
        OBSERVABLE &= ~cells
        if r in MOUNTAINS:
            UNDER |= cells


use("field")

CAM_RANGE = 6.0
CAM_HALF = math.radians(43.5)       # RealSense D435i class depth field of view, 87 deg wide


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def inside(rect, x, y, pad=0.0):
    return rect[0] - pad <= x <= rect[2] + pad and rect[1] - pad <= y <= rect[3] + pad


def in_fence(x, y, pad=0.0):
    return FENCE[0] + pad <= x <= FENCE[2] - pad and FENCE[1] + pad <= y <= FENCE[3] - pad


def section_of(x, y=None):
    return int(min(5, x // SECTION_W)) + 1 if 0 <= x <= W else None


def where(x, y):
    if inside(BRIDGE, x, y):
        return "under the bridge in Section 4" + (", inside the U of the mountains" if MOUNTAINS else "")
    s = section_of(x)
    if MOUNTAINS and MOUNTAINS[0][2] <= x <= MOUNTAINS[2][0] and MOUNTAINS[1][3] <= y <= MOUNTAINS[0][3]:
        return f"Section {s}, inside the U of the mountains"
    return f"Section {s}" if s else ("the bay area" if x < 0 else "the east edge")


def seg_hits(rect, x0, y0, x1, y1):
    """Does the segment from (x0, y0) to (x1, y1) cross the rectangle? Works on arrays."""
    x1, y1 = np.asarray(x1, float), np.asarray(y1, float)
    dx, dy = x1 - x0, y1 - y0
    dx = np.where(np.abs(dx) < 1e-9, 1e-9, dx)
    dy = np.where(np.abs(dy) < 1e-9, 1e-9, dy)
    ax, bx = (rect[0] - x0) / dx, (rect[2] - x0) / dx
    ay, by = (rect[1] - y0) / dy, (rect[3] - y0) / dy
    lo = np.maximum(np.minimum(ax, bx), np.minimum(ay, by))
    hi = np.minimum(np.maximum(ax, bx), np.maximum(ay, by))
    return (hi >= np.maximum(lo, 0)) & (lo <= 1)


def line_clear(x0, y0, x1, y1):
    return not any(bool(seg_hits(r, x0, y0, x1, y1)) for r in SOLIDS)


def visible_cells(x, y, th, rng=CAM_RANGE, half=CAM_HALF):
    """Indices of field cells whose centre the camera at this pose can see."""
    i0, i1 = max(0, int((x - rng) / CELL)), min(NX - 1, int((x + rng) / CELL))
    j0, j1 = max(0, int((y - rng) / CELL)), min(NY - 1, int((y + rng) / CELL))
    if i0 > i1 or j0 > j1:
        return np.empty(0, int)
    idx = (np.arange(j0, j1 + 1)[:, None] * NX + np.arange(i0, i1 + 1)[None, :]).ravel()
    dx, dy = CX[idx] - x, CY[idx] - y
    ang = (np.arctan2(dy, dx) - th + math.pi) % (2 * math.pi) - math.pi
    ok = (dx * dx + dy * dy <= rng * rng) & (np.abs(ang) <= half)
    for r in SOLIDS:
        if r[0] - rng < x < r[2] + rng and r[1] - rng < y < r[3] + rng:
            ok &= ~seg_hits(r, x, y, CX[idx], CY[idx])
    return idx[ok]


def credit_cells(x, y, th):
    """What a robot may claim from one image: slightly less than it can see, to absorb pose error."""
    return visible_cells(x, y, th, CAM_RANGE - 0.4, CAM_HALF - math.radians(2.5))


def pack(mask):
    return np.packbits(mask).tobytes().hex()


def unpack(text):
    return np.unpackbits(np.frombuffer(bytes.fromhex(text), np.uint8))[:N_CELLS].astype(bool)
