"""Path planning and survey viewpoints. Ordinary code: the LLM picks goals, not wheel speeds."""
import functools
import heapq
import math
import numpy as np
from . import fieldmap as fm

G = 0.5
GX = int((fm.FENCE[2] - fm.FENCE[0]) / G) + 1
GY = int((fm.FENCE[3] - fm.FENCE[1]) / G) + 1
CLEAR = 0.55
_gx = fm.FENCE[0] + np.arange(GX) * G
_gy = fm.FENCE[1] + np.arange(GY) * G


@functools.cache
def _static(name):
    g = np.zeros((GX, GY), bool)
    for r in fm.SOLIDS:
        g |= ((_gx[:, None] > r[0] - CLEAR) & (_gx[:, None] < r[2] + CLEAR)
              & (_gy[None, :] > r[1] - CLEAR) & (_gy[None, :] < r[3] + CLEAR))
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = True
    return g


def static():
    """Where no robot can drive on the current map."""
    return _static(fm.MAP)


def blocked_grid(discs):
    g = static().copy()
    for x, y, r in discs:
        g |= (_gx[:, None] - x) ** 2 + (_gy[None, :] - y) ** 2 < r * r
    return g


def _cell(x, y):
    return (min(GX - 1, max(0, round((x - fm.FENCE[0]) / G))), min(GY - 1, max(0, round((y - fm.FENCE[1]) / G))))


def _free_line(g, a, b):
    n = int(max(abs(a[0] - b[0]), abs(a[1] - b[1])) * 2) + 1
    xs = np.rint(np.linspace(a[0], b[0], n)).astype(int)
    ys = np.rint(np.linspace(a[1], b[1], n)).astype(int)
    return not g[xs, ys].any()


def _nearest_free(g, c):
    if not g[c]:
        return c
    xs, ys = np.nonzero(~g)
    k = int(np.argmin((xs - c[0]) ** 2 + (ys - c[1]) ** 2))
    return int(xs[k]), int(ys[k])


def plan(start, goal, discs):
    """Waypoints from start to goal around obstacles, or None. Discs are (x, y, radius)."""
    # Something already closer than its safety radius must not trap the planner, but must not be driven through.
    discs = [(x, y, min(r, max(0.0, math.hypot(x - start[0], y - start[1]) - G))) for x, y, r in discs]
    g = blocked_grid(discs)
    a, want = _nearest_free(g, _cell(*start[:2])), _cell(*goal[:2])
    b = _nearest_free(g, want)
    end = goal if b == want else (float(_gx[b[0]]), float(_gy[b[1]]))
    if _free_line(g, a, b):
        return [end]
    best, came, heap = {a: 0.0}, {}, [(0.0, a)]
    while heap:
        _, c = heapq.heappop(heap)
        if c == b:
            break
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                n = (c[0] + dx, c[1] + dy)
                if (dx or dy) and not g[n]:
                    cost = best[c] + math.hypot(dx, dy)
                    if cost < best.get(n, 1e9):
                        best[n], came[n] = cost, c
                        heapq.heappush(heap, (cost + math.hypot(n[0] - b[0], n[1] - b[1]), n))
    if b not in came:
        return None
    cells = [b]
    while cells[-1] != a:
        cells.append(came[cells[-1]])
    cells.reverse()
    out, i = [], 0
    while i < len(cells) - 1:
        j = len(cells) - 1
        while j > i + 1 and not _free_line(g, cells[i], cells[j]):
            j -= 1
        out.append((float(_gx[cells[j][0]]), float(_gy[cells[j][1]])))
        i = j
    out[-1] = end
    return out


def length(start, way):
    points = [tuple(start[:2])] + list(way)
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def distance(a, b):
    """How far it is to drive from a to b. On the open field that is close to the straight line, so the search is skipped."""
    if not fm.MOUNTAINS:
        return math.dist(a[:2], b[:2])
    return length(a, plan(a, b, []) or [b])


def on_mountain(x, y):
    return any(fm.inside(r, x, y, 0.3) for r in fm.MOUNTAINS)


GIVE_WAY = 1.3


def give_way(pose, target, robots):
    """The direction to drive in. Normally straight to the target, but around a robot that is close and in the way.

    Every robot keeps the other on its left, so two that meet head-on pass each other instead of both stopping.
    """
    x, y = pose[:2]
    go = math.atan2(target[1] - y, target[0] - x)
    for ox, oy in sorted(robots, key=lambda o: math.hypot(o[0] - x, o[1] - y)):
        d, to = math.hypot(ox - x, oy - y), math.atan2(oy - y, ox - x)
        off = abs(fm.wrap(to - go))
        if d > GIVE_WAY or off > math.pi / 2 or d * math.sin(off) > GIVE_WAY - 0.15:
            continue
        out = math.pi / 2 + min(0.7, max(0.0, 2 * (GIVE_WAY - 0.1 - d)))    # sideways, and outward when too close
        for turn in (to - out, to + out):
            if not static()[_cell(x + 0.7 * math.cos(turn), y + 0.7 * math.sin(turn))]:
                return fm.wrap(turn)
    return go


BAND = 2.55


def lanes(section, need, pose):
    """Back-and-forth passes that image the cells still needed in a section."""
    out, x0 = [], (section - 1) * fm.SECTION_W
    order = [x0 + fm.SECTION_W * (k + 0.5) / 3 for k in range(3)]
    if abs(pose[0] - order[2]) < abs(pose[0] - order[0]):
        order.reverse()
    y = pose[1]
    # A wall across the lanes splits the section: finish the side the robot is on before the long way round.
    walls = [r for r in fm.MOUNTAINS if all(r[0] < lx < r[2] for lx in order)]
    sides = [(0.0, fm.H)] if not walls else [(0.0, walls[0][1] - 0.6), (walls[0][3] + 0.6, fm.H)]
    if walls and pose[0] >= x0 and pose[0] <= x0 + fm.SECTION_W and pose[1] > walls[0][1]:
        sides.reverse()
    for (lo, hi), lx in ((s, lx) for s in sides for lx in order):
        ys = fm.CY[need & (np.abs(fm.CX - lx) <= BAND) & (fm.CELL_SECTION == section) & (fm.CY > lo - 0.6) & (fm.CY < hi + 0.6)]
        if len(ys) < 4:
            continue
        a, b = float(ys.min()), float(ys.max())
        north = ((max(a - 2.7, lo + 0.6 * (lo == 0))), min(b - 3.5, fm.H - 1.2))
        south = ((min(b + 2.7, hi - 0.6 * (hi == fm.H))), max(a + 3.5, 1.2))
        s, e = north if abs(y - north[0]) <= abs(y - south[0]) else south
        if (e - s) * (1 if s == north[0] else -1) < 0.3:
            continue
        out += [(lx, s), (lx, e)]
        y = e
    return out


def viewpoint(need_idx, pose, blocked):
    """The nearby pose that images the most still-needed cells. Used to close gaps."""
    d = np.hypot(fm.CX[need_idx] - pose[0], fm.CY[need_idx] - pose[1])
    c = need_idx[int(np.argmin(d))]
    cx, cy = float(fm.CX[c]), float(fm.CY[c])
    need = np.zeros(fm.N_CELLS, bool)
    need[need_idx] = True
    best = None
    for k in range(16):
        a = k * math.pi / 8
        for r in (3.2, 4.6):
            x, y = cx + r * math.cos(a), cy + r * math.sin(a)
            if not fm.in_fence(x, y, 0.8) or blocked[_cell(x, y)]:
                continue
            th = math.atan2(cy - y, cx - x)
            seen = fm.credit_cells(x, y, th)
            if c not in seen:
                continue
            score = need[seen].sum() - 0.8 * math.hypot(x - pose[0], y - pose[1])
            if best is None or score > best[0]:
                best = (score, x, y, th)
    return (best[1:] if best else None), int(c)
