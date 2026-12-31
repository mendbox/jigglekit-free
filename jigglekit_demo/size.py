# SPDX-License-Identifier: GPL-3.0-or-later
"""Size slider prototype v2: grow a selected soft part about the centre of its base, and let the tissue around it
swell a little with a smooth falloff.

offsets(co, edges, sel, size, up) returns the (N,3) displacement to add to the rest positions (one shape key,
value 1 = Size 1). Size 0 = original, Size 1 = about twice the volume of the part.

How it works (nothing depends on mesh density or on any "density" value):
  * every connected part of the selection is scaled about a pivot near the centre of its base: the in-plane
    (width, height) components of the offset from the pivot grow with weight W, the forward component (the
    projection, measured along the direction base -> apex, only where it is positive) with weight Wm;
  * W = 1 on the part and falls to 0 over a distance L measured along the mesh surface (geodesic) from the part's
    border: long towards the armpit and the collarbone, short below (the rib cage stays), and a point must also be
    close in a straight line, so the arm and the back are never reached;
  * Wm falls faster (a short distance), so the chest wall beside the part is not pushed forward;
  * a small drop of the whole mass;
  * when two parts face each other (left / right) each pivot is moved towards the other, so the gap between them
    does not close.
Everything beyond the falloff distance is exactly 0.
"""
import heapq

import numpy as np

SIZE_REGION = 0.3  # Add Size Slider: a vertex belongs to the part from this bone weight on
GROW = 0.27       # linear growth at size 1: (1 + GROW) ** 3 is about 2.1 times the volume
DROP = 0.22       # downward shift at size 1, share of the part radius (times W)
FALL_SIDE = 1.1   # falloff length towards the armpit / collarbone / sternum, in part radii
FALL_DOWN = 0.9   # falloff length below the part, in part radii
FALL_FRONT = 0.9   # falloff length of the forward (projection) growth above and beside the part, in part radii
FALL_FRONT_DOWN = 0.45  # ... and below it (the fold under the part stays crisp)
FORWARD = 1.4     # the projection grows this much faster than the width (the mass bulges out more than it spreads)
RANGE = 0.35       # the slider's 1.0 is this much of the growth below: further up the shape is not good yet
WIDEN = 0.6        # the base of a paired part reaches this far towards the armpit, in part radii
SIDE = 0.2         # outer side (towards the armpit): swelling at size 1, in part radii
TAIL_WIDTH = 1.3   # half width of that swelling, in part radii
FLANK = 2.4        # the flank reaches this far from the part along the surface, in part radii
FILL_WIDTH = 1.7   # ... and of the zone whose hollows are filled
FILL_ROUNDS = 250
SHALLOW = 0.85    # a part that stands out less than this (in radii) hardly grows by scaling, e.g. under a shirt ...
DOME = 0.7        # ... so it also gets a rounded bulge: height at Size 1 in part radii, for a completely flat part
MEDIAL = 0.45     # pivot shift towards a neighbouring part, in part radii
SHEET = 3.0       # how far (in radii) another sheet of the mesh is looked for
CLEAR = 0.004     # keep this distance (metres) from another sheet
FACING = 4.0      # a neighbour counts when its centre is closer than this many radii


def _graph(n, edges):
    near = [[] for _ in range(n)]
    for i, j in edges.tolist():
        near[i].append(j)
        near[j].append(i)
    return near


def _parts(near, sel):
    seen = set()
    for start in np.flatnonzero(sel).tolist():
        if start in seen:
            continue
        seen.add(start)
        part, todo = [], [start]
        while todo:
            i = todo.pop()
            part.append(i)
            for j in near[i]:
                if sel[j] and j not in seen:
                    seen.add(j)
                    todo.append(j)
        yield part


def _lengths(co, near):
    """Edge lengths in the order of the neighbour lists, computed once."""
    return [np.linalg.norm(co[nb] - co[i], axis=1).tolist() if nb else [] for i, nb in enumerate(near)]


def _geodesic(co, near, sources, limit, nlen=None):
    """Distance along the mesh from the source vertices, only up to limit (inf beyond)."""
    dist = np.full(len(co), np.inf)
    heap = []
    for s in sources:
        dist[s] = 0.0
        heap.append((0.0, s))
    heapq.heapify(heap)
    while heap:
        d, i = heapq.heappop(heap)
        if d > dist[i] or d > limit:
            continue
        ln = nlen[i] if nlen is not None else None
        for k, j in enumerate(near[i]):
            nd = d + (ln[k] if ln is not None else float(np.linalg.norm(co[i] - co[j])))
            if nd < dist[j]:
                dist[j] = nd
                heapq.heappush(heap, (nd, j))
    return dist


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _neighbour_sum(v, a, b):
    """Per vertex, the sum of v over its mesh neighbours (bincount: several times faster than np.add.at)."""
    out = np.empty_like(v)
    for k in range(v.shape[1]):
        out[:, k] = np.bincount(a, weights=v[b, k], minlength=len(v)) + np.bincount(b, weights=v[a, k], minlength=len(v))
    return out


def _smooth_field(values, edges, rounds):
    """Average each row with its mesh neighbours, rounds times."""
    a, b = edges[:, 0], edges[:, 1]
    n = len(values)
    deg = np.maximum(np.bincount(np.concatenate((a, b)), minlength=n), 1)[:, None]
    v = np.array(values, dtype=np.float64)
    for _ in range(rounds):
        v = 0.5 * v + 0.5 * _neighbour_sum(v, a, b) / deg
    return v


def _fill(co, add, edges, normal, zone, rounds=FILL_ROUNDS):
    """Fill hollows of the grown surface inside zone: vertices only move outwards, until they are level with
    their neighbours, so the part runs into the body as one smooth surface."""
    out = _smooth_field(normal, edges, 30)
    out /= np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None]
    a, b = edges[:, 0], edges[:, 1]
    deg = np.maximum(np.bincount(np.concatenate((a, b)), minlength=len(co)), 1)[:, None]
    pos = co + add
    live = np.flatnonzero(zone > 0.0)         # only these move: work on them and their neighbours
    if not len(live):
        return add
    touch = (zone[a] > 0.0) | (zone[b] > 0.0)
    a, b = a[touch], b[touch]
    used = np.unique(np.concatenate((a, b, live)))
    local = np.full(len(co), -1)
    local[used] = np.arange(len(used))
    a, b = local[a], local[b]
    sub, deg, out, zone_ = pos[used], deg[used], out[used], zone[used]
    for _ in range(rounds):
        rise = np.maximum(((_neighbour_sum(sub, a, b) / deg - sub) * out).sum(axis=1), 0.0)
        sub = sub + (zone_ * rise)[:, None] * out
    pos[used] = sub
    return pos - co


def _normals(co, tris):
    t = np.asarray(tris, dtype=np.int64)
    f = np.cross(co[t[:, 1]] - co[t[:, 0]], co[t[:, 2]] - co[t[:, 0]])
    n = np.zeros_like(co)
    for k in range(3):
        np.add.at(n, t[:, k], f)
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]


def _widen(co, near, normal, sel, up, nlen):
    """A part of a mirrored pair runs on towards the armpit: its selection, usually drawn around the front, is
    extended outwards and upwards along the surface, so the growth gets a wide base instead of a ball."""
    parts = [np.array(p, dtype=np.int64) for p in _parts(near, sel)]
    parts = [p for p in parts if any(not sel[j] for i in p.tolist() for j in near[i])]     # no loose islands
    parts = sorted(parts, key=len, reverse=True)[:2]
    if len(parts) != 2:
        return sel
    centres = [co[p].mean(axis=0) for p in parts]
    out = sel.copy()
    for k, idx in enumerate(parts):
        border = [i for i in idx.tolist() if any(not sel[j] for j in near[i])]
        if not border:
            continue
        base = co[border].mean(axis=0)
        R = float(np.linalg.norm(co[border] - base, axis=1).mean())
        side = centres[k] - centres[1 - k]
        side = side / max(float(np.linalg.norm(side)), 1e-12)
        front = centres[k] - base
        front = front / max(float(np.linalg.norm(front)), 1e-12)
        towards = side + 0.8 * up
        towards = towards / np.linalg.norm(towards)
        limit = WIDEN * R * np.clip(0.35 + (co - centres[k]) @ towards / max(R, 1e-12), 0.0, 1.0)
        geo = _geodesic(co, near, border, WIDEN * R, nlen)
        out |= (geo <= limit) & (normal @ front > -0.35) & (normal @ side > -0.3) & (
            (co - centres[1 - k]) @ side > (centres[k] - centres[1 - k]) @ side * 0.5)
    if len(list(_parts(near, out))) != len(list(_parts(near, sel))):
        return sel          # the two sides would run into one another
    return out


def offsets(co, edges, sel, size, up=(0.0, 0.0, 1.0), grow=GROW, drop=DROP, tris=None):
    co = np.asarray(co, dtype=np.float64)
    sel = np.asarray(sel, dtype=bool)
    up = np.asarray(up, dtype=np.float64)
    up = up / np.linalg.norm(up)
    # unwelded seams (UV or material splits): copies at one spot count as one vertex, so the seam cannot tear
    _, first, back = np.unique(np.round(co, 5), axis=0, return_index=True, return_inverse=True)
    back = back.reshape(-1)
    sel = np.bincount(back, weights=sel) > 0
    co = co[first]
    edges = np.unique(np.sort(back[np.asarray(edges, dtype=np.int64)], axis=1), axis=0)
    near = _graph(len(co), edges[edges[:, 0] != edges[:, 1]])
    normal = _normals(co, back[np.asarray(tris, dtype=np.int64)]) if tris is not None and len(tris) else None

    nlen = _lengths(co, near)
    if normal is not None:
        sel = _widen(co, near, normal, sel, up, nlen)
    info = []
    for part in _parts(near, sel):
        border = [i for i in part if any(not sel[j] for j in near[i])]
        if not border:
            continue        # a loose piece with no base (nipple or clothing island): left where it is
        weight = np.array([np.mean([np.linalg.norm(co[i] - co[j]) for j in near[i]]) for i in border])
        base = (co[border] * weight[:, None]).sum(axis=0) / weight.sum()
        radius = float(np.average(np.linalg.norm(co[border] - base, axis=1), weights=weight))
        idx = np.array(part, dtype=np.int64)
        if radius <= 0.0 or len(border) == len(part):
            continue
        front = co[idx].mean(axis=0) - base
        front = front / max(np.linalg.norm(front), 1e-12)
        info.append(dict(idx=idx, border=border, base=base, radius=radius, front=front, centre=co[idx].mean(axis=0)))

    off = np.zeros_like(co)
    total = np.zeros(len(co))
    for a, p in enumerate(info):
        R = p['radius']
        pivot = p['base'].copy()
        outer = np.zeros(3)                # towards the armpit: away from the other side
        for b, q in enumerate(info):
            if a != b:
                gap = q['centre'] - p['centre']
                gap = gap - (gap @ p['front']) * p['front']
                if 1e-9 * R < np.linalg.norm(gap) < FACING * R:
                    pivot += MEDIAL * R * gap / np.linalg.norm(gap)
                    outer = -gap / np.linalg.norm(gap)
        reach = max(FALL_SIDE, FALL_DOWN) * R
        geo = _geodesic(co, near, p['border'], SHEET * R, nlen)
        # straight-line distance to the part (also tells where the surface wanders off to: arm, back)
        pts = co[p['idx']]
        eu = np.full(len(co), np.inf)
        lo, hi = pts.min(axis=0) - SHEET * R, pts.max(axis=0) + SHEET * R     # only the neighbourhood can matter
        cand = np.flatnonzero(((co >= lo) & (co <= hi)).all(axis=1))
        for k0 in range(0, len(cand), 512):
            kk = cand[k0:k0 + 512]
            eu[kk] = np.sqrt(((co[kk, None, :] - pts[None]) ** 2).sum(axis=2).min(axis=1))
        # a vertex that is close in a straight line but far along the surface lies on another sheet (the arm
        # next to the chest): it is left alone and keeps its distance from what grows
        sheet = (eu < SHEET * R) & (geo > 1.6 * eu + 0.25 * R * 0.1)
        sheet[p['idx']] = False
        # the flank up to the armpit belongs to the part, however far along the surface; the arm (further still,
        # or facing the body) does not
        flank = np.zeros(len(co), dtype=bool)
        if normal is not None and outer.any():
            flank = (geo <= FLANK * R) & (normal @ outer > -0.2)
        sheet[flank] = False
        dist = np.where(geo > np.where(flank, FLANK * R, reach), np.inf, np.maximum(geo, eu))
        dist[sheet] = np.inf
        below = _smooth((p['centre'] - co) @ up / (0.5 * R) + 0.5)     # 1 under the base level, 0 above it
        length = FALL_SIDE * R * (1.0 - below) + FALL_DOWN * R * below
        w = _smooth(1.0 - dist / length)
        wm = _smooth(1.0 - dist / ((FALL_FRONT * (1.0 - below) + FALL_FRONT_DOWN * below) * R))
        w[p['idx']] = 1.0
        wm[p['idx']] = 1.0
        v = co - pivot
        h = np.maximum((co - p['base']) @ p['front'], 0.0)
        flat = v - np.outer(v @ p['front'], p['front'])
        s = size * grow
        add = s * (w[:, None] * flat + FORWARD * (wm * h)[:, None] * p['front']) - up * (drop * R * size * w * wm)[:, None]
        if normal is not None:
            # outside the part the tissue slides along the surface (no bulging off it, no running into the arm);
            # the part itself, and the tissue right beside it, may also grow outwards
            keep = w[:, None]
            add = add - (1.0 - keep) * (add * normal).sum(axis=1)[:, None] * normal
        depth = float(((pts - p['base']) @ p['front']).max())
        short = min(max(1.0 - depth / (SHALLOW * R), 0.0), 1.0)
        if short > 0.0:
            rel = co - p['base']
            rho = np.linalg.norm(rel - np.outer(rel @ p['front'], p['front']), axis=1)
            dome = wm * _smooth(1.0 - rho / (1.15 * R))
            add = add + (size * short * DOME * R / RANGE * dome)[:, None] * p['front']
        if outer.any():
            # the part runs on into the armpit: a wide lobe from its outer side up and back to the armpit
            A = p['centre'] + 0.7 * R * outer
            B = p['base'] + 1.2 * R * outer + 1.3 * R * up
            t = np.clip((co - A) @ (B - A) / max(float((B - A) @ (B - A)), 1e-12), 0.0, 1.0)
            tail = _smooth(1.0 - np.linalg.norm(co - A - t[:, None] * (B - A), axis=1) / (TAIL_WIDTH * R))
            tail[sheet | ~np.isfinite(dist)] = 0.0
            tail = _smooth_field(tail[:, None], edges, 10)[:, 0]
            tail[sheet | ~np.isfinite(dist)] = 0.0
            out = outer + p['front']
            out /= np.linalg.norm(out)
            add = add + (size * SIDE * R * tail)[:, None] * out
            w = np.maximum(w, tail)
            if normal is not None:
                zone = _smooth(1.6 * (1.0 - np.linalg.norm(co - A - t[:, None] * (B - A), axis=1) / (FILL_WIDTH * R)))
                zone *= _smooth(((co - p['centre']) @ outer) / R + 0.6)        # not towards the other side
                zone[sheet | ~np.isfinite(dist)] = 0.0
                add = _fill(co, add, edges, normal, zone * min(size, 1.0))
                w = np.maximum(w, zone)
        if sheet.any() and size > 0:
            # shrink the growth where it would run into the other sheet, smoothly
            mv = np.linalg.norm(add, axis=1)
            live = np.flatnonzero(mv > 1e-9)
            obst = co[sheet]
            reach_c = float(mv.max()) + CLEAR
            m_ok = ((obst >= co[live].min(axis=0) - reach_c) & (obst <= co[live].max(axis=0) + reach_c)).all(axis=1)
            obst = obst[m_ok] if m_ok.any() else obst[:1]
            clear = np.full(len(co), np.inf)
            for k0 in range(0, len(live), 256):
                kk = live[k0:k0 + 256]
                clear[kk] = np.sqrt(((co[kk, None, :] - obst[None]) ** 2).sum(axis=2).min(axis=1))
            f0 = np.ones(len(co))
            f0[live] = np.clip((clear[live] - CLEAR) / mv[live], 0.0, 1.0)
            f = f0.copy()
            a_, b_ = edges[:, 0], edges[:, 1]
            deg = np.bincount(np.concatenate((a_, b_)), minlength=len(co)).astype(np.float64)
            on = np.zeros(len(co), dtype=bool)
            on[live] = True
            on &= deg > 0
            for _ in range(12):
                sm = np.bincount(a_, weights=f[b_], minlength=len(co)) + np.bincount(b_, weights=f[a_], minlength=len(co))
                f = np.minimum(np.where(on, 0.5 * f + 0.5 * sm / np.maximum(deg, 1.0), f), f0)
            add *= f[:, None]
            w = w * f
        off += add
        total += w
    # where the falloffs of two parts overlap (the sternum) they average instead of adding up
    off /= np.maximum(total, 1.0)[:, None]
    return off[back]


grow = offsets



# ------------------------------------------------------------------------------------------ shape key in Blender

KEY_PREFIX = "JK Size "


def build_key(ob, arm, sel, name, up=(0.0, 0.0, 1.0)):
    """Shape key `name` on mesh object `ob` that holds the growth at Size 1. sel: bool per vertex (both sides).
    Returns the key name, or None when nothing would move."""
    me = ob.data
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(np.float64)
    M = np.array(arm.matrix_world.inverted() @ ob.matrix_world)
    A = co @ M[:3, :3].T + M[:3, 3]
    ed = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", ed)
    me.calc_loop_triangles()
    tr = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
    me.loop_triangles.foreach_get("vertices", tr)
    d = RANGE * offsets(A, ed.reshape(-1, 2), sel, 1.0, up=up, tris=tr.reshape(-1, 3))
    if not np.isfinite(d).all() or not np.any(np.abs(d) > 1e-9):
        return None
    dl = d @ np.linalg.inv(M[:3, :3]).T          # armature space -> mesh local
    made_basis = me.shape_keys is None
    if made_basis:
        ob.shape_key_add(name="Basis", from_mix=False)
    key = None
    try:
        key = ob.shape_key_add(name=name, from_mix=False)
        base = np.empty(n * 3, dtype=np.float32)
        key.relative_key.data.foreach_get("co", base)
        key.data.foreach_set("co", (base.reshape(-1, 3) + dl).astype(np.float32).reshape(-1))
        key.value = 0.0
        key.slider_min, key.slider_max = 0.0, 1.0
    except Exception:
        if key is not None:
            ob.shape_key_remove(key)
        if made_basis and me.shape_keys is not None:
            ob.shape_key_clear()
        raise
    ob["jk_size_basis"] = ob.get("jk_size_basis", 0) or made_basis     # the Basis was ours: it goes with the last key
    return key.name


def set_value(ob, key_name, value):
    if ob is None:
        return False
    keys = ob.data.shape_keys
    kb = keys.key_blocks.get(key_name) if keys is not None else None
    if kb is not None:
        kb.value = float(value)
        return True
    return False


def has_key(ob, key_name):
    keys = ob.data.shape_keys if ob is not None else None
    return keys is not None and key_name in keys.key_blocks


def remove_key(ob, key_name):
    keys = ob.data.shape_keys
    kb = keys.key_blocks.get(key_name) if keys is not None else None
    if kb is not None:
        ob.shape_key_remove(kb)
    keys = ob.data.shape_keys
    if keys is not None and len(keys.key_blocks) == 1 and ob.get("jk_size_basis"):
        ob.shape_key_clear()          # only the Basis that Create added is left
    if ob.data.shape_keys is None and "jk_size_basis" in ob:
        del ob["jk_size_basis"]
