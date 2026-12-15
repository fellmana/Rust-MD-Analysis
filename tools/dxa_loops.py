#!/usr/bin/env python3
"""The census's defects inside the dislocation loops a dislocation
extraction found, against each loop's content (design §16.8a).

A dislocation loop of Burgers vector b bounding a planar area A (vector,
by the line's sense) holds n = b.A / Omega atoms of extra plane (n > 0,
interstitial type) or missing plane (n < 0, vacancy type), with Omega the
atomic volume. An OVITO DXA `.ca` file (version 6) gives each line's
points and its Burgers vector in its cluster's lattice; the lines are
joined where their ends meet (wrapped into the box) into networks, each
unwrapped round the periodic box. A network whose every end is joined is
closed and its content does not depend on the origin; for an open one
(ends at a free surface or where the extraction stopped) the free ends are
closed through their centroid, which is a guess.

Each planar network (thickness under max(3 A, 8 % of its radius)) is a
disc: the census's interstitials and vacancies within 3 A of its plane,
inside its outline's convex hull, are counted against its content, and the
fraction recovered is printed by loop radius: what the census found of
interstitial-type loops as interstitials, and of vacancy-type loops as
vacancies. Non-planar networks (tangles) are summed apart; their content
is printed but not scored.

The content is meaningful only where each cluster's orientation is a
scaled rotation (one grain per cluster). A cluster spanning several grains
(as DXA may report a polycrystal) has an orientation averaged over them,
sheared by several per cent, so its lines' Burgers vectors are only
approximate; such lines are skipped, unless `--grains` gives the census's
own per-grain lattices (`grains.csv`, its t_* columns): each loop's
Burgers vectors are then snapped to the nearest lattice vector of the
grain its defects lie in (BCC: integer or all half-integer cell
coordinates; FCC: half-integer pairs), and refused when none is within a
quarter of a cell.

Usage:
  tools/dxa_loops.py FRAME.ca DEFECTS_DIR [--by-grain] [--grains GRAINS.csv]

DEFECTS_DIR holds the census's `interstitials.xyz` and `vacancies.xyz`
(as `rmda defects --out` writes them, one frame); `--by-grain` also prints
the recovery per grain (the majority grain of the defects in each disc).
Needs numpy and scipy.
"""

from __future__ import annotations

import argparse
import re
from collections import deque, Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree, Delaunay

# Atoms per conventional cubic cell, by OVITO structure id.
ATOMS_PER_CELL = {1: 4, 3: 2, 4: 8}  # fcc, bcc, cubic diamond


def parse_ca(path):
    """Cell (rows), origin, clusters {id: (structure, orientation, size)}
    and dislocations [(b_local, cluster, points)]."""
    lines = Path(path).read_text().split('\n')
    if not lines[0].startswith('CA_FILE_VERSION 6'):
        raise SystemExit(f'{path}: not a version 6 .ca file')
    i = 0
    clusters, disl = {}, []
    cell = origin = None
    while i < len(lines):
        t = lines[i].split()
        if not t:
            i += 1
            continue
        k = t[0]
        if k == 'SIMULATION_CELL_ORIGIN':
            origin = np.array(list(map(float, t[1:4])))
        elif k == 'SIMULATION_CELL_MATRIX':
            cell = np.array([list(map(float, lines[i + j].split())) for j in (1, 2, 3)])
            i += 3
        elif k == 'CLUSTER' and len(t) == 2:
            cid, st, o, size = int(t[1]), None, None, 0
            while lines[i].split()[0] != 'END_CLUSTER':
                u = lines[i].split()
                if u[0] == 'CLUSTER_STRUCTURE':
                    st = int(u[1])
                elif u[0] == 'CLUSTER_ORIENTATION':
                    o = np.array([list(map(float, lines[i + j].split())) for j in (1, 2, 3)])
                    i += 3
                elif u[0] == 'CLUSTER_SIZE':
                    size = int(u[1])
                i += 1
            clusters[cid] = (st, o, size)
        elif k == 'DISLOCATIONS':
            i += 1
            for _ in range(int(t[1])):
                b = np.array(list(map(float, lines[i + 1].split())))
                c, m = int(lines[i + 2]), int(lines[i + 3])
                pts = np.array([list(map(float, lines[i + 4 + j].split())) for j in range(m)])
                disl.append((b, c, pts))
                i += 4 + m
            continue
        i += 1
    if cell is None or origin is None:
        raise SystemExit(f'{path}: no simulation cell')
    if np.abs(cell - np.diag(np.diag(cell))).max() > 1e-6:
        raise SystemExit(f'{path}: only orthorhombic cells are handled')
    return np.diag(cell), origin, clusters, disl


def cluster_omega(cl):
    """Atomic volume of a cluster, or None where its orientation is not a
    scaled rotation or its structure is not cubic."""
    st, o, _ = cl
    if o is None or st not in ATOMS_PER_CELL:
        return None
    g = o.T @ o
    a2 = np.trace(g) / 3
    if np.abs(g - a2 * np.eye(3)).max() > 1e-3 * a2:
        return None
    return a2 ** 1.5 / ATOMS_PER_CELL[st]


def networks(box, origin, clusters, disl):
    """Lines joined at shared ends into networks, unwrapped."""
    n = len(disl)
    omega = {c: cluster_omega(v) for c, v in clusters.items()}
    B = [clusters[c][1] @ b if clusters[c][1] is not None else np.zeros(3) for b, c, _ in disl]
    P = [p for _, _, p in disl]

    def key(x):
        f = (x - origin) / box
        f -= np.floor(f)
        return tuple(np.round(f * box, 2) % np.round(box, 2))

    groups = {}
    for s in range(n):
        p = P[s]
        if np.linalg.norm(p[-1] - p[0]) < 1e-6:
            continue
        for e, x in ((0, p[0]), (1, p[-1])):
            groups.setdefault(key(x), []).append((s, e))
    nodes = list(groups.values())
    node_of = {m: i for i, g in enumerate(nodes) for m in g}
    end = lambda s, e: P[s][0 if e == 0 else -1]
    shift = [None] * n
    comp = [-1] * n
    members = []
    for s0 in range(n):
        if comp[s0] >= 0:
            continue
        c = len(members)
        members.append([])
        shift[s0], comp[s0] = np.zeros(3), c
        q = deque([s0])
        while q:
            s = q.popleft()
            members[c].append(s)
            for e in (0, 1):
                if (s, e) not in node_of:
                    continue
                here = end(s, e) + shift[s]
                for t, f in nodes[node_of[(s, e)]]:
                    if comp[t] < 0:
                        comp[t] = c
                        shift[t] = np.round((here - end(t, f)) / box) * box
                        q.append(t)
    out = []
    for segs in members:
        pts = [P[s] + shift[s] for s in segs]
        free = [end(s, e) + shift[s] for s in segs for e in (0, 1)
                if (s, e) in node_of and len(nodes[node_of[(s, e)]]) == 1]
        o = np.mean(free, axis=0) if free else np.zeros(3)
        # Each line's area vector about the closing origin.
        areas = [0.5 * np.cross((p - o)[:-1], (p - o)[1:]).sum(0) for p in pts]
        out.append(dict(pts=np.vstack(pts), closed=not free,
                        b=[B[s] for s in segs], area=areas,
                        omega=[omega[disl[s][1]] for s in segs],
                        structure=Counter(clusters[disl[s][1]][0] for s in segs).most_common(1)[0][0]))
    return out


def content(net):
    """Content from the clusters' own lattices, or None."""
    if any(w is None for w in net['omega']):
        return None
    return float(sum(b @ a / w for b, a, w in zip(net['b'], net['area'], net['omega'])))


def snapped_content(net, t):
    """Content with each Burgers vector snapped to a lattice vector of the
    grain lattice `t` (columns: cell vectors), or None."""
    st = net['structure']
    if st not in (1, 3):
        return None
    tinv = np.linalg.inv(t)
    omega = abs(np.linalg.det(t)) / ATOMS_PER_CELL[st]
    n = 0.0
    for b, a in zip(net['b'], net['area']):
        f = tinv @ b
        if st == 3:  # bcc: integer, or all half-integer
            cands = [np.round(f), np.floor(f) + 0.5]
        else:  # fcc: integer coordinates summing to even, in halves
            h = np.round(2 * f)
            cands = [h / 2] if int(h.sum()) % 2 == 0 else []
        best = min(cands, key=lambda c: np.linalg.norm(t @ (f - c)), default=None)
        if best is None or np.linalg.norm(t @ (f - best)) > 0.25 * np.linalg.norm(t[:, 0]):
            return None
        n += (t @ best) @ a / omega
    return float(n)


def read_grains(path):
    import csv
    out = {}
    for r in csv.DictReader(open(path)):
        keys = ['t_xx', 't_xy', 't_xz', 't_yx', 't_yy', 't_yz', 't_zx', 't_zy', 't_zz']
        if all(r.get(k) not in (None, '') for k in keys):
            out[int(r['grain'])] = np.array([float(r[k]) for k in keys]).reshape(3, 3)
    return out


def read_defects(path):
    """Positions and grain column of an rmda defect file (extended XYZ)."""
    with open(path) as f:
        f.readline()
        head = f.readline()
    props = re.search(r'Properties=(\S+)', head).group(1).split(':')
    col, names = 0, {}
    for k in range(0, len(props), 3):
        names[props[k]] = col
        col += int(props[k + 2])
    use = [names['pos'], names['pos'] + 1, names['pos'] + 2]
    if 'grain' in names:
        use.append(names['grain'])
    a = np.loadtxt(path, skiprows=2, usecols=use, ndmin=2)
    grain = a[:, 3].astype(int) if a.shape[1] > 3 else np.zeros(len(a), int)
    return a[:, :3], grain


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('ca', type=Path)
    ap.add_argument('defects', type=Path)
    ap.add_argument('--by-grain', action='store_true')
    ap.add_argument('--grains', type=Path, default=None,
                    help="the census's grains.csv: snap Burgers vectors to each grain's lattice")
    args = ap.parse_args(argv)

    box, origin, clusters, disl = parse_ca(args.ca)
    bad = [c for c, v in clusters.items() if v[2] > 0 and cluster_omega(v) is None and v[1] is not None]
    nets = networks(box, origin, clusters, disl)
    grain_t = read_grains(args.grains) if args.grains else {}
    print(f'{args.ca.name}: {len(disl)} lines, {len(nets)} networks')
    if bad and not grain_t:
        big = sorted(bad, key=lambda c: -clusters[c][2])[:5]
        print(f'  clusters whose orientation is not one lattice (several grains?): {len(bad)}, '
              f'largest {[(c, clusters[c][2]) for c in big]}; their lines are not scored')
    wrap = lambda x: (x - origin) % box
    trees, grains = [], []
    for name in ('interstitials', 'vacancies'):
        x, g = read_defects(args.defects / f'{name}.xyz')
        trees.append(cKDTree(wrap(x), boxsize=box))
        grains.append(g)
    rows = []  # radius, content, I in disc, V in disc, planar, grain
    tangled = [0, 0.0]
    unscored = 0  # planar loops with no grain or no Burgers vector on its lattice
    for net in nets:
        p = net['pts']
        n0 = content(net)
        if (n0 is None and not grain_t) or len(p) < 4:
            continue
        c = p.mean(0)
        q = p - c
        w, vec = np.linalg.eigh(q.T @ q / len(q))
        thick, rad = np.sqrt(max(w[0], 0.0)), np.linalg.norm(q, axis=1).max()
        if rad < 6.0:
            continue
        if thick >= max(3.0, 0.08 * rad):
            if n0 is not None:
                tangled[0] += 1
                tangled[1] += n0
            continue
        normal, e1, e2 = vec[:, 0], vec[:, 2], vec[:, 1]
        try:
            hull = Delaunay(np.c_[q @ e1, q @ e2])
        except Exception:
            continue
        cw = wrap(c[None])[0]
        counts, gr = [], []
        for t, g in zip(trees, grains):
            idx = np.array(t.query_ball_point(cw, rad + 3.0), dtype=int)
            if len(idx) == 0:
                counts.append(0)
                continue
            d = t.data[idx] - cw
            d -= box * np.round(d / box)
            inside = (np.abs(d @ normal) < 3.0 + thick) & (hull.find_simplex(np.c_[d @ e1, d @ e2]) >= 0)
            counts.append(int(inside.sum()))
            gr.extend(g[idx[inside]].tolist())
        grain = Counter(gr).most_common(1)[0][0] if gr else None
        if grain_t:
            if grain not in grain_t:
                unscored += 1
                continue
            n_ = snapped_content(net, grain_t[grain])
        else:
            n_ = n0
        if n_ is None:
            unscored += 1
            continue
        rows.append((rad, n_, counts[0], counts[1], grain))

    def table(sel, label):
        print(label)
        print('  radius (A)   loops   interstitial-type: DXA  found     vacancy-type: DXA  found')
        for lo, hi in ((6, 30), (30, 60), (60, 120), (120, 1e9)):
            r = [x for x in sel if lo <= x[0] < hi]
            ii = [x for x in r if x[1] > 20]
            vv = [x for x in r if x[1] < -20]
            ci, fi = sum(x[1] for x in ii), sum(x[2] for x in ii)
            cv, fv = -sum(x[1] for x in vv), sum(x[3] for x in vv)
            pct = lambda f, c: f'{100 * f / c:5.0f} %' if c else '     -'
            hi_s = f'{hi:.0f}' if hi < 1e9 else ''
            print(f'  {lo:4d}-{hi_s:<5} {len(r):7d}   {ci:20.0f} {pct(fi, ci)}   {cv:16.0f} {pct(fv, cv)}')

    table(rows, 'planar loops: content the census found inside each disc')
    if grain_t:
        print(f'planar loops not scored (no defects inside, or no lattice vector near a line\'s Burgers vector): {unscored}')
    print(f'non-planar networks: {tangled[0]}, content {tangled[1]:.0f} (not scored)')
    if args.by_grain:
        for g in sorted({x[4] for x in rows if x[4] is not None}):
            table([x for x in rows if x[4] == g], f'grain {g}:')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
