#!/usr/bin/env python3
"""Polycrystal ground truth for the defect census (design §16.8a).

A periodic box of `--grains` Voronoi grains, each carved from its own
`gen_ground_truth.py` block (its own seed, randomly rotated), so every grain
holds loops, voids, vacancies, divacancies and dumbbells whose content is
known by construction. Atoms of two grains closer than `--min-gap` bonds at
a boundary are thinned (the higher grain's go), as an unrelaxed Voronoi
polycrystal is built.

Truth: every feature of every grain, with its centre and normal rotated into
the box. A feature whose sphere (radius + 3 bonds) is not wholly inside its
grain's Voronoi cell is cut by a boundary, its content unknown, and marked
`excluded`: `eval_ground_truth.py` scores neither it nor the defects found
on it, and reports the defects in the census's boundary class apart from
the spurious interior ones.

With `--misorient DEG`, every odd grain takes the orientation of the grain
before it turned by DEG about a random axis, so the pair meets at a
low-angle boundary (sharp and unrelaxed, as every boundary here is): a test
of whether segmentation tells two grains a few degrees apart from one.

Usage:
  tools/gen_poly_ground_truth.py OUT.xyz --grains 6 --box 160 --seed 1 \\
      -- --loops 6 --voids 2 --vacancies 20 --divacancies 6 --dumbbells 10 \\
         --close 6 --sigma 0
Arguments after `--` go to every grain's `gen_ground_truth.py` (not --cells,
--seed, --periodic, --sigma: those are set here).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def min_image(d: np.ndarray, box: np.ndarray) -> np.ndarray:
    return d - box * np.round(d / box)


def read_block(path: Path):
    lines = path.read_text().splitlines()
    n = int(lines[0])
    rows = [l.split() for l in lines[2 : 2 + n]]
    species = [r[0] for r in rows]
    pos = np.array([[float(r[1]), float(r[2]), float(r[3])] for r in rows])
    owner = np.array([int(r[5]) if len(r) > 5 else -1 for r in rows])
    return species, pos, owner


def cell_depth(x: np.ndarray, g: int, seeds: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Distance of points `x` (in grain g's cell) to the nearest face of that
    Voronoi cell (periodic): min over the other seeds' images of the
    distance to the bisecting plane."""
    out = np.full(len(x), np.inf)
    sg = seeds[g]
    for h in range(len(seeds)):
        for img in np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).T.reshape(-1, 3):
            if h == g and not img.any():
                continue
            sh = seeds[h] + img * box
            # the image of sh nearest sg matters; others are farther
            n = sh - sg
            ln = np.linalg.norm(n)
            if ln == 0:
                continue
            n /= ln
            mid = (sh + sg) / 2
            dx = min_image(x - sg, box) + sg
            out = np.minimum(out, (mid - dx) @ n)
    return out


def main(argv=None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if "--" in argv:
        k = argv.index("--")
        argv, passthrough = argv[:k], argv[k + 1 :]
    else:
        passthrough = []
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--grains", type=int, default=6)
    ap.add_argument("--box", type=float, default=160.0, help="cubic periodic box edge, A")
    ap.add_argument("--structure", default="bcc")
    ap.add_argument("--sigma", type=float, default=0.05, help="thermal noise, A (added after carving)")
    ap.add_argument("--min-gap", type=float, default=0.7, help="thin boundary atoms closer than this, bonds")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--layout", choices=["random", "bcc", "fcc"], default="random",
                    help="seeds at random, or on the sites of a BCC (2 grains) or FCC (4 grains) "
                         "cell, jittered by --jitter: large cells with room for features")
    ap.add_argument("--jitter", type=float, default=10.0, help="seed jitter for bcc/fcc layouts, A")
    ap.add_argument("--threading", type=int, default=0,
                    help="large loops per grain whose rim passes through the grain's seed, of "
                         "the grain's own size: cut by its boundaries, the rim is a dislocation "
                         "line threading the grain. Their content inside the grain, more than 3 "
                         "bonds from its boundary, is the truth (`clip`)")
    ap.add_argument("--misorient", type=float, default=0.0,
                    help="degrees: each odd grain is the grain before it turned by this about a "
                         "random axis (a low-angle boundary between them)")
    args = ap.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    box = np.full(3, args.box)
    if args.layout == "random":
        seeds = rng.uniform(0, args.box, size=(args.grains, 3))
    else:
        frac = ([[0, 0, 0], [0.5, 0.5, 0.5]] if args.layout == "bcc"
                else [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
        args.grains = len(frac)
        seeds = np.mod(np.array(frac) * args.box + 0.25 * args.box
                       + rng.normal(scale=args.jitter, size=(len(frac), 3)), args.box)

    # Each cell's reach from its seed, on a grid: the block must cover it.
    gx = (np.arange(24) + 0.5) / 24 * args.box
    grid = np.array(np.meshgrid(gx, gx, gx)).T.reshape(-1, 3)
    tree = cKDTree(seeds, boxsize=args.box)
    _, owner = tree.query(grid)
    reach = np.zeros(args.grains)
    for g in range(args.grains):
        d = np.linalg.norm(min_image(grid[owner == g] - seeds[g], box), axis=1)
        reach[g] = d.max() if len(d) else 0.0

    rots = []
    for g in range(args.grains):
        if args.misorient and g % 2 == 1:
            ax = rng.normal(size=3)
            ax /= np.linalg.norm(ax)
            t = math.radians(args.misorient)
            k = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            turn = np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * k @ k
            rots.append(turn @ rots[g - 1])
        else:
            rots.append(random_rotation(rng))
    all_pos, all_spec, all_grain, feats = [], [], [], []
    nn = None
    meta0 = None
    with tempfile.TemporaryDirectory() as tmp:
        for g in range(args.grains):
            blk = Path(tmp) / f"g{g}.xyz"
            # Cells to cover a sphere of the cell's reach (+ a margin of 2 cells).
            a_guess = 3.6 if args.structure == "fcc" else 3.2
            cells = int(math.ceil((2 * reach[g] + 12) / a_guess)) + 2
            # Features within the cell's inscribed sphere (the seed's distance
            # to its nearest bisecting plane), less a margin.
            inr = min(np.linalg.norm(min_image(seeds[h] - seeds[g], box)) / 2
                      for h in range(args.grains) if h != g)
            cmd = [sys.executable, str(HERE / "gen_ground_truth.py"), str(blk), "--structure", args.structure,
                   "--cells", str(cells), "--seed", str(args.seed * 1000 + g), "--sigma", "0",
                   "--within", f"{max(inr - 6.0, 10.0):.2f}", *passthrough]
            if args.threading:
                cmd += ["--through", str(args.threading), "--through-radius", f"{inr:.2f}", "--owner"]
            p = subprocess.run(cmd, capture_output=True, text=True)
            if p.returncode != 0:
                sys.stderr.write(p.stderr)
                return 1
            truth = json.loads(blk.with_suffix(".truth.json").read_text())
            meta0 = meta0 or truth
            nn = truth["nn"]
            spec, pos, owner = read_block(blk)
            centre = truth["offset"] + np.array(truth["lengths"]) / 2
            rot = rots[g]
            rel = (pos - centre) @ rot.T
            p_box = np.mod(rel + seeds[g], box)
            _, own = tree.query(p_box)
            # A block wider than the box wraps onto itself: keep an atom only
            # where the seed itself, not one of its periodic images, is the
            # nearest (each point of the cell is then taken once).
            keep = (own == g) & np.all(np.abs(rel) < box / 2, axis=1)
            all_pos.append(p_box[keep])
            all_spec += [s for s, k in zip(spec, keep) if k]
            all_grain.append(np.full(keep.sum(), g))
            depth_atoms = None
            for fi, f in enumerate(truth["features"]):
                if f.get("through"):
                    # Content inside this grain, deeper than 3 bonds.
                    if depth_atoms is None:
                        depth_atoms = cell_depth(p_box[keep], g, seeds, box)
                    if f["kind"] == "interstitial_loop":
                        n_in = int(((owner[keep] == fi) & (depth_atoms > 3 * nn)).sum())
                        f = dict(f, interstitials=n_in)
                    else:
                        q = np.array(f.get("removed", np.zeros((0, 3)))).reshape(-1, 3)
                        qrel = (q - centre) @ rot.T
                        qb = np.mod(qrel + seeds[g], box)
                        ok = (tree.query(qb)[1] == g) & np.all(np.abs(qrel) < box / 2, axis=1)
                        n_in = int((ok & (cell_depth(qb, g, seeds, box) > 3 * nn)).sum())
                        f = dict(f, vacancies=n_in)
                    f.pop("removed", None)
                    crel = (np.array(f["centre"]) - centre) @ rot.T
                    feats.append(dict(f, centre=np.mod(crel + seeds[g], box).tolist(), grain=g,
                                      normal=(np.array(f["normal"]) @ rot.T).tolist(), clip=True))
                    continue
                crel = (np.array(f["centre"]) - centre) @ rot.T
                c = np.mod(crel + seeds[g], box)
                depth = cell_depth(c[None, :], g, seeds, box)[0]
                inside = (tree.query(c)[1] == g and depth > f["radius"] + 3 * nn
                          and np.all(np.abs(crel) + f["radius"] + 3 * nn < box / 2))
                f2 = dict(f, centre=c.tolist(), grain=g)
                f2.pop("removed", None)
                if "normal" in f:
                    f2["normal"] = (np.array(f["normal"]) @ rot.T).tolist()
                if not inside:
                    f2["excluded"] = True
                feats.append(f2)
            print(f"grain {g}: {keep.sum()} atoms ({cells}^3-cell block), "
                  f"{sum(1 for f in feats if f['grain'] == g and not f.get('excluded'))} features inside",
                  file=sys.stderr)

    pos = np.concatenate(all_pos)
    grain = np.concatenate(all_grain)
    # Thin atoms of two grains closer than min-gap bonds: the higher grain's go.
    t = cKDTree(pos, boxsize=args.box)
    pairs = t.query_pairs(args.min_gap * nn, output_type="ndarray")
    drop = np.zeros(len(pos), bool)
    for i, j in pairs:
        if grain[i] != grain[j]:
            drop[i if grain[i] > grain[j] else j] = True
    keep = ~drop
    pos, grain = pos[keep], grain[keep]
    spec = [s for s, k in zip(all_spec, keep) if k]
    if args.sigma:
        pos = np.mod(pos + rng.normal(scale=args.sigma, size=pos.shape), box)

    rows = "\n".join(f"{s} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {i + 1} {g}"
                     for i, (s, p, g) in enumerate(zip(spec, pos, grain)))
    args.out.write_text(
        f"{len(pos)}\nLattice=\"{args.box} 0 0 0 {args.box} 0 0 0 {args.box}\" pbc=\"T T T\" "
        f"Properties=species:S:1:pos:R:3:id:I:1:true_grain:I:1\n{rows}\n")
    inc = [f for f in feats if not f.get("excluded")]
    # Truth stays all features' content; a clipped loop's is its part inside
    # its grain.
    totals = {"vacancies": sum(f["vacancies"] for f in inc), "interstitials": sum(f["interstitials"] for f in inc)}
    meta = {
        "structure": args.structure, "nn": nn, "a": meta0["a"], "c": meta0.get("c"), "species": meta0["species"],
        "distortion": 0.0, "lengths": box.tolist(), "atoms": int(len(pos)), "sigma": args.sigma, "bend": 0.0,
        "seed": args.seed, "offset": 0.0, "periodic": True, "poly": True, "grains": args.grains,
        "seeds": seeds.tolist(), "totals": totals, "features": feats,
    }
    args.out.with_suffix(".truth.json").write_text(json.dumps(meta, indent=1))
    kinds: dict[str, int] = {}
    for f in inc:
        kinds[f["kind"]] = kinds.get(f["kind"], 0) + 1
    print(f"{args.out}: {len(pos)} atoms in {args.grains} grains, {int(drop.sum())} thinned at boundaries; "
          f"inside grains V={totals['vacancies']} I={totals['interstitials']}, features {kinds}, "
          f"{len(feats) - len(inc)} excluded (cut by a boundary)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
