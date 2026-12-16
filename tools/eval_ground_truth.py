#!/usr/bin/env python3
"""Score `rmda defects` against a `gen_ground_truth.py` truth file.

Runs `rmda defects FRAME --defects DIR [ARGS...]` for each configuration
given (or reads existing defect directories), assigns every vacancy and
interstitial found to the nearest feature whose sphere (radius + 1.5 bonds)
holds it, else counts it as spurious, and prints per configuration the
totals against the truth, the error per feature kind, and the spurious
defects (Frenkel pairs where there is none).

Usage:
  tools/eval_ground_truth.py --rmda target/release/rmda FRAME.xyz \\
      --config global "--reference global" --config local "--reference local"
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

BOND = 3.165 * 3**0.5 / 2


def read_columns(path: Path, want: str, width: int = 1) -> np.ndarray:
    """Column `want` (`width` wide) of an extended XYZ file, as floats; an
    empty array when the file has no atoms or no such column."""
    lines = path.read_text().splitlines()
    if not lines or int(lines[0]) == 0:
        return np.zeros((0, width))
    n = int(lines[0])
    props = lines[1].split("Properties=")[1].split()[0].split(":")
    col, at = None, 0
    for name, _, w in zip(props[0::3], props[1::3], props[2::3]):
        if name == want:
            col = at
            break
        at += int(w)
    if col is None:
        return np.zeros((0, width))
    rows = [l.split() for l in lines[2 : 2 + n]]
    return np.array([[float(r[col + k]) for k in range(width)] for r in rows]).reshape(-1, width)


def read_positions(path: Path) -> np.ndarray:
    return read_columns(path, "pos", 3)


def assign(points: np.ndarray, centres: np.ndarray, radii: np.ndarray, bond: float = BOND,
           box: np.ndarray | None = None) -> np.ndarray:
    """Feature index of each point (nearest feature whose sphere, grown by
    1.5 bonds, holds it), -1 when none does. With `box`, distances are
    minimum-image in that periodic orthogonal box."""
    if len(points) == 0 or len(centres) == 0:
        return np.full(len(points), -1, dtype=int)
    dv = points[:, None, :] - centres[None, :, :]
    if box is not None:
        dv -= box * np.round(dv / box)
    d = np.linalg.norm(dv, axis=2) - (radii + 1.5 * bond)[None, :]
    best = np.argmin(d, axis=1)
    return np.where(d[np.arange(len(points)), best] <= 0.0, best, -1)


def cell_depth(x: np.ndarray, g: int, seeds: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Depth of points `x` inside grain g's periodic Voronoi cell: the
    distance to its nearest face (negative outside), as
    gen_poly_ground_truth.py measures it."""
    out = np.full(len(x), np.inf)
    sg = seeds[g]
    imgs = np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).T.reshape(-1, 3)
    dx = x - sg
    dx = dx - box * np.round(dx / box) + sg
    for h in range(len(seeds)):
        for img in imgs:
            if h == g and not img.any():
                continue
            n = seeds[h] + img * box - sg
            ln = np.linalg.norm(n)
            if ln == 0:
                continue
            n = n / ln
            mid = sg + n * ln / 2
            out = np.minimum(out, (mid - dx) @ n)
    return out


def assign_clipped(points: np.ndarray, feats: list, idx: list, truth: dict,
                   box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For loops clipped to their grain (`clip`, gen_poly_ground_truth.py
    --threading): such a loop shifts the grain round its plane by up to half
    its Burgers vector, so a Wigner-Seitz count puts its content anywhere in
    that lens; it is matched with every point more than 3 bonds deep in its
    grain that no other feature holds (its content is the grain's
    remainder). Returns that feature per point (-1: none), and whether a
    point lies in such a grain within 3 bonds of its boundary (not scored:
    the loop's content there is not known)."""
    out = np.full(len(points), -1, dtype=int)
    near = np.zeros(len(points), dtype=bool)
    seeds = np.array(truth["seeds"])
    for k in idx:
        depth = cell_depth(points, feats[k]["grain"], seeds, box)
        out[(depth > 3 * truth["nn"]) & (out < 0)] = k
        near |= (depth > 0) & (depth <= 3 * truth["nn"])
    return out, near


def score(truth: dict, ddir: Path) -> dict:
    feats = truth["features"]
    centres = np.array([f["centre"] for f in feats])
    radii = np.array([f["radius"] for f in feats])
    v = read_positions(ddir / "vacancies.xyz")
    i = read_positions(ddir / "interstitials.xyz")
    bond = truth.get("nn", BOND)
    box = np.array(truth["lengths"]) if truth.get("periodic") and truth.get("poly") else None
    vb = read_columns(ddir / "vacancies.xyz", "boundary")[:, 0] if len(v) else np.zeros(0)
    ib = read_columns(ddir / "interstitials.xyz", "boundary")[:, 0] if len(i) else np.zeros(0)
    if len(vb) != len(v):
        vb = np.zeros(len(v))
    if len(ib) != len(i):
        ib = np.zeros(len(i))
    clipped = [k for k, f in enumerate(feats) if f.get("clip")]
    if clipped:
        # Other features first, each only for the kind of defect it holds (a
        # vacancy's sphere in a loop's lens holds the loop's interstitials);
        # a clipped loop takes its grain's remainder.
        def assign_all(p, pb, key):
            rest = np.array([k for k, f in enumerate(feats) if not f.get("clip") and f[key] > 0], dtype=int)
            a = assign(p, centres[rest], radii[rest], bond, box)
            a = np.where(a >= 0, rest[np.maximum(a, 0)], -1)
            ac, nc = assign_clipped(p, feats, clipped, truth, box)
            a = np.where(a < 0, ac, a)
            return a, nc & (a < 0) & (pb == 0)
        (av, nv_), (ai, ni_) = assign_all(v, vb, "vacancies"), assign_all(i, ib, "interstitials")
    else:
        av, ai = assign(v, centres, radii, bond, box), assign(i, centres, radii, bond, box)
        nv_, ni_ = np.zeros(len(v), bool), np.zeros(len(i), bool)
    # Polycrystals (gen_poly_ground_truth.py): features cut by a grain
    # boundary are `excluded` (their content is not known), and spurious
    # defects are split by the census's boundary class.
    excluded = np.array([bool(f.get("excluded")) for f in feats] + [False])
    by_kind: dict[str, dict] = {}
    exact = 0
    for k, f in enumerate(feats):
        if f.get("excluded"):
            continue
        fv, fi = int((av == k).sum()), int((ai == k).sum())
        kind = "threading_" + f["kind"] if f.get("clip") else f["kind"]
        e = by_kind.setdefault(kind, {"n": 0, "exact": 0, "dV": 0, "dI": 0, "absV": 0, "absI": 0,
                                           "V": 0, "I": 0})
        e["n"] += 1
        e["V"] += f["vacancies"]
        e["I"] += f["interstitials"]
        e["dV"] += fv - f["vacancies"]
        e["dI"] += fi - f["interstitials"]
        e["absV"] += abs(fv - f["vacancies"])
        e["absI"] += abs(fi - f["interstitials"])
        ok = fv == f["vacancies"] and fi == f["interstitials"]
        e["exact"] += ok
        exact += ok
    return {
        "V": len(v), "I": len(i),
        "spurious_V": int(((av < 0) & (vb == 0) & ~nv_).sum()),
        "spurious_I": int(((ai < 0) & (ib == 0) & ~ni_).sum()),
        "spurious_gb_V": int(((av < 0) & (vb != 0) & ~nv_).sum()),
        "spurious_gb_I": int(((ai < 0) & (ib != 0) & ~ni_).sum()),
        "excluded_V": int(excluded[av].sum() + nv_.sum()), "excluded_I": int(excluded[ai].sum() + ni_.sum()),
        "features_exact": exact, "features": int((~excluded[:-1]).sum()), "by_kind": by_kind,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frame", type=Path)
    ap.add_argument("--rmda", type=Path, default=Path("target/release/rmda"))
    ap.add_argument("--config", nargs=2, action="append", metavar=("NAME", "ARGS"), default=[])
    ap.add_argument("--keep", type=Path, help="keep defect directories under this one")
    ap.add_argument("--json", type=Path, help="write the scores here")
    args = ap.parse_args(argv)
    truth = json.loads(args.frame.with_suffix(".truth.json").read_text())
    tv, ti = truth["totals"]["vacancies"], truth["totals"]["interstitials"]
    base = args.keep or Path(tempfile.mkdtemp(prefix="rmda-gt-"))
    print(f"{args.frame.name}: {truth.get('structure', 'bcc')}, {truth['atoms']} atoms, truth V={tv} I={ti}, "
          f"{len(truth['features'])} features, sigma {truth['sigma']}, bend {truth['bend']}")
    out = {}
    for name, extra in args.config:
        ddir = base / name
        cmd = [str(args.rmda), "defects", str(args.frame), "--defects", str(ddir), *shlex.split(extra)]
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True)
        wall = time.time() - t0
        if p.returncode != 0:
            print(f"{name}: exit {p.returncode}\n{p.stderr}", file=sys.stderr)
            continue
        measured = [l for l in p.stdout.splitlines() if l.startswith("defects_grains_measured:")]
        s = score(truth, ddir)
        s["wall_s"] = round(wall, 1)
        s["grains_measured"] = measured[0].split()[-1] if measured else "?"
        s["reference_line"] = [l for l in p.stderr.splitlines() if "local census" in l or "counting it" in l]
        s["stdout"] = p.stdout
        s["stderr"] = p.stderr
        out[name] = s
        print(f"\n{name}: V={s['V']} ({s['V'] - tv:+d}) I={s['I']} ({s['I'] - ti:+d}) "
              f"spurious V={s['spurious_V']} I={s['spurious_I']}  features exact "
              f"{s['features_exact']}/{s['features']}  measured {s['grains_measured']}  {wall:.1f} s")
        if truth.get("poly"):
            print(f"  grain boundaries: V={s['spurious_gb_V']} I={s['spurious_gb_I']} (boundary class, "
                  f"no feature); near excluded features: V={s['excluded_V']} I={s['excluded_I']}")
        for k, e in sorted(s["by_kind"].items()):
            print(f"  {k:18s} n={e['n']:3d} exact={e['exact']:3d}  V {e['V']:5d} {e['dV']:+5d} "
                  f"(|{e['absV']}|)  I {e['I']:5d} {e['dI']:+5d} (|{e['absI']}|)")
    if args.json:
        args.json.write_text(json.dumps({"truth": truth["totals"], "scores": out}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
