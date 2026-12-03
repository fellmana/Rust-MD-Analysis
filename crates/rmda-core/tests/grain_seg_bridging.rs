//! A boundary the lattice turns across gradually must not be bridged by the
//! crystallite step (design §15.2, step 1).
//!
//! In a relaxed polycrystal the lattice between the dislocations of a 10–20°
//! boundary bends from one grain's orientation to the other's, and the atoms
//! there are still BCC. With the default 2° core angle a chain of bonds that
//! each turn less than that crossed such boundaries, so whole grains came out
//! as one crystallite before the merge step compared any means (the 128M W
//! polycrystal: 24 grains where OVITO finds 32). Here two BCC grains 12° apart
//! are joined by a 30 Å band whose orientation turns linearly from one to the
//! other: 0.6° per first-shell bond across it, well inside the core angle.
//! The orientations are set directly (PTM is not run), so the test isolates
//! segmentation.

use rmda_core::analysis::grain_seg::{segment, SegConfig, Segmentation};
use rmda_core::analysis::orient::qmul;
use rmda_core::analysis::ptm::{structure, PtmAtom};
use rmda_core::cell::{Coord3, UnitCell};
use rmda_core::exec::Par;

const A: f64 = 3.165;
const GRAIN: f64 = 20.0; // width of each uniform grain, Å
const BAND: f64 = 30.0; // width of the graded band, Å
const TURN: f64 = 12.0; // misorientation between the grains, degrees

fn axis_angle(axis: [f64; 3], deg: f64) -> [f64; 4] {
    let l = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let (s, c) = (0.5 * deg.to_radians()).sin_cos();
    [c, s * axis[0] / l, s * axis[1] / l, s * axis[2] / l]
}

/// BCC block, open along x, periodic in y and z. The turn about z is 0 for
/// x < GRAIN, TURN for x > GRAIN + BAND, linear between.
fn graded_bicrystal() -> (UnitCell, Vec<Coord3>, Vec<PtmAtom>, Vec<i8>) {
    let (nx, ny, nz) = (((2.0 * GRAIN + BAND) / A) as usize, 10, 10);
    let base = axis_angle([0.3, 0.1, 0.9], 12.0);
    let mut pos = Vec::new();
    let mut ptm = Vec::new();
    let mut side = Vec::new(); // -1 grain A, +1 grain B, 0 band
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                for b in [[0.0; 3], [0.5; 3]] {
                    let p = [
                        (i as f64 + b[0]) * A + 5.0,
                        (j as f64 + b[1]) * A,
                        (k as f64 + b[2]) * A,
                    ];
                    let t = ((p[0] - 5.0 - GRAIN) / BAND).clamp(0.0, 1.0);
                    let q = qmul(axis_angle([0.0, 0.0, 1.0], t * TURN), base);
                    pos.push(p);
                    ptm.push(PtmAtom {
                        structure: structure::BCC as u8,
                        rmsd: 0.01,
                        interatomic_distance: (A * 3f64.sqrt() / 2.0) as f32,
                        orientation: q.map(|v| v as f32),
                    });
                    side.push(if t == 0.0 {
                        -1
                    } else if t == 1.0 {
                        1
                    } else {
                        0
                    });
                }
            }
        }
    }
    let l = [nx as f64 * A + 10.0, ny as f64 * A, nz as f64 * A];
    let cell = UnitCell::orthorhombic(l[0], l[1], l[2]).with_pbc([false, true, true]);
    (cell, pos, ptm, side)
}

/// The grain holding most of the atoms on one side, and that share.
fn majority(s: &Segmentation, side: &[i8], which: i8) -> (i32, f64) {
    let mut votes = std::collections::HashMap::new();
    let mut total = 0usize;
    for (g, &x) in s.grain.iter().zip(side) {
        if x == which {
            *votes.entry(*g).or_insert(0usize) += 1;
            total += 1;
        }
    }
    let (g, n) = votes.into_iter().max_by_key(|&(g, n)| (n, -g)).unwrap();
    (g, n as f64 / total as f64)
}

#[test]
fn a_graded_twelve_degree_boundary_keeps_its_grains_apart() {
    let (cell, pos, ptm, side) = graded_bicrystal();
    let s = segment(&cell, &pos, &ptm, &SegConfig::default(), &Par::new(4)).unwrap();
    let (ga, fa) = majority(&s, &side, -1);
    let (gb, fb) = majority(&s, &side, 1);
    let sizes: Vec<usize> = s.grains.iter().map(|g| g.size).collect();
    assert!(s.split_crystallites > 0, "nothing split: grains {sizes:?}");
    assert_ne!(ga, gb, "the two grains merged: grains {sizes:?}");
    assert!(
        fa > 0.99 && fb > 0.99,
        "grains not whole ({fa}, {fb}): {sizes:?}"
    );
    let p = s
        .pairs
        .iter()
        .find(|p| (p.a, p.b) == (ga.min(gb), ga.max(gb)))
        .map(|p| p.disorientation);
    // The band's atoms go to the nearer grain (or a thin grain of their own),
    // so the means sit within a few degrees of the two orientations.
    if let Some(d) = p {
        assert!(d > 0.6 * TURN, "{d}° between the grains: {sizes:?}");
    }
}

#[test]
fn a_uniform_grain_is_not_split() {
    // The same block without the turn: one crystallite, nothing regrown.
    let (cell, pos, mut ptm, _) = graded_bicrystal();
    let q = ptm[0].orientation;
    for p in ptm.iter_mut() {
        p.orientation = q;
    }
    let s = segment(&cell, &pos, &ptm, &SegConfig::default(), &Par::new(4)).unwrap();
    assert_eq!(s.grains.len(), 1);
    assert_eq!(s.split_crystallites, 0);
    assert_eq!(s.n_crystallites, 1);
}

#[test]
fn splitting_does_not_depend_on_thread_count() {
    let (cell, pos, ptm, _) = graded_bicrystal();
    let a = segment(&cell, &pos, &ptm, &SegConfig::default(), &Par::new(1)).unwrap();
    let b = segment(&cell, &pos, &ptm, &SegConfig::default(), &Par::new(4)).unwrap();
    assert_eq!(a.grain, b.grain);
    assert_eq!(a.split_crystallites, b.split_crystallites);
}
