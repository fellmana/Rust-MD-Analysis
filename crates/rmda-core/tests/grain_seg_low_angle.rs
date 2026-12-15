//! A low-angle boundary cut by the split step (design §15.2, step 1) is
//! placed where the lattice turns under `Regrow::Orientation`.
//!
//! A low-angle boundary spreads its rotation over its dislocation network,
//! so no first-shell bond across it turns by the 2° core angle and the two
//! grains come out as one crystallite. Merging below a threshold under the
//! misorientation, the split step finds seed pieces on each side and grows
//! them back over the crystallite. Grown breadth first (`Regrow::Flood`),
//! an atom joins the piece whose front reaches it first, and the boundary
//! lands where the fronts meet. Grown best orientation match first, it lands
//! at the turn. Here two BCC slabs 3.5° apart about the boundary normal (a
//! twist) of unequal width, with thermal orientation noise, meet across a
//! 6 Å band; beside it one side is distorted, so its seed pieces start back
//! from the boundary. A second block threads a dislocation pair through both
//! grains instead, whose turn of the lattice beside each line an average over
//! a few bonds removes. The orientations are set directly (PTM is not run).

use rmda_core::analysis::grain_seg::{segment, Regrow, SegConfig, Segmentation};
use rmda_core::analysis::orient::qmul;
use rmda_core::analysis::ptm::{structure, PtmAtom};
use rmda_core::cell::{Coord3, UnitCell};
use rmda_core::exec::Par;

const A: f64 = 2.87;
const LEFT: f64 = 30.0; // width of the left grain, Å
const BAND: f64 = 6.0; // width of the turn, Å
const RIGHT: f64 = 60.0; // width of the right grain, Å
const TURN: f64 = 3.5; // misorientation, degrees
const NOISE: f64 = 0.6; // per-atom orientation noise, degrees

// Beside the boundary, on the right: a wavy rotation about z of this
// amplitude (degrees) and wavelength over this depth (Å), as a boundary's
// dislocation network leaves in the lattice next to it. The fine-angle probe
// finds no seed piece there, so the right grain's seeds start this far back.
const WAVY: f64 = 1.5;
const WAVE: f64 = 10.0;
const DEPTH: f64 = 25.0;

fn axis_angle(axis: [f64; 3], deg: f64) -> [f64; 4] {
    let l = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let (s, c) = (0.5 * deg.to_radians()).sin_cos();
    [c, s * axis[0] / l, s * axis[1] / l, s * axis[2] / l]
}

/// Small random rotation, angle drawn from a normal of `sigma` degrees.
fn noise(r: &mut u64, sigma: f64) -> [f64; 4] {
    let mut u = || {
        *r ^= *r << 13;
        *r ^= *r >> 7;
        *r ^= *r << 17;
        (*r >> 11) as f64 / (1u64 << 53) as f64
    };
    let g =
        |u1: f64, u2: f64| (-2.0 * u1.max(1e-300).ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
    let axis = [g(u(), u()), g(u(), u()), g(u(), u())];
    axis_angle(axis, sigma * g(u(), u()))
}

/// Two edge dislocations of opposite sign threading along x (the twist
/// axis), through both grains: lines at y = L/4 and 3L/4, z = L/2 of the
/// L × L cross-section, Burgers vector along y. Each turns the lattice about
/// its line by b/(2π) · Δz/r², toward one grain on one side of its glide
/// plane and toward the other on the other. Returns degrees.
fn dipole_turn(y: f64, z: f64, l: f64) -> f64 {
    const B: f64 = 2.49;
    let mut w = 0.0;
    for (yl, s) in [(0.25 * l, 1.0), (0.75 * l, -1.0)] {
        for iy in -6..=6 {
            for iz in -6..=6 {
                let dy = y - yl - iy as f64 * l;
                let dz = z - 0.5 * l - iz as f64 * l;
                w -= s * B / std::f64::consts::TAU * dz / (dy * dy + dz * dz + 1.0);
            }
        }
    }
    w.to_degrees()
}

/// What `twist_bicrystal` adds to the plain two slabs.
#[derive(Clone, Copy)]
enum Extra {
    /// The distorted layer beside the boundary (`WAVY`, `WAVE`, `DEPTH`).
    Wavy,
    /// A dislocation pair threading both grains (`dipole_turn`).
    Dipole,
}

/// BCC block, open along x, periodic in y and z. The turn about x is 0 for
/// x < LEFT, TURN for x > LEFT + BAND, linear between. Per atom: -1 in the
/// left grain, +1 in the right, 0 in the band.
fn twist_bicrystal(extra: Extra) -> (UnitCell, Vec<Coord3>, Vec<PtmAtom>, Vec<i8>) {
    let m = match extra {
        Extra::Wavy => 12,
        Extra::Dipole => 24,
    };
    let (nx, ny, nz) = (((LEFT + BAND + RIGHT) / A) as usize, m, m);
    let l_yz = m as f64 * A;
    let base = axis_angle([0.2, 0.5, 0.8], 17.0);
    let mut r = 0x2545_f491_4f6c_dd1du64;
    let mut pos = Vec::new();
    let mut ptm = Vec::new();
    let mut side = Vec::new();
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                for b in [[0.0; 3], [0.5; 3]] {
                    let p = [
                        (i as f64 + b[0]) * A + 5.0,
                        (j as f64 + b[1]) * A,
                        (k as f64 + b[2]) * A,
                    ];
                    let t = ((p[0] - 5.0 - LEFT) / BAND).clamp(0.0, 1.0);
                    let xr = p[0] - 5.0 - LEFT - BAND;
                    let turn = match extra {
                        Extra::Wavy => 0.0,
                        Extra::Dipole => dipole_turn(p[1], p[2], l_yz),
                    };
                    let wavy = if matches!(extra, Extra::Wavy) && xr > 0.0 && xr < DEPTH {
                        let w = std::f64::consts::TAU / WAVE;
                        WAVY * (w * p[1]).sin() * (w * p[2]).cos()
                    } else {
                        0.0
                    };
                    let q = qmul(
                        noise(&mut r, NOISE),
                        qmul(
                            axis_angle([0.0, 0.0, 1.0], wavy),
                            qmul(axis_angle([1.0, 0.0, 0.0], t * TURN + turn), base),
                        ),
                    );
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

fn run(regrow: Regrow, extra: Extra, threads: usize) -> Segmentation {
    let (cell, pos, ptm, _) = twist_bicrystal(extra);
    let cfg = SegConfig {
        threshold: 2.0,
        regrow,
        ..Default::default()
    };
    segment(&cell, &pos, &ptm, &cfg, &Par::new(threads)).unwrap()
}

#[test]
fn a_low_angle_twist_boundary_is_placed_where_the_lattice_turns() {
    let (_, _, _, side) = twist_bicrystal(Extra::Wavy);
    let s = run(Regrow::Orientation, Extra::Wavy, 4);
    let sizes: Vec<usize> = s.grains.iter().map(|g| g.size).collect();
    let (gl, fl) = majority(&s, &side, -1);
    let (gr, fr) = majority(&s, &side, 1);
    assert!(s.split_crystallites > 0, "nothing split: grains {sizes:?}");
    assert_ne!(gl, gr, "the two grains merged: grains {sizes:?}");
    assert!(
        fl > 0.98 && fr > 0.98,
        "grains not whole ({fl:.3}, {fr:.3}): {sizes:?}"
    );
}

#[test]
fn flood_regrowth_stays_the_default_and_misplaces_this_boundary() {
    // The default is breadth first, as before the option existed. On this
    // block its fronts meet inside the distorted layer, so part of the right
    // grain goes to the left one: the case `Regrow::Orientation` is for (and
    // proof that the block exercises it).
    assert_eq!(SegConfig::default().regrow, Regrow::Flood);
    let (_, _, _, side) = twist_bicrystal(Extra::Wavy);
    let s = run(Regrow::Flood, Extra::Wavy, 4);
    let sizes: Vec<usize> = s.grains.iter().map(|g| g.size).collect();
    let (gl, _) = majority(&s, &side, -1);
    let (gr, fr) = majority(&s, &side, 1);
    assert_ne!(gl, gr, "the two grains merged: grains {sizes:?}");
    assert!(
        fr < 0.95,
        "flood placed the boundary right ({fr:.3}): {sizes:?}"
    );
}

#[test]
fn orientation_regrowth_does_not_depend_on_thread_count() {
    let a = run(Regrow::Orientation, Extra::Dipole, 1);
    let b = run(Regrow::Orientation, Extra::Dipole, 4);
    assert_eq!(a.grain, b.grain);
    assert_eq!(a.split_crystallites, b.split_crystallites);
}

#[test]
fn a_dislocation_pair_does_not_carry_its_lattice_into_the_other_grain() {
    // Within about 13 Å of each line, on one side, the pair turns the lattice
    // more than half the misorientation toward the other grain: an atom's
    // first shell alone sends it there. Averaged over a few bonds the turn,
    // opposite on the two sides of each line, cancels.
    let (_, _, _, side) = twist_bicrystal(Extra::Dipole);
    let s = run(Regrow::Orientation, Extra::Dipole, 4);
    let sizes: Vec<usize> = s.grains.iter().map(|g| g.size).collect();
    let (gl, fl) = majority(&s, &side, -1);
    let (gr, fr) = majority(&s, &side, 1);
    assert!(s.split_crystallites > 0, "nothing split: grains {sizes:?}");
    assert_ne!(gl, gr, "the two grains merged: grains {sizes:?}");
    assert!(
        fl > 0.995 && fr > 0.995,
        "grains not whole ({fl:.4}, {fr:.4}): {sizes:?}"
    );
}
