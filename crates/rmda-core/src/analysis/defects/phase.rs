//! Planar defects that cut a grain (design §16.3e).
//!
//! A stacking fault, twin or antiphase boundary right across a grain leaves
//! its two sides offset by a translation that is not a lattice vector (a
//! partial Burgers vector), so no one lattice indexes both: against the
//! lattice fitted to the larger side, the smaller one reads as a plane of
//! vacancies beside a plane of interstitials (an FCC slab with an intrinsic
//! fault three layers from its top: 132 V / 130 I where 2 V were planted).
//! Bond vectors are the same on both sides, so the lattice drift does not
//! see it; nor does any displacement statistic once the grain is also
//! damaged.
//!
//! Such a plane is a sheet of atoms of another structure (HCP layers in
//! FCC) between the sides, so the grain's lattice atoms, linked by their
//! bonds, fall apart into pieces. Dislocations are lines and loops are
//! bounded, and neither cuts a crystal in two. A piece is *off phase* when
//! most of its atoms are more than 0.35 bonds from the lattice once the
//! largest piece's own mean offset is taken out.

use super::lattice::AffineLattice;
use crate::cell::Coord3;
use crate::exec::Par;

/// A piece smaller than this many lattice atoms, or than this fraction of
/// them, is not looked at (the inside of a stacking-fault tetrahedron).
const MIN_PIECE: usize = 50;
const MIN_PIECE_FRACTION: f64 = 0.005;

/// A piece is off phase when at least this fraction of its atoms is off the
/// largest piece's lattice.
const OFF_PHASE: f64 = 0.5;

/// The largest piece of the grain's lattice atoms off the main piece's
/// phase: `(its atoms, the fraction of them off the lattice)`, or `None`.
/// `neighbours(k, out)` gives the same-grain neighbours (local index, bond)
/// of grain atom `k` within about a bond.
pub fn off_phase_piece(
    lat: &AffineLattice,
    positions: &[Coord3],
    lattice_atoms: &[u32],
    neighbours: &super::census::Neighbours,
    par: &Par,
) -> Option<(usize, f64)> {
    let n = positions.len();
    let mut is_lat = vec![false; n];
    for &k in lattice_atoms {
        is_lat[k as usize] = true;
    }
    // Bonds between lattice atoms, gathered in parallel, joined serially.
    let edges: Vec<(u32, u32)> = par
        .map_chunks(lattice_atoms.len(), |a, b| {
            let mut out = Vec::new();
            let mut nb = Vec::new();
            for &k in &lattice_atoms[a..b] {
                neighbours(k as usize, &mut nb);
                for &(j, _) in &nb {
                    if j > k as usize && is_lat[j] {
                        out.push((k, j as u32));
                    }
                }
            }
            out
        })
        .into_iter()
        .flatten()
        .collect();
    let mut parent: Vec<u32> = (0..n as u32).collect();
    fn find(p: &mut [u32], mut x: u32) -> u32 {
        while p[x as usize] != x {
            p[x as usize] = p[p[x as usize] as usize];
            x = p[x as usize];
        }
        x
    }
    for (a, b) in edges {
        let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
        if ra != rb {
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            parent[hi as usize] = lo;
        }
    }
    let mut size = std::collections::HashMap::<u32, usize>::new();
    let mut root_of = vec![u32::MAX; n];
    for &k in lattice_atoms {
        let r = find(&mut parent, k);
        root_of[k as usize] = r;
        *size.entry(r).or_default() += 1;
    }
    let mut pieces: Vec<(u32, usize)> = size.into_iter().collect();
    // Largest first; ties to the lower root, so the order is reproducible.
    pieces.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let &(main, _) = pieces.first()?;
    let min = MIN_PIECE.max((MIN_PIECE_FRACTION * lattice_atoms.len() as f64) as usize);
    if pieces.get(1).map_or(true, |p| p.1 < min) {
        return None;
    }
    // The main piece's own offset from the lattice (its atoms sit near
    // their sites, so the mean does not wrap).
    let mut m = [0.0f64; 3];
    let mut cnt = 0usize;
    for &k in lattice_atoms {
        if root_of[k as usize] == main {
            let d = lat.nearest(positions[k as usize]).1;
            for a in 0..3 {
                m[a] += d[a];
            }
            cnt += 1;
        }
    }
    let m = m.map(|x| x / cnt.max(1) as f64);
    let lim2 = (0.35 * lat.nn()).powi(2);
    let mut off = std::collections::HashMap::<u32, usize>::new();
    for &k in lattice_atoms {
        let r = root_of[k as usize];
        if r == main {
            continue;
        }
        let p = positions[k as usize];
        if lat.nearest([p[0] - m[0], p[1] - m[1], p[2] - m[2]]).2 > lim2 {
            *off.entry(r).or_default() += 1;
        }
    }
    pieces
        .iter()
        .skip(1)
        .take_while(|p| p.1 >= min)
        .map(|&(r, s)| (s, off.get(&r).copied().unwrap_or(0) as f64 / s as f64))
        .find(|&(_, f)| f >= OFF_PHASE)
}
