//! Fixed-k nearest neighbours (design §9.2).
//!
//! Probes a radius around the atom, doubling it until it holds at least `k`
//! candidates, then returns the `k` closest, sorted by distance (closest
//! first). A probe within the cell list's [`CellList::max_query_cutoff`] walks
//! the build-time stencil; when the `k`-th candidate lies beyond that, the
//! search is repeated over a stencil wide enough for the radius, so the result
//! is the true `k` nearest whatever the list was built for.

use crate::error::Result;
use crate::neighbor::cell_list::CellList;

type Keyed = (f64, usize, [f64; 3], [i64; 3]);

/// Return up to `k` nearest neighbours of atom `i` as `(atom_id, min_image
/// displacement, squared distance)` in ascending distance order.
///
/// Each periodic image of another atom is a candidate of its own, so in a
/// cell shorter than the `k`-th distance one atom can appear several times.
/// Atom `i`'s own images are never candidates. `k == 0` returns an empty
/// list; fewer than `k` come back only when the frame holds fewer (a
/// non-periodic frame of fewer than `k + 1` atoms).
pub fn nearest_k(
    cl: &CellList,
    i: usize,
    k: usize,
    out: &mut Vec<(u32, [f64; 3], f64)>,
) -> Result<()> {
    nearest(cl, i, k, cl.binsize().max(f64::MIN_POSITIVE), out)
}

/// [`nearest_k`], starting from a wider first probe.
///
/// Kept under its own name for the callers (PTM, cluster `--knear`, the
/// rotation-strain templates) that must never see the query atom: neither
/// function returns it or its images, since the cell list's neighbour walk
/// skips them; a ghost at distance 0 would displace a real neighbour from
/// PTM's fixed-length prefix and make the match meaningless.
///
/// The first probe is at `2 * binsize` rather than `binsize`. The build-time
/// stencil is walked whole on every probe and the radius only filters it, so
/// a probe that is going to be thrown away costs as much as the one kept: at
/// k = 18 in an FCC crystal a probe at `binsize` holds only the 12 first-shell
/// neighbours. A density-derived radius, `(3k / 4πρ)^(1/3)`, undercounts
/// against a close-packed lattice and never beat skipping the first probe.
/// `2 * binsize` is also the second probe of a doubling from `binsize`, so the
/// two functions return the same set.
pub fn nearest_k_excluding_self(
    cl: &CellList,
    i: usize,
    k: usize,
    out: &mut Vec<(u32, [f64; 3], f64)>,
) -> Result<()> {
    nearest(cl, i, k, cl.binsize().max(f64::MIN_POSITIVE) * 2.0, out)
}

fn nearest(
    cl: &CellList,
    i: usize,
    k: usize,
    radius0: f64,
    out: &mut Vec<(u32, [f64; 3], f64)>,
) -> Result<()> {
    out.clear();
    if k == 0 {
        return Ok(());
    }
    let mut entries: Vec<(usize, [f64; 3], [i64; 3])> = Vec::new();
    let mut keyed: Vec<Keyed> = Vec::new();

    // The fast path: probes over the build-time stencil, which holds every
    // pair within `max_query_cutoff` and, beyond it, only what its bins
    // happen to contain. Its `k` closest are exact when the `k`-th of them is
    // within `max_query_cutoff`: nothing outside the stencil is that close.
    let limit = cl.max_query_cutoff();
    let mut radius = radius0;
    loop {
        cl.neighbor_entries(i, radius, &mut entries)?;
        entries.retain(|e| e.0 != i);
        if entries.len() >= k || radius >= limit {
            break;
        }
        radius = (radius * 2.0).min(limit);
    }
    if entries.len() >= k {
        select(&mut entries, &mut keyed, k);
        if keyed[k - 1].0 <= limit * limit {
            return finish(&keyed, k, out);
        }
        // The k-th found is beyond the stencil's sure reach: search again
        // out to it, over a stencil wide enough to hold it.
        radius = keyed[k - 1].0.sqrt();
    }

    // The covering path: every pair within `radius` is found, so the first
    // radius holding `k` candidates gives the true `k` nearest.
    let any_periodic = cl.cell().pbc.iter().any(|&p| p);
    let mut last_seen = usize::MAX;
    loop {
        cl.neighbor_entries_covering(i, radius, &mut entries)?;
        entries.retain(|e| e.0 != i);
        if entries.len() >= k {
            break;
        }
        // A non-periodic frame has finitely many atoms: once the stencil
        // spans the grid and a doubling adds none, there are no more. A
        // periodic one adds images as the radius grows, unless it holds no
        // other atom at all.
        let exhausted = entries.len() == last_seen
            && cl.stencil_covers_grid(radius)
            && (!any_periodic || entries.is_empty());
        if exhausted || !radius.is_finite() || radius > 1e12 {
            break;
        }
        last_seen = entries.len();
        radius *= 2.0;
    }
    select(&mut entries, &mut keyed, k);
    finish(&keyed, k, out)
}

/// The `k` smallest of `entries` into `keyed`, sorted.
///
/// Keyed on a precomputed squared distance, so the comparator does not
/// recompute both sides. The candidate set is ~25x `k` at the default probe,
/// so the `k` smallest are selected first and only they are sorted.
///
/// The key (d², atom, image shift) is a strict total order: entries tied on
/// distance and atom are images of one atom, told apart by their shift. It is
/// the order a stable sort on (d², atom, x shift) gives over `scan_within`'s
/// emission order (ascending y, z shift), and with a strict order an unstable
/// selection gives exactly the same prefix.
fn select(entries: &mut Vec<(usize, [f64; 3], [i64; 3])>, keyed: &mut Vec<Keyed>, k: usize) {
    keyed.clear();
    keyed.extend(entries.drain(..).map(|(j, dr, img)| {
        let d2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
        (d2, j, dr, img)
    }));
    let key = |a: &Keyed, b: &Keyed| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.3.cmp(&b.3))
    };
    if keyed.len() > k {
        keyed.select_nth_unstable_by(k - 1, key);
        keyed.truncate(k);
    }
    keyed.sort_unstable_by(key);
}

fn finish(keyed: &[Keyed], k: usize, out: &mut Vec<(u32, [f64; 3], f64)>) -> Result<()> {
    out.reserve(k.min(keyed.len()));
    for (d2, j, dr, _) in keyed.iter().take(k) {
        out.push((*j as u32, *dr, *d2));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cell::UnitCell;

    fn simple_grid(n: usize, a: f64) -> Vec<[f64; 3]> {
        let mut v = Vec::new();
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    v.push([i as f64 * a, j as f64 * a, k as f64 * a]);
                }
            }
        }
        v
    }

    #[test]
    fn finds_k_nearest_in_grid() {
        let n = 4;
        let a = 2.0;
        let cell = UnitCell::orthorhombic(n as f64 * a, n as f64 * a, n as f64 * a);
        let pos = simple_grid(n, a);
        let cl = CellList::build(&cell, &pos, 2.5).unwrap();
        let mut out = Vec::new();
        nearest_k(&cl, 0, 6, &mut out).unwrap();
        // atom 0 at a grid corner: 6 neighbours at distance 2.0
        assert_eq!(out.len(), 6);
        for (_, _, d2) in &out {
            assert!((d2 - 4.0).abs() < 1e-9, "expected d2=4, got {d2}");
        }
        assert!(out.windows(2).all(|w| w[0].2 <= w[1].2));
    }

    #[test]
    fn k_exceeds_available_counts_images() {
        // A 2 Å box with two atoms at (0,0,0) and (1,0,0). The neighbour is
        // reachable through two images at 1 Å, then eight at sqrt(5) Å and two
        // at 3 Å. Counting one entry per *atom* would stop at 1 and silently
        // under-fill the k-list for small cells, so k=12 must be satisfiable.
        let cell = UnitCell::orthorhombic(2.0, 2.0, 2.0);
        let pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let cl = CellList::build(&cell, &pos, 1.5).unwrap();
        let mut out = Vec::new();
        nearest_k(&cl, 0, 12, &mut out).unwrap();
        assert_eq!(out.len(), 12);
        let dists: Vec<f64> = out
            .iter()
            .map(|(_, _, d2)| (d2.sqrt() * 1e6).round() / 1e6)
            .collect();
        let want: [f64; 12] = [
            1.0,
            1.0, // two images at 1 A
            5f64.sqrt(),
            5f64.sqrt(),
            5f64.sqrt(),
            5f64.sqrt(), // (x,y) images
            5f64.sqrt(),
            5f64.sqrt(),
            5f64.sqrt(),
            5f64.sqrt(), // (x,z) images
            3.0,
            3.0,
        ];
        for (n, (got, exp)) in dists.iter().zip(want.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-6,
                "entry {n}: {got} vs {exp} in {dists:?}"
            );
        }
        assert!(
            out.windows(2).all(|w| w[0].2 <= w[1].2),
            "not sorted ascending"
        );
    }

    #[test]
    fn k_counts_distinct_atoms_when_images_are_far() {
        // With a roomy cell the k nearest are distinct atoms, and the closest
        // is the real neighbour, not one of its far images.
        let cell = UnitCell::orthorhombic(20.0, 20.0, 20.0);
        let pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.2, 0.0, 0.0]];
        let cl = CellList::build(&cell, &pos, 1.5).unwrap();
        let mut out = Vec::new();
        nearest_k(&cl, 0, 2, &mut out).unwrap();
        assert_eq!(out.len(), 2);
        assert!(
            (out[0].2.sqrt() - 1.0).abs() < 1e-9,
            "closest is not the 1 A neighbour"
        );
        assert!(
            (out[1].2.sqrt() - 1.2).abs() < 1e-9,
            "second is not the 1.2 A neighbour"
        );
    }

    /// The selection-based [`nearest_k_excluding_self`] must return exactly
    /// what a full stable sort does, entry for entry and bit for bit,
    /// including tiny cells where one atom appears through several images at
    /// equal distance (the ties the extended key exists for).
    #[test]
    fn selection_reproduces_the_full_stable_sort() {
        type Entry = (u32, [f64; 3], f64);
        fn reference(cl: &CellList, i: usize, k: usize) -> Vec<Entry> {
            let mut radius = cl.binsize().max(f64::MIN_POSITIVE) * 2.0;
            let mut entries: Vec<(usize, [f64; 3], [i64; 3])> = Vec::new();
            let mut last_seen = 0usize;
            loop {
                entries.clear();
                cl.neighbor_entries_covering(i, radius, &mut entries)
                    .unwrap();
                entries.retain(|e| e.0 != i);
                if entries.len() >= k || entries.len() == last_seen || radius > 1e12 {
                    break;
                }
                last_seen = entries.len();
                radius *= 2.0;
            }
            let mut keyed: Vec<(f64, usize, [f64; 3], [i64; 3])> = entries
                .into_iter()
                .map(|(j, dr, img)| (dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2], j, dr, img))
                .collect();
            keyed.sort_by(|a, b| {
                a.0.total_cmp(&b.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.3[0].cmp(&b.3[0]))
            });
            keyed
                .iter()
                .take(k)
                .map(|(d2, j, dr, _)| (*j as u32, *dr, *d2))
                .collect()
        }
        fn bits(v: &[Entry]) -> Vec<(u32, [u64; 3], u64)> {
            v.iter()
                .map(|(j, d, d2)| {
                    (
                        *j,
                        [d[0].to_bits(), d[1].to_bits(), d[2].to_bits()],
                        d2.to_bits(),
                    )
                })
                .collect()
        }
        let mut s = 99u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        // A lattice (exact ties) and a jittered one, in a roomy cell and in
        // cells small enough that images of one atom tie with each other.
        for (ncell, a, jitter, cutoff) in [
            (4, 2.0, 0.0, 2.5),
            (4, 2.0, 0.2, 2.5),
            (2, 1.5, 0.0, 2.5),
            (3, 1.0, 0.0, 2.5),
        ] {
            let mut pos = simple_grid(ncell, a);
            for p in pos.iter_mut() {
                for v in p.iter_mut() {
                    *v += jitter * (next() - 0.5);
                }
            }
            let l = ncell as f64 * a;
            let cell = UnitCell::orthorhombic(l, l, l);
            let cl = CellList::build(&cell, &pos, cutoff).unwrap();
            let mut out = Vec::new();
            for k in [1, 6, 12, 18, 26] {
                for i in 0..pos.len() {
                    nearest_k_excluding_self(&cl, i, k, &mut out).unwrap();
                    assert_eq!(
                        bits(&out),
                        bits(&reference(&cl, i, k)),
                        "ncell {ncell} k {k} atom {i}"
                    );
                }
            }
        }
    }

    /// The `k` nearest are the true ones when the `k`-th lies beyond the
    /// list's stencil: a list built for 1 Å asked for 30 neighbours (~1.9 Å),
    /// checked against every atom by brute force.
    #[test]
    fn k_nearest_beyond_the_stencil_are_the_true_ones() {
        let l = 14.0;
        let cell = UnitCell::orthorhombic(l, l, l);
        let mut s = 7u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64 * l
        };
        let pos: Vec<[f64; 3]> = (0..3000).map(|_| [next(), next(), next()]).collect();
        let cl = CellList::build(&cell, &pos, 1.0).unwrap();
        assert!(cl.max_query_cutoff() < 1.5, "{}", cl.max_query_cutoff());
        let k = 30;
        let mut out = Vec::new();
        let mut beyond = 0;
        for i in (0..pos.len()).step_by(7) {
            let mut want: Vec<f64> = (0..pos.len())
                .filter(|&j| j != i)
                .map(|j| {
                    let d: Vec<f64> = (0..3)
                        .map(|a| {
                            let x = pos[j][a] - pos[i][a];
                            x - l * (x / l).round()
                        })
                        .collect();
                    d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
                })
                .collect();
            want.sort_by(f64::total_cmp);
            want.truncate(k);
            if want[k - 1].sqrt() > cl.max_query_cutoff() {
                beyond += 1;
            }
            for f in [nearest_k, nearest_k_excluding_self] {
                f(&cl, i, k, &mut out).unwrap();
                let got: Vec<f64> = out.iter().map(|e| e.2).collect();
                for (g, w) in got.iter().zip(&want) {
                    assert!((g - w).abs() < 1e-9, "atom {i}: {got:?}\nvs {want:?}");
                }
                assert_eq!(got.len(), k);
            }
        }
        assert!(beyond > 100, "the case is not exercised: {beyond}");
    }

    /// A non-periodic frame with fewer atoms than `k` returns them all.
    #[test]
    fn a_small_open_frame_returns_every_other_atom() {
        let mut cell = UnitCell::orthorhombic(50.0, 50.0, 50.0);
        cell.pbc = [false; 3];
        let pos = vec![[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [40.0, 40.0, 40.0]];
        let cl = CellList::build(&cell, &pos, 1.5).unwrap();
        let mut out = Vec::new();
        nearest_k(&cl, 0, 5, &mut out).unwrap();
        assert_eq!(out.iter().map(|e| e.0).collect::<Vec<_>>(), [1, 2]);
    }
}
