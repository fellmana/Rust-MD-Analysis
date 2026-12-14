//! A bent lattice: one index space following a grain's smooth deformation
//! (design §16.3e).
//!
//! Sites are `x = X + u(X)`, `X` the sites of the grain's one affine lattice
//! and `u` the smooth displacement its local lattices imply
//! ([`super::patch::Deformation`]: a uniform strain and rotation, and a
//! bend). Every site keeps the global lattice's integer key, so, as with one
//! lattice, a loop's content, a strip of extra plane or a void is counted
//! against the crystal it sits in, with no patch seams to place and no local
//! regions to merge; it only bends where the crystal bends. Used for grains
//! that span no periodic axis (a quadratic field is not periodic).

use super::lattice::{AffineLattice, Reference, Site};
use super::patch::Deformation;
use crate::cell::Coord3;

pub struct CurvedLattice {
    global: AffineLattice,
    field: Deformation,
}

impl CurvedLattice {
    pub fn new(global: AffineLattice, field: Deformation) -> Self {
        Self { global, field }
    }

    /// The undeformed point `X` with `X + u(X) = x` (two fixed-point steps;
    /// `|∇u|` is a few 1e-2 at most where this is used).
    #[inline]
    fn undeform(&self, x: Coord3) -> Coord3 {
        let mut p = x;
        for _ in 0..3 {
            let u = self.field.u(p);
            p = [x[0] - u[0], x[1] - u[1], x[2] - u[2]];
        }
        p
    }
}

impl Reference for CurvedLattice {
    fn global(&self) -> &AffineLattice {
        &self.global
    }

    fn nearest(&self, x: Coord3) -> (Site, Coord3, f64) {
        let s = self.global.nearest(self.undeform(x)).0;
        // The nearest of the candidate's neighbours in the bent metric: the
        // undeformed point's nearest site is right unless the field shears
        // the cell, and then one of its first shell is.
        let mut best = {
            let p = self.position(s);
            let d = [x[0] - p[0], x[1] - p[1], x[2] - p[2]];
            (s, d, d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
        };
        for &(dn, k) in &self.global.motif.shell[s.k as usize] {
            let c = Site {
                n: [s.n[0] + dn[0], s.n[1] + dn[1], s.n[2] + dn[2]],
                k,
            };
            let p = self.position(c);
            let d = [x[0] - p[0], x[1] - p[1], x[2] - p[2]];
            let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if d2 < best.2 {
                best = (c, d, d2);
            }
        }
        best
    }

    fn position(&self, s: Site) -> Coord3 {
        let p = self.global.position(s);
        let u = self.field.u(p);
        [p[0] + u[0], p[1] + u[1], p[2] + u[2]]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::defects::lattice::Motif;
    use crate::analysis::ptm::structure;
    use crate::cell::Mat3;

    /// Every site of a bent lattice is its own nearest site, and a point a
    /// little off it still finds it, under a bend that moves the far sites
    /// by several bonds.
    #[test]
    fn a_bent_lattice_finds_its_own_sites() {
        let m = Motif::for_structure(structure::BCC).unwrap();
        let t = Mat3::from_rows([3.165, 0.0, 0.0], [0.0, 3.165, 0.0], [0.0, 0.0, 3.165]);
        let lat = AffineLattice::new(m, t, [0.0; 3]).unwrap();
        let mut g = [[[0.0; 3]; 3]; 3];
        // A bend about y: u_z = -½ κ x², u_x = κ x z (κ = 1/(2000 Å)).
        let k = 1.0 / 2000.0;
        g[2][0][0] = -k;
        g[0][2][0] = k;
        g[0][0][2] = k;
        let field = Deformation {
            centre: [0.0; 3],
            e0: [[0.0; 3]; 3],
            g,
            drift: 0.0,
            bend: 0.0,
            residual: 0.0,
        };
        let far = field.u([150.0, 0.0, 0.0]);
        assert!(far[2].abs() > 2.0 * 2.74, "{far:?}");
        let c = CurvedLattice::new(lat, field);
        for n0 in (-50..50).step_by(7) {
            for n2 in (-20..20).step_by(5) {
                for kk in 0..2u8 {
                    let s = Site {
                        n: [n0, 3, n2],
                        k: kk,
                    };
                    let p = c.position(s);
                    assert_eq!(c.nearest(p).0, s);
                    let q = [p[0] + 0.4, p[1] - 0.3, p[2] + 0.35];
                    assert_eq!(c.nearest(q).0, s);
                }
            }
        }
    }
}
