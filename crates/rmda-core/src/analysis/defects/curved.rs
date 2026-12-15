//! A bent lattice: one index space following a grain's smooth deformation
//! (design §16.3e).
//!
//! Sites are `x = X + u(X)`, `X` the sites of the grain's one affine lattice
//! and `u` a smooth displacement its local lattices imply. Every site keeps
//! the global lattice's integer key, so, as with one lattice, a loop's
//! content, a strip of extra plane or a void is counted against the crystal
//! it sits in, with no patch seams to place and no local regions to merge; it
//! only bends where the crystal bends.
//!
//! Two fields: [`Deformation`] (a uniform strain and rotation, and a bend:
//! quadratic, so only for grains that span no periodic axis) and
//! [`PeriodicField`] (periodic along the axes the grain spans, for grains
//! that wrap round the box, threaded ones included).

use super::lattice::{AffineLattice, Reference, Site};
use super::patch::{Deformation, VoxelFit};
use crate::cell::{Coord3, UnitCell};

/// A smooth displacement field of a grain.
pub trait Field: Sync {
    fn u(&self, x: Coord3) -> Coord3;
}

impl Field for Deformation {
    #[inline]
    fn u(&self, x: Coord3) -> Coord3 {
        Deformation::u(self, x)
    }
}

/// One factor of a basis term, along one cell axis: of `s`, the fractional
/// coordinate (centred on the grain along axes it does not wrap).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Factor {
    One,
    Lin,
    Sq,
    Cos(f64),
    Sin(f64),
}

impl Factor {
    /// Value and derivative in `s`.
    #[inline]
    fn eval(self, s: f64, cs: &[(f64, f64); 2]) -> (f64, f64) {
        match self {
            Factor::One => (1.0, 0.0),
            Factor::Lin => (s, 1.0),
            Factor::Sq => (s * s, 2.0 * s),
            Factor::Cos(m) => {
                let (c, sn) = cs[(m as usize) - 1];
                (c, -std::f64::consts::TAU * m * sn)
            }
            Factor::Sin(m) => {
                let (c, sn) = cs[(m as usize) - 1];
                (sn, std::f64::consts::TAU * m * c)
            }
        }
    }
}

/// A smooth displacement periodic along the box axes a grain wraps round:
/// Fourier terms (two harmonics, and products of first harmonics) along
/// those axes, a quadratic polynomial along the others, and a uniform
/// gradient where it is periodic (constant along the wrapped axes).
///
/// A grain that spans a periodic axis can bend only so that its lattice
/// comes back round the box: a quadratic field does not, and its fit reads
/// a bend that turns one way and back over the box as nearly none. A
/// uniform strain along a wrapped axis (the share of a dislocation pair
/// threading the grain, up to half a Burgers vector across the box) is no
/// periodic field: it is left to the snapped lattice, as for a threaded
/// grain counted on one lattice, and reported as `ramp`.
#[derive(Debug, Clone)]
pub struct PeriodicField {
    origin: Coord3,
    /// `(H⁻¹)ᵀ`: fractional coordinates `s = inv_t (x − origin)`.
    inv_t: [[f64; 3]; 3],
    centre: Coord3,
    wrap: [bool; 3],
    terms: Vec<[Factor; 3]>,
    /// `coef[t][a]`: term `t`'s share of `u_a`.
    coef: Vec<Coord3>,
    /// The displacement's mean over the grain, removed (sites stay on the
    /// fitted lattice's origin on average).
    mean: Coord3,
    /// Largest `|u|` over the voxels, in first-neighbour distances.
    pub drift: f64,
    /// Largest displacement over the voxels of the uniform strain along the
    /// wrapped axes the field leaves out, in first-neighbour distances.
    pub ramp: f64,
}

impl PeriodicField {
    /// The field fitted to the voxels' local deformations `F_v`: each
    /// `F_v − I` against the field's gradient plus a free uniform gradient,
    /// weighted by the voxels' atoms. `None` with too few voxels for the
    /// terms, or when no axis wraps.
    #[allow(clippy::needless_range_loop)]
    pub fn fit(w: &[VoxelFit], cell: &UnitCell, wrap: [bool; 3], bond: f64) -> Option<Self> {
        if !wrap.iter().any(|&x| x) {
            return None;
        }
        let inv_t = cell.inverse_transposed().ok()?.m;
        let origin = cell.lamda2x([0.0; 3]);
        let frac = |x: Coord3| {
            let d = [x[0] - origin[0], x[1] - origin[1], x[2] - origin[2]];
            [0, 1, 2].map(|j| inv_t[j][0] * d[0] + inv_t[j][1] * d[1] + inv_t[j][2] * d[2])
        };
        let wsum: f64 = w.iter().map(|v| v.2).sum();
        let mut centre = [0.0; 3];
        for (x, _, n) in w {
            let s = frac(*x);
            for j in 0..3 {
                if !wrap[j] {
                    centre[j] += s[j] * n / wsum;
                }
            }
        }
        let terms = basis(wrap);
        let nt = terms.len();
        // Unknowns per component of u: the terms, then the uniform gradient.
        let nu = nt + 3;
        if 3 * w.len() < 2 * nu {
            return None;
        }
        let mut field = PeriodicField {
            origin,
            inv_t,
            centre,
            wrap,
            terms,
            coef: vec![[0.0; 3]; nt],
            mean: [0.0; 3],
            drift: 0.0,
            ramp: 0.0,
        };
        // Rows: one per voxel and Cartesian direction b, the same for every
        // component a of u.
        let mut ata = vec![vec![0.0f64; nu]; nu];
        let mut atb = vec![vec![0.0f64; nu]; 3];
        let mut grad = vec![[0.0f64; 3]; nt];
        for (x, f, n) in w {
            field.term_gradients(*x, &mut grad);
            for b in 0..3 {
                let mut row = vec![0.0f64; nu];
                for t in 0..nt {
                    row[t] = grad[t][b];
                }
                row[nt + b] = 1.0;
                for i in 0..nu {
                    if row[i] == 0.0 {
                        continue;
                    }
                    for j in 0..nu {
                        ata[i][j] += n * row[i] * row[j];
                    }
                    for a in 0..3 {
                        let rhs = f[a][b] - if a == b { 1.0 } else { 0.0 };
                        atb[a][i] += n * row[i] * rhs;
                    }
                }
            }
        }
        for i in 0..nu {
            let d = ata[i][i];
            ata[i][i] += 1e-6 * d.max(1e-300);
        }
        let inv = super::patch::invert(ata)?;
        let mut uniform = [[0.0f64; 3]; 3];
        for a in 0..3 {
            let sol: Vec<f64> = (0..nu)
                .map(|i| (0..nu).map(|j| inv[i][j] * atb[a][j]).sum())
                .collect();
            for t in 0..nt {
                field.coef[t][a] = sol[t];
            }
            uniform[a].copy_from_slice(&sol[nt..nt + 3]);
        }
        // The uniform gradient in fractional coordinates, u_a = M_aj s_j:
        // periodic only along the axes not wrapped.
        let h = cell.h_matrix().m;
        let mut m = [[0.0f64; 3]; 3];
        for a in 0..3 {
            for j in 0..3 {
                m[a][j] = (0..3).map(|b| uniform[a][b] * h[j][b]).sum();
            }
        }
        for j in 0..3 {
            if !wrap[j] {
                let mut lin = [Factor::One; 3];
                lin[j] = Factor::Lin;
                field.terms.push(lin);
                field.coef.push([m[0][j], m[1][j], m[2][j]]);
            }
        }
        let mut mean = [0.0; 3];
        for (x, _, n) in w {
            let u = field.u(*x);
            for a in 0..3 {
                mean[a] += u[a] * n / wsum;
            }
        }
        field.mean = mean;
        let (mut drift, mut ramp) = (0f64, 0f64);
        for (x, _, _) in w {
            let u = field.u(*x);
            drift = drift.max(norm(u) / bond);
            let s = field.centred(*x);
            let r: Coord3 = [0, 1, 2].map(|a| {
                (0..3)
                    .filter(|&j| wrap[j])
                    .map(|j| m[a][j] * (s[j] - 0.5))
                    .sum()
            });
            ramp = ramp.max(norm(r) / bond);
        }
        field.drift = drift;
        field.ramp = ramp;
        Some(field)
    }

    /// Fractional coordinates, centred on the grain along unwrapped axes.
    #[inline]
    fn centred(&self, x: Coord3) -> Coord3 {
        let d = [
            x[0] - self.origin[0],
            x[1] - self.origin[1],
            x[2] - self.origin[2],
        ];
        let t = &self.inv_t;
        let mut s = [0.0; 3];
        for j in 0..3 {
            s[j] = t[j][0] * d[0] + t[j][1] * d[1] + t[j][2] * d[2];
            if !self.wrap[j] {
                s[j] -= self.centre[j];
            }
        }
        s
    }

    #[inline]
    fn harmonics(s: Coord3) -> [[(f64, f64); 2]; 3] {
        s.map(|v| {
            let (sn, c) = (std::f64::consts::TAU * v).sin_cos();
            [(c, sn), (c * c - sn * sn, 2.0 * sn * c)]
        })
    }

    /// Every term's gradient in Cartesian `x` at `x`.
    #[allow(clippy::needless_range_loop)]
    fn term_gradients(&self, x: Coord3, out: &mut [[f64; 3]]) {
        let s = self.centred(x);
        let cs = Self::harmonics(s);
        for (t, term) in self.terms.iter().enumerate() {
            let e = [0, 1, 2].map(|j| term[j].eval(s[j], &cs[j]));
            let ds = [
                e[0].1 * e[1].0 * e[2].0,
                e[0].0 * e[1].1 * e[2].0,
                e[0].0 * e[1].0 * e[2].1,
            ];
            for b in 0..3 {
                out[t][b] = (0..3).map(|j| ds[j] * self.inv_t[j][b]).sum();
            }
        }
    }
}

impl Field for PeriodicField {
    #[inline]
    fn u(&self, x: Coord3) -> Coord3 {
        let s = self.centred(x);
        let cs = Self::harmonics(s);
        let mut u = [-self.mean[0], -self.mean[1], -self.mean[2]];
        for (term, c) in self.terms.iter().zip(&self.coef) {
            let v = term[0].eval(s[0], &cs[0]).0
                * term[1].eval(s[1], &cs[1]).0
                * term[2].eval(s[2], &cs[2]).0;
            for a in 0..3 {
                u[a] += c[a] * v;
            }
        }
        u
    }
}

/// The terms of a [`PeriodicField`] (the uniform gradient apart).
#[allow(clippy::needless_range_loop)]
fn basis(wrap: [bool; 3]) -> Vec<[Factor; 3]> {
    let mut out = Vec::new();
    let one = [Factor::One; 3];
    let with = |mut t: [Factor; 3], j: usize, f: Factor| {
        t[j] = f;
        t
    };
    for j in 0..3 {
        if wrap[j] {
            for m in [1.0, 2.0] {
                out.push(with(one, j, Factor::Cos(m)));
                out.push(with(one, j, Factor::Sin(m)));
            }
        } else {
            out.push(with(one, j, Factor::Sq));
        }
    }
    for j in 0..3 {
        for k in j + 1..3 {
            let fj: &[Factor] = if wrap[j] {
                &[Factor::Cos(1.0), Factor::Sin(1.0)]
            } else {
                &[Factor::Lin]
            };
            let fk: &[Factor] = if wrap[k] {
                &[Factor::Cos(1.0), Factor::Sin(1.0)]
            } else {
                &[Factor::Lin]
            };
            for &a in fj {
                for &b in fk {
                    out.push(with(with(one, j, a), k, b));
                }
            }
        }
    }
    out
}

#[inline]
fn norm(v: Coord3) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

pub struct CurvedLattice<F: Field> {
    global: AffineLattice,
    field: F,
}

impl<F: Field> CurvedLattice<F> {
    /// Fit the origin to the crystal, as for one lattice: the global
    /// lattice's origin was fitted to the bent crystal, where a bend of a
    /// few Å leaves it anywhere. Seeds put a site on each of a few sample
    /// atoms (on each basis site), the one with the lowest mean squared
    /// displacement is kept, then shifted by the mean displacement twice.
    pub fn fit_origin(&mut self, sample: &[Coord3]) {
        if sample.is_empty() {
            return;
        }
        let msd = |c: &Self| -> f64 {
            sample.iter().map(|x| c.nearest(*x).2).sum::<f64>() / sample.len() as f64
        };
        let seeds = 8.min(sample.len());
        let mut best = (msd(self), self.global.origin);
        for s in 0..seeds {
            let x = sample[s * sample.len() / seeds];
            let u = self.field.u(x);
            for b in self.global.motif.basis.clone() {
                let tb = self.global.t.mul_v(b);
                self.global.origin = [0, 1, 2].map(|a| x[a] - u[a] - tb[a]);
                let e = msd(self);
                if e < best.0 {
                    best = (e, self.global.origin);
                }
            }
        }
        self.global.origin = best.1;
        for _ in 0..2 {
            let mut mean = [0.0; 3];
            for x in sample {
                let (_, dr, _) = self.nearest(*x);
                for a in 0..3 {
                    mean[a] += dr[a];
                }
            }
            for (o, m) in self.global.origin.iter_mut().zip(mean) {
                *o += m / sample.len() as f64;
            }
        }
    }
    pub fn new(global: AffineLattice, field: F) -> Self {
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

impl<F: Field> Reference for CurvedLattice<F> {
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

    /// A periodic field fitted to the gradients of a known one recovers it.
    #[test]
    fn a_periodic_field_recovers_a_bend_that_comes_back_round_the_box() {
        let cell = UnitCell::orthorhombic(100.0, 80.0, 40.0);
        let amp = 2.5;
        let tau = std::f64::consts::TAU;
        let truth = |x: Coord3| [0.0, 0.0, amp * (tau * x[0] / 100.0).sin()];
        let mut w = Vec::new();
        for i in 0..10 {
            for j in 0..8 {
                for k in 0..3 {
                    let x = [
                        5.0 + 10.0 * i as f64,
                        5.0 + 10.0 * j as f64,
                        10.0 + 10.0 * k as f64,
                    ];
                    let mut f = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
                    f[2][0] += amp * tau / 100.0 * (tau * x[0] / 100.0).cos();
                    w.push((x, f, 100.0));
                }
            }
        }
        let p = PeriodicField::fit(&w, &cell, [true, true, false], 2.74).unwrap();
        for (x, _, _) in &w {
            let (u, t) = (p.u(*x), truth(*x));
            for a in 0..3 {
                assert!((u[a] - t[a]).abs() < 0.05, "{x:?}: {u:?} vs {t:?}");
            }
        }
        assert!((p.drift - amp / 2.74).abs() < 0.05, "{}", p.drift);
    }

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
