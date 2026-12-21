//! Axis-aligned grids (x fastest), snapped hard data and per-cell results.

use std::collections::HashMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::codes::{Code, MISSING};
use crate::error::{Result, invalid};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grid {
    pub origin: [f64; 3],
    pub size: [f64; 3],
    pub count: [usize; 3],
}

impl Grid {
    /// `origin` is the corner of the first cell; sizes positive; counts at least 1.
    pub fn new(origin: [f64; 3], size: [f64; 3], count: [usize; 3]) -> Result<Self> {
        for a in 0..3 {
            if !origin[a].is_finite() {
                return invalid(format!("grid origin[{a}] = {} is not finite", origin[a]));
            }
            if !(size[a] > 0.0 && size[a].is_finite()) {
                return invalid(format!(
                    "grid size[{a}] = {} must be positive and finite",
                    size[a]
                ));
            }
            if count[a] == 0 {
                return invalid(format!("grid count[{a}] must be at least 1"));
            }
        }
        if count
            .iter()
            .try_fold(1usize, |a, &c| a.checked_mul(c))
            .is_none()
        {
            return invalid(format!("grid with counts {count:?} has too many cells"));
        }
        Ok(Self {
            origin,
            size,
            count,
        })
    }

    #[inline]
    pub fn n_cells(&self) -> usize {
        self.count.iter().product()
    }

    #[inline]
    pub fn is_2d(&self) -> bool {
        self.count[2] == 1
    }

    #[inline]
    pub fn index(&self, ijk: [usize; 3]) -> usize {
        ijk[0] + self.count[0] * (ijk[1] + self.count[1] * ijk[2])
    }

    #[inline]
    pub fn ijk(&self, index: usize) -> [usize; 3] {
        let [nx, ny, _] = self.count;
        let q = index / nx;
        [index % nx, q % ny, q / ny]
    }

    #[inline]
    pub fn centroid(&self, index: usize) -> [f64; 3] {
        let ijk = self.ijk(index);
        std::array::from_fn(|a| self.origin[a] + (ijk[a] as f64 + 0.5) * self.size[a])
    }

    #[inline]
    fn locate_ijk(&self, xyz: [f64; 3]) -> Option<[usize; 3]> {
        let mut ijk = [0usize; 3];
        for a in 0..3 {
            let f = (xyz[a] - self.origin[a]) / self.size[a];
            if !(f >= 0.0 && f <= self.count[a] as f64) {
                return None;
            }
            ijk[a] = (f.floor() as usize).min(self.count[a] - 1);
        }
        Some(ijk)
    }

    /// Cells are `[o + i s, o + (i + 1) s)`; the far face of the last cell is included.
    #[inline]
    pub fn locate(&self, xyz: [f64; 3]) -> Option<usize> {
        self.locate_ijk(xyz).map(|ijk| self.index(ijk))
    }

    #[inline]
    pub fn offset(&self, index: usize, d: [i64; 3]) -> Option<usize> {
        let ijk = self.ijk(index);
        let mut out = [0usize; 3];
        for a in 0..3 {
            let v = ijk[a] as i64 + d[a];
            if v < 0 || v >= self.count[a] as i64 {
                return None;
            }
            out[a] = v as usize;
        }
        Some(self.index(out))
    }

    /// `d * size`.
    #[inline]
    pub fn lag(&self, d: [i64; 3]) -> [f64; 3] {
        std::array::from_fn(|a| d[a] as f64 * self.size[a])
    }

    pub fn check_mask(&self, mask: Option<&[bool]>) -> Result<()> {
        if let Some(m) = mask
            && m.len() != self.n_cells()
        {
            return invalid(format!(
                "mask has {} values for {} cells",
                m.len(),
                self.n_cells()
            ));
        }
        Ok(())
    }

    pub fn snap(
        &self,
        coords: &[[f64; 3]],
        codes: &[Code],
        mask: Option<&[bool]>,
    ) -> Result<Snapped> {
        if coords.len() != codes.len() {
            return invalid(format!(
                "{} coordinates but {} codes",
                coords.len(),
                codes.len()
            ));
        }
        self.check_mask(mask)?;
        let mut outside = 0;
        let mut map: HashMap<usize, (f64, Code, bool)> =
            HashMap::with_capacity(coords.len().min(self.n_cells()));
        for (&xyz, &code) in coords.iter().zip(codes) {
            if code == MISSING {
                outside += 1;
                continue;
            }
            let Some(ijk) = self.locate_ijk(xyz) else {
                outside += 1;
                continue;
            };
            let cell = self.index(ijk);
            if mask.is_some_and(|m| !m[cell]) {
                outside += 1;
                continue;
            }
            let dx = xyz[0] - (self.origin[0] + (ijk[0] as f64 + 0.5) * self.size[0]);
            let dy = xyz[1] - (self.origin[1] + (ijk[1] as f64 + 0.5) * self.size[1]);
            let dz = xyz[2] - (self.origin[2] + (ijk[2] as f64 + 0.5) * self.size[2]);
            let d2 = dx * dx + dy * dy + dz * dz;
            match map.get_mut(&cell) {
                None => {
                    map.insert(cell, (d2, code, false));
                }
                Some(entry) => {
                    entry.2 |= entry.1 != code;
                    if d2 < entry.0 {
                        entry.0 = d2;
                        entry.1 = code;
                    }
                }
            }
        }
        let mut entries: Vec<(usize, Code, bool)> = map
            .into_iter()
            .map(|(cell, (_, code, conflict))| (cell, code, conflict))
            .collect();
        entries.sort_unstable_by_key(|&(cell, _, _)| cell);
        let mut cells = Vec::with_capacity(entries.len());
        let mut out_codes = Vec::with_capacity(entries.len());
        let mut conflicts = 0usize;
        for (cell, code, conflict) in entries {
            cells.push(cell);
            out_codes.push(code);
            if conflict {
                conflicts += 1;
            }
        }
        Ok(Snapped {
            cells,
            codes: out_codes,
            conflicts,
            outside,
        })
    }
}

/// Points outside the grid or mask, or with MISSING codes, are skipped and counted in `outside`.
/// Several points in one cell: nearest to the centroid wins, ties to the lowest input index;
/// `conflicts` counts cells whose points disagree. `cells` ascending.
#[derive(Clone, Debug, PartialEq)]
pub struct Snapped {
    pub cells: Vec<usize>,
    pub codes: Vec<Code>,
    pub conflicts: usize,
    pub outside: usize,
}

impl Snapped {
    /// Validates snapped cells and codes against `grid`, `mask`, and category count `k`.
    pub fn validate(
        &self,
        grid: &Grid,
        mask: Option<&[bool]>,
        k: usize,
        allow_duplicates: bool,
    ) -> Result<()> {
        if self.cells.len() != self.codes.len() {
            return invalid(format!(
                "{} hard cells but {} codes",
                self.cells.len(),
                self.codes.len()
            ));
        }
        let n_cells = grid.n_cells();
        let mut seen = if allow_duplicates {
            None
        } else {
            Some(std::collections::HashSet::with_capacity(self.cells.len()))
        };
        for (&cell, &code) in self.cells.iter().zip(&self.codes) {
            if cell >= n_cells {
                return invalid(format!("hard cell {cell} is outside a {n_cells}-cell grid"));
            }
            if mask.is_some_and(|m| !m[cell]) {
                return invalid(format!("hard cell {cell} is masked out"));
            }
            if code == MISSING || code as usize >= k {
                return invalid(format!("hard code {code} is not in 0..{k}"));
            }
            if let Some(s) = seen.as_mut()
                && !s.insert(cell)
            {
                return invalid(format!("duplicate hard cell {cell}"));
            }
        }
        Ok(())
    }

    /// Writes hard codes into `codes` at their snapped cell indices.
    pub fn write_to(&self, codes: &mut [Code]) {
        for (&cell, &code) in self.cells.iter().zip(&self.codes) {
            codes[cell] = code;
        }
    }
}

/// Per-cell probabilities (n_cells * k, row per cell); inactive cells hold NaN, most_likely MISSING.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prediction {
    pub k: usize,
    #[serde(with = "crate::serde_mat::values")]
    pub probabilities: Vec<f64>,
    pub most_likely: Vec<Code>,
    #[serde(with = "crate::serde_mat::values")]
    pub entropy: Vec<f64>,
    pub corrected: f64,
}

/// `codes` is n * n_cells, realization-major; inactive cells hold MISSING.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Realizations {
    pub n: usize,
    pub n_cells: usize,
    pub k: usize,
    pub codes: Vec<Code>,
    pub corrected: Vec<f64>,
    pub objective: Vec<Vec<f64>>,
}

#[inline]
fn cell_prediction(row: &[f64], k: usize, inv_ln_k: f64) -> (Code, f64) {
    let mut best = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    let mut h = 0.0f64;
    for (i, &p) in row.iter().enumerate() {
        if p.is_nan() {
            return (MISSING, f64::NAN);
        }
        if i == 0 || p > best_val {
            best = i;
            best_val = p;
        }
        if p > 0.0 {
            h -= p * p.ln();
        }
    }
    let ent = if k == 1 { 0.0 } else { h * inv_ln_k };
    (best as Code, ent)
}

impl Prediction {
    /// Argmax with ties to the lowest index; entropy `-sum p ln p / ln k` (0 when k = 1).
    pub fn from_probabilities(k: usize, probabilities: Vec<f64>, corrected: f64) -> Self {
        assert!(
            k > 0 && probabilities.len().is_multiple_of(k),
            "probabilities must hold k values per cell"
        );
        let n_cells = probabilities.len() / k;
        let inv_ln_k = if k == 1 { 0.0 } else { 1.0 / (k as f64).ln() };
        let mut most_likely = vec![0 as Code; n_cells];
        let mut entropy = vec![0.0f64; n_cells];
        if n_cells >= 4096 {
            most_likely
                .par_iter_mut()
                .zip(entropy.par_iter_mut())
                .zip(probabilities.par_chunks_exact(k))
                .for_each(|((ml, ent), row)| {
                    (*ml, *ent) = cell_prediction(row, k, inv_ln_k);
                });
        } else {
            for ((ml, ent), row) in most_likely
                .iter_mut()
                .zip(entropy.iter_mut())
                .zip(probabilities.chunks_exact(k))
            {
                (*ml, *ent) = cell_prediction(row, k, inv_ln_k);
            }
        }
        Self {
            k,
            probabilities,
            most_likely,
            entropy,
            corrected,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid() -> Grid {
        Grid::new([10.0, 20.0, -5.0], [2.0, 1.0, 0.5], [4, 3, 2]).unwrap()
    }

    #[test]
    fn index_round_trips_and_locates_centroids() {
        let g = grid();
        assert_eq!(g.n_cells(), 24);
        for i in 0..g.n_cells() {
            assert_eq!(g.index(g.ijk(i)), i);
            assert_eq!(g.locate(g.centroid(i)), Some(i));
        }
        assert_eq!(g.index([1, 2, 1]), 1 + 4 * (2 + 3));
        assert_eq!(g.locate([18.0, 23.0, -4.0]), Some(23));
        assert_eq!(g.locate([18.01, 23.0, -4.0]), None);
        assert_eq!(g.locate([9.99, 20.0, -5.0]), None);
        assert_eq!(g.offset(0, [-1, 0, 0]), None);
        assert_eq!(g.offset(0, [3, 2, 1]), Some(23));
        assert_eq!(g.lag([1, -2, 3]), [2.0, -2.0, 1.5]);
        assert!(Grid::new([0.0; 3], [1.0, 0.0, 1.0], [1, 1, 1]).is_err());
        assert!(Grid::new([0.0; 3], [1.0; 3], [1, 0, 1]).is_err());
    }

    #[test]
    fn snap_nearest_wins_ties_to_first_and_counts() {
        let g = grid();
        let c = g.centroid(5);
        let coords = [
            [c[0] + 0.5, c[1], c[2]],
            [c[0] - 0.5, c[1], c[2]],
            [c[0] + 0.1, c[1], c[2]],
            g.centroid(1),
            g.centroid(1),
            [0.0, 0.0, 0.0],
            g.centroid(2),
            g.centroid(3),
        ];
        let codes = [0, 1, 2, 1, 2, 0, MISSING, 1];
        let mut mask = vec![true; g.n_cells()];
        mask[3] = false;
        let s = g.snap(&coords, &codes, Some(&mask)).unwrap();
        assert_eq!(s.cells, vec![1, 5]);
        assert_eq!(s.codes, vec![1, 2]);
        assert_eq!(s.conflicts, 2);
        assert_eq!(s.outside, 3);
    }

    #[test]
    fn prediction_argmax_and_entropy() {
        let p =
            Prediction::from_probabilities(2, vec![0.5, 0.5, 1.0, 0.0, f64::NAN, f64::NAN], 0.0);
        assert_eq!(p.most_likely, vec![0, 0, MISSING]);
        assert!((p.entropy[0] - 1.0).abs() < 1e-15 && p.entropy[1] == 0.0 && p.entropy[2].is_nan());
        assert!(p.entropy[1].is_sign_positive());

        // Exercise parallel path (n_cells >= 4096) with ties, deterministic rows, and NaN rows.
        let n = 5000usize;
        let mut probs = Vec::with_capacity(n * 3);
        for i in 0..n {
            match i % 4 {
                0 => probs.extend_from_slice(&[0.5, 0.5, 0.0]),
                1 => probs.extend_from_slice(&[0.0, 1.0, 0.0]),
                2 => probs.extend_from_slice(&[0.2, f64::NAN, 0.8]),
                _ => probs.extend_from_slice(&[0.1, 0.2, 0.7]),
            }
        }
        let big = Prediction::from_probabilities(3, probs, 0.0);
        assert_eq!(big.most_likely[0], 0);
        assert_eq!(big.most_likely[1], 1);
        assert_eq!(big.entropy[1], 0.0);
        assert!(big.entropy[1].is_sign_positive());
        assert_eq!(big.most_likely[2], MISSING);
        assert!(big.entropy[2].is_nan());
        assert_eq!(big.most_likely[3], 2);
    }
}
