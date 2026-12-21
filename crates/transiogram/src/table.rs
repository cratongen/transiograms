use std::collections::HashMap;
use std::mem::size_of;

use rayon::prelude::*;
use transiograms_core::{Code, Grid, MISSING, Mat, Result, invalid, memory};

use crate::model1d::{matmul_rm, normalise_rows_rm, reverse_rm_to_mat, rm_to_mat};
use crate::model3d::TransitionModel;

/// Offsets with closeness >= limit, both signs, excluding 0, sorted by closeness descending,
/// ties by (dz, dy, dx) lexicographic ascending.
#[derive(Clone, Debug, PartialEq)]
pub struct Table {
    pub offsets: Vec<[i64; 3]>,
    pub closeness: Vec<f64>,
    pub transition: Vec<Mat>,
}

impl Table {
    pub fn get(&self, d: [i64; 3]) -> Option<usize> {
        self.offsets.iter().position(|&o| o == d)
    }

    /// Builds an O(1) dense 3D lookup table (falling back to a hash map for huge sparse extents)
    /// mapping grid offsets `d` to their index in `self.offsets`.
    pub fn offset_lut(&self) -> OffsetLut {
        OffsetLut::new(&self.offsets)
    }

    /// Returns a table of length `self.offsets.len()` mapping each offset index `i` to the index
    /// of `-self.offsets[i]`.
    pub fn neg_indices(&self) -> Vec<usize> {
        let lut = self.offset_lut();
        self.offsets
            .iter()
            .map(|&d| {
                lut.get([-d[0], -d[1], -d[2]])
                    .expect("transition table always contains both +d and -d")
            })
            .collect()
    }

    /// Heap bytes currently held by this table.
    pub fn bytes(&self) -> u64 {
        let mat_data: usize = self
            .transition
            .iter()
            .map(|m| m.len() * size_of::<f64>())
            .sum();
        (self.offsets.capacity() * size_of::<[i64; 3]>()
            + self.closeness.capacity() * size_of::<f64>()
            + self.transition.capacity() * size_of::<Mat>()
            + mat_data) as u64
    }
}

/// Fast O(1) lag-offset to table-index lookup structure, backed by a dense 3D array when extents
/// fit comfortably in memory and falling back to a hash map otherwise.
#[derive(Clone, Debug)]
pub struct OffsetLut {
    inner: OffsetLutInner,
}

#[derive(Clone, Debug)]
enum OffsetLutInner {
    Empty,
    Dense {
        ext: [i64; 3],
        dim: [usize; 3],
        lut: Vec<u32>,
    },
    Sparse(HashMap<[i64; 3], usize>),
}

impl OffsetLut {
    /// Builds an `OffsetLut` from an offset slice. Duplicate offsets keep the first index.
    pub fn new(offsets: &[[i64; 3]]) -> Self {
        const MAX_DENSE_SLOTS: usize = 16 * 1024 * 1024; // 64 MiB of u32

        if offsets.is_empty() {
            return Self {
                inner: OffsetLutInner::Empty,
            };
        }
        let mut max_abs = [0u64; 3];
        for &d in offsets {
            for a in 0..3 {
                max_abs[a] = max_abs[a].max(d[a].unsigned_abs());
            }
        }
        let dense_cap = offsets.len().saturating_mul(8).clamp(4096, MAX_DENSE_SLOTS);
        let dims_opt = (0..3).try_fold([0usize; 3], |mut dims, a| {
            let ext = usize::try_from(max_abs[a]).ok()?;
            dims[a] = ext.checked_mul(2)?.checked_add(1)?;
            Some(dims)
        });
        if offsets.len() < u32::MAX as usize
            && let Some(dim) = dims_opt
            && let Some(total) = dim[0]
                .checked_mul(dim[1])
                .and_then(|v| v.checked_mul(dim[2]))
            && total <= dense_cap
        {
            let ext = [max_abs[0] as i64, max_abs[1] as i64, max_abs[2] as i64];
            let mut lut = vec![u32::MAX; total];
            let [dx_dim, dy_dim, _] = dim;
            for (idx, &d) in offsets.iter().enumerate() {
                let ix = (d[0] + ext[0]) as usize;
                let iy = (d[1] + ext[1]) as usize;
                let iz = (d[2] + ext[2]) as usize;
                let slot = &mut lut[ix + dx_dim * (iy + dy_dim * iz)];
                if *slot == u32::MAX {
                    *slot = idx as u32;
                }
            }
            return Self {
                inner: OffsetLutInner::Dense { ext, dim, lut },
            };
        }

        let mut map = HashMap::with_capacity(offsets.len());
        for (idx, &d) in offsets.iter().enumerate() {
            map.entry(d).or_insert(idx);
        }
        Self {
            inner: OffsetLutInner::Sparse(map),
        }
    }

    #[inline]
    pub fn get(&self, d: [i64; 3]) -> Option<usize> {
        match &self.inner {
            OffsetLutInner::Empty => None,
            OffsetLutInner::Dense { ext, dim, lut } => {
                let ix = d[0].wrapping_add(ext[0]) as u64;
                let iy = d[1].wrapping_add(ext[1]) as u64;
                let iz = d[2].wrapping_add(ext[2]) as u64;
                if ix >= dim[0] as u64 || iy >= dim[1] as u64 || iz >= dim[2] as u64 {
                    return None;
                }
                let idx = lut[ix as usize + dim[0] * (iy as usize + dim[1] * iz as usize)];
                (idx != u32::MAX).then_some(idx as usize)
            }
            OffsetLutInner::Sparse(map) => map.get(&d).copied(),
        }
    }

    /// Maps each offset index `i` to the index of `-offsets[i]` (or `None` if absent).
    pub fn neg_indices(&self, offsets: &[[i64; 3]]) -> Vec<Option<usize>> {
        offsets
            .iter()
            .map(|&d| {
                let neg = [
                    d[0].checked_neg()?,
                    d[1].checked_neg()?,
                    d[2].checked_neg()?,
                ];
                self.get(neg)
            })
            .collect()
    }

    /// Approximate heap bytes currently held by this lookup table.
    pub fn bytes(&self) -> u64 {
        match &self.inner {
            OffsetLutInner::Empty => 0,
            OffsetLutInner::Dense { lut, .. } => (lut.capacity() * size_of::<u32>()) as u64,
            OffsetLutInner::Sparse(map) => {
                (map.capacity() * (size_of::<[i64; 3]>() + size_of::<usize>() + 1)) as u64
            }
        }
    }
}

/// Sector index in `0..8` from the sign bits of `d`: bit `a` is 1 when `d[a] < 0`.
#[inline]
pub fn octant(d: [i64; 3]) -> usize {
    usize::from(d[0] < 0) | (usize::from(d[1] < 0) << 1) | (usize::from(d[2] < 0) << 2)
}

/// Closeness-ordered, optionally sector-bounded neighbour scan over an offset table.
pub struct TableSearch<'a> {
    offsets: &'a [[i64; 3]],
    deltas: Vec<isize>,
    dxyz: Vec<[i32; 3]>,
    sectors: Vec<u8>,
    count: [usize; 3],
    max_abs: [usize; 3],
    present_sectors: u8,
    has_zero: bool,
    use_compact: bool,
}

impl<'a> TableSearch<'a> {
    pub fn new(offsets: &'a [[i64; 3]], grid: &Grid) -> Self {
        let sector_mask: u8 = if grid.is_2d() { 3 } else { 7 };
        let count = grid.count;
        let [nx, ny, nz] = count;
        let n_cells = grid.n_cells();

        let mut present_sectors = 0u8;
        let mut max_abs = [0usize; 3];
        let mut has_zero = false;
        let mut use_compact = nx <= i32::MAX as usize
            && ny <= i32::MAX as usize
            && nz <= i32::MAX as usize
            && n_cells <= isize::MAX as usize;

        let mut sectors = Vec::with_capacity(offsets.len());
        for &d in offsets {
            if d == [0, 0, 0] {
                has_zero = true;
            }
            let s = (octant(d) as u8) & sector_mask;
            present_sectors |= 1u8 << s;
            sectors.push(s);
            for a in 0..3 {
                let mag = d[a].unsigned_abs();
                if mag > i32::MAX as u64 {
                    use_compact = false;
                }
                let mag_usize = usize::try_from(mag).unwrap_or(usize::MAX);
                if mag_usize > max_abs[a] {
                    max_abs[a] = mag_usize;
                }
            }
        }

        let (deltas, dxyz) = if use_compact {
            let nx_i = nx as isize;
            let ny_i = ny as isize;
            let mut deltas = Vec::with_capacity(offsets.len());
            let mut dxyz = Vec::with_capacity(offsets.len());
            for &d in offsets {
                let dx = d[0] as i32;
                let dy = d[1] as i32;
                let dz = d[2] as i32;
                dxyz.push([dx, dy, dz]);
                deltas.push(dx as isize + nx_i * (dy as isize + ny_i * dz as isize));
            }
            (deltas, dxyz)
        } else {
            (Vec::new(), Vec::new())
        };

        Self {
            offsets,
            deltas,
            dxyz,
            sectors,
            count,
            max_abs,
            present_sectors,
            has_zero,
            use_compact,
        }
    }

    #[inline]
    pub fn reachable_sectors(&self) -> usize {
        self.present_sectors.count_ones() as usize
    }

    #[inline]
    fn reachable_sector_mask_at(&self, ijk: [usize; 3]) -> u8 {
        let mut mask = self.present_sectors;
        if ijk[0] == 0 {
            mask &= 0b0101_0101; // clear sectors with dx < 0 (bits 1, 3, 5, 7)
        }
        if ijk[1] == 0 {
            mask &= 0b0011_0011; // clear sectors with dy < 0 (bits 2, 3, 6, 7)
        }
        if ijk[2] == 0 {
            mask &= 0b0000_1111; // clear sectors with dz < 0 (bits 4, 5, 6, 7)
        }
        if !self.has_zero
            && ijk[0] + 1 == self.count[0]
            && ijk[1] + 1 == self.count[1]
            && ijk[2] + 1 == self.count[2]
        {
            mask &= !1u8; // sector 0 (dx>=0, dy>=0, dz>=0) has no non-zero in-bounds offset
        }
        mask
    }

    /// Number of sectors geometrically reachable from `ijk` within the grid.
    #[inline]
    pub fn reachable_sectors_at(&self, ijk: [usize; 3]) -> usize {
        self.reachable_sector_mask_at(ijk).count_ones() as usize
    }

    /// Scans `offsets` in table order around `ijk`, calling `push(table_idx, offset, code)` for
    /// up to `max_data` informed cells, with at most `max_per_sector` per sector when positive.
    pub fn scan(
        &self,
        ijk: [usize; 3],
        informed: &[Code],
        max_data: usize,
        max_per_sector: usize,
        mut push: impl FnMut(usize, [i64; 3], Code),
    ) {
        if max_data == 0 || self.offsets.is_empty() {
            return;
        }
        let [nx, ny, nz] = self.count;
        let mut open_sectors = self.reachable_sector_mask_at(ijk);
        let cell_max_data = if max_per_sector > 0 {
            let cap = max_per_sector.saturating_mul(open_sectors.count_ones() as usize);
            max_data.min(cap)
        } else {
            max_data
        };
        if cell_max_data == 0 {
            return;
        }

        let mut per_sector = [0usize; 8];
        let mut found = 0usize;

        if self.use_compact {
            let base = (ijk[0] + nx * (ijk[1] + ny * ijk[2])) as isize;
            let n_cells = nx * ny * nz;
            let interior = informed.len() >= n_cells
                && ijk[0] >= self.max_abs[0]
                && ijk[0].saturating_add(self.max_abs[0]) < nx
                && ijk[1] >= self.max_abs[1]
                && ijk[1].saturating_add(self.max_abs[1]) < ny
                && ijk[2] >= self.max_abs[2]
                && ijk[2].saturating_add(self.max_abs[2]) < nz;

            let deltas = &self.deltas;
            let offsets = self.offsets;
            let len = offsets.len();

            if interior {
                if max_per_sector == 0 {
                    for t in 0..len {
                        let idx = (base + deltas[t]) as usize;
                        // SAFETY: `interior` guarantees `idx < n_cells <= informed.len()`.
                        let code = unsafe { *informed.get_unchecked(idx) };
                        if code == MISSING {
                            continue;
                        }
                        push(t, offsets[t], code);
                        found += 1;
                        if found == cell_max_data {
                            return;
                        }
                    }
                } else {
                    let sectors = &self.sectors;
                    for t in 0..len {
                        let s = sectors[t];
                        if (open_sectors & (1u8 << s)) == 0 {
                            continue;
                        }
                        let idx = (base + deltas[t]) as usize;
                        // SAFETY: `interior` guarantees `idx < n_cells <= informed.len()`.
                        let code = unsafe { *informed.get_unchecked(idx) };
                        if code == MISSING {
                            continue;
                        }
                        per_sector[s as usize] += 1;
                        if per_sector[s as usize] == max_per_sector {
                            open_sectors &= !(1u8 << s);
                        }
                        push(t, offsets[t], code);
                        found += 1;
                        if found == cell_max_data {
                            return;
                        }
                    }
                }
                return;
            }

            let dxyz = &self.dxyz;
            let (ix, iy, iz) = (ijk[0] as isize, ijk[1] as isize, ijk[2] as isize);
            if max_per_sector == 0 {
                for t in 0..len {
                    let d = dxyz[t];
                    let i = (ix + d[0] as isize) as usize;
                    let j = (iy + d[1] as isize) as usize;
                    let k = (iz + d[2] as isize) as usize;
                    if i >= nx || j >= ny || k >= nz {
                        continue;
                    }
                    let idx = (base + deltas[t]) as usize;
                    let code = informed[idx];
                    if code == MISSING {
                        continue;
                    }
                    push(t, offsets[t], code);
                    found += 1;
                    if found == cell_max_data {
                        return;
                    }
                }
            } else {
                let sectors = &self.sectors;
                for t in 0..len {
                    let s = sectors[t];
                    if (open_sectors & (1u8 << s)) == 0 {
                        continue;
                    }
                    let d = dxyz[t];
                    let i = (ix + d[0] as isize) as usize;
                    let j = (iy + d[1] as isize) as usize;
                    let k = (iz + d[2] as isize) as usize;
                    if i >= nx || j >= ny || k >= nz {
                        continue;
                    }
                    let idx = (base + deltas[t]) as usize;
                    let code = informed[idx];
                    if code == MISSING {
                        continue;
                    }
                    per_sector[s as usize] += 1;
                    if per_sector[s as usize] == max_per_sector {
                        open_sectors &= !(1u8 << s);
                    }
                    push(t, offsets[t], code);
                    found += 1;
                    if found == cell_max_data {
                        return;
                    }
                }
            }
            return;
        }

        // Fallback for astronomical grids or offsets outside i32 range.
        let [nx_i, ny_i, nz_i] = self.count.map(|c| c as i64);
        for (t, &d) in self.offsets.iter().enumerate() {
            let s = self.sectors[t];
            if max_per_sector > 0 && (open_sectors & (1u8 << s)) == 0 {
                continue;
            }
            let Some(i) = (ijk[0] as i64).checked_add(d[0]) else {
                continue;
            };
            let Some(j) = (ijk[1] as i64).checked_add(d[1]) else {
                continue;
            };
            let Some(k) = (ijk[2] as i64).checked_add(d[2]) else {
                continue;
            };
            if i < 0 || j < 0 || k < 0 || i >= nx_i || j >= ny_i || k >= nz_i {
                continue;
            }
            let code = informed[(i + nx_i * (j + ny_i * k)) as usize];
            if code == MISSING {
                continue;
            }
            if max_per_sector > 0 {
                per_sector[s as usize] += 1;
                if per_sector[s as usize] == max_per_sector {
                    open_sectors &= !(1u8 << s);
                }
            }
            push(t, d, code);
            found += 1;
            if found == cell_max_data {
                return;
            }
        }
    }
}

#[inline]
fn zyx(d: [i64; 3]) -> [i64; 3] {
    [d[2], d[1], d[0]]
}

#[inline]
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[inline]
fn primitive_ray(d: [i64; 3]) -> ([i64; 3], i64) {
    let g = gcd_u64(
        d[0].unsigned_abs(),
        gcd_u64(d[1].unsigned_abs(), d[2].unsigned_abs()),
    ) as i64;
    ([d[0] / g, d[1] / g, d[2] / g], g)
}

type Kept = ([i64; 3], f64);

/// Quadratic ellipsoid row slicer derived from Minkowski's bound
/// `sum_v (A_v * hp[v])^2 <= ((K - 1) * ln(1 / limit))^2`.
struct EllipsoidSlice {
    m: [[f64; 3]; 3],
    alpha: f64,
    bound_sq: f64,
}

impl EllipsoidSlice {
    fn new(a: [f64; 3], axes: [[f64; 3]; 3], size: [f64; 3], bound: f64) -> Option<Self> {
        let mut m = [[0.0f64; 3]; 3];
        for v in 0..3 {
            for g in 0..3 {
                m[v][g] = a[v] * axes[v][g] * size[g];
            }
        }
        let alpha = m[0][0] * m[0][0] + m[1][0] * m[1][0] + m[2][0] * m[2][0];
        if !(alpha > 0.0 && alpha.is_finite()) {
            return None;
        }
        let padded = bound * (1.0 + 1e-9) + 1e-9;
        let bound_sq = padded * padded;
        if !bound_sq.is_finite() {
            return None;
        }
        Some(Self { m, alpha, bound_sq })
    }

    /// Returns an inclusive `[dx_lo, dx_hi]` bracket guaranteed to contain every `dx` in
    /// `[lo_clamp, hi_clamp]` that satisfies the Minkowski ellipsoid bound for `(dz, dy)`.
    #[inline]
    fn dx_range(&self, dz: i64, dy: i64, lo_clamp: i64, hi_clamp: i64) -> Option<(i64, i64)> {
        let dy_f = dy as f64;
        let dz_f = dz as f64;
        let b0 = self.m[0][1] * dy_f + self.m[0][2] * dz_f;
        let b1 = self.m[1][1] * dy_f + self.m[1][2] * dz_f;
        let b2 = self.m[2][1] * dy_f + self.m[2][2] * dz_f;
        let beta = self.m[0][0] * b0 + self.m[1][0] * b1 + self.m[2][0] * b2;
        let gamma = b0 * b0 + b1 * b1 + b2 * b2;
        let disc = beta * beta - self.alpha * (gamma - self.bound_sq);
        if disc < 0.0 {
            return None;
        }
        let root = disc.sqrt();
        let inv_a = 1.0 / self.alpha;
        let x_lo = ((-beta - root) * inv_a).floor();
        let x_hi = ((-beta + root) * inv_a).ceil();
        let dx_lo = if x_lo <= lo_clamp as f64 {
            lo_clamp
        } else {
            (x_lo as i64).saturating_sub(1).max(lo_clamp)
        };
        let dx_hi = if x_hi >= hi_clamp as f64 {
            hi_clamp
        } else {
            (x_hi as i64).saturating_add(1).min(hi_clamp)
        };
        (dx_lo <= dx_hi).then_some((dx_lo, dx_hi))
    }
}

impl TransitionModel {
    /// Half-extents in cells of a box that holds every offset with closeness >= limit, along with
    /// an optional exact quadratic ellipsoid row slicer.
    ///
    /// With `A_v = sum_{i != q} |r^v_ii|`, `-|h| tr R_phi >= sum_{i != q} |h| |r_ii(phi)|
    /// >= |(A_v h'_v)_v|` (Minkowski), so closeness >= limit confines `h'` to the ellipsoid
    /// `|(A_v h'_v)_v| <= (K - 1) ln(1 / limit)`.
    fn reach_and_ellipsoid(
        &self,
        grid: &Grid,
        axes: [[f64; 3]; 3],
        limit: f64,
    ) -> ([i64; 3], Option<EllipsoidSlice>) {
        let full = grid.count.map(|c| c as i64 - 1);
        let k = self.k();
        if k == 1 || limit <= 0.0 {
            return (full, None);
        }
        let bound = ((k - 1) as f64 * (1.0 / limit).ln()).max(0.0);
        let q = self.background;
        let a: [f64; 3] = std::array::from_fn(|v| {
            let m = self.rates[v].matrix();
            (0..k).filter(|&i| i != q).map(|i| m[(i, i)].abs()).sum()
        });
        let extents = std::array::from_fn(|g| {
            let s: f64 = (0..3).map(|v| (axes[v][g] / a[v]).powi(2)).sum();
            let cells = (bound * s.sqrt() / grid.size[g]).ceil() + 1.0;
            if cells < full[g] as f64 {
                cells as i64
            } else {
                full[g]
            }
        });
        let slicer = EllipsoidSlice::new(a, axes, grid.size, bound);
        (extents, slicer)
    }

    pub fn table(&self, grid: &Grid, limit: f64, memory: Option<u64>) -> Result<Table> {
        if !limit.is_finite() {
            return invalid(format!("closeness limit must be finite, got {limit}"));
        }
        let prep = self.prepare()?;
        let axes = prep.axes();
        let (e, slicer) = self.reach_and_ellipsoid(grid, axes, limit);

        let k = self.k();
        let kk = k * k;
        let mat_size = size_of::<Mat>() as u64;
        let cells_bytes = (kk as u64).saturating_mul(8);
        // Peak occurs during Table assembly while `positive_rm`, `order`, `offsets`, `closeness`,
        // and `transition` coexist (`2 * half` entries total).
        let per_half = (96u64)
            .saturating_add(2u64.saturating_mul(mat_size))
            .saturating_add(3u64.saturating_mul(cells_bytes));
        let scratch = (rayon::current_num_threads() as u64)
            .saturating_mul(16)
            .saturating_mul(mat_size.saturating_add(cells_bytes))
            .saturating_add(256 * 1024);

        let eval_row = |dz: i64, dy: i64, out: &mut Vec<Kept>| -> Result<()> {
            let lo_clamp = if dz == 0 && dy == 0 { 1 } else { -e[0] };
            let (dx_lo, dx_hi) = match &slicer {
                Some(sl) => match sl.dx_range(dz, dy, lo_clamp, e[0]) {
                    Some(r) => r,
                    None => return Ok(()),
                },
                None => (lo_clamp, e[0]),
            };
            let hy = dy as f64 * grid.size[1];
            let hz = dz as f64 * grid.size[2];
            let sx = grid.size[0];
            for dx in dx_lo..=dx_hi {
                let c = prep.try_closeness([dx as f64 * sx, hy, hz])?;
                if c >= limit {
                    out.push(([dx, dy, dz], c));
                }
            }
            Ok(())
        };

        // Build list of `(dz, dy)` rows in the positive half-space.
        let mut kept: Vec<Kept> = if let Some(budget) = memory {
            // Bounded-memory mode: scan plane-by-plane and fail early before over-allocating.
            let mut acc = Vec::new();
            for dz in 0..=e[2] {
                let y_lo = if dz == 0 { 0 } else { -e[1] };
                let plane_chunks: Vec<Vec<Kept>> = (y_lo..=e[1])
                    .into_par_iter()
                    .map(|dy| {
                        let mut local = Vec::new();
                        eval_row(dz, dy, &mut local)?;
                        Ok(local)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let added: usize = plane_chunks.iter().map(Vec::len).sum();
                let projected = (acc.len() + added) as u64;
                if projected > 0 {
                    let needed = projected.saturating_mul(per_half).saturating_add(scratch);
                    if needed > budget {
                        memory::check(needed, Some(budget), "transition table")?;
                    }
                }
                for chunk in plane_chunks {
                    acc.extend(chunk);
                }
            }
            acc
        } else {
            let row_pairs: Vec<(i64, i64)> = (0..=e[2])
                .flat_map(|dz| {
                    let y_lo = if dz == 0 { 0 } else { -e[1] };
                    (y_lo..=e[1]).map(move |dy| (dz, dy))
                })
                .collect();
            let row_results: Vec<Vec<Kept>> = row_pairs
                .into_par_iter()
                .map(|(dz, dy)| {
                    let mut local = Vec::new();
                    eval_row(dz, dy, &mut local)?;
                    Ok(local)
                })
                .collect::<Result<Vec<_>>>()?;
            let total: usize = row_results.iter().map(Vec::len).sum();
            let mut acc = Vec::with_capacity(total);
            for chunk in row_results {
                acc.extend(chunk);
            }
            acc
        };

        let half = kept.len();
        let needed = (half as u64)
            .saturating_mul(per_half)
            .saturating_add(scratch);
        memory::check(needed, memory, "transition table")?;

        if half == 0 {
            return Ok(Table {
                offsets: Vec::new(),
                closeness: Vec::new(),
                transition: Vec::new(),
            });
        }

        // Group kept positive offsets by collinear primitive direction `u = d / gcd(|dx|,|dy|,|dz|)`
        // so each ray computes `expm_rate` once and advances via semigroup multiplication.
        kept.par_sort_unstable_by(|a, b| {
            let (ua, ga) = primitive_ray(a.0);
            let (ub, gb) = primitive_ray(b.0);
            zyx(ua).cmp(&zyx(ub)).then(ga.cmp(&gb))
        });

        let mut ray_starts = Vec::new();
        ray_starts.push(0usize);
        let mut prev_u = primitive_ray(kept[0].0).0;
        for (idx, &(d, _)) in kept.iter().enumerate().skip(1) {
            let u = primitive_ray(d).0;
            if u != prev_u {
                ray_starts.push(idx);
                prev_u = u;
            }
        }
        ray_starts.push(half);

        let mut positive_rm = vec![0.0f64; half * kk];
        {
            let mut ray_slices: Vec<(&[Kept], &mut [f64])> =
                Vec::with_capacity(ray_starts.len() - 1);
            let mut rem = positive_rm.as_mut_slice();
            for w in ray_starts.windows(2) {
                let len = w[1] - w[0];
                let (head, tail) = rem.split_at_mut(len * kk);
                ray_slices.push((&kept[w[0]..w[1]], head));
                rem = tail;
            }

            ray_slices
                .into_par_iter()
                .for_each(|(ray_kept, out_slice)| {
                    if ray_kept.len() == 1 {
                        prep.transition_into(grid.lag(ray_kept[0].0), out_slice)
                            .expect("validated offset along kept ray");
                        return;
                    }
                    let (u, _) = primitive_ray(ray_kept[0].0);
                    let mut t_u_stack = [0.0f64; 64];
                    let mut t_u_vec;
                    let t_u: &mut [f64] = if k <= 8 {
                        &mut t_u_stack[..kk]
                    } else {
                        t_u_vec = vec![0.0f64; kk];
                        &mut t_u_vec
                    };
                    prep.transition_into(grid.lag(u), t_u)
                        .expect("validated primitive ray direction");

                    let mut prev_g = 0i64;
                    let mut since_anchor = 0usize;
                    for (r_idx, &(d, _)) in ray_kept.iter().enumerate() {
                        let (_, g) = primitive_ray(d);
                        if g == 1 {
                            out_slice[r_idx * kk..(r_idx + 1) * kk].copy_from_slice(t_u);
                            prev_g = 1;
                            since_anchor = 0;
                        } else if r_idx > 0 && g == prev_g + 1 && since_anchor < 64 {
                            let (prev_part, cur_part) = out_slice.split_at_mut(r_idx * kk);
                            let prev_mat = &prev_part[(r_idx - 1) * kk..r_idx * kk];
                            let cur_mat = &mut cur_part[..kk];
                            matmul_rm(prev_mat, t_u, cur_mat, k);
                            normalise_rows_rm(cur_mat, k);
                            prev_g = g;
                            since_anchor += 1;
                        } else {
                            prep.transition_into(
                                grid.lag(d),
                                &mut out_slice[r_idx * kk..(r_idx + 1) * kk],
                            )
                            .expect("validated offset along ray");
                            prev_g = g;
                            since_anchor = 0;
                        }
                    }
                });
        }

        let entry = |e: usize| -> ([i64; 3], f64) {
            let (d, c) = kept[e / 2];
            (
                if e.is_multiple_of(2) {
                    d
                } else {
                    [-d[0], -d[1], -d[2]]
                },
                c,
            )
        };
        let mut order: Vec<usize> = (0..2 * half).collect();
        order.par_sort_unstable_by(|&a, &b| {
            let (ea, eb) = (entry(a), entry(b));
            eb.1.total_cmp(&ea.1).then(zyx(ea.0).cmp(&zyx(eb.0)))
        });

        let offsets: Vec<[i64; 3]> = order.iter().map(|&e| entry(e).0).collect();
        let closeness: Vec<f64> = order.iter().map(|&e| entry(e).1).collect();
        drop(kept);

        let proportions = &self.proportions;
        let transition: Vec<Mat> = order
            .par_iter()
            .map(|&e| {
                let src = &positive_rm[(e / 2) * kk..(e / 2 + 1) * kk];
                if e.is_multiple_of(2) {
                    rm_to_mat(src, k)
                } else {
                    reverse_rm_to_mat(src, proportions)
                }
            })
            .collect();

        Ok(Table {
            offsets,
            closeness,
            transition,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use transiograms_core::Stream;

    #[test]
    fn offset_lut_and_table_search_match_naive_scan() {
        let p = [0.5, 0.3, 0.2];
        let m = TransitionModel::from_geology(
            &p,
            [&[10.0, 8.0, 6.0], &[8.0, 6.0, 5.0], &[3.0, 2.0, 2.0]],
            [None, None, None],
            2,
            [25.0, 10.0, 0.0],
        )
        .unwrap();
        for count in [[9, 8, 7], [9, 8, 1]] {
            let grid = Grid::new([0.0; 3], [2.0, 2.0, 1.0], count).unwrap();
            let table = m.table(&grid, 0.1, None).unwrap();
            let lut = table.offset_lut();
            let neg = table.neg_indices();
            assert_eq!(neg.len(), table.offsets.len());
            for (idx, &d) in table.offsets.iter().enumerate() {
                assert_eq!(lut.get(d), Some(idx));
                assert_eq!(table.offsets[neg[idx]], [-d[0], -d[1], -d[2]]);
            }
            assert_eq!(lut.get([100, 0, 0]), None);

            let mut rng = Stream::new(42, &[1]);
            let informed: Vec<Code> = (0..grid.n_cells())
                .map(|_| {
                    if rng.uniform() < 0.7 {
                        MISSING
                    } else {
                        (rng.below(3)) as Code
                    }
                })
                .collect();

            let search = TableSearch::new(&table.offsets, &grid);
            let sector_mask = if grid.is_2d() { 3 } else { 7 };
            let [nx, ny, nz] = count.map(|c| c as i64);

            for max_per_sector in [0usize, 1, 2] {
                for max_data in [0usize, 4, 12] {
                    for cell in [
                        [0, 0, 0],
                        [count[0] - 1, count[1] - 1, count[2] - 1],
                        [count[0] / 2, count[1] / 2, count[2] / 2],
                        [0, count[1] - 1, count[2] / 2],
                    ] {
                        let mut got = Vec::new();
                        search.scan(cell, &informed, max_data, max_per_sector, |t, d, c| {
                            got.push((t, d, c));
                        });

                        let mut want = Vec::new();
                        if max_data > 0 {
                            let mut per_sec = [0usize; 8];
                            for (t, &d) in table.offsets.iter().enumerate() {
                                let (i, j, k) = (
                                    cell[0] as i64 + d[0],
                                    cell[1] as i64 + d[1],
                                    cell[2] as i64 + d[2],
                                );
                                if i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz {
                                    continue;
                                }
                                let c = informed[(i + nx * (j + ny * k)) as usize];
                                if c == MISSING {
                                    continue;
                                }
                                if max_per_sector > 0 {
                                    let s = octant(d) & sector_mask;
                                    if per_sec[s] >= max_per_sector {
                                        continue;
                                    }
                                    per_sec[s] += 1;
                                }
                                want.push((t, d, c));
                                if want.len() == max_data {
                                    break;
                                }
                            }
                        }
                        assert_eq!(
                            got, want,
                            "count={count:?} cell={cell:?} max_data={max_data} max_per_sector={max_per_sector}"
                        );
                    }
                }
            }
        }
    }
}
