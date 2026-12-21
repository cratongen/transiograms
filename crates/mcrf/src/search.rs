//! Compact sector (quadrant/octant) and nearest-neighbour search over the offset table, plus
//! O(1) `OffsetLut`-backed sparse spatial search for sparse hard data and early-phase simulation.

use std::mem::size_of;

use transiograms_core::{Code, Grid, MISSING, Snapped};
use transiograms_transiogram::{OffsetLut, octant};

use crate::Neighbourhood;

const MAX_DENSE_LUT_SLOTS: usize = 16 * 1024 * 1024;

/// Fast exact `cell -> [i, j, k]` converter using Lemire's exact 64-bit reciprocal division
/// when `n_cells <= u32::MAX`, falling back to `Grid::ijk` otherwise.
#[derive(Clone, Copy)]
pub(crate) struct FastIjk {
    nx: usize,
    ny: usize,
    nx_u32: u32,
    ny_u32: u32,
    inv_nx: u64,
    inv_ny: u64,
    use_fast: bool,
}

impl FastIjk {
    pub(crate) fn new(grid: &Grid) -> Self {
        let [nx, ny, _] = grid.count;
        let use_fast = grid.n_cells() <= u32::MAX as usize
            && nx <= u32::MAX as usize
            && ny <= u32::MAX as usize;
        let nx_u32 = nx as u32;
        let ny_u32 = ny as u32;
        let inv_nx = if use_fast && nx_u32 >= 2 {
            u64::MAX / nx_u32 as u64 + 1
        } else {
            0
        };
        let inv_ny = if use_fast && ny_u32 >= 2 {
            u64::MAX / ny_u32 as u64 + 1
        } else {
            0
        };
        Self {
            nx,
            ny,
            nx_u32,
            ny_u32,
            inv_nx,
            inv_ny,
            use_fast,
        }
    }

    #[inline]
    pub(crate) fn ijk(&self, cell: usize) -> [usize; 3] {
        if self.use_fast {
            let c = cell as u32;
            let (i, q) = if self.nx_u32 == 1 {
                (0u32, c)
            } else {
                let q = ((self.inv_nx as u128 * c as u128) >> 64) as u32;
                (c - q * self.nx_u32, q)
            };
            let (j, k) = if self.ny_u32 == 1 {
                (0u32, q)
            } else {
                let k = ((self.inv_ny as u128 * q as u128) >> 64) as u32;
                (q - k * self.ny_u32, k)
            };
            [i as usize, j as usize, k as usize]
        } else {
            let q = cell / self.nx;
            [cell % self.nx, q % self.ny, q / self.ny]
        }
    }
}

/// Compact informed point `(ijk, code)` for sparse spatial search and early-phase simulation.
#[derive(Clone, Copy)]
pub(crate) struct HardPoint {
    pub(crate) ijk: [i32; 3],
    pub(crate) code: Code,
}

enum SearchStorage {
    /// Common case: `n_cells <= i32::MAX`, `max_abs <= i16::MAX`, all `deltas` fit in `i32`.
    /// 11 bytes/offset (`deltas` 4B + `dxyz` 6B + `sector_bits` 1B), dropping `offsets` (24B/offset).
    Compact16 {
        deltas: Vec<i32>,
        dxyz: Vec<[i16; 3]>,
        sector_bits: Vec<u8>,
    },
    /// Large grid case: `count <= isize::MAX / 2`, `max_abs <= i32::MAX`, `n_cells <= isize::MAX`.
    /// 21 bytes/offset (`deltas` 8B + `dxyz` 12B + `sector_bits` 1B), dropping `offsets` (24B/offset).
    Compact32 {
        deltas: Vec<isize>,
        dxyz: Vec<[i32; 3]>,
        sector_bits: Vec<u8>,
    },
    /// Fallback for astronomical grids or offsets outside `i32`: 25 bytes/offset.
    Full {
        offsets: Vec<[i64; 3]>,
        sector_bits: Vec<u8>,
    },
}

/// Owned, cache-compact neighbour search over a closeness-ordered offset table.
///
/// Drops the 24-byte `[i64; 3]` offset vector whenever compact encoding applies, keeping peak
/// runtime memory strictly within the MCRF budget (`<= 11` bytes/offset in the common case).
pub(crate) struct Search {
    storage: SearchStorage,
    neighbourhood: Neighbourhood,
    count: [usize; 3],
    n_cells: usize,
    n_offsets: usize,
    max_abs: [usize; 3],
    present_sectors: u8,
    sector_has_zero_x: u8,
    sector_has_zero_y: u8,
    sector_has_zero_z: u8,
    has_zero: bool,
}

impl Search {
    /// Consumes `offsets` (in table order, fewer than `u32::MAX` entries) and builds the most
    /// compact storage layout that fits the grid and offsets without overflow.
    pub(crate) fn from_offsets(
        offsets: Vec<[i64; 3]>,
        grid: &Grid,
        neighbourhood: Neighbourhood,
    ) -> Self {
        let sector_mask: u8 = if grid.is_2d() { 3 } else { 7 };
        let count = grid.count;
        let [nx, ny, nz] = count;
        let n_cells = grid.n_cells();
        let n_offsets = offsets.len();
        let half_isize = (isize::MAX / 2) as usize;

        let mut present_sectors = 0u8;
        let mut sector_has_zero_x = 0b1010_1010u8;
        let mut sector_has_zero_y = 0b1100_1100u8;
        let mut sector_has_zero_z = 0b1111_0000u8;
        let mut max_abs = [0usize; 3];
        let mut has_zero = false;

        let mut can_compact32 = nx <= half_isize
            && ny <= half_isize
            && nz <= half_isize
            && nx <= i32::MAX as usize
            && ny <= i32::MAX as usize
            && nz <= i32::MAX as usize
            && n_cells <= isize::MAX as usize;
        let mut can_compact16 = can_compact32 && n_cells <= i32::MAX as usize;

        let mut sector_bits = Vec::with_capacity(n_offsets);
        let nx_i64 = nx as i64;
        let ny_i64 = ny as i64;

        for &d in &offsets {
            if d == [0, 0, 0] {
                has_zero = true;
            }
            let s = (octant(d) as u8) & sector_mask;
            let bit = 1u8 << s;
            present_sectors |= bit;
            if d[0] == 0 {
                sector_has_zero_x |= bit;
            }
            if d[1] == 0 {
                sector_has_zero_y |= bit;
            }
            if d[2] == 0 {
                sector_has_zero_z |= bit;
            }
            sector_bits.push(bit);
            for a in 0..3 {
                let mag = d[a].unsigned_abs();
                if mag > i32::MAX as u64 {
                    can_compact32 = false;
                    can_compact16 = false;
                }
                if i16::try_from(d[a]).is_err() {
                    can_compact16 = false;
                }
                let mag_usize = usize::try_from(mag).unwrap_or(usize::MAX);
                if mag_usize > max_abs[a] {
                    max_abs[a] = mag_usize;
                }
            }
            if can_compact16 {
                let delta_ok = d[2]
                    .checked_mul(ny_i64)
                    .and_then(|v| v.checked_add(d[1]))
                    .and_then(|v| v.checked_mul(nx_i64))
                    .and_then(|v| v.checked_add(d[0]))
                    .and_then(|v| i32::try_from(v).ok())
                    .is_some();
                if !delta_ok {
                    can_compact16 = false;
                }
            } else if can_compact32 {
                let delta_ok = d[2]
                    .checked_mul(ny_i64)
                    .and_then(|v| v.checked_add(d[1]))
                    .and_then(|v| v.checked_mul(nx_i64))
                    .and_then(|v| v.checked_add(d[0]))
                    .and_then(|v| isize::try_from(v).ok())
                    .is_some();
                if !delta_ok {
                    can_compact32 = false;
                }
            }
        }

        let storage = if can_compact16 {
            let mut deltas = Vec::with_capacity(n_offsets);
            let mut dxyz = Vec::with_capacity(n_offsets);
            for &d in &offsets {
                let dx = d[0] as i16;
                let dy = d[1] as i16;
                let dz = d[2] as i16;
                dxyz.push([dx, dy, dz]);
                let delta = d[0] + nx_i64 * (d[1] + ny_i64 * d[2]);
                deltas.push(delta as i32);
            }
            drop(offsets);
            SearchStorage::Compact16 {
                deltas,
                dxyz,
                sector_bits,
            }
        } else if can_compact32 {
            let mut deltas = Vec::with_capacity(n_offsets);
            let mut dxyz = Vec::with_capacity(n_offsets);
            for &d in &offsets {
                let dx = d[0] as i32;
                let dy = d[1] as i32;
                let dz = d[2] as i32;
                dxyz.push([dx, dy, dz]);
                let delta = d[0] + nx_i64 * (d[1] + ny_i64 * d[2]);
                deltas.push(delta as isize);
            }
            drop(offsets);
            SearchStorage::Compact32 {
                deltas,
                dxyz,
                sector_bits,
            }
        } else {
            SearchStorage::Full {
                offsets,
                sector_bits,
            }
        };

        Self {
            storage,
            neighbourhood,
            count,
            n_cells,
            n_offsets,
            max_abs,
            present_sectors,
            sector_has_zero_x,
            sector_has_zero_y,
            sector_has_zero_z,
            has_zero,
        }
    }

    /// Upper bound on the neighbours `find_at` returns, so a buffer of this capacity never grows.
    pub(crate) fn capacity(&self) -> usize {
        self.wanted().min(self.n_offsets)
    }

    #[inline]
    fn wanted(&self) -> usize {
        match self.neighbourhood {
            Neighbourhood::Sectors => self.present_sectors.count_ones() as usize,
            Neighbourhood::Nearest(n) => n,
        }
    }

    #[inline]
    fn reachable_sector_mask_at(&self, ijk: [usize; 3]) -> u8 {
        let mut mask = self.present_sectors;
        if ijk[0] == 0 {
            mask &= 0b0101_0101;
        }
        if ijk[1] == 0 {
            mask &= 0b0011_0011;
        }
        if ijk[2] == 0 {
            mask &= 0b0000_1111;
        }
        if ijk[0] + 1 == self.count[0] {
            mask &= self.sector_has_zero_x;
        }
        if ijk[1] + 1 == self.count[1] {
            mask &= self.sector_has_zero_y;
        }
        if ijk[2] + 1 == self.count[2] {
            mask &= self.sector_has_zero_z;
        }
        if !self.has_zero
            && ijk[0] + 1 == self.count[0]
            && ijk[1] + 1 == self.count[1]
            && ijk[2] + 1 == self.count[2]
        {
            mask &= !1u8;
        }
        mask
    }

    /// Informed neighbours of `ijk` (at linear index `cell`) as `(table index, code)` in table
    /// order (closeness descending).
    #[inline]
    pub(crate) fn find_at(
        &self,
        cell: usize,
        ijk: [usize; 3],
        informed: &[Code],
        out: &mut Vec<(u32, Code)>,
    ) {
        out.clear();
        let len = self.n_offsets;
        if len == 0 {
            return;
        }
        let [nx, ny, nz] = self.count;
        let has_full_slice = informed.len() >= self.n_cells;
        let interior = has_full_slice
            && ijk[0] >= self.max_abs[0]
            && ijk[0].saturating_add(self.max_abs[0]) < nx
            && ijk[1] >= self.max_abs[1]
            && ijk[1].saturating_add(self.max_abs[1]) < ny
            && ijk[2] >= self.max_abs[2]
            && ijk[2].saturating_add(self.max_abs[2]) < nz;

        match self.neighbourhood {
            Neighbourhood::Sectors => {
                let mut open = self.reachable_sector_mask_at(ijk);
                if open == 0 {
                    return;
                }
                match &self.storage {
                    SearchStorage::Compact16 {
                        deltas,
                        dxyz,
                        sector_bits,
                    } => {
                        let base = cell as isize;
                        if interior {
                            for t in 0..len {
                                // SAFETY: `t < len == sector_bits.len() == deltas.len()`;
                                // `interior` guarantees `idx < n_cells <= informed.len()`.
                                let bit = unsafe { *sector_bits.get_unchecked(t) };
                                if (open & bit) == 0 {
                                    continue;
                                }
                                let idx =
                                    (base + unsafe { *deltas.get_unchecked(t) } as isize) as usize;
                                let code = unsafe { *informed.get_unchecked(idx) };
                                if code == MISSING {
                                    continue;
                                }
                                open &= !bit;
                                out.push((t as u32, code));
                                if open == 0 {
                                    return;
                                }
                            }
                            return;
                        }
                        let (ix, iy, iz) = (ijk[0] as isize, ijk[1] as isize, ijk[2] as isize);
                        for t in 0..len {
                            // SAFETY: `t < len == sector_bits.len() == dxyz.len() == deltas.len()`.
                            let bit = unsafe { *sector_bits.get_unchecked(t) };
                            if (open & bit) == 0 {
                                continue;
                            }
                            let d = unsafe { *dxyz.get_unchecked(t) };
                            let i = (ix + d[0] as isize) as usize;
                            let j = (iy + d[1] as isize) as usize;
                            let k = (iz + d[2] as isize) as usize;
                            if i >= nx || j >= ny || k >= nz {
                                continue;
                            }
                            let idx =
                                (base + unsafe { *deltas.get_unchecked(t) } as isize) as usize;
                            let code = if has_full_slice {
                                // SAFETY: `i < nx, j < ny, k < nz` implies `idx < n_cells <= informed.len()`.
                                unsafe { *informed.get_unchecked(idx) }
                            } else {
                                informed[idx]
                            };
                            if code == MISSING {
                                continue;
                            }
                            open &= !bit;
                            out.push((t as u32, code));
                            if open == 0 {
                                return;
                            }
                        }
                    }
                    SearchStorage::Compact32 {
                        deltas,
                        dxyz,
                        sector_bits,
                    } => {
                        let base = cell as isize;
                        if interior {
                            for t in 0..len {
                                // SAFETY: `t < len`; `interior` guarantees `idx < n_cells <= informed.len()`.
                                let bit = unsafe { *sector_bits.get_unchecked(t) };
                                if (open & bit) == 0 {
                                    continue;
                                }
                                let idx = (base + unsafe { *deltas.get_unchecked(t) }) as usize;
                                let code = unsafe { *informed.get_unchecked(idx) };
                                if code == MISSING {
                                    continue;
                                }
                                open &= !bit;
                                out.push((t as u32, code));
                                if open == 0 {
                                    return;
                                }
                            }
                            return;
                        }
                        let (ix, iy, iz) = (ijk[0] as isize, ijk[1] as isize, ijk[2] as isize);
                        for t in 0..len {
                            let bit = sector_bits[t];
                            if (open & bit) == 0 {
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
                            open &= !bit;
                            out.push((t as u32, code));
                            if open == 0 {
                                return;
                            }
                        }
                    }
                    SearchStorage::Full {
                        offsets,
                        sector_bits,
                    } => {
                        let [nx_i, ny_i, nz_i] = self.count.map(|c| c as i64);
                        for (t, &d) in offsets.iter().enumerate() {
                            let bit = sector_bits[t];
                            if (open & bit) == 0 {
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
                            open &= !bit;
                            out.push((t as u32, code));
                            if open == 0 {
                                return;
                            }
                        }
                    }
                }
            }
            Neighbourhood::Nearest(max_data) => {
                if max_data == 0 {
                    return;
                }
                let mut found = 0usize;
                match &self.storage {
                    SearchStorage::Compact16 { deltas, dxyz, .. } => {
                        let base = cell as isize;
                        if interior {
                            for t in 0..len {
                                // SAFETY: `t < len`; `interior` guarantees `idx < n_cells <= informed.len()`.
                                let idx =
                                    (base + unsafe { *deltas.get_unchecked(t) } as isize) as usize;
                                let code = unsafe { *informed.get_unchecked(idx) };
                                if code == MISSING {
                                    continue;
                                }
                                out.push((t as u32, code));
                                found += 1;
                                if found == max_data {
                                    return;
                                }
                            }
                            return;
                        }
                        let (ix, iy, iz) = (ijk[0] as isize, ijk[1] as isize, ijk[2] as isize);
                        for t in 0..len {
                            // SAFETY: `t < len == dxyz.len() == deltas.len()`.
                            let d = unsafe { *dxyz.get_unchecked(t) };
                            let i = (ix + d[0] as isize) as usize;
                            let j = (iy + d[1] as isize) as usize;
                            let k = (iz + d[2] as isize) as usize;
                            if i >= nx || j >= ny || k >= nz {
                                continue;
                            }
                            let idx =
                                (base + unsafe { *deltas.get_unchecked(t) } as isize) as usize;
                            let code = if has_full_slice {
                                // SAFETY: `i < nx, j < ny, k < nz` implies `idx < n_cells <= informed.len()`.
                                unsafe { *informed.get_unchecked(idx) }
                            } else {
                                informed[idx]
                            };
                            if code == MISSING {
                                continue;
                            }
                            out.push((t as u32, code));
                            found += 1;
                            if found == max_data {
                                return;
                            }
                        }
                    }
                    SearchStorage::Compact32 { deltas, dxyz, .. } => {
                        let base = cell as isize;
                        if interior {
                            for t in 0..len {
                                // SAFETY: `t < len`; `interior` guarantees `idx < n_cells <= informed.len()`.
                                let idx = (base + unsafe { *deltas.get_unchecked(t) }) as usize;
                                let code = unsafe { *informed.get_unchecked(idx) };
                                if code == MISSING {
                                    continue;
                                }
                                out.push((t as u32, code));
                                found += 1;
                                if found == max_data {
                                    return;
                                }
                            }
                            return;
                        }
                        let (ix, iy, iz) = (ijk[0] as isize, ijk[1] as isize, ijk[2] as isize);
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
                            out.push((t as u32, code));
                            found += 1;
                            if found == max_data {
                                return;
                            }
                        }
                    }
                    SearchStorage::Full { offsets, .. } => {
                        let [nx_i, ny_i, nz_i] = self.count.map(|c| c as i64);
                        for (t, &d) in offsets.iter().enumerate() {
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
                            out.push((t as u32, code));
                            found += 1;
                            if found == max_data {
                                return;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Estimates `OffsetLut` storage mode and heap bytes from `offsets` without allocating.
/// Returns `(is_dense, est_bytes, max_abs)`.
fn estimate_lut(offsets: &[[i64; 3]]) -> (bool, u64, [u64; 3]) {
    if offsets.is_empty() {
        return (true, 0, [0; 3]);
    }
    let mut max_abs = [0u64; 3];
    for &d in offsets {
        for a in 0..3 {
            max_abs[a] = max_abs[a].max(d[a].unsigned_abs());
        }
    }
    let dense_cap = offsets
        .len()
        .saturating_mul(8)
        .clamp(4096, MAX_DENSE_LUT_SLOTS);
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
        return (
            true,
            (total as u64).saturating_mul(size_of::<u32>() as u64),
            max_abs,
        );
    }
    // Conservative SwissTable HashMap estimate (~48 bytes per entry with load factor headroom).
    let est = (offsets.len() as u64).saturating_mul(64);
    (false, est, max_abs)
}

#[inline]
fn sort_small_by_rank(out: &mut [(u32, Code)]) {
    for i in 1..out.len() {
        let key = out[i];
        let mut j = i;
        while j > 0 && out[j - 1].0 > key.0 {
            out[j] = out[j - 1];
            j -= 1;
        }
        out[j] = key;
    }
}

#[inline]
fn insert_sorted_capped(out: &mut Vec<(u32, Code)>, cap: usize, item: (u32, Code)) {
    if out.len() < cap {
        out.push(item);
    } else {
        out[cap - 1] = item;
    }
    let mut j = out.len() - 1;
    while j > 0 && out[j - 1].0 > item.0 {
        out[j] = out[j - 1];
        j -= 1;
    }
    out[j] = item;
}

#[inline]
fn heap_push_capped(out: &mut Vec<(u32, Code)>, cap: usize, item: (u32, Code)) {
    if out.len() < cap {
        let mut i = out.len();
        out.push(item);
        while i > 0 {
            let p = (i - 1) >> 1;
            if out[p].0 >= item.0 {
                break;
            }
            out[i] = out[p];
            i = p;
        }
        out[i] = item;
    } else if item.0 < out[0].0 {
        let mut i = 0;
        loop {
            let l = (i << 1) + 1;
            if l >= cap {
                break;
            }
            let r = l + 1;
            let best = if r < cap && out[r].0 > out[l].0 { r } else { l };
            if item.0 >= out[best].0 {
                break;
            }
            out[i] = out[best];
            i = best;
        }
        out[i] = item;
    }
}

/// Core sparse neighbour finder over any visitor yielding candidate `HardPoint`s.
/// Matches `Search::find` (and `TableSearch::scan`) 100% bit-identically in rank order.
#[inline]
fn find_from_candidates(
    lut: &OffsetLut,
    reach: [u32; 3],
    is_2d: bool,
    neighbourhood: Neighbourhood,
    ijk: [usize; 3],
    out: &mut Vec<(u32, Code)>,
    visit_all: impl FnOnce(&mut dyn FnMut(HardPoint)),
) {
    out.clear();
    let ix = ijk[0] as i32;
    let iy = ijk[1] as i32;
    let iz = ijk[2] as i32;
    let [rx, ry, rz] = reach;

    match neighbourhood {
        Neighbourhood::Sectors => {
            let sector_mask = if is_2d { 3usize } else { 7usize };
            let mut best = [(u32::MAX, 0 as Code); 8];
            let mut f = |pt: HardPoint| {
                let dx = pt.ijk[0] - ix;
                if dx.unsigned_abs() > rx {
                    return;
                }
                let dy = pt.ijk[1] - iy;
                if dy.unsigned_abs() > ry {
                    return;
                }
                let dz = pt.ijk[2] - iz;
                if dz.unsigned_abs() > rz {
                    return;
                }
                let d = [dx as i64, dy as i64, dz as i64];
                if let Some(t) = lut.get(d) {
                    let s = octant(d) & sector_mask;
                    let t32 = t as u32;
                    if t32 < best[s].0 {
                        best[s] = (t32, pt.code);
                    }
                }
            };
            visit_all(&mut f);
            for &(t, c) in &best {
                if t != u32::MAX {
                    out.push((t, c));
                }
            }
            sort_small_by_rank(out);
        }
        Neighbourhood::Nearest(m) => {
            if m == 0 {
                return;
            }
            if m <= 32 {
                let mut worst = u32::MAX;
                let mut f = |pt: HardPoint| {
                    let dx = pt.ijk[0] - ix;
                    if dx.unsigned_abs() > rx {
                        return;
                    }
                    let dy = pt.ijk[1] - iy;
                    if dy.unsigned_abs() > ry {
                        return;
                    }
                    let dz = pt.ijk[2] - iz;
                    if dz.unsigned_abs() > rz {
                        return;
                    }
                    let d = [dx as i64, dy as i64, dz as i64];
                    if let Some(t) = lut.get(d) {
                        let t32 = t as u32;
                        if out.len() == m && t32 >= worst {
                            return;
                        }
                        insert_sorted_capped(out, m, (t32, pt.code));
                        if out.len() == m {
                            worst = out[m - 1].0;
                        }
                    }
                };
                visit_all(&mut f);
            } else {
                let mut f = |pt: HardPoint| {
                    let dx = pt.ijk[0] - ix;
                    if dx.unsigned_abs() > rx {
                        return;
                    }
                    let dy = pt.ijk[1] - iy;
                    if dy.unsigned_abs() > ry {
                        return;
                    }
                    let dz = pt.ijk[2] - iz;
                    if dz.unsigned_abs() > rz {
                        return;
                    }
                    let d = [dx as i64, dy as i64, dz as i64];
                    if let Some(t) = lut.get(d) {
                        heap_push_capped(out, m, (t as u32, pt.code));
                    }
                };
                visit_all(&mut f);
                out.sort_unstable_by_key(|&(t, _)| t);
            }
        }
    }
}

enum SparseIndex {
    Flat(Vec<HardPoint>),
    Grid {
        bin: [usize; 3],
        nb: [usize; 3],
        starts: Vec<u32>,
        points: Vec<HardPoint>,
    },
}

/// 3D coarse CSR spatial cell-list + O(1) `OffsetLut` search for sparse hard data in `predict`.
pub(crate) struct SparseSearch {
    lut: OffsetLut,
    reach: [u32; 3],
    count: [usize; 3],
    is_2d: bool,
    neighbourhood: Neighbourhood,
    capacity: usize,
    index: SparseIndex,
}

impl SparseSearch {
    /// Builds a `SparseSearch` if coordinates fit in `i32` and estimated memory fits within
    /// `budget_cap` (when provided).
    pub(crate) fn try_new(
        offsets: &[[i64; 3]],
        grid: &Grid,
        hard: &Snapped,
        neighbourhood: Neighbourhood,
        budget_cap: Option<u64>,
    ) -> Option<Self> {
        let n_hard = hard.cells.len();
        if offsets.is_empty() || n_hard == 0 {
            return None;
        }
        if grid.count.iter().any(|&c| c > i32::MAX as usize) || n_hard > u32::MAX as usize {
            return None;
        }

        let (_, est_lut_bytes, max_abs) = estimate_lut(offsets);
        if max_abs.iter().any(|&v| v > u32::MAX as u64) {
            return None;
        }
        let reach = max_abs.map(|v| v as u32);

        let use_flat = n_hard <= 64;
        let (bin, nb, n_bins) = if use_flat {
            ([1; 3], [1; 3], 1usize)
        } else {
            let divisor = if n_hard > 1024 { 2 } else { 1 };
            let mut bin = [1usize; 3];
            for a in 0..3 {
                let r = reach[a] as usize;
                bin[a] = if r == 0 { 1 } else { (r / divisor).max(1) };
            }
            let mut nb = std::array::from_fn(|a| grid.count[a].div_ceil(bin[a]));
            let max_bins = (n_hard * 4).clamp(256, 32_768);
            while nb[0].saturating_mul(nb[1]).saturating_mul(nb[2]) > max_bins {
                let axis = (0..3)
                    .filter(|&a| nb[a] > 1)
                    .max_by_key(|&a| nb[a])
                    .unwrap_or(0);
                if nb[axis] <= 1 {
                    break;
                }
                bin[axis] = bin[axis].saturating_mul(2);
                nb[axis] = grid.count[axis].div_ceil(bin[axis]);
            }
            let n_bins = nb[0].checked_mul(nb[1])?.checked_mul(nb[2])?;
            (bin, nb, n_bins)
        };

        let est_index_bytes = if use_flat {
            (n_hard as u64).saturating_mul(size_of::<HardPoint>() as u64)
        } else {
            // Includes temporary cursor during CSR scatter (`n_bins * 4` bytes).
            (n_hard as u64)
                .saturating_mul(size_of::<HardPoint>() as u64)
                .saturating_add(((n_bins as u64) * 2 + 1).saturating_mul(size_of::<u32>() as u64))
        };
        if let Some(cap) = budget_cap
            && est_lut_bytes.saturating_add(est_index_bytes) > cap
        {
            return None;
        }

        let lut = OffsetLut::new(offsets);
        let index = if use_flat {
            let mut pts = Vec::with_capacity(n_hard);
            for (&cell, &code) in hard.cells.iter().zip(&hard.codes) {
                let c = grid.ijk(cell);
                pts.push(HardPoint {
                    ijk: [c[0] as i32, c[1] as i32, c[2] as i32],
                    code,
                });
            }
            SparseIndex::Flat(pts)
        } else {
            let [nbx, nby, _] = nb;
            let mut starts = vec![0u32; n_bins + 1];
            for &cell in &hard.cells {
                let c = grid.ijk(cell);
                let b = (c[0] / bin[0]) + nbx * ((c[1] / bin[1]) + nby * (c[2] / bin[2]));
                starts[b + 1] += 1;
            }
            for b in 0..n_bins {
                starts[b + 1] += starts[b];
            }
            let mut cursor = starts[..n_bins].to_vec();
            let mut points = vec![
                HardPoint {
                    ijk: [0; 3],
                    code: 0,
                };
                n_hard
            ];
            for (&cell, &code) in hard.cells.iter().zip(&hard.codes) {
                let c = grid.ijk(cell);
                let b = (c[0] / bin[0]) + nbx * ((c[1] / bin[1]) + nby * (c[2] / bin[2]));
                let pos = cursor[b] as usize;
                cursor[b] += 1;
                points[pos] = HardPoint {
                    ijk: [c[0] as i32, c[1] as i32, c[2] as i32],
                    code,
                };
            }
            SparseIndex::Grid {
                bin,
                nb,
                starts,
                points,
            }
        };

        let capacity = match neighbourhood {
            Neighbourhood::Sectors if grid.is_2d() => 4,
            Neighbourhood::Sectors => 8,
            Neighbourhood::Nearest(q) => q,
        }
        .min(offsets.len())
        .min(n_hard);

        Some(Self {
            lut,
            reach,
            count: grid.count,
            is_2d: grid.is_2d(),
            neighbourhood,
            capacity,
            index,
        })
    }

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub(crate) fn find(&self, ijk: [usize; 3], out: &mut Vec<(u32, Code)>) {
        let ix = ijk[0] as i32;
        let iy = ijk[1] as i32;
        let iz = ijk[2] as i32;
        let [rx, ry, rz] = self.reach;

        // Inline the grid loop directly for the hot `Sectors` case so LLVM keeps `best` in
        // registers without indirect closure dispatch.
        if matches!(self.neighbourhood, Neighbourhood::Sectors) {
            out.clear();
            let sector_mask = if self.is_2d { 3usize } else { 7usize };
            let mut best = [(u32::MAX, 0 as Code); 8];
            match &self.index {
                SparseIndex::Flat(pts) => {
                    for &pt in pts {
                        let dx = pt.ijk[0] - ix;
                        if dx.unsigned_abs() > rx {
                            continue;
                        }
                        let dy = pt.ijk[1] - iy;
                        if dy.unsigned_abs() > ry {
                            continue;
                        }
                        let dz = pt.ijk[2] - iz;
                        if dz.unsigned_abs() > rz {
                            continue;
                        }
                        let d = [dx as i64, dy as i64, dz as i64];
                        if let Some(t) = self.lut.get(d) {
                            let s = octant(d) & sector_mask;
                            let t32 = t as u32;
                            if t32 < best[s].0 {
                                best[s] = (t32, pt.code);
                            }
                        }
                    }
                }
                SparseIndex::Grid {
                    bin,
                    nb,
                    starts,
                    points,
                } => {
                    let x_lo = ijk[0].saturating_sub(rx as usize) / bin[0];
                    let x_hi = ijk[0].saturating_add(rx as usize).min(self.count[0] - 1) / bin[0];
                    let y_lo = ijk[1].saturating_sub(ry as usize) / bin[1];
                    let y_hi = ijk[1].saturating_add(ry as usize).min(self.count[1] - 1) / bin[1];
                    let z_lo = ijk[2].saturating_sub(rz as usize) / bin[2];
                    let z_hi = ijk[2].saturating_add(rz as usize).min(self.count[2] - 1) / bin[2];
                    let [nbx, nby, _] = *nb;
                    for bz in z_lo..=z_hi {
                        let z_off = bz * nby;
                        for by in y_lo..=y_hi {
                            let row_off = (z_off + by) * nbx;
                            let start = starts[row_off + x_lo] as usize;
                            let end = starts[row_off + x_hi + 1] as usize;
                            for &pt in &points[start..end] {
                                let dx = pt.ijk[0] - ix;
                                if dx.unsigned_abs() > rx {
                                    continue;
                                }
                                let dy = pt.ijk[1] - iy;
                                if dy.unsigned_abs() > ry {
                                    continue;
                                }
                                let dz = pt.ijk[2] - iz;
                                if dz.unsigned_abs() > rz {
                                    continue;
                                }
                                let d = [dx as i64, dy as i64, dz as i64];
                                if let Some(t) = self.lut.get(d) {
                                    let s = octant(d) & sector_mask;
                                    let t32 = t as u32;
                                    if t32 < best[s].0 {
                                        best[s] = (t32, pt.code);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for &(t, c) in &best {
                if t != u32::MAX {
                    out.push((t, c));
                }
            }
            sort_small_by_rank(out);
            return;
        }

        find_from_candidates(
            &self.lut,
            self.reach,
            self.is_2d,
            self.neighbourhood,
            ijk,
            out,
            |visit| match &self.index {
                SparseIndex::Flat(pts) => {
                    for &pt in pts {
                        visit(pt);
                    }
                }
                SparseIndex::Grid {
                    bin,
                    nb,
                    starts,
                    points,
                } => {
                    let x_lo = ijk[0].saturating_sub(rx as usize) / bin[0];
                    let x_hi = ijk[0].saturating_add(rx as usize).min(self.count[0] - 1) / bin[0];
                    let y_lo = ijk[1].saturating_sub(ry as usize) / bin[1];
                    let y_hi = ijk[1].saturating_add(ry as usize).min(self.count[1] - 1) / bin[1];
                    let z_lo = ijk[2].saturating_sub(rz as usize) / bin[2];
                    let z_hi = ijk[2].saturating_add(rz as usize).min(self.count[2] - 1) / bin[2];
                    let [nbx, nby, _] = *nb;
                    for bz in z_lo..=z_hi {
                        let z_off = bz * nby;
                        for by in y_lo..=y_hi {
                            let row_off = (z_off + by) * nbx;
                            let start = starts[row_off + x_lo] as usize;
                            let end = starts[row_off + x_hi + 1] as usize;
                            for &pt in &points[start..end] {
                                visit(pt);
                            }
                        }
                    }
                }
            },
        );
    }
}

/// Early-phase sparse neighbour search for `simulate` using a dense O(1) `OffsetLut`.
///
/// Only constructed when the offset table is large enough to benefit (`m >= 128`), the initial
/// hard count is below `cutoff`, the dense `OffsetLut` fits cleanly, and total memory stays
/// strictly within any caller-provided memory budget.
pub(crate) struct EarlySparse {
    lut: OffsetLut,
    reach: [u32; 3],
    is_2d: bool,
    neighbourhood: Neighbourhood,
    cutoff: usize,
}

impl EarlySparse {
    pub(crate) fn cutoff_for(m: usize, n_cells: usize) -> usize {
        (m / 8).min(n_cells / 16).min(1024)
    }

    pub(crate) fn try_new(
        offsets: &[[i64; 3]],
        grid: &Grid,
        neighbourhood: Neighbourhood,
        hard_len: usize,
        lut_budget_cap: Option<u64>,
    ) -> Option<Self> {
        let m = offsets.len();
        if m < 128 || grid.count.iter().any(|&c| c > i32::MAX as usize) {
            return None;
        }
        let cutoff = Self::cutoff_for(m, grid.n_cells());
        if hard_len >= cutoff {
            return None;
        }
        let (is_dense, est_lut_bytes, max_abs) = estimate_lut(offsets);
        if !is_dense || max_abs.iter().any(|&v| v > u32::MAX as u64) {
            return None;
        }
        if let Some(cap) = lut_budget_cap
            && est_lut_bytes > cap
        {
            return None;
        }
        let lut = OffsetLut::new(offsets);
        Some(Self {
            lut,
            reach: max_abs.map(|v| v as u32),
            is_2d: grid.is_2d(),
            neighbourhood,
            cutoff,
        })
    }

    #[inline]
    pub(crate) fn cutoff(&self) -> usize {
        self.cutoff
    }

    #[inline]
    pub(crate) fn find(&self, informed: &[HardPoint], ijk: [usize; 3], out: &mut Vec<(u32, Code)>) {
        if informed.is_empty() {
            out.clear();
            return;
        }
        if matches!(self.neighbourhood, Neighbourhood::Sectors) {
            out.clear();
            let ix = ijk[0] as i32;
            let iy = ijk[1] as i32;
            let iz = ijk[2] as i32;
            let [rx, ry, rz] = self.reach;
            let sector_mask = if self.is_2d { 3usize } else { 7usize };
            let mut best = [(u32::MAX, 0 as Code); 8];
            for &pt in informed {
                let dx = pt.ijk[0] - ix;
                if dx.unsigned_abs() > rx {
                    continue;
                }
                let dy = pt.ijk[1] - iy;
                if dy.unsigned_abs() > ry {
                    continue;
                }
                let dz = pt.ijk[2] - iz;
                if dz.unsigned_abs() > rz {
                    continue;
                }
                let d = [dx as i64, dy as i64, dz as i64];
                if let Some(t) = self.lut.get(d) {
                    let s = octant(d) & sector_mask;
                    let t32 = t as u32;
                    if t32 < best[s].0 {
                        best[s] = (t32, pt.code);
                    }
                }
            }
            for &(t, c) in &best {
                if t != u32::MAX {
                    out.push((t, c));
                }
            }
            sort_small_by_rank(out);
            return;
        }

        find_from_candidates(
            &self.lut,
            self.reach,
            self.is_2d,
            self.neighbourhood,
            ijk,
            out,
            |visit| {
                for &pt in informed {
                    visit(pt);
                }
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use transiograms_core::rng::tag;
    use transiograms_core::{Mat, RateMatrix, Stream};
    use transiograms_transiogram::{TableSearch, TransitionModel};

    use super::*;

    fn test_model() -> TransitionModel {
        let p = [0.5, 0.3, 0.2];
        let z = RateMatrix::new(Mat::from_row_slice(
            3,
            3,
            &[-0.25, 0.15, 0.10, 0.35, -0.5, 0.15, 0.1, 0.375, -0.475],
        ))
        .unwrap();
        let lat = RateMatrix::max_entropy(&p, &[3.0, 2.0, 1.5]).unwrap();
        TransitionModel::new(p.to_vec(), [lat.clone(), lat, z], [0.0; 3], 2).unwrap()
    }

    fn ref_scan(
        ts: &TableSearch<'_>,
        ijk: [usize; 3],
        informed: &[Code],
        nb: Neighbourhood,
    ) -> Vec<(u32, Code)> {
        let mut out = Vec::new();
        let (wanted, cap) = match nb {
            Neighbourhood::Sectors => (ts.reachable_sectors(), 1),
            Neighbourhood::Nearest(n) => (n, 0),
        };
        ts.scan(ijk, informed, wanted, cap, |t, _, c| {
            out.push((t as u32, c));
        });
        out
    }

    #[test]
    fn fast_ijk_matches_grid_ijk_exactly() {
        for count in [
            [1, 1, 1],
            [1, 1, 200],
            [200, 1, 1],
            [2, 3, 5],
            [17, 19, 23],
            [48, 48, 32],
            [64, 128, 3],
        ] {
            let grid = Grid::new([0.0; 3], [1.0; 3], count).unwrap();
            let fast = FastIjk::new(&grid);
            let n = grid.n_cells();
            let step = (n / 2000).max(1);
            for cell in (0..n).step_by(step) {
                assert_eq!(
                    fast.ijk(cell),
                    grid.ijk(cell),
                    "count={count:?} cell={cell}"
                );
            }
            assert_eq!(fast.ijk(n - 1), grid.ijk(n - 1));
        }
    }

    #[test]
    fn compact_sparse_and_early_search_are_bit_identical_to_table_search() {
        let model = test_model();
        let cases = [
            // 3D grid with few hard points (tests SparseIndex::Flat)
            ([12, 10, 8], [1.0, 1.0, 0.25], 20usize, 0.05),
            // 3D grid with > 64 hard points (tests SparseIndex::Grid divisor=1)
            ([16, 14, 10], [1.0, 1.0, 0.25], 120usize, 0.05),
            // 3D grid with > 1024 hard points (tests SparseIndex::Grid divisor=2)
            ([24, 24, 10], [1.0, 1.0, 0.25], 1300usize, 0.05),
            // 2D grid
            ([15, 13, 1], [1.0, 0.5, 1.0], 80usize, 0.02),
            // 1D vertical column
            ([1, 1, 80], [1.0, 1.0, 0.25], 12usize, 0.01),
            // 1D horizontal line
            ([80, 1, 1], [0.5, 1.0, 1.0], 12usize, 0.01),
        ];

        for (ci, &(count, size, n_hard, limit)) in cases.iter().enumerate() {
            let grid = Grid::new([0.0; 3], size, count).unwrap();
            let table = model.table(&grid, limit, None).unwrap();
            let mut rng = Stream::new(100 + ci as u64, &[tag::SAMPLE]);
            let mut cells: Vec<usize> = (0..n_hard)
                .map(|_| rng.below(grid.n_cells() as u64) as usize)
                .collect();
            cells.sort_unstable();
            cells.dedup();
            let codes: Vec<Code> = cells.iter().map(|_| rng.below(3) as Code).collect();
            let hard = Snapped {
                cells: cells.clone(),
                codes: codes.clone(),
                conflicts: 0,
                outside: 0,
            };
            let mut informed = vec![MISSING; grid.n_cells()];
            hard.write_to(&mut informed);
            let pts: Vec<HardPoint> = cells
                .iter()
                .zip(&codes)
                .map(|(&cell, &code)| {
                    let c = grid.ijk(cell);
                    HardPoint {
                        ijk: [c[0] as i32, c[1] as i32, c[2] as i32],
                        code,
                    }
                })
                .collect();

            let ts = TableSearch::new(&table.offsets, &grid);
            for nb in [
                Neighbourhood::Sectors,
                Neighbourhood::Nearest(0),
                Neighbourhood::Nearest(1),
                Neighbourhood::Nearest(6),
                Neighbourhood::Nearest(40),
            ] {
                let compact = Search::from_offsets(table.offsets.clone(), &grid, nb);
                let sparse = SparseSearch::try_new(&table.offsets, &grid, &hard, nb, None).unwrap();
                let early = EarlySparse::try_new(&table.offsets, &grid, nb, 0, None);

                let mut buf_compact = Vec::with_capacity(compact.capacity());
                let mut buf_sparse = Vec::with_capacity(sparse.capacity());
                let mut buf_early = Vec::with_capacity(compact.capacity());

                for cell in 0..grid.n_cells() {
                    let ijk = grid.ijk(cell);
                    let want = ref_scan(&ts, ijk, &informed, nb);

                    compact.find_at(cell, ijk, &informed, &mut buf_compact);
                    assert_eq!(
                        buf_compact, want,
                        "compact mismatch case={ci} nb={nb:?} ijk={ijk:?}"
                    );

                    sparse.find(ijk, &mut buf_sparse);
                    assert_eq!(
                        buf_sparse, want,
                        "sparse mismatch case={ci} nb={nb:?} ijk={ijk:?}"
                    );

                    if let Some(ref e) = early {
                        e.find(&pts, ijk, &mut buf_early);
                        assert_eq!(
                            buf_early, want,
                            "early mismatch case={ci} nb={nb:?} ijk={ijk:?}"
                        );
                    }
                }
            }
        }
    }
}
