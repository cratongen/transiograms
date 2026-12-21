//! Closeness-ranked neighbour search over the offset table.

use std::mem::size_of;

use transiograms_core::numerics::argmax;
use transiograms_core::{Code, Grid, Result, Snapped};
use transiograms_transiogram::{
    OffsetLut, PreparedModel, Table, TableSearch, TransitionModel, octant,
};

/// Maximum candidate count handled by the stack-sorted top-k collector without fallback.
const STACK_TOP_K_CAP: usize = 64;
/// Maximum per-sector cap handled by the stack per-sector collector.
const STACK_PER_SECTOR_CAP: usize = 8;

/// The offset table with an O(1) offset lookup table, precomputed opposite-lag indices, a flat
/// row-major transition table, and a prepared model for out-of-table evaluations.
pub(crate) struct Neighbourhood<'a> {
    pub model: &'a TransitionModel,
    pub prep: PreparedModel,
    pub grid: &'a Grid,
    pub table: &'a Table,
    pub k: usize,
    pub kk: usize,
    pub q: usize,
    pub cats_nonfree: Vec<usize>,
    offset_lut: OffsetLut,
    neg_idx: Vec<usize>,
    flat_rm: Vec<f64>,
    scan: TableSearch<'a>,
    reach: [usize; 3],
    sector_mask: u8,
    fits_i32: bool,
}

impl<'a> Neighbourhood<'a> {
    pub fn new(model: &'a TransitionModel, grid: &'a Grid, table: &'a Table) -> Result<Self> {
        let prep = model.prepare()?;
        let k = model.k();
        let kk = k * k;
        let q = argmax(model.proportions.iter().copied());
        let cats_nonfree: Vec<usize> = (0..k).filter(|&c| c != q).collect();
        let m = table.offsets.len();
        let offset_lut = table.offset_lut();
        let neg_idx: Vec<usize> = table
            .offsets
            .iter()
            .map(|&d| {
                offset_lut
                    .get([-d[0], -d[1], -d[2]])
                    .expect("transition table always contains both +d and -d")
            })
            .collect();
        let mut flat_rm = vec![0.0f64; m * kk];
        for (idx, mat) in table.transition.iter().enumerate() {
            let dst = &mut flat_rm[idx * kk..(idx + 1) * kk];
            let col = mat.as_slice();
            for j in 0..k {
                let col_j = &col[j * k..(j + 1) * k];
                for i in 0..k {
                    dst[i * k + j] = col_j[i];
                }
            }
        }
        let mut reach = [0usize; 3];
        for &d in &table.offsets {
            for a in 0..3 {
                let mag = usize::try_from(d[a].unsigned_abs()).unwrap_or(usize::MAX);
                if mag > reach[a] {
                    reach[a] = mag;
                }
            }
        }
        let sector_mask = if grid.is_2d() { 3 } else { 7 };
        let fits_i32 = grid.count.iter().all(|&c| c <= i32::MAX as usize);
        Ok(Self {
            model,
            prep,
            grid,
            table,
            k,
            kk,
            q,
            cats_nonfree,
            offset_lut,
            neg_idx,
            flat_rm,
            scan: TableSearch::new(&table.offsets, grid),
            reach,
            sector_mask,
            fits_i32,
        })
    }

    /// Upper bound in heap bytes for constructing `Neighbourhood` from `table`.
    pub(crate) fn estimate_bytes(table: &Table, k: usize) -> u64 {
        const MAX_DENSE_SLOTS: usize = 16 * 1024 * 1024;
        let m = table.offsets.len() as u64;
        let kk = (k as u64).saturating_mul(k as u64);
        let flat_rm = m.saturating_mul(kk).saturating_mul(size_of::<f64>() as u64);
        let neg_idx = m.saturating_mul(size_of::<usize>() as u64);
        let table_search =
            m.saturating_mul((size_of::<isize>() + size_of::<[i32; 3]>() + size_of::<u8>()) as u64);
        let lut_bytes = if table.offsets.is_empty() {
            0
        } else {
            let mut max_abs = [0u64; 3];
            for &d in &table.offsets {
                for a in 0..3 {
                    max_abs[a] = max_abs[a].max(d[a].unsigned_abs());
                }
            }
            let dense_cap = table
                .offsets
                .len()
                .saturating_mul(8)
                .clamp(4096, MAX_DENSE_SLOTS);
            let dims_opt = (0..3).try_fold([0usize; 3], |mut dims, a| {
                let ext = usize::try_from(max_abs[a]).ok()?;
                dims[a] = ext.checked_mul(2)?.checked_add(1)?;
                Some(dims)
            });
            if table.offsets.len() < u32::MAX as usize
                && let Some(dim) = dims_opt
                && let Some(total) = dim[0]
                    .checked_mul(dim[1])
                    .and_then(|v| v.checked_mul(dim[2]))
                && total <= dense_cap
            {
                (total as u64).saturating_mul(size_of::<u32>() as u64)
            } else {
                let buckets = (table.offsets.len() * 8 / 7 + 1).next_power_of_two().max(8);
                (buckets as u64)
                    .saturating_mul((size_of::<([i64; 3], usize)>() + 1) as u64)
                    .saturating_add(64)
            }
        };
        let prep_bytes = kk
            .saturating_mul(6 * size_of::<f64>() as u64)
            .saturating_add((k as u64).saturating_mul(size_of::<f64>() as u64))
            .saturating_add(512);
        flat_rm
            .saturating_add(neg_idx)
            .saturating_add(table_search)
            .saturating_add(lut_bytes)
            .saturating_add(prep_bytes)
    }

    #[inline]
    pub fn table_len(&self) -> usize {
        self.table.offsets.len()
    }

    #[inline]
    pub fn fits_i32(&self) -> bool {
        self.fits_i32
    }

    #[inline]
    pub fn reach(&self) -> [usize; 3] {
        self.reach
    }

    #[inline]
    pub fn lookup(&self, d: [i64; 3]) -> Option<usize> {
        self.offset_lut.get(d)
    }

    #[inline]
    pub fn neg_index(&self, idx: usize) -> usize {
        self.neg_idx[idx]
    }

    #[inline]
    pub fn table_rm(&self, idx: usize) -> &[f64] {
        let start = idx * self.kk;
        &self.flat_rm[start..start + self.kk]
    }

    /// The first `max_data` informed cells in table order around `ijk`, at most `max_per_octant`
    /// per octant when positive; `out` receives `(table_idx, offset from cell, code)`.
    #[inline]
    pub fn search_ijk(
        &self,
        ijk: [usize; 3],
        informed: &[Code],
        max_data: usize,
        max_per_octant: usize,
        out: &mut Vec<(usize, [i64; 3], Code)>,
    ) {
        out.clear();
        self.scan
            .scan(ijk, informed, max_data, max_per_octant, |t, d, c| {
                out.push((t, d, c))
            });
    }

    /// Exact table-order neighbour selection from an arbitrary slice of informed `([i32; 3], Code)`
    /// cells, 100% bit-identical to `search_ijk`.
    pub fn search_slice(
        &self,
        ijk: [usize; 3],
        candidates: &[([i32; 3], Code)],
        max_data: usize,
        max_per_octant: usize,
        out: &mut Vec<(usize, [i64; 3], Code)>,
    ) {
        out.clear();
        if max_data == 0 || candidates.is_empty() || self.table.offsets.is_empty() {
            return;
        }
        let source = SliceSource {
            offset_lut: &self.offset_lut,
            candidates,
            ix: ijk[0] as i64,
            iy: ijk[1] as i64,
            iz: ijk[2] as i64,
        };
        collect_candidates(max_data, max_per_octant, self.sector_mask, out, &source);
    }
}

trait CandidateSource {
    fn visit<F: FnMut(usize, [i64; 3], Code)>(&self, push: F);
}

struct SliceSource<'a> {
    offset_lut: &'a OffsetLut,
    candidates: &'a [([i32; 3], Code)],
    ix: i64,
    iy: i64,
    iz: i64,
}

impl CandidateSource for SliceSource<'_> {
    #[inline]
    fn visit<F: FnMut(usize, [i64; 3], Code)>(&self, mut push: F) {
        for &(h, code) in self.candidates {
            let d = [
                h[0] as i64 - self.ix,
                h[1] as i64 - self.iy,
                h[2] as i64 - self.iz,
            ];
            if let Some(t) = self.offset_lut.get(d) {
                push(t, d, code);
            }
        }
    }
}

struct Grid3DSource<'a> {
    offset_lut: &'a OffsetLut,
    offsets: &'a [u32],
    items: &'a [([i32; 3], Code)],
    bx_n: usize,
    by_n: usize,
    lo_x: usize,
    hi_x: usize,
    lo_y: usize,
    hi_y: usize,
    lo_z: usize,
    hi_z: usize,
    ix: i64,
    iy: i64,
    iz: i64,
}

impl CandidateSource for Grid3DSource<'_> {
    #[inline]
    fn visit<F: FnMut(usize, [i64; 3], Code)>(&self, mut push: F) {
        for bz in self.lo_z..=self.hi_z {
            let z_base = bz * self.by_n;
            for by in self.lo_y..=self.hi_y {
                let yz_base = (z_base + by) * self.bx_n;
                let start = self.offsets[yz_base + self.lo_x] as usize;
                let end = self.offsets[yz_base + self.hi_x + 1] as usize;
                for &(h, code) in &self.items[start..end] {
                    let d = [
                        h[0] as i64 - self.ix,
                        h[1] as i64 - self.iy,
                        h[2] as i64 - self.iz,
                    ];
                    if let Some(t) = self.offset_lut.get(d) {
                        push(t, d, code);
                    }
                }
            }
        }
    }
}

/// Dispatches candidate collection once outside the candidate loop with full static inlining,
/// avoiding enum-variant stack bloat, indirect calls, and per-candidate mode branching while
/// matching `TableSearch::scan` bit-identically.
#[inline]
fn collect_candidates<S: CandidateSource>(
    max_data: usize,
    max_per_octant: usize,
    sector_mask: u8,
    out: &mut Vec<(usize, [i64; 3], Code)>,
    source: &S,
) {
    if max_per_octant == 0 || max_per_octant >= max_data {
        if max_data <= STACK_TOP_K_CAP {
            let mut worst_t = usize::MAX;
            source.visit(|t, d, code| {
                if out.len() < max_data {
                    out.push((t, d, code));
                    if out.len() == max_data {
                        out.sort_unstable_by_key(|x| x.0);
                        worst_t = out[max_data - 1].0;
                    }
                } else if t < worst_t {
                    let mut pos = max_data - 1;
                    while pos > 0 && out[pos - 1].0 > t {
                        out[pos] = out[pos - 1];
                        pos -= 1;
                    }
                    out[pos] = (t, d, code);
                    worst_t = out[max_data - 1].0;
                }
            });
            if out.len() < max_data {
                out.sort_unstable_by_key(|x| x.0);
            }
        } else {
            let prune_at = max_data.saturating_mul(2);
            source.visit(|t, d, code| {
                out.push((t, d, code));
                if out.len() >= prune_at {
                    out.select_nth_unstable_by_key(max_data, |x| x.0);
                    out.truncate(max_data);
                }
            });
            if out.len() > max_data {
                out.select_nth_unstable_by_key(max_data, |x| x.0);
                out.truncate(max_data);
            }
            out.sort_unstable_by_key(|x| x.0);
        }
    } else if max_per_octant <= STACK_PER_SECTOR_CAP {
        let cap = max_per_octant;
        let smask = sector_mask as usize;
        let mut buf = [(0usize, [0i64; 3], 0 as Code); 8 * STACK_PER_SECTOR_CAP];
        let mut counts = [0usize; 8];
        let mut worst = [usize::MAX; 8];
        source.visit(|t, d, code| {
            let s = octant(d) & smask;
            let base = s * cap;
            let cnt = counts[s];
            if cnt < cap {
                buf[base + cnt] = (t, d, code);
                let new_cnt = cnt + 1;
                counts[s] = new_cnt;
                if new_cnt == cap {
                    buf[base..base + cap].sort_unstable_by_key(|x| x.0);
                    worst[s] = buf[base + cap - 1].0;
                }
            } else if t < worst[s] {
                let mut pos = cap - 1;
                while pos > 0 && buf[base + pos - 1].0 > t {
                    buf[base + pos] = buf[base + pos - 1];
                    pos -= 1;
                }
                buf[base + pos] = (t, d, code);
                worst[s] = buf[base + cap - 1].0;
            }
        });
        let n_sectors = smask + 1;
        for (s, &cnt) in counts.iter().enumerate().take(n_sectors) {
            let base = s * cap;
            out.extend_from_slice(&buf[base..base + cnt]);
        }
        out.sort_unstable_by_key(|x| x.0);
        out.truncate(max_data);
    } else {
        let smask = sector_mask as usize;
        source.visit(|t, d, code| {
            out.push((t, d, code));
        });
        out.sort_unstable_by_key(|x| x.0);
        let mut per_sector = [0usize; 8];
        let mut write = 0usize;
        for read in 0..out.len() {
            let entry = out[read];
            let s = octant(entry.1) & smask;
            if per_sector[s] < max_per_octant {
                per_sector[s] += 1;
                out[write] = entry;
                write += 1;
                if write == max_data {
                    break;
                }
            }
        }
        out.truncate(write);
    }
}

/// Spatial index over static hard data for `predict`. Automatically picks empty, flat, 3D CSR
/// cell-list, or full `TableSearch` depending on hard-data sparsity relative to the table size.
pub(crate) enum SparseIndex {
    Empty,
    Flat(Vec<([i32; 3], Code)>),
    Grid3D {
        count: [usize; 3],
        cell_size: [usize; 3],
        n_buckets: [usize; 3],
        offsets: Vec<u32>,
        items: Vec<([i32; 3], Code)>,
    },
    TableScan,
}

impl SparseIndex {
    const FLAT_CUTOFF: usize = 64;
    const MAX_BUCKETS_FLOOR: usize = 4096;

    /// Upper bound in heap bytes for `SparseIndex::build`.
    pub fn estimate_bytes(n_hard: usize, table_len: usize) -> u64 {
        if n_hard == 0 || n_hard >= table_len / 4 {
            return 0;
        }
        let items = (n_hard as u64).saturating_mul(size_of::<([i32; 3], Code)>() as u64);
        if n_hard <= Self::FLAT_CUTOFF {
            items
        } else {
            let max_buckets = Self::MAX_BUCKETS_FLOOR.max(n_hard.saturating_mul(4)) as u64;
            items.saturating_add(
                max_buckets
                    .saturating_add(1)
                    .saturating_mul(size_of::<u32>() as u64),
            )
        }
    }

    pub fn build(grid: &Grid, hard: &Snapped, nb: &Neighbourhood<'_>) -> Self {
        let n_hard = hard.cells.len();
        if n_hard == 0 {
            return Self::Empty;
        }
        let m = nb.table_len();
        if m == 0 || !nb.fits_i32() || n_hard >= m / 4 || n_hard > u32::MAX as usize {
            return Self::TableScan;
        }
        if n_hard <= Self::FLAT_CUTOFF {
            let mut items = Vec::with_capacity(n_hard);
            for (&cell, &code) in hard.cells.iter().zip(&hard.codes) {
                let ijk = grid.ijk(cell);
                items.push(([ijk[0] as i32, ijk[1] as i32, ijk[2] as i32], code));
            }
            return Self::Flat(items);
        }

        let reach = nb.reach();
        let count = grid.count;
        let mut cell_size = [reach[0].max(1), reach[1].max(1), reach[2].max(1)];
        let max_buckets = Self::MAX_BUCKETS_FLOOR.max(n_hard.saturating_mul(4));
        let mut n_buckets = [
            count[0].div_ceil(cell_size[0]).max(1),
            count[1].div_ceil(cell_size[1]).max(1),
            count[2].div_ceil(cell_size[2]).max(1),
        ];
        loop {
            let total = n_buckets[0]
                .saturating_mul(n_buckets[1])
                .saturating_mul(n_buckets[2]);
            if total <= max_buckets {
                break;
            }
            // Double the cell size along the axis with the most buckets.
            let mut best_a = 0;
            if n_buckets[1] > n_buckets[best_a] {
                best_a = 1;
            }
            if n_buckets[2] > n_buckets[best_a] {
                best_a = 2;
            }
            if n_buckets[best_a] <= 1 {
                break;
            }
            cell_size[best_a] = cell_size[best_a].saturating_mul(2);
            n_buckets[best_a] = count[best_a].div_ceil(cell_size[best_a]).max(1);
        }

        let total_buckets = n_buckets[0] * n_buckets[1] * n_buckets[2];
        if total_buckets <= 1 {
            let mut items = Vec::with_capacity(n_hard);
            for (&cell, &code) in hard.cells.iter().zip(&hard.codes) {
                let ijk = grid.ijk(cell);
                items.push(([ijk[0] as i32, ijk[1] as i32, ijk[2] as i32], code));
            }
            return Self::Flat(items);
        }

        let [bx_n, by_n, _] = n_buckets;
        let mut counts = vec![0u32; total_buckets];
        for &cell in &hard.cells {
            let ijk = grid.ijk(cell);
            let bx = ijk[0] / cell_size[0];
            let by = ijk[1] / cell_size[1];
            let bz = ijk[2] / cell_size[2];
            counts[bx + bx_n * (by + by_n * bz)] += 1;
        }
        let mut offsets = vec![0u32; total_buckets + 1];
        let mut acc = 0u32;
        for (b, &cnt) in counts.iter().enumerate() {
            offsets[b] = acc;
            acc += cnt;
        }
        offsets[total_buckets] = acc;

        let mut cursor = offsets[..total_buckets].to_vec();
        let mut items = vec![([0i32; 3], 0 as Code); n_hard];
        for (&cell, &code) in hard.cells.iter().zip(&hard.codes) {
            let ijk = grid.ijk(cell);
            let bx = ijk[0] / cell_size[0];
            let by = ijk[1] / cell_size[1];
            let bz = ijk[2] / cell_size[2];
            let b = bx + bx_n * (by + by_n * bz);
            let pos = cursor[b] as usize;
            cursor[b] += 1;
            items[pos] = ([ijk[0] as i32, ijk[1] as i32, ijk[2] as i32], code);
        }

        Self::Grid3D {
            count,
            cell_size,
            n_buckets,
            offsets,
            items,
        }
    }

    #[inline]
    pub fn search(
        &self,
        nb: &Neighbourhood<'_>,
        cell: usize,
        informed: &[Code],
        max_data: usize,
        max_per_octant: usize,
        out: &mut Vec<(usize, [i64; 3], Code)>,
    ) {
        match self {
            Self::Empty => out.clear(),
            Self::Flat(items) => {
                nb.search_slice(nb.grid.ijk(cell), items, max_data, max_per_octant, out);
            }
            Self::Grid3D {
                count,
                cell_size,
                n_buckets,
                offsets,
                items,
            } => {
                out.clear();
                if max_data == 0 || nb.table_len() == 0 {
                    return;
                }
                let ijk = nb.grid.ijk(cell);
                let reach = nb.reach();
                let lo_x = ijk[0].saturating_sub(reach[0]) / cell_size[0];
                let hi_x = ijk[0].saturating_add(reach[0]).min(count[0] - 1) / cell_size[0];
                let lo_y = ijk[1].saturating_sub(reach[1]) / cell_size[1];
                let hi_y = ijk[1].saturating_add(reach[1]).min(count[1] - 1) / cell_size[1];
                let lo_z = ijk[2].saturating_sub(reach[2]) / cell_size[2];
                let hi_z = ijk[2].saturating_add(reach[2]).min(count[2] - 1) / cell_size[2];
                let [bx_n, by_n, _] = *n_buckets;

                let source = Grid3DSource {
                    offset_lut: &nb.offset_lut,
                    offsets,
                    items,
                    bx_n,
                    by_n,
                    lo_x,
                    hi_x,
                    lo_y,
                    hi_y,
                    lo_z,
                    hi_z,
                    ix: ijk[0] as i64,
                    iy: ijk[1] as i64,
                    iz: ijk[2] as i64,
                };
                collect_candidates(max_data, max_per_octant, nb.sector_mask, out, &source);
            }
            Self::TableScan => {
                nb.search_ijk(nb.grid.ijk(cell), informed, max_data, max_per_octant, out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use transiograms_core::{MISSING, Stream};
    use transiograms_transiogram::{TransitionModel, octant};

    #[test]
    fn octants_follow_sign_patterns() {
        assert_eq!(octant([0, 0, 0]), 0);
        assert_eq!(octant([1, 2, 3]), 0);
        assert_eq!(octant([-1, 0, 0]), 1);
        assert_eq!(octant([0, -1, 0]), 2);
        assert_eq!(octant([-1, -1, -1]), 7);
    }

    #[test]
    fn sparse_index_and_slice_search_match_table_scan_bit_identically() {
        let model = TransitionModel::from_geology(
            &[0.5, 0.3, 0.2],
            [&[12.0, 8.0, 6.0], &[10.0, 7.0, 5.0], &[4.0, 2.5, 2.0]],
            [None, None, None],
            2,
            [20.0, 10.0, 5.0],
        )
        .unwrap();

        for (count, n_hard_list) in [
            ([18, 16, 10], vec![0usize, 15, 120]),
            ([24, 20, 1], vec![0usize, 12, 80]),
        ] {
            let grid = Grid::new([0.0; 3], [2.0, 2.0, 1.0], count).unwrap();
            let table = model.table(&grid, 0.05, None).unwrap();
            let nb = Neighbourhood::new(&model, &grid, &table).unwrap();
            let n_cells = grid.n_cells();

            for n_hard in n_hard_list {
                let mut rng = Stream::new(99 + n_hard as u64, &[0]);
                let mut perm: Vec<usize> = (0..n_cells).collect();
                rng.shuffle(&mut perm);
                perm.truncate(n_hard);
                perm.sort_unstable();
                let codes_vec: Vec<Code> = (0..n_hard).map(|_| rng.below(3) as Code).collect();
                let hard = Snapped {
                    cells: perm,
                    codes: codes_vec,
                    conflicts: 0,
                    outside: 0,
                };
                let mut informed = vec![MISSING; n_cells];
                hard.write_to(&mut informed);

                let flat_list: Vec<([i32; 3], Code)> = hard
                    .cells
                    .iter()
                    .zip(&hard.codes)
                    .map(|(&c, &code)| {
                        let ijk = grid.ijk(c);
                        ([ijk[0] as i32, ijk[1] as i32, ijk[2] as i32], code)
                    })
                    .collect();

                let sparse = SparseIndex::build(&grid, &hard, &nb);
                if n_hard == 120 {
                    assert!(
                        matches!(sparse, SparseIndex::Grid3D { .. }),
                        "expected Grid3D for n_hard={n_hard}, table_len={}",
                        nb.table_len()
                    );
                }

                let mut want = Vec::new();
                let mut got_sparse = Vec::new();
                let mut got_slice = Vec::new();

                for max_data in [0usize, 2, 6, 12, 70] {
                    for max_per_octant in [0usize, 1, 2, 4, 10] {
                        for cell in (0..n_cells).step_by((n_cells / 29).max(1)) {
                            nb.search_ijk(
                                grid.ijk(cell),
                                &informed,
                                max_data,
                                max_per_octant,
                                &mut want,
                            );
                            sparse.search(
                                &nb,
                                cell,
                                &informed,
                                max_data,
                                max_per_octant,
                                &mut got_sparse,
                            );
                            nb.search_slice(
                                grid.ijk(cell),
                                &flat_list,
                                max_data,
                                max_per_octant,
                                &mut got_slice,
                            );
                            assert_eq!(
                                got_sparse, want,
                                "SparseIndex mismatch: count={count:?} n_hard={n_hard} max_data={max_data} max_per_octant={max_per_octant} cell={cell}"
                            );
                            assert_eq!(
                                got_slice, want,
                                "search_slice mismatch: count={count:?} n_hard={n_hard} max_data={max_data} max_per_octant={max_per_octant} cell={cell}"
                            );
                        }
                    }
                }
            }
        }
    }
}
