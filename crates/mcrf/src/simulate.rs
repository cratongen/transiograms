use std::mem::size_of;

use rayon::prelude::*;
use transiograms_core::rng::{splitmix, tag};
use transiograms_core::{Code, Grid, MISSING, Realizations, Result, Snapped, Stream, memory};
use transiograms_transiogram::{Table, TransitionModel};

use crate::conditional::resolve_flat;
use crate::search::{EarlySparse, FastIjk, HardPoint, Search};
use crate::{Neighbourhood, Options};

const WHAT: &str = "MCRF simulation";
const ROUNDS: usize = 6;

/// Seeded pseudo-random permutation of `0..4^half_bits` (a balanced Feistel network), so the
/// random path costs no memory per cell.
pub(crate) struct Path {
    half_bits: u32,
    keys: [u64; ROUNDS],
}

impl Path {
    pub(crate) fn new(n_cells: usize, stream: &mut Stream) -> Self {
        let mut half_bits = 1;
        while (1u128 << (2 * half_bits)) < n_cells as u128 {
            half_bits += 1;
        }
        Self {
            half_bits,
            keys: std::array::from_fn(|_| stream.next_u64()),
        }
    }

    pub(crate) fn len(&self) -> u64 {
        1 << (2 * self.half_bits)
    }

    pub(crate) fn at(&self, i: u64) -> u64 {
        let mask = (1u64 << self.half_bits) - 1;
        let (mut l, mut r) = (i >> self.half_bits, i & mask);
        for key in self.keys {
            (l, r) = (r, l ^ (splitmix(r ^ key) & mask));
        }
        (l << self.half_bits) | r
    }
}

pub fn simulate(
    model: &TransitionModel,
    grid: &Grid,
    mask: Option<&[bool]>,
    hard: &Snapped,
    opts: &Options,
) -> Result<Realizations> {
    crate::validate(model, grid, mask, hard)?;
    let k = model.k();
    let n_cells = grid.n_cells();
    let n = opts.n_realizations;
    let (n64, k64) = (n as u64, k as u64);
    let fixed = (|| {
        let codes = memory::product(&[n64, n_cells as u64, size_of::<Code>() as u64])?;
        memory::sum(&[codes, memory::product(&[n64, 8])?])
    })();
    memory::check_opt(fixed, opts.memory, WHAT)?;

    let table = crate::prepare_table(model, grid, opts)?;
    let m = table.offsets.len();
    let (m64, offset_bytes) = (m as u64, size_of::<[i64; 3]>() as u64);
    let found = match opts.neighbourhood {
        Neighbourhood::Sectors if grid.is_2d() => 4,
        Neighbourhood::Sectors => 8,
        Neighbourhood::Nearest(q) => q,
    }
    .min(m) as u64;
    let peak = (|| {
        let kk = memory::product(&[k64, k64, 8])?;
        let scratch = memory::sum(&[
            memory::product(&[found, size_of::<(u32, Code)>() as u64])?,
            memory::product(&[k64, 8])?,
        ])?;
        let converting = memory::sum(&[
            table.bytes().saturating_sub(memory::product(&[m64, 8])?),
            memory::product(&[m64, kk])?,
        ])?;
        let running = memory::sum(&[
            fixed?,
            memory::product(&[m64, memory::sum(&[offset_bytes, kk, 1])?])?,
            memory::product(&[n64, scratch])?,
        ])?;
        Some(running.max(converting))
    })();
    memory::check_opt(peak, opts.memory, WHAT)?;

    if n == 0 {
        return Ok(Realizations {
            n: 0,
            n_cells,
            k,
            codes: Vec::new(),
            corrected: Vec::new(),
            objective: Vec::new(),
        });
    }

    let Table {
        offsets,
        closeness,
        transition,
    } = table;
    drop(closeness);
    let mut flat = Vec::with_capacity(m * k * k);
    for t in &transition {
        flat.extend_from_slice(t.as_slice());
    }
    drop(transition);

    let early_lut_cap = opts.memory.map(|budget| {
        let flat_bytes = m64.saturating_mul(k64.saturating_mul(k64).saturating_mul(8));
        let out_bytes = n64
            .saturating_mul(n_cells as u64)
            .saturating_mul(size_of::<Code>() as u64);
        let scratch_bytes = n64.saturating_mul(
            found
                .saturating_mul(size_of::<(u32, Code)>() as u64)
                .saturating_add(k64.saturating_mul(8)),
        );
        let cutoff = EarlySparse::cutoff_for(m, n_cells) as u64;
        let list_bytes = n64
            .saturating_mul(cutoff)
            .saturating_mul(size_of::<HardPoint>() as u64);
        let search_upper = m64.saturating_mul(21);
        let running_need = out_bytes
            .saturating_add(flat_bytes)
            .saturating_add(search_upper)
            .saturating_add(scratch_bytes)
            .saturating_add(list_bytes);
        let build_need = flat_bytes
            .saturating_add(m64.saturating_mul(offset_bytes))
            .saturating_add(search_upper);
        budget
            .saturating_sub(running_need)
            .min(budget.saturating_sub(build_need))
    });
    let early_sparse = EarlySparse::try_new(
        &offsets,
        grid,
        opts.neighbourhood,
        hard.cells.len(),
        early_lut_cap,
    );

    let search = Search::from_offsets(offsets, grid, opts.neighbourhood);
    let fast_ijk = FastIjk::new(grid);
    let p = &model.proportions;

    let mut out = vec![MISSING; n * n_cells];
    out.par_chunks_mut(n_cells.max(1))
        .enumerate()
        .for_each(|(r, codes)| {
            let r = r as u64;
            hard.write_to(codes);
            let path = Path::new(n_cells, &mut Stream::new(opts.seed, &[r, tag::PATH]));
            let mut draw = Stream::new(opts.seed, &[r, tag::DRAW]);
            let mut found = Vec::with_capacity(search.capacity());
            let mut probabilities = vec![0.0; k];
            let mut informed_list: Vec<HardPoint> = if let Some(ref early) = early_sparse {
                let mut list = Vec::with_capacity(early.cutoff());
                for (&cell, &code) in hard.cells.iter().zip(&hard.codes) {
                    let c = fast_ijk.ijk(cell);
                    list.push(HardPoint {
                        ijk: [c[0] as i32, c[1] as i32, c[2] as i32],
                        code,
                    });
                }
                list
            } else {
                Vec::new()
            };
            let mut use_sparse = early_sparse.is_some();

            for i in 0..path.len() {
                let cell = path.at(i) as usize;
                if cell >= n_cells || codes[cell] != MISSING || mask.is_some_and(|ms| !ms[cell]) {
                    continue;
                }
                let ijk = fast_ijk.ijk(cell);
                if use_sparse {
                    let early = early_sparse.as_ref().expect("use_sparse implies Some");
                    early.find(&informed_list, ijk, &mut found);
                    resolve_flat(p, &found, &flat, &mut probabilities);
                    let drawn = draw.categorical(&probabilities) as Code;
                    codes[cell] = drawn;
                    informed_list.push(HardPoint {
                        ijk: [ijk[0] as i32, ijk[1] as i32, ijk[2] as i32],
                        code: drawn,
                    });
                    if informed_list.len() >= early.cutoff() {
                        use_sparse = false;
                        informed_list = Vec::new();
                    }
                } else {
                    search.find_at(cell, ijk, codes, &mut found);
                    resolve_flat(p, &found, &flat, &mut probabilities);
                    codes[cell] = draw.categorical(&probabilities) as Code;
                }
            }
        });

    drop(early_sparse);
    drop(search);
    drop(flat);

    Ok(Realizations {
        n,
        n_cells,
        k,
        codes: out,
        corrected: vec![0.0; n],
        objective: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_is_a_bijection_by_brute_force() {
        for n_cells in [1usize, 2, 3, 4, 5, 15, 16, 17, 63, 64, 65, 1000] {
            for seed in 0..5 {
                let path = Path::new(n_cells, &mut Stream::new(seed, &[tag::PATH]));
                assert!(path.len() >= n_cells as u64 && path.len() < 4 * n_cells.max(2) as u64);
                let mut seen = vec![false; path.len() as usize];
                for i in 0..path.len() {
                    let c = path.at(i) as usize;
                    assert!(!seen[c], "n_cells {n_cells} seed {seed}: {c} visited twice");
                    seen[c] = true;
                }
            }
        }
    }

    #[test]
    fn first_cell_of_the_path_is_uniform() {
        let n_cells = 5usize;
        let draws = 50_000u64;
        let mut counts = [0f64; 5];
        for seed in 0..draws {
            let path = Path::new(n_cells, &mut Stream::new(seed, &[0, tag::PATH]));
            let first = (0..path.len())
                .map(|i| path.at(i) as usize)
                .find(|&c| c < n_cells)
                .unwrap();
            counts[first] += 1.0;
        }
        let expected = draws as f64 / n_cells as f64;
        let chi2: f64 = counts
            .iter()
            .map(|c| (c - expected).powi(2) / expected)
            .sum();
        assert!(
            chi2 < 18.47,
            "chi-square {chi2} with 4 dof, counts {counts:?}"
        );
    }
}
