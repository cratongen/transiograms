use std::mem::size_of;

use rayon::prelude::*;
use transiograms_core::{Code, Grid, MISSING, Prediction, Result, Snapped, memory};
use transiograms_transiogram::{Table, TransitionModel};

use crate::conditional::resolve_flat;
use crate::search::{Search, SparseSearch};
use crate::{Neighbourhood, Options};

const BLOCK: usize = 4096;
const WHAT: &str = "MCP prediction";

enum PredictorSearch {
    Sparse(SparseSearch),
    Dense(Search),
}

impl PredictorSearch {
    fn capacity(&self) -> usize {
        match self {
            Self::Sparse(s) => s.capacity(),
            Self::Dense(d) => d.capacity(),
        }
    }
}

pub fn predict(
    model: &TransitionModel,
    grid: &Grid,
    mask: Option<&[bool]>,
    hard: &Snapped,
    opts: &Options,
) -> Result<Prediction> {
    crate::validate(model, grid, mask, hard)?;
    let k = model.k();
    let n = grid.n_cells();
    let (n64, k64) = (n as u64, k as u64);
    let prob_bytes = memory::product(&[n64, k64, 8]);
    let output = prob_bytes.and_then(|p| memory::sum(&[p, memory::product(&[n64, 12])?]));
    memory::check_opt(output, opts.memory, WHAT)?;

    let table = crate::prepare_table(model, grid, opts)?;
    let m = table.offsets.len();
    let search_cap = match opts.neighbourhood {
        Neighbourhood::Sectors if grid.is_2d() => 4,
        Neighbourhood::Sectors => 8,
        Neighbourhood::Nearest(q) => q,
    }
    .min(m);
    let blocks = n.div_ceil(BLOCK) as u64;
    let computing = (|| {
        memory::sum(&[
            memory::product(&[n64, size_of::<Code>() as u64])?,
            prob_bytes?,
            table.bytes(),
            memory::product(&[blocks, search_cap as u64, size_of::<(u32, Code)>() as u64])?,
        ])
    })();
    memory::check_opt(
        output.zip(computing).map(|(a, b)| a.max(b)),
        opts.memory,
        WHAT,
    )?;

    let p = &model.proportions;
    if hard.cells.is_empty() || m == 0 {
        drop(table);
        let mut p_norm = vec![0.0; k];
        resolve_flat(p, &[], &[], &mut p_norm);
        let mut probabilities = vec![f64::NAN; n * k];
        probabilities
            .par_chunks_mut(BLOCK * k)
            .enumerate()
            .for_each(|(b, block)| {
                let base = b * BLOCK;
                for (i, row) in block.chunks_mut(k).enumerate() {
                    if mask.is_some_and(|ms| !ms[base + i]) {
                        continue;
                    }
                    row.copy_from_slice(&p_norm);
                }
            });
        for (&cell, &code) in hard.cells.iter().zip(&hard.codes) {
            let row = &mut probabilities[cell * k..(cell + 1) * k];
            row.fill(0.0);
            row[code as usize] = 1.0;
        }
        return Ok(Prediction::from_probabilities(k, probabilities, 0.0));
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

    let n_hard = hard.cells.len();
    let want_sparse = m >= 64
        && (n_hard < m / 4
            || (n_hard as u128)
                .saturating_mul(n_hard as u128)
                .saturating_mul(m as u128)
                < (n as u128).saturating_mul(n as u128));
    let sparse_budget = opts.memory.map(|budget| {
        let live = n64
            .saturating_mul(
                k64.saturating_mul(8)
                    .saturating_add(size_of::<Code>() as u64),
            )
            .saturating_add((m as u64).saturating_mul(k64.saturating_mul(k64).saturating_mul(8)));
        budget.saturating_sub(live)
    });
    let search = if want_sparse
        && let Some(sp) =
            SparseSearch::try_new(&offsets, grid, hard, opts.neighbourhood, sparse_budget)
    {
        drop(offsets);
        PredictorSearch::Sparse(sp)
    } else {
        PredictorSearch::Dense(Search::from_offsets(offsets, grid, opts.neighbourhood))
    };

    let mut informed = vec![MISSING; n];
    hard.write_to(&mut informed);
    let mut probabilities = vec![f64::NAN; n * k];
    let [nx, ny, _] = grid.count;
    probabilities
        .par_chunks_mut(BLOCK * k)
        .enumerate()
        .for_each(|(b, block)| {
            let mut found = Vec::with_capacity(search.capacity());
            let start_cell = b * BLOCK;
            let mut ijk = grid.ijk(start_cell);
            for (i, row) in block.chunks_mut(k).enumerate() {
                let cell = start_cell + i;
                let cur = ijk;
                ijk[0] += 1;
                if ijk[0] == nx {
                    ijk[0] = 0;
                    ijk[1] += 1;
                    if ijk[1] == ny {
                        ijk[1] = 0;
                        ijk[2] += 1;
                    }
                }
                if mask.is_some_and(|ms| !ms[cell]) {
                    continue;
                }
                let code = informed[cell];
                if code != MISSING {
                    row.fill(0.0);
                    row[code as usize] = 1.0;
                    continue;
                }
                match &search {
                    PredictorSearch::Sparse(sp) => sp.find(cur, &mut found),
                    PredictorSearch::Dense(ds) => ds.find_at(cell, cur, &informed, &mut found),
                }
                resolve_flat(p, &found, &flat, row);
            }
        });
    drop(search);
    drop(flat);
    drop(informed);
    Ok(Prediction::from_probabilities(k, probabilities, 0.0))
}
