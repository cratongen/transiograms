use std::mem::size_of;

use rayon::prelude::*;
use transiograms_core::rng::tag;
use transiograms_core::{
    Code, Grid, MISSING, Realizations, Result, Snapped, Stream, invalid, memory,
};
use transiograms_transiogram::TransitionModel;

use crate::Options;
use crate::cokriging::{CokrigingWorkspace, cokrige_offsets_into, correct};
use crate::quench::quench;
use crate::search::Neighbourhood;

const MAX_SPARSE_INFORMED: usize = 512;

/// Peak bytes of one quench beside the codes: the cell list, its shuffled copy, the lags, the
/// pair counts and cached row costs (rebuilt once in tests), for at most 13 lags.
fn quench_bytes(k: usize, cells: u64) -> u64 {
    let k = k as u64;
    cells
        .saturating_mul(2 * 8)
        .saturating_add(13 * (4 * k * k * 8 + 4 * k * 8 + 64) + 4 * k * 8 + (1 << 10))
}

pub fn simulate(
    model: &TransitionModel,
    grid: &Grid,
    mask: Option<&[bool]>,
    hard: &Snapped,
    opts: &Options,
) -> Result<Realizations> {
    let k = crate::check_inputs(model, grid, mask, hard, opts)?;
    let n = opts.n_realizations;
    if n == 0 {
        return invalid("n_realizations must be at least 1");
    }
    let n_cells = grid.n_cells();
    let active = mask.map_or(n_cells, |m| m.iter().filter(|&&a| a).count());
    let path_len = active - hard.cells.len();
    let in_flight = n.min(rayon::current_num_threads()) as u64;
    let sparse_bytes =
        (MAX_SPARSE_INFORMED * size_of::<([i32; 3], Code)>() + k * size_of::<f64>()) as u64;
    let per_realization = (path_len as u64).saturating_mul(8).saturating_add(
        opts.quench.as_ref().map_or(sparse_bytes, |_| {
            quench_bytes(k, path_len as u64).max(sparse_bytes)
        }),
    );
    let history = opts.quench.as_ref().map_or(0, |q| {
        (q.max_iter as u64).saturating_add(1).saturating_mul(3 * 8)
    });
    let per_output =
        (size_of::<Result<(f64, Vec<f64>)>>() + size_of::<f64>() + size_of::<Vec<f64>>()) as u64
            + history;
    let held = (|| {
        let codes = memory::product(&[n as u64, n_cells as u64, size_of::<Code>() as u64])?;
        let out = memory::product(&[n as u64, per_output])?;
        let run = memory::product(&[in_flight, per_realization])?;
        memory::sum(&[codes, n_cells as u64, out, run])
    })();
    let budget = opts.memory.or_else(memory::available_bytes);
    memory::check_opt(held, budget, "tprogs_simulate realizations")?;
    let (table, max_data) =
        crate::search_table(model, grid, opts, budget, held.unwrap_or(u64::MAX))?;
    let nb = Neighbourhood::new(model, grid, &table)?;
    let mut frozen = vec![false; n_cells];
    for &cell in &hard.cells {
        frozen[cell] = true;
    }
    let Some(total) = n.checked_mul(n_cells) else {
        return invalid(format!(
            "{n} realizations of {n_cells} cells overflow the address space"
        ));
    };
    let sparse_cutoff = MAX_SPARSE_INFORMED.min(nb.table_len() / 8);
    let use_early_sparse = sparse_cutoff > 0 && hard.cells.len() <= sparse_cutoff && nb.fits_i32();
    let mut codes = vec![MISSING; total];
    let runs: Vec<Result<(f64, Vec<f64>)>> = codes
        .par_chunks_mut(n_cells)
        .enumerate()
        .map(|(r, codes)| {
            let r = r as u64;
            hard.write_to(codes);
            let mut order = Vec::with_capacity(path_len);
            order.extend((0..n_cells).filter(|&c| !frozen[c] && mask.is_none_or(|m| m[c])));
            Stream::new(opts.seed, &[r, tag::PATH]).shuffle(&mut order);
            let mut draw = Stream::new(opts.seed, &[r, tag::DRAW]);
            let mut ws = CokrigingWorkspace::new(max_data, k);
            let mut pr = vec![0.0; k];
            let mut informed_list = if use_early_sparse {
                let mut list = Vec::with_capacity(sparse_cutoff);
                for (&cell, &code) in hard.cells.iter().zip(&hard.codes) {
                    let ijk = grid.ijk(cell);
                    list.push(([ijk[0] as i32, ijk[1] as i32, ijk[2] as i32], code));
                }
                Some(list)
            } else {
                None
            };
            let mut corrected = 0usize;
            for &cell in &order {
                let ijk = grid.ijk(cell);
                if let Some(list) = informed_list.as_ref() {
                    nb.search_slice(ijk, list, max_data, opts.max_per_octant, &mut ws.data);
                } else {
                    nb.search_ijk(ijk, codes, max_data, opts.max_per_octant, &mut ws.data);
                }
                cokrige_offsets_into(&nb, &mut ws, opts.svd_cutoff, &mut pr)?;
                if correct(&mut pr) {
                    corrected += 1;
                }
                let code = draw.categorical(&pr) as Code;
                codes[cell] = code;
                if let Some(list) = informed_list.as_mut() {
                    if list.len() < sparse_cutoff {
                        list.push(([ijk[0] as i32, ijk[1] as i32, ijk[2] as i32], code));
                    } else {
                        informed_list = None;
                    }
                }
            }
            let fraction = if order.is_empty() {
                0.0
            } else {
                corrected as f64 / order.len() as f64
            };
            drop(informed_list);
            drop(ws);
            drop(pr);
            drop(order);
            let objective = match &opts.quench {
                Some(q) => quench(codes, &frozen, grid, mask, model, q, opts.seed, r)?,
                None => vec![],
            };
            Ok((fraction, objective))
        })
        .collect();
    let mut corrected = Vec::with_capacity(n);
    let mut objective = Vec::with_capacity(n);
    for run in runs {
        let (c, o) = run?;
        corrected.push(c);
        objective.push(o);
    }
    Ok(Realizations {
        n,
        n_cells,
        k,
        codes,
        corrected,
        objective,
    })
}
