use std::mem::size_of;

use rayon::prelude::*;
use transiograms_core::{Code, Grid, MISSING, Prediction, Result, Snapped, memory};
use transiograms_transiogram::TransitionModel;

use crate::Options;
use crate::conditional::resolve;
use crate::search::Search;

const BLOCK: usize = 4096;
const WHAT: &str = "MCP prediction";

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
    let search = Search::new(&table.offsets, grid, opts.neighbourhood);
    let blocks = n.div_ceil(BLOCK) as u64;
    let computing = (|| {
        memory::sum(&[
            memory::product(&[n64, size_of::<Code>() as u64])?,
            prob_bytes?,
            table.bytes(),
            memory::product(&[
                blocks,
                search.capacity() as u64,
                size_of::<(u32, Code)>() as u64,
            ])?,
        ])
    })();
    memory::check_opt(
        output.zip(computing).map(|(a, b)| a.max(b)),
        opts.memory,
        WHAT,
    )?;

    let mut informed = vec![MISSING; n];
    hard.write_to(&mut informed);
    let p = &model.proportions;
    let transition = |t: u32| table.transition[t as usize].as_slice();
    let mut probabilities = vec![f64::NAN; n * k];
    probabilities
        .par_chunks_mut(BLOCK * k)
        .enumerate()
        .for_each(|(b, block)| {
            let mut found = Vec::with_capacity(search.capacity());
            for (i, row) in block.chunks_mut(k).enumerate() {
                let cell = b * BLOCK + i;
                if mask.is_some_and(|m| !m[cell]) {
                    continue;
                }
                let code = informed[cell];
                if code != MISSING {
                    row.fill(0.0);
                    row[code as usize] = 1.0;
                    continue;
                }
                search.find(grid.ijk(cell), &informed, &mut found);
                resolve(p, &found, transition, row);
            }
        });
    drop(table);
    drop(informed);
    Ok(Prediction::from_probabilities(k, probabilities, 0.0))
}
