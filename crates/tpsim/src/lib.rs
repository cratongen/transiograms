//! Transition-probability cokriging, sequential indicator simulation and zero-temperature
//! quenching on grids (T-PROGS).

pub mod cokriging;
pub mod quench;
pub mod search;
pub mod sis;

pub use cokriging::{cokrige, correct, predict};
pub use quench::{objective, quench, quench_lags};
pub use sis::simulate;

use transiograms_core::error::{check_non_negative, check_unit_oc};
use transiograms_core::{Code, Error, Grid, Result, Snapped, invalid, memory};
use transiograms_transiogram::{Table, TransitionModel};

#[derive(Clone, Debug, PartialEq)]
pub struct QuenchOptions {
    pub max_iter: usize,
    pub limit: f64,
    pub tol: f64,
    pub proportion_weight: f64,
}

impl Default for QuenchOptions {
    fn default() -> Self {
        Self {
            max_iter: 3,
            limit: 0.4,
            tol: 1e-3,
            proportion_weight: 1.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub n_realizations: usize,
    pub seed: u64,
    /// Even.
    pub max_data: usize,
    pub closeness_limit: f64,
    /// 0 = no cap.
    pub max_per_octant: usize,
    /// Relative to the largest singular value.
    pub svd_cutoff: f64,
    pub quench: Option<QuenchOptions>,
    pub memory: Option<u64>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            n_realizations: 1,
            seed: 0,
            max_data: 12,
            closeness_limit: 0.01,
            max_per_octant: 0,
            svd_cutoff: 1e-8,
            quench: Some(QuenchOptions::default()),
            memory: None,
        }
    }
}

/// Validates the shared inputs of `predict` and `simulate`; returns `k`.
pub(crate) fn check_inputs(
    model: &TransitionModel,
    grid: &Grid,
    mask: Option<&[bool]>,
    hard: &Snapped,
    opts: &Options,
) -> Result<usize> {
    let k = model.k();
    grid.check_mask(mask)?;
    hard.validate(grid, mask, k, false).map_err(|e| {
        if let Error::InvalidInput(ref m) = e
            && let Some(cell) = m.strip_prefix("duplicate hard cell ")
        {
            Error::InvalidInput(format!(
                "hard cell {cell} appears more than once; give each cell one code"
            ))
        } else {
            e
        }
    })?;
    if !opts.max_data.is_multiple_of(2) {
        return invalid(format!("max_data must be even, got {}", opts.max_data));
    }
    check_unit_oc(opts.closeness_limit, "closeness_limit")?;
    check_svd_cutoff(opts.svd_cutoff)?;
    if let Some(q) = &opts.quench {
        check_quench(q)?;
    }
    Ok(k)
}

pub(crate) fn check_svd_cutoff(svd_cutoff: f64) -> Result<()> {
    check_non_negative(svd_cutoff, "svd_cutoff")?;
    if svd_cutoff >= 1.0 {
        return invalid(format!(
            "svd_cutoff = {svd_cutoff} must be strictly less than 1"
        ));
    }
    Ok(())
}

/// Peak bytes of one cokriging workspace with `n` data: the transposed reduced system `AT`, its
/// LU copy, optional SVD fallback buffers, vectors, search list, and direct-mapped out-of-table
/// lag cache.
pub(crate) fn system_bytes(n: usize, k: usize) -> u64 {
    let m = (n as u64).saturating_mul(k as u64);
    let cache = if n >= 2 {
        cokriging::CokrigingWorkspace::cache_bytes(k)
    } else {
        0
    };
    m.saturating_mul(m)
        .saturating_mul(6 * 8)
        .saturating_add(m.saturating_mul(16 * (k as u64 + 1) * 8))
        .saturating_add((n as u64).saturating_mul(size_of::<(usize, [i64; 3], Code)>() as u64))
        .saturating_add(cache)
        .saturating_add(1 << 12)
}

/// The search table, built within what `held` bytes leave of `budget`, and `max_data` capped at
/// its length (the search never returns more), after checking that `held`, the table, its
/// neighbourhood structures and one cokriging workspace per thread fit in `budget`.
pub(crate) fn search_table(
    model: &TransitionModel,
    grid: &Grid,
    opts: &Options,
    budget: Option<u64>,
    held: u64,
) -> Result<(Table, usize)> {
    let table = model.table(
        grid,
        opts.closeness_limit,
        budget.map(|b| b.saturating_sub(held)),
    )?;
    let n = opts.max_data.min(table.offsets.len());
    let nb_bytes = search::Neighbourhood::estimate_bytes(&table, model.k());
    let threads = rayon::current_num_threads() as u64;
    let needed = held
        .saturating_add(table.bytes())
        .saturating_add(nb_bytes)
        .saturating_add(threads.saturating_mul(system_bytes(n, model.k())));
    memory::check(needed, budget, "tpsim search table and cokriging systems")?;
    Ok((table, n))
}

pub(crate) fn check_quench(q: &QuenchOptions) -> Result<()> {
    check_unit_oc(q.limit, "quench limit")?;
    check_non_negative(q.tol, "quench tol")?;
    check_non_negative(q.proportion_weight, "proportion_weight")
}
