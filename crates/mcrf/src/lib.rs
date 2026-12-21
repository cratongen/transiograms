//! Markov chain random field simulation and Markov-type categorical prediction (Li and Zhang
//! Eq. 14) on grids.

pub mod conditional;
pub mod predict;
pub mod search;
pub mod simulate;

pub use conditional::{conditional, conditional_eq13};
pub use predict::predict;
pub use simulate::simulate;

use transiograms_core::matrix::check_probabilities;
use transiograms_core::{Grid, Result, Snapped, invalid};
use transiograms_transiogram::{Table, TransitionModel};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Neighbourhood {
    /// Quadrants in 2D, octants in 3D.
    Sectors,
    Nearest(usize),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub neighbourhood: Neighbourhood,
    pub closeness_limit: f64,
    pub n_realizations: usize,
    pub seed: u64,
    pub memory: Option<u64>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            neighbourhood: Neighbourhood::Sectors,
            closeness_limit: 0.01,
            n_realizations: 1,
            seed: 0,
            memory: None,
        }
    }
}

/// Validates the inputs without allocating.
pub(crate) fn validate(
    model: &TransitionModel,
    grid: &Grid,
    mask: Option<&[bool]>,
    hard: &Snapped,
) -> Result<()> {
    let k = model.k();
    check_probabilities(&model.proportions, k)?;
    grid.check_mask(mask)?;
    hard.validate(grid, mask, k, true)
}

/// Builds the offset table and checks that its length fits in `u32`.
pub(crate) fn prepare_table(model: &TransitionModel, grid: &Grid, opts: &Options) -> Result<Table> {
    transiograms_core::error::check_unit_oc(opts.closeness_limit, "closeness_limit")?;
    let table = model.table(grid, opts.closeness_limit, opts.memory)?;
    let m = table.offsets.len();
    if m >= u32::MAX as usize {
        return invalid(format!(
            "{m} table offsets exceed the {} supported",
            u32::MAX
        ));
    }
    Ok(table)
}
