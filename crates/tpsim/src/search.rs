//! Closeness-ranked neighbour search over the offset table.

use std::borrow::Cow;
use std::collections::HashMap;

use transiograms_core::{Code, Grid, Mat};
use transiograms_transiogram::{Table, TableSearch, TransitionModel};

/// The offset table with an index for pair lookups; lags outside it fall back to the model.
pub(crate) struct Neighbourhood<'a> {
    pub model: &'a TransitionModel,
    pub grid: &'a Grid,
    pub table: &'a Table,
    index: HashMap<[i64; 3], usize>,
    scan: TableSearch<'a>,
}

impl<'a> Neighbourhood<'a> {
    pub fn new(model: &'a TransitionModel, grid: &'a Grid, table: &'a Table) -> Self {
        let index = table
            .offsets
            .iter()
            .enumerate()
            .map(|(i, &d)| (d, i))
            .collect();
        Self {
            model,
            grid,
            table,
            index,
            scan: TableSearch::new(&table.offsets, grid),
        }
    }

    /// `T(d * size)`.
    pub fn transition(&self, d: [i64; 3]) -> Cow<'_, Mat> {
        if d == [0; 3] {
            return Cow::Owned(Mat::identity(self.model.k(), self.model.k()));
        }
        match self.index.get(&d) {
            Some(&i) => Cow::Borrowed(&self.table.transition[i]),
            None => Cow::Owned(self.model.transition(self.grid.lag(d))),
        }
    }

    /// The first `max_data` informed cells in table order, at most `max_per_octant` per octant
    /// when it is positive; `out` receives `(offset from cell, code)`.
    pub fn search(
        &self,
        cell: usize,
        informed: &[Code],
        max_data: usize,
        max_per_octant: usize,
        out: &mut Vec<([i64; 3], Code)>,
    ) {
        out.clear();
        self.scan.scan(
            self.grid.ijk(cell),
            informed,
            max_data,
            max_per_octant,
            |_, d, c| out.push((d, c)),
        );
    }
}

#[cfg(test)]
mod tests {
    use transiograms_transiogram::octant;

    #[test]
    fn octants_follow_sign_patterns() {
        assert_eq!(octant([0, 0, 0]), 0);
        assert_eq!(octant([1, 2, 3]), 0);
        assert_eq!(octant([-1, 0, 0]), 1);
        assert_eq!(octant([0, -1, 0]), 2);
        assert_eq!(octant([-1, -1, -1]), 7);
    }
}
