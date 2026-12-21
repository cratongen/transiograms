//! Sector (quadrant or octant) and nearest-neighbour search over the offset table.

use transiograms_core::{Code, Grid};
use transiograms_transiogram::TableSearch;

use crate::Neighbourhood;

pub(crate) struct Search<'a> {
    inner: TableSearch<'a>,
    neighbourhood: Neighbourhood,
    n_offsets: usize,
}

impl<'a> Search<'a> {
    /// `offsets` must be in table order and hold fewer than `u32::MAX` entries.
    pub(crate) fn new(offsets: &'a [[i64; 3]], grid: &Grid, neighbourhood: Neighbourhood) -> Self {
        Self {
            inner: TableSearch::new(offsets, grid),
            neighbourhood,
            n_offsets: offsets.len(),
        }
    }

    /// Upper bound on the neighbours `find` returns, so a buffer of this capacity never grows.
    pub(crate) fn capacity(&self) -> usize {
        self.wanted().min(self.n_offsets)
    }

    fn wanted(&self) -> usize {
        match self.neighbourhood {
            Neighbourhood::Sectors => self.inner.reachable_sectors(),
            Neighbourhood::Nearest(n) => n,
        }
    }

    /// Informed neighbours of `ijk` as `(table index, code)` in table order (closeness descending).
    pub(crate) fn find(&self, ijk: [usize; 3], informed: &[Code], out: &mut Vec<(u32, Code)>) {
        out.clear();
        let cap = usize::from(matches!(self.neighbourhood, Neighbourhood::Sectors));
        self.inner
            .scan(ijk, informed, self.wanted(), cap, |t, _, c| {
                out.push((t as u32, c));
            });
    }
}
