//! `Prediction`, `Realizations`, `tp_cokriging` and `tprogs_simulate`.

use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;
use transiograms_core::{Categories, Grid, MISSING, Prediction, Realizations, Snapped, memory};
use transiograms_tpsim::{Options, QuenchOptions};
use transiograms_transiogram::TransitionModel;

use crate::args::{codes_i64, resolve_points, to_rust, vec1};
use crate::core::{json, unjson};
use crate::invalid;
use crate::protocol::grid_dict;
use crate::transiogram::PyTransitionModel;

pub(crate) struct HardResolved {
    pub grid: Grid,
    pub snapped: Snapped,
    pub mask: Option<Vec<bool>>,
    pub categories: Option<Categories>,
    pub crs: Option<String>,
    pub length_unit: Option<String>,
}

impl HardResolved {
    pub(crate) fn into_realizations(self, r: Realizations, memory: Option<u64>) -> PyRealizations {
        PyRealizations {
            r,
            memory,
            grid: self.grid,
            categories: self.categories,
            crs: self.crs,
            length_unit: self.length_unit,
        }
    }
}

/// Hard data snapped to the grid and the mask, checked against the model.
pub(crate) fn hard<'py>(
    model: &TransitionModel,
    grid: &Bound<'py, PyAny>,
    xyz: &Bound<'py, PyAny>,
    codes: Option<&Bound<'py, PyAny>>,
    mask: Option<&Bound<'py, PyAny>>,
    data: Option<&Bound<'py, PyAny>>,
) -> PyResult<HardResolved> {
    let (g, proto_mask, grid_crs, grid_lu, _, _) = crate::protocol::resolve_grid_target(grid)?;
    let pts = resolve_points(xyz, codes, None, None, data, false)?;
    let crs = crate::protocol::combine_crs(grid_crs.as_deref(), pts.crs.as_deref())?;
    let length_unit =
        crate::protocol::combine_length_unit(grid_lu.as_deref(), pts.length_unit.as_deref())?;
    if pts.coords.len() != pts.codes.len() {
        return Err(invalid(format!(
            "{} coordinates but {} codes",
            pts.coords.len(),
            pts.codes.len()
        )));
    }
    let k = model.k();
    if let Some(&bad) = pts.codes.iter().find(|&&c| c != MISSING && c as usize >= k) {
        return Err(invalid(format!(
            "code {bad} is not one of the model's {k} categories"
        )));
    }
    let m = crate::protocol::merge_masks(proto_mask, mask, g.n_cells())?;
    let py = grid.py();
    let snapped = py
        .detach(|| g.snap(&pts.coords, &pts.codes, m.as_deref()))
        .map_err(to_rust)?;
    Ok(HardResolved {
        grid: g,
        snapped,
        mask: m,
        categories: pts.categories.filter(|cat| cat.len() == k),
        crs,
        length_unit,
    })
}

fn probabilities<'py>(py: Python<'py>, k: usize, p: &[f64]) -> PyResult<Bound<'py, PyArray2<f64>>> {
    PyArray1::from_slice(py, p).reshape([p.len() / k.max(1), k])
}

fn probabilities_vec<'py>(
    py: Python<'py>,
    k: usize,
    p: Vec<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let rows = p.len() / k.max(1);
    PyArray1::from_vec(py, p).reshape([rows, k])
}

fn valid_codes(c: &[u32], k: usize, what: &str) -> PyResult<()> {
    match c.iter().find(|&&c| c != MISSING && c as usize >= k) {
        Some(bad) => Err(invalid(format!(
            "{what} holds code {bad}, not one of {k} categories"
        ))),
        None => Ok(()),
    }
}

/// Category probabilities at every cell.
///
/// Attributes
/// ----------
/// probabilities : numpy.ndarray
///     ``(n_cells, k)``, rows summing to 1; NaN outside the mask.
/// most_likely : numpy.ndarray
///     int64 most probable category (lowest code on ties), -1 outside the mask.
/// entropy : numpy.ndarray
///     Shannon entropy over ``ln k``, in [0, 1].
/// corrected : float
///     Fraction of cells whose probabilities were clipped to [0, 1] and renormalised.
///
/// Examples
/// --------
/// >>> model = tg.TransitionModel.from_geology(
/// ...     [0.5, 0.3, 0.2], [[40.0, 30.0, 20.0], [40.0, 30.0, 20.0], [4.0, 3.0, 2.0]])
/// >>> grid = tg.Grid((0.0, 0.0, 0.0), (10.0, 10.0, 1.0), (12, 12, 6))
/// >>> xyz, codes = [[55.0, 55.0, 0.5], [55.0, 55.0, 3.5], [5.0, 105.0, 2.5]], [0, 1, 2]
/// >>> cells, hard = grid.snap(xyz, codes)
/// >>> pred = tg.tp_cokriging(model, grid, xyz, codes)
/// >>> pred.probabilities.shape, pred.entropy.shape
/// ((864, 3), (864,))
/// >>> pred.most_likely[cells], hard
/// (array([0, 2, 1]), array([0, 2, 1]))
/// >>> float(pred.corrected) >= 0.0
/// True
/// >>> tg.Prediction.from_json(pred.to_json()).to_json() == pred.to_json()
/// True
#[pyclass(module = "transiograms", name = "Prediction", frozen)]
pub struct PyPrediction(pub Prediction);

py_class_impl! {
    impl PyPrediction {
        fn __repr__(&self) -> String {
            format!(
                "Prediction(n_cells={}, k={}, corrected={})",
                self.0.most_likely.len(),
                self.0.k,
                self.0.corrected
            )
        }
    }
    getters {
        /// ``(n_cells, k)`` category probabilities, rows summing to 1; NaN outside the mask.
        probabilities(self, py) -> PyResult<Bound<'py, PyArray2<f64>>> => probabilities(py, self.0.k, &self.0.probabilities);
        /// int64 most probable category (lowest code on ties), -1 outside the mask.
        most_likely(self, py) -> Bound<'py, PyArray1<i64>> => codes_i64(py, &self.0.most_likely);
        /// Shannon entropy of ``probabilities`` over ``ln k``, in [0, 1].
        entropy(self, py) -> Bound<'py, PyArray1<f64>> => vec1(py, self.0.entropy.clone());
        /// Fraction of cells whose probabilities were clipped to [0, 1] and renormalised.
        corrected(self) -> f64 => self.0.corrected;
    }
    json: custom(
        |s| json(&s.0),
        |text| {
            let p: Prediction = unjson(text, "Prediction")?;
            let cells = p.most_likely.len();
            if p.k == 0 || p.probabilities.len() != cells * p.k || p.entropy.len() != cells {
                return Err(invalid(format!(
                    "Prediction JSON with {cells} cells needs k >= 1, {cells} * k probabilities and \
                     {cells} entropies"
                )));
            }
            valid_codes(&p.most_likely, p.k, "most_likely")?;
            Ok(Self(p))
        },
        eq_json
    )
}

/// Categorical grid realizations.
///
/// Attributes
/// ----------
/// realizations : numpy.ndarray
///     int64 ``(n, n_cells)``, cells x fastest, -1 outside the mask.
/// proportions : numpy.ndarray
///     ``(n, k)`` category proportions of each realization over active cells.
/// probabilities : numpy.ndarray
///     ``(n_cells, k)`` frequency of each category over the realizations.
/// most_likely, entropy : numpy.ndarray
///     Of ``probabilities``, as in ``Prediction``.
/// corrected : numpy.ndarray
///     ``(n,)`` fraction of cells clipped during sequential simulation (zeros for MCRF).
/// objective : list of numpy.ndarray
///     Quenching objective after each sweep, per realization (empty for MCRF).
///
/// Examples
/// --------
/// >>> model = tg.TransitionModel.from_geology(
/// ...     [0.5, 0.3, 0.2], [[40.0, 30.0, 20.0], [40.0, 30.0, 20.0], [4.0, 3.0, 2.0]])
/// >>> grid = tg.Grid((0.0, 0.0, 0.0), (10.0, 10.0, 1.0), (12, 12, 6))
/// >>> xyz, codes = [[55.0, 55.0, 0.5], [55.0, 55.0, 3.5], [5.0, 105.0, 2.5]], [0, 1, 2]
/// >>> cells, hard = grid.snap(xyz, codes)
/// >>> real = tg.mcrf_simulate(model, grid, xyz, codes, n=3, seed=1)
/// >>> real.realizations.shape, real.proportions.shape, real.probabilities.shape
/// ((3, 864), (3, 3), (864, 3))
/// >>> bool(np.all(real.realizations[:, cells] == hard))
/// True
/// >>> real.most_likely.shape, real.entropy.shape, real.corrected, real.objective
/// ((864,), (864,), array([0., 0., 0.]), [])
/// >>> tg.Realizations.from_json(real.to_json()).to_json() == real.to_json()
/// True
#[pyclass(module = "transiograms", name = "Realizations", frozen)]
pub struct PyRealizations {
    pub r: Realizations,
    pub memory: Option<u64>,
    pub grid: Grid,
    pub categories: Option<Categories>,
    pub crs: Option<String>,
    pub length_unit: Option<String>,
}

impl PyRealizations {
    fn frequencies(&self, py: Python) -> PyResult<Prediction> {
        let (n, cells, k) = (self.r.n, self.r.n_cells, self.r.k);
        memory::check(
            (cells as u64).saturating_mul(k as u64 * 8 + 12),
            self.memory,
            "realization frequencies",
        )
        .map_err(to_rust)?;
        let codes = &self.r.codes;
        let pred = py.detach(|| {
            let mut p = vec![0.0f64; cells * k];
            const TILE: usize = 4096;
            if cells > 0 && k > 0 {
                let process_tile = |tile_idx: usize, p_tile: &mut [f64]| {
                    let c_start = tile_idx * TILE;
                    let tile_len = p_tile.len() / k;
                    let c_end = c_start + tile_len;
                    let mut counts = vec![0u32; tile_len * k];
                    for r in 0..n {
                        let row = &codes[r * cells + c_start..r * cells + c_end];
                        for (local_c, &code) in row.iter().enumerate() {
                            if code != MISSING {
                                counts[local_c * k + code as usize] += 1;
                            }
                        }
                    }
                    for (p_row, c_row) in p_tile.chunks_exact_mut(k).zip(counts.chunks_exact(k)) {
                        let total: u64 = c_row.iter().map(|&v| v as u64).sum();
                        if total > 0 {
                            let denom = total as f64;
                            for (dst, &cnt) in p_row.iter_mut().zip(c_row) {
                                *dst = cnt as f64 / denom;
                            }
                        } else {
                            p_row.fill(f64::NAN);
                        }
                    }
                };
                if cells >= TILE * 2 && n > 0 {
                    p.par_chunks_mut(TILE * k)
                        .enumerate()
                        .for_each(|(tile_idx, p_tile)| process_tile(tile_idx, p_tile));
                } else {
                    for (tile_idx, p_tile) in p.chunks_mut(TILE * k).enumerate() {
                        process_tile(tile_idx, p_tile);
                    }
                }
            }
            Prediction::from_probabilities(k, p, 0.0)
        });
        Ok(pred)
    }
}

py_class_impl! {
    impl PyRealizations {
        fn __len__(&self) -> usize {
            self.r.n
        }

        fn __repr__(&self) -> String {
            format!(
                "Realizations(n={}, n_cells={}, k={})",
                self.r.n, self.r.n_cells, self.r.k
            )
        }

        /// Protocol v1 dictionary of these realizations on their grid (``kind="grid"``).
        ///
        /// Each realization column ``realization_0 .. realization_{n-1}`` is a 1D ``int32`` copy of the
        /// stored codes, with ``-1`` for inactive cells.
        ///
        /// Returns
        /// -------
        /// dict
        fn __minetypes__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let (n, cells, k) = (self.r.n, self.r.n_cells, self.r.k);
            memory::check(
                (n as u64).saturating_mul(cells as u64 * 4),
                self.memory,
                "int32 realizations protocol",
            )
            .map_err(to_rust)?;
            let (names, colors): (Vec<String>, Option<Vec<String>>) = match &self.categories {
                Some(c) if c.len() == k => (c.names.clone(), c.colors.clone()),
                _ => ((0..k).map(|i| i.to_string()).collect(), None),
            };
            let columns = PyDict::new(py);
            let categories = PyDict::new(py);
            for i in 0..n {
                let col_name = format!("realization_{i}");
                let slice = &self.r.codes[i * cells..(i + 1) * cells];
                columns.set_item(&col_name, crate::protocol::readonly_i32(py, slice)?)?;
                let cat_entry =
                    crate::protocol::category_entry_dict(py, &names, colors.as_deref())?;
                categories.set_item(&col_name, cat_entry)?;
            }
            grid_dict(
                py,
                &self.grid,
                Some(columns),
                Some(categories),
                self.crs.as_deref(),
                self.length_unit.as_deref(),
            )
        }
    }
    getters {
        /// int64 ``(n, n_cells)``, cells x fastest, -1 outside the mask.
        realizations(self, py) -> PyResult<Bound<'py, PyArray2<i64>>> => {
            let (n, cells) = (self.r.n, self.r.n_cells);
            memory::check(
                (n as u64).saturating_mul(cells as u64 * 8),
                self.memory,
                "int64 realizations",
            )
            .map_err(to_rust)?;
            let codes = &self.r.codes;
            let flat: Vec<i64> = py.detach(|| {
                codes
                    .iter()
                    .map(|&c| if c == MISSING { -1 } else { c as i64 })
                    .collect()
            });
            PyArray1::from_vec(py, flat).reshape([n, cells])
        };
        /// ``(n, k)`` category proportions of each realization over active cells.
        proportions(self, py) -> PyResult<Bound<'py, PyArray2<f64>>> => {
            let (n, cells, k) = (self.r.n, self.r.n_cells, self.r.k);
            let codes = &self.r.codes;
            let p = py.detach(|| {
                let mut p = vec![0.0f64; n * k];
                if k == 0 {
                    return p;
                }
                let compute_row = |r: usize, dst: &mut [f64]| {
                    let row = &codes[r * cells..(r + 1) * cells];
                    let mut counts = vec![0u64; k];
                    let mut active = 0u64;
                    for &c in row {
                        if c != MISSING {
                            counts[c as usize] += 1;
                            active += 1;
                        }
                    }
                    let denom = active.max(1) as f64;
                    for (d, &cnt) in dst.iter_mut().zip(&counts) {
                        *d = cnt as f64 / denom;
                    }
                };
                if n >= 4 && cells >= 4096 {
                    p.par_chunks_exact_mut(k)
                        .enumerate()
                        .for_each(|(r, dst)| compute_row(r, dst));
                } else {
                    for (r, dst) in p.chunks_exact_mut(k).enumerate() {
                        compute_row(r, dst);
                    }
                }
                p
            });
            probabilities_vec(py, k, p)
        };
        /// ``(n_cells, k)`` frequency of each category over the realizations.
        probabilities(self, py) -> PyResult<Bound<'py, PyArray2<f64>>> => {
            let freq = self.frequencies(py)?;
            probabilities_vec(py, self.r.k, freq.probabilities)
        };
        /// int64 most frequent category per cell (lowest code on ties), -1 outside the mask.
        most_likely(self, py) -> PyResult<Bound<'py, PyArray1<i64>>> => {
            let freq = self.frequencies(py)?;
            let ml: Vec<i64> = py.detach(|| {
                freq.most_likely
                    .iter()
                    .map(|&c| if c == MISSING { -1 } else { c as i64 })
                    .collect()
            });
            Ok(PyArray1::from_vec(py, ml))
        };
        /// Shannon entropy of ``probabilities`` over ``ln k``, in [0, 1].
        entropy(self, py) -> PyResult<Bound<'py, PyArray1<f64>>> => {
            let freq = self.frequencies(py)?;
            Ok(vec1(py, freq.entropy))
        };
        /// ``(n,)`` fraction of cells clipped during sequential simulation (zeros for MCRF).
        corrected(self, py) -> Bound<'py, PyArray1<f64>> => vec1(py, self.r.corrected.clone());
        /// Quenching objective after each sweep, per realization (empty for MCRF).
        objective(self, py) -> PyResult<Bound<'py, PyList>> => PyList::new(py, self.r.objective.iter().map(|o| vec1(py, o.clone())));
    }
    json: custom(
        |s| {
            memory::check(
                (s.r.codes.len() as u64).saturating_mul(12),
                s.memory,
                "Realizations JSON",
            )
            .map_err(to_rust)?;
            json(&s.r)
        },
        |text| {
            let r: Realizations = unjson(text, "Realizations")?;
            if r.k == 0
                || r.n.checked_mul(r.n_cells) != Some(r.codes.len())
                || r.corrected.len() != r.n
            {
                return Err(invalid(format!(
                    "Realizations JSON needs k >= 1, n * n_cells = {} * {} codes and n corrected values",
                    r.n, r.n_cells
                )));
            }
            valid_codes(&r.codes, r.k, "codes")?;
            let grid = Grid::new([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [r.n_cells.max(1), 1, 1])
                .map_err(to_rust)?;
            Ok(Self {
                r,
                memory: None,
                grid,
                categories: None,
                crs: None,
                length_unit: None,
            })
        },
        eq_json
    )
}

/// Transition-probability cokriging (T-PROGS): category probabilities at every cell from the
/// hard data, without simulation.
///
/// Parameters
/// ----------
/// model : TransitionModel
/// grid : Grid
/// coords : array_like
///     ``(n, 3)`` hard data coordinates (composite midpoints).
/// codes : array_like or str
///     Hard data categories.
/// mask : array_like, optional
///     Active cells.
/// max_data : int
///     Nearest data per cell, even.
/// closeness_limit : float
///     Offsets whose closeness falls below it are not searched.
/// max_per_octant : int
///     0 for no cap.
/// svd_cutoff : float
///     Relative singular value cutoff of the cokriging solve.
/// memory : int, optional
///     Byte budget; the available memory by default.
/// data : mapping, optional
///
/// Returns
/// -------
/// Prediction
///
/// Raises
/// ------
/// InvalidInput
///     When the coordinates are not ``(n, 3)``, the lengths differ, a code is not a category
///     of ``model``, ``mask`` has another length than the grid, an option is out of range,
///     ``seed`` is out of range, or the work would need more than ``memory`` (the available
///     memory by default); the message names the bytes.
/// ConvergenceError
///     When a cokriging system cannot be solved.
///
/// Examples
/// --------
/// >>> model = tg.TransitionModel.from_geology(
/// ...     [0.5, 0.3, 0.2], [[40.0, 30.0, 20.0], [40.0, 30.0, 20.0], [4.0, 3.0, 2.0]])
/// >>> grid = tg.Grid((0.0, 0.0, 0.0), (10.0, 10.0, 1.0), (12, 12, 6))
/// >>> xyz, codes = [[55.0, 55.0, 0.5], [55.0, 55.0, 3.5], [5.0, 105.0, 2.5]], [0, 1, 2]
/// >>> cells, hard = grid.snap(xyz, codes)
/// >>> pred = tg.tp_cokriging(model, grid, xyz, codes, max_data=8)
/// >>> bool(np.allclose(pred.probabilities.sum(axis=1), 1.0))
/// True
#[pyfunction]
#[pyo3(signature = (model, grid, coords, codes=None, *, mask=None, max_data=12, closeness_limit=0.01, max_per_octant=0, svd_cutoff=1e-8, memory=None, data=None))]
#[allow(clippy::too_many_arguments)]
fn tp_cokriging<'py>(
    py: Python<'py>,
    model: &PyTransitionModel,
    grid: &Bound<'py, PyAny>,
    coords: &Bound<'py, PyAny>,
    codes: Option<&Bound<'py, PyAny>>,
    mask: Option<&Bound<'py, PyAny>>,
    max_data: usize,
    closeness_limit: f64,
    max_per_octant: usize,
    svd_cutoff: f64,
    memory: Option<u64>,
    data: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyPrediction> {
    let h = hard(&model.0, grid, coords, codes, mask, data)?;
    let opts = Options {
        max_data,
        closeness_limit,
        max_per_octant,
        svd_cutoff,
        quench: None,
        memory,
        ..Options::default()
    };
    py.detach(|| {
        transiograms_tpsim::predict(&model.0, &h.grid, h.mask.as_deref(), &h.snapped, &opts)
    })
    .map(PyPrediction)
    .map_err(to_rust)
}

/// T-PROGS simulation: sequential indicator simulation with transition-probability cokriging,
/// then zero-temperature quenching towards the model transiograms. Hard cells never change.
///
/// Parameters
/// ----------
/// model, grid, coords, codes, mask, max_data, closeness_limit, max_per_octant, svd_cutoff
///     As in ``tp_cokriging``.
/// n : int
///     Number of realizations.
/// seed : int
/// quench : bool
/// quench_iterations : int
///     Largest number of quenching sweeps.
/// quench_limit : float
///     Closeness above which a lag enters the quenching objective.
/// quench_tol : float
///     Relative objective gain that stops quenching.
/// proportion_weight : float
///     Weight of the proportion term in the objective.
/// memory : int, optional
/// data : mapping, optional
///
/// Returns
/// -------
/// Realizations
///
/// Raises
/// ------
/// InvalidInput
///     When the coordinates are not ``(n, 3)``, the lengths differ, a code is not a category
///     of ``model``, ``mask`` has another length than the grid, an option is out of range,
///     ``seed`` is out of range, or the work would need more than ``memory`` (the available
///     memory by default); the message names the bytes.
/// ConvergenceError
///     When a cokriging system cannot be solved.
///
/// Examples
/// --------
/// >>> model = tg.TransitionModel.from_geology(
/// ...     [0.5, 0.3, 0.2], [[40.0, 30.0, 20.0], [40.0, 30.0, 20.0], [4.0, 3.0, 2.0]])
/// >>> grid = tg.Grid((0.0, 0.0, 0.0), (10.0, 10.0, 1.0), (12, 12, 6))
/// >>> xyz, codes = [[55.0, 55.0, 0.5], [55.0, 55.0, 3.5], [5.0, 105.0, 2.5]], [0, 1, 2]
/// >>> cells, hard = grid.snap(xyz, codes)
/// >>> real = tg.tprogs_simulate(model, grid, xyz, codes, n=2, seed=1, quench_iterations=1)
/// >>> real.realizations.shape, len(real.objective)
/// ((2, 864), 2)
/// >>> bool(np.all(real.realizations[:, cells] == hard))
/// True
#[pyfunction]
#[pyo3(signature = (model, grid, coords, codes=None, *, n=1, seed=0, mask=None, max_data=12, closeness_limit=0.01, max_per_octant=0, svd_cutoff=1e-8, quench=true, quench_iterations=3, quench_limit=0.4, quench_tol=1e-3, proportion_weight=1.0, memory=None, data=None))]
#[allow(clippy::too_many_arguments)]
fn tprogs_simulate<'py>(
    py: Python<'py>,
    model: &PyTransitionModel,
    grid: &Bound<'py, PyAny>,
    coords: &Bound<'py, PyAny>,
    codes: Option<&Bound<'py, PyAny>>,
    n: usize,
    seed: i128,
    mask: Option<&Bound<'py, PyAny>>,
    max_data: usize,
    closeness_limit: f64,
    max_per_octant: usize,
    svd_cutoff: f64,
    quench: bool,
    quench_iterations: usize,
    quench_limit: f64,
    quench_tol: f64,
    proportion_weight: f64,
    memory: Option<u64>,
    data: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyRealizations> {
    let seed = crate::args::seed(seed)?;
    let h = hard(&model.0, grid, coords, codes, mask, data)?;
    let opts = Options {
        n_realizations: n,
        seed,
        max_data,
        closeness_limit,
        max_per_octant,
        svd_cutoff,
        quench: quench.then_some(QuenchOptions {
            max_iter: quench_iterations,
            limit: quench_limit,
            tol: quench_tol,
            proportion_weight,
        }),
        memory,
    };
    let r = py
        .detach(|| {
            transiograms_tpsim::simulate(&model.0, &h.grid, h.mask.as_deref(), &h.snapped, &opts)
        })
        .map_err(to_rust)?;
    Ok(h.into_realizations(r, memory))
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyPrediction>()?;
    m.add_class::<PyRealizations>()?;
    m.add_function(wrap_pyfunction!(tp_cokriging, m)?)?;
    m.add_function(wrap_pyfunction!(tprogs_simulate, m)?)?;
    Ok(())
}
