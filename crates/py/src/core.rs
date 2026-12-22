//! `Categories` and `Grid`.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};
use transiograms_core::{Categories, Grid};

use crate::args::{codes, codes_i64, flat_list, resolve_points, to_rust};
use crate::invalid;
use crate::protocol::{category_entry_dict, common_dict, grid_dict};

pub(crate) fn json<T: serde::Serialize>(v: &T) -> PyResult<String> {
    serde_json::to_string(v).map_err(invalid)
}

pub(crate) fn unjson<T: serde::de::DeserializeOwned>(text: &str, what: &str) -> PyResult<T> {
    serde_json::from_str(text).map_err(|e| invalid(format!("not {what} JSON: {e}")))
}

/// Equality through JSON, so NaN entries (written as null) compare equal.
#[allow(dead_code)]
pub(crate) fn same_json<T: serde::Serialize>(a: &T, b: &T) -> PyResult<bool> {
    Ok(json(a)? == json(b)?)
}

/// A label as text: None and NaN are missing; integral floats lose their decimal point.
fn label(obj: &Bound<PyAny>) -> PyResult<Option<String>> {
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(s) = obj.cast::<PyString>() {
        return Ok(Some(s.to_str()?.to_string()));
    }
    if let Ok(i) = obj.extract::<i64>() {
        return Ok(Some(i.to_string()));
    }
    match obj.extract::<f64>() {
        Ok(f) if f.is_nan() => Ok(None),
        Ok(f) if f.fract() == 0.0 && f.abs() < 9e15 => Ok(Some((f as i64).to_string())),
        Ok(f) => Ok(Some(f.to_string())),
        Err(_) => Ok(Some(obj.str()?.to_str()?.to_string())),
    }
}

fn labels(obj: &Bound<PyAny>) -> PyResult<Vec<Option<String>>> {
    flat_list(obj, "object")?
        .cast::<PyList>()?
        .iter()
        .map(|o| label(&o))
        .collect()
}

/// Named categories: a code is the index of its name.
///
/// Parameters
/// ----------
/// names : sequence of str
///     Category names in code order, unique and non-empty.
/// colors : sequence of str, optional
///     One matplotlib color per name.
///
/// Raises
/// ------
/// InvalidInput
///     When a name is empty or repeated, or ``colors`` has another length.
///
/// Examples
/// --------
/// >>> cats = tg.Categories(["sand", "silt", "clay"])
/// >>> len(cats), cats.names
/// (3, ['sand', 'silt', 'clay'])
/// >>> codes = cats.encode(["clay", None, "sand"])
/// >>> codes
/// array([ 2, -1,  0])
/// >>> cats.decode(codes)
/// array(['clay', None, 'sand'], dtype=object)
/// >>> tg.Categories.from_labels(["b", "a", "b"]).names
/// ['a', 'b']
/// >>> tg.Categories.from_json(cats.to_json()) == cats
/// True
#[pyclass(
    module = "transiograms",
    name = "Categories",
    frozen,
    eq,
    from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyCategories(pub Categories);

py_class_impl! {
    impl PyCategories {
        #[new]
        #[pyo3(signature = (names, *, colors=None))]
        fn new(names: &Bound<PyAny>, colors: Option<Vec<String>>) -> PyResult<Self> {
            if colors.is_none() && crate::protocol::is_protocol(names)? {
                return crate::protocol::categories_from_protocol(names).map(Self);
            }
            let names: Vec<String> = names.extract()?;
            Categories::new(names, colors).map(Self).map_err(to_rust)
        }

        /// Categories from the sorted unique non-missing labels; numeric order when every label is an
        /// integer.
        ///
        /// Parameters
        /// ----------
        /// labels : array_like
        ///     Labels of any type; None and NaN are missing.
        ///
        /// Returns
        /// -------
        /// Categories
        ///
        /// Raises
        /// ------
        /// InvalidInput
        ///     When there is no non-missing label.
        #[staticmethod]
        pub fn from_labels(labels: &Bound<PyAny>) -> PyResult<Self> {
            let l = self::labels(labels)?;
            Categories::from_labels(l.iter().map(Option::as_deref))
                .map(Self)
                .map_err(to_rust)
        }

        /// Codes of ``labels``.
        ///
        /// Parameters
        /// ----------
        /// labels : array_like
        ///     Category names; None and NaN are missing.
        ///
        /// Returns
        /// -------
        /// numpy.ndarray
        ///     int64 codes, -1 for missing.
        ///
        /// Raises
        /// ------
        /// InvalidInput
        ///     When a label is not one of the names.
        fn encode<'py>(
            &self,
            py: Python<'py>,
            labels: &Bound<'py, PyAny>,
        ) -> PyResult<Bound<'py, PyArray1<i64>>> {
            let l = self::labels(labels)?;
            let c = self
                .0
                .encode(l.iter().map(Option::as_deref))
                .map_err(to_rust)?;
            Ok(codes_i64(py, &c))
        }

        /// Names of ``codes``.
        ///
        /// Parameters
        /// ----------
        /// codes : array_like
        ///     Codes ``0..k-1``, -1 or NaN for missing.
        ///
        /// Returns
        /// -------
        /// numpy.ndarray
        ///     Object array of names, None for missing.
        ///
        /// Raises
        /// ------
        /// InvalidInput
        ///     When a code is not ``-1`` or in ``0..k-1``.
        fn decode<'py>(
            &self,
            py: Python<'py>,
            codes: &Bound<'py, PyAny>,
        ) -> PyResult<Bound<'py, PyAny>> {
            let codes = self::codes(codes, "codes")?;
            transiograms_core::codes::check_codes(&codes, self.0.len()).map_err(to_rust)?;
            let names: Vec<Option<&str>> = codes.iter().map(|&c| self.0.name(c)).collect();
            py.import("numpy")?.call_method1("array", (names, "object"))
        }

        fn __len__(&self) -> usize {
            self.0.len()
        }

        fn __repr__(&self) -> String {
            format!("Categories({:?})", self.0.names)
        }

        /// Protocol v1 dictionary of this category table (``kind="categories"``).
        ///
        /// Returns
        /// -------
        /// dict
        fn __minetypes__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let d = common_dict(py, "categories", None, None, None, None)?;
            let entry = category_entry_dict(py, &self.0.names, self.0.colors.as_deref())?;
            d.update(entry.as_mapping())?;
            Ok(d)
        }
    }
    getters {
        /// Category names in code order.
        names(self) -> Vec<String> => self.0.names.clone();
        /// One matplotlib color per category, or None.
        colors(self) -> Option<Vec<String>> => self.0.colors.clone();
    }
    json: custom(
        |s| json(&s.0),
        |text| {
            let c: Categories = unjson(text, "Categories")?;
            Categories::new(c.names, c.colors).map(Self).map_err(to_rust)
        }
    )
}

/// Axis-aligned grid, cells x fastest, then y, then z.
///
/// Parameters
/// ----------
/// origin : sequence of 3 floats
///     Corner of the first cell (minimum x, y, z).
/// size : sequence of 3 floats
///     Cell size along x, y and z.
/// count : sequence of 3 ints
///     Number of cells along x, y and z; 1 along z for a 2D grid.
///
/// Raises
/// ------
/// InvalidInput
///     When a size is not positive and finite or a count is 0.
///
/// Examples
/// --------
/// >>> grid = tg.Grid((0.0, 0.0, 0.0), (10.0, 10.0, 1.0), (3, 2, 4))
/// >>> grid.n_cells, grid.shape
/// (24, (4, 2, 3))
/// >>> grid.coords[:2]
/// array([[ 5. ,  5. ,  0.5],
///        [15. ,  5. ,  0.5]])
/// >>> cells, codes = grid.snap([[4.0, 6.0, 0.2], [99.0, 0.0, 0.0]], [1, 2])
/// >>> cells, codes
/// (array([0], dtype=uint64), array([1]))
/// >>> tg.Grid.from_json(grid.to_json()) == grid
/// True
#[pyclass(module = "transiograms", name = "Grid", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyGrid(pub Grid);

py_class_impl! {
    impl PyGrid {
        #[new]
        #[pyo3(signature = (origin, size=None, count=None))]
        fn new(
            origin: &Bound<PyAny>,
            size: Option<[f64; 3]>,
            count: Option<[usize; 3]>,
        ) -> PyResult<Self> {
            if size.is_none() && count.is_none() && crate::protocol::is_protocol(origin)? {
                let (grid, mask, _, _, _, _) = crate::protocol::resolve_grid_target(origin)?;
                if mask.is_some() {
                    return Err(invalid(
                        "masked block_model cannot be converted to a plain Grid",
                    ));
                }
                return Ok(Self(grid));
            }
            let origin: [f64; 3] = origin.extract()?;
            let Some(size) = size else {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "Grid() missing required positional arguments: 'size' and 'count'",
                ));
            };
            let Some(count) = count else {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "Grid() missing required positional argument: 'count'",
                ));
            };
            Grid::new(origin, size, count).map(Self).map_err(to_rust)
        }

        /// Snap point data to cells.
        ///
        /// Points outside the grid or mask and missing codes are skipped; several points in a cell keep
        /// the one nearest to the centroid, ties to the first.
        ///
        /// Parameters
        /// ----------
        /// coords : array_like
        ///     ``(n, 3)`` point coordinates.
        /// codes : array_like
        ///     ``(n,)`` category codes, -1 or NaN for missing.
        /// mask : sequence of bool, optional
        ///     ``(n_cells,)`` active cells.
        ///
        /// Returns
        /// -------
        /// cells : numpy.ndarray
        ///     uint64 cell indices, ascending.
        /// codes : numpy.ndarray
        ///     int64 code of each snapped cell.
        ///
        /// Raises
        /// ------
        /// InvalidInput
        ///     When ``coords`` is not ``(n, 3)``, the lengths differ or ``mask`` has another length.
        #[pyo3(signature = (coords, codes=None, *, mask=None))]
        fn snap<'py>(
            &self,
            py: Python<'py>,
            coords: &Bound<'py, PyAny>,
            codes: Option<&Bound<'py, PyAny>>,
            mask: Option<&Bound<'py, PyAny>>,
        ) -> PyResult<(Bound<'py, PyArray1<u64>>, Bound<'py, PyArray1<i64>>)> {
            let pts = resolve_points(coords, codes, None, None, None, false)?;
            let m = crate::args::mask(mask, self.0.n_cells())?;
            let g = &self.0;
            let (cells, codes_out) = py
                .detach(|| -> transiograms_core::Result<(Vec<u64>, Vec<i64>)> {
                    let s = g.snap(&pts.coords, &pts.codes, m.as_deref())?;
                    let cells = s.cells.into_iter().map(|c| c as u64).collect();
                    let codes_out = s
                        .codes
                        .into_iter()
                        .map(|c| {
                            if c == transiograms_core::MISSING {
                                -1
                            } else {
                                c as i64
                            }
                        })
                        .collect();
                    Ok((cells, codes_out))
                })
                .map_err(to_rust)?;
            Ok((
                PyArray1::from_vec(py, cells),
                PyArray1::from_vec(py, codes_out),
            ))
        }

        fn __repr__(&self) -> String {
            format!(
                "Grid(origin={:?}, size={:?}, count={:?})",
                self.0.origin, self.0.size, self.0.count
            )
        }

        /// Protocol v1 dictionary of this grid (``kind="grid"``).
        ///
        /// Returns
        /// -------
        /// dict
        fn __minetypes__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            grid_dict(py, &self.0, None, None, None, None)
        }
    }
    getters {
        /// Corner of the first cell ``(x, y, z)``.
        origin(self) -> (f64, f64, f64) => self.0.origin.into();
        /// Cell size along x, y and z.
        size(self) -> (f64, f64, f64) => self.0.size.into();
        /// Number of cells along x, y and z.
        count(self) -> (usize, usize, usize) => self.0.count.into();
        /// Total number of cells.
        n_cells(self) -> usize => self.0.n_cells();
        /// `(nz, ny, nx)`, so `values.reshape(grid.shape)` indexes `[k, j, i]`.
        shape(self) -> (usize, usize, usize) => (self.0.count[2], self.0.count[1], self.0.count[0]);
        /// Cell centroids, shape ``(n_cells, 3)``, in cell order. Raises InvalidInput before
        /// allocating more than the available memory.
        coords(self, py) -> PyResult<Bound<'py, PyArray2<f64>>> => {
            let n = self.0.n_cells();
            transiograms_core::memory::check((n as u64).saturating_mul(24), None, "Grid.coords")
                .map_err(to_rust)?;
            let g = &self.0;
            let flat = py.detach(|| {
                let [nx, ny, nz] = g.count;
                let [ox, oy, oz] = g.origin;
                let [sx, sy, sz] = g.size;
                let mut flat = Vec::with_capacity(n * 3);
                for iz in 0..nz {
                    let z = oz + (iz as f64 + 0.5) * sz;
                    for iy in 0..ny {
                        let y = oy + (iy as f64 + 0.5) * sy;
                        for ix in 0..nx {
                            flat.push(ox + (ix as f64 + 0.5) * sx);
                            flat.push(y);
                            flat.push(z);
                        }
                    }
                }
                flat
            });
            Ok(Array2::from_shape_vec((n, 3), flat).unwrap().into_pyarray(py))
        };
    }
    json: custom(
        |s| json(&s.0),
        |text| {
            let g: Grid = unjson(text, "Grid")?;
            Grid::new(g.origin, g.size, g.count).map(Self).map_err(to_rust)
        }
    )
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyCategories>()?;
    m.add_class::<PyGrid>()?;
    m.add_function(wrap_pyfunction!(_sequence_runs, m)?)?;
    m.add_function(wrap_pyfunction!(_sequences, m)?)?;
    Ok(())
}

/// Test hook for the shared sequence keywords: `(hole, rows, codes)` of every run.
#[pyfunction]
#[pyo3(signature = (codes, *, holes=None, from_=None, to=None, depth=None, step=None, gap=1e-6, categories=None, data=None, direction="up"))]
#[allow(clippy::too_many_arguments)]
fn _sequence_runs<'py>(
    codes: Bound<'py, PyAny>,
    holes: Option<Bound<'py, PyAny>>,
    from_: Option<Bound<'py, PyAny>>,
    to: Option<Bound<'py, PyAny>>,
    depth: Option<Bound<'py, PyAny>>,
    step: Option<f64>,
    gap: f64,
    categories: Option<Bound<'py, PyAny>>,
    data: Option<Bound<'py, PyAny>>,
    direction: &str,
) -> PyResult<Vec<(usize, Vec<usize>, Vec<u32>)>> {
    let dir = crate::args::direction(direction)?;
    let set = crate::args::sequence_set(seq_args!(
        codes, holes, from_, to, depth, step, gap, categories, data
    ))?;
    Ok(set
        .runs(dir, gap)
        .into_iter()
        .map(|r| (r.hole, r.rows, r.codes))
        .collect())
}

/// Test hook for HMM sequence input: `(t, d, values, rows)` per sequence, and the row count.
#[pyfunction]
#[pyo3(signature = (sequences, *, holes=None, data=None, direction="up"))]
fn _sequences(
    sequences: &Bound<PyAny>,
    holes: Option<&Bound<PyAny>>,
    data: Option<&Bound<PyAny>>,
    direction: &str,
) -> PyResult<(Vec<(usize, usize, Vec<f64>, Vec<usize>)>, usize)> {
    let dir = crate::args::direction(direction)?;
    let (seqs, map) = crate::args::sequences(sequences, holes, data, dir, None)?;
    Ok((
        seqs.into_iter()
            .zip(map.rows)
            .map(|(s, r)| (s.t, s.d, s.x, r))
            .collect(),
        map.n_rows,
    ))
}
