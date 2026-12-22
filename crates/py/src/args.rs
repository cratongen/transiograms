//! Argument coercion shared by every area module.

use numpy::ndarray::{Array2, Array3};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArrayDyn,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use transiograms_core::{Code, Direction, MISSING, Mat, SequenceSet};
use transiograms_hmm::Sequence;

use crate::core::PyCategories;
use crate::{convergence, invalid};

const BAD_CODES: &str = "must be integers in 0..k-1, with -1 or NaN for missing";
const FROM_LABELS: &str =
    "for text labels, encode them first with tg.Categories.from_labels(labels).encode(labels)";

fn asarray<'py>(obj: &Bound<'py, PyAny>, dtype: &str) -> PyResult<Bound<'py, PyAny>> {
    obj.py()
        .import("numpy")?
        .call_method1("asarray", (obj, dtype))
}

/// 1-D float64 values of `obj`.
pub fn floats(obj: &Bound<PyAny>, what: &str) -> PyResult<Vec<f64>> {
    if let Ok(array) = obj.extract::<PyReadonlyArray1<f64>>() {
        return Ok(match array.as_slice() {
            Ok(s) => s.to_vec(),
            Err(_) => array.as_array().iter().copied().collect(),
        });
    }
    let array: PyReadonlyArray1<f64> = asarray(obj, "float64")
        .map_err(|_| invalid(format!("{what} must be a 1-D numeric array")))?
        .extract()
        .map_err(|_| invalid(format!("{what} must be a 1-D numeric array")))?;
    Ok(match array.as_slice() {
        Ok(s) => s.to_vec(),
        Err(_) => array.as_array().iter().copied().collect(),
    })
}

/// A string argument names a column of `data`; anything else is the values themselves.
pub fn column<'py>(
    data: Option<&Bound<'py, PyAny>>,
    arg: &Bound<'py, PyAny>,
    what: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let Ok(name) = arg.cast::<PyString>() else {
        return Ok(arg.clone());
    };
    let name = name.to_str()?;
    let data =
        data.ok_or_else(|| invalid(format!("{what} names column {name:?}; pass data= as well")))?;
    data.get_item(name).map_err(|_| {
        invalid(format!(
            "{what} names column {name:?}, which data does not have"
        ))
    })
}

#[inline]
fn code_from_f64(c: f64, what: &str) -> PyResult<Code> {
    if c.is_nan() || c == -1.0 {
        Ok(MISSING)
    } else if c >= 0.0 && c.fract() == 0.0 && c < MISSING as f64 {
        Ok(c as Code)
    } else {
        Err(invalid(format!("{what} {BAD_CODES}, found {c}")))
    }
}

#[inline]
fn code_from_i64(c: i64, what: &str) -> PyResult<Code> {
    if c == -1 {
        Ok(MISSING)
    } else if c >= 0 && (c as u64) < MISSING as u64 {
        Ok(c as Code)
    } else {
        Err(invalid(format!("{what} {BAD_CODES}, found {c}")))
    }
}

#[inline]
fn code_from_i32(c: i32, what: &str) -> PyResult<Code> {
    if c == -1 {
        Ok(MISSING)
    } else if c >= 0 {
        Ok(c as Code)
    } else {
        Err(invalid(format!("{what} {BAD_CODES}, found {c}")))
    }
}

#[inline]
fn code_from_u32(c: u32, what: &str) -> PyResult<Code> {
    if c < MISSING {
        Ok(c)
    } else {
        Err(invalid(format!("{what} {BAD_CODES}, found {c}")))
    }
}

/// Codes from int (-1 missing) or float (NaN missing) arrays.
pub fn codes(obj: &Bound<PyAny>, what: &str) -> PyResult<Vec<Code>> {
    if let Ok(a) = obj.extract::<PyReadonlyArray1<i64>>() {
        return match a.as_slice() {
            Ok(s) => s.iter().map(|&c| code_from_i64(c, what)).collect(),
            Err(_) => a
                .as_array()
                .iter()
                .map(|&c| code_from_i64(c, what))
                .collect(),
        };
    }
    if let Ok(a) = obj.extract::<PyReadonlyArray1<i32>>() {
        return match a.as_slice() {
            Ok(s) => s.iter().map(|&c| code_from_i32(c, what)).collect(),
            Err(_) => a
                .as_array()
                .iter()
                .map(|&c| code_from_i32(c, what))
                .collect(),
        };
    }
    if let Ok(a) = obj.extract::<PyReadonlyArray1<u32>>() {
        return match a.as_slice() {
            Ok(s) => s.iter().map(|&c| code_from_u32(c, what)).collect(),
            Err(_) => a
                .as_array()
                .iter()
                .map(|&c| code_from_u32(c, what))
                .collect(),
        };
    }
    if let Ok(a) = obj.extract::<PyReadonlyArray1<f64>>() {
        return match a.as_slice() {
            Ok(s) => s.iter().map(|&c| code_from_f64(c, what)).collect(),
            Err(_) => a
                .as_array()
                .iter()
                .map(|&c| code_from_f64(c, what))
                .collect(),
        };
    }
    floats(obj, what)
        .map_err(|_| invalid(format!("{what} {BAD_CODES}; {FROM_LABELS}")))?
        .into_iter()
        .map(|c| code_from_f64(c, what))
        .collect()
}

/// `k` from `categories` (an int, a Categories, or a `categories` protocol object), else
/// `max(code) + 1`; codes are checked.
pub fn categories_k(obj: Option<&Bound<PyAny>>, codes: &[Code]) -> PyResult<usize> {
    let k = match obj {
        None => transiograms_core::codes::n_categories(codes),
        Some(o) if o.is_none() => transiograms_core::codes::n_categories(codes),
        Some(o) => match o.cast::<PyCategories>() {
            Ok(c) => c.get().0.len(),
            Err(_) => {
                if crate::protocol::is_protocol(o)? {
                    crate::protocol::categories_from_protocol(o)?.len()
                } else {
                    o.extract::<usize>()
                        .map_err(|_| invalid("categories must be an int or a Categories"))?
                }
            }
        },
    };
    transiograms_core::codes::check_codes(codes, k).map_err(to_rust)?;
    Ok(k)
}

/// Per-row hole ids as text; None gives one hole "0".
pub fn hole_ids(obj: Option<&Bound<PyAny>>, n: usize) -> PyResult<Vec<String>> {
    let Some(obj) = obj.filter(|o| !o.is_none()) else {
        return Ok(vec!["0".to_string(); n]);
    };
    let list = asarray(obj, "object")?.call_method0("tolist")?;
    let list = list
        .cast::<PyList>()
        .map_err(|_| invalid("holes must be a 1-D array of hole ids"))?;
    if list.len() != n {
        return Err(invalid(format!(
            "holes has {} values for {n} rows",
            list.len()
        )));
    }
    list.iter()
        .map(|item| Ok(item.str()?.to_str()?.to_string()))
        .collect()
}

/// Shared helper: maps an `Option<&Bound<PyAny>>` when present and not Python `None`.
pub fn opt_map<'py, T>(
    obj: Option<&Bound<'py, PyAny>>,
    f: impl FnOnce(&Bound<'py, PyAny>) -> PyResult<T>,
) -> PyResult<Option<T>> {
    obj.filter(|o| !o.is_none()).map(f).transpose()
}

pub fn opt_floats(obj: Option<&Bound<PyAny>>, what: &str) -> PyResult<Option<Vec<f64>>> {
    opt_map(obj, |o| floats(o, what))
}

pub fn opt_mat(obj: Option<&Bound<PyAny>>, what: &str) -> PyResult<Option<Mat>> {
    opt_map(obj, |o| mat(o, what))
}

/// Flattens `obj` via `numpy.asarray(obj, dtype).reshape(-1).tolist()`.
pub fn flat_list<'py>(obj: &Bound<'py, PyAny>, dtype: &str) -> PyResult<Bound<'py, PyAny>> {
    asarray(obj, dtype)?
        .call_method1("reshape", (-1i64,))?
        .call_method0("tolist")
}

/// Parses a string into an enum variant, formatting the allowed labels identically on error.
pub fn parse_enum<T: Copy>(s: &str, what: &str, variants: &[(&str, T)]) -> PyResult<T> {
    if let Some(&(_, v)) = variants.iter().find(|&&(name, _)| name == s) {
        return Ok(v);
    }
    let names: Vec<String> = variants.iter().map(|(n, _)| format!("{n:?}")).collect();
    let expected = match names.as_slice() {
        [] => String::new(),
        [a] => a.clone(),
        [init @ .., last] => format!("{} or {last}", init.join(", ")),
    };
    Err(invalid(format!("{what} must be {expected}, not {s:?}")))
}

pub fn vec1_i64<'py>(
    py: Python<'py>,
    v: impl IntoIterator<Item = usize>,
) -> Bound<'py, PyArray1<i64>> {
    PyArray1::from_vec(py, v.into_iter().map(|x| x as i64).collect())
}

pub fn codes_i64<'py>(py: Python<'py>, cs: &[Code]) -> Bound<'py, PyArray1<i64>> {
    PyArray1::from_vec(
        py,
        cs.iter()
            .map(|&c| if c == MISSING { -1 } else { c as i64 })
            .collect(),
    )
}

/// Checks memory budget for an `(n, k, k)` float64 stack before allocating.
pub fn check_stack_mats_memory(n: usize, k: usize, label: &str) -> PyResult<()> {
    let bytes = transiograms_core::memory::product(&[n as u64, k as u64, k as u64, 8]);
    transiograms_core::memory::check_opt(bytes, None, label).map_err(to_rust)
}

/// If `obj` is a 1-D array with a `.shape` attribute, returns its length without copying.
pub fn array_1d_len_hint(obj: &Bound<PyAny>) -> Option<usize> {
    let shape: Vec<usize> = obj.getattr("shape").ok()?.extract().ok()?;
    (shape.len() == 1).then(|| shape[0])
}

/// If `obj` is a 2-D array of shape `(n, cols)` with a `.shape` attribute, returns `n` without copying.
pub fn array_2d_cols_len_hint(obj: &Bound<PyAny>, cols: usize) -> Option<usize> {
    let shape: Vec<usize> = obj.getattr("shape").ok()?.extract().ok()?;
    (shape.len() == 2 && shape[1] == cols).then(|| shape[0])
}

/// Checks memory budget for an `(n, k, k)` float64 stack, executes `fill` inside `py.detach`
/// writing directly into a flat row-major buffer, and wraps it zero-copy into a NumPy array.
pub fn try_stack_mats_flat<'py>(
    py: Python<'py>,
    n: usize,
    k: usize,
    label: &str,
    fill: impl FnOnce(&mut [f64]) -> transiograms_core::Result<()> + Send,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    check_stack_mats_memory(n, k, label)?;
    let flat = py
        .detach(|| -> transiograms_core::Result<Vec<f64>> {
            let mut out = vec![0.0f64; n * k * k];
            fill(&mut out)?;
            Ok(out)
        })
        .map_err(to_rust)?;
    Ok(Array3::from_shape_vec((n, k, k), flat)
        .expect("flat buffer matches (n, k, k)")
        .into_pyarray(py))
}

/// Resolves point coordinates, codes, optional holes, and `k` from either a protocol object
/// (in `coords` or `data`) or plain arrays.
pub struct ResolvedPoints {
    pub coords: Vec<[f64; 3]>,
    pub codes: Vec<Code>,
    pub holes: Option<Vec<String>>,
    pub k: usize,
    pub categories: Option<transiograms_core::Categories>,
    pub crs: Option<String>,
    pub length_unit: Option<String>,
}

pub fn resolve_points(
    coords_arg: &Bound<PyAny>,
    codes_arg: Option<&Bound<PyAny>>,
    holes_arg: Option<&Bound<PyAny>>,
    categories_arg: Option<&Bound<PyAny>>,
    data_arg: Option<&Bound<PyAny>>,
    allow_holes: bool,
) -> PyResult<ResolvedPoints> {
    let coords_is_proto = crate::protocol::is_protocol(coords_arg)?;
    let data_is_proto = crate::protocol::is_opt_protocol(data_arg)?;
    if coords_is_proto || data_is_proto {
        let p = crate::protocol::points_from_protocol(
            coords_arg,
            codes_arg.filter(|o| !o.is_none()),
            if allow_holes { holes_arg } else { None },
            categories_arg,
            data_arg,
        )?;
        let holes = if allow_holes {
            p.hole_indices
                .map(|v| v.into_iter().map(|i| i.to_string()).collect())
        } else {
            None
        };
        return Ok(ResolvedPoints {
            coords: p.coords,
            codes: p.codes,
            holes,
            k: p.k,
            categories: p.categories,
            crs: p.crs,
            length_unit: p.length_unit,
        });
    }
    let Some(c_arg) = codes_arg.filter(|o| !o.is_none()) else {
        return Err(invalid("pass codes= alongside coords"));
    };
    let coords = coords(&column(data_arg, coords_arg, "coords")?, "coords")?;
    let codes = codes(&column(data_arg, c_arg, "codes")?, "codes")?;
    let k = categories_k(categories_arg, &codes)?;
    let holes = if allow_holes {
        opt_map(holes_arg, |h| {
            hole_ids(Some(&column(data_arg, h, "holes")?), coords.len())
        })?
    } else {
        None
    };
    Ok(ResolvedPoints {
        coords,
        codes,
        holes,
        k,
        categories: None,
        crs: None,
        length_unit: None,
    })
}

pub fn direction(s: &str) -> PyResult<Direction> {
    parse_enum(
        s,
        "direction",
        &[("up", Direction::Up), ("down", Direction::Down)],
    )
}

/// The shared sequence-data keywords (spec section 5.2).
pub struct SequenceArgs<'py> {
    pub codes: Bound<'py, PyAny>,
    pub holes: Option<Bound<'py, PyAny>>,
    pub from_: Option<Bound<'py, PyAny>>,
    pub to: Option<Bound<'py, PyAny>>,
    pub depth: Option<Bound<'py, PyAny>>,
    pub step: Option<f64>,
    pub gap: f64,
    pub categories: Option<Bound<'py, PyAny>>,
    pub data: Option<Bound<'py, PyAny>>,
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    let n = v.len();
    if n == 0 {
        return None;
    }
    let mid = n / 2;
    let (lo, hi_val, _) = v.select_nth_unstable_by(mid, f64::total_cmp);
    Some(if n % 2 == 1 {
        *hi_val
    } else {
        let lo_max = lo
            .iter()
            .copied()
            .max_by(f64::total_cmp)
            .expect("n >= 2 so lo is non-empty");
        0.5 * (lo_max + *hi_val)
    })
}

/// Median positive within-hole spacing of `depth`.
pub fn infer_step(holes: &[String], depth: &[f64]) -> PyResult<f64> {
    let mut by_hole: std::collections::HashMap<&str, Vec<f64>> = Default::default();
    for (h, &v) in holes.iter().zip(depth) {
        by_hole.entry(h).or_default().push(v);
    }
    let mut spacings = Vec::new();
    for v in by_hole.values_mut() {
        v.sort_by(f64::total_cmp);
        spacings.extend(v.windows(2).map(|w| w[1] - w[0]).filter(|s| *s > 0.0));
    }
    median(spacings).ok_or_else(|| invalid("cannot infer step from depth; pass step="))
}

/// Intervals from `from_` and `to`, regular samples from `depth`, else unit-step codes in row
/// order per hole. Samples spaced wider than `step` leave a gap of `spacing - step`, which breaks
/// the run when larger than `gap`.
pub fn sequence_set(a: SequenceArgs) -> PyResult<SequenceSet> {
    Ok(sequence_set_step(a)?.0)
}

/// `sequence_set` and the sampling step: `step`, inferred from `depth`, 1 for unit-step codes,
/// None for intervals without `step`.
pub fn sequence_set_step(a: SequenceArgs) -> PyResult<(SequenceSet, Option<f64>)> {
    if a.gap.is_nan() || a.gap < 0.0 {
        return Err(invalid(format!("gap must be >= 0, got {}", a.gap)));
    }
    let codes_is_proto = crate::protocol::is_protocol(&a.codes)?;
    let data_is_proto = crate::protocol::is_opt_protocol(a.data.as_ref())?;
    let (codes, k, default_holes, default_iv, iv_cols) = if codes_is_proto || data_is_proto {
        let (proto_obj, code_arg) = if codes_is_proto {
            if a.data.as_ref().is_some_and(|d| !d.is_none()) {
                return Err(invalid(
                    "give a protocol object as codes or as data=, not both",
                ));
            }
            (&a.codes, None)
        } else {
            (a.data.as_ref().unwrap(), Some(&a.codes))
        };
        let p =
            crate::protocol::sequence_from_protocol(proto_obj, code_arg, a.categories.as_ref())?;
        (
            p.codes,
            p.k,
            Some(p.holes_per_row),
            Some((p.from, p.to)),
            Some(p.iv_columns),
        )
    } else {
        let data = a.data.as_ref();
        let c = codes(&column(data, &a.codes, "codes")?, "codes")?;
        let k = categories_k(a.categories.as_ref(), &c)?;
        (c, k, None, None, None)
    };
    let data = iv_cols.as_ref().map(|d| d.as_any()).or(a.data.as_ref());
    let n = codes.len();
    let holes = match opt_map(a.holes.as_ref(), |h| {
        hole_ids(Some(&column(data, h, "holes")?), n)
    })? {
        Some(h) => h,
        None => default_holes.unwrap_or_else(|| vec!["0".to_string(); n]),
    };
    let col = |o: &Option<Bound<'_, PyAny>>, what: &str| -> PyResult<Option<Vec<f64>>> {
        opt_map(o.as_ref(), |o| floats(&column(data, o, what)?, what))
    };
    let (u_from, u_to, u_depth) = (
        col(&a.from_, "from_")?,
        col(&a.to, "to")?,
        col(&a.depth, "depth")?,
    );
    if let Some(d) = u_depth {
        if u_from.is_some() || u_to.is_some() {
            return Err(invalid("give either from_ and to, or depth, not both"));
        }
        let step = match a.step {
            Some(s) => s,
            None => infer_step(&holes, &d)?,
        };
        let set = SequenceSet::from_samples(&holes, &d, &codes, step, k).map_err(to_rust)?;
        return Ok((set, Some(step)));
    }
    if u_from.is_some() != u_to.is_some() {
        return Err(invalid("give from_ and to together"));
    }
    let (from, to, step) = match (u_from, u_to, default_iv) {
        (Some(f), Some(t), _) => (f, t, a.step),
        (None, None, Some((f, t))) => (f, t, a.step),
        (None, None, None) => {
            let mut seen: std::collections::HashMap<&str, f64> = Default::default();
            let from: Vec<f64> = holes
                .iter()
                .map(|h| {
                    let next = seen.entry(h).or_insert(0.0);
                    *next += 1.0;
                    *next - 1.0
                })
                .collect();
            let to: Vec<f64> = from.iter().map(|f| f + 1.0).collect();
            (from, to, Some(1.0))
        }
        _ => unreachable!(),
    };
    let set = SequenceSet::from_intervals(&holes, &from, &to, &codes, k).map_err(to_rust)?;
    Ok((set, step))
}

/// Where each step of each sequence came from, so outputs return in input row order.
#[derive(Clone, Debug, PartialEq)]
pub struct RowMap {
    /// Input row of every step, per sequence, in sequence (direction) order.
    pub rows: Vec<Vec<usize>>,
    pub n_rows: usize,
    /// Rows per input array when the input was a list of arrays.
    pub list: Option<Vec<usize>>,
    pub direction: Direction,
}

/// Reverses rows of a contiguous row-major `(t, d)` flat buffer in place (`O(1)` extra RAM).
pub(crate) fn reverse_rows_in_place(x: &mut [f64], d: usize) {
    if d == 0 {
        return;
    }
    let t = x.len() / d;
    if t <= 1 {
        return;
    }
    if d == 1 {
        x.reverse();
        return;
    }
    let half = t / 2;
    for i in 0..half {
        let j = t - 1 - i;
        let (lo, hi) = x.split_at_mut(j * d);
        lo[i * d..(i + 1) * d].swap_with_slice(&mut hi[..d]);
    }
}

pub fn matrix(obj: &Bound<PyAny>, what: &str) -> PyResult<(usize, usize, Vec<f64>)> {
    if let Ok(a) = obj.extract::<PyReadonlyArray2<f64>>() {
        let view = a.as_array();
        let (t, d) = view.dim();
        let v = match a.as_slice() {
            Ok(s) => s.to_vec(),
            Err(_) => view.iter().copied().collect(),
        };
        return Ok((t, d, v));
    }
    if let Ok(a) = obj.extract::<PyReadonlyArray1<f64>>() {
        let view = a.as_array();
        let t = view.len();
        let v = match a.as_slice() {
            Ok(s) => s.to_vec(),
            Err(_) => view.iter().copied().collect(),
        };
        return Ok((t, 1, v));
    }
    let array =
        asarray(obj, "float64").map_err(|_| invalid(format!("{what} must be a numeric array")))?;
    let ndim: usize = array.getattr("ndim")?.extract()?;
    let array = match ndim {
        1 => array.call_method1("reshape", ((-1i64, 1i64),))?,
        2 => array,
        _ => return Err(invalid(format!("{what} must have shape (t,) or (t, d)"))),
    };
    let a: PyReadonlyArray2<f64> = array.extract()?;
    let view = a.as_array();
    let (t, d) = view.dim();
    let v = match a.as_slice() {
        Ok(s) => s.to_vec(),
        Err(_) => view.iter().copied().collect(),
    };
    Ok((t, d, v))
}

/// HMM input: a list of arrays (one per hole) or one array plus per-row `holes`, or a protocol
/// object. Also returns the validated protocol columns dict when resolved from a protocol object.
pub fn sequences_with_proto<'py>(
    obj: &Bound<'py, PyAny>,
    holes: Option<&Bound<'py, PyAny>>,
    data: Option<&Bound<'py, PyAny>>,
    direction: Direction,
    d_expected: Option<usize>,
) -> PyResult<(Vec<Sequence>, RowMap, Option<Bound<'py, PyDict>>)> {
    let obj_is_proto = crate::protocol::is_protocol(obj)?;
    let data_is_proto = crate::protocol::is_opt_protocol(data)?;
    let mut proto_holes: Option<Vec<String>> = None;
    let mut proto_cols = None;
    let obj = if obj_is_proto {
        let (cols, dh) = crate::protocol::table_columns_from_protocol(obj, None)?;
        proto_holes = dh;
        let py = obj.py();
        let np = py.import("numpy")?;
        let mut arrays = Vec::new();
        for (ck, cv) in cols.iter() {
            let name = ck.cast::<PyString>()?.to_str()?;
            if !name.ends_with("_length") {
                arrays.push(cv);
            }
        }
        if arrays.is_empty() {
            return Err(invalid("protocol object has no columns"));
        }
        proto_cols = Some(cols);
        if arrays.len() == 1 {
            arrays.pop().unwrap()
        } else {
            np.call_method1("column_stack", (arrays,))?
        }
    } else if data_is_proto {
        let (cols, dh) = crate::protocol::table_columns_from_protocol(data.unwrap(), Some(obj))?;
        proto_holes = dh;
        let resolved = column(Some(cols.as_any()), obj, "sequences")?;
        proto_cols = Some(cols);
        resolved
    } else {
        column(data, obj, "sequences")?
    };
    let effective_data = proto_cols.as_ref().map(|c| c.as_any()).or(data);
    let mut pieces: Vec<(usize, Vec<f64>, Vec<usize>)> = Vec::new();
    let mut d_seen = None;
    let mut list = None;
    let mut n_rows = 0;
    let mut check_d = |d: usize| -> PyResult<()> {
        let want = d_expected.or(d_seen).unwrap_or(d);
        if d != want {
            return Err(invalid(format!(
                "every sequence must have {want} channels, found {d}"
            )));
        }
        d_seen = Some(d);
        Ok(())
    };
    if let Ok(items) = obj.cast::<PyList>() {
        if holes.is_some_and(|h| !h.is_none()) {
            return Err(invalid(
                "give holes= only with a single array, not with a list of arrays",
            ));
        }
        let mut lengths = Vec::with_capacity(items.len());
        for (i, item) in items.iter().enumerate() {
            let (t, d, x) = matrix(&item, &format!("sequences[{i}]"))?;
            check_d(d)?;
            pieces.push((d, x, (n_rows..n_rows + t).collect()));
            lengths.push(t);
            n_rows += t;
        }
        list = Some(lengths);
    } else {
        let (t, d, x) = matrix(&obj, "sequences")?;
        check_d(d)?;
        n_rows = t;
        let ids = match holes.filter(|h| !h.is_none()) {
            Some(h) => Some(hole_ids(Some(&column(effective_data, h, "holes")?), t)?),
            None => match proto_holes {
                Some(ph) if ph.len() == t => Some(ph),
                _ => None,
            },
        };
        if let Some(ids) = ids {
            let mut order: std::collections::HashMap<&str, usize> = Default::default();
            let mut groups: Vec<Vec<usize>> = Vec::new();
            for (row, id) in ids.iter().enumerate() {
                let g = *order.entry(id).or_insert_with(|| {
                    groups.push(Vec::new());
                    groups.len() - 1
                });
                groups[g].push(row);
            }
            for rows in groups {
                let mut values = Vec::with_capacity(rows.len() * d);
                for &r in &rows {
                    values.extend_from_slice(&x[r * d..(r + 1) * d]);
                }
                pieces.push((d, values, rows));
            }
        } else if t > 0 {
            pieces.push((d, x, (0..t).collect()));
        }
    }
    let mut seqs = Vec::with_capacity(pieces.len());
    let mut maps = Vec::with_capacity(pieces.len());
    for (d, mut x, mut rows) in pieces {
        if direction == Direction::Up {
            rows.reverse();
            reverse_rows_in_place(&mut x, d);
        }
        seqs.push(Sequence {
            t: rows.len(),
            d,
            x,
        });
        maps.push(rows);
    }
    Ok((
        seqs,
        RowMap {
            rows: maps,
            n_rows,
            list,
            direction,
        },
        proto_cols,
    ))
}

/// HMM input: a list of arrays (one per hole) or one array plus per-row `holes`, or a protocol
/// object.
pub fn sequences(
    obj: &Bound<PyAny>,
    holes: Option<&Bound<PyAny>>,
    data: Option<&Bound<PyAny>>,
    direction: Direction,
    d_expected: Option<usize>,
) -> PyResult<(Vec<Sequence>, RowMap)> {
    let (seqs, map, _) = sequences_with_proto(obj, holes, data, direction, d_expected)?;
    Ok((seqs, map))
}

fn coords_from_2d(a: &PyReadonlyArray2<f64>, what: &str) -> PyResult<Vec<[f64; 3]>> {
    let view = a.as_array();
    let (n, d) = view.dim();
    match d {
        3 => Ok(match a.as_slice() {
            Ok(s) => s.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
            Err(_) => (0..n)
                .map(|i| [view[(i, 0)], view[(i, 1)], view[(i, 2)]])
                .collect(),
        }),
        2 => Ok(match a.as_slice() {
            Ok(s) => s.chunks_exact(2).map(|c| [c[0], c[1], 0.0]).collect(),
            Err(_) => (0..n).map(|i| [view[(i, 0)], view[(i, 1)], 0.0]).collect(),
        }),
        _ => Err(invalid(format!("{what} must have shape (n, 3) or (n, 2)"))),
    }
}

/// `(n, 3)` coordinates; `(n, 2)` gets z = 0.
pub fn coords(obj: &Bound<PyAny>, what: &str) -> PyResult<Vec<[f64; 3]>> {
    if let Ok(a) = obj.extract::<PyReadonlyArray2<f64>>() {
        return coords_from_2d(&a, what);
    }
    let array =
        asarray(obj, "float64").map_err(|_| invalid(format!("{what} must be a numeric array")))?;
    if let Ok(a) = array.extract::<PyReadonlyArray2<f64>>() {
        return coords_from_2d(&a, what);
    }
    let ndim: usize = array.getattr("ndim")?.extract()?;
    if ndim == 1 {
        Err(invalid(format!("{what} must have shape (n, 3) or (n, 2)")))
    } else {
        Err(invalid(format!("{what} must have shape (t,) or (t, d)")))
    }
}

pub fn to_rust(e: transiograms_core::Error) -> PyErr {
    match e {
        transiograms_core::Error::InvalidInput(m) => invalid(m),
        transiograms_core::Error::Convergence(m) => convergence(m),
    }
}

pub fn vec1<'py>(py: Python<'py>, v: Vec<f64>) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_vec(py, v)
}

pub fn mat2<'py>(py: Python<'py>, m: &Mat) -> Bound<'py, PyArray2<f64>> {
    Array2::from_shape_fn((m.nrows(), m.ncols()), |(i, j)| m[(i, j)]).into_pyarray(py)
}

/// `(n, r, c)` stack of equally shaped matrices.
pub fn mat3<'py>(py: Python<'py>, ms: &[Mat], r: usize, c: usize) -> Bound<'py, PyArray3<f64>> {
    Array3::from_shape_fn((ms.len(), r, c), |(n, i, j)| ms[n][(i, j)]).into_pyarray(py)
}

/// A 2-D float64 matrix.
pub fn mat(obj: &Bound<PyAny>, what: &str) -> PyResult<Mat> {
    if let Ok(a) = obj.extract::<PyReadonlyArray2<f64>>() {
        let v = a.as_array();
        let (r, c) = v.dim();
        return Ok(Mat::from_fn(r, c, |i, j| v[(i, j)]));
    }
    let array =
        asarray(obj, "float64").map_err(|_| invalid(format!("{what} must be a numeric matrix")))?;
    let a: PyReadonlyArray2<f64> = array
        .extract()
        .map_err(|_| invalid(format!("{what} must be a 2-D numeric matrix")))?;
    let v = a.as_array();
    let (r, c) = v.dim();
    Ok(Mat::from_fn(r, c, |i, j| v[(i, j)]))
}

fn lags3_from_2d(a: &PyReadonlyArray2<f64>, what: &str) -> PyResult<Vec<[f64; 3]>> {
    let view = a.as_array();
    let (n, d) = view.dim();
    if d != 3 {
        return Err(invalid(format!("{what} must have shape (3,) or (n, 3)")));
    }
    Ok(match a.as_slice() {
        Ok(s) => s.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
        Err(_) => (0..n)
            .map(|i| [view[(i, 0)], view[(i, 1)], view[(i, 2)]])
            .collect(),
    })
}

fn lags3_from_1d(a: &PyReadonlyArray1<f64>, what: &str) -> PyResult<Vec<[f64; 3]>> {
    let view = a.as_array();
    if view.len() != 3 {
        return Err(invalid(format!("{what} must have shape (3,) or (n, 3)")));
    }
    Ok(vec![[view[0], view[1], view[2]]])
}

/// `(n, 3)` lags or one `(3,)` lag; the flag says whether one lag was given.
pub fn lags3(obj: &Bound<PyAny>, what: &str) -> PyResult<(Vec<[f64; 3]>, bool)> {
    if let Ok(a) = obj.extract::<PyReadonlyArray2<f64>>() {
        return Ok((lags3_from_2d(&a, what)?, false));
    }
    if let Ok(a) = obj.extract::<PyReadonlyArray1<f64>>() {
        return Ok((lags3_from_1d(&a, what)?, true));
    }
    let array = asarray(obj, "float64").map_err(|_| invalid(format!("{what} must be numeric")))?;
    if let Ok(a) = array.extract::<PyReadonlyArray2<f64>>() {
        return Ok((lags3_from_2d(&a, what)?, false));
    }
    if let Ok(a) = array.extract::<PyReadonlyArray1<f64>>() {
        return Ok((lags3_from_1d(&a, what)?, true));
    }
    Err(invalid(format!("{what} must have shape (t,) or (t, d)")))
}

/// Whether `obj` is 0-dimensional; size-1 arrays are not scalars on any NumPy version.
pub fn is_scalar(obj: &Bound<PyAny>) -> PyResult<bool> {
    if obj.is_instance_of::<PyFloat>() || obj.is_instance_of::<PyInt>() {
        return Ok(true);
    }
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        return Ok(false);
    }
    if let Ok(ndim) = obj.getattr("ndim").and_then(|n| n.extract::<usize>()) {
        return Ok(ndim == 0);
    }
    Ok(obj
        .py()
        .import("numpy")?
        .call_method1("ndim", (obj,))?
        .extract::<usize>()?
        == 0)
}

/// A float or a 1-D array of floats; the flag says whether a scalar was given.
pub fn scalar_or_floats(obj: &Bound<PyAny>, what: &str) -> PyResult<(Vec<f64>, bool)> {
    if is_scalar(obj)? {
        let v = obj
            .extract::<f64>()
            .map_err(|_| invalid(format!("{what} must be a number or a 1-D numeric array")))?;
        return Ok((vec![v], true));
    }
    Ok((floats(obj, what)?, false))
}

/// Hole ids as u32 indices in first-appearance order.
pub fn hole_indices(ids: &[String]) -> Vec<u32> {
    let mut seen: std::collections::HashMap<&str, u32> = Default::default();
    ids.iter()
        .map(|h| {
            let n = seen.len() as u32;
            *seen.entry(h).or_insert(n)
        })
        .collect()
}

fn copy_bool_array(a: &PyReadonlyArrayDyn<bool>, n: usize) -> PyResult<Vec<bool>> {
    let view = a.as_array();
    let len = view.len();
    if len != n {
        return Err(invalid(format!("mask has {len} values for {n} cells")));
    }
    Ok(match a.as_slice() {
        Ok(s) => s.to_vec(),
        Err(_) => view.iter().copied().collect(),
    })
}

/// Mask of `n` booleans, or None.
pub fn mask(obj: Option<&Bound<PyAny>>, n: usize) -> PyResult<Option<Vec<bool>>> {
    let Some(obj) = obj.filter(|o| !o.is_none()) else {
        return Ok(None);
    };
    if let Ok(a) = obj.extract::<PyReadonlyArray1<bool>>() {
        let view = a.as_array();
        let len = view.len();
        if len != n {
            return Err(invalid(format!("mask has {len} values for {n} cells")));
        }
        return Ok(Some(match a.as_slice() {
            Ok(s) => s.to_vec(),
            Err(_) => view.iter().copied().collect(),
        }));
    }
    if let Ok(a) = obj.extract::<PyReadonlyArrayDyn<bool>>() {
        return Ok(Some(copy_bool_array(&a, n)?));
    }
    let arr = asarray(obj, "bool").map_err(|_| invalid("mask must be a boolean array"))?;
    let a: PyReadonlyArrayDyn<bool> = arr
        .extract()
        .map_err(|_| invalid("mask must be a boolean array"))?;
    Ok(Some(copy_bool_array(&a, n)?))
}

/// A `seed` argument as u64, or InvalidInput naming it when it is outside `0..2**64`.
pub fn seed(seed: i128) -> PyResult<u64> {
    u64::try_from(seed)
        .map_err(|_| invalid(format!("seed must be an integer in 0..2**64-1, not {seed}")))
}
