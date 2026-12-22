//! `__minetypes__` protocol v1 producer and consumer validation.

use std::collections::{HashMap, HashSet};

use numpy::{Element, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyList, PyString, PyType};
use transiograms_core::{Categories, Code, Grid, MISSING};

use crate::args::{categories_k, codes, column, coords, to_rust};
use crate::core::{PyCategories, PyGrid};
use crate::invalid;

pub const ALL_KINDS: &[&str] = &[
    "table",
    "categories",
    "grid",
    "block_model",
    "point_set",
    "mesh",
    "polylines",
    "drillholes",
    "intervals",
    "composites",
    "seismic_volume",
    "prestack_volume",
];

pub const COMMON_KEYS: &[&str] = &[
    "protocol",
    "kind",
    "columns",
    "units",
    "categories",
    "crs",
    "length_unit",
];

macro_rules! ensure {
    ($cond:expr, $($arg:tt)+) => {{
        let ok: bool = $cond;
        if !ok {
            return Err(invalid(format_args!($($arg)+)));
        }
    }};
}

// --- Dict, string, sequence, and array accessors ---

fn req<'py>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<Bound<'py, PyAny>> {
    d.get_item(k)?
        .ok_or_else(|| invalid(format!("missing protocol key {k:?}")))
}

fn req_all(d: &Bound<PyDict>, keys: &[&str], ctx: &str) -> PyResult<()> {
    for &k in keys {
        if !d.contains(k)? {
            let pfx = if ctx.is_empty() {
                String::new()
            } else {
                format!("{ctx}: ")
            };
            return Err(invalid(format!("{pfx}missing protocol key {k:?}")));
        }
    }
    Ok(())
}

fn req_dict<'py>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<Bound<'py, PyDict>> {
    req(d, k)?
        .cast_into::<PyDict>()
        .map_err(|_| invalid(format!("{k} must be a dict")))
}

fn opt_dict<'py>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<Option<Bound<'py, PyDict>>> {
    let obj = req(d, k)?;
    if obj.is_none() {
        return Ok(None);
    }
    obj.cast_into::<PyDict>()
        .map(Some)
        .map_err(|_| invalid(format!("{k} must be a dict or None")))
}

fn req_str(obj: &Bound<PyAny>, what: &str) -> PyResult<String> {
    let s = obj
        .cast::<PyString>()
        .map_err(|_| invalid(format!("{what} must be a string")))?;
    Ok(s.to_str()?.to_string())
}

fn opt_str(obj: &Bound<PyAny>, what: &str) -> PyResult<Option<String>> {
    if obj.is_none() {
        return Ok(None);
    }
    let s = obj
        .cast::<PyString>()
        .map_err(|_| invalid(format!("{what} must be a string or None")))?;
    Ok(Some(s.to_str()?.to_string()))
}

fn require_none(d: &Bound<PyDict>, layout: &str, keys: &[&str]) -> PyResult<()> {
    for &k in keys {
        ensure!(
            req(d, k)?.is_none(),
            "block_model with layout={layout:?} must have {k}=None"
        );
    }
    Ok(())
}

fn unique_string_seq(obj: &Bound<PyAny>, key: &str, unique: bool) -> PyResult<Vec<String>> {
    let err = || invalid(format!("{key} must be a sequence of strings"));
    if obj.cast::<PyString>().is_ok()
        || obj.cast::<PyBytes>().is_ok()
        || obj.cast::<PyDict>().is_ok()
    {
        return Err(err());
    }
    let items: Vec<Bound<PyAny>> = obj
        .try_iter()
        .map_err(|_| err())?
        .collect::<PyResult<_>>()?;
    let mut out = Vec::with_capacity(items.len());
    let mut seen = HashSet::with_capacity(if unique { items.len() } else { 0 });
    for (i, item) in items.iter().enumerate() {
        let s = req_str(item, &format!("{key}[{i}]"))?;
        ensure!(!s.is_empty(), "{key}[{i}] must not be empty");
        ensure!(
            !unique || seen.insert(s.clone()),
            "{key} contains duplicate {s:?}"
        );
        out.push(s);
    }
    Ok(out)
}

fn triple<T: Copy + Default>(
    obj: &Bound<PyAny>,
    key: &str,
    desc: &str,
    mut parse: impl FnMut(usize, &Bound<PyAny>) -> PyResult<T>,
) -> PyResult<[T; 3]> {
    let err = || invalid(format!("{key} must be 3 {desc}"));
    if obj.cast::<PyString>().is_ok() || obj.cast::<PyBytes>().is_ok() {
        return Err(err());
    }
    let items: Vec<Bound<PyAny>> = obj
        .try_iter()
        .map_err(|_| err())?
        .collect::<PyResult<_>>()?;
    ensure!(
        items.len() == 3,
        "{key} must have length 3, got {}",
        items.len()
    );
    let mut out = [T::default(); 3];
    for (i, item) in items.iter().enumerate() {
        ensure!(
            !item.is_instance_of::<PyBool>(),
            "{key}[{i}] must not be bool"
        );
        out[i] = parse(i, item)?;
    }
    Ok(out)
}

fn triple_f64(obj: &Bound<PyAny>, key: &str) -> PyResult<[f64; 3]> {
    triple(obj, key, "finite floats", |i, item| {
        let v: f64 = item
            .extract()
            .map_err(|_| invalid(format!("{key}[{i}] must be a float")))?;
        ensure!(v.is_finite(), "{key}[{i}] must be finite, got {v}");
        Ok(v)
    })
}

fn triple_usize(obj: &Bound<PyAny>, key: &str) -> PyResult<[usize; 3]> {
    let out = triple(obj, key, "positive integers", |i, item| {
        let v: i64 = item
            .extract()
            .map_err(|_| invalid(format!("{key}[{i}] must be an integer")))?;
        ensure!(v >= 1, "{key}[{i}] must be >= 1, got {v}");
        Ok(v as usize)
    })?;
    ensure!(
        out.iter()
            .try_fold(1i64, |a, &c| a.checked_mul(c as i64))
            .is_some(),
        "{key} product exceeds 2^63 - 1"
    );
    Ok(out)
}

/// Checks that `arr` is a C-contiguous, native-endian `numpy.ndarray`, returning `(shape, dtype_name, dtype_kind)`.
pub fn check_array(
    arr: &Bound<PyAny>,
    key: &str,
    expected_ndim: Option<usize>,
) -> PyResult<(Vec<usize>, String, String)> {
    let ndarray_ty = arr.py().import("numpy")?.getattr("ndarray")?;
    ensure!(
        arr.is_instance(&ndarray_ty)?,
        "{key} must be a numpy.ndarray"
    );
    ensure!(
        arr.getattr("flags")?
            .getattr("c_contiguous")?
            .extract::<bool>()?,
        "{key} must be C-contiguous"
    );
    let dtype = arr.getattr("dtype")?;
    let bo: String = dtype.getattr("byteorder")?.extract()?;
    ensure!(bo == "=" || bo == "|", "{key} must be native-endian");
    let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
    if let Some(ndim) = expected_ndim {
        ensure!(
            shape.len() == ndim,
            "{key} must be {ndim}-D, got shape {shape:?}"
        );
    }
    Ok((
        shape,
        dtype.getattr("name")?.extract()?,
        dtype.getattr("kind")?.extract()?,
    ))
}

fn array_1d<'py, T: Element>(
    obj: &Bound<'py, PyAny>,
    key: &str,
    dtype: &str,
    expected_len: Option<usize>,
) -> PyResult<PyReadonlyArray1<'py, T>> {
    let (shape, dt, _) = check_array(obj, key, Some(1))?;
    ensure!(dt == dtype, "{key} must have dtype {dtype}, got {dt}");
    if let Some(n) = expected_len {
        ensure!(
            shape[0] == n,
            "{key} must be {dtype} of shape ({n},), got {dt} {shape:?}"
        );
    }
    Ok(obj.extract()?)
}

fn array_2d<'py, T: Element>(
    obj: &Bound<'py, PyAny>,
    key: &str,
    dtype: &str,
    expected_rows: Option<usize>,
    cols: usize,
) -> PyResult<PyReadonlyArray2<'py, T>> {
    let (shape, dt, _) = check_array(obj, key, Some(2))?;
    ensure!(dt == dtype, "{key} must have dtype {dtype}, got {dt}");
    ensure!(
        shape[1] == cols && expected_rows.is_none_or(|r| shape[0] == r),
        "{key} has shape {shape:?}, expected ({}, {cols})",
        expected_rows.map_or_else(|| "N".to_string(), |r| r.to_string())
    );
    Ok(obj.extract()?)
}

fn req_f64_1d_array<'py>(
    d: &Bound<'py, PyDict>,
    key: &str,
    label: &str,
    len: usize,
    finite: bool,
) -> PyResult<PyReadonlyArray1<'py, f64>> {
    let a = array_1d::<f64>(&req(d, key)?, label, "float64", Some(len))?;
    let s = a.as_slice()?;
    ensure!(
        !finite || s.iter().all(|v| v.is_finite()),
        "{label} must be finite"
    );
    Ok(a)
}

fn req_f64_1d(
    d: &Bound<PyDict>,
    key: &str,
    label: &str,
    len: usize,
    finite: bool,
) -> PyResult<Vec<f64>> {
    let a = req_f64_1d_array(d, key, label, len, finite)?;
    Ok(a.as_slice()?.to_vec())
}

fn validate_monotonic_u64_slice(s: &[u64], key: &str, strict: bool, bound: u64) -> PyResult<()> {
    let ordered = s
        .windows(2)
        .all(|w| if strict { w[1] > w[0] } else { w[1] >= w[0] });
    ensure!(
        ordered,
        "{key} must be {}",
        if strict {
            "strictly increasing"
        } else {
            "non-decreasing"
        }
    );
    if let Some(&last) = s.last() {
        ensure!(
            last < bound,
            "{key} value {last} is out of bounds for {bound} parent cells"
        );
    }
    Ok(())
}

fn validate_monotonic_u64(
    arr: &Bound<PyAny>,
    key: &str,
    strict: bool,
    bound: u64,
) -> PyResult<usize> {
    let a = array_1d::<u64>(arr, key, "uint64", None)?;
    let s = a.as_slice()?;
    validate_monotonic_u64_slice(s, key, strict, bound)?;
    Ok(s.len())
}

fn check_monotonic_u64(
    arr: &Bound<PyAny>,
    key: &str,
    strict: bool,
    bound: u64,
) -> PyResult<Vec<u64>> {
    let a = array_1d::<u64>(arr, key, "uint64", None)?;
    let s = a.as_slice()?;
    validate_monotonic_u64_slice(s, key, strict, bound)?;
    Ok(s.to_vec())
}

fn validate_hole_index_array<'py>(
    arr: &Bound<'py, PyAny>,
    key: &str,
    n_holes: usize,
) -> PyResult<PyReadonlyArray1<'py, i32>> {
    let a = array_1d::<i32>(arr, key, "int32", None)?;
    let s = a.as_slice()?;
    let h_len = n_holes as i32;
    for (r, &h) in s.iter().enumerate() {
        ensure!(
            (0..h_len).contains(&h),
            "{key}[{r}] = {h} is out of range for {h_len} holes"
        );
    }
    Ok(a)
}

fn check_hole_index(arr: &Bound<PyAny>, key: &str, n_holes: usize) -> PyResult<Vec<i32>> {
    let a = validate_hole_index_array(arr, key, n_holes)?;
    Ok(a.as_slice()?.to_vec())
}

fn check_int32_codes(arr: &Bound<PyAny>, k: usize, key: &str) -> PyResult<()> {
    let a: PyReadonlyArray1<i32> = arr
        .extract()
        .map_err(|_| invalid(format!("{key} must be a 1-D int32 array")))?;
    for (row, &v) in a.as_slice()?.iter().enumerate() {
        ensure!(
            (-1..k as i32).contains(&v),
            "{key} code {v} at row {row} is outside -1..{}",
            k.saturating_sub(1)
        );
    }
    Ok(())
}

fn validate_coords_array(
    arr: &Bound<PyAny>,
    key: &str,
    expected_rows: Option<usize>,
) -> PyResult<()> {
    let a = array_2d::<f64>(arr, key, "float64", expected_rows, 3)?;
    let s = a.as_slice()?;
    ensure!(
        s.iter().all(|v| v.is_finite()),
        "{key} must contain finite coordinates"
    );
    Ok(())
}

fn check_coords_array(
    arr: &Bound<PyAny>,
    key: &str,
    expected_rows: Option<usize>,
) -> PyResult<Vec<[f64; 3]>> {
    let a = array_2d::<f64>(arr, key, "float64", expected_rows, 3)?;
    let s = a.as_slice()?;
    ensure!(
        s.iter().all(|v| v.is_finite()),
        "{key} must contain finite coordinates"
    );
    Ok(s.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect())
}

// --- Detection, CRS / unit labels, and common validation ---

/// Whether `obj` is a `__minetypes__` protocol object or a protocol dict.
pub fn is_protocol(obj: &Bound<PyAny>) -> PyResult<bool> {
    if obj.is_none() || obj.is_instance_of::<PyType>() {
        return Ok(false);
    }
    if obj.hasattr("__minetypes__")? {
        return Ok(true);
    }
    if let Ok(d) = obj.cast::<PyDict>() {
        return Ok(d.contains("protocol")?
            || d.get_item("kind")?
                .is_some_and(|k| k.cast::<PyString>().is_ok()));
    }
    Ok(false)
}

/// Whether an optional Python argument is a `__minetypes__` protocol object or dict.
pub(crate) fn is_opt_protocol(obj: Option<&Bound<PyAny>>) -> PyResult<bool> {
    match obj.filter(|o| !o.is_none()) {
        Some(o) => is_protocol(o),
        None => Ok(false),
    }
}

/// Calls `obj.__minetypes__()` when present, or casts `obj` to a `PyDict`.
pub fn protocol_dict<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    if !obj.is_instance_of::<PyType>() && obj.hasattr("__minetypes__")? {
        return obj
            .call_method0("__minetypes__")?
            .cast_into::<PyDict>()
            .map_err(|_| invalid("__minetypes__() must return a dict"));
    }
    obj.cast::<PyDict>()
        .cloned()
        .map_err(|_| invalid("expected a __minetypes__ protocol object or dict"))
}

fn is_alnum(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric())
}

/// Canonical CRS key of a declared CRS label (ECOSYSTEM.md "CRS and unit labels").
pub fn crs_key(label: &str) -> PyResult<String> {
    let t = label.trim();
    ensure!(!t.is_empty(), "crs must not be empty or whitespace");
    if let Some((auth, code)) = t.split_once(':') {
        let code = code.trim();
        if is_alnum(auth) && is_alnum(code) {
            return Ok(format!("{}:{code}", auth.to_ascii_uppercase()));
        }
    }
    if let Some(epsg) = wkt_top_level_epsg(t) {
        return Ok(format!("EPSG:{epsg}"));
    }
    let (mut out, mut in_quotes, mut in_ws) = (String::new(), false, false);
    for ch in t.chars() {
        if !in_quotes && ch.is_whitespace() {
            in_ws = true;
            continue;
        }
        if std::mem::take(&mut in_ws) {
            out.push(' ');
        }
        if ch == '"' {
            in_quotes = !in_quotes;
        }
        out.push(if in_quotes {
            ch
        } else {
            ch.to_ascii_uppercase()
        });
    }
    Ok(out)
}

fn wkt_top_level_epsg(t: &str) -> Option<String> {
    let open = t.find(['[', '('])?;
    let prefix = t[..open].trim();
    if prefix.is_empty()
        || !prefix.chars().all(|c| c.is_ascii_alphabetic() || c == '_')
        || !t.ends_with([']', ')'])
    {
        return None;
    }
    let inner = t[open + 1..t.len() - 1].trim();
    let (mut depth, mut in_quotes, mut last_comma) = (0i32, false, None);
    for (idx, ch) in inner.char_indices() {
        if ch == '"' {
            in_quotes = !in_quotes;
        } else if !in_quotes {
            match ch {
                '[' | '(' => depth += 1,
                ']' | ')' => depth -= 1,
                ',' if depth == 0 => last_comma = Some(idx),
                _ => {}
            }
        }
    }
    if depth != 0 || in_quotes {
        return None;
    }
    let last_item = last_comma.map_or(inner, |c| inner[c + 1..].trim());
    let item_open = last_item.find(['[', '('])?;
    let kw = last_item[..item_open].trim();
    if !last_item.ends_with([']', ')'])
        || (!kw.eq_ignore_ascii_case("ID") && !kw.eq_ignore_ascii_case("AUTHORITY"))
    {
        return None;
    }
    let (auth, code) = last_item[item_open + 1..last_item.len() - 1]
        .trim()
        .split_once(',')?;
    let auth = auth.trim().trim_matches('"').trim();
    let code = code.trim().trim_matches('"').trim();
    (auth.eq_ignore_ascii_case("EPSG") && is_alnum(code)).then(|| code.to_string())
}

fn check_length_unit(u: &str) -> PyResult<String> {
    let s = u.trim();
    ensure!(!s.is_empty(), "length_unit must not be empty or whitespace");
    Ok(s.to_string())
}

fn combine_label(
    a: Option<&str>,
    b: Option<&str>,
    name: &str,
    preserve_original: bool,
    key_fn: impl Fn(&str) -> PyResult<String>,
) -> PyResult<Option<String>> {
    let keep = |raw: &str, key: String| {
        if preserve_original {
            raw.to_string()
        } else {
            key
        }
    };
    match (a, b) {
        (None, None) => Ok(None),
        (Some(x), None) | (None, Some(x)) => Ok(Some(keep(x, key_fn(x)?))),
        (Some(a), Some(b)) => {
            let (ka, kb) = (key_fn(a)?, key_fn(b)?);
            ensure!(ka == kb, "{name} mismatch: {a:?} vs {b:?}");
            Ok(Some(keep(a, ka)))
        }
    }
}

/// Combines two optional CRS labels, raising `InvalidInput` on mismatch.
pub fn combine_crs(a: Option<&str>, b: Option<&str>) -> PyResult<Option<String>> {
    combine_label(a, b, "crs", true, crs_key)
}

/// Combines two optional length_unit labels, raising `InvalidInput` on mismatch.
pub fn combine_length_unit(a: Option<&str>, b: Option<&str>) -> PyResult<Option<String>> {
    combine_label(a, b, "length_unit", false, check_length_unit)
}

/// Validates the 7 common keys and returns `(kind, crs, length_unit)`.
pub fn validate_common(
    d: &Bound<PyDict>,
    expected_kinds: &[&str],
) -> PyResult<(String, Option<String>, Option<String>)> {
    req_all(d, COMMON_KEYS, "")?;
    let p = req(d, "protocol")?;
    ensure!(
        !p.is_instance_of::<PyBool>() && p.extract::<i64>().ok() == Some(1),
        "protocol must be 1, got {}",
        p.repr()?
    );
    let kind = req_str(&req(d, "kind")?, "kind")?;
    ensure!(ALL_KINDS.contains(&kind.as_str()), "unknown kind {kind:?}");
    ensure!(
        expected_kinds.contains(&kind.as_str()),
        "kind {kind:?} is not accepted here; expected {}",
        expected_kinds.join(", ")
    );
    let crs = opt_str(&req(d, "crs")?, "crs")?;
    if let Some(s) = &crs {
        crs_key(s)?;
    }
    let length_unit = opt_str(&req(d, "length_unit")?, "length_unit")?
        .map(|s| check_length_unit(&s))
        .transpose()?;
    for k in ["columns", "units", "categories"] {
        req_dict(d, k)?;
    }
    Ok((kind, crs, length_unit))
}

// --- Categories and table validation ---

/// Validates a category entry (`names`, `colors`, `mapping`, `other`) and returns `Categories`.
pub fn validate_category_entry(d: &Bound<PyDict>, ctx: &str) -> PyResult<Categories> {
    req_all(d, &["names", "colors", "mapping", "other"], ctx)?;
    let names = unique_string_seq(&req(d, "names")?, &format!("{ctx} \"names\""), true)?;
    ensure!(!names.is_empty(), "{ctx} \"names\" must not be empty");
    let seen: HashSet<&str> = names.iter().map(String::as_str).collect();
    let colors_obj = req(d, "colors")?;
    let colors = if colors_obj.is_none() {
        None
    } else {
        let c = unique_string_seq(&colors_obj, &format!("{ctx} \"colors\""), false)?;
        ensure!(
            c.len() == names.len(),
            "{ctx} \"colors\" has {} entries for {} names",
            c.len(),
            names.len()
        );
        Some(c)
    };
    let mapping = req(d, "mapping")?
        .cast_into::<PyDict>()
        .map_err(|_| invalid(format!("{ctx} \"mapping\" must be a dict")))?;
    for (mk, mv) in mapping.iter() {
        let (Ok(ks), Ok(vs)) = (mk.cast::<PyString>(), mv.cast::<PyString>()) else {
            return Err(invalid(format!(
                "{ctx} \"mapping\" keys and values must be strings"
            )));
        };
        let (k, v) = (ks.to_str()?, vs.to_str()?);
        ensure!(
            !k.is_empty() && !seen.contains(k),
            "{ctx} \"mapping\" key {k:?} must be non-empty and not in \"names\""
        );
        ensure!(
            seen.contains(v),
            "{ctx} \"mapping\" value {v:?} is not in \"names\""
        );
    }
    if let Some(o) = opt_str(&req(d, "other")?, &format!("{ctx} \"other\""))? {
        let last = names.last().unwrap();
        ensure!(
            o == *last,
            "{ctx} \"other\" {o:?} must equal the last name {last:?}"
        );
    }
    Categories::new(names, colors).map_err(to_rust)
}

/// Builds a category entry dict `{names, colors, mapping, other}`.
pub fn category_entry_dict<'py>(
    py: Python<'py>,
    names: &[String],
    colors: Option<&[String]>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("names", PyList::new(py, names)?)?;
    d.set_item("colors", colors.map(|c| PyList::new(py, c)).transpose()?)?;
    d.set_item("mapping", PyDict::new(py))?;
    d.set_item("other", py.None())?;
    Ok(d)
}

/// Validates a `categories` protocol object or dict and returns `Categories`.
pub fn categories_from_protocol(obj: &Bound<PyAny>) -> PyResult<Categories> {
    let d = protocol_dict(obj)?;
    validate_common(&d, &["categories"])?;
    for k in ["columns", "units", "categories"] {
        ensure!(
            req_dict(&d, k)?.is_empty(),
            "kind \"categories\" must have empty {k}"
        );
    }
    validate_category_entry(&d, "categories")
}

fn validate_table_fields(
    d: &Bound<PyDict>,
    n_rows: usize,
    extra_cat_cols: &[(&str, Bound<PyAny>)],
) -> PyResult<()> {
    let columns = req_dict(d, "columns")?;
    let units = req_dict(d, "units")?;
    let categories = req_dict(d, "categories")?;

    let mut cat_map = HashMap::new();
    for (ck, cv) in categories.iter() {
        let cname = req_str(&ck, "categories key")?;
        ensure!(
            columns.contains(&ck)? || extra_cat_cols.iter().any(|(n, _)| *n == cname),
            "categories key {cname:?} is not in columns"
        );
        let cdict = cv
            .cast::<PyDict>()
            .map_err(|_| invalid(format!("categories[{cname:?}] must be a dict")))?;
        let cat = validate_category_entry(cdict, &format!("categories[{cname:?}]"))?;
        cat_map.insert(cname, cat);
    }
    for (uk, uv) in units.iter() {
        let uname = req_str(&uk, "units key")?;
        ensure!(
            columns.contains(&uk)?,
            "units key {uname:?} is not in columns"
        );
        ensure!(
            !req_str(&uv, &format!("units[{uname:?}]"))?
                .trim()
                .is_empty(),
            "units[{uname:?}] must not be empty"
        );
    }
    for (col_k, col_v) in columns.iter() {
        let col_name = req_str(&col_k, "columns key")?;
        ensure!(!col_name.is_empty(), "columns key must not be empty");
        let key_label = format!("columns[{col_name:?}]");
        let (shape, dtype_name, dtype_kind) = check_array(&col_v, &key_label, Some(1))?;
        ensure!(
            shape[0] == n_rows,
            "{key_label} has length {}, expected {n_rows}",
            shape[0]
        );
        if let Some(cat) = cat_map.get(&col_name) {
            ensure!(
                dtype_name == "int32",
                "{key_label} is in categories and must have dtype int32, got {dtype_name}"
            );
            check_int32_codes(&col_v, cat.len(), &key_label)?;
        } else {
            let allowed = matches!(
                dtype_name.as_str(),
                "float64" | "float32" | "int64" | "int32" | "bool"
            ) || matches!(dtype_kind.as_str(), "U" | "T");
            ensure!(allowed, "{key_label} has unsupported dtype {dtype_name}");
            if dtype_name == "float64" {
                let a: PyReadonlyArray1<f64> = col_v.extract()?;
                ensure!(
                    !a.as_slice()?.iter().any(|v| v.is_infinite()),
                    "{key_label} must not contain +/- Inf"
                );
            } else if dtype_name == "float32" {
                let a: PyReadonlyArray1<f32> = col_v.extract()?;
                ensure!(
                    !a.as_slice()?.iter().any(|v| v.is_infinite()),
                    "{key_label} must not contain +/- Inf"
                );
            }
        }
    }
    for (ename, earr) in extra_cat_cols {
        let cat = cat_map.get(*ename).ok_or_else(|| {
            invalid(format!(
                "{ename} is set and must have an entry in categories"
            ))
        })?;
        check_int32_codes(earr, cat.len(), ename)?;
    }
    Ok(())
}

// --- Grid and block_model validation ---

fn validate_grid_geometry(d: &Bound<PyDict>, kind: &str) -> PyResult<(Grid, [f64; 3])> {
    ensure!(!d.contains("coords")?, "{kind} must not carry \"coords\"");
    req_all(d, &["origin", "size", "count", "rotation"], "")?;
    let origin = triple_f64(&req(d, "origin")?, "origin")?;
    let size = triple_f64(&req(d, "size")?, "size")?;
    for (i, &s) in size.iter().enumerate() {
        ensure!(s > 0.0, "size[{i}] must be > 0, got {s}");
    }
    let count = triple_usize(&req(d, "count")?, "count")?;
    let rotation = triple_f64(&req(d, "rotation")?, "rotation")?;
    Ok((Grid::new(origin, size, count).map_err(to_rust)?, rotation))
}

/// Validates a `grid` or `block_model` dict and returns `(grid, rotation, layout, masked_index, n_rows)`.
pub fn validate_grid_or_block_model(
    d: &Bound<PyDict>,
    kind: &str,
) -> PyResult<(Grid, [f64; 3], String, Option<Vec<u64>>, usize)> {
    let (grid, rotation) = validate_grid_geometry(d, kind)?;
    if kind == "grid" {
        let n_rows = grid.n_cells();
        validate_table_fields(d, n_rows, &[])?;
        return Ok((grid, rotation, "regular".to_string(), None, n_rows));
    }
    req_all(
        d,
        &["layout", "index", "parent", "offset", "scale", "subgrid"],
        "",
    )?;
    let layout = req_str(&req(d, "layout")?, "layout")?;
    let n_parent = grid.n_cells() as u64;
    let (masked_index, n_rows) = match layout.as_str() {
        "regular" => {
            require_none(
                d,
                "regular",
                &["index", "parent", "offset", "scale", "subgrid"],
            )?;
            (None, grid.n_cells())
        }
        "masked" => {
            require_none(d, "masked", &["parent", "offset", "scale", "subgrid"])?;
            let idx = check_monotonic_u64(&req(d, "index")?, "index", true, n_parent)?;
            let n = idx.len();
            (Some(idx), n)
        }
        "subblocked" => {
            require_none(d, "subblocked", &["index"])?;
            let n_rows = validate_monotonic_u64(&req(d, "parent")?, "parent", false, n_parent)?;
            let off_arr =
                array_2d::<f32>(&req(d, "offset")?, "offset", "float32", Some(n_rows), 3)?;
            let sc_arr = array_2d::<f32>(&req(d, "scale")?, "scale", "float32", Some(n_rows), 3)?;
            let (off, sc) = (off_arr.as_slice()?, sc_arr.as_slice()?);
            for (&c, &s) in off.iter().zip(sc) {
                ensure!(
                    c.is_finite() && c > 0.0 && c < 1.0,
                    "offset must be finite and in (0, 1), got {c}"
                );
                ensure!(
                    s.is_finite() && s > 0.0 && s <= 1.0,
                    "scale must be finite and in (0, 1], got {s}"
                );
                ensure!(
                    c - 0.5 * s >= -1e-6 && c + 0.5 * s <= 1.0 + 1e-6,
                    "offset and scale extend outside the parent cell bounds"
                );
            }
            let sg_obj = req(d, "subgrid")?;
            if !sg_obj.is_none() {
                let sg = triple_usize(&sg_obj, "subgrid")?;
                for a in 0..3 {
                    ensure!(
                        sg[a] <= u32::MAX as usize,
                        "subgrid[{a}] must be <= 2^32 - 1"
                    );
                    let m = sg[a] as f64;
                    for r in 0..n_rows {
                        let (c, s) = (off[3 * r + a] as f64, sc[3 * r + a] as f64);
                        for edge in [(c - 0.5 * s) * m, (c + 0.5 * s) * m] {
                            let nearest = edge.round();
                            ensure!(
                                (edge - nearest).abs() <= 1e-5 && (0.0..=m).contains(&nearest),
                                "subgrid does not align with offset and scale"
                            );
                        }
                    }
                }
            }
            (None, n_rows)
        }
        _ => {
            return Err(invalid(format!(
                "layout must be \"regular\", \"masked\" or \"subblocked\", got {layout:?}"
            )));
        }
    };
    validate_table_fields(d, n_rows, &[])?;
    Ok((grid, rotation, layout, masked_index, n_rows))
}

/// Extracts `(Grid, mask, crs, length_unit, proto_dict, masked_index)` from a `tg.Grid`, `grid`, or `block_model`.
pub fn resolve_grid_target<'py>(
    obj: &Bound<'py, PyAny>,
) -> PyResult<(
    Grid,
    Option<Vec<bool>>,
    Option<String>,
    Option<String>,
    Option<Bound<'py, PyDict>>,
    Option<Vec<u64>>,
)> {
    if let Ok(g) = obj.cast::<PyGrid>() {
        return Ok((g.get().0.clone(), None, None, None, None, None));
    }
    ensure!(
        is_protocol(obj)?,
        "grid must be a tg.Grid or a \"grid\" or \"block_model\" protocol object"
    );
    let d = protocol_dict(obj)?;
    let (kind, crs, length_unit) = validate_common(&d, &["grid", "block_model"])?;
    let (grid, rotation, layout, index, _) = validate_grid_or_block_model(&d, &kind)?;
    ensure!(
        rotation.iter().all(|&r| r == 0.0),
        "rotation {rotation:?} is not (0, 0, 0); transiograms Grid is axis-aligned"
    );
    ensure!(
        layout != "subblocked",
        "layout \"subblocked\" cannot be used as a regular simulation grid target"
    );
    let mask = index.as_ref().map(|idx| {
        let mut m = vec![false; grid.n_cells()];
        for &i in idx {
            m[i as usize] = true;
        }
        m
    });
    Ok((grid, mask, crs, length_unit, Some(d), index))
}

/// Combines an optional protocol mask with an explicit user `mask=` argument.
pub fn merge_masks(
    proto_mask: Option<Vec<bool>>,
    user_mask: Option<&Bound<PyAny>>,
    n_cells: usize,
) -> PyResult<Option<Vec<bool>>> {
    let user = crate::args::mask(user_mask, n_cells)?;
    Ok(match (proto_mask, user) {
        (None, None) => None,
        (Some(m), None) | (None, Some(m)) => Some(m),
        (Some(a), Some(b)) => Some(a.into_iter().zip(b).map(|(x, y)| x && y).collect()),
    })
}

/// Expands masked cell values into a full-grid vector, filling inactive cells with `MISSING`.
pub(crate) fn expand_masked(vals: Vec<Code>, idx: Option<&[u64]>, n_cells: usize) -> Vec<Code> {
    match idx {
        Some(indices) if vals.len() == indices.len() => {
            let mut full = vec![MISSING; n_cells];
            for (&cell, &v) in indices.iter().zip(&vals) {
                full[cell as usize] = v;
            }
            full
        }
        _ => vals,
    }
}

// --- Drillhole, interval, and composite validation ---

/// Validates a `holes` sequence: `H >= 0` distinct, non-empty strings.
pub fn validate_holes(obj: &Bound<PyAny>, key: &str) -> PyResult<Vec<String>> {
    unique_string_seq(obj, key, true)
}

fn validate_hole_from_to(
    d: &Bound<PyDict>,
    holes: &[String],
) -> PyResult<(Vec<i32>, Vec<f64>, Vec<f64>)> {
    req_all(d, &["hole_index", "from_depth", "to_depth"], "")?;
    let hi = check_hole_index(&req(d, "hole_index")?, "hole_index", holes.len())?;
    let fd = req_f64_1d(d, "from_depth", "from_depth", hi.len(), false)?;
    let td = req_f64_1d(d, "to_depth", "to_depth", hi.len(), false)?;
    for r in 0..hi.len() {
        ensure!(
            fd[r].is_finite() && fd[r] >= 0.0,
            "from_depth[{r}] = {} must be finite and >= 0",
            fd[r]
        );
        ensure!(
            td[r].is_finite() && td[r] > fd[r],
            "to_depth[{r}] = {} must be finite and > from_depth[{r}] = {}",
            td[r],
            fd[r]
        );
        if r > 0 {
            ensure!(
                hi[r] >= hi[r - 1],
                "hole_index must be sorted non-decreasing"
            );
            ensure!(
                hi[r] != hi[r - 1] || fd[r] >= td[r - 1] - 1e-9,
                "from_depth[{r}] = {} overlaps previous to_depth = {} in hole {:?}",
                fd[r],
                td[r - 1],
                holes[hi[r] as usize]
            );
        }
    }
    Ok((hi, fd, td))
}

/// Validates an `intervals` protocol dict (top-level or nested inside `drillholes`).
pub fn validate_interval_dict(
    d: &Bound<PyDict>,
    parent_holes: Option<&[String]>,
) -> PyResult<(Vec<String>, Vec<i32>, Vec<f64>, Vec<f64>)> {
    let holes = match parent_holes {
        Some(h) => h.to_vec(),
        None => validate_holes(&req(d, "holes")?, "holes")?,
    };
    let (hi, fd, td) = validate_hole_from_to(d, &holes)?;
    validate_table_fields(d, hi.len(), &[])?;
    Ok((holes, hi, fd, td))
}

/// Validates a `composites` protocol dict.
pub fn validate_composites_dict(
    d: &Bound<PyDict>,
) -> PyResult<(Vec<String>, Vec<[f64; 3]>, Vec<i32>, Vec<f64>, Vec<f64>)> {
    req_all(
        d,
        &[
            "holes",
            "coords",
            "hole_index",
            "from_depth",
            "to_depth",
            "length",
            "domain",
        ],
        "",
    )?;
    let holes = validate_holes(&req(d, "holes")?, "holes")?;
    let (hi, fd, td) = validate_hole_from_to(d, &holes)?;
    let n_rows = hi.len();
    let xyz = check_coords_array(&req(d, "coords")?, "coords", Some(n_rows))?;
    let lengths_arr = req_f64_1d_array(d, "length", "length", n_rows, false)?;
    let lengths = lengths_arr.as_slice()?;
    for r in 0..n_rows {
        ensure!(
            lengths[r].is_finite() && lengths[r] > 0.0 && lengths[r] <= td[r] - fd[r] + 1e-9,
            "length[{r}] = {} must lie in (0, to_depth - from_depth]",
            lengths[r]
        );
    }
    let dom_obj = req(d, "domain")?;
    let mut extra = Vec::new();
    if !dom_obj.is_none() {
        array_1d::<i32>(&dom_obj, "domain", "int32", Some(n_rows))?;
        extra.push(("domain", dom_obj));
    }
    validate_table_fields(d, n_rows, &extra)?;

    let columns = req_dict(d, "columns")?;
    let categories = req_dict(d, "categories")?;
    for (ck, cv) in columns.iter() {
        let cname = ck.cast::<PyString>()?.to_str()?;
        let dt: String = cv.getattr("dtype")?.getattr("name")?.extract()?;
        if dt == "float64" && !cname.ends_with("_length") && !categories.contains(&ck)? {
            let gl_name = format!("{cname}_length");
            ensure!(
                columns.contains(&gl_name)?,
                "composites grade column {cname:?} requires {gl_name:?} in columns"
            );
        }
        if let Some(base) = cname.strip_suffix("_length") {
            let g_obj = columns.get_item(base)?.ok_or_else(|| {
                invalid(format!(
                    "columns[{cname:?}] has no matching grade column {base:?}"
                ))
            })?;
            let gl_arr =
                array_1d::<f64>(&cv, &format!("columns[{cname:?}]"), "float64", Some(n_rows))?;
            let g_arr: PyReadonlyArray1<f64> = g_obj.extract()?;
            let (g_s, gl_s) = (g_arr.as_slice()?, gl_arr.as_slice()?);
            for r in 0..n_rows {
                if g_s[r].is_nan() {
                    ensure!(
                        gl_s[r].is_nan() || gl_s[r] == 0.0,
                        "columns[{cname:?}][{r}] must be NaN or 0 where {base:?} is NaN"
                    );
                } else {
                    ensure!(
                        (0.0..=lengths[r] + 1e-9).contains(&gl_s[r]),
                        "columns[{cname:?}][{r}] = {} must lie in [0, length]",
                        gl_s[r]
                    );
                }
            }
        }
    }
    Ok((holes, xyz, hi, fd, td))
}

/// Validates a `drillholes` protocol dict.
pub fn validate_drillholes_dict(d: &Bound<PyDict>) -> PyResult<Vec<String>> {
    req_all(
        d,
        &[
            "holes",
            "coords",
            "survey",
            "intervals",
            "tables",
            "path_coords",
            "path_depths",
            "path_offsets",
            "method",
        ],
        "",
    )?;
    let holes = validate_holes(&req(d, "holes")?, "holes")?;
    let h_count = holes.len();
    validate_coords_array(&req(d, "coords")?, "coords", Some(h_count))?;
    validate_table_fields(d, h_count, &[])?;

    if let Some(s_dict) = opt_dict(d, "survey")? {
        req_all(
            &s_dict,
            &["hole_index", "depth", "azimuth", "dip"],
            "survey",
        )?;
        let shi_arr = validate_hole_index_array(
            &req(&s_dict, "hole_index")?,
            "survey[\"hole_index\"]",
            h_count,
        )?;
        let shi = shi_arr.as_slice()?;
        let depth_arr = req_f64_1d_array(&s_dict, "depth", "survey[\"depth\"]", shi.len(), true)?;
        let azimuth_arr =
            req_f64_1d_array(&s_dict, "azimuth", "survey[\"azimuth\"]", shi.len(), true)?;
        let dip_arr = req_f64_1d_array(&s_dict, "dip", "survey[\"dip\"]", shi.len(), true)?;
        let (depth, azimuth, dip) = (
            depth_arr.as_slice()?,
            azimuth_arr.as_slice()?,
            dip_arr.as_slice()?,
        );
        for i in 0..shi.len() {
            ensure!(
                depth[i] >= 0.0,
                "survey[\"depth\"][{i}] = {} must be >= 0",
                depth[i]
            );
            ensure!(
                (0.0..360.0).contains(&azimuth[i]),
                "survey[\"azimuth\"][{i}] = {} must lie in [0, 360)",
                azimuth[i]
            );
            ensure!(
                (-90.0..=90.0).contains(&dip[i]),
                "survey[\"dip\"][{i}] = {} must lie in [-90, 90]",
                dip[i]
            );
            if i > 0 {
                ensure!(
                    shi[i] >= shi[i - 1],
                    "survey[\"hole_index\"] must be sorted non-decreasing"
                );
                ensure!(
                    shi[i] != shi[i - 1] || depth[i] > depth[i - 1],
                    "survey[\"depth\"] must be strictly increasing within a hole"
                );
            }
        }
    }

    if let Some(iv_dict) = opt_dict(d, "intervals")? {
        validate_interval_dict(&iv_dict, Some(&holes))?;
    }
    for (tk, tv) in req_dict(d, "tables")?.iter() {
        ensure!(
            !req_str(&tk, "tables key")?.is_empty(),
            "tables key must not be empty"
        );
        let t_dict = tv
            .cast::<PyDict>()
            .map_err(|_| invalid("tables entry must be a dict"))?;
        validate_interval_dict(t_dict, Some(&holes))?;
    }

    let po_arr = array_1d::<u32>(
        &req(d, "path_offsets")?,
        "path_offsets",
        "uint32",
        Some(h_count + 1),
    )?;
    let po = po_arr.as_slice()?;
    ensure!(po[0] == 0, "path_offsets[0] must be 0");
    for h in 0..h_count {
        ensure!(
            po[h + 1] >= po[h] + 2,
            "path_offsets must give at least 2 vertices for hole {h}"
        );
    }
    let w_count = po[h_count] as usize;
    validate_coords_array(&req(d, "path_coords")?, "path_coords", Some(w_count))?;
    let pd_arr = req_f64_1d_array(d, "path_depths", "path_depths", w_count, true)?;
    let pd = pd_arr.as_slice()?;
    for h in 0..h_count {
        let (start, end) = (po[h] as usize, po[h + 1] as usize);
        ensure!(
            pd[start] == 0.0,
            "path_depths must start at 0 at the collar of hole {h}, got {}",
            pd[start]
        );
        ensure!(
            pd[start..end].windows(2).all(|w| w[1] > w[0]),
            "path_depths must be strictly increasing within hole {h}"
        );
    }
    let m = req_str(&req(d, "method")?, "method")?;
    ensure!(
        matches!(
            m.as_str(),
            "minimum_curvature" | "tangential" | "balanced_tangential"
        ),
        "method must be \"minimum_curvature\", \"tangential\" or \"balanced_tangential\", got {m:?}"
    );
    Ok(holes)
}

// --- Consumer resolution helpers ---

fn select_drillhole_interval_dict<'py>(
    d: &Bound<'py, PyDict>,
    col_name: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let iv_opt = req(d, "intervals")?.cast_into::<PyDict>().ok();
    let has_primary = iv_opt.is_some();
    let mut candidates: Vec<Bound<'py, PyDict>> = iv_opt.into_iter().collect();
    for (_, tv) in req_dict(d, "tables")?.iter() {
        candidates.push(tv.cast_into::<PyDict>()?);
    }
    if let Some(name) = col_name {
        for cand in &candidates {
            if req_dict(cand, "columns")?.contains(name)? {
                return Ok(cand.clone());
            }
        }
        ensure!(
            !candidates.is_empty(),
            "drillholes has no intervals or tables"
        );
        return Err(invalid(format!(
            "codes names column {name:?}, which data does not have"
        )));
    }
    ensure!(!candidates.is_empty(), "drillholes has no intervals");
    for cand in &candidates {
        if !req_dict(cand, "categories")?.is_empty() {
            return Ok(cand.clone());
        }
    }
    ensure!(
        has_primary || candidates.len() == 1,
        "drillholes has no intervals"
    );
    Ok(candidates.into_iter().next().unwrap())
}

/// Picks a categorical or code column from an interval/composite/point_set/grid dict.
pub fn resolve_code_column<'py>(
    iv_dict: &Bound<'py, PyDict>,
    code_arg: Option<&Bound<'py, PyAny>>,
    user_categories: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Vec<Code>, usize, Option<Categories>)> {
    let cols = req_dict(iv_dict, "columns")?;
    let cats = req_dict(iv_dict, "categories")?;
    let domain_opt = iv_dict.get_item("domain")?.filter(|o| !o.is_none());
    let lookup = |name: &str| -> PyResult<Option<Bound<'py, PyAny>>> {
        Ok(match cols.get_item(name)? {
            Some(arr) => Some(arr),
            None if name == "domain" => domain_opt.clone(),
            None => None,
        })
    };

    let (col_arr, chosen_name): (Bound<'py, PyAny>, Option<String>) =
        match code_arg.filter(|a| !a.is_none()) {
            Some(arg) => match arg.cast::<PyString>() {
                Ok(s) => {
                    let name = s.to_str()?;
                    let arr = lookup(name)?.ok_or_else(|| {
                        invalid(format!(
                            "codes names column {name:?}, which data does not have"
                        ))
                    })?;
                    (arr, Some(name.to_string()))
                }
                Err(_) => (arg.clone(), None),
            },
            None => {
                if cats.len() == 1 {
                    let (ck, _) = cats.iter().next().unwrap();
                    let name = ck.cast::<PyString>()?.to_str()?.to_string();
                    let arr = lookup(&name)?
                        .ok_or_else(|| invalid(format!("column {name:?} not found")))?;
                    (arr, Some(name))
                } else if cols.len() == 1 {
                    let (ck, cv) = cols.iter().next().unwrap();
                    (cv, Some(ck.cast::<PyString>()?.to_str()?.to_string()))
                } else if let Some(dom) = &domain_opt {
                    (dom.clone(), Some("domain".to_string()))
                } else {
                    let mut int_cols = Vec::new();
                    for (ck, cv) in cols.iter() {
                        let dt: String = cv.getattr("dtype")?.getattr("name")?.extract()?;
                        if dt == "int32" || dt == "int64" {
                            int_cols.push((ck.cast::<PyString>()?.to_str()?.to_string(), cv));
                        }
                    }
                    ensure!(
                        int_cols.len() == 1,
                        "protocol object has multiple columns; pass the code column name"
                    );
                    let (name, cv) = int_cols.pop().unwrap();
                    (cv, Some(name))
                }
            }
        };

    let proto_cat = match &chosen_name {
        Some(name) => cats
            .get_item(name)?
            .map(|e| validate_category_entry(e.cast::<PyDict>()?, &format!("categories[{name:?}]")))
            .transpose()?,
        None => None,
    };

    let dtype_kind: Option<String> = col_arr
        .getattr("dtype")
        .ok()
        .and_then(|d| d.getattr("kind").ok())
        .and_then(|k| k.extract().ok());
    if matches!(dtype_kind.as_deref(), Some("U" | "T")) && chosen_name.is_some() {
        let cat = match user_categories.filter(|o| !o.is_none()) {
            Some(uc) => match uc.cast::<PyCategories>() {
                Ok(c) => c.get().0.clone(),
                Err(_) if is_protocol(uc)? => categories_from_protocol(uc)?,
                Err(_) => PyCategories::from_labels(&col_arr)?.0,
            },
            None => PyCategories::from_labels(&col_arr)?.0,
        };
        let list: Vec<String> = col_arr.call_method0("tolist")?.extract()?;
        let encoded = cat
            .encode(list.iter().map(|s| Some(s.as_str())))
            .map_err(to_rust)?;
        let k = categories_k(user_categories, &encoded)?;
        return Ok((encoded, k, Some(cat)));
    }

    let c = codes(&col_arr, "codes")?;
    let k = if user_categories.is_some_and(|o| !o.is_none()) {
        categories_k(user_categories, &c)?
    } else if let Some(cat) = &proto_cat {
        transiograms_core::codes::check_codes(&c, cat.len()).map_err(to_rust)?;
        cat.len()
    } else {
        categories_k(None, &c)?
    };
    Ok((c, k, proto_cat))
}

fn validate_point_set_dict(d: &Bound<PyDict>) -> PyResult<Vec<[f64; 3]>> {
    let xyz = check_coords_array(&req(d, "coords")?, "coords", None)?;
    validate_table_fields(d, xyz.len(), &[])?;
    Ok(xyz)
}

struct IntervalSource<'py> {
    holes_per_row: Vec<String>,
    hole_index: Vec<i32>,
    from: Vec<f64>,
    to: Vec<f64>,
    iv_dict: Bound<'py, PyDict>,
    collar_columns: Option<Bound<'py, PyDict>>,
}

fn extract_interval_source<'py>(
    d: &Bound<'py, PyDict>,
    kind: &str,
    col_arg: Option<&Bound<'py, PyAny>>,
) -> PyResult<IntervalSource<'py>> {
    let col_name = col_arg
        .and_then(|a| a.cast::<PyString>().ok())
        .and_then(|s| s.to_str().ok());
    let (holes, hole_index, from, to, iv_dict, collar_columns) = match kind {
        "intervals" => {
            let (h, hi, fd, td) = validate_interval_dict(d, None)?;
            (h, hi, fd, td, d.clone(), None)
        }
        "composites" => {
            let (h, _, hi, fd, td) = validate_composites_dict(d)?;
            (h, hi, fd, td, d.clone(), None)
        }
        "drillholes" => {
            let h = validate_drillholes_dict(d)?;
            let iv = select_drillhole_interval_dict(d, col_name)?;
            let (_, hi, fd, td) = validate_interval_dict(&iv, Some(&h))?;
            (h, hi, fd, td, iv, Some(req_dict(d, "columns")?))
        }
        _ => unreachable!(),
    };
    let holes_per_row = hole_index
        .iter()
        .map(|&i| holes[i as usize].clone())
        .collect();
    Ok(IntervalSource {
        holes_per_row,
        hole_index,
        from,
        to,
        iv_dict,
        collar_columns,
    })
}

pub struct ProtocolSequence<'py> {
    pub holes_per_row: Vec<String>,
    pub from: Vec<f64>,
    pub to: Vec<f64>,
    pub codes: Vec<Code>,
    pub k: usize,
    pub iv_columns: Bound<'py, PyDict>,
    pub collar_columns: Option<Bound<'py, PyDict>>,
    pub hole_index: Vec<i32>,
}

/// Extracts interval sequence fields from a `drillholes`, `intervals`, or `composites` protocol object.
pub fn sequence_from_protocol<'py>(
    proto_obj: &Bound<'py, PyAny>,
    code_arg: Option<&Bound<'py, PyAny>>,
    user_categories: Option<&Bound<'py, PyAny>>,
) -> PyResult<ProtocolSequence<'py>> {
    let d = protocol_dict(proto_obj)?;
    let (kind, _, _) = validate_common(&d, &["drillholes", "intervals", "composites"])?;
    let src = extract_interval_source(&d, &kind, code_arg)?;
    let (codes, k, _) = resolve_code_column(&src.iv_dict, code_arg, user_categories)?;
    ensure!(
        codes.len() == src.holes_per_row.len(),
        "codes has {} values for {} rows",
        codes.len(),
        src.holes_per_row.len()
    );
    Ok(ProtocolSequence {
        holes_per_row: src.holes_per_row,
        from: src.from,
        to: src.to,
        codes,
        k,
        iv_columns: req_dict(&src.iv_dict, "columns")?,
        collar_columns: src.collar_columns,
        hole_index: src.hole_index,
    })
}

/// Extracts `(columns_dict, default_holes_per_row)` from a protocol object for HMM/HSMM inputs.
pub fn table_columns_from_protocol<'py>(
    proto_obj: &Bound<'py, PyAny>,
    seq_arg: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyDict>, Option<Vec<String>>)> {
    let d = protocol_dict(proto_obj)?;
    let (kind, _, _) = validate_common(
        &d,
        &[
            "drillholes",
            "intervals",
            "composites",
            "point_set",
            "table",
        ],
    )?;
    match kind.as_str() {
        "intervals" | "composites" | "drillholes" => {
            let src = extract_interval_source(&d, &kind, seq_arg)?;
            Ok((req_dict(&src.iv_dict, "columns")?, Some(src.holes_per_row)))
        }
        "point_set" => {
            validate_point_set_dict(&d)?;
            Ok((req_dict(&d, "columns")?, None))
        }
        "table" => {
            let r_obj = req(&d, "rows")?;
            ensure!(
                !r_obj.is_instance_of::<PyBool>(),
                "rows must be a non-negative integer"
            );
            let rows: isize = r_obj
                .extract()
                .map_err(|_| invalid("rows must be a non-negative integer"))?;
            ensure!(rows >= 0, "rows must be >= 0");
            validate_table_fields(&d, rows as usize, &[])?;
            Ok((req_dict(&d, "columns")?, None))
        }
        _ => unreachable!(),
    }
}

pub struct ProtocolPoints {
    pub coords: Vec<[f64; 3]>,
    pub codes: Vec<Code>,
    pub k: usize,
    pub categories: Option<Categories>,
    pub hole_indices: Option<Vec<u32>>,
    pub crs: Option<String>,
    pub length_unit: Option<String>,
}

/// Resolves point data from a `point_set` or `composites` protocol object (passed as `coords` or `data`).
pub fn points_from_protocol<'py>(
    coords_arg: &Bound<'py, PyAny>,
    codes_arg: Option<&Bound<'py, PyAny>>,
    holes_arg: Option<&Bound<'py, PyAny>>,
    user_categories: Option<&Bound<'py, PyAny>>,
    data_arg: Option<&Bound<'py, PyAny>>,
) -> PyResult<ProtocolPoints> {
    let (proto_obj, explicit_coords) = if is_protocol(coords_arg)? {
        if is_opt_protocol(data_arg)?
            && let Some(d_arg) = data_arg
            && !coords_arg.is(d_arg)
        {
            let (_, crs1, lu1) =
                validate_common(&protocol_dict(coords_arg)?, &["point_set", "composites"])?;
            let (_, crs2, lu2) =
                validate_common(&protocol_dict(d_arg)?, &["point_set", "composites"])?;
            combine_crs(crs1.as_deref(), crs2.as_deref())?;
            combine_length_unit(lu1.as_deref(), lu2.as_deref())?;
        }
        (coords_arg, None)
    } else if let Some(d_arg) = data_arg
        && is_opt_protocol(Some(d_arg))?
    {
        let is_default = coords_arg.is_none()
            || coords_arg
                .cast::<PyString>()
                .is_ok_and(|s| s.to_str().ok() == Some("coords"));
        (d_arg, (!is_default).then_some(coords_arg))
    } else {
        return Err(invalid(
            "expected a point_set or composites protocol object",
        ));
    };

    let d = protocol_dict(proto_obj)?;
    let (kind, crs, length_unit) = validate_common(&d, &["point_set", "composites"])?;
    let (mut xyz, default_hole_idx) = match kind.as_str() {
        "point_set" => (validate_point_set_dict(&d)?, None),
        "composites" => {
            let (_, xyz, hi, _, _) = validate_composites_dict(&d)?;
            (xyz, Some(hi.into_iter().map(|i| i as u32).collect()))
        }
        _ => unreachable!(),
    };
    if let Some(exp) = explicit_coords {
        xyz = coords(exp, "coords")?;
    }
    let (codes, k, categories) = resolve_code_column(&d, codes_arg, user_categories)?;
    ensure!(
        xyz.len() == codes.len(),
        "{} coordinates but {} codes",
        xyz.len(),
        codes.len()
    );
    let cols = req_dict(&d, "columns")?;
    let hole_indices = match holes_arg.filter(|o| !o.is_none()) {
        Some(h) => {
            let h_col = column(Some(cols.as_any()), h, "holes")?;
            let ids = crate::args::hole_ids(Some(&h_col), codes.len())?;
            Some(crate::args::hole_indices(&ids))
        }
        None => default_hole_idx,
    };
    Ok(ProtocolPoints {
        coords: xyz,
        codes,
        k,
        categories,
        hole_indices,
        crs,
        length_unit,
    })
}

// --- Producer helpers ---

/// Builds a protocol v1 dict with the 7 common keys populated.
pub(crate) fn common_dict<'py>(
    py: Python<'py>,
    kind: &str,
    columns: Option<Bound<'py, PyDict>>,
    categories: Option<Bound<'py, PyDict>>,
    crs: Option<&str>,
    length_unit: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("protocol", 1)?;
    d.set_item("kind", kind)?;
    d.set_item("columns", columns.unwrap_or_else(|| PyDict::new(py)))?;
    d.set_item("units", PyDict::new(py))?;
    d.set_item("categories", categories.unwrap_or_else(|| PyDict::new(py)))?;
    d.set_item("crs", crs)?;
    d.set_item("length_unit", length_unit)?;
    Ok(d)
}

/// Builds a protocol v1 `kind="grid"` dict for an axis-aligned `Grid`.
pub(crate) fn grid_dict<'py>(
    py: Python<'py>,
    grid: &Grid,
    columns: Option<Bound<'py, PyDict>>,
    categories: Option<Bound<'py, PyDict>>,
    crs: Option<&str>,
    length_unit: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = common_dict(py, "grid", columns, categories, crs, length_unit)?;
    let (o, s, c) = (grid.origin, grid.size, grid.count);
    d.set_item("origin", (o[0], o[1], o[2]))?;
    d.set_item("size", (s[0], s[1], s[2]))?;
    d.set_item("count", (c[0], c[1], c[2]))?;
    d.set_item("rotation", (0.0, 0.0, 0.0))?;
    Ok(d)
}

/// Builds a read-only 1-D `int32` NumPy array from internal `Code` values (`MISSING -> -1`).
pub fn readonly_i32<'py>(py: Python<'py>, codes: &[Code]) -> PyResult<Bound<'py, PyArray1<i32>>> {
    let arr = PyArray1::from_vec(
        py,
        codes
            .iter()
            .map(|&c| if c == MISSING { -1 } else { c as i32 })
            .collect(),
    );
    arr.as_any().getattr("flags")?.setattr("writeable", false)?;
    Ok(arr)
}
