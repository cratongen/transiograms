use transiograms_core::matrix::normalise_rows;
use transiograms_core::{Error, Mat, Result, Stream, invalid};

use crate::em::ensure_pd;
use crate::emission::{
    Categorical, CovarianceType, Emission, EmissionScratch, Family, Gaussian, GaussianMixture,
    Poisson, PreparedEmissions,
};
use crate::model::{Hmm, Priors};
use crate::sequence::{Clamp, Sequence, check_sequence, pooled_moments_of};

impl Hmm {
    /// k-means (continuous) or Dirichlet / supervised (categorical) start.
    pub fn initialize(
        k: usize,
        family: &Family,
        data: &[Sequence],
        clamps: Option<&[Clamp]>,
        priors: &Priors,
        stream: &mut Stream,
    ) -> Result<Self> {
        Self::initialize_of(k, family, data, clamps, priors, stream)
    }

    #[doc(hidden)]
    pub fn initialize_of<S: AsRef<Sequence>, C: AsRef<Clamp>>(
        k: usize,
        family: &Family,
        data: &[S],
        clamps: Option<&[C]>,
        priors: &Priors,
        stream: &mut Stream,
    ) -> Result<Self> {
        priors.validate()?;
        check_data(k, family, data, clamps)?;
        let (_, v) = pooled_moments_of(data);
        let emissions = initial_emissions(k, family, data, clamps, priors.covariance, &v, stream)?;
        let (start, transition) = label_counts(&emissions, data, clamps, k);
        Hmm::new(start, transition, emissions)
    }
}

pub(crate) fn check_data<S: AsRef<Sequence>, C: AsRef<Clamp>>(
    k: usize,
    family: &Family,
    data: &[S],
    clamps: Option<&[C]>,
) -> Result<()> {
    if k == 0 {
        return invalid("give at least one state");
    }
    if data.is_empty() {
        return invalid("give at least one sequence");
    }
    if let Some(c) = clamps
        && c.len() != data.len()
    {
        return invalid(format!(
            "give one clamp per sequence: {} clamps for {} sequences",
            c.len(),
            data.len()
        ));
    }
    let (d, symbols) = match *family {
        Family::Categorical { n_symbols } => {
            if n_symbols == 0 {
                return invalid("a categorical family needs at least one symbol");
            }
            (1, Some(n_symbols))
        }
        Family::Mixture { n_mix: 0, .. } => {
            return invalid("a mixture needs at least one component");
        }
        _ => (data[0].as_ref().d, None),
    };
    if d == 0 {
        return invalid("sequences need at least one channel");
    }
    for (n, seq) in data.iter().enumerate() {
        check_sequence(
            seq.as_ref(),
            clamps.map(|c| c[n].as_ref()),
            n,
            d,
            k,
            symbols,
        )?;
    }
    Ok(())
}

#[inline]
fn clamp_label<C: AsRef<Clamp>>(clamps: Option<&[C]>, n: usize, t: usize) -> Option<usize> {
    clamps.and_then(|c| c[n].as_ref().label(t))
}

/// Start and transition from per-step labels plus 1: the clamp's single allowed state, else
/// the argmax of the emission log density over allowed states (lowest index on ties).
pub(crate) fn label_counts<S: AsRef<Sequence>, C: AsRef<Clamp>>(
    emissions: &[Emission],
    data: &[S],
    clamps: Option<&[C]>,
    k: usize,
) -> (Vec<f64>, Mat) {
    let prepared = PreparedEmissions::new(emissions);
    let mut scratch = EmissionScratch::default();
    let mut start = vec![1.0; k];
    let mut trans = Mat::from_element(k, k, 1.0);
    for (n, seq) in data.iter().enumerate() {
        let seq = seq.as_ref();
        let clamp = clamps.map(|c| c[n].as_ref());
        let mut prev: Option<usize> = None;
        for t in 0..seq.t {
            let row = seq.row(t);
            let clamp_row = clamp.map(|c| c.row(t));
            let label = prepared.argmax_row(row, clamp_row, &mut scratch);
            if let Some(j) = label {
                if t == 0 {
                    start[j] += 1.0;
                }
                if let Some(i) = prev {
                    trans[(i, j)] += 1.0;
                }
            }
            prev = label;
        }
    }
    let s: f64 = start.iter().sum();
    start.iter_mut().for_each(|p| *p /= s);
    normalise_rows(&mut trans);
    (start, trans)
}

/// Flattens kept observation rows into a contiguous row-major `Vec<f64>` (`nrows * d`).
fn collect_rows<S: AsRef<Sequence>, C: AsRef<Clamp>>(
    data: &[S],
    clamps: Option<&[C]>,
    impute: Option<&[f64]>,
    d: usize,
) -> (Vec<f64>, usize, Vec<Option<usize>>) {
    let total_t: usize = data.iter().map(|s| s.as_ref().t).sum();
    let mut rows = Vec::with_capacity(total_t * d);
    let mut fixed = Vec::with_capacity(total_t);
    let mut nrows = 0usize;
    for (n, seq) in data.iter().enumerate() {
        let seq = seq.as_ref();
        for t in 0..seq.t {
            let r = seq.row(t);
            match impute {
                None => {
                    if r.iter().all(|x| !x.is_nan()) {
                        rows.extend_from_slice(r);
                        fixed.push(clamp_label(clamps, n, t));
                        nrows += 1;
                    }
                }
                Some(m) => {
                    if r.iter().any(|x| !x.is_nan()) {
                        for (c, &x) in r.iter().enumerate() {
                            rows.push(if x.is_nan() { m[c] } else { x });
                        }
                        fixed.push(clamp_label(clamps, n, t));
                        nrows += 1;
                    }
                }
            }
        }
    }
    (rows, nrows, fixed)
}

pub(crate) fn initial_emissions<S: AsRef<Sequence>, C: AsRef<Clamp>>(
    k: usize,
    family: &Family,
    data: &[S],
    clamps: Option<&[C]>,
    eps: f64,
    v: &[f64],
    stream: &mut Stream,
) -> Result<Vec<Emission>> {
    if let Family::Categorical { n_symbols } = *family {
        let mut counts = vec![vec![0.0; n_symbols]; k];
        let mut labelled = vec![false; k];
        for (n, seq) in data.iter().enumerate() {
            let seq = seq.as_ref();
            for t in 0..seq.t {
                if let Some(j) = clamp_label(clamps, n, t)
                    && !seq.x[t].is_nan()
                {
                    counts[j][seq.x[t] as usize] += 1.0;
                    labelled[j] = true;
                }
            }
        }
        return Ok((0..k)
            .map(|j| {
                let w: Vec<f64> = if labelled[j] {
                    counts[j].iter().map(|c| c + 1.0).collect()
                } else {
                    (0..n_symbols).map(|_| stream.gamma(1.0)).collect()
                };
                let s: f64 = w.iter().sum();
                Emission::Categorical(Categorical {
                    probabilities: w.iter().map(|x| x / s).collect(),
                    pseudocount: 0.0,
                    frozen: false,
                })
            })
            .collect());
    }

    let d = data[0].as_ref().d;
    let (mut rows, mut nrows, mut fixed) = collect_rows(data, clamps, None, d);
    if nrows < k {
        let (mean, _) = pooled_moments_of(data);
        (rows, nrows, fixed) = collect_rows(data, clamps, Some(&mean), d);
    }
    if nrows < k {
        return invalid(format!(
            "{k} states need at least {k} observed steps, found {nrows}"
        ));
    }
    let all: Vec<usize> = (0..nrows).collect();
    let (mu, sd) = {
        let mean = col_mean_rm(&rows, d, &all);
        let mut var = vec![0.0; d];
        for i in 0..nrows {
            let r = &rows[i * d..(i + 1) * d];
            for c in 0..d {
                let diff = r[c] - mean[c];
                var[c] += diff * diff;
            }
        }
        let sd: Vec<f64> = var
            .into_iter()
            .map(|v_sum| {
                let s = (v_sum / nrows as f64).sqrt();
                if s > 0.0 { s } else { 1.0 }
            })
            .collect();
        (mean, sd)
    };
    let mut points_rm = vec![0.0; nrows * d];
    for i in 0..nrows {
        let src = &rows[i * d..(i + 1) * d];
        let dst = &mut points_rm[i * d..(i + 1) * d];
        for c in 0..d {
            dst[c] = (src[c] - mu[c]) / sd[c];
        }
    }
    let assign = kmeans_fixed_rm(&points_rm, nrows, d, k, &fixed, stream);
    let pooled = scatter_cov_rm(&rows, d, &all, eps, v);
    let mut out = Vec::with_capacity(k);
    for j in 0..k {
        let members: Vec<usize> = (0..nrows).filter(|&i| assign[i] == j).collect();
        out.push(match *family {
            Family::Gaussian { covariance_type } => Emission::Gaussian(gaussian_from_rm(
                &rows,
                nrows,
                d,
                &members,
                covariance_type,
                eps,
                v,
                &pooled,
            )?),
            Family::Poisson => Emission::Poisson(Poisson {
                rate: col_mean_rm(&rows, d, if members.is_empty() { &all } else { &members }),
                frozen: false,
            }),
            Family::Mixture {
                n_mix,
                covariance_type,
            } => {
                let idx = if members.len() >= n_mix {
                    &members
                } else {
                    &all
                };
                if idx.len() < n_mix {
                    return invalid(format!(
                        "{n_mix} mixture components need at least {n_mix} observed steps"
                    ));
                }
                let mut sub_points = Vec::with_capacity(idx.len() * d);
                for &i in idx {
                    sub_points.extend_from_slice(&points_rm[i * d..(i + 1) * d]);
                }
                let no_fixed = vec![None; idx.len()];
                let sub = kmeans_fixed_rm(&sub_points, idx.len(), d, n_mix, &no_fixed, stream);
                let mut weights = Vec::with_capacity(n_mix);
                let mut components = Vec::with_capacity(n_mix);
                for m in 0..n_mix {
                    let mem: Vec<usize> = (0..idx.len())
                        .filter(|&i| sub[i] == m)
                        .map(|i| idx[i])
                        .collect();
                    weights.push(mem.len() as f64 / idx.len() as f64);
                    components.push(gaussian_from_rm(
                        &rows,
                        nrows,
                        d,
                        &mem,
                        covariance_type,
                        eps,
                        v,
                        &pooled,
                    )?);
                }
                Emission::Mixture(GaussianMixture {
                    weights,
                    components,
                    frozen: false,
                })
            }
            Family::Categorical { .. } => unreachable!("handled above"),
        });
    }
    Ok(out)
}

fn col_mean_rm(rows: &[f64], d: usize, idx: &[usize]) -> Vec<f64> {
    let mut sum = vec![0.0; d];
    for &i in idx {
        let r = &rows[i * d..(i + 1) * d];
        for c in 0..d {
            sum[c] += r[c];
        }
    }
    let n = idx.len().max(1) as f64;
    for s in &mut sum {
        *s /= n;
    }
    sum
}

/// `(C + Psi) / (n + 1)` with the prior, `C / n` without.
fn scatter_cov_rm(rows: &[f64], d: usize, idx: &[usize], eps: f64, v: &[f64]) -> Mat {
    let mean = col_mean_rm(rows, d, idx);
    let mut c = Mat::zeros(d, d);
    for &i in idx {
        let r = &rows[i * d..(i + 1) * d];
        for a in 0..d {
            let da = r[a] - mean[a];
            for b in a..d {
                c[(a, b)] += da * (r[b] - mean[b]);
            }
        }
    }
    for a in 0..d {
        for b in 0..a {
            c[(a, b)] = c[(b, a)];
        }
    }
    let n = idx.len() as f64;
    if eps > 0.0 {
        for a in 0..d {
            c[(a, a)] += eps * v[a];
        }
        c / (n + 1.0)
    } else {
        c / n.max(1.0)
    }
}

pub(crate) fn shape_cov(s: Mat, ct: CovarianceType) -> Mat {
    let d = s.nrows();
    match ct {
        CovarianceType::Full => (&s + s.transpose()) * 0.5,
        CovarianceType::Diag => Mat::from_diagonal(&s.diagonal()),
        CovarianceType::Spherical => Mat::identity(d, d) * (s.trace() / d as f64),
    }
}

#[allow(clippy::too_many_arguments)]
fn gaussian_from_rm(
    rows: &[f64],
    nrows: usize,
    d: usize,
    members: &[usize],
    ct: CovarianceType,
    eps: f64,
    v: &[f64],
    pooled: &Mat,
) -> Result<Gaussian> {
    let all: Vec<usize>;
    let members = if members.is_empty() {
        all = (0..nrows).collect();
        &all
    } else {
        members
    };
    let cov = if members.len() < d + 1 {
        pooled.clone()
    } else {
        scatter_cov_rm(rows, d, members, eps, v)
    };
    let mut cov = shape_cov(cov, ct);
    ensure_pd(
        &mut cov,
        Error::InvalidInput,
        "cannot initialise a covariance: the data have no spread",
    )?;
    Ok(Gaussian {
        mean: col_mean_rm(rows, d, members),
        covariance: cov,
        covariance_type: ct,
        frozen: false,
    })
}

pub fn kmeans(points: &Mat, k: usize, stream: &mut Stream) -> Vec<usize> {
    let (n, d) = points.shape();
    let mut pts_rm = vec![0.0; n * d];
    let col_data = points.as_slice();
    for a in 0..d {
        let col = &col_data[a * n..(a + 1) * n];
        for i in 0..n {
            pts_rm[i * d + a] = col[i];
        }
    }
    kmeans_fixed_rm(&pts_rm, n, d, k, &vec![None; n], stream)
}

#[inline]
fn dist2_rm(p: &[f64], c: &[f64]) -> f64 {
    let mut s = 0.0;
    for a in 0..p.len() {
        let diff = p[a] - c[a];
        s += diff * diff;
    }
    s
}

/// Lloyd's k-means with `O(K * N * d)` incremental k-means++ seeding on row-major `pts` (`n * d`);
/// rows with a fixed label keep it and seed its centre. Bit-identical to scanning all chosen
/// centers per step.
fn kmeans_fixed_rm(
    pts: &[f64],
    n: usize,
    d: usize,
    k: usize,
    fixed: &[Option<usize>],
    stream: &mut Stream,
) -> Vec<usize> {
    assert!(k >= 1 && n >= k, "kmeans needs 1 <= k <= number of points");
    let mut centers = vec![0.0; k * d];
    let mut has_center = vec![false; k];
    let mut min_d2 = vec![f64::INFINITY; n];
    let mut n_chosen = 0usize;

    // Seed centres from fixed labels in ascending index order.
    let mut counts = vec![0usize; k];
    for i in 0..n {
        if let Some(j) = fixed[i] {
            counts[j] += 1;
            let p = &pts[i * d..(i + 1) * d];
            let c = &mut centers[j * d..(j + 1) * d];
            for a in 0..d {
                c[a] += p[a];
            }
        }
    }
    for j in 0..k {
        if counts[j] > 0 {
            let inv = counts[j] as f64;
            let c = &mut centers[j * d..(j + 1) * d];
            for a in 0..d {
                c[a] /= inv;
            }
            has_center[j] = true;
            n_chosen += 1;
            let c_ref = &centers[j * d..(j + 1) * d];
            for i in 0..n {
                let d2 = dist2_rm(&pts[i * d..(i + 1) * d], c_ref);
                if d2 < min_d2[i] {
                    min_d2[i] = d2;
                }
            }
        }
    }

    // Incremental k-means++ seeding for remaining unseeded centres.
    for j in 0..k {
        if has_center[j] {
            continue;
        }
        let pick = if n_chosen == 0 {
            stream.below(n as u64) as usize
        } else if min_d2.iter().sum::<f64>() > 0.0 {
            stream.categorical(&min_d2)
        } else {
            stream.below(n as u64) as usize
        };
        centers[j * d..(j + 1) * d].copy_from_slice(&pts[pick * d..(pick + 1) * d]);
        has_center[j] = true;
        n_chosen += 1;
        if n_chosen < k {
            let c_ref = &centers[j * d..(j + 1) * d];
            for i in 0..n {
                let d2 = dist2_rm(&pts[i * d..(i + 1) * d], c_ref);
                if d2 < min_d2[i] {
                    min_d2[i] = d2;
                }
            }
        }
    }

    let mut assign = vec![usize::MAX; n];
    let mut new_assign = vec![0usize; n];
    let mut sums = vec![0.0; k * d];

    for _ in 0..300 {
        let mut changed = false;
        for i in 0..n {
            let lbl = match fixed[i] {
                Some(f) => f,
                None => {
                    let p = &pts[i * d..(i + 1) * d];
                    let mut best_j = 0usize;
                    let mut best_d2 = dist2_rm(p, &centers[0..d]);
                    for j in 1..k {
                        let d2 = dist2_rm(p, &centers[j * d..(j + 1) * d]);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_j = j;
                        }
                    }
                    best_j
                }
            };
            new_assign[i] = lbl;
            if lbl != assign[i] {
                changed = true;
            }
        }
        if !changed {
            break;
        }
        std::mem::swap(&mut assign, &mut new_assign);

        // Single-pass 0..n centroid accumulation (bit-identical ascending summation order).
        counts.fill(0);
        sums.fill(0.0);
        for i in 0..n {
            let j = assign[i];
            counts[j] += 1;
            let p = &pts[i * d..(i + 1) * d];
            let s = &mut sums[j * d..(j + 1) * d];
            for a in 0..d {
                s[a] += p[a];
            }
        }
        for j in 0..k {
            if counts[j] > 0 {
                let cnt = counts[j] as f64;
                let s = &sums[j * d..(j + 1) * d];
                let c = &mut centers[j * d..(j + 1) * d];
                for a in 0..d {
                    c[a] = s[a] / cnt;
                }
                continue;
            }
            let mut far: Option<(usize, f64)> = None;
            for i in 0..n {
                if fixed[i].is_some() {
                    continue;
                }
                let cj = assign[i];
                let v = dist2_rm(&pts[i * d..(i + 1) * d], &centers[cj * d..(cj + 1) * d]);
                if far.is_none_or(|(_, b)| v > b) {
                    far = Some((i, v));
                }
            }
            if let Some((i, _)) = far {
                assign[i] = j;
                centers[j * d..(j + 1) * d].copy_from_slice(&pts[i * d..(i + 1) * d]);
            }
        }
    }
    assign
}
