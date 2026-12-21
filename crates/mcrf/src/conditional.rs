use transiograms_core::numerics::softmax_in_place;
use transiograms_core::{Code, Mat};
use transiograms_transiogram::TransitionModel;

/// Threshold above the IEEE-754 normal minimum (`~2.2e-308`) with wide safety margin so that
/// `1.0 / sum` is always finite and normal and all non-negligible terms retain full 53-bit
/// mantissa precision. Below this threshold we fall back to exact log-space Eq. 14.
const LINEAR_SUM_MIN: f64 = 1e-280;

/// Eq. 14 in log space into `out` from `(T(h_g), c_g)` pairs, each `T` a column-major K x K
/// slice; false when every candidate has zero likelihood.
pub(crate) fn eq14<'a>(
    proportions: &[f64],
    terms: impl Iterator<Item = (&'a [f64], Code)> + Clone,
    out: &mut [f64],
) -> bool {
    let n = out.len();
    for (k, s) in out.iter_mut().enumerate() {
        *s = proportions[k].ln()
            + terms
                .clone()
                .map(|(t, c)| t[c as usize * n + k].ln())
                .sum::<f64>();
    }
    softmax_in_place(out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eq14_flat_linear_k4_avx2(
    proportions: &[f64],
    found: &[(u32, Code)],
    flat: &[f64],
    out: &mut [f64],
) -> bool {
    use std::arch::x86_64::*;

    // SAFETY: Caller guarantees `proportions.len() >= 4`, `out.len() >= 4`, and for every
    // `(t, c)` in `found`, `(t * 4 + c) * 4 + 4 <= flat.len()`.
    unsafe {
        let mut w = _mm256_loadu_pd(proportions.as_ptr());
        for &(t, c) in found {
            let off = (t as usize * 4 + c as usize) * 4;
            let col = _mm256_loadu_pd(flat.as_ptr().add(off));
            w = _mm256_mul_pd(w, col);
        }
        let mut tmp = [0.0f64; 4];
        _mm256_storeu_pd(tmp.as_mut_ptr(), w);
        let sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
        if sum > LINEAR_SUM_MIN && sum.is_finite() {
            let inv = _mm256_set1_pd(1.0 / sum);
            _mm256_storeu_pd(out.as_mut_ptr(), _mm256_mul_pd(w, inv));
            return true;
        }
    }
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eq14_flat_linear_wide_avx2(
    proportions: &[f64],
    found: &[(u32, Code)],
    flat: &[f64],
    out: &mut [f64],
) -> bool {
    use std::arch::x86_64::*;

    let k = out.len();
    let kk = k * k;
    out.copy_from_slice(proportions);
    let chunks = k / 4;
    let rem_start = chunks * 4;

    // SAFETY: Caller guarantees `proportions.len() == k`, `out.len() == k`, and for every
    // `(t, c)` in `found`, `t * kk + c * k + k <= flat.len()`.
    unsafe {
        let out_ptr = out.as_mut_ptr();
        for &(t, c) in found {
            let off = t as usize * kk + c as usize * k;
            let col_ptr = flat.as_ptr().add(off);
            for chunk in 0..chunks {
                let idx = chunk * 4;
                let w = _mm256_loadu_pd(out_ptr.add(idx));
                let v = _mm256_loadu_pd(col_ptr.add(idx));
                _mm256_storeu_pd(out_ptr.add(idx), _mm256_mul_pd(w, v));
            }
            for j in rem_start..k {
                *out_ptr.add(j) *= *col_ptr.add(j);
            }
        }
        let sum: f64 = out.iter().sum();
        if sum > LINEAR_SUM_MIN && sum.is_finite() {
            let inv = 1.0 / sum;
            let inv_v = _mm256_set1_pd(inv);
            for chunk in 0..chunks {
                let idx = chunk * 4;
                let w = _mm256_loadu_pd(out_ptr.add(idx));
                _mm256_storeu_pd(out_ptr.add(idx), _mm256_mul_pd(w, inv_v));
            }
            for j in rem_start..k {
                *out_ptr.add(j) *= inv;
            }
            return true;
        }
    }
    false
}

/// Linear-space fast path for Eq. 14 over flat contiguous column-major transition matrices
/// (`flat[(t * k + c) * k ..][..k]` is column `c` of `T(d_t)`). Returns `false` on extreme
/// underflow (`sum <= LINEAR_SUM_MIN`), non-finite sum, or zero likelihood, signalling the caller
/// to fall back to exact log-space Eq. 14.
#[inline]
fn eq14_flat_linear(
    proportions: &[f64],
    found: &[(u32, Code)],
    flat: &[f64],
    out: &mut [f64],
) -> bool {
    let k = out.len();
    match k {
        2 => {
            let mut w0 = proportions[0];
            let mut w1 = proportions[1];
            for &(t, c) in found {
                let off = (t as usize * 2 + c as usize) * 2;
                let col = &flat[off..off + 2];
                w0 *= col[0];
                w1 *= col[1];
            }
            let sum = w0 + w1;
            if sum > LINEAR_SUM_MIN && sum.is_finite() {
                let inv = 1.0 / sum;
                out[0] = w0 * inv;
                out[1] = w1 * inv;
                return true;
            }
            false
        }
        3 => {
            let mut w0 = proportions[0];
            let mut w1 = proportions[1];
            let mut w2 = proportions[2];
            for &(t, c) in found {
                let off = (t as usize * 3 + c as usize) * 3;
                let col = &flat[off..off + 3];
                w0 *= col[0];
                w1 *= col[1];
                w2 *= col[2];
            }
            let sum = w0 + w1 + w2;
            if sum > LINEAR_SUM_MIN && sum.is_finite() {
                let inv = 1.0 / sum;
                out[0] = w0 * inv;
                out[1] = w1 * inv;
                out[2] = w2 * inv;
                return true;
            }
            false
        }
        4 => {
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                debug_assert!(proportions.len() >= 4);
                debug_assert!(
                    found
                        .iter()
                        .all(|&(t, c)| (t as usize * 4 + c as usize) * 4 + 4 <= flat.len())
                );
                // SAFETY: AVX2+FMA checked above; lengths validated by caller.
                return unsafe { eq14_flat_linear_k4_avx2(proportions, found, flat, out) };
            }
            let mut w0 = proportions[0];
            let mut w1 = proportions[1];
            let mut w2 = proportions[2];
            let mut w3 = proportions[3];
            for &(t, c) in found {
                let off = (t as usize * 4 + c as usize) * 4;
                let col = &flat[off..off + 4];
                w0 *= col[0];
                w1 *= col[1];
                w2 *= col[2];
                w3 *= col[3];
            }
            let sum = (w0 + w1) + (w2 + w3);
            if sum > LINEAR_SUM_MIN && sum.is_finite() {
                let inv = 1.0 / sum;
                out[0] = w0 * inv;
                out[1] = w1 * inv;
                out[2] = w2 * inv;
                out[3] = w3 * inv;
                return true;
            }
            false
        }
        _ => {
            #[cfg(target_arch = "x86_64")]
            if k > 4 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                debug_assert_eq!(proportions.len(), k);
                debug_assert!(
                    found
                        .iter()
                        .all(|&(t, c)| t as usize * k * k + c as usize * k + k <= flat.len())
                );
                // SAFETY: AVX2+FMA checked above; lengths validated by caller.
                return unsafe { eq14_flat_linear_wide_avx2(proportions, found, flat, out) };
            }
            out.copy_from_slice(proportions);
            let kk = k * k;
            for &(t, c) in found {
                let off = t as usize * kk + c as usize * k;
                let col = &flat[off..off + k];
                for (w, &v) in out.iter_mut().zip(col) {
                    *w *= v;
                }
            }
            let sum: f64 = out.iter().sum();
            if sum > LINEAR_SUM_MIN && sum.is_finite() {
                let inv = 1.0 / sum;
                for w in out.iter_mut() {
                    *w *= inv;
                }
                return true;
            }
            false
        }
    }
}

/// Exact log-space Eq. 14 over flat contiguous column-major transition matrices.
fn eq14_flat_log(
    proportions: &[f64],
    found: &[(u32, Code)],
    flat: &[f64],
    out: &mut [f64],
) -> bool {
    let k = out.len();
    let kk = k * k;
    for (j, s) in out.iter_mut().enumerate() {
        let mut acc = proportions[j].ln();
        for &(t, c) in found {
            acc += flat[t as usize * kk + c as usize * k + j].ln();
        }
        *s = acc;
    }
    softmax_in_place(out)
}

#[cold]
#[inline(never)]
fn resolve_flat_slow(proportions: &[f64], found: &[(u32, Code)], flat: &[f64], out: &mut [f64]) {
    if eq14_flat_log(proportions, found, flat, out) {
        return;
    }
    for m in (0..found.len()).rev() {
        let prefix = &found[..m];
        if eq14_flat_linear(proportions, prefix, flat, out)
            || eq14_flat_log(proportions, prefix, flat, out)
        {
            return;
        }
    }
    unreachable!("proportions are positive, so the empty neighbourhood always succeeds");
}

/// Zero-likelihood policy over flat contiguous column-major transition matrices:
/// tries linear-space Eq. 14 first (zero `ln`/`exp` in the common path), falling back to exact
/// log-space Eq. 14 on underflow or zero likelihood, dropping the last neighbour (lowest
/// closeness, ties to the last found) and retrying until positive likelihood is obtained.
#[inline]
pub(crate) fn resolve_flat(
    proportions: &[f64],
    found: &[(u32, Code)],
    flat: &[f64],
    out: &mut [f64],
) {
    if eq14_flat_linear(proportions, found, flat, out) {
        return;
    }
    resolve_flat_slow(proportions, found, flat, out);
}

fn check_codes(model: &TransitionModel, neighbours: &[([f64; 3], Code)]) {
    let k = model.k();
    assert!(
        neighbours.iter().all(|&(_, c)| (c as usize) < k),
        "neighbour codes must lie in 0..{k}"
    );
}

/// Eq. 14: `p_k prod_g t_{k, c_g}(h_g)` normalised, `h_g = x_g - x_0`, in log space.
/// None when every candidate has zero likelihood.
pub fn conditional(model: &TransitionModel, neighbours: &[([f64; 3], Code)]) -> Option<Vec<f64>> {
    check_codes(model, neighbours);
    let mats: Vec<Mat> = neighbours
        .iter()
        .map(|&(h, _)| model.transition(h))
        .collect();
    let mut out = vec![0.0; model.k()];
    eq14(
        &model.proportions,
        mats.iter()
            .map(|m| m.as_slice())
            .zip(neighbours.iter().map(|&(_, c)| c)),
        &mut out,
    )
    .then_some(out)
}

/// Li and Zhang Eq. 13 with `first` the index of the neighbour the chain comes from; test oracle.
pub fn conditional_eq13(
    model: &TransitionModel,
    neighbours: &[([f64; 3], Code)],
    first: usize,
) -> Option<Vec<f64>> {
    check_codes(model, neighbours);
    assert!(first < neighbours.len(), "first must index a neighbour");
    let (h1, c1) = neighbours[first];
    let from = model.transition([-h1[0], -h1[1], -h1[2]]);
    let mats: Vec<Option<Mat>> = neighbours
        .iter()
        .enumerate()
        .map(|(g, &(h, _))| (g != first).then(|| model.transition(h)))
        .collect();
    let mut s: Vec<f64> = (0..model.k())
        .map(|k| {
            from[(c1 as usize, k)].ln()
                + mats
                    .iter()
                    .zip(neighbours)
                    .filter_map(|(t, &(_, c))| t.as_ref().map(|t| t[(k, c as usize)].ln()))
                    .sum::<f64>()
        })
        .collect();
    softmax_in_place(&mut s).then_some(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resolve_log_ref(proportions: &[f64], found: &[(u32, Code)], flat: &[f64], out: &mut [f64]) {
        let k = out.len();
        let kk = k * k;
        for m in (0..=found.len()).rev() {
            if eq14(
                proportions,
                found[..m]
                    .iter()
                    .map(|&(t, c)| (&flat[t as usize * kk..(t as usize + 1) * kk], c)),
                out,
            ) {
                return;
            }
        }
        unreachable!();
    }

    #[test]
    fn resolve_flat_matches_log_reference_for_varied_k() {
        for k in [1usize, 2, 3, 4, 5, 8, 9] {
            let mut p: Vec<f64> = (0..k).map(|i| (i + 1) as f64).collect();
            let p_sum: f64 = p.iter().sum();
            p.iter_mut().for_each(|v| *v /= p_sum);

            // Build 4 valid column-major transition matrices.
            let m = 4usize;
            let mut flat = vec![0.0; m * k * k];
            for t in 0..m {
                for row in 0..k {
                    let mut row_sum = 0.0;
                    for col in 0..k {
                        let v = if row == col {
                            0.5 + 0.05 * t as f64
                        } else {
                            0.1 + 0.02 * ((row + col + t) % 5) as f64
                        };
                        flat[t * k * k + col * k + row] = v;
                        row_sum += v;
                    }
                    for col in 0..k {
                        flat[t * k * k + col * k + row] /= row_sum;
                    }
                }
            }

            let found: Vec<(u32, Code)> = (0..m).map(|t| (t as u32, (t % k) as Code)).collect();
            let mut got = vec![0.0; k];
            let mut want = vec![0.0; k];
            resolve_flat(&p, &found, &flat, &mut got);
            resolve_log_ref(&p, &found, &flat, &mut want);
            for j in 0..k {
                assert!(
                    (got[j] - want[j]).abs() < 1e-13,
                    "k={k} j={j}: got={} want={}",
                    got[j],
                    want[j]
                );
            }
        }
    }

    #[test]
    fn resolve_flat_falls_back_on_underflow_and_zero_likelihood() {
        let p = [0.5, 0.3, 0.2];
        // Matrix 0: tiny positive probabilities (product over 400 copies underflows f64 linear).
        // Matrix 1: zero-likelihood column 0 for state 0,1 and nonzero only for state 2.
        // Matrix 2: zero-likelihood column 0 for state 2 -> combined with matrix 1 gives zero total.
        let mut flat = Vec::new();
        // Column-major 3x3:
        // t = 0: col 0 = [1e-2, 2e-2, 3e-2], col 1,2 dummy
        flat.extend_from_slice(&[1e-2, 2e-2, 3e-2, 0.5, 0.5, 0.5, 0.49, 0.48, 0.47]);
        // t = 1: col 0 = [0.0, 0.0, 1.0]
        flat.extend_from_slice(&[0.0, 0.0, 1.0, 0.5, 0.5, 0.0, 0.5, 0.5, 0.0]);
        // t = 2: col 0 = [0.6, 0.4, 0.0]
        flat.extend_from_slice(&[0.6, 0.4, 0.0, 0.2, 0.3, 0.5, 0.2, 0.3, 0.5]);

        // Underflow case: 200 copies of (0, 0) -> (1e-2)^200 = 1e-400 < 1e-280 -> log fallback!
        let found_underflow = vec![(0u32, 0u32); 200];
        let mut got = [0.0; 3];
        let mut want = [0.0; 3];
        resolve_flat(&p, &found_underflow, &flat, &mut got);
        resolve_log_ref(&p, &found_underflow, &flat, &mut want);
        for j in 0..3 {
            assert!((got[j] - want[j]).abs() < 1e-13, "{got:?} vs {want:?}");
        }

        // True zero-likelihood case: [(1, 0), (2, 0)] must drop (2, 0) and return [0, 0, 1].
        let found_zero = [(1u32, 0u32), (2u32, 0u32)];
        resolve_flat(&p, &found_zero, &flat, &mut got);
        resolve_log_ref(&p, &found_zero, &flat, &mut want);
        for j in 0..3 {
            assert!((got[j] - want[j]).abs() < 1e-13, "{got:?} vs {want:?}");
        }
        assert!((got[2] - 1.0).abs() < 1e-13);
    }
}
