//! Log-space sums, irreducibility, GTH stationary laws, matrix exponential and logarithm,
//! quasi-independence fitting and one-dimensional and simplex minimisers.

use crate::Mat;
use crate::error::{Result, convergence, invalid};

/// 4-wide AVX2+FMA `exp(x)` accurate to <= 2 ULP across `[-745.0, 709.0]`, clamping
/// `x < -745.2` (including `-inf`) to `0.0`. Caller must ensure inputs are not NaN and `<= 709.0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn exp_f64x4_avx2(x: std::arch::x86_64::__m256d) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::*;

    // Cody-Waite split of ln(2): LN2_HI has 21 trailing zero mantissa bits so k * LN2_HI is exact
    // for all |k| <= 1075, and LN2_HI + LN2_LO matches ln(2) to 85 bits.
    const INV_LN2: f64 = std::f64::consts::LOG2_E;
    const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
    const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
    const MIN_X: f64 = -745.2;

    const C2: f64 = 0.5;
    const C3: f64 = 1.0 / 6.0;
    const C4: f64 = 1.0 / 24.0;
    const C5: f64 = 1.0 / 120.0;
    const C6: f64 = 1.0 / 720.0;
    const C7: f64 = 1.0 / 5_040.0;
    const C8: f64 = 1.0 / 40_320.0;
    const C9: f64 = 1.0 / 362_880.0;
    const C10: f64 = 1.0 / 3_628_800.0;
    const C11: f64 = 1.0 / 39_916_800.0;
    const C12: f64 = 1.0 / 479_001_600.0;

    let min_x = _mm256_set1_pd(MIN_X);
    let clamped = _mm256_max_pd(x, min_x);
    let k = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_pd(
        clamped,
        _mm256_set1_pd(INV_LN2),
    ));
    let r = _mm256_fnmadd_pd(
        k,
        _mm256_set1_pd(LN2_LO),
        _mm256_fnmadd_pd(k, _mm256_set1_pd(LN2_HI), clamped),
    );

    // Degree-12 Taylor polynomial on [-ln(2)/2, ln(2)/2] via Estrin's scheme (err < 1 ULP).
    let one = _mm256_set1_pd(1.0);
    let p01 = _mm256_add_pd(one, r);
    let p23 = _mm256_fmadd_pd(_mm256_set1_pd(C3), r, _mm256_set1_pd(C2));
    let p45 = _mm256_fmadd_pd(_mm256_set1_pd(C5), r, _mm256_set1_pd(C4));
    let p67 = _mm256_fmadd_pd(_mm256_set1_pd(C7), r, _mm256_set1_pd(C6));
    let p89 = _mm256_fmadd_pd(_mm256_set1_pd(C9), r, _mm256_set1_pd(C8));
    let p1011 = _mm256_fmadd_pd(_mm256_set1_pd(C11), r, _mm256_set1_pd(C10));

    let r2 = _mm256_mul_pd(r, r);
    let q0 = _mm256_fmadd_pd(p23, r2, p01);
    let q1 = _mm256_fmadd_pd(p67, r2, p45);
    let q2 = _mm256_fmadd_pd(p1011, r2, p89);

    let r4 = _mm256_mul_pd(r2, r2);
    let t0 = _mm256_fmadd_pd(q1, r4, q0);
    let t1 = _mm256_fmadd_pd(_mm256_set1_pd(C12), r4, q2);

    let r8 = _mm256_mul_pd(r4, r4);
    let poly = _mm256_fmadd_pd(t1, r8, t0);

    // Split 2^k = 2^k1 * 2^k2 so subnormal outputs down to 2^-1074 scale without exponent underflow.
    let ki32 = _mm256_cvtpd_epi32(k);
    let k1_i32 = _mm_srai_epi32::<1>(ki32);
    let k2_i32 = _mm_sub_epi32(ki32, k1_i32);
    let bias = _mm_set1_epi32(1023);
    let s1 = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_cvtepi32_epi64(
        _mm_add_epi32(k1_i32, bias),
    )));
    let s2 = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_cvtepi32_epi64(
        _mm_add_epi32(k2_i32, bias),
    )));
    let res = _mm256_mul_pd(_mm256_mul_pd(poly, s1), s2);
    let valid = _mm256_cmp_pd::<_CMP_GE_OQ>(x, min_x);
    _mm256_and_pd(res, valid)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_shifted_sum_avx2(xs: &[f64], max_val: f64) -> f64 {
    use std::arch::x86_64::*;

    let n = xs.len();
    let ptr = xs.as_ptr();
    let max_v = _mm256_set1_pd(max_val);
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: i + 8 <= n guarantees both 4-element unaligned loads are in bounds.
        let (v0, v1) = unsafe { (_mm256_loadu_pd(ptr.add(i)), _mm256_loadu_pd(ptr.add(i + 4))) };
        let e0 = unsafe { exp_f64x4_avx2(_mm256_sub_pd(v0, max_v)) };
        let e1 = unsafe { exp_f64x4_avx2(_mm256_sub_pd(v1, max_v)) };
        acc0 = _mm256_add_pd(acc0, e0);
        acc1 = _mm256_add_pd(acc1, e1);
        i += 8;
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    if i + 4 <= n {
        // SAFETY: i + 4 <= n guarantees the 4-element load is in bounds.
        let v0 = unsafe { _mm256_loadu_pd(ptr.add(i)) };
        let e0 = unsafe { exp_f64x4_avx2(_mm256_sub_pd(v0, max_v)) };
        acc0 = _mm256_add_pd(acc0, e0);
        i += 4;
    }
    let hi = _mm256_extractf128_pd::<1>(acc0);
    let lo = _mm256_castpd256_pd128(acc0);
    let sum2 = _mm_add_pd(lo, hi);
    let sum1 = _mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2));
    let mut sum = _mm_cvtsd_f64(sum1);
    while i < n {
        // SAFETY: i < n.
        let x = unsafe { *ptr.add(i) };
        sum += (x - max_val).exp();
        i += 1;
    }
    sum
}

/// Computes `sum_i exp(xs[i] - max_val)` assuming `xs` has no NaNs and `max_val` is finite with
/// `xs[i] <= max_val`. Uses AVX2+FMA 4-wide `exp` when `xs.len() >= 8`.
#[inline]
pub fn exp_shifted_sum_no_nan(xs: &[f64], max_val: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if xs.len() >= 8 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: CPU feature detection above confirmed AVX2 and FMA support.
        return unsafe { exp_shifted_sum_avx2(xs, max_val) };
    }
    xs.iter().map(|&x| (x - max_val).exp()).sum()
}

/// Log-sum-exp for validated slices known to contain no NaNs.
#[inline]
pub fn logsumexp_no_nan(xs: &[f64]) -> f64 {
    match xs.len() {
        0 => f64::NEG_INFINITY,
        1 => xs[0],
        2 => {
            let (a, b) = (xs[0], xs[1]);
            let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
            if hi.is_infinite() {
                return hi;
            }
            hi + (lo - hi).exp().ln_1p()
        }
        _ => {
            let mut m = f64::NEG_INFINITY;
            for &x in xs {
                if x > m {
                    m = x;
                }
            }
            if m.is_infinite() {
                return m;
            }
            m + exp_shifted_sum_no_nan(xs, m).ln()
        }
    }
}

#[inline]
pub fn logsumexp(xs: &[f64]) -> f64 {
    match xs.len() {
        0 => f64::NEG_INFINITY,
        1 => xs[0],
        2 => log_add(xs[0], xs[1]),
        _ => {
            let mut m = f64::NEG_INFINITY;
            for &x in xs {
                if x.is_nan() {
                    return f64::NAN;
                }
                if x > m {
                    m = x;
                }
            }
            if m.is_infinite() {
                return m;
            }
            m + exp_shifted_sum_no_nan(xs, m).ln()
        }
    }
}

#[inline]
pub fn log_add(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    if hi.is_infinite() {
        return hi;
    }
    hi + (lo - hi).exp().ln_1p()
}

/// Index of the first maximum in a non-empty iterator of floats (ties to lowest index).
#[inline]
pub fn argmax(xs: impl IntoIterator<Item = f64>) -> usize {
    let mut best = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for (i, v) in xs.into_iter().enumerate() {
        if i == 0 || v > best_val {
            best = i;
            best_val = v;
        }
    }
    best
}

/// Converts log-weights in place into a normalised probability vector.
/// Returns `false` if no finite positive mass exists.
pub fn softmax_in_place(log_w: &mut [f64]) -> bool {
    let m = log_w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return false;
    }
    let mut sum = 0.0;
    for w in log_w.iter_mut() {
        *w = (*w - m).exp();
        sum += *w;
    }
    if !(sum > 0.0 && sum.is_finite()) {
        return false;
    }
    let inv = 1.0 / sum;
    for w in log_w.iter_mut() {
        *w *= inv;
    }
    true
}

/// Strongly connected components (Tarjan, iterative) of the graph with an edge i -> j for every
/// positive off-diagonal entry, each sorted ascending, in order of their smallest member.
pub fn components(a: &Mat) -> Vec<Vec<usize>> {
    let n = a.nrows();
    let mut index = vec![usize::MAX; n];
    let mut low = vec![0; n];
    let mut on_stack = vec![false; n];
    let mut stack = Vec::new();
    let mut out = Vec::new();
    let mut next = 0;
    for root in 0..n {
        if index[root] != usize::MAX {
            continue;
        }
        let mut call: Vec<(usize, usize)> = vec![(root, 0)];
        index[root] = next;
        low[root] = next;
        next += 1;
        stack.push(root);
        on_stack[root] = true;
        while let Some(&mut (v, ref mut j)) = call.last_mut() {
            if *j < n {
                let w = *j;
                *j += 1;
                if w == v || a[(v, w)] <= 0.0 {
                    continue;
                }
                if index[w] == usize::MAX {
                    index[w] = next;
                    low[w] = next;
                    next += 1;
                    stack.push(w);
                    on_stack[w] = true;
                    call.push((w, 0));
                } else if on_stack[w] {
                    low[v] = low[v].min(index[w]);
                }
            } else {
                call.pop();
                if let Some(&(parent, _)) = call.last() {
                    low[parent] = low[parent].min(low[v]);
                }
                if low[v] == index[v] {
                    let mut comp = Vec::new();
                    while let Some(w) = stack.pop() {
                        on_stack[w] = false;
                        comp.push(w);
                        if w == v {
                            break;
                        }
                    }
                    comp.sort_unstable();
                    out.push(comp);
                }
            }
        }
    }
    out.sort_by_key(|c| c[0]);
    out
}

/// Zero-allocation bitmask reachability check for strong connectivity on `m <= 64` vertices.
#[inline]
fn is_irreducible_col_major_bitmask(data: &[f64], m: usize) -> bool {
    let mut out_adj = [0u64; 64];
    let mut in_adj = [0u64; 64];
    for v in 0..m {
        let col = &data[v * m..(v + 1) * m];
        let v_bit = 1u64 << v;
        let mut in_mask = 0u64;
        for u in 0..m {
            if u != v && col[u] > 0.0 {
                out_adj[u] |= v_bit;
                in_mask |= 1u64 << u;
            }
        }
        in_adj[v] = in_mask;
    }
    let full = if m == 64 { u64::MAX } else { (1u64 << m) - 1 };
    let reachable_all = |adj: &[u64; 64]| -> bool {
        let mut visited = 1u64;
        let mut frontier = 1u64;
        while frontier != 0 {
            let u = frontier.trailing_zeros() as usize;
            frontier &= frontier - 1;
            let newly = adj[u] & !visited;
            visited |= newly;
            frontier |= newly;
        }
        visited == full
    };
    reachable_all(&out_adj) && reachable_all(&in_adj)
}

/// One strongly connected class over positive off-diagonals; a 1x1 matrix is irreducible.
pub fn is_irreducible(a: &Mat) -> bool {
    let m = a.nrows();
    if m <= 1 {
        return true;
    }
    if m <= 64 && a.ncols() == m {
        return is_irreducible_col_major_bitmask(a.as_slice(), m);
    }
    components(a).len() <= 1
}

/// Contiguous column-major GTH elimination on `w` (length `m * m`, overwritten in place).
fn gth_eliminate_col_major(w: &mut [f64], m: usize) -> Vec<f64> {
    for i in 0..m {
        w[i * m + i] = 0.0;
    }
    for k in (1..m).rev() {
        let mut s = 0.0;
        for j in 0..k {
            s += w[j * m + k];
        }
        let (left, right) = w.split_at_mut(k * m);
        let col_k = &mut right[..k];
        for v in col_k.iter_mut() {
            *v /= s;
        }
        for j in 0..k {
            let col_j = &mut left[j * m..(j + 1) * m];
            let wkj = col_j[k];
            if wkj == 0.0 {
                continue;
            }
            for i in 0..k {
                col_j[i] += col_k[i] * wkj;
            }
            col_j[j] = 0.0;
        }
    }
    let mut x = vec![0.0; m];
    x[0] = 1.0;
    for k in 1..m {
        let col_k = &w[k * m..k * m + k];
        let mut acc = 0.0;
        for j in 0..k {
            acc += x[j] * col_k[j];
        }
        x[k] = acc;
    }
    let total: f64 = x.iter().sum();
    for v in x.iter_mut() {
        *v /= total;
    }
    x
}

/// Stationary law of `a = P - I` or a generator `Q` by Grassmann, Taksar and Heyman
/// elimination; only off-diagonals are read.
pub fn gth_stationary(a: &Mat) -> Result<Vec<f64>> {
    let m = a.nrows();
    if m == 0 || a.ncols() != m {
        return invalid("stationary distribution needs a non-empty square matrix");
    }
    if let Some(bad) = a.iter().find(|v| !v.is_finite()) {
        return invalid(format!(
            "stationary distribution needs finite entries, found {bad}"
        ));
    }
    if m == 1 {
        return Ok(vec![1.0]);
    }
    if !is_irreducible(a) {
        let classes = components(a);
        let listed: Vec<String> = classes.iter().map(|c| format!("{c:?}")).collect();
        return invalid(format!("reducible chain: classes {}", listed.join(", ")));
    }
    if m <= 8 {
        let mut w = [0.0f64; 64];
        w[..m * m].copy_from_slice(a.as_slice());
        Ok(gth_eliminate_col_major(&mut w[..m * m], m))
    } else {
        let mut w = a.as_slice().to_vec();
        Ok(gth_eliminate_col_major(&mut w, m))
    }
}

/// Row-major GTH stationary distribution for internal infinite-lag fallback.
fn gth_stationary_rm(a_rm: &[f64], m: usize) -> Result<Vec<f64>> {
    if m == 1 {
        return Ok(vec![1.0]);
    }
    let mat = Mat::from_row_slice(m, m, a_rm);
    gth_stationary(&mat)
}

// ---------------------------------------------------------------------------
// Row-major matrix multiply kernels (fixed-size stack + AVX2/FMA + scalar)
// ---------------------------------------------------------------------------

#[inline]
fn matmul_rm_3x3(a: &[f64], b: &[f64], out: &mut [f64]) {
    debug_assert!(a.len() >= 9 && b.len() >= 9 && out.len() >= 9);
    for i in 0..3 {
        let r = i * 3;
        let a0 = a[r];
        let a1 = a[r + 1];
        let a2 = a[r + 2];
        out[r] = a0 * b[0] + a1 * b[3] + a2 * b[6];
        out[r + 1] = a0 * b[1] + a1 * b[4] + a2 * b[7];
        out[r + 2] = a0 * b[2] + a1 * b[5] + a2 * b[8];
    }
}

#[inline]
fn matmul_rm_scalar_slice(a: &[f64], b: &[f64], out: &mut [f64], n: usize) {
    for i in 0..n {
        let a_row = &a[i * n..(i + 1) * n];
        let c_row = &mut out[i * n..(i + 1) * n];
        let a0 = a_row[0];
        let b0 = &b[0..n];
        for j in 0..n {
            c_row[j] = a0 * b0[j];
        }
        for k in 1..n {
            let ak = a_row[k];
            let bk = &b[k * n..(k + 1) * n];
            for j in 0..n {
                c_row[j] += ak * bk[j];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_rm_4x4_avx2(a: &[f64], b: &[f64], out: &mut [f64]) {
    use std::arch::x86_64::*;

    debug_assert!(a.len() >= 16 && b.len() >= 16 && out.len() >= 16);
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let c_ptr = out.as_mut_ptr();
    // SAFETY: slice lengths >= 16 verified by caller.
    unsafe {
        let b0 = _mm256_loadu_pd(b_ptr);
        let b1 = _mm256_loadu_pd(b_ptr.add(4));
        let b2 = _mm256_loadu_pd(b_ptr.add(8));
        let b3 = _mm256_loadu_pd(b_ptr.add(12));
        for i in 0..4 {
            let ar = a_ptr.add(i * 4);
            let mut c = _mm256_mul_pd(_mm256_broadcast_sd(&*ar), b0);
            c = _mm256_fmadd_pd(_mm256_broadcast_sd(&*ar.add(1)), b1, c);
            c = _mm256_fmadd_pd(_mm256_broadcast_sd(&*ar.add(2)), b2, c);
            c = _mm256_fmadd_pd(_mm256_broadcast_sd(&*ar.add(3)), b3, c);
            _mm256_storeu_pd(c_ptr.add(i * 4), c);
        }
    }
}

/// Overlapping two-YMM register-resident matmul for K in 5..=8.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_rm_5_to_8_avx2<const K: usize>(a: &[f64], b: &[f64], out: &mut [f64]) {
    use std::arch::x86_64::*;

    debug_assert!(K >= 5 && K <= 8);
    debug_assert!(a.len() >= K * K && b.len() >= K * K && out.len() >= K * K);
    let tail = K - 4;
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let c_ptr = out.as_mut_ptr();
    // SAFETY: K in 5..=8, tail in 1..=4, so [0..4] and [tail..tail+4] are both within [0..K].
    unsafe {
        for i in 0..K {
            let ar = a_ptr.add(i * K);
            let a0 = _mm256_broadcast_sd(&*ar);
            let mut c0 = _mm256_mul_pd(a0, _mm256_loadu_pd(b_ptr));
            let mut c1 = _mm256_mul_pd(a0, _mm256_loadu_pd(b_ptr.add(tail)));
            for k in 1..K {
                let ak = _mm256_broadcast_sd(&*ar.add(k));
                let bk = b_ptr.add(k * K);
                c0 = _mm256_fmadd_pd(ak, _mm256_loadu_pd(bk), c0);
                c1 = _mm256_fmadd_pd(ak, _mm256_loadu_pd(bk.add(tail)), c1);
            }
            let cr = c_ptr.add(i * K);
            _mm256_storeu_pd(cr, c0);
            _mm256_storeu_pd(cr.add(tail), c1);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_rm_dyn_avx2(a: &[f64], b: &[f64], out: &mut [f64], n: usize) {
    use std::arch::x86_64::*;

    debug_assert!(a.len() >= n * n && b.len() >= n * n && out.len() >= n * n);
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let c_ptr = out.as_mut_ptr();
    // SAFETY: all offsets are strictly < n * n.
    unsafe {
        for i in 0..n {
            let ar = a_ptr.add(i * n);
            let cr = c_ptr.add(i * n);
            let a0 = *ar;
            let a0_v = _mm256_set1_pd(a0);
            let mut j = 0;
            while j + 8 <= n {
                _mm256_storeu_pd(
                    cr.add(j),
                    _mm256_mul_pd(a0_v, _mm256_loadu_pd(b_ptr.add(j))),
                );
                _mm256_storeu_pd(
                    cr.add(j + 4),
                    _mm256_mul_pd(a0_v, _mm256_loadu_pd(b_ptr.add(j + 4))),
                );
                j += 8;
            }
            while j + 4 <= n {
                _mm256_storeu_pd(
                    cr.add(j),
                    _mm256_mul_pd(a0_v, _mm256_loadu_pd(b_ptr.add(j))),
                );
                j += 4;
            }
            while j < n {
                *cr.add(j) = a0 * *b_ptr.add(j);
                j += 1;
            }
            for k in 1..n {
                let ak = *ar.add(k);
                let ak_v = _mm256_set1_pd(ak);
                let bk = b_ptr.add(k * n);
                let mut j = 0;
                while j + 8 <= n {
                    let c0 = _mm256_loadu_pd(cr.add(j));
                    let c1 = _mm256_loadu_pd(cr.add(j + 4));
                    let b0 = _mm256_loadu_pd(bk.add(j));
                    let b1 = _mm256_loadu_pd(bk.add(j + 4));
                    _mm256_storeu_pd(cr.add(j), _mm256_fmadd_pd(ak_v, b0, c0));
                    _mm256_storeu_pd(cr.add(j + 4), _mm256_fmadd_pd(ak_v, b1, c1));
                    j += 8;
                }
                while j + 4 <= n {
                    let c0 = _mm256_loadu_pd(cr.add(j));
                    let b0 = _mm256_loadu_pd(bk.add(j));
                    _mm256_storeu_pd(cr.add(j), _mm256_fmadd_pd(ak_v, b0, c0));
                    j += 4;
                }
                while j < n {
                    *cr.add(j) = ak.mul_add(*bk.add(j), *cr.add(j));
                    j += 1;
                }
            }
        }
    }
}

#[inline]
fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Row-major `n x n` matrix multiply `out = a * b`, dispatching to fixed-size AVX2+FMA kernels.
#[inline]
pub(crate) fn matmul_rm_dispatch(a: &[f64], b: &[f64], out: &mut [f64], n: usize, avx2: bool) {
    match n {
        0 => {}
        1 => out[0] = a[0] * b[0],
        2 => {
            out[0] = a[0] * b[0] + a[1] * b[2];
            out[1] = a[0] * b[1] + a[1] * b[3];
            out[2] = a[2] * b[0] + a[3] * b[2];
            out[3] = a[2] * b[1] + a[3] * b[3];
        }
        3 => matmul_rm_3x3(a, b, out),
        #[cfg(target_arch = "x86_64")]
        4 if avx2 => unsafe { matmul_rm_4x4_avx2(a, b, out) },
        #[cfg(target_arch = "x86_64")]
        5 if avx2 => unsafe { matmul_rm_5_to_8_avx2::<5>(a, b, out) },
        #[cfg(target_arch = "x86_64")]
        6 if avx2 => unsafe { matmul_rm_5_to_8_avx2::<6>(a, b, out) },
        #[cfg(target_arch = "x86_64")]
        7 if avx2 => unsafe { matmul_rm_5_to_8_avx2::<7>(a, b, out) },
        #[cfg(target_arch = "x86_64")]
        8 if avx2 => unsafe { matmul_rm_5_to_8_avx2::<8>(a, b, out) },
        #[cfg(target_arch = "x86_64")]
        _ if avx2 => unsafe { matmul_rm_dyn_avx2(a, b, out, n) },
        _ => {
            let _ = avx2;
            matmul_rm_scalar_slice(a, b, out, n);
        }
    }
}

#[inline]
pub(crate) fn matmul_rm(a: &[f64], b: &[f64], out: &mut [f64], n: usize) {
    matmul_rm_dispatch(a, b, out, n, has_avx2_fma());
}

// ---------------------------------------------------------------------------
// Uniformization + Paterson-Stockmeyer + squaring helpers
// ---------------------------------------------------------------------------

#[inline]
fn write_identity_rm(out: &mut [f64], n: usize) {
    out.fill(0.0);
    for i in 0..n {
        out[i * n + i] = 1.0;
    }
}

#[inline]
fn normalise_rows_rm(t: &mut [f64], n: usize) {
    for row in t.chunks_exact_mut(n) {
        let mut sum = 0.0;
        for &v in row.iter() {
            sum += v;
        }
        debug_assert!((sum - 1.0).abs() < 1e-12, "uniformization row sum {sum}");
        let inv = 1.0 / sum;
        for v in row.iter_mut() {
            *v = (*v * inv).min(1.0);
        }
    }
}

#[inline]
fn rows_converged_rm(t: &[f64], n: usize) -> bool {
    let row0 = &t[..n];
    for i in 1..n {
        let row_i = &t[i * n..(i + 1) * n];
        for j in 0..n {
            if (row_i[j] - row0[j]).abs() > 1e-15 {
                return false;
            }
        }
    }
    true
}

#[inline]
fn expm_rate_2x2(a: f64, b: f64, h: f64, out_rm: &mut [f64]) {
    let s = a + b;
    if s == 0.0 || h == 0.0 {
        out_rm[0] = 1.0;
        out_rm[1] = 0.0;
        out_rm[2] = 0.0;
        out_rm[3] = 1.0;
        return;
    }
    let sh = s * h;
    let em1 = -(-sh).exp_m1();
    let e = (-sh).exp();
    let pa = a / s;
    let pb = b / s;
    out_rm[0] = (pb + pa * e).min(1.0);
    out_rm[1] = (pa * em1).min(1.0);
    out_rm[2] = (pb * em1).min(1.0);
    out_rm[3] = (pa + pb * e).min(1.0);
}

struct UniformizationPlan {
    w: [f64; 21],
    m: usize,
    s: u32,
}

#[inline]
fn plan_uniformization(mu: f64, h: f64) -> UniformizationPlan {
    let mut s = 0u32;
    let mut lam = mu * h;
    while lam > 1.0 {
        lam *= 0.5;
        s += 1;
    }
    let mut w = [0.0f64; 21];
    let mut weight = (-lam).exp();
    w[0] = weight;
    let mut m = 0usize;
    for k in 1..=20 {
        weight *= lam / k as f64;
        w[k] = weight;
        m = k;
        if weight < 1e-18 {
            break;
        }
    }
    UniformizationPlan { w, m, s }
}

/// Evaluates `sum_{k=0}^m w[k] R^k` via subtraction-free Paterson-Stockmeyer (block size 5),
/// normalises rows, and squares `s` times with convergence early-exit.
/// `powers` holds contiguous row-major `[R^1, R^2, ..., R^p]` with `p >= m.min(5)`.
/// `buf` is an `n * n` scratch buffer; result is written into `out_rm`.
fn eval_ps_and_square(
    powers: &[f64],
    n: usize,
    plan: &UniformizationPlan,
    out_rm: &mut [f64],
    buf: &mut [f64],
    avx2: bool,
) {
    const B: usize = 5;
    let nn = n * n;
    let w = &plan.w;
    let m = plan.m;
    let s = plan.s;

    if m == 0 {
        out_rm.fill(0.0);
        for i in 0..n {
            out_rm[i * n + i] = w[0];
        }
    } else if m <= B {
        let r1 = &powers[0..nn];
        let w1 = w[1];
        for idx in 0..nn {
            out_rm[idx] = w1 * r1[idx];
        }
        for i in 0..n {
            out_rm[i * n + i] += w[0];
        }
        for k in 2..=m {
            let wk = w[k];
            let rk = &powers[(k - 1) * nn..k * nn];
            for idx in 0..nn {
                out_rm[idx] += wk * rk[idx];
            }
        }
    } else {
        let n_giant = (m - 1) / B;
        let top_base = n_giant * B;
        let rem = m - top_base; // 1..=5
        let r1 = &powers[0..nn];
        let r2 = &powers[nn..2 * nn];
        let r3 = &powers[2 * nn..3 * nn];
        let r4 = &powers[3 * nn..4 * nn];
        let r5 = &powers[4 * nn..5 * nn];

        // Evaluate the top block directly into `out_rm`.
        let w_top1 = w[top_base + 1];
        for idx in 0..nn {
            out_rm[idx] = w_top1 * r1[idx];
        }
        for i in 0..n {
            out_rm[i * n + i] += w[top_base];
        }
        for off in 2..=rem {
            let wk = w[top_base + off];
            let rk = &powers[(off - 1) * nn..off * nn];
            for idx in 0..nn {
                out_rm[idx] += wk * rk[idx];
            }
        }

        // Horner steps in R^5, ping-ponging between `cur` and `next`.
        let mut cur_in_out = true;
        for g in (0..n_giant).rev() {
            let base = g * B;
            let (w0, w1, w2, w3, w4) =
                (w[base], w[base + 1], w[base + 2], w[base + 3], w[base + 4]);
            let (cur, next): (&[f64], &mut [f64]) = if cur_in_out {
                (out_rm, buf)
            } else {
                (buf, out_rm)
            };
            matmul_rm_dispatch(r5, cur, next, n, avx2);
            for idx in 0..nn {
                next[idx] += w1 * r1[idx] + w2 * r2[idx] + w3 * r3[idx] + w4 * r4[idx];
            }
            for i in 0..n {
                next[i * n + i] += w0;
            }
            cur_in_out = !cur_in_out;
        }
        if !cur_in_out {
            out_rm.copy_from_slice(buf);
        }
    }

    normalise_rows_rm(out_rm, n);
    if s == 0 {
        return;
    }

    let mut cur_in_out = true;
    for _ in 0..s {
        let converged = if cur_in_out {
            rows_converged_rm(out_rm, n)
        } else {
            rows_converged_rm(buf, n)
        };
        if converged {
            break;
        }
        if cur_in_out {
            matmul_rm_dispatch(out_rm, out_rm, buf, n, avx2);
            normalise_rows_rm(buf, n);
        } else {
            matmul_rm_dispatch(buf, buf, out_rm, n, avx2);
            normalise_rows_rm(out_rm, n);
        }
        cur_in_out = !cur_in_out;
    }
    if !cur_in_out {
        out_rm.copy_from_slice(buf);
    }
}

/// Fills baby-step powers `[R^1, R^2, ..., R^p]` (for `p` in `1..=5`) given `R^1` already at `[0..nn]`.
#[inline]
fn build_baby_powers(powers: &mut [f64], n: usize, p: usize, avx2: bool) {
    let nn = n * n;
    if p >= 2 {
        let (p1, rest) = powers.split_at_mut(nn);
        matmul_rm_dispatch(p1, p1, &mut rest[..nn], n, avx2); // R^2 = R * R
    }
    if p >= 3 {
        let (p12, rest) = powers.split_at_mut(2 * nn);
        matmul_rm_dispatch(&p12[nn..2 * nn], &p12[..nn], &mut rest[..nn], n, avx2); // R^3 = R^2 * R
    }
    if p >= 4 {
        let (p123, rest) = powers.split_at_mut(3 * nn);
        let r2 = &p123[nn..2 * nn];
        matmul_rm_dispatch(r2, r2, &mut rest[..nn], n, avx2); // R^4 = R^2 * R^2
    }
    if p >= 5 {
        let (p1234, rest) = powers.split_at_mut(4 * nn);
        matmul_rm_dispatch(
            &p1234[3 * nn..4 * nn],
            &p1234[..nn],
            &mut rest[..nn],
            n,
            avx2,
        ); // R^5 = R^4 * R
    }
}

/// Zero-allocation fixed-size stack kernel for `K in 3..=8` (`NN = K * K`).
fn expm_rate_rm_fixed<const K: usize, const NN: usize>(
    q_rm: &[f64],
    mu: f64,
    h: f64,
    out_rm: &mut [f64],
) {
    debug_assert_eq!(NN, K * K);
    let plan = plan_uniformization(mu, h);
    let p_needed = plan.m.clamp(1, 5);

    let mut p1 = [0.0f64; NN];
    let mut p2 = [0.0f64; NN];
    let mut p3 = [0.0f64; NN];
    let mut p4 = [0.0f64; NN];
    let mut p5 = [0.0f64; NN];
    let mut buf = [0.0f64; NN];

    let inv_mu = 1.0 / mu;
    for idx in 0..NN {
        p1[idx] = q_rm[idx] * inv_mu;
    }
    for i in 0..K {
        p1[i * K + i] += 1.0;
    }

    let avx2 = has_avx2_fma();
    if p_needed >= 2 {
        matmul_rm_dispatch(&p1, &p1, &mut p2, K, avx2);
    }
    if p_needed >= 3 {
        matmul_rm_dispatch(&p2, &p1, &mut p3, K, avx2);
    }
    if p_needed >= 4 {
        matmul_rm_dispatch(&p2, &p2, &mut p4, K, avx2);
    }
    if p_needed >= 5 {
        matmul_rm_dispatch(&p4, &p1, &mut p5, K, avx2);
    }

    let powers: [&[f64]; 5] = [&p1, &p2, &p3, &p4, &p5];
    eval_ps_and_square_fixed::<K, NN>(&powers, &plan, out_rm, &mut buf, avx2);
}

/// Fixed-size Paterson-Stockmeyer + squaring kernel with compile-time `K` and `NN = K * K`.
fn eval_ps_and_square_fixed<const K: usize, const NN: usize>(
    powers: &[&[f64]; 5],
    plan: &UniformizationPlan,
    out_rm: &mut [f64],
    buf: &mut [f64; NN],
    avx2: bool,
) {
    const B: usize = 5;
    debug_assert_eq!(NN, K * K);
    let w = &plan.w;
    let m = plan.m;
    let s = plan.s;

    if m == 0 {
        out_rm[..NN].fill(0.0);
        for i in 0..K {
            out_rm[i * K + i] = w[0];
        }
    } else if m <= B {
        let r1 = powers[0];
        let w1 = w[1];
        for idx in 0..NN {
            out_rm[idx] = w1 * r1[idx];
        }
        for i in 0..K {
            out_rm[i * K + i] += w[0];
        }
        for k in 2..=m {
            let wk = w[k];
            let rk = powers[k - 1];
            for idx in 0..NN {
                out_rm[idx] += wk * rk[idx];
            }
        }
    } else {
        let n_giant = (m - 1) / B;
        let top_base = n_giant * B;
        let rem = m - top_base;
        let (r1, r2, r3, r4, r5) = (powers[0], powers[1], powers[2], powers[3], powers[4]);

        let w_top1 = w[top_base + 1];
        for idx in 0..NN {
            out_rm[idx] = w_top1 * r1[idx];
        }
        for i in 0..K {
            out_rm[i * K + i] += w[top_base];
        }
        for off in 2..=rem {
            let wk = w[top_base + off];
            let rk = powers[off - 1];
            for idx in 0..NN {
                out_rm[idx] += wk * rk[idx];
            }
        }

        let mut cur_in_out = true;
        for g in (0..n_giant).rev() {
            let base = g * B;
            let (w0, w1, w2, w3, w4) =
                (w[base], w[base + 1], w[base + 2], w[base + 3], w[base + 4]);
            let (cur, next): (&[f64], &mut [f64]) = if cur_in_out {
                (&out_rm[..NN], &mut buf[..])
            } else {
                (&buf[..], &mut out_rm[..NN])
            };
            matmul_rm_dispatch(r5, cur, next, K, avx2);
            for idx in 0..NN {
                next[idx] += w1 * r1[idx] + w2 * r2[idx] + w3 * r3[idx] + w4 * r4[idx];
            }
            for i in 0..K {
                next[i * K + i] += w0;
            }
            cur_in_out = !cur_in_out;
        }
        if !cur_in_out {
            out_rm[..NN].copy_from_slice(&buf[..]);
        }
    }

    normalise_rows_rm(&mut out_rm[..NN], K);
    if s == 0 {
        return;
    }

    let mut cur_in_out = true;
    for _ in 0..s {
        let converged = if cur_in_out {
            rows_converged_rm(&out_rm[..NN], K)
        } else {
            rows_converged_rm(&buf[..], K)
        };
        if converged {
            break;
        }
        if cur_in_out {
            matmul_rm_dispatch(&out_rm[..NN], &out_rm[..NN], &mut buf[..], K, avx2);
            normalise_rows_rm(&mut buf[..], K);
        } else {
            matmul_rm_dispatch(&buf[..], &buf[..], &mut out_rm[..NN], K, avx2);
            normalise_rows_rm(&mut out_rm[..NN], K);
        }
        cur_in_out = !cur_in_out;
    }
    if !cur_in_out {
        out_rm[..NN].copy_from_slice(&buf[..]);
    }
}

#[inline]
fn eval_prepared_fixed<const K: usize, const NN: usize>(
    powers_flat: &[f64],
    plan: &UniformizationPlan,
    out_rm: &mut [f64],
    avx2: bool,
) {
    let powers: [&[f64]; 5] = [
        &powers_flat[0..NN],
        &powers_flat[NN..2 * NN],
        &powers_flat[2 * NN..3 * NN],
        &powers_flat[3 * NN..4 * NN],
        &powers_flat[4 * NN..5 * NN],
    ];
    let mut buf = [0.0f64; NN];
    eval_ps_and_square_fixed::<K, NN>(&powers, plan, out_rm, &mut buf, avx2);
}

/// Scratch-reusing dynamic kernel for `n > 8` (one allocation per call, zero inside loops).
fn expm_rate_rm_dyn(q_rm: &[f64], n: usize, mu: f64, h: f64, out_rm: &mut [f64]) {
    let nn = n * n;
    let plan = plan_uniformization(mu, h);
    let p_needed = plan.m.clamp(1, 5);

    let mut scratch = vec![0.0f64; (p_needed + 1) * nn];
    let (powers, buf) = scratch.split_at_mut(p_needed * nn);
    let inv_mu = 1.0 / mu;
    for idx in 0..nn {
        powers[idx] = q_rm[idx] * inv_mu;
    }
    for i in 0..n {
        powers[i * n + i] += 1.0;
    }
    let avx2 = has_avx2_fma();
    build_baby_powers(powers, n, p_needed, avx2);
    eval_ps_and_square(powers, n, &plan, out_rm, buf, avx2);
}

/// Computes `exp(Q h)` from row-major `q_rm` (`n x n`) into row-major `out_rm` (`n x n`).
/// Performs zero heap allocations for `n <= 8` at finite lags.
pub fn expm_rate_into(q_rm: &[f64], n: usize, h: f64, out_rm: &mut [f64]) {
    assert_eq!(q_rm.len(), n * n, "q_rm must have n * n entries");
    assert_eq!(out_rm.len(), n * n, "out_rm must have n * n entries");
    if n == 0 {
        return;
    }
    if h.is_nan() || q_rm.iter().any(|v| v.is_nan()) {
        out_rm.fill(f64::NAN);
        return;
    }
    if n == 1 {
        out_rm[0] = 1.0;
        return;
    }
    let mut mu = 0.0f64;
    for i in 0..n {
        mu = mu.max(q_rm[i * n + i].abs());
    }
    if mu == 0.0 || h == 0.0 {
        write_identity_rm(out_rm, n);
        return;
    }
    if n == 2 {
        expm_rate_2x2(q_rm[1], q_rm[2], h, out_rm);
        return;
    }
    if (h.is_infinite() && h.is_sign_positive()) || !(mu * h).is_finite() {
        if let Ok(pi) = gth_stationary_rm(q_rm, n) {
            for row in out_rm.chunks_exact_mut(n) {
                row.copy_from_slice(&pi);
            }
        } else {
            expm_rate_into(q_rm, n, 1e12 / mu, out_rm);
        }
        return;
    }
    match n {
        3 => expm_rate_rm_fixed::<3, 9>(q_rm, mu, h, out_rm),
        4 => expm_rate_rm_fixed::<4, 16>(q_rm, mu, h, out_rm),
        5 => expm_rate_rm_fixed::<5, 25>(q_rm, mu, h, out_rm),
        6 => expm_rate_rm_fixed::<6, 36>(q_rm, mu, h, out_rm),
        7 => expm_rate_rm_fixed::<7, 49>(q_rm, mu, h, out_rm),
        8 => expm_rate_rm_fixed::<8, 64>(q_rm, mu, h, out_rm),
        _ => expm_rate_rm_dyn(q_rm, n, mu, h, out_rm),
    }
}

/// Converts a row-major `n x n` slice into a column-major `Mat`.
#[inline]
pub(crate) fn rm_to_mat(rm: &[f64], n: usize) -> Mat {
    let mut m = Mat::zeros(n, n);
    let col = m.as_mut_slice();
    for j in 0..n {
        let dst = &mut col[j * n..(j + 1) * n];
        for i in 0..n {
            dst[i] = rm[i * n + j];
        }
    }
    m
}

/// Converts a column-major `n x n` `Mat` into a row-major slice.
#[inline]
pub(crate) fn mat_to_rm(m: &Mat, rm: &mut [f64]) {
    let n = m.nrows();
    let col = m.as_slice();
    for j in 0..n {
        let src = &col[j * n..(j + 1) * n];
        for i in 0..n {
            rm[i * n + j] = src[i];
        }
    }
}

/// Precomputed uniformization powers (`R^1..R^5`) for a generator `Q`, amortizing baby-step
/// multiplications across multi-lag evaluations (`~3 + s` matmuls per lag instead of `19 + s`).
#[derive(Clone, Debug)]
pub struct PreparedRate {
    n: usize,
    mu: f64,
    has_nan: bool,
    q01_q10: [f64; 2],
    powers: Vec<f64>,
}

impl PreparedRate {
    /// Builds a `PreparedRate` from a column-major generator matrix `Q`.
    pub fn from_rate_matrix(q: &Mat) -> Self {
        let n = q.nrows();
        assert_eq!(q.ncols(), n, "PreparedRate requires a square rate matrix");
        if n <= 8 {
            let mut q_rm = [0.0f64; 64];
            mat_to_rm(q, &mut q_rm[..n * n]);
            Self::from_row_major(&q_rm[..n * n], n)
        } else {
            let mut q_rm = vec![0.0f64; n * n];
            mat_to_rm(q, &mut q_rm);
            Self::from_row_major(&q_rm, n)
        }
    }

    /// Builds a `PreparedRate` from a row-major `n x n` generator slice.
    pub fn from_row_major(q_rm: &[f64], n: usize) -> Self {
        assert_eq!(q_rm.len(), n * n, "q_rm must have n * n entries");
        let has_nan = q_rm.iter().any(|v| v.is_nan());
        let mut mu = 0.0f64;
        for i in 0..n {
            mu = mu.max(q_rm[i * n + i].abs());
        }
        let q01_q10 = if n == 2 {
            [q_rm[1], q_rm[2]]
        } else {
            [0.0, 0.0]
        };
        let powers = if n >= 3 && !has_nan && mu > 0.0 {
            let nn = n * n;
            let mut powers = vec![0.0f64; 5 * nn];
            let inv_mu = 1.0 / mu;
            for idx in 0..nn {
                powers[idx] = q_rm[idx] * inv_mu;
            }
            for i in 0..n {
                powers[i * n + i] += 1.0;
            }
            let avx2 = has_avx2_fma();
            build_baby_powers(&mut powers, n, 5, avx2);
            powers
        } else {
            Vec::new()
        };
        Self {
            n,
            mu,
            has_nan,
            q01_q10,
            powers,
        }
    }

    #[inline]
    pub fn n(&self) -> usize {
        self.n
    }

    /// Evaluates `exp(Q h)` into row-major `out_rm` (`n x n`), reusing precomputed baby-step powers.
    pub fn eval_into(&self, h: f64, out_rm: &mut [f64]) {
        let n = self.n;
        assert_eq!(out_rm.len(), n * n, "out_rm must have n * n entries");
        if n == 0 {
            return;
        }
        if h.is_nan() || self.has_nan {
            out_rm.fill(f64::NAN);
            return;
        }
        if n == 1 {
            out_rm[0] = 1.0;
            return;
        }
        if self.mu == 0.0 || h == 0.0 {
            write_identity_rm(out_rm, n);
            return;
        }
        if n == 2 {
            expm_rate_2x2(self.q01_q10[0], self.q01_q10[1], h, out_rm);
            return;
        }
        let nn = n * n;
        if (h.is_infinite() && h.is_sign_positive()) || !(self.mu * h).is_finite() {
            // R = I + Q / mu shares the exact off-diagonal sparsity and stationary law of Q.
            if let Ok(pi) = gth_stationary_rm(&self.powers[..nn], n) {
                for row in out_rm.chunks_exact_mut(n) {
                    row.copy_from_slice(&pi);
                }
            } else {
                self.eval_into(1e12 / self.mu, out_rm);
            }
            return;
        }
        let plan = plan_uniformization(self.mu, h);
        let avx2 = has_avx2_fma();
        match n {
            3 => eval_prepared_fixed::<3, 9>(&self.powers, &plan, out_rm, avx2),
            4 => eval_prepared_fixed::<4, 16>(&self.powers, &plan, out_rm, avx2),
            5 => eval_prepared_fixed::<5, 25>(&self.powers, &plan, out_rm, avx2),
            6 => eval_prepared_fixed::<6, 36>(&self.powers, &plan, out_rm, avx2),
            7 => eval_prepared_fixed::<7, 49>(&self.powers, &plan, out_rm, avx2),
            8 => eval_prepared_fixed::<8, 64>(&self.powers, &plan, out_rm, avx2),
            _ => {
                let mut buf = vec![0.0f64; nn];
                eval_ps_and_square(&self.powers, n, &plan, out_rm, &mut buf, avx2);
            }
        }
    }

    /// Evaluates `exp(Q h)` and returns a column-major `Mat`.
    pub fn eval_mat(&self, h: f64) -> Mat {
        let n = self.n;
        if n == 0 {
            return Mat::zeros(0, 0);
        }
        if n <= 8 {
            let mut out_rm = [0.0f64; 64];
            self.eval_into(h, &mut out_rm[..n * n]);
            rm_to_mat(&out_rm[..n * n], n)
        } else {
            let mut out_rm = vec![0.0f64; n * n];
            self.eval_into(h, &mut out_rm);
            rm_to_mat(&out_rm, n)
        }
    }
}

/// `exp(Q h)` for a generator `Q`, `h >= 0`, by uniformization with scaling and squaring.
/// Every intermediate is non-negative, so the result is stochastic to rounding.
pub fn expm_rate(q: &Mat, h: f64) -> Mat {
    let n = q.nrows();
    if n == 0 {
        return Mat::zeros(0, 0);
    }
    if h.is_nan() || q.iter().any(|v| v.is_nan()) {
        return Mat::from_element(n, n, f64::NAN);
    }
    if n == 1 {
        return Mat::from_element(1, 1, 1.0);
    }
    if n == 2 {
        let mu = q[(0, 0)].abs().max(q[(1, 1)].abs());
        if mu == 0.0 || h == 0.0 {
            return Mat::identity(2, 2);
        }
        let mut out_rm = [0.0f64; 4];
        expm_rate_2x2(q[(0, 1)], q[(1, 0)], h, &mut out_rm);
        return Mat::from_column_slice(2, 2, &[out_rm[0], out_rm[2], out_rm[1], out_rm[3]]);
    }
    if n <= 8 {
        let mut q_rm = [0.0f64; 64];
        let mut out_rm = [0.0f64; 64];
        mat_to_rm(q, &mut q_rm[..n * n]);
        expm_rate_into(&q_rm[..n * n], n, h, &mut out_rm[..n * n]);
        rm_to_mat(&out_rm[..n * n], n)
    } else {
        let mut q_rm = vec![0.0f64; n * n];
        let mut out_rm = vec![0.0f64; n * n];
        mat_to_rm(q, &mut q_rm);
        expm_rate_into(&q_rm, n, h, &mut out_rm);
        rm_to_mat(&out_rm, n)
    }
}

/// General matrix exponential (nalgebra Pade, Higham 2005); a cross-check for `expm_rate`.
pub fn expm(a: &Mat) -> Mat {
    a.clone().exp()
}

fn norm1(a: &Mat) -> f64 {
    if a.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    a.column_iter()
        .map(|c| c.iter().map(|v| v.abs()).sum::<f64>())
        .fold(0.0, f64::max)
}

const NO_LOG: &str = "transition matrix has no real logarithm";

/// Principal logarithm of a stochastic matrix by inverse scaling and squaring
/// (Denman-Beavers square roots, then the Mercator series).
pub fn logm_stochastic(p: &Mat) -> Result<Mat> {
    let n = p.nrows();
    if n == 0 || p.ncols() != n {
        return invalid("logarithm needs a non-empty square matrix");
    }
    let id = Mat::identity(n, n);
    let mut x = p.clone();
    let mut s = 0;
    while norm1(&(&x - &id)) > 0.25 {
        if s == 64 {
            return convergence(NO_LOG);
        }
        let (mut y, mut z) = (x.clone(), id.clone());
        let mut converged = false;
        for _ in 0..100 {
            let (Some(yi), Some(zi)) = (y.clone().try_inverse(), z.clone().try_inverse()) else {
                return convergence(NO_LOG);
            };
            let y_next = (&y + zi) * 0.5;
            let z_next = (&z + yi) * 0.5;
            let change = norm1(&(&y_next - &y));
            y = y_next;
            z = z_next;
            if !y.iter().all(|v| v.is_finite()) {
                return convergence(NO_LOG);
            }
            if change < 1e-14 * norm1(&y) {
                converged = true;
                break;
            }
        }
        if !converged {
            return convergence(NO_LOG);
        }
        x = y;
        s += 1;
    }
    let e = &x - &id;
    let mut term = e.clone();
    let mut log = e.clone();
    for k in 2..400 {
        term = &term * &e;
        let piece = &term * (if k % 2 == 0 { -1.0 } else { 1.0 } / k as f64);
        log += &piece;
        if norm1(&piece) < 1e-17 {
            break;
        }
    }
    if log.iter().any(|v| !v.is_finite()) {
        return convergence(NO_LOG);
    }
    Ok(log * 2f64.powi(s))
}

#[inline]
fn sum_except(xs: &[f64], total: f64, skip: usize) -> f64 {
    if xs[skip] > 0.5 * total {
        let mut s = 0.0;
        for (j, &v) in xs.iter().enumerate() {
            if j != skip {
                s += v;
            }
        }
        s
    } else {
        total - xs[skip]
    }
}

/// Quasi-independence table with a structural-zero diagonal: `E_ij = a_i b_j` for `i != j`,
/// `E_ii = 0`, with margins `rows` and `cols`, by factored iterative proportional fitting.
pub fn quasi_independence(rows: &[f64], cols: &[f64], tol: f64, max_iter: usize) -> Result<Mat> {
    let m = rows.len();
    if cols.len() != m {
        return invalid(format!(
            "{} row margins but {} column margins",
            m,
            cols.len()
        ));
    }
    if let Some(v) = rows
        .iter()
        .chain(cols)
        .find(|v| !v.is_finite() || **v < 0.0)
    {
        return invalid(format!(
            "margins must be finite and non-negative, found {v}"
        ));
    }
    let total: f64 = rows.iter().sum();
    let col_total: f64 = cols.iter().sum();
    if (total - col_total).abs() > 1e-9 * total.max(col_total) {
        return invalid(format!(
            "row margins sum to {total} but column margins to {col_total}"
        ));
    }
    if total == 0.0 {
        return Ok(Mat::zeros(m, m));
    }
    if m == 2 {
        if (rows[0] - cols[1]).abs() <= tol * total && (rows[1] - cols[0]).abs() <= tol * total {
            let mut e = Mat::zeros(2, 2);
            e[(0, 1)] = rows[0];
            e[(1, 0)] = rows[1];
            return Ok(e);
        }
        return invalid(
            "with 2 categories the margins must satisfy rows[0] = cols[1] and rows[1] = cols[0]",
        );
    }

    let pos_rows = rows.iter().filter(|&&v| v > 0.0).count();
    let pos_cols = cols.iter().filter(|&&v| v > 0.0).count();
    for i in 0..m {
        if rows[i] > 0.0 && (pos_cols == 0 || (pos_cols == 1 && cols[i] > 0.0)) {
            return invalid(format!(
                "row margin {i} is positive but every allowed cell is empty"
            ));
        }
        if cols[i] > 0.0 && (pos_rows == 0 || (pos_rows == 1 && rows[i] > 0.0)) {
            return invalid(format!(
                "column margin {i} is positive but every allowed cell is empty"
            ));
        }
    }

    let tol_abs = tol * total;

    // For tiny m <= 4, run stack-allocated full-matrix IPF (zero heap allocs, < 1 us) to match
    // the exact floating-point trajectory of full-matrix IPF; for m > 4, use O(I * m + m^2)
    // factored IPF.
    if m <= 4 {
        let mut e = [0.0f64; 16];
        for i in 0..m {
            for j in 0..m {
                if i != j && rows[i] > 0.0 && cols[j] > 0.0 {
                    e[j * m + i] = 1.0;
                }
            }
        }
        for _ in 0..max_iter {
            for i in 0..m {
                let mut s = 0.0;
                for j in 0..m {
                    s += e[j * m + i];
                }
                if s > 0.0 {
                    let scale = rows[i] / s;
                    for j in 0..m {
                        e[j * m + i] *= scale;
                    }
                }
            }
            for j in 0..m {
                let col = &mut e[j * m..(j + 1) * m];
                let s: f64 = col.iter().sum();
                if s > 0.0 {
                    let scale = cols[j] / s;
                    for v in col.iter_mut() {
                        *v *= scale;
                    }
                }
            }
            let mut row_gap = 0.0f64;
            for i in 0..m {
                let mut s = 0.0;
                for j in 0..m {
                    s += e[j * m + i];
                }
                row_gap = row_gap.max((s - rows[i]).abs());
            }
            let mut col_gap = 0.0f64;
            for j in 0..m {
                let s: f64 = e[j * m..(j + 1) * m].iter().sum();
                col_gap = col_gap.max((s - cols[j]).abs());
            }
            if row_gap.max(col_gap) <= tol_abs {
                return Ok(Mat::from_column_slice(m, m, &e[..m * m]));
            }
        }
        return convergence(format!(
            "quasi-independence fitting did not converge in {max_iter} iterations"
        ));
    }

    let mut a: Vec<f64> = rows
        .iter()
        .map(|&r| if r > 0.0 { 1.0 } else { 0.0 })
        .collect();
    let mut b: Vec<f64> = cols
        .iter()
        .map(|&c| if c > 0.0 { 1.0 } else { 0.0 })
        .collect();

    for _ in 0..max_iter {
        let sb: f64 = b.iter().sum();
        for i in 0..m {
            if rows[i] > 0.0 {
                let denom = sum_except(&b, sb, i);
                if denom > 0.0 {
                    a[i] = rows[i] / denom;
                }
            }
        }
        let sa: f64 = a.iter().sum();
        for j in 0..m {
            if cols[j] > 0.0 {
                let denom = sum_except(&a, sa, j);
                if denom > 0.0 {
                    b[j] = cols[j] / denom;
                }
            }
        }
        let sb_after: f64 = b.iter().sum();
        let mut row_gap = 0.0f64;
        for i in 0..m {
            let row_sum = if a[i] > 0.0 {
                a[i] * sum_except(&b, sb_after, i)
            } else {
                0.0
            };
            row_gap = row_gap.max((row_sum - rows[i]).abs());
        }
        let mut col_gap = 0.0f64;
        for j in 0..m {
            let col_sum = if b[j] > 0.0 {
                b[j] * sum_except(&a, sa, j)
            } else {
                0.0
            };
            col_gap = col_gap.max((col_sum - cols[j]).abs());
        }
        if row_gap <= tol_abs && col_gap <= tol_abs {
            return Ok(Mat::from_fn(
                m,
                m,
                |i, j| {
                    if i == j { 0.0 } else { a[i] * b[j] }
                },
            ));
        }
        if sa > 0.0 && sb_after > 0.0 && (sa > 1e50 * sb_after || sb_after > 1e50 * sa) {
            let scale = (sa / sb_after).sqrt();
            let inv_scale = 1.0 / scale;
            for v in a.iter_mut() {
                *v *= inv_scale;
            }
            for v in b.iter_mut() {
                *v *= scale;
            }
        }
    }
    convergence(format!(
        "quasi-independence fit did not converge in {max_iter} iterations"
    ))
}

/// Fundamental matrix `(I - P + 1 pi^T)^-1`.
pub fn fundamental_matrix(p: &Mat, pi: &[f64]) -> Result<Mat> {
    let n = p.nrows();
    if p.ncols() != n || pi.len() != n {
        return invalid("fundamental matrix needs a square P and one probability per row");
    }
    let a = Mat::from_fn(n, n, |i, j| (i == j) as u8 as f64 - p[(i, j)] + pi[j]);
    match a.lu().try_inverse() {
        Some(z) => Ok(z),
        None => invalid("I - P + 1 pi^T is singular: the chain is reducible or pi is wrong"),
    }
}

/// Minimiser of `f` on `[a, b]` by golden-section search: `(x, f(x))`.
pub fn golden_section(f: impl Fn(f64) -> f64, a: f64, b: f64, tol: f64) -> (f64, f64) {
    let ratio = (5f64.sqrt() - 1.0) / 2.0;
    let (mut a, mut b) = (a.min(b), a.max(b));
    let mut c = b - ratio * (b - a);
    let mut d = a + ratio * (b - a);
    let (mut fc, mut fd) = (f(c), f(d));
    while b - a >= tol * (0.5 * (a + b).abs() + 1e-12) {
        if fc <= fd {
            b = d;
            d = c;
            fd = fc;
            c = b - ratio * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + ratio * (b - a);
            fd = f(d);
        }
        if b - a <= f64::EPSILON * (a.abs() + b.abs()) {
            break;
        }
    }
    let x = 0.5 * (a + b);
    (x, f(x))
}

/// Nelder-Mead simplex minimiser (reflection 1, expansion 2, contraction 0.5, shrink 0.5):
/// `(x, f(x), converged)`, where `converged` is false when it stopped on `max_eval` before the
/// simplex values met `tol`.
pub fn nelder_mead(
    f: impl Fn(&[f64]) -> f64,
    x0: &[f64],
    step: f64,
    tol: f64,
    max_eval: usize,
) -> (Vec<f64>, f64, bool) {
    let n = x0.len();
    let evals = std::cell::Cell::new(0usize);
    let eval = |x: &[f64]| {
        evals.set(evals.get() + 1);
        f(x)
    };
    if n == 0 {
        return (Vec::new(), eval(x0), true);
    }

    let mut coords = vec![0.0f64; (n + 1) * n];
    let mut order: Vec<(usize, f64)> = Vec::with_capacity(n + 1);

    coords[..n].copy_from_slice(x0);
    order.push((0, eval(&coords[..n])));
    for i in 0..n {
        let base = (i + 1) * n;
        coords[base..base + n].copy_from_slice(x0);
        coords[base + i] += step;
        let fv = eval(&coords[base..base + n]);
        order.push((i + 1, fv));
    }

    let mut scratch = vec![0.0f64; 3 * n];
    let (centroid, rest) = scratch.split_at_mut(n);
    let (trial, trial2) = rest.split_at_mut(n);
    let inv_n = 1.0 / n as f64;

    loop {
        order.sort_by(|a, b| a.1.total_cmp(&b.1));
        let (best_slot, best) = order[0];
        let (worst_slot, worst) = order[n];
        if worst - best <= tol * (best.abs() + 1e-12) {
            return (
                coords[best_slot * n..(best_slot + 1) * n].to_vec(),
                best,
                true,
            );
        }
        if evals.get() >= max_eval {
            return (
                coords[best_slot * n..(best_slot + 1) * n].to_vec(),
                best,
                false,
            );
        }

        centroid.fill(0.0);
        for &(slot, _) in &order[..n] {
            let v = &coords[slot * n..(slot + 1) * n];
            for d in 0..n {
                centroid[d] += v[d];
            }
        }
        for c in centroid.iter_mut() {
            *c *= inv_n;
        }

        let worst_v = &coords[worst_slot * n..(worst_slot + 1) * n];
        for d in 0..n {
            trial[d] = centroid[d] - (worst_v[d] - centroid[d]);
        }
        let fr = eval(trial);
        if fr < best {
            for d in 0..n {
                trial2[d] = centroid[d] - 2.0 * (worst_v[d] - centroid[d]);
            }
            let fe = eval(trial2);
            let dst = &mut coords[worst_slot * n..(worst_slot + 1) * n];
            if fe < fr {
                dst.copy_from_slice(trial2);
                order[n].1 = fe;
            } else {
                dst.copy_from_slice(trial);
                order[n].1 = fr;
            }
        } else if fr < order[n - 1].1 {
            coords[worst_slot * n..(worst_slot + 1) * n].copy_from_slice(trial);
            order[n].1 = fr;
        } else {
            let coef = if fr < worst { -0.5 } else { 0.5 };
            for d in 0..n {
                trial[d] = centroid[d] + coef * (worst_v[d] - centroid[d]);
            }
            let fc = eval(trial);
            if fc < worst.min(fr) {
                coords[worst_slot * n..(worst_slot + 1) * n].copy_from_slice(trial);
                order[n].1 = fc;
            } else {
                for i in 1..=n {
                    let slot = order[i].0;
                    for d in 0..n {
                        let b_val = coords[best_slot * n + d];
                        let s_val = coords[slot * n + d];
                        trial[d] = b_val + 0.5 * (s_val - b_val);
                    }
                    let fv = eval(trial);
                    coords[slot * n..(slot + 1) * n].copy_from_slice(trial);
                    order[i].1 = fv;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn exp_f64x4_matches_libm_across_range() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return;
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn eval4(xs: [f64; 4]) -> [f64; 4] {
            use std::arch::x86_64::*;
            let v = unsafe { _mm256_loadu_pd(xs.as_ptr()) };
            let r = unsafe { exp_f64x4_avx2(v) };
            let mut out = [0.0f64; 4];
            unsafe { _mm256_storeu_pd(out.as_mut_ptr(), r) };
            out
        }

        // Dense grid across [-710.0, 0.0] plus edge points.
        let mut pts = Vec::new();
        for i in 0..=7100 {
            pts.push(-710.0 + 0.1 * i as f64);
        }
        pts.extend_from_slice(&[
            -710.0,
            -709.0,
            -708.5,
            -708.396_418_532_264_1,
            -708.0,
            -100.0,
            -1.0,
            -0.346_573_590_279_972_64,
            -1e-12,
            0.0,
        ]);
        while pts.len() % 4 != 0 {
            pts.push(0.0);
        }
        for chunk in pts.chunks_exact(4) {
            let arr = [chunk[0], chunk[1], chunk[2], chunk[3]];
            let got = unsafe { eval4(arr) };
            for (&x, &y) in arr.iter().zip(&got) {
                let expected = x.exp();
                let rel_err = (y - expected).abs() / expected.max(1e-320);
                assert!(
                    rel_err < 1e-14,
                    "exp_f64x4({x}) = {y:e} vs {expected:e}, rel_err = {rel_err:e}"
                );
            }
        }
        // Underflow / -inf clamps cleanly to 0.0.
        let under = unsafe { eval4([-745.3, -1000.0, -1e100, f64::NEG_INFINITY]) };
        assert_eq!(under, [0.0; 4]);
    }

    #[test]
    fn logsumexp_simd_matches_scalar_reference() {
        for len in [0usize, 1, 2, 3, 7, 8, 9, 15, 16, 17, 33, 64] {
            let xs: Vec<f64> = (0..len).map(|i| -0.7 * i as f64 - 0.1).collect();
            let got = logsumexp(&xs);
            let got_no_nan = logsumexp_no_nan(&xs);
            let expected = if xs.is_empty() {
                f64::NEG_INFINITY
            } else {
                let m = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                m + xs.iter().map(|x| (x - m).exp()).sum::<f64>().ln()
            };
            if expected.is_infinite() {
                assert_eq!(got, expected);
                assert_eq!(got_no_nan, expected);
            } else {
                assert!(
                    (got - expected).abs() < 1e-13,
                    "len={len}: {got} vs {expected}"
                );
                assert!(
                    (got_no_nan - expected).abs() < 1e-13,
                    "len={len}: {got_no_nan} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn prepared_rate_and_expm_rate_into_match_expm_rate_all_sizes() {
        for k in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 12] {
            let mut q = Mat::zeros(k, k);
            if k > 1 {
                for i in 0..k {
                    let mut sum = 0.0;
                    for j in 0..k {
                        if i != j {
                            let v = 0.1 + 0.07 * ((i * 3 + j * 5) % 7) as f64;
                            q[(i, j)] = v;
                            sum += v;
                        }
                    }
                    q[(i, i)] = -sum;
                }
            }
            let prep = PreparedRate::from_rate_matrix(&q);
            let mut q_rm = vec![0.0; k * k];
            for i in 0..k {
                for j in 0..k {
                    q_rm[i * k + j] = q[(i, j)];
                }
            }
            for h in [0.0, 1e-6, 0.25, 1.5, 10.0, 1e6, f64::INFINITY] {
                let t_ref = expm_rate(&q, h);
                let t_prep = prep.eval_mat(h);
                let mut out_rm = vec![0.0; k * k];
                expm_rate_into(&q_rm, k, h, &mut out_rm);
                for i in 0..k {
                    for j in 0..k {
                        assert!(
                            (t_ref[(i, j)] - t_prep[(i, j)]).abs() < 1e-13,
                            "k={k} h={h} ({i},{j}): ref={} prep={}",
                            t_ref[(i, j)],
                            t_prep[(i, j)]
                        );
                        assert!(
                            (t_ref[(i, j)] - out_rm[i * k + j]).abs() < 1e-13,
                            "k={k} h={h} ({i},{j}): ref={} into={}",
                            t_ref[(i, j)],
                            out_rm[i * k + j]
                        );
                    }
                }
            }
            assert!(prep.eval_mat(f64::NAN).iter().all(|v| v.is_nan()));
        }

        // Reducible 3x3 generator at h = +inf (absorbing state 2).
        let q_red = Mat::from_row_slice(3, 3, &[-1.0, 0.5, 0.5, 0.5, -1.0, 0.5, 0.0, 0.0, 0.0]);
        let prep_red = PreparedRate::from_rate_matrix(&q_red);
        let t_inf = expm_rate(&q_red, f64::INFINITY);
        let t_prep_inf = prep_red.eval_mat(f64::INFINITY);
        for i in 0..3 {
            assert!((t_inf[(i, 2)] - 1.0).abs() < 1e-12);
            for j in 0..3 {
                assert!((t_inf[(i, j)] - t_prep_inf[(i, j)]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn quasi_independence_skewed_and_large() {
        // Skewed margins that exercise the `xs[skip] > 0.5 * total` cancellation guard.
        let rows = [49.0, 20.0, 15.0, 10.0, 6.0];
        let cols = [49.0, 20.0, 15.0, 10.0, 6.0];
        let e = quasi_independence(&rows, &cols, 1e-13, 10_000).unwrap();
        for i in 0..rows.len() {
            assert_eq!(e[(i, i)], 0.0);
            assert!((e.row(i).sum() - rows[i]).abs() < 1e-11);
            assert!((e.column(i).sum() - cols[i]).abs() < 1e-11);
        }
        // Larger M = 20 table.
        let m = 20usize;
        let r: Vec<f64> = (0..m).map(|i| 10.0 + (i as f64) * 1.3).collect();
        let c: Vec<f64> = (0..m).rev().map(|i| 10.0 + (i as f64) * 1.3).collect();
        let e20 = quasi_independence(&r, &c, 1e-13, 10_000).unwrap();
        let total: f64 = r.iter().sum();
        for i in 0..m {
            assert_eq!(e20[(i, i)], 0.0);
            assert!((e20.row(i).sum() - r[i]).abs() < 1e-12 * total);
            assert!((e20.column(i).sum() - c[i]).abs() < 1e-12 * total);
        }
    }

    #[test]
    fn gth_and_irreducibility_large_sizes() {
        for m in [1usize, 2, 8, 9, 16] {
            let mut p = Mat::zeros(m, m);
            if m == 1 {
                p[(0, 0)] = 1.0;
            } else {
                for i in 0..m {
                    p[(i, (i + 1) % m)] = 0.7;
                    p[(i, (i + m - 1) % m)] = 0.3;
                }
            }
            assert!(is_irreducible(&p));
            let pi = gth_stationary(&p).unwrap();
            let expected = 1.0 / m as f64;
            for &v in &pi {
                assert!((v - expected).abs() < 1e-12, "m={m}: {pi:?}");
            }
            if m >= 2 {
                // Make reducible by isolating state m - 1.
                for i in 0..m - 1 {
                    p[(i, m - 1)] = 0.0;
                }
                assert!(!is_irreducible(&p));
                assert!(gth_stationary(&p).is_err());
            }
        }
    }
}
