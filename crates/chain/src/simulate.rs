use rayon::prelude::*;
use transiograms_core::error::check_positive;
use transiograms_core::rng::RowCdf;
use transiograms_core::{Code, Mat, RateMatrix, Result, Stream, TransitionMatrix, invalid, memory};

use crate::fit::{Kind, MarkovChain, stochastic};

/// Hard intervals as positions along the direction.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Hard {
    pub from: Vec<f64>,
    pub to: Vec<f64>,
    pub codes: Vec<Code>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Start {
    Stationary,
    Code(Code),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Target {
    Steps(usize),
    Beds(usize),
    Length(f64),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Simulated {
    Codes(Vec<Vec<Code>>),
    Beds(Vec<(Vec<f64>, Vec<f64>, Vec<Code>)>),
}

fn check_hard(hard: &Hard, k: usize, lo: f64, hi: f64) -> Result<()> {
    let n = hard.codes.len();
    if hard.from.len() != n || hard.to.len() != n {
        return invalid(format!(
            "hard from, to and codes must have the same length, got {}, {} and {n}",
            hard.from.len(),
            hard.to.len()
        ));
    }
    for i in 0..n {
        let (a, b, c) = (hard.from[i], hard.to[i], hard.codes[i]);
        if c as usize >= k {
            return invalid(format!(
                "hard code {c} at row {i} is not one of {k} categories"
            ));
        }
        if !(a.is_finite() && b.is_finite() && a <= b && a >= lo - 1e-9 && b <= hi + 1e-9) {
            return invalid(format!(
                "hard interval {i} = [{a}, {b}] must satisfy {lo} <= from <= to <= {hi}"
            ));
        }
        if i > 0 && a < hard.to[i - 1] {
            return invalid(format!(
                "hard intervals must be sorted and non-overlapping: row {i} starts at {a} before row {} ends at {}",
                i - 1,
                hard.to[i - 1]
            ));
        }
    }
    Ok(())
}

/// Validates `Start::Code` against `k` and any hard condition already at position 0.
/// Returns `Some(code)` when the caller should prepend a condition at position 0.
fn start_code_at_zero(start: Start, k: usize, at_zero: Option<usize>) -> Result<Option<usize>> {
    let Start::Code(c) = start else {
        return Ok(None);
    };
    let c = c as usize;
    if c >= k {
        return invalid(format!("start code {c} is not one of {k} categories"));
    }
    match at_zero {
        Some(d) if d != c => invalid(format!(
            "start code {c} disagrees with the hard code {d} at position 0"
        )),
        Some(_) => Ok(None),
        None => Ok(Some(c)),
    }
}

/// Sorted `(index, code)` conditions on positions `0..len`.
fn frozen(hard: &Hard, start: Start, k: usize, len: usize) -> Result<Vec<(usize, usize)>> {
    check_hard(hard, k, 0.0, (len - 1) as f64)?;
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (i, &code) in hard.codes.iter().enumerate() {
        let c = code as usize;
        let a = (hard.from[i] - 1e-9).ceil().max(0.0) as usize;
        let b = ((hard.to[i] + 1e-9).floor() as usize).min(len - 1);
        if a > b {
            return invalid(format!(
                "hard interval {i} = [{}, {}] covers no position",
                hard.from[i], hard.to[i]
            ));
        }
        for t in a..=b {
            match out.last() {
                Some(&(u, prev)) if u == t && prev != c => {
                    return invalid(format!(
                        "hard intervals give position {t} two codes, {prev} and {c}"
                    ));
                }
                Some(&(u, _)) if u == t => {}
                _ => out.push((t, c)),
            }
        }
    }
    let at_zero = out.first().and_then(|&(t, d)| (t == 0).then_some(d));
    if let Some(c) = start_code_at_zero(start, k, at_zero)? {
        out.insert(0, (0, c));
    }
    Ok(out)
}

fn to_row_major(m: &Mat) -> Vec<f64> {
    let (nrows, ncols) = m.shape();
    let mut out = Vec::with_capacity(nrows * ncols);
    for i in 0..nrows {
        for j in 0..ncols {
            out.push(m[(i, j)]);
        }
    }
    out
}

/// Columns `P^r e_b` for `r = 0..=n`, `k` entries per power in one buffer. Once a column is
/// constant (relative spread <= 1e-15) every later power equals it, so the cache stops there and
/// `get` reuses the last one (chain.md section 9).
struct Columns {
    k: usize,
    len: usize,
    data: Vec<f64>,
}

impl Columns {
    #[cfg(test)]
    fn new(p: &Mat, b: usize, n: usize) -> Self {
        Self::from_row_major(&to_row_major(p), p.nrows(), b, n)
    }

    fn from_row_major(p_rm: &[f64], k: usize, b: usize, n: usize) -> Self {
        let mut data = Vec::with_capacity((n.min(64) + 1) * k);
        data.resize(k, 0.0);
        data[b] = 1.0;
        let mut len = 1usize;
        for r in 0..n {
            let base = r * k;
            let (lo, hi) = data[base..base + k]
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
                    (a.min(v), b.max(v))
                });
            if hi - lo <= 1e-15 * hi {
                break;
            }
            data.resize(base + 2 * k, 0.0);
            let (head, next) = data.split_at_mut(base + k);
            let prev = &head[base..base + k];
            for i in 0..k {
                let row = &p_rm[i * k..(i + 1) * k];
                let mut s = 0.0;
                for j in 0..k {
                    s += row[j] * prev[j];
                }
                next[i] = s;
            }
            len += 1;
        }
        Self { k, len, data }
    }

    #[inline]
    fn get(&self, r: usize) -> &[f64] {
        let r = r.min(self.len - 1);
        &self.data[r * self.k..(r + 1) * self.k]
    }
}

/// `P(x_{t+1} = j | x_t = i, x_n = b) = P_ij (P^(n-t-1))_jb / (P^(n-t))_ib` (unnormalised).
#[cfg(test)]
fn bridge_weights(
    p: &Mat,
    cols: &Columns,
    i: usize,
    remaining: usize,
) -> impl Iterator<Item = f64> + Clone {
    let c = cols.get(remaining - 1);
    (0..p.nrows()).map(move |j| p[(i, j)] * c[j])
}

#[inline]
fn draw_from_weights(weights: &[f64], total: f64, st: &mut Stream) -> usize {
    assert!(
        total.is_finite() && total > 0.0,
        "categorical weights must have a finite positive sum"
    );
    let target = st.uniform() * total;
    let mut cumulative = 0.0;
    let mut last = 0;
    for (i, &w) in weights.iter().enumerate() {
        if w <= 0.0 {
            continue;
        }
        cumulative += w;
        last = i;
        if cumulative > target {
            return i;
        }
    }
    last
}

/// Samples `j` with unnormalised weight `p_row[j] * col[j]` in a single pass, matching
/// `Stream::categorical_iter` bit-for-bit without heap allocations for `k <= 8`.
#[inline]
fn draw_bridge_step(p_row: &[f64], col: &[f64], scratch: &mut Vec<f64>, st: &mut Stream) -> usize {
    let k = p_row.len();
    if k <= 8 {
        let mut w = [0.0f64; 8];
        let mut total = 0.0;
        for j in 0..k {
            let v = p_row[j] * col[j];
            assert!(
                v >= 0.0,
                "categorical weights must be finite and non-negative, got {v}"
            );
            w[j] = v;
            total += v;
        }
        draw_from_weights(&w[..k], total, st)
    } else {
        scratch.resize(k, 0.0);
        let mut total = 0.0;
        for j in 0..k {
            let v = p_row[j] * col[j];
            assert!(
                v >= 0.0,
                "categorical weights must be finite and non-negative, got {v}"
            );
            scratch[j] = v;
            total += v;
        }
        draw_from_weights(&scratch[..k], total, st)
    }
}

struct Discrete<'a> {
    k: usize,
    p_rm: Vec<f64>,
    p_cdf: RowCdf,
    pi: &'a [f64],
    reversed_cdf: Option<RowCdf>,
    frozen: Vec<(usize, usize)>,
    bridges: Vec<Columns>,
    len: usize,
}

impl<'a> Discrete<'a> {
    fn new(
        p: &'a TransitionMatrix,
        pi: &'a [f64],
        frozen: Vec<(usize, usize)>,
        len: usize,
    ) -> Result<Self> {
        let k = p.k();
        let bytes = frozen.windows(2).try_fold(0u64, |acc, w| {
            let gap = (w[1].0 - w[0].0) as u64;
            acc.checked_add(memory::product(&[gap.checked_add(1)?, k as u64, 8])?)
        });
        memory::check_opt(bytes, None, "bridge probabilities")?;
        let p_rm = to_row_major(p.matrix());
        let p_cdf = RowCdf::from_matrix(p.matrix());
        let bridges = frozen
            .windows(2)
            .map(|w| {
                let ((t0, a), (t1, b)) = (w[0], w[1]);
                let cols = Columns::from_row_major(&p_rm, k, b, t1 - t0);
                if cols.get(t1 - t0)[a] <= 0.0 {
                    return invalid(format!(
                        "hard data at positions {t0} and {t1} are impossible under the chain"
                    ));
                }
                Ok(cols)
            })
            .collect::<Result<Vec<_>>>()?;
        let reversed_cdf = match frozen.first() {
            Some(&(t, _)) if t > 0 => Some(RowCdf::from_matrix(p.reversed(pi)?.matrix())),
            _ => None,
        };
        Ok(Self {
            k,
            p_rm,
            p_cdf,
            pi,
            reversed_cdf,
            frozen,
            bridges,
            len,
        })
    }

    fn draw(&self, start: Start, scratch: &mut Vec<f64>, st: &mut Stream) -> Vec<Code> {
        let mut x: Vec<Code> = vec![0; self.len];
        let Some(&(f0, c0)) = self.frozen.first() else {
            x[0] = match start {
                Start::Code(c) => c,
                Start::Stationary => st.categorical(self.pi) as Code,
            };
            for t in 1..self.len {
                x[t] = self
                    .p_cdf
                    .draw(x[t - 1] as usize, st)
                    .expect("stochastic row") as Code;
            }
            return x;
        };
        x[f0] = c0 as Code;
        if let Some(r_cdf) = &self.reversed_cdf {
            for t in (0..f0).rev() {
                x[t] = r_cdf
                    .draw(x[t + 1] as usize, st)
                    .expect("stochastic reversed row") as Code;
            }
        }
        let k = self.k;
        for (w, cols) in self.frozen.windows(2).zip(&self.bridges) {
            let (t0, t1) = (w[0].0, w[1].0);
            for t in t0..t1 {
                let cur = x[t] as usize;
                x[t + 1] = draw_bridge_step(
                    &self.p_rm[cur * k..(cur + 1) * k],
                    cols.get(t1 - t - 1),
                    scratch,
                    st,
                ) as Code;
            }
        }
        let last = self.frozen.last().unwrap().0;
        for t in (last + 1)..self.len {
            x[t] = self
                .p_cdf
                .draw(x[t - 1] as usize, st)
                .expect("stochastic row") as Code;
        }
        x
    }
}

struct BedBuilder {
    from: Vec<f64>,
    to: Vec<f64>,
    codes: Vec<Code>,
}

impl BedBuilder {
    fn with_capacity(cap: usize) -> Self {
        Self {
            from: Vec::with_capacity(cap),
            to: Vec::with_capacity(cap),
            codes: Vec::with_capacity(cap),
        }
    }

    #[inline]
    fn push(&mut self, a: f64, b: f64, c: usize) {
        if b <= a {
            return;
        }
        let code = c as Code;
        if self.codes.last() == Some(&code) {
            *self.to.last_mut().unwrap() = b;
        } else {
            self.from.push(a);
            self.to.push(b);
            self.codes.push(code);
        }
    }

    fn into_tuple(self) -> (Vec<f64>, Vec<f64>, Vec<Code>) {
        (self.from, self.to, self.codes)
    }
}

/// Gillespie from `x` over `[0, duration)`, written directly into `out` shifted by `offset`.
fn gillespie_into(
    mean_lengths: &[f64],
    pi_cdf: &RowCdf,
    mut x: usize,
    offset: f64,
    duration: f64,
    out: &mut BedBuilder,
    st: &mut Stream,
) {
    let mut t = 0.0;
    while t < duration {
        let end = (t + st.exponential() * mean_lengths[x]).min(duration);
        out.push(offset + t, offset + end, x);
        t = end;
        if t < duration {
            x = pi_cdf.draw(x, st).expect("stochastic embedded row");
        }
    }
}

const MAX_PRECOMPUTED_GUARD: usize = 10_000;

struct Bridge {
    a: usize,
    from: f64,
    to: f64,
    length: f64,
    mt: f64,
    inv_tab: f64,
    guard: usize,
    cols: Columns,
    n_cdf: Option<Vec<f64>>,
}

impl Bridge {
    fn new(
        q: &RateMatrix,
        mu: f64,
        unif_rm: &[f64],
        a: usize,
        b: usize,
        from: f64,
        to: f64,
    ) -> Result<Self> {
        let length = to - from;
        let tab = q.transition(length).matrix()[(a, b)];
        if tab <= 0.0 {
            return invalid(format!(
                "hard data at positions {from} and {to} are impossible under the chain"
            ));
        }
        let mt = mu * length;
        let inv_tab = 1.0 / tab;
        if mt == 0.0 {
            let cols = Columns::from_row_major(unif_rm, q.k(), b, 0);
            return Ok(Self {
                a,
                from,
                to,
                length,
                mt,
                inv_tab,
                guard: 0,
                cols,
                n_cdf: None,
            });
        }
        let guard = (mt + 20.0 * mt.sqrt() + 100.0) as usize;
        let cols = Columns::from_row_major(unif_rm, q.k(), b, guard);
        let n_cdf = if guard <= MAX_PRECOMPUTED_GUARD {
            let mut cdf = Vec::with_capacity(guard + 1);
            let mut cum = 0.0;
            if mt < 700.0 {
                let mut w = (-mt).exp();
                for n in 0..=guard {
                    if n > 0 {
                        w *= mt / n as f64;
                    }
                    cum += w * cols.get(n)[a] * inv_tab;
                    cdf.push(cum);
                    if cum >= 1.0 {
                        break;
                    }
                }
            } else {
                let ln_mt = mt.ln();
                let mut lw = -mt;
                for n in 0..=guard {
                    if n > 0 {
                        lw += ln_mt - (n as f64).ln();
                    }
                    if lw > -745.0 {
                        cum += lw.exp() * cols.get(n)[a] * inv_tab;
                    }
                    cdf.push(cum);
                    if cum >= 1.0 {
                        break;
                    }
                }
            }
            Some(cdf)
        } else {
            None
        };
        Ok(Self {
            a,
            from,
            to,
            length,
            mt,
            inv_tab,
            guard,
            cols,
            n_cdf,
        })
    }

    #[inline]
    fn sample_n(&self, u: f64) -> usize {
        if let Some(cdf) = &self.n_cdf {
            let idx = cdf.partition_point(|&c| c <= u);
            return idx.min(cdf.len() - 1);
        }
        let mut cum = 0.0;
        if self.mt < 700.0 {
            let mut w = (-self.mt).exp();
            for n in 0..=self.guard {
                if n > 0 {
                    w *= self.mt / n as f64;
                }
                cum += w * self.cols.get(n)[self.a] * self.inv_tab;
                if cum > u || n == self.guard {
                    return n;
                }
            }
        } else {
            let ln_mt = self.mt.ln();
            let mut lw = -self.mt;
            for n in 0..=self.guard {
                if n > 0 {
                    lw += ln_mt - (n as f64).ln();
                }
                if lw > -745.0 {
                    cum += lw.exp() * self.cols.get(n)[self.a] * self.inv_tab;
                }
                if cum > u || n == self.guard {
                    return n;
                }
            }
        }
        self.guard
    }

    /// Hobolth and Stone (2009) uniformization sampler.
    fn draw(
        &self,
        unif_rm: &[f64],
        k: usize,
        out: &mut BedBuilder,
        times: &mut Vec<f64>,
        scratch: &mut Vec<f64>,
        st: &mut Stream,
    ) {
        if self.mt == 0.0 {
            if self.length > 0.0 {
                out.push(self.from, self.to, self.a);
            }
            return;
        }
        let u = st.uniform();
        let n = self.sample_n(u);
        times.clear();
        times.reserve(n);
        for _ in 0..n {
            times.push(self.from + st.uniform() * self.length);
        }
        times.sort_unstable_by(f64::total_cmp);
        let (mut x, mut left) = (self.a, self.from);
        for (idx, &t) in times.iter().enumerate() {
            let next = draw_bridge_step(
                &unif_rm[x * k..(x + 1) * k],
                self.cols.get(n - idx - 1),
                scratch,
                st,
            );
            if next != x {
                out.push(left, t, x);
                (left, x) = (t, next);
            }
        }
        out.push(left, self.to, x);
    }
}

struct LengthScratch {
    times: Vec<f64>,
    weights: Vec<f64>,
    rev_beds: Vec<(f64, f64, usize)>,
}

impl LengthScratch {
    fn new() -> Self {
        Self {
            times: Vec::new(),
            weights: Vec::new(),
            rev_beds: Vec::new(),
        }
    }
}

impl MarkovChain {
    /// Realization `r` draws from `Stream::new(seed, &[r])`.
    pub fn simulate(
        &self,
        target: Target,
        hard: &Hard,
        start: Start,
        n: usize,
        seed: u64,
    ) -> Result<Simulated> {
        let k = self.k();
        match target {
            Target::Steps(len) | Target::Beds(len) => {
                if len == 0 {
                    return invalid("give at least 1 step or bed to simulate");
                }
                let pi = match target {
                    Target::Steps(_) => {
                        if !matches!(self.kind, Kind::Fixed { .. }) {
                            return invalid("simulating steps needs a fixed chain");
                        }
                        &self.proportions
                    }
                    _ => {
                        if !self.transition.is_embedded() {
                            return invalid(
                                "simulating beds needs an embedded transition matrix (zero diagonal)",
                            );
                        }
                        &self.bed_frequencies
                    }
                };
                let frozen_bytes = if hard.codes.is_empty() { 0 } else { 16 };
                let needed = (n as u64)
                    .checked_add(1)
                    .and_then(|rows| memory::product(&[len as u64, 4, rows]))
                    .and_then(|codes| {
                        memory::sum(&[codes, memory::product(&[len as u64, frozen_bytes])?])
                    });
                memory::check_opt(needed, None, "simulated codes")?;
                let sim = Discrete::new(&self.transition, pi, frozen(hard, start, k, len)?, len)?;
                let out = (0..n)
                    .into_par_iter()
                    .map_init(Vec::new, |scratch, r| {
                        sim.draw(start, scratch, &mut Stream::new(seed, &[r as u64]))
                    })
                    .collect();
                Ok(Simulated::Codes(out))
            }
            Target::Length(length) => self.simulate_length(length, hard, start, n, seed),
        }
    }

    fn simulate_length(
        &self,
        length: f64,
        hard: &Hard,
        start: Start,
        n: usize,
        seed: u64,
    ) -> Result<Simulated> {
        let Some(q) = &self.generator else {
            return invalid("simulating a length needs a chain with a generator");
        };
        let k = self.k();
        check_positive(length, "length")?;
        check_hard(hard, k, 0.0, length)?;
        for i in 1..hard.codes.len() {
            let point = hard.from[i] == hard.to[i] || hard.from[i - 1] == hard.to[i - 1];
            if point && hard.from[i] == hard.to[i - 1] && hard.codes[i] != hard.codes[i - 1] {
                return invalid(format!(
                    "hard data give position {} two codes, {} and {}",
                    hard.from[i],
                    hard.codes[i - 1],
                    hard.codes[i]
                ));
            }
        }
        let qm = q.matrix();
        let mu = (0..k).map(|j| -qm[(j, j)]).fold(0.0, f64::max);
        let jumps =
            mu * length + 10.0 * (mu * length).sqrt() + 10.0 + 2.0 * hard.codes.len() as f64;
        // Per realization a jump costs a Gillespie or bridge bed (24 bytes, held twice) and an
        // output bed (20 bytes); one bridge holds its N times and at most N + 1 cached columns.
        let needed = n as f64 * jumps * 68.0 + jumps * 8.0 * (k as f64 + 2.0);
        let bytes = (needed.is_finite() && needed < u64::MAX as f64).then_some(needed as u64);
        memory::check_opt(bytes, None, "simulated beds")?;
        let mut cond: Vec<(f64, f64, usize)> = (0..hard.codes.len())
            .map(|i| {
                (
                    hard.from[i].max(0.0),
                    hard.to[i].min(length),
                    hard.codes[i] as usize,
                )
            })
            .collect();
        let at_zero = cond.first().and_then(|&(f, _, d)| (f <= 0.0).then_some(d));
        if let Some(c) = start_code_at_zero(start, k, at_zero)? {
            cond.insert(0, (0.0, 0.0, c));
        }
        let pi = stochastic(q.embedded().matrix().clone())?;
        let p = q.stationary()?;
        let rev = q.reversed(&p);
        let rpi = stochastic(rev.embedded().matrix().clone())?;
        let mean_lengths: Vec<f64> = (0..k).map(|x| -1.0 / qm[(x, x)]).collect();
        let rev_mean_lengths: Vec<f64> = (0..k).map(|x| -1.0 / rev.matrix()[(x, x)]).collect();
        let pi_cdf = RowCdf::from_matrix(pi.matrix());
        let rpi_cdf = RowCdf::from_matrix(rpi.matrix());
        let unif = Mat::identity(k, k) + qm / mu;
        let unif_rm = to_row_major(&unif);
        let bridges: Vec<Bridge> = cond
            .windows(2)
            .filter(|w| w[1].0 > w[0].1)
            .map(|w| Bridge::new(q, mu, &unif_rm, w[0].2, w[1].2, w[0].1, w[1].0))
            .collect::<Result<_>>()?;
        let mean_rate: f64 = (0..k).map(|j| p[j] * (-qm[(j, j)])).sum();
        let est_cap = ((length * mean_rate).ceil() as usize)
            .saturating_add(cond.len() + 4)
            .min(65_536);
        let out = (0..n)
            .into_par_iter()
            .map_init(LengthScratch::new, |sc, r| {
                let mut st = Stream::new(seed, &[r as u64]);
                let mut beds = BedBuilder::with_capacity(est_cap);
                let Some(&(f0, _, c0)) = cond.first() else {
                    let x0 = st.categorical(&p);
                    gillespie_into(&mean_lengths, &pi_cdf, x0, 0.0, length, &mut beds, &mut st);
                    return beds.into_tuple();
                };
                if f0 > 0.0 {
                    sc.rev_beds.clear();
                    let (mut t, mut x) = (0.0, c0);
                    while t < f0 {
                        let end = (t + st.exponential() * rev_mean_lengths[x]).min(f0);
                        sc.rev_beds.push((t, end, x));
                        t = end;
                        if t < f0 {
                            x = rpi_cdf
                                .draw(x, &mut st)
                                .expect("stochastic reversed embedded row");
                        }
                    }
                    for &(a, b, c) in sc.rev_beds.iter().rev() {
                        beds.push(f0 - b, f0 - a, c);
                    }
                }
                let mut bridge = bridges.iter();
                for (i, &(a, b, c)) in cond.iter().enumerate() {
                    beds.push(a, b, c);
                    if let Some(&(next, _, _)) = cond.get(i + 1)
                        && next > b
                    {
                        bridge.next().unwrap().draw(
                            &unif_rm,
                            k,
                            &mut beds,
                            &mut sc.times,
                            &mut sc.weights,
                            &mut st,
                        );
                    }
                }
                let (_, last, cl) = *cond.last().unwrap();
                if last < length {
                    gillespie_into(
                        &mean_lengths,
                        &pi_cdf,
                        cl,
                        last,
                        length - last,
                        &mut beds,
                        &mut st,
                    );
                }
                beds.into_tuple()
            })
            .collect();
        Ok(Simulated::Beds(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bridge_path_probabilities_match_exhaustive_enumeration() {
        let p = Mat::from_row_slice(3, 3, &[0.2, 0.5, 0.3, 0.6, 0.1, 0.3, 0.25, 0.25, 0.5]);
        let (a, b, n) = (0usize, 2usize, 6usize);
        let cols = Columns::new(&p, b, n);
        let pn = TransitionMatrix::new(p.clone()).unwrap().power(n as u64)[(a, b)];
        assert!((cols.get(n)[a] - pn).abs() < 1e-15);
        let mut total = 0.0;
        for idx in 0..3usize.pow(5) {
            let mut x = vec![a];
            x.extend((0..5).rev().map(|d| idx / 3usize.pow(d) % 3));
            x.push(b);
            let exact: f64 = x.windows(2).map(|w| p[(w[0], w[1])]).product::<f64>() / pn;
            let sampler: f64 = (0..n)
                .map(|t| {
                    let w: Vec<f64> = bridge_weights(&p, &cols, x[t], n - t).collect();
                    w[x[t + 1]] / w.iter().sum::<f64>()
                })
                .product();
            assert!((sampler - exact).abs() < 1e-12, "path {x:?}");
            total += sampler;
        }
        assert!((total - 1.0).abs() < 1e-12);
    }

    #[test]
    fn bridge_columns_stop_at_convergence_and_match_powers() {
        let p = Mat::from_row_slice(2, 2, &[0.9, 0.1, 0.2, 0.8]);
        let cols = Columns::new(&p, 1, 1_000_000);
        assert!(cols.data.len() <= 2 * 200, "{} entries", cols.data.len());
        for r in [0, 1, 7, 60, 150, 5_000, 1_000_000] {
            for i in 0..2 {
                let exact = 1.0 / 3.0 + ((i == 1) as u8 as f64 - 1.0 / 3.0) * 0.7f64.powi(r);
                assert!((cols.get(r as usize)[i] - exact).abs() < 1e-14, "r = {r}");
            }
        }
        let flip = Mat::from_row_slice(2, 2, &[0.0, 1.0, 1.0, 0.0]);
        let cols = Columns::new(&flip, 0, 9);
        assert_eq!(cols.data.len(), 2 * 10);
        assert_eq!(
            (cols.get(9), cols.get(8)),
            (&[0.0, 1.0][..], &[1.0, 0.0][..])
        );
    }

    #[test]
    fn bridge_large_mt_and_streaming_fallback() {
        let q = RateMatrix::new(Mat::from_row_slice(
            3,
            3,
            &[-1.0, 0.6, 0.4, 0.5, -1.0, 0.5, 0.3, 0.7, -1.0],
        ))
        .unwrap();
        let mu = 1.0;
        let unif = Mat::identity(3, 3) + q.matrix() / mu;
        let unif_rm = to_row_major(&unif);

        // mt = 800.0 -> mt >= 700.0 (log recurrence) and guard <= 10_000 (precomputed n_cdf).
        let b_log = Bridge::new(&q, mu, &unif_rm, 0, 2, 0.0, 800.0).unwrap();
        assert!(b_log.n_cdf.is_some());
        let mut out = BedBuilder::with_capacity(1024);
        let (mut times, mut scratch) = (Vec::new(), Vec::new());
        let mut st = Stream::new(42, &[0]);
        b_log.draw(&unif_rm, 3, &mut out, &mut times, &mut scratch, &mut st);
        let (from, to, codes) = out.into_tuple();
        assert_eq!(from[0], 0.0);
        assert_eq!(*to.last().unwrap(), 800.0);
        assert_eq!(codes[0], 0);
        assert_eq!(*codes.last().unwrap(), 2);

        // mt = 10_500.0 -> guard > 10_000 (streaming Poisson fallback, n_cdf is None).
        let b_stream = Bridge::new(&q, mu, &unif_rm, 1, 0, 0.0, 10_500.0).unwrap();
        assert!(b_stream.n_cdf.is_none());
        let mut out = BedBuilder::with_capacity(16_384);
        let mut st = Stream::new(42, &[1]);
        b_stream.draw(&unif_rm, 3, &mut out, &mut times, &mut scratch, &mut st);
        let (from, to, codes) = out.into_tuple();
        assert_eq!(from[0], 0.0);
        assert_eq!(*to.last().unwrap(), 10_500.0);
        assert_eq!(codes[0], 1);
        assert_eq!(*codes.last().unwrap(), 0);
    }

    #[test]
    fn bridge_works_for_more_than_eight_categories() {
        let k = 10;
        let p = Mat::from_fn(k, k, |i, j| if i == j { 0.4 } else { 0.6 / (k - 1) as f64 });
        let tm = TransitionMatrix::new(p).unwrap();
        let chain = MarkovChain::from_transition(
            tm,
            Kind::Fixed { step: 1.0 },
            None,
            transiograms_core::Direction::Up,
        )
        .unwrap();
        let hard = Hard {
            from: vec![0.0, 15.0],
            to: vec![0.0, 15.0],
            codes: vec![0, 9],
        };
        let Simulated::Codes(paths) = chain
            .simulate(Target::Steps(16), &hard, Start::Stationary, 16, 99)
            .unwrap()
        else {
            panic!("expected codes");
        };
        for path in paths {
            assert_eq!(path[0], 0);
            assert_eq!(path[15], 9);
            assert!(path.iter().all(|&c| (c as usize) < k));
        }
    }
}
