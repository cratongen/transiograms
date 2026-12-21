use rayon::prelude::*;
use transiograms_core::error::check_positive;
use transiograms_core::special::ln_gamma;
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

/// Columns `P^r e_b` for `r = 0..=n`, `k` entries per power in one buffer. Once a column is
/// constant (relative spread <= 1e-15) every later power equals it, so the cache stops there and
/// `get` reuses the last one (chain.md section 9).
struct Columns {
    k: usize,
    data: Vec<f64>,
}

impl Columns {
    fn new(p: &Mat, b: usize, n: usize) -> Self {
        let k = p.nrows();
        let mut data = vec![0.0; k];
        data[b] = 1.0;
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
            for i in 0..k {
                let s = (0..k).map(|j| p[(i, j)] * data[base + j]).sum();
                data.push(s);
            }
        }
        Self { k, data }
    }

    fn get(&self, r: usize) -> &[f64] {
        let r = r.min(self.data.len() / self.k - 1);
        &self.data[r * self.k..(r + 1) * self.k]
    }
}

/// `P(x_{t+1} = j | x_t = i, x_n = b) = P_ij (P^(n-t-1))_jb / (P^(n-t))_ib` (unnormalised).
fn bridge_weights(
    p: &Mat,
    cols: &Columns,
    i: usize,
    remaining: usize,
) -> impl Iterator<Item = f64> + Clone {
    let c = cols.get(remaining - 1);
    (0..p.nrows()).map(move |j| p[(i, j)] * c[j])
}

struct Discrete<'a> {
    p: &'a Mat,
    pi: &'a [f64],
    reversed: Option<Mat>,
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
        let bridges = frozen
            .windows(2)
            .map(|w| {
                let ((t0, a), (t1, b)) = (w[0], w[1]);
                let cols = Columns::new(p.matrix(), b, t1 - t0);
                if cols.get(t1 - t0)[a] <= 0.0 {
                    return invalid(format!(
                        "hard data at positions {t0} and {t1} are impossible under the chain"
                    ));
                }
                Ok(cols)
            })
            .collect::<Result<Vec<_>>>()?;
        let reversed = match frozen.first() {
            Some(&(t, _)) if t > 0 => Some(p.reversed(pi)?.matrix().clone()),
            _ => None,
        };
        Ok(Self {
            p: p.matrix(),
            pi,
            reversed,
            frozen,
            bridges,
            len,
        })
    }

    fn draw(&self, start: Start, st: &mut Stream) -> Vec<Code> {
        let mut x: Vec<Code> = vec![0; self.len];
        let Some(&(f0, c0)) = self.frozen.first() else {
            x[0] = match start {
                Start::Code(c) => c,
                Start::Stationary => st.categorical(self.pi) as Code,
            };
            for t in 1..self.len {
                x[t] = st.categorical_row(self.p, x[t - 1] as usize) as Code;
            }
            return x;
        };
        x[f0] = c0 as Code;
        if let Some(r) = &self.reversed {
            for t in (0..f0).rev() {
                x[t] = st.categorical_row(r, x[t + 1] as usize) as Code;
            }
        }
        for (w, cols) in self.frozen.windows(2).zip(&self.bridges) {
            let (t0, t1) = (w[0].0, w[1].0);
            for t in t0..t1 {
                x[t + 1] = st.categorical_iter(bridge_weights(self.p, cols, x[t] as usize, t1 - t))
                    as Code;
            }
        }
        let last = self.frozen.last().unwrap().0;
        for t in (last + 1)..self.len {
            x[t] = st.categorical_row(self.p, x[t - 1] as usize) as Code;
        }
        x
    }
}

type Beds = Vec<(f64, f64, usize)>;

fn push(beds: &mut Beds, a: f64, b: f64, c: usize) {
    if b <= a {
        return;
    }
    match beds.last_mut() {
        Some(last) if last.2 == c => last.1 = b,
        _ => beds.push((a, b, c)),
    }
}

/// Gillespie from `x` over `[0, duration)`: `(start, end, code)` relative to 0.
fn gillespie(q: &Mat, pi: &Mat, mut x: usize, duration: f64, st: &mut Stream) -> Beds {
    let (mut out, mut t) = (Vec::new(), 0.0);
    while t < duration {
        let end = (t + st.exponential() / -q[(x, x)]).min(duration);
        out.push((t, end, x));
        t = end;
        if t < duration {
            x = st.categorical_row(pi, x);
        }
    }
    out
}

struct Bridge {
    a: usize,
    b: usize,
    from: f64,
    to: f64,
    tab: f64,
}

impl Bridge {
    fn new(q: &RateMatrix, a: usize, b: usize, from: f64, to: f64) -> Result<Self> {
        let tab = q.transition(to - from).matrix()[(a, b)];
        if tab <= 0.0 {
            return invalid(format!(
                "hard data at positions {from} and {to} are impossible under the chain"
            ));
        }
        Ok(Self {
            a,
            b,
            from,
            to,
            tab,
        })
    }

    /// Hobolth and Stone (2009) uniformization sampler.
    fn draw(&self, mu: f64, r: &Mat, beds: &mut Beds, st: &mut Stream) {
        let k = r.nrows();
        let length = self.to - self.from;
        let mt = mu * length;
        if mt == 0.0 {
            if length > 0.0 {
                beds.push((self.from, self.to, self.a));
            }
            return;
        }
        let u = st.uniform();
        let mut v = vec![0.0; k];
        v[self.a] = 1.0;
        let (mut cum, mut n) = (0.0, 0usize);
        let guard = (mt + 20.0 * mt.sqrt() + 100.0) as usize;
        loop {
            let lw = if n == 0 {
                -mt
            } else {
                -mt + n as f64 * mt.ln() - ln_gamma(n as f64 + 1.0)
            };
            cum += lw.exp() * v[self.b] / self.tab;
            if cum > u || n >= guard {
                break;
            }
            v = (0..k)
                .map(|j| (0..k).map(|i| v[i] * r[(i, j)]).sum())
                .collect();
            n += 1;
        }
        let mut times: Vec<f64> = (0..n).map(|_| self.from + st.uniform() * length).collect();
        times.sort_by(f64::total_cmp);
        let cols = Columns::new(r, self.b, n);
        let (mut x, mut left) = (self.a, self.from);
        for (idx, &t) in times.iter().enumerate() {
            let next = st.categorical_iter(bridge_weights(r, &cols, x, n - idx));
            if next != x {
                push(beds, left, t, x);
                (left, x) = (t, next);
            }
        }
        push(beds, left, self.to, x);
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
                    .map(|r| sim.draw(start, &mut Stream::new(seed, &[r as u64])))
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
        let unif = Mat::identity(k, k) + qm / mu;
        let bridges: Vec<Bridge> = cond
            .windows(2)
            .filter(|w| w[1].0 > w[0].1)
            .map(|w| Bridge::new(q, w[0].2, w[1].2, w[0].1, w[1].0))
            .collect::<Result<_>>()?;
        let out = (0..n)
            .into_par_iter()
            .map(|r| {
                let mut st = Stream::new(seed, &[r as u64]);
                let mut beds: Beds = Vec::new();
                let Some(&(f0, _, c0)) = cond.first() else {
                    let x0 = st.categorical(&p);
                    for (a, b, c) in gillespie(qm, pi.matrix(), x0, length, &mut st) {
                        push(&mut beds, a, b, c);
                    }
                    return unzip(beds);
                };
                if f0 > 0.0 {
                    for (a, b, c) in gillespie(rev.matrix(), rpi.matrix(), c0, f0, &mut st)
                        .into_iter()
                        .rev()
                    {
                        push(&mut beds, f0 - b, f0 - a, c);
                    }
                }
                let mut bridge = bridges.iter();
                for (i, &(a, b, c)) in cond.iter().enumerate() {
                    push(&mut beds, a, b, c);
                    if let Some(&(next, _, _)) = cond.get(i + 1)
                        && next > b
                    {
                        bridge.next().unwrap().draw(mu, &unif, &mut beds, &mut st);
                    }
                }
                let (_, last, cl) = *cond.last().unwrap();
                if last < length {
                    for (a, b, c) in gillespie(qm, pi.matrix(), cl, length - last, &mut st) {
                        push(&mut beds, last + a, last + b, c);
                    }
                }
                unzip(beds)
            })
            .collect();
        Ok(Simulated::Beds(out))
    }
}

fn unzip(beds: Beds) -> (Vec<f64>, Vec<f64>, Vec<Code>) {
    let mut out = (vec![], vec![], vec![]);
    for (a, b, c) in beds {
        out.0.push(a);
        out.1.push(b);
        out.2.push(c as Code);
    }
    out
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
}
