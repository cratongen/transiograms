use transiograms_core::codes::check_codes;
use transiograms_core::rng::tag;
use transiograms_core::{Code, Grid, MISSING, Result, Stream, invalid};
use transiograms_transiogram::TransitionModel;

use crate::QuenchOptions;

const MAX_QUENCH_LAGS: usize = 13;
const INTERIOR_BIT: usize = 1usize << (usize::BITS - 1);

/// Pair counts `F_jk(l)`, row totals `N_j(l)`, cached row costs and category counts over the
/// informed active cells, with the model targets of the quenching objective.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Counts {
    pub k: usize,
    pub lags: Vec<[i64; 3]>,
    pub f: Vec<f64>,
    pub rows: Vec<f64>,
    pub row_cost: Vec<f64>,
    pub n: Vec<f64>,
    pub total: f64,
    inv_total: f64,
    weight_inv_total: f64,
    target: Vec<f64>,
    proportions: Vec<f64>,
    weight: f64,
}

#[inline]
fn active(mask: Option<&[bool]>, cell: usize) -> bool {
    mask.is_none_or(|m| m[cell])
}

/// Precomputed grid geometry for lag lookups in `quench` (at most 13 lags, each in `[-1, 1]^3`).
struct LagGeom {
    n_lags: usize,
    nx: usize,
    ny: usize,
    nz: usize,
    nxy: usize,
    max_abs: [usize; 3],
    lag_d: [[isize; 3]; MAX_QUENCH_LAGS],
    linear_delta: [isize; MAX_QUENCH_LAGS],
}

impl LagGeom {
    fn new(grid: &Grid, lags: &[[i64; 3]]) -> Self {
        debug_assert!(lags.len() <= MAX_QUENCH_LAGS);
        let [nx, ny, nz] = grid.count;
        let nx_i = nx as isize;
        let ny_i = ny as isize;
        let mut max_abs = [0usize; 3];
        let mut lag_d = [[0isize; 3]; MAX_QUENCH_LAGS];
        let mut linear_delta = [0isize; MAX_QUENCH_LAGS];
        for (li, &l) in lags.iter().enumerate() {
            let d = [l[0] as isize, l[1] as isize, l[2] as isize];
            lag_d[li] = d;
            linear_delta[li] = d[0] + nx_i * (d[1] + ny_i * d[2]);
            for a in 0..3 {
                max_abs[a] = max_abs[a].max(d[a].unsigned_abs());
            }
        }
        Self {
            n_lags: lags.len(),
            nx,
            ny,
            nz,
            nxy: nx * ny,
            max_abs,
            lag_d,
            linear_delta,
        }
    }

    #[inline]
    fn fill_around_interior<const MASKED: bool>(
        &self,
        codes: &[Code],
        mask: &[bool],
        x: usize,
        around: &mut [(Code, Code); MAX_QUENCH_LAGS],
    ) {
        let xi = x as isize;
        let n_lags = self.n_lags;
        for li in 0..n_lags {
            let d = self.linear_delta[li];
            let hi = (xi + d) as usize;
            let ti = (xi - d) as usize;
            // SAFETY: caller verified cell `x` is strictly interior to `max_abs`, so `hi` and
            // `ti` are within `codes.len()`, and when `MASKED` is true `mask.len() == codes.len()`.
            let (head, tail) = unsafe {
                if MASKED {
                    let h = if *mask.get_unchecked(hi) {
                        *codes.get_unchecked(hi)
                    } else {
                        MISSING
                    };
                    let t = if *mask.get_unchecked(ti) {
                        *codes.get_unchecked(ti)
                    } else {
                        MISSING
                    };
                    (h, t)
                } else {
                    (*codes.get_unchecked(hi), *codes.get_unchecked(ti))
                }
            };
            around[li] = (head, tail);
        }
    }

    #[inline]
    fn fill_around_boundary<const MASKED: bool>(
        &self,
        codes: &[Code],
        mask: &[bool],
        x: usize,
        around: &mut [(Code, Code); MAX_QUENCH_LAGS],
    ) {
        let kz = x / self.nxy;
        let rem = x - kz * self.nxy;
        let jy = rem / self.nx;
        let ix = rem - jy * self.nx;
        let xi = x as isize;
        let n_lags = self.n_lags;
        let (ixi, jyi, kzi) = (ix as isize, jy as isize, kz as isize);
        for li in 0..n_lags {
            let [dx, dy, dz] = self.lag_d[li];
            let d = self.linear_delta[li];
            let head = {
                let (ni, nj, nk) = (ixi + dx, jyi + dy, kzi + dz);
                if (ni as usize) < self.nx && (nj as usize) < self.ny && (nk as usize) < self.nz {
                    let hi = (xi + d) as usize;
                    if !MASKED || mask[hi] {
                        codes[hi]
                    } else {
                        MISSING
                    }
                } else {
                    MISSING
                }
            };
            let tail = {
                let (ni, nj, nk) = (ixi - dx, jyi - dy, kzi - dz);
                if (ni as usize) < self.nx && (nj as usize) < self.ny && (nk as usize) < self.nz {
                    let ti = (xi - d) as usize;
                    if !MASKED || mask[ti] {
                        codes[ti]
                    } else {
                        MISSING
                    }
                } else {
                    MISSING
                }
            };
            around[li] = (head, tail);
        }
    }

    #[cfg(test)]
    fn fill_around<const MASKED: bool>(
        &self,
        codes: &[Code],
        mask: &[bool],
        x: usize,
        around: &mut [(Code, Code); MAX_QUENCH_LAGS],
    ) {
        let kz = x / self.nxy;
        let rem = x - kz * self.nxy;
        let jy = rem / self.nx;
        let ix = rem - jy * self.nx;
        let interior = ix >= self.max_abs[0]
            && ix + self.max_abs[0] < self.nx
            && jy >= self.max_abs[1]
            && jy + self.max_abs[1] < self.ny
            && kz >= self.max_abs[2]
            && kz + self.max_abs[2] < self.nz;
        if interior {
            self.fill_around_interior::<MASKED>(codes, mask, x, around);
        } else {
            self.fill_around_boundary::<MASKED>(codes, mask, x, around);
        }
    }
}

impl Counts {
    #[inline]
    fn idx(&self, li: usize, a: usize, b: usize) -> usize {
        (li * self.k + a) * self.k + b
    }

    pub fn new(
        codes: &[Code],
        grid: &Grid,
        mask: Option<&[bool]>,
        model: &TransitionModel,
        lags: &[[i64; 3]],
        weight: f64,
    ) -> Self {
        let k = model.k();
        let mut target = Vec::with_capacity(lags.len() * k * k);
        for &l in lags {
            let t = model.transition(grid.lag(l));
            for j in 0..k {
                target.extend(t.row(j).iter().copied());
            }
        }
        let mut out = Self {
            k,
            lags: lags.to_vec(),
            f: vec![],
            rows: vec![],
            row_cost: vec![],
            n: vec![],
            total: 0.0,
            inv_total: 0.0,
            weight_inv_total: 0.0,
            target,
            proportions: model.proportions.clone(),
            weight,
        };
        out.recount(codes, grid, mask);
        out
    }

    #[inline]
    fn compute_row_cost(&self, li: usize, j: usize) -> f64 {
        let k = self.k;
        let n = self.rows[li * k + j];
        if n == 0.0 {
            return 0.0;
        }
        let inv_n = 1.0 / n;
        let base = (li * k + j) * k;
        let f_row = &self.f[base..base + k];
        let t_row = &self.target[base..base + k];
        let mut sum = 0.0;
        for c in 0..k {
            let d = f_row[c] * inv_n - t_row[c];
            sum += d * d;
        }
        sum
    }

    pub fn recount(&mut self, codes: &[Code], grid: &Grid, mask: Option<&[bool]>) {
        let k = self.k;
        let n_lags = self.lags.len();
        self.f.clear();
        self.f.resize(n_lags * k * k, 0.0);
        self.rows.clear();
        self.rows.resize(n_lags * k, 0.0);
        self.row_cost.clear();
        self.row_cost.resize(n_lags * k, 0.0);
        self.n.clear();
        self.n.resize(k, 0.0);
        self.total = 0.0;

        if let Some(m) = mask {
            for (&code, &act) in codes.iter().zip(m.iter()) {
                if act && code != MISSING {
                    self.n[code as usize] += 1.0;
                    self.total += 1.0;
                }
            }
        } else {
            for &code in codes {
                if code != MISSING {
                    self.n[code as usize] += 1.0;
                    self.total += 1.0;
                }
            }
        }
        self.inv_total = if self.total > 0.0 {
            1.0 / self.total
        } else {
            0.0
        };
        self.weight_inv_total = self.weight * self.inv_total;

        let [nx, ny, nz] = grid.count;
        let (nx_i, ny_i, nz_i) = (nx as i64, ny as i64, nz as i64);
        let nx_s = nx as isize;
        let ny_s = ny as isize;

        for (li, &[dx, dy, dz]) in self.lags.iter().enumerate() {
            if dx.unsigned_abs() >= nx as u64
                || dy.unsigned_abs() >= ny as u64
                || dz.unsigned_abs() >= nz as u64
            {
                continue;
            }
            let ix_lo = (-dx).max(0) as usize;
            let ix_hi = (nx_i - dx).min(nx_i) as usize;
            let jy_lo = (-dy).max(0) as usize;
            let jy_hi = (ny_i - dy).min(ny_i) as usize;
            let kz_lo = (-dz).max(0) as usize;
            let kz_hi = (nz_i - dz).min(nz_i) as usize;
            let delta = dx as isize + nx_s * (dy as isize + ny_s * dz as isize);
            let f_base = li * k * k;
            let r_base = li * k;

            if let Some(m) = mask {
                for kz in kz_lo..kz_hi {
                    let z_off = kz * ny;
                    for jy in jy_lo..jy_hi {
                        let row_base = (z_off + jy) * nx;
                        for ix in ix_lo..ix_hi {
                            let x = row_base + ix;
                            if !m[x] {
                                continue;
                            }
                            let ca = codes[x];
                            if ca == MISSING {
                                continue;
                            }
                            let y = (x as isize + delta) as usize;
                            if !m[y] {
                                continue;
                            }
                            let cb = codes[y];
                            if cb == MISSING {
                                continue;
                            }
                            let a = ca as usize;
                            self.f[f_base + a * k + cb as usize] += 1.0;
                            self.rows[r_base + a] += 1.0;
                        }
                    }
                }
            } else {
                for kz in kz_lo..kz_hi {
                    let z_off = kz * ny;
                    for jy in jy_lo..jy_hi {
                        let row_base = (z_off + jy) * nx;
                        for ix in ix_lo..ix_hi {
                            let x = row_base + ix;
                            let ca = codes[x];
                            if ca == MISSING {
                                continue;
                            }
                            let y = (x as isize + delta) as usize;
                            let cb = codes[y];
                            if cb == MISSING {
                                continue;
                            }
                            let a = ca as usize;
                            self.f[f_base + a * k + cb as usize] += 1.0;
                            self.rows[r_base + a] += 1.0;
                        }
                    }
                }
            }
        }

        for li in 0..n_lags {
            for j in 0..k {
                self.row_cost[li * k + j] = self.compute_row_cost(li, j);
            }
        }
    }

    #[inline]
    fn proportion_cost(&self, j: usize, n_j: f64) -> f64 {
        if self.total == 0.0 {
            return 0.0;
        }
        self.weight * (n_j / self.total - self.proportions[j]).powi(2)
    }

    pub fn objective(&self) -> f64 {
        let lags: f64 = self.row_cost.iter().sum();
        lags + (0..self.k)
            .map(|j| self.proportion_cost(j, self.n[j]))
            .sum::<f64>()
    }

    /// Precomputes the candidate-independent row-`a` delta for every lag where `tail != a`, plus
    /// the category-`a` proportion cost delta.
    #[inline]
    fn prepare_delta_a(&self, around: &[(Code, Code)], a: usize, delta_a: &mut [f64]) -> f64 {
        let k = self.k;
        let a_code = a as Code;
        for (li, &(head, tail)) in around.iter().enumerate() {
            if tail == a_code {
                continue;
            }
            if head == MISSING {
                delta_a[li] = 0.0;
                continue;
            }
            let r_idx = li * k + a;
            let n_new = self.rows[r_idx] - 1.0;
            if n_new == 0.0 {
                delta_a[li] = -self.row_cost[r_idx];
                continue;
            }
            let inv_n = 1.0 / n_new;
            let base = r_idx * k;
            let f_row = &self.f[base..base + k];
            let t_row = &self.target[base..base + k];
            let c = head as usize;
            let mut new_cost = 0.0;
            for col in 0..k {
                let fv = if col == c {
                    f_row[col] - 1.0
                } else {
                    f_row[col]
                };
                let d = fv * inv_n - t_row[col];
                new_cost += d * d;
            }
            delta_a[li] = new_cost - self.row_cost[r_idx];
        }
        if self.weight_inv_total != 0.0 {
            let pa = self.n[a] * self.inv_total - self.proportions[a];
            self.weight_inv_total * (self.inv_total - 2.0 * pa)
        } else {
            0.0
        }
    }

    /// Exact zero-mutation objective change when cell `x` moves from `a` to `b` (`a != b`),
    /// reusing `delta_a` and `prop_a` from [`Self::prepare_delta_a`].
    #[inline]
    fn delta_with_a(
        &self,
        around: &[(Code, Code)],
        delta_a: &[f64],
        prop_a: f64,
        a: usize,
        b: usize,
    ) -> f64 {
        let k = self.k;
        let a_code = a as Code;
        let b_code = b as Code;
        let mut total = prop_a;
        if self.weight_inv_total != 0.0 {
            let pb = self.n[b] * self.inv_total - self.proportions[b];
            total += self.weight_inv_total * (self.inv_total + 2.0 * pb);
        }

        for (li, &(head, tail)) in around.iter().enumerate() {
            if head == MISSING && tail == MISSING {
                continue;
            }
            let r_base = li * k;

            // Row `a`.
            if tail != a_code {
                total += delta_a[li];
            } else if head == MISSING {
                let r_idx = r_base + a;
                let n_a = self.rows[r_idx];
                if n_a > 0.0 {
                    let inv_n = 1.0 / n_a;
                    let base = r_idx * k;
                    let da = self.f[base + a] * inv_n - self.target[base + a];
                    let db = self.f[base + b] * inv_n - self.target[base + b];
                    total += 2.0 * inv_n * (db - da + inv_n);
                }
            } else {
                let r_idx = r_base + a;
                let n_new = self.rows[r_idx] - 1.0;
                if n_new == 0.0 {
                    total -= self.row_cost[r_idx];
                } else {
                    let inv_n = 1.0 / n_new;
                    let base = r_idx * k;
                    let f_row = &self.f[base..base + k];
                    let t_row = &self.target[base..base + k];
                    let c = head as usize;
                    let mut new_cost = 0.0;
                    for col in 0..k {
                        let mut fv = f_row[col];
                        if col == c {
                            fv -= 1.0;
                        }
                        if col == a {
                            fv -= 1.0;
                        }
                        if col == b {
                            fv += 1.0;
                        }
                        let d = fv * inv_n - t_row[col];
                        new_cost += d * d;
                    }
                    total += new_cost - self.row_cost[r_idx];
                }
            }

            // Row `b`.
            if head == MISSING {
                if tail == b_code {
                    let r_idx = r_base + b;
                    let n_b = self.rows[r_idx];
                    if n_b > 0.0 {
                        let inv_n = 1.0 / n_b;
                        let base = r_idx * k;
                        let da = self.f[base + a] * inv_n - self.target[base + a];
                        let db = self.f[base + b] * inv_n - self.target[base + b];
                        total += 2.0 * inv_n * (db - da + inv_n);
                    }
                }
            } else {
                let r_idx = r_base + b;
                let n_new = self.rows[r_idx] + 1.0;
                let inv_n = 1.0 / n_new;
                let base = r_idx * k;
                let f_row = &self.f[base..base + k];
                let t_row = &self.target[base..base + k];
                let c = head as usize;
                let tail_is_b = tail == b_code;
                let mut new_cost = 0.0;
                for col in 0..k {
                    let mut fv = f_row[col];
                    if col == c {
                        fv += 1.0;
                    }
                    if tail_is_b {
                        if col == a {
                            fv -= 1.0;
                        }
                        if col == b {
                            fv += 1.0;
                        }
                    }
                    let d = fv * inv_n - t_row[col];
                    new_cost += d * d;
                }
                total += new_cost - self.row_cost[r_idx];
            }

            // Tail-only row `e != a && e != b`: exact 4-FLOP O(1) update (N_e unchanged).
            if tail != MISSING && tail != a_code && tail != b_code {
                let e = tail as usize;
                let r_idx = r_base + e;
                let n_e = self.rows[r_idx];
                if n_e > 0.0 {
                    let inv_n = 1.0 / n_e;
                    let base = r_idx * k;
                    let da = self.f[base + a] * inv_n - self.target[base + a];
                    let db = self.f[base + b] * inv_n - self.target[base + b];
                    total += 2.0 * inv_n * (db - da + inv_n);
                }
            }
        }
        total
    }

    /// Exact zero-mutation change of the objective when cell `x` moves from `a` to `b` (`a != b`).
    #[cfg(test)]
    pub fn delta(&self, around: &[(Code, Code)], a: usize, b: usize) -> f64 {
        let mut delta_a = [0.0f64; MAX_QUENCH_LAGS];
        let mut delta_a_vec;
        let da_slice: &mut [f64] = if around.len() <= MAX_QUENCH_LAGS {
            &mut delta_a[..around.len()]
        } else {
            delta_a_vec = vec![0.0; around.len()];
            &mut delta_a_vec
        };
        let prop_a = self.prepare_delta_a(around, a, da_slice);
        self.delta_with_a(around, da_slice, prop_a, a, b)
    }

    pub fn apply(&mut self, around: &[(Code, Code)], a: usize, b: usize) {
        let k = self.k;
        for (li, &(head, tail)) in around.iter().enumerate() {
            if head != MISSING {
                let c = head as usize;
                let ia = self.idx(li, a, c);
                let ib = self.idx(li, b, c);
                self.f[ia] -= 1.0;
                self.f[ib] += 1.0;
                self.rows[li * k + a] -= 1.0;
                self.rows[li * k + b] += 1.0;
            }
            if tail != MISSING {
                let e = tail as usize;
                let ia = self.idx(li, e, a);
                let ib = self.idx(li, e, b);
                self.f[ia] -= 1.0;
                self.f[ib] += 1.0;
            }
            if head != MISSING {
                self.row_cost[li * k + a] = self.compute_row_cost(li, a);
                self.row_cost[li * k + b] = self.compute_row_cost(li, b);
                if tail != MISSING {
                    let e = tail as usize;
                    if e != a && e != b {
                        self.row_cost[li * k + e] = self.compute_row_cost(li, e);
                    }
                }
            } else if tail != MISSING {
                let e = tail as usize;
                self.row_cost[li * k + e] = self.compute_row_cost(li, e);
            }
        }
        self.n[a] -= 1.0;
        self.n[b] += 1.0;
    }
}

#[allow(clippy::too_many_arguments)]
fn run_sweep<const MASKED: bool>(
    counts: &mut Counts,
    geom: &LagGeom,
    codes: &mut [Code],
    mask: &[bool],
    order: &[usize],
    k: usize,
    threshold: f64,
) -> usize {
    let n_lags = geom.n_lags;
    let mut around = [(MISSING, MISSING); MAX_QUENCH_LAGS];
    let mut delta_a = [0.0f64; MAX_QUENCH_LAGS];
    let mut changed = 0usize;

    for &entry in order {
        let interior = (entry & INTERIOR_BIT) != 0;
        let x = entry & !INTERIOR_BIT;
        let a = codes[x] as usize;
        if interior {
            geom.fill_around_interior::<MASKED>(codes, mask, x, &mut around);
        } else {
            geom.fill_around_boundary::<MASKED>(codes, mask, x, &mut around);
        }
        let around_slice = &around[..n_lags];
        let da_slice = &mut delta_a[..n_lags];
        let prop_a = counts.prepare_delta_a(around_slice, a, da_slice);

        let mut best_b = usize::MAX;
        let mut best_d = f64::INFINITY;
        for b in 0..k {
            if b == a {
                continue;
            }
            let d = counts.delta_with_a(around_slice, da_slice, prop_a, a, b);
            if d.total_cmp(&best_d).is_lt() {
                best_d = d;
                best_b = b;
            }
        }
        if best_b != usize::MAX && best_d < -threshold {
            counts.apply(around_slice, a, best_b);
            codes[x] = best_b as Code;
            changed += 1;
        }
    }
    changed
}

/// Sequential, zero temperature; returns the objective after each sweep (index 0 = initial).
#[allow(clippy::too_many_arguments)]
pub fn quench(
    codes: &mut [Code],
    frozen: &[bool],
    grid: &Grid,
    mask: Option<&[bool]>,
    model: &TransitionModel,
    q: &QuenchOptions,
    seed: u64,
    realization: u64,
) -> Result<Vec<f64>> {
    let k = model.k();
    if codes.len() != grid.n_cells() {
        return invalid(format!(
            "codes have {} values for {} cells",
            codes.len(),
            grid.n_cells()
        ));
    }
    grid.check_mask(mask)?;
    check_codes(codes, k)?;
    crate::check_quench(q)?;
    if frozen.len() != codes.len() {
        return invalid(format!(
            "frozen has {} values for {} cells",
            frozen.len(),
            codes.len()
        ));
    }
    let lags = quench_lags(model, grid, q.limit);
    let mut counts = Counts::new(codes, grid, mask, model, &lags, q.proportion_weight);
    let o0 = counts.objective();
    let mut history = vec![o0];
    if o0 == 0.0 || k < 2 {
        return Ok(history);
    }
    // A move must beat round-off in the affected-row sums, so the recounted objective never rises.
    let threshold = 1e-12 * o0;
    let geom = LagGeom::new(grid, &lags);
    let [nx, ny, nz] = grid.count;
    let [mx, my, mz] = geom.max_abs;
    let mut cells = Vec::new();
    for kz in 0..nz {
        let in_z = kz >= mz && kz + mz < nz;
        let z_off = kz * ny;
        for jy in 0..ny {
            let in_yz = in_z && jy >= my && jy + my < ny;
            let row_base = (z_off + jy) * nx;
            for ix in 0..nx {
                let x = row_base + ix;
                if active(mask, x) && !frozen[x] && codes[x] != MISSING {
                    let interior = in_yz && ix >= mx && ix + mx < nx;
                    cells.push(if interior { x | INTERIOR_BIT } else { x });
                }
            }
        }
    }
    let mut order = vec![0usize; cells.len()];
    let mask_slice = mask.unwrap_or(&[]);
    let has_mask = mask.is_some();

    for s in 0..q.max_iter {
        order.copy_from_slice(&cells);
        Stream::new(seed, &[realization, tag::QUENCH, s as u64]).shuffle(&mut order);
        let changed = if has_mask {
            run_sweep::<true>(&mut counts, &geom, codes, mask_slice, &order, k, threshold)
        } else {
            run_sweep::<false>(&mut counts, &geom, codes, mask_slice, &order, k, threshold)
        };
        #[cfg(test)]
        {
            let mut fresh = counts.clone();
            fresh.recount(codes, grid, mask);
            assert_eq!(
                fresh, counts,
                "counts differ from a recount after sweep {s}"
            );
        }
        let o = counts.objective();
        history.push(o);
        if changed == 0 || o / o0 < q.tol {
            break;
        }
    }
    Ok(history)
}

pub fn objective(
    codes: &[Code],
    grid: &Grid,
    mask: Option<&[bool]>,
    model: &TransitionModel,
    lags: &[[i64; 3]],
    proportion_weight: f64,
) -> f64 {
    Counts::new(codes, grid, mask, model, lags, proportion_weight).objective()
}

pub fn quench_lags(model: &TransitionModel, grid: &Grid, limit: f64) -> Vec<[i64; 3]> {
    let mut out = vec![];
    for dz in -1..=1i64 {
        for dy in -1..=1i64 {
            for dx in -1..=1i64 {
                let d = [dx, dy, dz];
                let first = [dz, dy, dx].into_iter().find(|&v| v != 0);
                if first.is_none_or(|v| v < 0) {
                    continue;
                }
                if (0..3).any(|a| d[a] != 0 && grid.count[a] < 2) {
                    continue;
                }
                let unit = d.iter().filter(|&&v| v != 0).count() == 1;
                if unit || model.closeness(grid.lag(d)) >= limit {
                    out.push(d);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use transiograms_core::Mat;

    fn model() -> TransitionModel {
        let pi = Mat::from_row_slice(3, 3, &[0.0, 0.6, 0.4, 0.7, 0.0, 0.3, 0.2, 0.8, 0.0]);
        TransitionModel::from_geology(
            &[0.5, 0.3, 0.2],
            [&[4.0, 3.0, 2.0], &[3.0, 2.0, 2.0], &[2.0, 1.0, 0.8]],
            [None, None, Some(&pi)],
            2,
            [0.0; 3],
        )
        .unwrap()
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]
        #[test]
        fn incremental_delta_equals_full_recompute(
            seed in 0u64..1000,
            cell in 0usize..60,
            b in 0usize..3,
            masked in proptest::collection::vec(0usize..60, 0..6),
        ) {
            let model = model();
            let grid = Grid::new([0.0; 3], [1.0, 1.0, 0.5], [5, 4, 3]).unwrap();
            let mut mask = vec![true; 60];
            for m in masked {
                mask[m] = false;
            }
            let mut s = Stream::new(seed, &[0]);
            let mut codes: Vec<Code> = (0..60)
                .map(|x| if mask[x] { s.below(3) as Code } else { MISSING })
                .collect();
            let lags = quench_lags(&model, &grid, 0.05);
            prop_assume!(mask[cell] && codes[cell] as usize != b);
            let a = codes[cell] as usize;
            let mut counts = Counts::new(&codes, &grid, Some(&mask), &model, &lags, 0.7);
            let before = counts.objective();
            let geom = LagGeom::new(&grid, &lags);
            let mut around = [(MISSING, MISSING); MAX_QUENCH_LAGS];
            geom.fill_around::<true>(&codes, &mask, cell, &mut around);
            let around_slice = &around[..lags.len()];
            let delta = counts.delta(around_slice, a, b);
            counts.apply(around_slice, a, b);
            codes[cell] = b as Code;
            let full = objective(&codes, &grid, Some(&mask), &model, &lags, 0.7);
            prop_assert!((before + delta - full).abs() < 1e-12, "{} vs {}", before + delta, full);
            let mut fresh = counts.clone();
            fresh.recount(&codes, &grid, Some(&mask));
            prop_assert_eq!(fresh, counts);
        }
    }

    #[test]
    fn quench_lowers_the_objective_and_keeps_frozen_cells() {
        let model = model();
        let grid = Grid::new([0.0; 3], [1.0, 1.0, 0.5], [12, 10, 6]).unwrap();
        let n = grid.n_cells();
        let mut s = Stream::new(5, &[0]);
        let mut codes: Vec<Code> = (0..n).map(|_| s.below(3) as Code).collect();
        let frozen: Vec<bool> = (0..n).map(|x| x % 7 == 0).collect();
        let start = codes.clone();
        let q = QuenchOptions {
            max_iter: 10,
            tol: 0.0,
            ..QuenchOptions::default()
        };
        let history = quench(&mut codes, &frozen, &grid, None, &model, &q, 1, 0).unwrap();
        assert!(history.windows(2).all(|w| w[1] <= w[0]), "{history:?}");
        assert!(history.last().unwrap() < &(0.5 * history[0]), "{history:?}");
        for x in 0..n {
            if frozen[x] {
                assert_eq!(codes[x], start[x]);
            }
        }
        let lags = quench_lags(&model, &grid, q.limit);
        let full = objective(&codes, &grid, None, &model, &lags, 1.0);
        assert!((full - history.last().unwrap()).abs() < 1e-12);
    }
}
