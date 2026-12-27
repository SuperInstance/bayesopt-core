//! Bayesian optimization core: a Gaussian-process surrogate, acquisition
//! functions, hard-constraint candidate filtering, and a deterministic
//! experiment ledger.
//!
//! The loop this crate supports is the adaptive-experiment loop popularized
//! by BoTorch/Ax (Python): fit a surrogate to costly evaluations, score
//! candidates by an acquisition function that trades exploration against
//! exploitation, evaluate the winner, repeat. What this crate adds is the
//! constraint-first stance: candidates that violate a hard constraint are
//! never suggested, however attractive their acquisition value, and every
//! suggestion is reproducible from a seed.
//!
//! # Example
//! ```
//! use bayesopt_core::{BayesOpt, Kernel};
//! let mut opt = BayesOpt::new(vec![(-2.0, 2.0), (-2.0, 2.0)], Kernel::rbf(0.3), 42);
//! for _ in 0..30 {
//!     let x = opt.suggest();
//!     let y = x[0] * x[0] + x[1] * x[1];
//!     opt.observe(x, y);
//! }
//! let (best_x, best_y) = opt.best().unwrap();
//! assert!(best_y < 0.5, "best {best_y} at {best_x:?}");
//! ```

#![forbid(unsafe_code)]
/// Deterministic RNG (SplitMix64). Suggestions must replay exactly.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Covariance kernel with per-dimension lengthscales (ARD).
#[derive(Clone, Debug)]
pub enum Kernel {
    Rbf {
        lengthscales: Vec<f64>,
        signal_var: f64,
    },
    Matern52 {
        lengthscales: Vec<f64>,
        signal_var: f64,
    },
}

impl Kernel {
    pub fn rbf(lengthscale: f64) -> Self {
        Kernel::Rbf {
            lengthscales: vec![lengthscale],
            signal_var: 1.0,
        }
    }
    pub fn matern52(lengthscale: f64) -> Self {
        Kernel::Matern52 {
            lengthscales: vec![lengthscale],
            signal_var: 1.0,
        }
    }
    fn ls(&self, d: usize) -> f64 {
        match self {
            Kernel::Rbf { lengthscales, .. } | Kernel::Matern52 { lengthscales, .. } => {
                if lengthscales.len() == 1 {
                    lengthscales[0]
                } else {
                    lengthscales[d]
                }
            }
        }
    }
    fn signal_var(&self) -> f64 {
        match self {
            Kernel::Rbf { signal_var, .. } | Kernel::Matern52 { signal_var, .. } => *signal_var,
        }
    }
    pub fn cov(&self, a: &[f64], b: &[f64]) -> f64 {
        let mut r2 = 0.0;
        for d in 0..a.len() {
            let t = (a[d] - b[d]) / self.ls(d);
            r2 += t * t;
        }
        match self {
            Kernel::Rbf { .. } => self.signal_var() * (-0.5 * r2).exp(),
            Kernel::Matern52 { .. } => {
                let r = r2.sqrt();
                let s = 5.0f64.sqrt() * r;
                self.signal_var() * (1.0 + s + s * s / 3.0) * (-s).exp()
            }
        }
    }
}

/// Gaussian-process regressor, exact Cholesky inference, O(n^3) fit.
/// Honest scope: n up to a few thousand; no sparse/inducing approximations.
#[derive(Clone, Debug)]
pub struct Gp {
    kernel: Kernel,
    noise_var: f64,
    xs: Vec<Vec<f64>>,
    mean_y: f64,
    chol: Vec<Vec<f64>>, // lower-triangular L of K + noise*I
    alpha: Vec<f64>,     // (K + noise*I)^-1 (y - mean)
}

#[allow(clippy::needless_range_loop)] // index loops intrinsic to Cholesky kernels
impl Gp {
    pub fn fit(xs: Vec<Vec<f64>>, ys: &[f64], kernel: Kernel, noise_var: f64) -> Self {
        let n = xs.len();
        assert_eq!(n, ys.len());
        let mean_y = if n == 0 {
            0.0
        } else {
            ys.iter().sum::<f64>() / n as f64
        };
        let mut chol = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..=i {
                let mut s = kernel.cov(&xs[i], &xs[j]);
                if i == j {
                    s += noise_var + 1e-10;
                }
                for k in 0..j {
                    s -= chol[i][k] * chol[j][k];
                }
                chol[i][j] = if i == j {
                    s.max(1e-12).sqrt()
                } else {
                    s / chol[j][j]
                };
            }
        }
        // alpha = L^-T (L^-1 (y - mean))
        let mut z = vec![0.0; n];
        for i in 0..n {
            let mut s = ys[i] - mean_y;
            for k in 0..i {
                s -= chol[i][k] * z[k];
            }
            z[i] = s / chol[i][i];
        }
        let mut alpha = vec![0.0; n];
        for i in (0..n).rev() {
            let mut s = z[i];
            for k in i + 1..n {
                s -= chol[k][i] * alpha[k];
            }
            alpha[i] = s / chol[i][i];
        }
        Self {
            kernel,
            noise_var,
            xs,
            mean_y,
            chol,
            alpha,
        }
    }

    /// Posterior mean and variance at `x`. Variance is clamped at >= 0;
    /// a negative value would be numerical error, reported as 0.
    pub fn predict(&self, x: &[f64]) -> (f64, f64) {
        let n = self.xs.len();
        if n == 0 {
            return (self.mean_y, self.kernel.signal_var());
        }
        let ks: Vec<f64> = self.xs.iter().map(|xi| self.kernel.cov(xi, x)).collect();
        let mean = self.mean_y + ks.iter().zip(&self.alpha).map(|(k, a)| k * a).sum::<f64>();
        // v = L^-1 ks ; var = k(x,x) - v.v
        let mut v = vec![0.0; n];
        for i in 0..n {
            let mut s = ks[i];
            for k in 0..i {
                s -= self.chol[i][k] * v[k];
            }
            v[i] = s / self.chol[i][i];
        }
        let var = (self.kernel.cov(x, x) - v.iter().map(|t| t * t).sum::<f64>()).max(0.0);
        (mean, var)
    }

    pub fn noise_var(&self) -> f64 {
        self.noise_var
    }
}

fn norm_pdf(z: f64) -> f64 {
    (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

/// Standard normal CDF via erf approximation (Abramowitz–Stegun 7.1.26,
/// |error| <= 1.5e-7 — adequate for acquisition ranking, stated honestly).
pub fn norm_cdf(z: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.2316419 * z.abs());
    let poly = t
        * (0.319381530
            + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    let upper = norm_pdf(z) * poly;
    if z >= 0.0 {
        1.0 - upper
    } else {
        upper
    }
}

/// Acquisition function for minimization.
#[derive(Clone, Copy, Debug)]
pub enum Acquisition {
    /// Expected improvement over incumbent.
    ExpectedImprovement,
    /// Probability of improvement.
    ProbabilityOfImprovement,
    /// Lower confidence bound: mean - beta * sd.
    LowerConfidenceBound { beta: f64 },
}

impl Acquisition {
    /// Score to *minimize*. EI/PI are negated so one argmin serves all.
    pub fn score(&self, mean: f64, var: f64, best: f64) -> f64 {
        let sd = var.max(0.0).sqrt();
        match *self {
            Acquisition::LowerConfidenceBound { beta } => mean - beta * sd,
            Acquisition::ExpectedImprovement | Acquisition::ProbabilityOfImprovement => {
                if sd < 1e-12 {
                    return if mean < best { mean - best } else { 0.0 };
                }
                let z = (best - mean) / sd;
                match self {
                    Acquisition::ExpectedImprovement => {
                        -((best - mean) * norm_cdf(z) + sd * norm_pdf(z))
                    }
                    _ => -norm_cdf(z),
                }
            }
        }
    }
}

type Constraint = Box<dyn Fn(&[f64]) -> bool>;

/// One ledger entry: what was suggested/evaluated, in order. The ledger is
/// the experiment record; replaying it with the seed reproduces the run.
#[derive(Clone, Debug)]
pub struct Observation {
    pub x: Vec<f64>,
    pub y: f64,
}

/// Bayesian optimizer over a box, with optional hard constraints.
///
/// Constraints are a predicate: a candidate that fails it is never
/// suggested. If no feasible candidate is found in the sample budget,
/// `suggest` returns the best feasible point seen so far, or the box
/// centre if none — it never returns an infeasible point it knows about.
pub struct BayesOpt {
    bounds: Vec<(f64, f64)>,
    kernel: Kernel,
    noise_var: f64,
    acquisition: Acquisition,
    rng: Rng,
    ledger: Vec<Observation>,
    constraint: Option<Constraint>,
    candidates_per_suggest: usize,
}

impl BayesOpt {
    pub fn new(bounds: Vec<(f64, f64)>, kernel: Kernel, seed: u64) -> Self {
        Self {
            bounds,
            kernel,
            noise_var: 1e-6,
            acquisition: Acquisition::ExpectedImprovement,
            rng: Rng::new(seed),
            ledger: Vec::new(),
            constraint: None,
            candidates_per_suggest: 4096,
        }
    }

    pub fn with_acquisition(mut self, a: Acquisition) -> Self {
        self.acquisition = a;
        self
    }
    pub fn with_noise_var(mut self, v: f64) -> Self {
        self.noise_var = v;
        self
    }
    pub fn with_constraint(mut self, f: impl Fn(&[f64]) -> bool + 'static) -> Self {
        self.constraint = Some(Box::new(f));
        self
    }
    pub fn with_candidates(mut self, n: usize) -> Self {
        self.candidates_per_suggest = n;
        self
    }

    pub fn observe(&mut self, x: Vec<f64>, y: f64) {
        self.ledger.push(Observation { x, y });
    }
    pub fn ledger(&self) -> &[Observation] {
        &self.ledger
    }
    pub fn best(&self) -> Option<(Vec<f64>, f64)> {
        self.ledger
            .iter()
            .min_by(|a, b| a.y.partial_cmp(&b.y).unwrap_or(std::cmp::Ordering::Equal))
            .map(|o| (o.x.clone(), o.y))
    }

    fn feasible(&self, x: &[f64]) -> bool {
        self.constraint.as_ref().is_none_or(|f| f(x))
    }

    fn sample(&mut self) -> Vec<f64> {
        self.bounds
            .iter()
            .map(|(lo, hi)| lo + self.rng.next_f64() * (hi - lo))
            .collect()
    }

    /// Suggest the next point to evaluate. First suggestions (fewer than
    /// 2*dim+1 observations) are space-filling random feasible points;
    /// after that, acquisition argmin over sampled candidates plus local
    /// coordinate refinement.
    pub fn suggest(&mut self) -> Vec<f64> {
        let dim = self.bounds.len();
        if self.ledger.len() < 2 * dim + 1 {
            for _ in 0..self.candidates_per_suggest {
                let x = self.sample();
                if self.feasible(&x) {
                    return x;
                }
            }
            return self.fallback();
        }
        // Work in the unit cube with standardized y: lengthscales and EI
        // are then scale-free, which is what makes default hyperparameters
        // behave across problem scales.
        let bounds = self.bounds.clone();
        let scale = |x: &[f64]| -> Vec<f64> {
            x.iter()
                .zip(&bounds)
                .map(|(v, (lo, hi))| (v - lo) / (hi - lo))
                .collect()
        };
        let xs: Vec<Vec<f64>> = self.ledger.iter().map(|o| scale(&o.x)).collect();
        let raw_ys: Vec<f64> = self.ledger.iter().map(|o| o.y).collect();
        let y_mean = raw_ys.iter().sum::<f64>() / raw_ys.len() as f64;
        let y_sd = (raw_ys.iter().map(|y| (y - y_mean).powi(2)).sum::<f64>() / raw_ys.len() as f64)
            .sqrt()
            .max(1e-12);
        let ys: Vec<f64> = raw_ys.iter().map(|y| (y - y_mean) / y_sd).collect();
        let best = ys.iter().cloned().fold(f64::INFINITY, f64::min);
        let gp = Gp::fit(xs, &ys, self.kernel.clone(), self.noise_var);
        let acquisition = self.acquisition;
        let score = |x: &[f64]| {
            let (m, v) = gp.predict(&scale(x));
            acquisition.score(m, v, best)
        };
        let mut best_x: Option<Vec<f64>> = None;
        let mut best_s = f64::INFINITY;
        for _ in 0..self.candidates_per_suggest {
            let x = self.sample();
            if !self.feasible(&x) {
                continue;
            }
            let s = score(&x);
            if s < best_s {
                best_s = s;
                best_x = Some(x);
            }
        }
        let mut x = match best_x {
            Some(x) => x,
            None => return self.fallback(),
        };
        // Coordinate refinement with shrinking steps.
        let mut step: Vec<f64> = self.bounds.iter().map(|(lo, hi)| 0.1 * (hi - lo)).collect();
        for _ in 0..60 {
            let mut improved = false;
            for d in 0..dim {
                for sign in [1.0, -1.0] {
                    let mut cand = x.clone();
                    cand[d] = (cand[d] + sign * step[d]).clamp(self.bounds[d].0, self.bounds[d].1);
                    if self.feasible(&cand) && score(&cand) < best_s {
                        best_s = score(&cand);
                        x = cand;
                        improved = true;
                    }
                }
            }
            if !improved {
                for s in &mut step {
                    *s *= 0.5;
                }
                if step.iter().all(|s| *s < 1e-9) {
                    break;
                }
            }
        }
        x
    }

    fn fallback(&self) -> Vec<f64> {
        if let Some((x, _)) = self.best() {
            if self.feasible(&x) {
                return x;
            }
        }
        self.bounds.iter().map(|(lo, hi)| 0.5 * (lo + hi)).collect()
    }
}

impl BayesOpt {
    /// Lego stud: worst bound violation among observed points (0.0 = inside).
    pub fn max_constraint_error(&self) -> f64 {
        let mut worst = 0.0f64;
        for obs in &self.ledger {
            for (v, (lo, hi)) in obs.x.iter().zip(self.bounds.iter()) {
                worst = worst.max((lo - v).max(v - hi).max(0.0));
            }
        }
        worst
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gp_interpolates_training_points() {
        let xs = vec![vec![0.0], vec![1.0], vec![2.0]];
        let ys = vec![0.0, 1.0, 4.0];
        let gp = Gp::fit(xs, &ys, Kernel::rbf(1.0), 1e-8);
        let (m, v) = gp.predict(&[1.0]);
        assert!((m - 1.0).abs() < 1e-3, "mean {m}");
        assert!(v < 1e-3, "var {v}");
        let (_, v_far) = gp.predict(&[10.0]);
        assert!(v_far > 0.5, "far var {v_far}");
    }

    #[test]
    fn ei_rewards_uncertainty_and_improvement() {
        let ei = Acquisition::ExpectedImprovement;
        // Same mean, more variance -> lower (better) score.
        assert!(ei.score(0.0, 1.0, 0.0) < ei.score(0.0, 0.01, 0.0));
        // Lower mean -> better.
        assert!(ei.score(-1.0, 0.1, 0.0) < ei.score(1.0, 0.1, 0.0));
    }

    #[test]
    fn optimizer_finds_quadratic_minimum() {
        let mut opt = BayesOpt::new(vec![(-2.0, 2.0), (-2.0, 2.0)], Kernel::matern52(0.3), 7);
        for _ in 0..40 {
            let x = opt.suggest();
            let y = (x[0] - 0.3).powi(2) + (x[1] + 0.4).powi(2);
            opt.observe(x, y);
        }
        let (_, best_y) = opt.best().unwrap();
        assert!(best_y < 0.05, "best {best_y}");
    }

    #[test]
    fn hard_constraint_never_violated() {
        // Feasible region: x0 + x1 <= 0. Optimum of (x0-1)^2+(x1-1)^2 is
        // infeasible; suggestions must stay feasible regardless.
        let mut opt = BayesOpt::new(vec![(-2.0, 2.0), (-2.0, 2.0)], Kernel::rbf(0.3), 3)
            .with_constraint(|x| x[0] + x[1] <= 0.0);
        for _ in 0..40 {
            let x = opt.suggest();
            assert!(x[0] + x[1] <= 1e-9, "infeasible suggestion {x:?}");
            let y = (x[0] - 1.0).powi(2) + (x[1] - 1.0).powi(2);
            opt.observe(x, y);
        }
        let (_, best_y) = opt.best().unwrap();
        assert!(best_y < 2.2, "constrained best {best_y} (true min 2.0)");
    }

    #[test]
    fn deterministic_replay() {
        let run = || {
            let mut opt = BayesOpt::new(vec![(-1.0, 1.0)], Kernel::rbf(0.3), 99);
            let mut out = Vec::new();
            for _ in 0..15 {
                let x = opt.suggest();
                out.push(x[0]);
                opt.observe(x.clone(), x[0].sin());
            }
            out
        };
        assert_eq!(run(), run());
    }
}
