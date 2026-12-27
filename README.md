# bayesopt-core

Bayesian optimization core in pure Rust, zero dependencies: a
Gaussian-process surrogate, acquisition functions, hard-constraint
candidate filtering, and a deterministic experiment ledger.

## Why this exists

Adaptive experimentation — fit a surrogate to costly evaluations, let an
acquisition function choose the next experiment — is proven valuable
(BoTorch/Ax in Python, Meta's experimentation platform). On crates.io
(checked 2026-12-27) `bayesian-optimization` search returned **0 hits** and
the name itself 404s; Gaussian-process crates are small and unconnected to
any acquisition loop. Agents and embedded systems that cannot carry a
Python/PyTorch stack had nothing to call. This is that missing core.

The stance is constraint-first: a candidate that violates a hard
constraint is **never suggested**, however attractive its acquisition
value. Budgets and safety limits are not penalties to be traded off; they
are the boundary of the feasible set.

## The mathematics

A Gaussian process places a prior over functions, `f ~ GP(m, k)`, with
kernel `k` (RBF or Matérn-5/2, per-dimension lengthscales). Given
observations `(X, y)` with noise variance `σ²`, the posterior at `x` is
Gaussian with

```
mean(x) = m + k(x,X) [K + σ²I]⁻¹ (y − m)
var(x)  = k(x,x) − k(x,X) [K + σ²I]⁻¹ k(X,x)
```

computed exactly via Cholesky factorization. The next point minimizes an
acquisition score; for expected improvement over incumbent `f⁺`,

```
EI(x) = (f⁺ − μ) Φ(z) + σ φ(z),   z = (f⁺ − μ)/σ
```

with `Φ, φ` the standard normal CDF/PDF. Probability of improvement and
lower-confidence-bound (`μ − βσ`) are also provided. Candidate search is
seeded random sampling over the box (feasible points only) plus coordinate
refinement — deterministic given the seed, so a run replays exactly from
its ledger.

## Usage

```toml
[dependencies]
bayesopt-core = "0.1"
```

```rust
use bayesopt_core::{BayesOpt, Kernel};

let mut opt = BayesOpt::new(vec![(-2.0, 2.0), (-2.0, 2.0)], Kernel::matern52(0.3), 42)
    .with_constraint(|x| x[0] + x[1] <= 1.0); // hard budget, never violated

for _ in 0..40 {
    let x = opt.suggest();
    let y = expensive_experiment(&x);
    opt.observe(x, y);
}
let (best_x, best_y) = opt.best().unwrap();
```

## Honest limitations

- Exact GP inference is O(n³) in observations; practical to a few
  thousand. No sparse/inducing-point approximations yet.
- Hyperparameters (lengthscales, noise) are caller-supplied; no marginal-
  likelihood fitting yet. Inputs are scaled to the unit cube and outputs
  standardized internally, so lengthscales are in normalized units
  (0.2–0.3 is a sane start) and signal variance is 1.
- Acquisition optimization is sampling + local refinement, not gradient
  based; in high dimensions (>~20) raise `with_candidates`.
- Single-objective only; no multi-objective (qEHVI) or batch (qEI)
  acquisition yet. Constraints are feasibility predicates, not modeled
  constraint GPs — a constraint that is itself expensive to evaluate
  belongs in a future constrained-EI extension.
- `norm_cdf` uses the Abramowitz–Stegun approximation (|error| ≤ 1.5e-7),
  adequate for ranking, not for tail-probability accounting.

## Interconnections

Part of the SuperInstance constraint-theory programme: the ledger is the
experiment record (see synergy-brainstorming), hard constraints are budget
boundaries in the conservation-core sense, and deterministic replay is the
same discipline as the proving-ground checksums across the fleet.

## Proving ground

Branin–Hoo (true min 0.3979), 60 evaluations, seed 20261227, Matérn-5/2
lengthscale 0.25: best **0.9949**. Honest reading: the loop works and
improves monotonically, but fixed hyperparameters leave value on the
table versus BoTorch's fitted GPs — marginal-likelihood fitting is the
first upgrade that matters.

MIT licensed.
