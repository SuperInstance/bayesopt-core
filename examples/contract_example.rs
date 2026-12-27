// Compile-verified copy of the CONTRACT.md example.
fn main() {
    use bayesopt_core::{BayesOpt, Kernel};
    let mut opt = BayesOpt::new(vec![(-2.0, 2.0), (-2.0, 2.0)], Kernel::matern52(0.25), 42);
    opt.observe(vec![0.0, 0.0], 1.0);
    let next = opt.suggest();
    assert_eq!(next.len(), 2);
}
