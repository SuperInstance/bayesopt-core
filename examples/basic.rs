use bayesopt_core::{Acquisition, BayesOpt, Kernel};

fn branin(x: &[f64]) -> f64 {
    // Branin-Hoo, global min ~0.3979, domain scaled to [-2,2]^2 roughly.
    let x1 = 7.5 * x[0] + 2.5;
    let x2 = 7.5 * x[1] + 7.5;
    let a = 1.0;
    let b = 5.1 / (4.0 * std::f64::consts::PI.powi(2));
    let c = 5.0 / std::f64::consts::PI;
    let r = 6.0;
    let s = 10.0;
    let t = 1.0 / (8.0 * std::f64::consts::PI);
    a * (x2 - b * x1 * x1 + c * x1 - r).powi(2) + s * (1.0 - t) * x1.cos() + s
}

fn main() {
    let mut opt = BayesOpt::new(
        vec![(-2.0, 2.0), (-2.0, 2.0)],
        Kernel::matern52(0.25),
        20261227,
    )
    .with_acquisition(Acquisition::ExpectedImprovement);
    for i in 0..60 {
        let x = opt.suggest();
        let y = branin(&x);
        opt.observe(x, y);
        if i % 10 == 9 {
            println!("after {} evals best = {:.4}", i + 1, opt.best().unwrap().1);
        }
    }
    let (x, y) = opt.best().unwrap();
    println!("best {y:.4} at {x:?} (true min 0.3979)");
}
