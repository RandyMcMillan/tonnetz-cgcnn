use tonnetz_cgcnn::run_pipeline;

const MODEL_SEED: u64 = 0x5EED_2026_1203;
const EPOCHS: usize = 600;
const LEARNING_RATE: f64 = 0.012;
const SHOW_TOP: usize = 12;

fn main() {
    println!("=== 1. TRAINING HARMONIC-TONNETZ CGCNN SURROGATE ===");
    let (final_mse, predictions) = run_pipeline(SHOW_TOP, MODEL_SEED, EPOCHS, LEARNING_RATE);
    println!(
        "Trained on 5 OPTIMADE prototype graphs (14D node, 10D edge) | Final MSE: {:.6}\n",
        final_mse
    );

    println!("=== 2. CANDIDATE SCREENING & CGCNN PROPERTY PREDICTIONS ===");
    println!(
        "{:<10} {:<19} {:<7} {:<8} {:<15} {:<12}",
        "Formula", "Prototype", "Mod9", "Score", "Pred ΔHf (eV)", "Pred Eg (eV)"
    );
    println!("{}", "-".repeat(76));

    for p in &predictions {
        println!(
            "{:<10} {:<19} {:<7} {:<8.3} {:>+10.3}      {:>8.2}",
            p.formula, p.prototype, p.mod9_spoke_sum, p.stability_score, p.pred_hf_ev, p.pred_eg_ev
        );
    }
}
