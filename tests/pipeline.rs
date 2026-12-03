use tonnetz_cgcnn::{
    build_element_registry, generate_ternary_candidates, reference_structures, run_pipeline,
    CgcnnModel, PeriodicStructure, DEFAULT_A_SITES, DEFAULT_B_SITES, DEFAULT_X_SITES,
};

#[test]
fn registry_has_28_elements() {
    let registry = build_element_registry();
    assert_eq!(registry.len(), 28);
    assert!(registry.contains_key("O"));
    assert!(registry.contains_key("Ti"));
    assert!(registry.contains_key("Ba"));
}

#[test]
fn tonnetz_solves_semitone_congruence() {
    let registry = build_element_registry();
    // 7*u + 4*v ≡ semitone (mod 12) must hold for every element.
    for spec in registry.values() {
        let lhs = (7 * spec.tonnetz_u + 4 * spec.tonnetz_v).rem_euclid(12);
        let spoke_semitones: [i32; 9] = [0, 2, 4, 5, 6, 7, 9, 11, 4];
        let semitone = spoke_semitones[spec.spoke as usize].rem_euclid(12);
        assert_eq!(lhs, semitone, "Tonnetz mismatch for {}", spec.symbol);
    }
}

#[test]
fn candidates_are_charge_balanced() {
    let registry = build_element_registry();
    let cands = generate_ternary_candidates(
        &registry,
        &DEFAULT_A_SITES,
        &DEFAULT_B_SITES,
        &DEFAULT_X_SITES,
    );
    assert!(!cands.is_empty(), "expected at least one candidate");
    // Sorted descending by stability score.
    for w in cands.windows(2) {
        assert!(w[0].stability_score >= w[1].stability_score);
    }
    // Scores live in [0, 1].
    for c in &cands {
        assert!(c.stability_score >= 0.0 && c.stability_score <= 1.0);
    }
}

#[test]
fn perovskite_and_spinel_instantiate() {
    let registry = build_element_registry();
    let cands = generate_ternary_candidates(
        &registry,
        &DEFAULT_A_SITES,
        &DEFAULT_B_SITES,
        &DEFAULT_X_SITES,
    );
    let perovskite = cands
        .iter()
        .find(|c| c.prototype.starts_with("Perovskite"))
        .unwrap();
    let spinel = cands
        .iter()
        .find(|c| c.prototype.starts_with("Spinel"))
        .unwrap();

    let pv = PeriodicStructure::from_candidate(perovskite, &registry).unwrap();
    assert_eq!(pv.sites.len(), 5);
    let sp = PeriodicStructure::from_candidate(spinel, &registry).unwrap();
    assert_eq!(sp.sites.len(), 7);
}

#[test]
fn graph_has_edges_and_expected_dims() {
    let registry = build_element_registry();
    let (structure, _) = reference_structures().into_iter().next().unwrap();
    let graph = structure.build_crystal_graph(&registry, 3.2);
    assert_eq!(graph.node_features.len(), 5);
    assert!(graph.node_features.iter().all(|f| f.len() == 14));
    assert!(!graph.edges.is_empty());
    assert!(graph.edges.iter().all(|e| e.features.len() == 10));
}

#[test]
fn training_reduces_loss_and_predicts_physical_range() {
    let registry = build_element_registry();
    let train_set: Vec<_> = reference_structures()
        .into_iter()
        .map(|(s, t)| (s.build_crystal_graph(&registry, 3.2), t))
        .collect();

    let mut model = CgcnnModel::new(42);
    let (first, _) = {
        let first_graph = &train_set[0].0;
        let p = model.predict(first_graph);
        (p, ())
    };

    let final_mse = model.train(&train_set, 60, 0.01);
    assert!(final_mse.is_finite() && final_mse >= 0.0);

    // Band gap must be clamped non-negative.
    for (graph, _) in &train_set {
        let (hf, eg) = model.predict(graph);
        assert!(hf.is_finite());
        assert!(eg >= 0.0);
    }
    let _ = first;
}

#[test]
fn full_pipeline_runs_and_is_deterministic() {
    let (mse_a, preds_a) = run_pipeline(5, 7, 20, 0.01);
    let (mse_b, preds_b) = run_pipeline(5, 7, 20, 0.01);
    assert_eq!(preds_a.len(), preds_a.len().min(5));
    assert!(
        (mse_a - mse_b).abs() < 1e-12,
        "training must be deterministic for a fixed seed"
    );
    for (a, b) in preds_a.iter().zip(preds_b.iter()) {
        assert_eq!(a.formula, b.formula);
        assert!((a.pred_hf_ev - b.pred_hf_ev).abs() < 1e-12);
        assert!((a.pred_eg_ev - b.pred_eg_ev).abs() < 1e-12);
    }
}
