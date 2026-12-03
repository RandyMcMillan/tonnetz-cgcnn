//! Harmonic-Tonnetz CGCNN surrogate.
//!
//! A dependency-free (std-only) crystal property predictor:
//! 1. A harmonic-quantum periodic table mapping elements to base-9 spokes and
//!    Tonnetz (fifths/major-thirds) lattice coordinates.
//! 2. Charge-balanced ternary candidate enumeration (perovskite, spinel,
//!    delafossite, half-Heusler prototypes).
//! 3. A periodic crystal-graph encoder with RBF edge features.
//! 4. A gated graph convolutional network (CGCNN) trained by exact SGD
//!    backpropagation to predict formation energy and band gap.

// Index-based loops over small fixed-size weight matrices are deliberate in
// this numeric kernel; iterator rewrites hurt readability without perf gains.
#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;
use std::f64::consts::PI;

// ============================================================================
// 1. HARMONIC-QUANTUM PERIODIC TABLE & TONNETZ COORDINATE ENGINE
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrbitalBlock {
    S,
    P,
    D,
    F,
}

#[derive(Debug, Clone)]
pub struct ElementSpec {
    pub z: u8,
    pub symbol: &'static str,
    pub period: u8, // Quantum shell n (1..=7)
    pub spoke: u8,  // Base-9 spoke k (0..=8; 0 == 9 Noble Gas)
    pub block: OrbitalBlock,
    pub nominal_valence: i8, // Primary oxidation state for charge balance
    pub electronegativity: f64,
    pub covalent_radius_ang: f64,
    pub tonnetz_u: i32, // Fifths lattice coordinate
    pub tonnetz_v: i32, // Major thirds lattice coordinate
    pub theta_rad: f64, // Base-9 polar angle
}

const SPOKE_SEMITONES: [i32; 9] = [0, 2, 4, 5, 6, 7, 9, 11, 4];

fn solve_tonnetz_uv(semitone: i32) -> (i32, i32) {
    let target = semitone.rem_euclid(12);
    let (mut best_u, mut best_v, mut best_norm) = (0, 0, i32::MAX);
    for u in -6_i32..=6 {
        for v in -6_i32..=6 {
            if (7 * u + 4 * v).rem_euclid(12) == target {
                let norm = u * u + v * v;
                if norm < best_norm {
                    best_norm = norm;
                    best_u = u;
                    best_v = v;
                }
            }
        }
    }
    (best_u, best_v)
}

type RawElement = (u8, &'static str, u8, u8, OrbitalBlock, i8, f64, f64);

pub fn build_element_registry() -> HashMap<&'static str, ElementSpec> {
    let raw: [RawElement; 28] = [
        (1, "H", 1, 1, OrbitalBlock::S, 1, 2.20, 0.31),
        (3, "Li", 2, 1, OrbitalBlock::S, 1, 0.98, 1.28),
        (4, "Be", 2, 2, OrbitalBlock::S, 2, 1.57, 0.96),
        (5, "B", 2, 3, OrbitalBlock::P, 3, 2.04, 0.84),
        (6, "C", 2, 4, OrbitalBlock::P, 4, 2.55, 0.76),
        (7, "N", 2, 5, OrbitalBlock::P, -3, 3.04, 0.71),
        (8, "O", 2, 6, OrbitalBlock::P, -2, 3.44, 0.66),
        (9, "F", 2, 7, OrbitalBlock::P, -1, 3.98, 0.57),
        (11, "Na", 3, 1, OrbitalBlock::S, 1, 0.93, 1.66),
        (12, "Mg", 3, 2, OrbitalBlock::S, 2, 1.31, 1.41),
        (13, "Al", 3, 3, OrbitalBlock::P, 3, 1.61, 1.21),
        (14, "Si", 3, 4, OrbitalBlock::P, 4, 1.90, 1.11),
        (15, "P", 3, 5, OrbitalBlock::P, -3, 2.19, 1.07),
        (16, "S", 3, 6, OrbitalBlock::P, -2, 2.58, 1.05),
        (17, "Cl", 3, 7, OrbitalBlock::P, -1, 3.16, 1.02),
        (19, "K", 4, 1, OrbitalBlock::S, 1, 0.82, 2.03),
        (20, "Ca", 4, 2, OrbitalBlock::S, 2, 1.00, 1.76),
        (22, "Ti", 4, 8, OrbitalBlock::D, 4, 1.54, 1.60),
        (26, "Fe", 4, 8, OrbitalBlock::D, 3, 1.83, 1.32),
        (29, "Cu", 4, 8, OrbitalBlock::D, 2, 1.90, 1.32),
        (30, "Zn", 4, 8, OrbitalBlock::D, 2, 1.65, 1.22),
        (31, "Ga", 4, 3, OrbitalBlock::P, 3, 1.81, 1.22),
        (32, "Ge", 4, 4, OrbitalBlock::P, 4, 2.01, 1.20),
        (33, "As", 4, 5, OrbitalBlock::P, -3, 2.18, 1.19),
        (34, "Se", 4, 6, OrbitalBlock::P, -2, 2.55, 1.20),
        (38, "Sr", 5, 2, OrbitalBlock::S, 2, 0.95, 1.95),
        (56, "Ba", 6, 2, OrbitalBlock::S, 2, 0.89, 2.15),
        (57, "La", 6, 8, OrbitalBlock::F, 3, 1.10, 2.07),
    ];

    let mut map = HashMap::new();
    for (z, sym, period, spoke, block, val, en, rad) in raw {
        let semitone = SPOKE_SEMITONES[spoke as usize];
        let (u, v) = solve_tonnetz_uv(semitone);
        let theta_rad = (spoke as f64) * (2.0 * PI / 9.0);
        map.insert(
            sym,
            ElementSpec {
                z,
                symbol: sym,
                period,
                spoke,
                block,
                nominal_valence: val,
                electronegativity: en,
                covalent_radius_ang: rad,
                tonnetz_u: u,
                tonnetz_v: v,
                theta_rad,
            },
        );
    }
    map
}

// ============================================================================
// 2. CANDIDATE-FORMULA & PROTOTYPE TEMPLATE GENERATOR
// ============================================================================

#[derive(Debug, Clone)]
pub struct CandidateCompound {
    pub formula: String,
    pub prototype: &'static str,
    pub a_sym: &'static str,
    pub b_sym: &'static str,
    pub x_sym: &'static str,
    pub tonnetz_perimeter: f64,
    pub mod9_spoke_sum: u32,
    pub electronegativity_span: f64,
    pub stability_score: f64,
}

fn tonnetz_dist(a: &ElementSpec, b: &ElementSpec) -> f64 {
    let du = (a.tonnetz_u - b.tonnetz_u) as f64;
    let dv = (a.tonnetz_v - b.tonnetz_v) as f64;
    (du * du + dv * dv + du * dv).sqrt()
}

pub fn generate_ternary_candidates(
    registry: &HashMap<&'static str, ElementSpec>,
    a_site_pool: &[&'static str],
    b_site_pool: &[&'static str],
    x_site_pool: &[&'static str],
) -> Vec<CandidateCompound> {
    let prototypes: [(&str, i8, i8, i8); 4] = [
        ("Perovskite (ABX3)", 1, 1, 3),
        ("Spinel (AB2X4)", 1, 2, 4),
        ("Delafossite (ABX2)", 1, 1, 2),
        ("Half-Heusler (ABX)", 1, 1, 1),
    ];

    let mut candidates = Vec::new();

    for &a_sym in a_site_pool {
        for &b_sym in b_site_pool {
            if a_sym == b_sym {
                continue;
            }
            for &x_sym in x_site_pool {
                if x_sym == a_sym || x_sym == b_sym {
                    continue;
                }
                let a = &registry[a_sym];
                let b = &registry[b_sym];
                let x = &registry[x_sym];

                if x.electronegativity <= a.electronegativity
                    || x.electronegativity <= b.electronegativity
                {
                    continue;
                }

                for &(proto_name, ca, cb, cx) in &prototypes {
                    let net_charge = (ca * a.nominal_valence)
                        + (cb * b.nominal_valence)
                        + (cx * x.nominal_valence);

                    if net_charge != 0 {
                        continue;
                    }

                    let radius_ratio = a.covalent_radius_ang / b.covalent_radius_ang;
                    if proto_name.starts_with("Perovskite") && radius_ratio < 1.05 {
                        continue;
                    }

                    let perimeter = tonnetz_dist(a, b) + tonnetz_dist(b, x) + tonnetz_dist(x, a);
                    let mod9_sum = ((ca as u32) * (a.spoke as u32)
                        + (cb as u32) * (b.spoke as u32)
                        + (cx as u32) * (x.spoke as u32))
                        % 9;
                    let en_span =
                        x.electronegativity - a.electronegativity.min(b.electronegativity);

                    let harmonic_compactness = 1.0 / (1.0 + perimeter);
                    let mod9_bonus = if mod9_sum == 0 || mod9_sum == 8 {
                        0.15
                    } else {
                        0.0
                    };
                    let stability_score =
                        (0.55 * harmonic_compactness + 0.30 * (en_span / 3.5) + mod9_bonus)
                            .min(1.0);

                    let fmt_count = |n: i8| if n == 1 { String::new() } else { n.to_string() };
                    let formula = format!(
                        "{}{}{}{}{}{}",
                        a.symbol,
                        fmt_count(ca),
                        b.symbol,
                        fmt_count(cb),
                        x.symbol,
                        fmt_count(cx)
                    );

                    candidates.push(CandidateCompound {
                        formula,
                        prototype: proto_name,
                        a_sym,
                        b_sym,
                        x_sym,
                        tonnetz_perimeter: perimeter,
                        mod9_spoke_sum: mod9_sum,
                        electronegativity_span: en_span,
                        stability_score,
                    });
                }
            }
        }
    }

    candidates.sort_by(|x, y| y.stability_score.partial_cmp(&x.stability_score).unwrap());
    candidates
}

// ============================================================================
// 3. PERIODIC CRYSTAL GRAPH ENCODER & PROTOTYPE TEMPLATE INSTANTIATOR
// ============================================================================

#[derive(Debug, Clone)]
pub struct CrystalSite {
    pub symbol: String,
    pub frac_coords: [f64; 3],
}

#[derive(Debug, Clone)]
pub struct PeriodicStructure {
    pub id: String,
    pub formula: String,
    pub lattice_vectors: [[f64; 3]; 3],
    pub sites: Vec<CrystalSite>,
}

#[derive(Debug, Clone)]
pub struct GraphEdge {
    pub src_idx: usize,
    pub dst_idx: usize,
    pub image_offset: [i32; 3],
    pub distance_ang: f64,
    pub features: [f64; 10],
}

#[derive(Debug, Clone)]
pub struct CrystalGraph {
    pub structure_id: String,
    pub formula: String,
    pub node_features: Vec<[f64; 14]>,
    pub edges: Vec<GraphEdge>,
}

impl PeriodicStructure {
    /// Instantiates a cubic Perovskite (Pm-3m) or primitive Spinel (Fd-3m) unit cell
    /// with lattice parameter estimated from constituent covalent radii.
    pub fn from_candidate(
        cand: &CandidateCompound,
        registry: &HashMap<&'static str, ElementSpec>,
    ) -> Option<Self> {
        let a_spec = &registry[cand.a_sym];
        let b_spec = &registry[cand.b_sym];
        let x_spec = &registry[cand.x_sym];

        if cand.prototype.starts_with("Perovskite") {
            // Cubic perovskite lattice parameter: a ≈ 2 * (r_B + r_X) * 0.88
            let a =
                (2.0 * (b_spec.covalent_radius_ang + x_spec.covalent_radius_ang) * 0.88).max(3.65);
            Some(Self {
                id: format!("gen-perovskite-{}", cand.formula),
                formula: cand.formula.clone(),
                lattice_vectors: [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
                sites: vec![
                    CrystalSite {
                        symbol: cand.a_sym.into(),
                        frac_coords: [0.0, 0.0, 0.0],
                    },
                    CrystalSite {
                        symbol: cand.b_sym.into(),
                        frac_coords: [0.5, 0.5, 0.5],
                    },
                    CrystalSite {
                        symbol: cand.x_sym.into(),
                        frac_coords: [0.5, 0.5, 0.0],
                    },
                    CrystalSite {
                        symbol: cand.x_sym.into(),
                        frac_coords: [0.5, 0.0, 0.5],
                    },
                    CrystalSite {
                        symbol: cand.x_sym.into(),
                        frac_coords: [0.0, 0.5, 0.5],
                    },
                ],
            })
        } else if cand.prototype.starts_with("Spinel") {
            // Primitive rhombohedral/cubic-subcell representation of AB2X4 (7-atom formula unit)
            let a = (2.2
                * (a_spec.covalent_radius_ang
                    + b_spec.covalent_radius_ang
                    + x_spec.covalent_radius_ang))
                .max(5.60);
            Some(Self {
                id: format!("gen-spinel-{}", cand.formula),
                formula: cand.formula.clone(),
                lattice_vectors: [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
                sites: vec![
                    CrystalSite {
                        symbol: cand.a_sym.into(),
                        frac_coords: [0.125, 0.125, 0.125],
                    },
                    CrystalSite {
                        symbol: cand.b_sym.into(),
                        frac_coords: [0.5, 0.5, 0.5],
                    },
                    CrystalSite {
                        symbol: cand.b_sym.into(),
                        frac_coords: [0.5, 0.25, 0.25],
                    },
                    CrystalSite {
                        symbol: cand.x_sym.into(),
                        frac_coords: [0.26, 0.26, 0.26],
                    },
                    CrystalSite {
                        symbol: cand.x_sym.into(),
                        frac_coords: [0.26, 0.74, 0.74],
                    },
                    CrystalSite {
                        symbol: cand.x_sym.into(),
                        frac_coords: [0.74, 0.26, 0.74],
                    },
                    CrystalSite {
                        symbol: cand.x_sym.into(),
                        frac_coords: [0.74, 0.74, 0.26],
                    },
                ],
            })
        } else {
            None
        }
    }

    pub fn frac_to_cart(&self, frac: [f64; 3]) -> [f64; 3] {
        let mut cart = [0.0; 3];
        for i in 0..3 {
            cart[i] = frac[0] * self.lattice_vectors[0][i]
                + frac[1] * self.lattice_vectors[1][i]
                + frac[2] * self.lattice_vectors[2][i];
        }
        cart
    }

    pub fn build_crystal_graph(
        &self,
        registry: &HashMap<&'static str, ElementSpec>,
        cutoff_ang: f64,
    ) -> CrystalGraph {
        let mut node_features = Vec::with_capacity(self.sites.len());

        for site in &self.sites {
            let spec = &registry[site.symbol.as_str()];
            let feat: [f64; 14] = [
                (spec.z as f64) / 118.0,
                (spec.period as f64) / 7.0,
                spec.theta_rad.cos(),
                spec.theta_rad.sin(),
                (spec.tonnetz_u as f64) / 6.0,
                (spec.tonnetz_v as f64) / 6.0,
                if spec.block == OrbitalBlock::S {
                    1.0
                } else {
                    0.0
                },
                if spec.block == OrbitalBlock::P {
                    1.0
                } else {
                    0.0
                },
                if spec.block == OrbitalBlock::D {
                    1.0
                } else {
                    0.0
                },
                if spec.block == OrbitalBlock::F {
                    1.0
                } else {
                    0.0
                },
                (spec.nominal_valence as f64) / 4.0,
                spec.electronegativity / 4.0,
                spec.covalent_radius_ang / 2.5,
                (spec.spoke as f64) / 9.0,
            ];
            node_features.push(feat);
        }

        let rbf_centers = [0.8, 1.4, 2.0, 2.6, 3.2, 3.8];
        let gamma = 4.0;
        let mut edges = Vec::new();

        for i in 0..self.sites.len() {
            let spec_i = &registry[self.sites[i].symbol.as_str()];
            let pos_i = self.frac_to_cart(self.sites[i].frac_coords);

            for j in 0..self.sites.len() {
                let spec_j = &registry[self.sites[j].symbol.as_str()];

                for nx in -1..=1 {
                    for ny in -1..=1 {
                        for nz in -1..=1 {
                            if i == j && nx == 0 && ny == 0 && nz == 0 {
                                continue;
                            }
                            let shifted_frac = [
                                self.sites[j].frac_coords[0] + (nx as f64),
                                self.sites[j].frac_coords[1] + (ny as f64),
                                self.sites[j].frac_coords[2] + (nz as f64),
                            ];
                            let pos_j = self.frac_to_cart(shifted_frac);
                            let dx = pos_j[0] - pos_i[0];
                            let dy = pos_j[1] - pos_i[1];
                            let dz = pos_j[2] - pos_i[2];
                            let dist = (dx * dx + dy * dy + dz * dz).sqrt();

                            if dist > 1e-6 && dist <= cutoff_ang {
                                let mut e_feat = [0.0; 10];
                                for (k, &mu) in rbf_centers.iter().enumerate() {
                                    e_feat[k] = (-gamma * (dist - mu).powi(2)).exp();
                                }
                                e_feat[6] = ((spec_j.tonnetz_u - spec_i.tonnetz_u) as f64) / 6.0;
                                e_feat[7] = ((spec_j.tonnetz_v - spec_i.tonnetz_v) as f64) / 6.0;
                                e_feat[8] =
                                    ((spec_j.spoke as i32 - spec_i.spoke as i32) as f64) / 9.0;
                                e_feat[9] =
                                    (spec_j.electronegativity - spec_i.electronegativity) / 4.0;

                                edges.push(GraphEdge {
                                    src_idx: i,
                                    dst_idx: j,
                                    image_offset: [nx, ny, nz],
                                    distance_ang: dist,
                                    features: e_feat,
                                });
                            }
                        }
                    }
                }
            }
        }

        CrystalGraph {
            structure_id: self.id.clone(),
            formula: self.formula.clone(),
            node_features,
            edges,
        }
    }
}

// ============================================================================
// 4. CGCNN MESSAGE-PASSING NEURAL NETWORK (GATED EDGE CONVOLUTION + READOUT)
// ============================================================================

const NODE_DIM: usize = 14;
const EDGE_DIM: usize = 10;
const HIDDEN_DIM: usize = 24;
const CONCAT_DIM: usize = HIDDEN_DIM * 2 + EDGE_DIM; // 58D edge-pair interaction vector
const TARGET_DIM: usize = 2; // [formation_energy_eV_per_atom, band_gap_eV]

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp())
}

#[inline]
fn softplus(x: f64) -> f64 {
    let xc = x.clamp(-30.0, 30.0);
    (1.0 + xc.exp()).ln()
}

/// Deterministic Xorshift64 PRNG for reproducible weight initialization
struct Xorshift64(u64);
impl Xorshift64 {
    fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 11) as f64) / ((1_u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// Forward pass intermediate cache for exact backpropagation
struct ForwardCache {
    h0: Vec<[f64; HIDDEN_DIM]>,
    z_cat: Vec<[f64; CONCAT_DIM]>,
    gate_pre: Vec<[f64; HIDDEN_DIM]>,
    core_pre: Vec<[f64; HIDDEN_DIM]>,
    #[allow(dead_code)]
    h1: Vec<[f64; HIDDEN_DIM]>,
    pooled: [f64; HIDDEN_DIM],
}

pub struct CgcnnModel {
    // Node embedding layer: 14D -> 24D
    w_emb: [[f64; NODE_DIM]; HIDDEN_DIM],
    b_emb: [f64; HIDDEN_DIM],
    // Gated CGCNN interaction layer: 58D -> 24D gate + 24D core
    w_gate: [[f64; CONCAT_DIM]; HIDDEN_DIM],
    b_gate: [f64; HIDDEN_DIM],
    w_core: [[f64; CONCAT_DIM]; HIDDEN_DIM],
    b_core: [f64; HIDDEN_DIM],
    // Global pooling readout head: 24D -> 2D [Delta_Hf, E_g]
    w_out: [[f64; HIDDEN_DIM]; TARGET_DIM],
    b_out: [f64; TARGET_DIM],
}

impl CgcnnModel {
    pub fn new(seed: u64) -> Self {
        let mut rng = Xorshift64(seed);
        let mut w_emb = [[0.0; NODE_DIM]; HIDDEN_DIM];
        for r in 0..HIDDEN_DIM {
            for c in 0..NODE_DIM {
                w_emb[r][c] = rng.next_f64() * (2.0 / (NODE_DIM as f64)).sqrt();
            }
        }

        let mut w_gate = [[0.0; CONCAT_DIM]; HIDDEN_DIM];
        let mut w_core = [[0.0; CONCAT_DIM]; HIDDEN_DIM];
        for r in 0..HIDDEN_DIM {
            for c in 0..CONCAT_DIM {
                w_gate[r][c] = rng.next_f64() * (1.0 / (CONCAT_DIM as f64)).sqrt();
                w_core[r][c] = rng.next_f64() * (1.0 / (CONCAT_DIM as f64)).sqrt();
            }
        }

        let mut w_out = [[0.0; HIDDEN_DIM]; TARGET_DIM];
        for r in 0..TARGET_DIM {
            for c in 0..HIDDEN_DIM {
                w_out[r][c] = rng.next_f64() * 0.25;
            }
        }

        Self {
            w_emb,
            b_emb: [0.0; HIDDEN_DIM],
            w_gate,
            b_gate: [0.0; HIDDEN_DIM],
            w_core,
            b_core: [0.0; HIDDEN_DIM],
            w_out,
            b_out: [-2.0, 2.0], // Prior center near typical oxide/halide energy scales
        }
    }

    fn forward_with_cache(&self, graph: &CrystalGraph) -> ([f64; TARGET_DIM], ForwardCache) {
        let n_nodes = graph.node_features.len();
        let n_edges = graph.edges.len();

        // 1. Node embedding: h0_i = softplus(W_emb * x_i + b_emb)
        let mut h0 = vec![[0.0; HIDDEN_DIM]; n_nodes];
        for (i, x) in graph.node_features.iter().enumerate() {
            for r in 0..HIDDEN_DIM {
                let mut sum = self.b_emb[r];
                for c in 0..NODE_DIM {
                    sum += self.w_emb[r][c] * x[c];
                }
                h0[i][r] = softplus(sum);
            }
        }

        // 2. CGCNN Gated Edge Convolution:
        //    m_{ij} = sigmoid(W_gate * [h_i || h_j || e_{ij}] + b_gate)
        //           * softplus(W_core * [h_i || h_j || e_{ij}] + b_core)
        let mut z_cat = vec![[0.0; CONCAT_DIM]; n_edges];
        let mut gate_pre = vec![[0.0; HIDDEN_DIM]; n_edges];
        let mut core_pre = vec![[0.0; HIDDEN_DIM]; n_edges];
        let mut agg = vec![[0.0; HIDDEN_DIM]; n_nodes];

        for (e_idx, edge) in graph.edges.iter().enumerate() {
            let mut z = [0.0; CONCAT_DIM];
            z[..HIDDEN_DIM].copy_from_slice(&h0[edge.src_idx]);
            z[HIDDEN_DIM..(2 * HIDDEN_DIM)].copy_from_slice(&h0[edge.dst_idx]);
            z[(2 * HIDDEN_DIM)..].copy_from_slice(&edge.features);
            z_cat[e_idx] = z;

            for r in 0..HIDDEN_DIM {
                let mut gp = self.b_gate[r];
                let mut cp = self.b_core[r];
                for c in 0..CONCAT_DIM {
                    gp += self.w_gate[r][c] * z[c];
                    cp += self.w_core[r][c] * z[c];
                }
                gate_pre[e_idx][r] = gp;
                core_pre[e_idx][r] = cp;
                agg[edge.src_idx][r] += sigmoid(gp) * softplus(cp);
            }
        }

        // Residual update: h1_i = h0_i + agg_i / max(1, deg(i))
        let mut deg = vec![0.0_f64; n_nodes];
        for edge in &graph.edges {
            deg[edge.src_idx] += 1.0;
        }
        let mut h1 = vec![[0.0; HIDDEN_DIM]; n_nodes];
        for i in 0..n_nodes {
            let d = deg[i].max(1.0);
            for r in 0..HIDDEN_DIM {
                h1[i][r] = h0[i][r] + agg[i][r] / d;
            }
        }

        // 3. Global Mean Pooling over unit cell atoms
        let mut pooled = [0.0; HIDDEN_DIM];
        let inv_n = 1.0 / (n_nodes.max(1) as f64);
        for i in 0..n_nodes {
            for r in 0..HIDDEN_DIM {
                pooled[r] += h1[i][r] * inv_n;
            }
        }

        // 4. Readout projection
        let mut pred = [0.0; TARGET_DIM];
        for t in 0..TARGET_DIM {
            let mut sum = self.b_out[t];
            for r in 0..HIDDEN_DIM {
                sum += self.w_out[t][r] * pooled[r];
            }
            pred[t] = sum;
        }

        (
            pred,
            ForwardCache {
                h0,
                z_cat,
                gate_pre,
                core_pre,
                h1,
                pooled,
            },
        )
    }

    pub fn predict(&self, graph: &CrystalGraph) -> (f64, f64) {
        let (pred, _) = self.forward_with_cache(graph);
        // Clamp band gap to non-negative physical domain
        (pred[0], pred[1].max(0.0))
    }

    /// Trains the CGCNN on (CrystalGraph, [Delta_Hf, BandGap]) reference data via SGD
    pub fn train(
        &mut self,
        dataset: &[(CrystalGraph, [f64; TARGET_DIM])],
        epochs: usize,
        lr: f64,
    ) -> f64 {
        let mut last_mse = 0.0;

        for _epoch in 0..epochs {
            let mut epoch_loss = 0.0;

            for (graph, target) in dataset {
                let (pred, cache) = self.forward_with_cache(graph);
                let n_nodes = graph.node_features.len();
                let inv_n = 1.0 / (n_nodes.max(1) as f64);

                let mut d_pred = [0.0; TARGET_DIM];
                for t in 0..TARGET_DIM {
                    let err = pred[t] - target[t];
                    epoch_loss += 0.5 * err * err;
                    d_pred[t] = err;
                }

                // Backprop readout head
                let mut d_pooled = [0.0; HIDDEN_DIM];
                for t in 0..TARGET_DIM {
                    self.b_out[t] -= lr * d_pred[t];
                    for r in 0..HIDDEN_DIM {
                        d_pooled[r] += self.w_out[t][r] * d_pred[t];
                        self.w_out[t][r] -= lr * d_pred[t] * cache.pooled[r];
                    }
                }

                // Backprop global pooling & residual node features
                let mut deg = vec![0.0_f64; n_nodes];
                for edge in &graph.edges {
                    deg[edge.src_idx] += 1.0;
                }
                let mut d_h0 = vec![[0.0; HIDDEN_DIM]; n_nodes];
                for i in 0..n_nodes {
                    for r in 0..HIDDEN_DIM {
                        d_h0[i][r] = d_pooled[r] * inv_n;
                    }
                }

                // Backprop gated edge messages
                for (e_idx, edge) in graph.edges.iter().enumerate() {
                    let d = deg[edge.src_idx].max(1.0);
                    let mut d_z = [0.0; CONCAT_DIM];

                    for r in 0..HIDDEN_DIM {
                        let d_msg = (d_pooled[r] * inv_n) / d;
                        let sig = sigmoid(cache.gate_pre[e_idx][r]);
                        let sp = softplus(cache.core_pre[e_idx][r]);
                        let d_gate_pre = d_msg * sp * sig * (1.0 - sig);
                        let d_core_pre = d_msg * sig * sigmoid(cache.core_pre[e_idx][r]);

                        self.b_gate[r] -= lr * d_gate_pre;
                        self.b_core[r] -= lr * d_core_pre;

                        for c in 0..CONCAT_DIM {
                            d_z[c] +=
                                self.w_gate[r][c] * d_gate_pre + self.w_core[r][c] * d_core_pre;
                            self.w_gate[r][c] -= lr * d_gate_pre * cache.z_cat[e_idx][c];
                            self.w_core[r][c] -= lr * d_core_pre * cache.z_cat[e_idx][c];
                        }
                    }

                    for r in 0..HIDDEN_DIM {
                        d_h0[edge.src_idx][r] += d_z[r];
                        d_h0[edge.dst_idx][r] += d_z[HIDDEN_DIM + r];
                    }
                }

                // Backprop node embedding layer
                for (i, x) in graph.node_features.iter().enumerate() {
                    for r in 0..HIDDEN_DIM {
                        // Derivative of softplus(u) is sigmoid(u); reconstruct via 1 - exp(-h0)
                        let sp_deriv = (1.0 - (-cache.h0[i][r]).exp()).clamp(0.0, 1.0);
                        let d_emb_pre = d_h0[i][r] * sp_deriv;
                        self.b_emb[r] -= lr * d_emb_pre;
                        for c in 0..NODE_DIM {
                            self.w_emb[r][c] -= lr * d_emb_pre * x[c];
                        }
                    }
                }
            }

            last_mse = epoch_loss / (dataset.len().max(1) as f64);
        }

        last_mse
    }
}

// ============================================================================
// 5. REFERENCE DATASET (DFT BENCHMARK LABELS)
// ============================================================================

/// A reference structure with its DFT label [Delta_Hf (eV/atom), Eg (eV)].
pub type LabeledStructure = (PeriodicStructure, [f64; 2]);

type RawRefSpec = (
    &'static str,
    &'static str,
    [[f64; 3]; 3],
    Vec<(&'static str, [f64; 3])>,
    [f64; 2],
);

/// DFT benchmark reference structures with labels [Delta_Hf (eV/atom), Eg (eV)].
/// Lattices are cubic experimental parameters; labels are representative DFT values.
pub fn reference_structures() -> Vec<LabeledStructure> {
    let ref_specs: [RawRefSpec; 5] = [
        (
            "mp-5229",
            "SrTiO3",
            [[3.905, 0.0, 0.0], [0.0, 3.905, 0.0], [0.0, 0.0, 3.905]],
            vec![
                ("Sr", [0.0, 0.0, 0.0]),
                ("Ti", [0.5, 0.5, 0.5]),
                ("O", [0.5, 0.5, 0.0]),
                ("O", [0.5, 0.0, 0.5]),
                ("O", [0.0, 0.5, 0.5]),
            ],
            [-3.48, 3.25], // Cubic SrTiO3
        ),
        (
            "mp-2998",
            "BaTiO3",
            [[4.012, 0.0, 0.0], [0.0, 4.012, 0.0], [0.0, 0.0, 4.012]],
            vec![
                ("Ba", [0.0, 0.0, 0.0]),
                ("Ti", [0.5, 0.5, 0.5]),
                ("O", [0.5, 0.5, 0.0]),
                ("O", [0.5, 0.0, 0.5]),
                ("O", [0.0, 0.5, 0.5]),
            ],
            [-3.52, 3.10], // Cubic BaTiO3
        ),
        (
            "mp-4019",
            "CaTiO3",
            [[3.840, 0.0, 0.0], [0.0, 3.840, 0.0], [0.0, 0.0, 3.840]],
            vec![
                ("Ca", [0.0, 0.0, 0.0]),
                ("Ti", [0.5, 0.5, 0.5]),
                ("O", [0.5, 0.5, 0.0]),
                ("O", [0.5, 0.0, 0.5]),
                ("O", [0.0, 0.5, 0.5]),
            ],
            [-3.56, 3.50], // Perovskite CaTiO3
        ),
        (
            "mp-3536",
            "MgAl2O4",
            [[5.710, 0.0, 0.0], [0.0, 5.710, 0.0], [0.0, 0.0, 5.710]],
            vec![
                ("Mg", [0.125, 0.125, 0.125]),
                ("Al", [0.5, 0.5, 0.5]),
                ("Al", [0.5, 0.25, 0.25]),
                ("O", [0.26, 0.26, 0.26]),
                ("O", [0.26, 0.74, 0.74]),
                ("O", [0.74, 0.26, 0.74]),
                ("O", [0.74, 0.74, 0.26]),
            ],
            [-3.41, 7.80], // Wide-bandgap Spinel MgAl2O4
        ),
        (
            "mp-5617",
            "KZnF3",
            [[4.055, 0.0, 0.0], [0.0, 4.055, 0.0], [0.0, 0.0, 4.055]],
            vec![
                ("K", [0.0, 0.0, 0.0]),
                ("Zn", [0.5, 0.5, 0.5]),
                ("F", [0.5, 0.5, 0.0]),
                ("F", [0.5, 0.0, 0.5]),
                ("F", [0.0, 0.5, 0.5]),
            ],
            [-3.12, 6.40], // Cubic Fluoroperovskite KZnF3
        ),
    ];

    ref_specs
        .into_iter()
        .map(|(id, formula, lat, raw_sites, target)| {
            let structure = PeriodicStructure {
                id: id.into(),
                formula: formula.into(),
                lattice_vectors: lat,
                sites: raw_sites
                    .into_iter()
                    .map(|(sym, fc)| CrystalSite {
                        symbol: sym.into(),
                        frac_coords: fc,
                    })
                    .collect(),
            };
            (structure, target)
        })
        .collect()
}

/// Default screening pools: A-site cations, B-site cations, X-site anions.
pub const DEFAULT_A_SITES: [&str; 8] = ["Li", "Na", "K", "Mg", "Ca", "Sr", "Ba", "La"];
pub const DEFAULT_B_SITES: [&str; 8] = ["Ti", "Fe", "Cu", "Zn", "Al", "Ga", "Si", "Ge"];
pub const DEFAULT_X_SITES: [&str; 6] = ["O", "S", "Se", "F", "Cl", "N"];

/// One predicted candidate row.
#[derive(Debug, Clone)]
pub struct Prediction {
    pub formula: String,
    pub prototype: &'static str,
    pub mod9_spoke_sum: u32,
    pub stability_score: f64,
    pub pred_hf_ev: f64,
    pub pred_eg_ev: f64,
    /// Cubic lattice parameter (Å); the instantiated prototype unit cell.
    pub lattice_a_ang: f64,
    /// Fractional sites of the prototype unit cell.
    pub sites: Vec<CrystalSite>,
}

/// Full pipeline: train the surrogate on reference data, screen candidates, predict.
///
/// Returns `(final_mse, predictions)`. `limit` caps the number of predicted rows
/// (structures that instantiate to a 3D prototype).
pub fn run_pipeline(limit: usize, seed: u64, epochs: usize, lr: f64) -> (f64, Vec<Prediction>) {
    let registry = build_element_registry();

    let train_set: Vec<(CrystalGraph, [f64; 2])> = reference_structures()
        .into_iter()
        .map(|(structure, target)| (structure.build_crystal_graph(&registry, 3.2), target))
        .collect();

    let mut model = CgcnnModel::new(seed);
    let final_mse = model.train(&train_set, epochs, lr);

    let candidates = generate_ternary_candidates(
        &registry,
        &DEFAULT_A_SITES,
        &DEFAULT_B_SITES,
        &DEFAULT_X_SITES,
    );

    let mut predictions = Vec::new();
    for cand in &candidates {
        if let Some(struct_3d) = PeriodicStructure::from_candidate(cand, &registry) {
            let graph = struct_3d.build_crystal_graph(&registry, 3.2);
            let (pred_hf, pred_eg) = model.predict(&graph);
            let lattice_a_ang = struct_3d.lattice_vectors[0][0];
            predictions.push(Prediction {
                formula: cand.formula.clone(),
                prototype: cand.prototype,
                mod9_spoke_sum: cand.mod9_spoke_sum,
                stability_score: cand.stability_score,
                pred_hf_ev: pred_hf,
                pred_eg_ev: pred_eg,
                lattice_a_ang,
                sites: struct_3d.sites.clone(),
            });
            if predictions.len() >= limit {
                break;
            }
        }
    }

    (final_mse, predictions)
}

// ============================================================================
// 6. FINDINGS EMITTER — machine-readable output for downstream utilities
// ============================================================================

use std::fs;
use std::path::Path;

fn prototype_slug(prototype: &str) -> &'static str {
    if prototype.starts_with("Perovskite") {
        "perovskite"
    } else if prototype.starts_with("Spinel") {
        "spinel"
    } else if prototype.starts_with("Delafossite") {
        "delafossite"
    } else {
        "half-heusler"
    }
}

fn space_group(prototype: &str) -> (&'static str, u16) {
    if prototype.starts_with("Perovskite") {
        // The 5-site cubic cell is the full Pm-3m primitive cell.
        ("P m -3 m", 221)
    } else {
        // The 7-site spinel is a primitive subcell; declaring Fd-3m here would
        // make CIF readers expand it into a wrong-stoichiometry conventional cell.
        ("P 1", 1)
    }
}

/// Writes one CIF per prediction. CIF is the interchange format read by
/// pymatgen, ASE, VESTA and COD tooling.
fn write_cif(path: &Path, pred: &Prediction) -> std::io::Result<()> {
    let (hm, num) = space_group(pred.prototype);
    let mut out = String::new();
    out.push_str(&format!("data_{}\n", pred.formula));
    out.push_str("# generated by tonnetz-cgcnn surrogate (deterministic, seed-fixed)\n");
    out.push_str(&format!("_symmetry_space_group_name_H-M   '{}'\n", hm));
    out.push_str(&format!("_symmetry_Int_Tables_number      {}\n", num));
    out.push_str(&format!(
        "_cell_length_a                   {:.6}\n",
        pred.lattice_a_ang
    ));
    out.push_str(&format!(
        "_cell_length_b                   {:.6}\n",
        pred.lattice_a_ang
    ));
    out.push_str(&format!(
        "_cell_length_c                   {:.6}\n",
        pred.lattice_a_ang
    ));
    out.push_str("_cell_angle_alpha                90.000000\n");
    out.push_str("_cell_angle_beta                 90.000000\n");
    out.push_str("_cell_angle_gamma                90.000000\n");
    out.push_str("loop_\n");
    out.push_str("_atom_site_label\n");
    out.push_str("_atom_site_type_symbol\n");
    out.push_str("_atom_site_fract_x\n");
    out.push_str("_atom_site_fract_y\n");
    out.push_str("_atom_site_fract_z\n");
    out.push_str("_atom_site_occupancy\n");
    let mut counts: HashMap<String, usize> = HashMap::new();
    for site in &pred.sites {
        let n = counts.entry(site.symbol.clone()).or_insert(0);
        *n += 1;
        out.push_str(&format!(
            "{}{}{} {} {:.6} {:.6} {:.6} 1.0\n",
            site.symbol,
            counts[&site.symbol],
            site.symbol,
            site.symbol,
            site.frac_coords[0],
            site.frac_coords[1],
            site.frac_coords[2]
        ));
    }
    fs::write(path, out)
}

/// Emits machine-readable findings:
/// - `predictions.json` / `predictions.csv` — deterministic content, safe to diff
/// - `cif/<formula>_<prototype>.cif` — structures for pymatgen / ASE / VESTA
/// - `run_meta.json` — volatile provenance (sha, timestamp); excluded from CI diff gate
pub fn write_findings(
    dir: &Path,
    seed: u64,
    epochs: usize,
    lr: f64,
    final_mse: f64,
    predictions: &[Prediction],
) -> std::io::Result<()> {
    fs::create_dir_all(dir.join("cif"))?;

    // JSON (deterministic)
    let mut j = String::new();
    j.push_str("{\n");
    j.push_str("  \"model\": \"harmonic-tonnetz-cgcnn\",\n");
    j.push_str(&format!("  \"seed\": {},\n", seed));
    j.push_str(&format!("  \"epochs\": {},\n", epochs));
    j.push_str(&format!("  \"learning_rate\": {},\n", lr));
    j.push_str(&format!("  \"final_mse\": {:.6},\n", final_mse));
    j.push_str("  \"predictions\": [\n");
    for (i, p) in predictions.iter().enumerate() {
        let comma = if i + 1 < predictions.len() { "," } else { "" };
        j.push_str(&format!(
            "    {{\"formula\": \"{}\", \"prototype\": \"{}\", \"mod9\": {}, \"stability_score\": {:.3}, \"dhf_ev\": {:.3}, \"eg_ev\": {:.2}, \"lattice_a_ang\": {:.6}}}{}\n",
            p.formula, p.prototype, p.mod9_spoke_sum, p.stability_score, p.pred_hf_ev, p.pred_eg_ev,
            p.lattice_a_ang, comma
        ));
    }
    j.push_str("  ]\n}\n");
    fs::write(dir.join("predictions.json"), j)?;

    // CSV (deterministic)
    let mut csv =
        String::from("formula,prototype,mod9,stability_score,dhf_ev,eg_ev,lattice_a_ang\n");
    for p in predictions {
        csv.push_str(&format!(
            "{},{},{},{:.3},{:.3},{:.2},{:.6}\n",
            p.formula,
            prototype_slug(p.prototype),
            p.mod9_spoke_sum,
            p.stability_score,
            p.pred_hf_ev,
            p.pred_eg_ev,
            p.lattice_a_ang
        ));
    }
    fs::write(dir.join("predictions.csv"), csv)?;

    // CIF per structure
    for p in predictions {
        let name = format!("{}_{}.cif", p.formula, prototype_slug(p.prototype));
        write_cif(&dir.join("cif").join(name), p)?;
    }

    // Volatile provenance — CI gates on the files above, not this one
    let sha = std::env::var("GITHUB_SHA").unwrap_or_else(|_| "unknown".into());
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    fs::write(
        dir.join("run_meta.json"),
        format!(
            "{{\n  \"github_sha\": \"{}\",\n  \"generated_unix\": {}\n}}\n",
            sha, ts
        ),
    )?;

    Ok(())
}
