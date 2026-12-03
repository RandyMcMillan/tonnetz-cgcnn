# tonnetz-cgcnn

Harmonic-Tonnetz CGCNN surrogate — a pure-std Rust (zero-dependency) crystal
property predictor for formation energy (ΔHf, eV/atom) and band gap (Eg, eV).

## Pipeline

1. **Harmonic-quantum periodic table** — maps 28 elements to base-9 spokes and
   Tonnetz (fifths/major-thirds) lattice coordinates `(u, v)` solving
   `7u + 4v ≡ semitone (mod 12)`.
2. **Candidate enumeration** — charge-balanced ternaries across perovskite
   (ABX3), spinel (AB2X4), delafossite (ABX2) and half-Heusler (ABX)
   prototypes, scored by harmonic compactness + electronegativity span + mod-9
   resonance bonus.
3. **Crystal-graph encoder** — periodic unit cells (Pm-3m perovskite / Fd-3m
   spinel subcell) with 14D node features and 10D RBF edge features.
4. **CGCNN surrogate** — gated edge-convolution message passing + mean-pool
   readout, trained by exact SGD backpropagation on DFT benchmark labels.

## Run

```sh
cargo run --release
```

Trains on 5 reference structures (SrTiO3, BaTiO3, CaTiO3, MgAl2O4, KZnF3) and
prints the top-12 predicted candidate compounds.

## Test

```sh
cargo test --release
```

## CI

Every push/PR runs `fmt --check`, `clippy -D warnings`, the test suite, and a
predictor job that uploads the prediction table as a build artifact.
