# AGENTS.md - platos-key

Guidance for coding agents working in this Rust crate.

## Project

- **Name**: `platos-key`
- **Purpose**: geometric implementation of Stanford Hazy Research "Plato's Key" — transfer factual representations between LLM hidden-state keys via a closed-form **orthogonal Procrustes rotation + global scale**.
- **Scope**: matrix/map math over provided key tensors. This repo does **not** extract hidden states from real LLMs.
- **Source/blog**: https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key

## Commands

Run from `platos-key/`:

```bash
cargo test            # run tests
cargo run             # synthetic demo (map, chaining, PCA retention)
cargo fmt             # format
cargo fmt -- --check  # CI-style format check
cargo clippy -- -D warnings  # lint, warnings as errors
cargo build           # debug build
cargo build --release # optimized build
```

## Layout

- `src/lib.rs` - crate exports and module docs.
- `src/map.rs` - `ProcrustesMap`: fit/apply rotation+scale map on `(dim, n)` key matrices.
- `src/chain.rs` - compose maps (`A->B`, `B->C` => `A->C`).
- `src/compress.rs` - PCA fit/transform/reconstruct for key compression experiments.
- `src/metrics.rs` - transfer accuracy / relative accuracy helpers.
- `src/data.rs` - `Fact`, `KeyDataset`, `RecallOutcome`.
- `src/main.rs` - synthetic demo; not a real LLM pipeline.
- `tests/map.rs` - integration tests for map recovery and chaining.

## Conventions

- **Rust 2024 edition**. Keep code idiomatic and `clippy -D warnings` clean.
- Validate public API inputs with explicit panics/errors; avoid opaque nalgebra dimension panics.
- Key matrices are `nalgebra::DMatrix<f64>` with shape `(dim, n_facts)`, one column per key.
- Raw keys are mean-centered internally before Procrustes; `apply_raw`/`apply_raw_col` handle mean add/subtract.
- `ProcrustesMap`/`PcaCompression` expose accessors, not mutable public fields; preserve invariants.
- `compose_maps` must remain sequentially consistent for raw keys; add regression tests when touching composition.
- Add tests for numerical behavior (shape checks, composition equivalence, reconstruction/retention, clamping). Use `approx` for float comparisons.

## Caveats

- The demo uses synthetic latent vectors; high accuracy there does not imply real-model transfer.
- Real "Plato's Key" evaluation requires: facts recalled by both models, key extraction at chosen layer/token, map fit on train split, layer selection on validation, test transfer accuracy, and self-swap baseline.
- Do not claim end-to-end LLM support unless hidden-state extraction/inference integration is actually implemented.
## CI policy

Never use GitHub Actions in this project. Do not create or commit `.github/workflows/` files, ever. If automation is needed, run it locally.
