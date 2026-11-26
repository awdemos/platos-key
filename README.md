# platos-key

Rust implementation of the core geometric idea from Stanford Hazy Research's
**"Plato's Key"** (Nov 25, 2026): transfer factual representations between
LLMs with a closed-form **rotation + global scale** map.

Blog: https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key

## What this implements

- **Rotation+scale map** (`ProcrustesMap`): fits orthogonal Procrustes rotation
  via thin SVD on centered key matrices and a global scale matching recipient
  spread.
- **Chaining**: composes `A->B` and `B->C` into `A->C`; raw composition is
  sequentially consistent even when intermediate maps were fit with different
  intermediate means.
- **Compression**: PCA projection/reconstruction for lower-dimensional key maps.
- **Evaluation helpers**: transfer accuracy and relative accuracy.

## What this does not implement

This crate does **not** extract hidden states from real LLMs. You provide key
matrices `(dim, n)` for facts/models you already collected. The included binary
is a synthetic demo showing map/chaining/compression mechanics.

## Quick start

```bash
cargo run
cargo test
cargo clippy -- -D warnings
```

## Library usage

```rust
use nalgebra::DMatrix;
use platos_key::ProcrustesMap;

// donor_raw, recipient_raw: (dim, n), one key column per recalled fact
let donor_raw = DMatrix::from_fn(128, 100, |r, c| (r + c) as f64 * 0.01);
let recipient_raw = DMatrix::from_fn(96, 100, |r, c| (r * 2 + c) as f64 * 0.01);
let map = ProcrustesMap::fit(&donor_raw, &recipient_raw);

let donor_key = DMatrix::from_fn(128, 1, |r, _| r as f64 * 0.01);
let recipient_space_key = map.apply_raw(&donor_key);
assert_eq!(recipient_space_key.nrows(), 96);
```

## Contracts and caveats

- **Matrix shape**: key matrices are `(dim, n_facts)`, one column per key.
- **Validation**: public APIs panic with explicit messages on shape mismatch,
  `k == 0` for PCA fit, or non-finite inputs.
- **Invariants**: `ProcrustesMap` and `PcaCompression` fields are private; use
  accessors. `PcaCompression::fit` clamps `k` to available dimensions; inspect
  `k()` if clamping matters.
- **Composition**: `compose_maps` preserves raw-map behavior by mapping the
  donor mean through the sequential path. It is intended for maps whose
  intermediate dimensions match.
- **Not evaluated here**: numeric robustness for NaN/Inf-heavy or rank-deficient
  real-model distributions, large-dim performance tuning, and real LLM recall
  pipelines.

## Mapping recipe (from the blog)

1. Extract donor/recipient hidden states ("keys") for facts both models recall.
2. Center keys by model mean.
3. Solve orthogonal Procrustes for rotation `R`.
4. Set global scale `s = ||Y||_F / ||R*X||_F`.
5. Swap `s * R * x_donor` into recipient at the selected layer/token.

## License

MIT
