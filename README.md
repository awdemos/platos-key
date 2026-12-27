# platos-key

<!-- product-intro-video -->
<a href="https://github.com/awdemos/platos-key/releases/download/intro-video/awdemos-platos-key-intro.mp4?v=3"><img src="https://github.com/awdemos/platos-key/releases/download/intro-video/awdemos-platos-key-preview.gif?v=3" alt="Plato's Key intro video preview (click for full video with sound)" width="100%"></a>

<p align="center"><a href="https://github.com/awdemos/platos-key/releases/download/intro-video/awdemos-platos-key-intro.mp4?v=3">Watch or download the intro video with sound (MP4)</a> | <a href="https://github.com/awdemos/platos-key/releases/download/intro-video/awdemos-platos-key-poster.jpg?v=3">Poster image</a></p>
<!-- /product-intro-video -->


A small Rust library that fits a rotation matrix plus a single global scale to move one set of fact vectors into the space of another set. It does not talk to any language model: you supply the matrices.

## What this implements

- **Rotation+scale map** (`ProcrustesMap`): fits an orthogonal Procrustes rotation (the orthogonal matrix that best aligns two point sets under rotation only, no reflection) via a thin SVD (singular value decomposition, keeping only the smaller of the two matrix dimensions) on centered key matrices, then a single global scale that matches the spread of the recipient set.
- **Chaining**: composes an `A->B` map and a `B->C` map into an `A->C` map. Raw composition stays consistent along the chain even when the intermediate maps were fit against different intermediate means.
- **Compression**: PCA (principal component analysis) projection and reconstruction for lower-dimensional key maps.
- **Evaluation helpers** in `src/metrics.rs`: transfer accuracy (how often the nearest recipient key after mapping is the right one) and relative accuracy (how often the correct key ranks above a set of distractors).

A "key" here means one column of a matrix holding a per-fact vector, so a key matrix is `(dim, n_facts)`.

## What this does not implement

This crate does **not** extract hidden states (the internal activation vectors a model produces at a chosen layer and token) from real LLMs. You provide key matrices for facts and models you already collected. The included binary is a synthetic demo showing map, chaining, and compression mechanics.

## Prerequisites

A Rust toolchain. `rust-toolchain.toml` pins one, so `rustup` installs it automatically on the first build. The crate uses edition 2024, which needs a recent Rust release.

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

The numbers above are arbitrary placeholders so the example runs on its own. In real use you pass matrices of hidden states you collected from the two models.

## Contracts and caveats

- **Matrix shape**: key matrices are `(dim, n_facts)`, one column per key.
- **Validation**: public APIs panic with explicit messages on shape mismatch, `k == 0` for PCA fit, or non-finite inputs.
- **Invariants**: `ProcrustesMap` and `PcaCompression` fields are private; use accessors. `PcaCompression::fit` clamps `k` to the available dimensions, so inspect `k()` if clamping matters.
- **Composition**: `compose_maps` preserves raw-map behavior by mapping the donor mean through the sequential path. It is intended for maps whose intermediate dimensions match.
- **Not evaluated here**: numeric robustness for NaN/Inf-heavy or rank-deficient real-model distributions, large-dimension performance tuning, and real LLM recall pipelines.

## Mapping recipe

1. Extract donor and recipient hidden states ("keys") for facts both models recall.
2. Center the keys by the mean of each model's key set.
3. Solve orthogonal Procrustes for the rotation `R`.
4. Set the global scale `s` as the Frobenius norm (square root of the sum of squared entries) of the recipient keys divided by that of `R * X`.
5. Swap `s * R * x_donor` into the recipient model at the chosen layer and token.

## More detail

- `docs/adversarial-review-2026-11-25.md`: design and review notes.
- `AGENTS.md`: contributor notes.
- Reference for the method: https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key

## License

MIT
