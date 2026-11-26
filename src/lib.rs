//! `platos-key`: rotation-and-scale maps for transferring factual
//! representations between language models.
//!
//! Implements the core geometric method from "Plato's Key" (Hazy Research,
//! 2026): fit a closed-form orthogonal Procrustes rotation plus one global
//! scale between donor and recipient hidden-state keys.
//!
//! Scope: matrix/map math over provided key tensors. It does not extract
//! hidden states from real LLMs.
//!
//! ## Contracts
//! - Key matrices are `nalgebra::DMatrix<f64>` with shape `(dim, n_facts)`.
//! - Inputs are validated for shape and finite values; invalid inputs panic
//!   with explicit messages.
//! - `ProcrustesMap` fields are private; use accessors and `from_parts`.
//! - `compose_maps` is sequentially consistent for raw keys, including when
//!   intermediate maps were fit with different intermediate means.

pub mod chain;
pub mod compress;
pub mod data;
pub mod map;
pub mod metrics;

pub use chain::{compose_chain, compose_maps, composed_equals_sequential};
pub use compress::{PcaCompression, pca_project};
pub use data::{Fact, KeyDataset, RecallOutcome};
pub use map::{ProcrustesMap, RotationScaleMap};
pub use metrics::{TransferReport, relative_accuracy, transfer_accuracy};
