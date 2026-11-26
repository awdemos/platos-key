## Adversarial review — platos-key working tree / full repo (2026-11-25)

M: opencode/big-pickle · R: opencode/big-pickle (self) · C: opencode/big-pickle (self)
Reviewing commit: none (uncommitted working tree; no git history in repo)

**Scope note / protocol limitation:** This run was executed by a single agent/model family in one session. It does **not** satisfy the ADVERSARIAL_REVIEW.md v1.1.0 requirement for independent R/C on different model families where available. The artifact was not frozen in a multi-agent inner loop. Findings below are evidence-backed, but the review should be treated as a single-agent adversarial pass pending an independent challenger.

## Remediation status (2026-11-26)

The findings below were addressed in code/docs. Verification after fixes: `cargo fmt`, `cargo clippy -- -D warnings`, and `cargo test` pass (5 tests in `tests/map.rs`).

- **f1 fixed**: `compose_maps` now computes sequentially consistent `recipient_mean` by mapping donor mean through the sequential raw path; regression test `compose_raw_matches_sequential_when_intermediate_means_differ` added.
- **f2 fixed**: explicit shape/finite validation and panic messages added to map/compression/data public APIs; `ProcrustesMap`/`PcaCompression` fields made private with accessors.
- **f3 fixed**: README/AGENTS/lib docs now document contracts, invariants, panics, clamping, and composition semantics.
- **f4 fixed**: PCA exposes `try_fit`, documents clamping, and provides `k()`/accessors; tests cover effective-k and shape checks.
- **f5 partially fixed**: added `rust-toolchain.toml` and `.github/workflows/ci.yml`. Repo still has no ADVERSARIAL_REVIEW.md and no git commits/PR governance history in this local workspace.

1. [HIGH] correctness — f1 — `src/chain.rs:10-22` — `compose_maps` produces incorrect raw-space mappings when the intermediate map was fit on a different B-mean than `a_to_b` outputs. Evidence: wrote and ran a scratch test `tests/_compose_check.rs` where `ab = fit(A,B)`, `bc = fit(B+3,C)` (same centered structure, different B mean), then compared `compose_maps(ab,bc).apply_raw_col(x)` vs sequential `bc.apply_raw_col(ab.apply_raw_col(x))`; result: `FAILED` with `err 6.172963271714269` (`cargo test --test _compose_check` exit 101). Root cause: composition keeps `recipient_mean` from C and donor mean from A (`src/chain.rs:20-21`) but ignores the B-space mean translation between sequentially applied maps; the centered-space composition identity in the doc comment (`src/chain.rs:7-9`) does not hold for raw `apply_raw*` in this case. Confidence: 0.98. Would change mind if: composition were explicitly defined as centered-only and raw-mean semantics were removed/documented, or composition adjusted recipient mean by mapping A donor mean through the sequential raw path. Fix: define raw composition as sequential-mean-consistent: `recipient_mean = bc.apply_raw(&ab.apply_raw(&a_to_b.donor_mean_as_matrix))` or store/compose affine translation terms; alternatively document that `compose_maps` is valid only when `ab.recipient_mean == bc.donor_mean` and assert that invariant.

2. [MEDIUM] correctness — f2 — `src/map.rs:80-89`, `src/compress.rs:46-64`, `src/data.rs:86-90` — public APIs panic on dimension mismatches with nalgebra internal panic messages or no check. Evidence: scratch test `apply_raw_shape_mismatch_panics` called `ProcrustesMap::apply_raw` with donor dim 5 while map expected dim 3; it panicked with `Matrix addition/subtraction dimensions mismatch. left: (5, 1) right: (3, 1)` from nalgebra (`cargo test --test _adversarial_scratch` exit 101). Code inspection confirms no explicit shape checks in `apply_raw` (`src/map.rs:80-83`), `apply_raw_col` (`src/map.rs:86-89`), `apply_centered` (`src/map.rs:75-77`), `PcaCompression::transform` (`src/compress.rs:46-49`), `inverse_transform` (`src/compress.rs:52-59`), and `center_columns` (`src/data.rs:86-91`). Confidence: 0.95. Would change mind if: these were intentionally documented as panicking preconditions across all public APIs. Fix: add explicit `assert_eq!`/`debug_assert_eq!` with crate-specific messages, or expose fallible `try_*` variants returning `Result`.

3. [MEDIUM] spec-compliance — f3 — `README.md:48-56`, `src/lib.rs:3-14` — docs present the crate as a faithful core implementation of Plato's Key but omit important implemented behavior/limits: `compose_maps` raw-mean semantics, panic-on-shape-mismatch behavior, and that `ProcrustesMap`/`PcaCompression` fields are fully public with no invariants enforced. Evidence: README mapping recipe describes fit/apply (`README.md:48-56`) but has no API contract section; `ProcrustesMap` exposes public mutable fields `rotation/scale/donor_mean/recipient_mean` (`src/map.rs:21-26`), allowing invariant-breaking mutation after construction; no tests/docs cover this. Confidence: 0.86. Would change mind if: API contract/invariants were documented and fields made private or invariant-preserving. Fix: document invariants and panics; consider private fields with accessors/constructors; add a "contract/caveats" section to README.

4. [LOW] correctness — f4 — `src/compress.rs:18-43` — `PcaCompression::fit` silently remaps `k==0` impossible via assert but also silently clamps `k` to `min(dim, ncols.max(1))`, which can surprise callers asking for more components than available. Evidence: code at `src/compress.rs:19-21` clamps; requesting `k=100` on a `4x3` matrix yields `k=3` components with no signal. For an API used in experiments (per README), silent clamping can hide configuration errors. Confidence: 0.74. Would change mind if: the method documented this clamping prominently or returned effective k/error. Fix: document clamping clearly, or return `Result`/ expose `effective_k` in a builder/fallible constructor.

5. [LOW] operational — f5 — repository root — no `ADVERSARIAL_REVIEW.md`, CI config, or reproducible command metadata beyond basic cargo commands; `Cargo.lock` is present for a library/binary crate but no MSRV/toolchain policy is declared. Evidence: `git status` shows uncommitted files and no `.github/` or CI files; `cargo fmt -- --check`, `cargo clippy -- -D warnings`, and `cargo test` all pass on this machine (commands run, exit 0). Confidence: 0.70. Would change mind if: repo explicitly targets local-only demo scope. Fix: add CI running fmt/clippy/test, declare MSRV/rust-toolchain, and add ADVERSARIAL_REVIEW.md repo-specific rules if adopting the standard.

## UNVERIFIED

- **Numeric stability for ill-conditioned/degenerate inputs** — `SVD::new` and covariance eigendecomposition behavior on rank-deficient, NaN/Inf-containing, or extremely large/small-magnitude keys was not exhaustively characterized. Attempted: reviewed `src/map.rs:54-65` and `src/compress.rs:25-43`; ran existing tests and targeted scratch tests for empty/shape cases. Not attempted: property/fuzz testing over NaN/Inf/degenerate matrices. Needs: proptest/fuzz suite and explicit policy (`Result` vs panic vs documented precondition) for non-finite inputs.
- **Performance/memory scaling** — PCA computes full `dim x dim` covariance and symmetric eigendecomposition (`src/compress.rs:25-28`), which may be expensive for very high-dimensional LLM hidden states. Attempted: static code inspection only; no benchmark run. Needs: benchmark with representative dims (e.g., 4096-8192) and/or truncated SVD path.
- **Real-model transfer semantics** — correctness against actual LLM hidden states/factual recall pipelines was not evaluated. Attempted: synthetic demo and unit tests only; README states this limitation. Needs: integration test with saved hidden-state fixtures from two models.

## Reconciliation

- f1: NEEDS_EVIDENCE — C (same agent/family, limitation recorded) raised `DISAGREE_CONCERN`: composition may be intended for maps sharing a common intermediate coordinate system/mean. Evidence response: the public doc states "Compose two Procrustes maps A->B and B->C..." without that precondition and exposes `compose_maps` generally; reproduction shows raw API is wrong under plausible independently-fit maps. **Not fixed in this pass**; escalate to human/NCO before treating composition raw-mapping as reliable.
- f2: ACCEPT — validated by panic reproduction; fix recommended (explicit shape checks/fallible API).
- f3: ACCEPT — validated by code/docs inspection; fix recommended (document invariants or encapsulate fields).
- f4: MODIFY — downgraded from MEDIUM to LOW after considering documented experimental scope; still a footgun.
- f5: ACCEPT — operational hygiene gap, low severity for local demo.

## Verdict per lens

- **security** — COVERED (clean: read all `src/*.rs`, `tests/map.rs`, `README.md`, `Cargo.toml`; no network/IO/deserialization/auth surfaces, no unsafe, no secret handling; `cargo clippy -- -D warnings` clean). Residual: library panics can be denial-of-service in a host process if fed untrusted shapes — tracked as f2.
- **correctness** — COVERED (2 findings, 1 UNVERIFIED). Evidence: `cargo test` pass (2 tests), scratch reproduction for f1 (`cargo test --test _compose_check` failed with err ~6.17) and f2 panic reproduction (`cargo test --test _adversarial_scratch` showed mismatch panic). Did not run fuzz/property tests.
- **spec-compliance** — COVERED (1 finding). Evidence: compared README/lib docs against public API behavior; identified undocumented invariants/semantics (f3) and raw composition contract gap (f1).
- **performance** — COVERED (clean for current synthetic scale; 1 UNVERIFIED). Evidence: inspected PCA covariance+eigendecomposition (`src/compress.rs:25-43`) and map apply allocations; `cargo test`/demo complete quickly. No large-dim benchmarks run.
- **abuse** — COVERED (clean/minimal). Evidence: no external input parsing, CLI args, network, or file ingestion; library accepts matrices only. Abuse surface limited to API misuse causing panics/wrong results (f1/f2).
- **operational** — COVERED (1 finding). Evidence: ran `cargo fmt -- --check`, `cargo clippy -- -D warnings`, `cargo test` — all exit 0. Missing CI/toolchain/review policy noted as f5.
- **governance** — COVERED (clean for local untracked repo, 1 low finding). Evidence: `git status` shows untracked working tree, no commits; no ADVERSARIAL_REVIEW.md in repo; AGENTS.md exists. No signed-commit/signoff process evaluated because no commits/PR workflow present.

## Not checked

- Real LLM hidden-state extraction/integration and end-to-end factual recall behavior.
- Fuzz/property-based numeric robustness (NaN/Inf/degenerate/rank-deficient/large dim inputs).
- Performance at representative LLM hidden dimensions (4k-8k+) and memory profiling.
- Windows/macOS builds; only Linux cargo commands executed here.
- Independent model-family reviewer/challenger loop required by ADVERSARIAL_REVIEW.md v1.1.0.

## Model families

- Same-family limitation recorded: M/R/C all executed by `opencode/big-pickle` in one session. No independent challenger model family was used. This report is advisory pending independent review.
