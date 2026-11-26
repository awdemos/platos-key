use nalgebra::DMatrix;

/// A factual prompt/answer pair used for fitting or evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fact {
    /// Subject token/entity, e.g. "France".
    pub subject: String,
    /// Expected answer/value, e.g. "Paris".
    pub answer: String,
    /// Relation label, e.g. "capital".
    pub relation: String,
}

impl Fact {
    pub fn new(
        subject: impl Into<String>,
        answer: impl Into<String>,
        relation: impl Into<String>,
    ) -> Self {
        Self {
            subject: subject.into(),
            answer: answer.into(),
            relation: relation.into(),
        }
    }
}

/// Outcome of a recall or swap attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecallOutcome {
    pub fact: Fact,
    pub predicted: String,
    pub correct: bool,
}

/// A dataset of centered keys for facts that a model recalls.
///
/// `keys` has shape `(dim, n)`, one column per fact/key.
#[derive(Debug, Clone)]
pub struct KeyDataset {
    facts: Vec<Fact>,
    keys: DMatrix<f64>,
    mean: DMatrix<f64>,
}

impl KeyDataset {
    /// Build a dataset from raw key columns `(dim, n)`.
    ///
    /// # Panics
    /// Panics if `facts.len() != keys.ncols()` or inputs contain non-finite values.
    pub fn from_raw_keys(facts: Vec<Fact>, raw_keys: DMatrix<f64>) -> Self {
        assert_eq!(
            facts.len(),
            raw_keys.ncols(),
            "facts and key columns must match: {} facts vs {} key columns",
            facts.len(),
            raw_keys.ncols()
        );
        assert!(
            raw_keys.iter().all(|v| v.is_finite()),
            "raw keys must be finite"
        );
        let mean = column_mean(&raw_keys);
        let keys = center_columns(&raw_keys, &mean);
        Self { facts, keys, mean }
    }

    pub fn facts(&self) -> &[Fact] {
        &self.facts
    }

    pub fn keys(&self) -> &DMatrix<f64> {
        &self.keys
    }

    pub fn mean(&self) -> &DMatrix<f64> {
        &self.mean
    }

    pub fn dim(&self) -> usize {
        self.keys.nrows()
    }

    pub fn len(&self) -> usize {
        self.facts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.facts.is_empty()
    }
}

pub fn column_mean(matrix: &DMatrix<f64>) -> DMatrix<f64> {
    if matrix.ncols() == 0 {
        return DMatrix::zeros(matrix.nrows(), 1);
    }
    let mut mean = DMatrix::zeros(matrix.nrows(), 1);
    for col in matrix.column_iter() {
        mean += col;
    }
    mean / matrix.ncols() as f64
}

pub fn center_columns(matrix: &DMatrix<f64>, mean: &DMatrix<f64>) -> DMatrix<f64> {
    assert_eq!(
        matrix.nrows(),
        mean.nrows(),
        "mean row mismatch: matrix has {} rows, mean has {}",
        matrix.nrows(),
        mean.nrows()
    );
    assert_eq!(
        mean.ncols(),
        1,
        "mean must be a column vector with shape (dim, 1), got ({}, {})",
        mean.nrows(),
        mean.ncols()
    );
    let mut centered = matrix.clone_owned();
    for mut col in centered.column_iter_mut() {
        col -= mean;
    }
    centered
}
