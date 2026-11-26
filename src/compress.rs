use nalgebra::{DMatrix, SymmetricEigen};

use crate::data::{center_columns, column_mean};

/// PCA compression for key matrices.
///
/// Projects centered keys into top-k principal components and reconstructs
/// back to original space, replacing dropped components with the mean.
#[derive(Debug, Clone)]
pub struct PcaCompression {
    mean: DMatrix<f64>,
    components: DMatrix<f64>, // dim x k, orthonormal columns
}

impl PcaCompression {
    /// Fit PCA on raw key matrix `(dim, n)`.
    ///
    /// `k` is clamped to `min(k, dim, ncols.max(1))`. This makes the method
    /// convenient for experiments, but callers should inspect [`Self::k`] if
    /// they need to detect clamping.
    ///
    /// # Panics
    /// Panics when `k == 0` or inputs contain non-finite values.
    pub fn fit(raw_keys: &DMatrix<f64>, k: usize) -> Self {
        Self::try_fit(raw_keys, k).expect("invalid PCA fit input")
    }

    /// Fallible PCA fit. Returns an error for invalid `k` or non-finite input.
    pub fn try_fit(raw_keys: &DMatrix<f64>, k: usize) -> Result<Self, String> {
        if k == 0 {
            return Err("k must be > 0".to_string());
        }
        if !raw_keys.iter().all(|v| v.is_finite()) {
            return Err("raw_keys must be finite".to_string());
        }
        let dim = raw_keys.nrows();
        let effective_k = k.min(dim).min(raw_keys.ncols().max(1));
        let mean = column_mean(raw_keys);
        let centered = center_columns(raw_keys, &mean);

        // Covariance: dim x dim
        let denom = (raw_keys.ncols().saturating_sub(1)).max(1) as f64;
        let cov = (&centered * centered.transpose()) / denom;
        let eig = SymmetricEigen::new(cov);

        let mut indices: Vec<usize> = (0..eig.eigenvalues.len()).collect();
        indices.sort_by(|&a, &b| {
            eig.eigenvalues[b]
                .partial_cmp(&eig.eigenvalues[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut components = DMatrix::zeros(dim, effective_k);
        for (j, &i) in indices.iter().take(effective_k).enumerate() {
            components.set_column(j, &eig.eigenvectors.column(i));
        }

        Ok(Self { mean, components })
    }

    /// Mean column vector `(dim, 1)`.
    pub fn mean(&self) -> &DMatrix<f64> {
        &self.mean
    }

    /// Orthonormal component matrix `(dim, k)`.
    pub fn components(&self) -> &DMatrix<f64> {
        &self.components
    }

    /// Effective number of retained components.
    pub fn k(&self) -> usize {
        self.components.ncols()
    }

    /// Project raw keys `(dim, n)` to k-dimensional coefficients `(k, n)`.
    ///
    /// # Panics
    /// Panics if input dimension does not match the fitted mean.
    pub fn transform(&self, raw_keys: &DMatrix<f64>) -> DMatrix<f64> {
        assert_eq!(
            raw_keys.nrows(),
            self.mean.nrows(),
            "raw key dim mismatch: expected {}, got {}",
            self.mean.nrows(),
            raw_keys.nrows()
        );
        let centered = center_columns(raw_keys, &self.mean);
        self.components.transpose() * centered
    }

    /// Reconstruct raw keys from coefficients `(k, n)`.
    ///
    /// # Panics
    /// Panics if coefficient row count does not match `k`.
    pub fn inverse_transform(&self, coeffs: &DMatrix<f64>) -> DMatrix<f64> {
        assert_eq!(
            coeffs.nrows(),
            self.k(),
            "coeff dim mismatch: expected {}, got {}",
            self.k(),
            coeffs.nrows()
        );
        let centered = &self.components * coeffs;
        let mut raw = centered;
        for mut col in raw.column_iter_mut() {
            col += &self.mean;
        }
        raw
    }

    /// Compress and reconstruct raw keys in original dimension.
    pub fn reconstruct(&self, raw_keys: &DMatrix<f64>) -> DMatrix<f64> {
        self.inverse_transform(&self.transform(raw_keys))
    }
}

/// Convenience: PCA compress raw keys to k components and reconstruct.
pub fn pca_project(raw_keys: &DMatrix<f64>, k: usize) -> DMatrix<f64> {
    PcaCompression::fit(raw_keys, k).reconstruct(raw_keys)
}
