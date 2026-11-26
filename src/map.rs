use nalgebra::{DMatrix, DVector, SVD};

use crate::data::{center_columns, column_mean};

/// A map that transfers a donor key into a recipient representation space.
pub trait RotationScaleMap {
    /// Map centered donor key(s) `(donor_dim, n)` into recipient centered space.
    fn map_centered(&self, donor_key: &DMatrix<f64>) -> DMatrix<f64>;

    /// Map raw donor key(s) `(donor_dim, n)` into recipient raw space.
    fn map_raw(&self, donor_key: &DMatrix<f64>) -> DMatrix<f64>;
}

/// Orthogonal Procrustes rotation plus one global scale.
///
/// For centered donor keys `X` and recipient keys `Y` (`dim x n`),
/// finds orthogonal `R` minimizing `||s * R * X - Y||_F`.
/// `R` is computed by thin SVD of `Y * X^T`, and `s` matches recipient spread:
/// `s = ||Y||_F / ||R*X||_F`.
///
/// Invariants:
/// - `rotation` has shape `(recipient_dim, donor_dim)`.
/// - `donor_mean` has shape `(donor_dim, 1)`.
/// - `recipient_mean` has shape `(recipient_dim, 1)`.
/// - `scale` is finite and non-negative.
#[derive(Debug, Clone)]
pub struct ProcrustesMap {
    rotation: DMatrix<f64>, // (recipient_dim, donor_dim)
    scale: f64,
    donor_mean: DMatrix<f64>,
    recipient_mean: DMatrix<f64>,
}

impl ProcrustesMap {
    /// Fit a rotation+scale map from raw key matrices `(dim, n)`.
    ///
    /// # Panics
    /// Panics when column counts differ, there are zero keys, or inputs contain
    /// non-finite values.
    pub fn fit(donor_raw: &DMatrix<f64>, recipient_raw: &DMatrix<f64>) -> Self {
        assert_eq!(
            donor_raw.ncols(),
            recipient_raw.ncols(),
            "donor and recipient must have same number of keys: donor has {}, recipient has {}",
            donor_raw.ncols(),
            recipient_raw.ncols()
        );
        assert!(donor_raw.ncols() > 0, "need at least one key to fit map");
        assert!(
            donor_raw.iter().all(|v| v.is_finite()),
            "donor keys must be finite"
        );
        assert!(
            recipient_raw.iter().all(|v| v.is_finite()),
            "recipient keys must be finite"
        );

        let donor_mean = column_mean(donor_raw);
        let recipient_mean = column_mean(recipient_raw);
        let x = center_columns(donor_raw, &donor_mean);
        let y = center_columns(recipient_raw, &recipient_mean);
        Self::fit_centered(x, y, donor_mean, recipient_mean)
    }

    fn fit_centered(
        donor_centered: DMatrix<f64>,
        recipient_centered: DMatrix<f64>,
        donor_mean: DMatrix<f64>,
        recipient_mean: DMatrix<f64>,
    ) -> Self {
        // Cross-covariance: recipient_dim x donor_dim
        let cov = &recipient_centered * donor_centered.transpose();
        let svd = SVD::new(cov, true, true);
        let u = svd.u.expect("thin SVD should return U");
        let vt = svd.v_t.expect("thin SVD should return V^T");
        let rotation = &u * &vt;

        let rx = &rotation * &donor_centered;
        let rx_norm = rx.norm();
        let y_norm = recipient_centered.norm();
        let scale = if rx_norm > 0.0 && y_norm.is_finite() {
            y_norm / rx_norm
        } else {
            1.0
        };

        Self {
            rotation,
            scale,
            donor_mean,
            recipient_mean,
        }
    }

    /// Rotation matrix with shape `(recipient_dim, donor_dim)`.
    pub fn rotation(&self) -> &DMatrix<f64> {
        &self.rotation
    }

    /// Global scale factor applied after rotation.
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// Donor mean with shape `(donor_dim, 1)`.
    pub fn donor_mean(&self) -> &DMatrix<f64> {
        &self.donor_mean
    }

    /// Recipient mean with shape `(recipient_dim, 1)`.
    pub fn recipient_mean(&self) -> &DMatrix<f64> {
        &self.recipient_mean
    }

    /// Build a map from validated parts.
    ///
    /// This is used by composition and advanced callers that already have a
    /// compatible affine map in this representation.
    pub fn from_parts(
        rotation: DMatrix<f64>,
        scale: f64,
        donor_mean: DMatrix<f64>,
        recipient_mean: DMatrix<f64>,
    ) -> Result<Self, String> {
        if !scale.is_finite() {
            return Err("scale must be finite".to_string());
        }
        if rotation.nrows() != recipient_mean.nrows() {
            return Err(format!(
                "rotation/recipient_mean row mismatch: {} vs {}",
                rotation.nrows(),
                recipient_mean.nrows()
            ));
        }
        if rotation.ncols() != donor_mean.nrows() {
            return Err(format!(
                "rotation/donor_mean dim mismatch: {} vs {}",
                rotation.ncols(),
                donor_mean.nrows()
            ));
        }
        if donor_mean.ncols() != 1 || recipient_mean.ncols() != 1 {
            return Err("means must be column vectors with shape (dim, 1)".to_string());
        }
        if !rotation.iter().all(|v| v.is_finite())
            || !donor_mean.iter().all(|v| v.is_finite())
            || !recipient_mean.iter().all(|v| v.is_finite())
        {
            return Err("map parts must be finite".to_string());
        }
        Ok(Self {
            rotation,
            scale,
            donor_mean,
            recipient_mean,
        })
    }

    /// Apply the map to centered donor key(s) `(donor_dim, n)`.
    ///
    /// # Panics
    /// Panics if row count does not match donor dimension.
    pub fn apply_centered(&self, donor_centered: &DMatrix<f64>) -> DMatrix<f64> {
        assert_eq!(
            donor_centered.nrows(),
            self.rotation.ncols(),
            "donor centered key dim mismatch: expected {}, got {}",
            self.rotation.ncols(),
            donor_centered.nrows()
        );
        (&self.rotation * donor_centered) * self.scale
    }

    /// Apply the map to raw donor key(s) `(donor_dim, n)`.
    ///
    /// # Panics
    /// Panics if row count does not match donor dimension.
    pub fn apply_raw(&self, donor_raw: &DMatrix<f64>) -> DMatrix<f64> {
        assert_eq!(
            donor_raw.nrows(),
            self.donor_mean.nrows(),
            "donor key dim mismatch: expected {}, got {}",
            self.donor_mean.nrows(),
            donor_raw.nrows()
        );
        let donor_centered = center_columns(donor_raw, &self.donor_mean);
        let mut mapped = self.apply_centered(&donor_centered);
        for mut col in mapped.column_iter_mut() {
            col += self.recipient_mean.column(0);
        }
        mapped
    }

    /// Apply the map to a raw donor column vector.
    ///
    /// # Panics
    /// Panics if vector length does not match donor dimension.
    pub fn apply_raw_col(&self, donor_raw: &DVector<f64>) -> DVector<f64> {
        assert_eq!(
            donor_raw.len(),
            self.donor_mean.nrows(),
            "donor key dim mismatch: expected {}, got {}",
            self.donor_mean.nrows(),
            donor_raw.len()
        );
        let donor_centered = donor_raw - self.donor_mean.column(0);
        (&self.rotation * donor_centered) * self.scale + self.recipient_mean.column(0)
    }
}

impl RotationScaleMap for ProcrustesMap {
    fn map_centered(&self, donor_key: &DMatrix<f64>) -> DMatrix<f64> {
        self.apply_centered(donor_key)
    }

    fn map_raw(&self, donor_key: &DMatrix<f64>) -> DMatrix<f64> {
        self.apply_raw(donor_key)
    }
}
