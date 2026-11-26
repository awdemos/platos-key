use approx::assert_relative_eq;
use nalgebra::DMatrix;
use platos_key::{PcaCompression, ProcrustesMap, compose_maps, composed_equals_sequential};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Normal};

fn random_matrix(rows: usize, cols: usize, rng: &mut StdRng) -> DMatrix<f64> {
    let normal = Normal::new(0.0, 1.0).unwrap();
    DMatrix::from_fn(rows, cols, |_, _| normal.sample(rng))
}

#[test]
fn recovers_known_rotation_and_scale() {
    let mut rng = StdRng::seed_from_u64(42);
    let n = 256;
    let dim = 32;
    let donor = random_matrix(dim, n, &mut rng);

    let q = random_matrix(dim, dim, &mut rng).qr().q();
    let scale = 1.7;
    let recipient = (&q * &donor) * scale;

    let map = ProcrustesMap::fit(&donor, &recipient);
    let mapped = map.apply_raw_col(&donor.column(0).into_owned());
    let expected = recipient.column(0).into_owned();
    let err = (&mapped - &expected).norm();
    assert!(err < 1e-6, "reconstruction error too large: {err}");
    assert_relative_eq!(map.scale(), scale, epsilon = 1e-5);
}

#[test]
fn chained_map_matches_sequential_application() {
    let mut rng = StdRng::seed_from_u64(5);
    let n = 128;
    let a = random_matrix(24, n, &mut rng);
    let b = random_matrix(20, n, &mut rng);
    let c = random_matrix(16, n, &mut rng);

    let ab = ProcrustesMap::fit(&a, &b);
    let bc = ProcrustesMap::fit(&b, &c);
    let ac = compose_maps(&ab, &bc);

    let x = a.column(7).into_owned();
    let seq = bc.apply_raw_col(&ab.apply_raw_col(&x));
    let composed = ac.apply_raw_col(&x);
    let err = (&seq - &composed).norm();
    assert!(err < 1e-8, "chaining error too large: {err}");
    let x_mat = DMatrix::from_column_slice(a.nrows(), 1, x.as_slice());
    assert!(composed_equals_sequential(&ab, &bc, &x_mat, 1e-8));
}

#[test]
fn compose_raw_matches_sequential_when_intermediate_means_differ() {
    let mut rng = StdRng::seed_from_u64(9);
    let n = 64;
    let a = random_matrix(8, n, &mut rng);
    let b = random_matrix(6, n, &mut rng);
    let c = random_matrix(5, n, &mut rng);

    let ab = ProcrustesMap::fit(&a, &b);
    let b_shifted = b.map(|x| x + 3.0); // same centered structure, different mean
    let bc = ProcrustesMap::fit(&b_shifted, &c);
    let composed = compose_maps(&ab, &bc);

    let x = a.column(0).into_owned();
    let seq = bc.apply_raw_col(&ab.apply_raw_col(&x));
    let comp = composed.apply_raw_col(&x);
    let err = (&seq - &comp).norm();
    assert!(err < 1e-8, "raw composition mismatch: {err}");
}

#[test]
fn apply_raw_checks_dimension() {
    let a = DMatrix::from_fn(3, 2, |r, c| (r + c + 1) as f64);
    let b = DMatrix::from_fn(4, 2, |r, c| (r + 2 * c + 1) as f64);
    let map = ProcrustesMap::fit(&a, &b);
    let result = std::panic::catch_unwind(|| {
        let bad = DMatrix::<f64>::zeros(5, 1);
        let _ = map.apply_raw(&bad);
    });
    assert!(result.is_err());
}

#[test]
fn pca_reports_effective_k_and_checks_shapes() {
    let raw = DMatrix::from_fn(4, 3, |r, c| (r * 3 + c) as f64);
    let pca = PcaCompression::fit(&raw, 100);
    assert_eq!(pca.k(), 3);
    let result = std::panic::catch_unwind(|| {
        let bad = DMatrix::<f64>::zeros(2, 1);
        let _ = pca.transform(&bad);
    });
    assert!(result.is_err());
}
