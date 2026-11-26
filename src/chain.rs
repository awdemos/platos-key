use nalgebra::DMatrix;

use crate::map::ProcrustesMap;

/// Compose two Procrustes maps A->B and B->C into an A->C map.
///
/// Centered composition is exact:
/// `R2*s2 * (R1*s1 * x) = (R2*R1) * (s1*s2) * x`.
///
/// Raw composition is made sequentially consistent by mapping A's donor mean
/// through `A->B` then `B->C`, so `compose_maps(...).apply_raw(x)` matches
/// applying the maps sequentially.
///
/// # Panics
/// Panics when intermediate dimensions do not match.
pub fn compose_maps(a_to_b: &ProcrustesMap, b_to_c: &ProcrustesMap) -> ProcrustesMap {
    assert_eq!(
        a_to_b.rotation().nrows(),
        b_to_c.rotation().ncols(),
        "intermediate dimensions must match for composition: A->B recipient dim {}, B->C donor dim {}",
        a_to_b.rotation().nrows(),
        b_to_c.rotation().ncols()
    );

    let rotation = b_to_c.rotation() * a_to_b.rotation();
    let scale = a_to_b.scale() * b_to_c.scale();
    let donor_mean = a_to_b.donor_mean().clone_owned();
    let recipient_mean = b_to_c.apply_raw(&a_to_b.apply_raw(&donor_mean));

    ProcrustesMap::from_parts(rotation, scale, donor_mean, recipient_mean)
        .expect("composed map parts must have compatible shapes")
}

/// Compose maps in order [A->B, B->C, C->D] => A->D.
pub fn compose_chain(maps: &[ProcrustesMap]) -> Option<ProcrustesMap> {
    let mut iter = maps.iter();
    let first = iter.next()?.clone();
    Some(iter.fold(first, |acc, next| compose_maps(&acc, next)))
}

/// Sanity-check helper: apply composed map and sequential maps to same key.
pub fn composed_equals_sequential(
    a_to_b: &ProcrustesMap,
    b_to_c: &ProcrustesMap,
    donor_raw: &DMatrix<f64>,
    eps: f64,
) -> bool {
    let composed = compose_maps(a_to_b, b_to_c).apply_raw(donor_raw);
    let sequential = b_to_c.apply_raw(&a_to_b.apply_raw(donor_raw));
    (&composed - sequential).norm() <= eps
}
