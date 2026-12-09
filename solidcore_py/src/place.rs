//! Placements: the 4×4 matrices Python passes and the kernel's convention for them.
//!
//! Python gives a placement as a row-major 4×4 matrix acting on column vectors,
//! `p' = M @ (x, y, z, 1)`, the translation in the last column (the convention of numpy and of
//! most CAD libraries). The kernel takes the transpose: rows 0–2 the images of x, y and z, row 3
//! the translation (`p' = p·A + t`). The binding only transposes; composing and inverting are the
//! kernel's ([`solidcore_ops::affine`]).

use solidcore_ops::affine;

/// A placement in the kernel's convention.
pub(crate) type Matrix = affine::Matrix;

/// A Python placement (`p' = M @ p`) in the kernel's convention.
pub(crate) fn from_python(m: [[f64; 4]; 4]) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| m[j][i]))
}

/// A kernel placement in Python's convention.
pub(crate) fn to_python(m: &Matrix) -> [[f64; 4]; 4] {
    std::array::from_fn(|i| std::array::from_fn(|j| m[j][i]))
}

/// Whether a placement moves nothing: exactly the identity.
pub(crate) fn is_identity(m: &Matrix) -> bool {
    (0..4).all(|i| (0..4).all(|j| m[i][j] == if i == j { 1.0 } else { 0.0 }))
}

/// Whether `m` is a rotation (or reflection) and a translation, at tolerances tight enough
/// that measures of the unplaced body hold for the placed one to their own accuracy.
pub(crate) fn is_rigid(m: &Matrix) -> bool {
    affine::is_rigid(m, 1e-12, 1e-12)
}

/// Whether `m` is a rotation and translation that keeps handedness (no reflection).
pub(crate) fn is_proper_rigid(m: &Matrix) -> bool {
    is_rigid(m) && affine::linear_determinant(m) > 0.0
}

/// `p` mapped by `m`.
pub(crate) fn point(m: &Matrix, p: [f64; 3]) -> [f64; 3] {
    affine::point(m, p.into()).into()
}
