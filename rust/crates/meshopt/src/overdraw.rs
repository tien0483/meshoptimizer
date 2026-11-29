//! Overdraw optimizer (hard/soft cluster boundaries + 11-bit counting sort).

use crate::index::Index;
use crate::stream::PositionView;
use crate::Error;

/// Reorders vertex-cache-optimized `indices` into `destination` to reduce pixel overdraw.
pub fn optimize_overdraw<T: Index>(
    _destination: &mut [T],
    _indices: &[T],
    _positions: PositionView<'_>,
    _threshold: f32,
) -> Result<(), Error> {
    todo!("optimize_overdraw")
}

/// In-place version of [`optimize_overdraw`].
pub fn optimize_overdraw_in_place<T: Index>(
    _indices: &mut [T],
    _positions: PositionView<'_>,
    _threshold: f32,
) -> Result<(), Error> {
    todo!("optimize_overdraw_in_place")
}
