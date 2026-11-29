//! Spatial sorting and point clustering (Morton / radix).

use crate::index::Index;
use crate::stream::PositionView;
use crate::Error;

/// Generates a remap table reordering points for spatial locality.
pub fn spatial_sort_remap(
    _destination: &mut [u32],
    _positions: PositionView<'_>,
) -> Result<(), Error> {
    todo!("spatial_sort_remap")
}

/// Reorders triangles for spatial locality into `destination`.
pub fn spatial_sort_triangles<T: Index>(
    _destination: &mut [T],
    _indices: &[T],
    _positions: PositionView<'_>,
) -> Result<(), Error> {
    todo!("spatial_sort_triangles")
}

/// In-place version of [`spatial_sort_triangles`].
pub fn spatial_sort_triangles_in_place<T: Index>(
    _indices: &mut [T],
    _positions: PositionView<'_>,
) -> Result<(), Error> {
    todo!("spatial_sort_triangles_in_place")
}

/// Reorders points into chunks of `cluster_size` optimized for spatial locality.
pub fn spatial_cluster_points(
    _destination: &mut [u32],
    _positions: PositionView<'_>,
    _cluster_size: usize,
) -> Result<(), Error> {
    todo!("spatial_cluster_points")
}
