//! Vertex fetch cache optimizers.

use crate::index::Index;
use crate::Error;

/// Reorders vertices into `destination` and updates `indices` in-place to reduce memory fetches.
/// Returns the number of unique referenced vertices.
pub fn optimize_vertex_fetch<T: Index>(
    _destination: &mut [u8],
    _indices: &mut [T],
    _vertices: &[u8],
    _vertex_count: usize,
    _vertex_size: usize,
) -> Result<usize, Error> {
    todo!("optimize_vertex_fetch")
}

/// In-place version of [`optimize_vertex_fetch`] mutating both `vertices` and `indices`.
pub fn optimize_vertex_fetch_in_place<T: Index>(
    _indices: &mut [T],
    _vertices: &mut [u8],
    _vertex_count: usize,
    _vertex_size: usize,
) -> Result<usize, Error> {
    todo!("optimize_vertex_fetch_in_place")
}

/// Generates a vertex fetch remap table (`destination.len() >= vertex_count`).
/// Returns the number of unique referenced vertices.
pub fn optimize_vertex_fetch_remap<T: Index>(
    _destination: &mut [u32],
    _indices: &[T],
    _vertex_count: usize,
) -> Result<usize, Error> {
    todo!("optimize_vertex_fetch_remap")
}
