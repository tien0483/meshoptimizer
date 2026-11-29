//! Topology index buffer generators (adjacency, tessellation, provoking).

use crate::index::Index;
use crate::stream::PositionView;
use crate::Error;

/// Generates a 6-vertex-per-triangle adjacency index buffer (`destination.len() >= indices.len() * 2`).
pub fn generate_adjacency_index_buffer<T: Index>(
    _destination: &mut [T],
    _indices: &[T],
    _positions: PositionView<'_>,
) -> Result<(), Error> {
    todo!("generate_adjacency_index_buffer")
}

/// Generates a 12-vertex-per-triangle PN-AEN tessellation index buffer (`destination.len() >= indices.len() * 4`).
pub fn generate_tessellation_index_buffer<T: Index>(
    _destination: &mut [T],
    _indices: &[T],
    _positions: PositionView<'_>,
) -> Result<(), Error> {
    todo!("generate_tessellation_index_buffer")
}

/// Generates a provoking-vertex index buffer and reorder table, returning the reorder table size.
pub fn generate_provoking_index_buffer<T: Index>(
    _destination: &mut [T],
    _reorder: &mut [u32],
    _indices: &[T],
    _vertex_count: usize,
) -> Result<usize, Error> {
    todo!("generate_provoking_index_buffer")
}
