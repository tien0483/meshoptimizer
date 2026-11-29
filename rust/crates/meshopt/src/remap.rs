//! Vertex remapping, triangle filtering, shadow index buffers, and position remap.

use crate::index::Index;
use crate::stream::{PositionView, VertexStream};
use crate::Error;

/// Generates a vertex remap table from a single vertex buffer and optional index buffer.
/// Returns the number of unique vertices.
pub fn generate_vertex_remap<T: Index>(
    _destination: &mut [u32],
    _indices: Option<&[T]>,
    _vertices: &[u8],
    _vertex_count: usize,
    _vertex_size: usize,
) -> Result<usize, Error> {
    todo!("generate_vertex_remap")
}

/// Generates a vertex remap table from multiple vertex streams (at most 16) and optional index buffer.
/// Returns the number of unique vertices.
pub fn generate_vertex_remap_multi<T: Index>(
    _destination: &mut [u32],
    _indices: Option<&[T]>,
    _vertex_count: usize,
    _streams: &[VertexStream<'_>],
) -> Result<usize, Error> {
    todo!("generate_vertex_remap_multi")
}

/// Generates a vertex remap table using position equality followed by an optional custom predicate.
pub fn generate_vertex_remap_custom<T: Index, F: FnMut(u32, u32) -> bool>(
    _destination: &mut [u32],
    _indices: Option<&[T]>,
    _positions: PositionView<'_>,
    _callback: Option<F>,
) -> Result<usize, Error> {
    todo!("generate_vertex_remap_custom")
}

/// Generates a remapped vertex buffer from `vertices` and `remap`.
pub fn remap_vertex_buffer(
    _destination: &mut [u8],
    _vertices: &[u8],
    _vertex_count: usize,
    _vertex_size: usize,
    _remap: &[u32],
) -> Result<(), Error> {
    todo!("remap_vertex_buffer")
}

/// Remaps a vertex buffer in-place using `remap`.
pub fn remap_vertex_buffer_in_place(
    _vertices: &mut [u8],
    _vertex_count: usize,
    _vertex_size: usize,
    _remap: &[u32],
) -> Result<(), Error> {
    todo!("remap_vertex_buffer_in_place")
}

/// Generates a remapped index buffer from `indices` (or `0..destination.len()` if `None`) and `remap`.
pub fn remap_index_buffer<T: Index>(
    _destination: &mut [T],
    _indices: Option<&[T]>,
    _remap: &[u32],
) -> Result<(), Error> {
    todo!("remap_index_buffer")
}

/// Remaps an index buffer in-place using `remap`.
pub fn remap_index_buffer_in_place<T: Index>(
    _indices: &mut [T],
    _remap: &[u32],
) -> Result<(), Error> {
    todo!("remap_index_buffer_in_place")
}

/// Filters out degenerate and duplicate triangles (preserving opposite windings).
pub fn filter_index_buffer<T: Index>(
    _destination: &mut [T],
    _indices: &[T],
    _vertices: &[u8],
    _vertex_count: usize,
    _vertex_size: usize,
    _vertex_stride: usize,
) -> Result<usize, Error> {
    todo!("filter_index_buffer")
}

/// Filters out degenerate and duplicate triangles using multiple vertex streams (at most 16).
pub fn filter_index_buffer_multi<T: Index>(
    _destination: &mut [T],
    _indices: &[T],
    _vertex_count: usize,
    _streams: &[VertexStream<'_>],
) -> Result<usize, Error> {
    todo!("filter_index_buffer_multi")
}

/// Filters out degenerate and duplicate triangles in-place.
pub fn filter_index_buffer_in_place<T: Index>(
    _indices: &mut [T],
    _vertices: &[u8],
    _vertex_count: usize,
    _vertex_size: usize,
    _vertex_stride: usize,
) -> Result<usize, Error> {
    todo!("filter_index_buffer_in_place")
}

/// Generates a shadow/Z-prepass index buffer mapping equivalent vertices to their first occurrence.
pub fn generate_shadow_index_buffer<T: Index>(
    _destination: &mut [T],
    _indices: &[T],
    _vertices: &[u8],
    _vertex_count: usize,
    _vertex_size: usize,
    _vertex_stride: usize,
) -> Result<(), Error> {
    todo!("generate_shadow_index_buffer")
}

/// Generates a shadow/Z-prepass index buffer using multiple vertex streams (at most 16).
pub fn generate_shadow_index_buffer_multi<T: Index>(
    _destination: &mut [T],
    _indices: &[T],
    _vertex_count: usize,
    _streams: &[VertexStream<'_>],
) -> Result<(), Error> {
    todo!("generate_shadow_index_buffer_multi")
}

/// Generates a remap table mapping all vertices with identical positions to the same existing index.
pub fn generate_position_remap(
    _destination: &mut [u32],
    _positions: PositionView<'_>,
) -> Result<(), Error> {
    todo!("generate_position_remap")
}
