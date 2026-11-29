//! Vertex transform cache optimizers (Forsyth LRU, strip-oriented, Tipsify FIFO).

use crate::index::Index;
use crate::Error;

/// Reorders `indices` into `destination` to reduce GPU vertex shader invocations (Forsyth LRU).
pub fn optimize_vertex_cache<T: Index>(
    _destination: &mut [T],
    _indices: &[T],
    _vertex_count: usize,
) -> Result<(), Error> {
    todo!("optimize_vertex_cache")
}

/// In-place version of [`optimize_vertex_cache`].
pub fn optimize_vertex_cache_in_place<T: Index>(
    _indices: &mut [T],
    _vertex_count: usize,
) -> Result<(), Error> {
    todo!("optimize_vertex_cache_in_place")
}

/// Reorders `indices` into `destination` for strip-like caches and improved compression.
pub fn optimize_vertex_cache_strip<T: Index>(
    _destination: &mut [T],
    _indices: &[T],
    _vertex_count: usize,
) -> Result<(), Error> {
    todo!("optimize_vertex_cache_strip")
}

/// In-place version of [`optimize_vertex_cache_strip`].
pub fn optimize_vertex_cache_strip_in_place<T: Index>(
    _indices: &mut [T],
    _vertex_count: usize,
) -> Result<(), Error> {
    todo!("optimize_vertex_cache_strip_in_place")
}

/// Reorders `indices` into `destination` using a Tipsify FIFO cache of size `cache_size`.
pub fn optimize_vertex_cache_fifo<T: Index>(
    _destination: &mut [T],
    _indices: &[T],
    _vertex_count: usize,
    _cache_size: u32,
) -> Result<(), Error> {
    todo!("optimize_vertex_cache_fifo")
}

/// In-place version of [`optimize_vertex_cache_fifo`].
pub fn optimize_vertex_cache_fifo_in_place<T: Index>(
    _indices: &mut [T],
    _vertex_count: usize,
    _cache_size: u32,
) -> Result<(), Error> {
    todo!("optimize_vertex_cache_fifo_in_place")
}
