//! Triangle stripification and unstripification.

use crate::index::Index;
use crate::Error;

/// Converts a vertex-cache-optimized triangle list to a triangle strip.
pub fn stripify<T: Index>(
    _destination: &mut [T],
    _indices: &[T],
    _vertex_count: usize,
    _restart_index: u32,
) -> Result<usize, Error> {
    todo!("stripify")
}

/// Returns the worst-case output index count for [`stripify`].
pub fn stripify_bound(_index_count: usize) -> usize {
    todo!("stripify_bound")
}

/// Converts a triangle strip back to a triangle list.
pub fn unstripify<T: Index>(
    _destination: &mut [T],
    _indices: &[T],
    _restart_index: u32,
) -> Result<usize, Error> {
    todo!("unstripify")
}

/// Returns the worst-case output index count for [`unstripify`].
pub fn unstripify_bound(_index_count: usize) -> usize {
    todo!("unstripify_bound")
}
