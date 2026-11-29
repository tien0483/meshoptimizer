//! Opacity micromap (OMM) measurement, rasterization, and compaction.

#[cfg(feature = "alloc")]
use crate::index::Index;
use crate::Error;

/// Computes subdivision levels and deduplicated triangle sources for opacity micromaps.
#[cfg(feature = "alloc")]
pub fn opacity_map_measure<T: Index>(
    _levels: &mut [u8],
    _sources: &mut [u32],
    _omm_indices: &mut [i32],
    _indices: &[T],
    _vertex_uvs: &[u8],
    _vertex_count: usize,
    _vertex_uvs_stride: usize,
    _texture_width: u32,
    _texture_height: u32,
    _max_level: i32,
    _target_edge: f32,
) -> Result<usize, Error> {
    todo!("opacity_map_measure")
}

/// Returns the byte size of a single opacity micromap entry for `(level, states)`.
/// Works in pure `#![no_std]` without `alloc`.
pub fn opacity_map_entry_size(_level: i32, _states: i32) -> Result<usize, Error> {
    todo!("opacity_map_entry_size")
}

/// Rasterizes opacity state for a single triangle entry in Vulkan bird order.
/// Works in pure `#![no_std]` without `alloc`.
pub fn opacity_map_rasterize(
    _result: &mut [u8],
    _level: i32,
    _states: i32,
    _uv0: [f32; 2],
    _uv1: [f32; 2],
    _uv2: [f32; 2],
    _texture_data: &[u8],
    _texture_stride: usize,
    _texture_pitch: usize,
    _texture_width: u32,
    _texture_height: u32,
) -> Result<(), Error> {
    todo!("opacity_map_rasterize")
}

/// Compacts and deduplicates opacity micromap entries, returning the compacted entry count.
#[cfg(feature = "alloc")]
pub fn opacity_map_compact(
    _data: &mut [u8],
    _levels: &mut [u8],
    _offsets: &mut [u32],
    _omm_count: usize,
    _omm_indices: &mut [i32],
    _triangle_count: usize,
    _states: i32,
) -> Result<usize, Error> {
    todo!("opacity_map_compact")
}
