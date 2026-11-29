//! Headerless meshlet compression and decompression.

use crate::index::{MeshletTriangle, MeshletVertex};

use super::CodecError;

/// Encodes a single meshlet's vertex references and micro-triangle indices into `buffer`.
#[cfg(feature = "alloc")]
pub fn encode_meshlet(
    _buffer: &mut [u8],
    _vertices: Option<&[u32]>,
    _triangles: &[u8],
    _triangle_count: usize,
) -> Result<usize, CodecError> {
    todo!("encode_meshlet")
}

/// Returns the worst-case encoded byte size for [`encode_meshlet`].
pub fn encode_meshlet_bound(_max_vertices: usize, _max_triangles: usize) -> usize {
    todo!("encode_meshlet_bound")
}

/// Decodes a compressed meshlet into caller-provided `vertices` and `triangles` buffers.
/// Works in pure `#![no_std]` without `alloc`.
pub fn decode_meshlet<V: MeshletVertex, T: MeshletTriangle>(
    _vertices: Option<&mut [V]>,
    _vertex_count: usize,
    _triangles: &mut [T],
    _triangle_count: usize,
    _buffer: &[u8],
) -> Result<(), CodecError> {
    todo!("decode_meshlet")
}

/// Decodes a compressed meshlet into 16-byte-aligned `u32` vertex and packed `u32` triangle buffers.
/// Works in pure `#![no_std]` without `alloc`.
pub fn decode_meshlet_raw(
    _vertices: Option<&mut [u32]>,
    _vertex_count: usize,
    _triangles: &mut [u32],
    _triangle_count: usize,
    _buffer: &[u8],
) -> Result<(), CodecError> {
    todo!("decode_meshlet_raw")
}
