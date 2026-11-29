//! Vertex buffer compression and decompression (`0xa0`/`0xa1`).

#[cfg(feature = "alloc")]
use super::EncodeVertexOptions;
use super::{CodecError, EncodeVersion};

/// Encodes vertex data into `buffer` using default options (`level = 2, version = V1`).
#[cfg(feature = "alloc")]
pub fn encode_vertex_buffer(
    _buffer: &mut [u8],
    _vertices: &[u8],
    _vertex_count: usize,
    _vertex_size: usize,
) -> Result<usize, CodecError> {
    todo!("encode_vertex_buffer")
}

/// Encodes vertex data into `buffer` with explicit compression `level` (`0..=3`) and `version`.
#[cfg(feature = "alloc")]
pub fn encode_vertex_buffer_level(
    _buffer: &mut [u8],
    _vertices: &[u8],
    _vertex_count: usize,
    _vertex_size: usize,
    _options: EncodeVertexOptions,
) -> Result<usize, CodecError> {
    todo!("encode_vertex_buffer_level")
}

/// Returns the worst-case encoded byte size for [`encode_vertex_buffer`].
pub fn encode_vertex_buffer_bound(_vertex_count: usize, _vertex_size: usize) -> usize {
    todo!("encode_vertex_buffer_bound")
}

/// Decodes vertex data from `buffer` into `destination`.
/// Works in pure `#![no_std]` without `alloc`.
pub fn decode_vertex_buffer(
    _destination: &mut [u8],
    _vertex_count: usize,
    _vertex_size: usize,
    _buffer: &[u8],
) -> Result<(), CodecError> {
    todo!("decode_vertex_buffer")
}

/// Returns the encoded vertex format version from `buffer`, or `Err(CodecError::InvalidHeader)`.
pub fn decode_vertex_version(_buffer: &[u8]) -> Result<EncodeVersion, CodecError> {
    todo!("decode_vertex_version")
}
