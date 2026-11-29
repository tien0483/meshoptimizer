//! Index buffer (`0xe0`/`0xe1`) and index sequence (`0xd0`/`0xd1`) compression and decompression.

use crate::index::Index;

#[cfg(feature = "alloc")]
use super::EncodeIndexOptions;
use super::{CodecError, EncodeVersion};

/// Encodes a triangle-list index buffer into `buffer` using default options (`version = V1`).
#[cfg(feature = "alloc")]
pub fn encode_index_buffer<T: Index>(
    _buffer: &mut [u8],
    _indices: &[T],
) -> Result<usize, CodecError> {
    todo!("encode_index_buffer")
}

/// Encodes a triangle-list index buffer into `buffer` with explicit [`EncodeIndexOptions`].
#[cfg(feature = "alloc")]
pub fn encode_index_buffer_with_options<T: Index>(
    _buffer: &mut [u8],
    _indices: &[T],
    _options: EncodeIndexOptions,
) -> Result<usize, CodecError> {
    todo!("encode_index_buffer_with_options")
}

/// Returns the worst-case encoded byte size for [`encode_index_buffer`].
pub fn encode_index_buffer_bound(_index_count: usize, _vertex_count: usize) -> usize {
    todo!("encode_index_buffer_bound")
}

/// Decodes a compressed index buffer into `destination`.
/// Works in pure `#![no_std]` without `alloc`.
pub fn decode_index_buffer<T: Index>(
    _destination: &mut [T],
    _buffer: &[u8],
) -> Result<(), CodecError> {
    todo!("decode_index_buffer")
}

/// Returns the encoded index format version from `buffer`.
pub fn decode_index_version(_buffer: &[u8]) -> Result<EncodeVersion, CodecError> {
    todo!("decode_index_version")
}

/// Encodes an arbitrary index sequence into `buffer` using default options (`version = V1`).
#[cfg(feature = "alloc")]
pub fn encode_index_sequence<T: Index>(
    _buffer: &mut [u8],
    _indices: &[T],
) -> Result<usize, CodecError> {
    todo!("encode_index_sequence")
}

/// Encodes an arbitrary index sequence into `buffer` with explicit [`EncodeIndexOptions`].
#[cfg(feature = "alloc")]
pub fn encode_index_sequence_with_options<T: Index>(
    _buffer: &mut [u8],
    _indices: &[T],
    _options: EncodeIndexOptions,
) -> Result<usize, CodecError> {
    todo!("encode_index_sequence_with_options")
}

/// Returns the worst-case encoded byte size for [`encode_index_sequence`].
pub fn encode_index_sequence_bound(_index_count: usize, _vertex_count: usize) -> usize {
    todo!("encode_index_sequence_bound")
}

/// Decodes a compressed index sequence into `destination`.
/// Works in pure `#![no_std]` without `alloc`.
pub fn decode_index_sequence<T: Index>(
    _destination: &mut [T],
    _buffer: &[u8],
) -> Result<(), CodecError> {
    todo!("decode_index_sequence")
}
