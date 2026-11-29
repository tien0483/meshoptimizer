//! Vertex, index, meshlet, and filter compression codecs.

use core::fmt;

pub mod filter;
pub mod index;
pub mod meshlet;
pub mod vertex;

/// Codec decoding errors matching C return codes `-1`, `-2`, and `-3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodecError {
    /// Invalid header byte or unsupported format version (`-1`).
    InvalidHeader = -1,
    /// Truncated or corrupt compressed stream (`-2`).
    CorruptStream = -2,
    /// Trailing bytes or length mismatch (`-3`).
    TrailingBytes = -3,
    /// Invalid caller-provided buffer size, stride, or alignment.
    InvalidArguments = -4,
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHeader => f.write_str("invalid codec header or version (-1)"),
            Self::CorruptStream => f.write_str("corrupt or truncated codec stream (-2)"),
            Self::TrailingBytes => f.write_str("trailing bytes or length mismatch (-3)"),
            Self::InvalidArguments => f.write_str("invalid codec arguments"),
        }
    }
}

/// Format version for vertex and index encoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EncodeVersion {
    /// Legacy format version 0 (decodable by all library versions).
    V0 = 0,
    /// Current format version 1 (default).
    #[default]
    V1 = 1,
}

/// Options for [`vertex::encode_vertex_buffer_level`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodeVertexOptions {
    pub level: u8,
    pub version: EncodeVersion,
}

impl Default for EncodeVertexOptions {
    #[inline]
    fn default() -> Self {
        Self {
            level: 2,
            version: EncodeVersion::V1,
        }
    }
}

/// Options for [`index::encode_index_buffer`] and [`index::encode_index_sequence`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EncodeIndexOptions {
    pub version: EncodeVersion,
}
