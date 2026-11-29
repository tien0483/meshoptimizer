//! Vertex, index, meshlet, and filter compression codecs.

use core::fmt;

pub mod filter;
pub mod index;
pub mod meshlet;
pub mod vertex;

/// Header byte prefix for vertex buffer streams (`0xa0 | version`).
pub const VERTEX_HEADER: u8 = 0xa0;
/// Header byte prefix for triangle index buffer streams (`0xe0 | version`).
pub const INDEX_HEADER: u8 = 0xe0;
/// Header byte prefix for index sequence streams (`0xd0 | version`).
pub const SEQUENCE_HEADER: u8 = 0xd0;

/// Maximum supported vertex buffer bitstream version.
pub const MAX_DECODE_VERTEX_VERSION: u8 = 1;
/// Maximum supported index buffer and index sequence bitstream version.
pub const MAX_DECODE_INDEX_VERSION: u8 = 1;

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

impl CodecError {
    /// Returns the C-compatible negative error code (`-1`, `-2`, `-3`, `-4`).
    #[inline]
    pub const fn code(self) -> i32 {
        self as i32
    }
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

#[cfg(feature = "std")]
impl std::error::Error for CodecError {}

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
