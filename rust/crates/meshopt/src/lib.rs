#![no_std]
#![allow(clippy::too_many_arguments)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "std")]
extern crate std;

use core::fmt;

/// Library version encoded as `major * 1000 + minor * 10 + patch` (1.3 -> 1030).
pub const VERSION: u32 = 1030;

/// Errors returned by meshopt operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// Input parameters violate preconditions (e.g., invalid stride, count, or option).
    InvalidInput(&'static str),
    /// Destination buffer does not have enough capacity for the output.
    BufferTooSmall,
    /// Byte-size calculation overflowed `usize`.
    AllocationOverflow,
    /// Scratch allocator exceeded its nested block capacity (24 blocks).
    ScratchLimitExceeded,
    /// Index value exceeds the target index width (e.g., `u16::MAX`).
    IndexOverflow,
    /// Compressed stream decoding error.
    Codec(codec::CodecError),
}

impl From<codec::CodecError> for Error {
    #[inline]
    fn from(err: codec::CodecError) -> Self {
        Self::Codec(err)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::BufferTooSmall => f.write_str("destination buffer too small"),
            Self::AllocationOverflow => f.write_str("allocation size overflow"),
            Self::ScratchLimitExceeded => f.write_str("scratch allocator block limit exceeded"),
            Self::IndexOverflow => f.write_str("index value overflows target type"),
            Self::Codec(err) => write!(f, "codec error: {err}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for Error {}

pub mod cluster;
pub mod codec;
pub mod hash;
pub mod index;
pub mod omm;
pub mod quant;
pub mod scratch;
pub mod stream;

#[cfg(feature = "alloc")]
pub mod analyze;
#[cfg(feature = "clusterlod")]
pub mod clusterlod;
#[cfg(feature = "alloc")]
pub mod overdraw;
#[cfg(feature = "alloc")]
pub mod partition;
#[cfg(feature = "alloc")]
pub mod remap;
#[cfg(feature = "experimental")]
#[cfg(feature = "alloc")]
pub mod remesh;
#[cfg(feature = "alloc")]
pub mod simplify;
#[cfg(feature = "alloc")]
pub mod spatial;
#[cfg(feature = "alloc")]
pub mod stripify;
#[cfg(feature = "alloc")]
pub mod tangent;
#[cfg(feature = "alloc")]
pub mod topology;
#[cfg(feature = "alloc")]
pub mod vcache;
#[cfg(feature = "alloc")]
pub mod vfetch;

pub use index::{Index, IndexMutGuard, IndexSlice, MeshletTriangle, MeshletVertex};
pub use scratch::Scratch;
pub use stream::{AttributeView, PositionView, VertexBytes, VertexStream};
