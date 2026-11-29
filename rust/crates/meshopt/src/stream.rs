//! Safe vertex stream and attribute view descriptors.

use crate::Error;

/// Safe equivalent of `meshopt_Stream` (`src/meshoptimizer.h:46-51`).
#[derive(Debug, Clone, Copy)]
pub struct VertexStream<'a> {
    pub data: &'a [u8],
    pub size: usize,
    pub stride: usize,
}

impl<'a> VertexStream<'a> {
    /// Validates and constructs a `VertexStream`.
    pub fn new(
        data: &'a [u8],
        size: usize,
        stride: usize,
        vertex_count: usize,
    ) -> Result<Self, Error> {
        if size == 0 || size > 256 || stride < size {
            return Err(Error::InvalidInput("invalid vertex stream size or stride"));
        }
        if vertex_count > 0 {
            let required = (vertex_count - 1)
                .checked_mul(stride)
                .and_then(|v| v.checked_add(size))
                .ok_or(Error::AllocationOverflow)?;
            if data.len() < required {
                return Err(Error::InvalidInput(
                    "vertex stream buffer shorter than vertex_count",
                ));
            }
        }
        Ok(Self { data, size, stride })
    }
}

/// Marker trait for plain-old-data vertex structs that can be viewed as raw bytes
/// with no uninitialized padding bytes.
pub trait VertexBytes: bytemuck::Pod {}

impl<T: bytemuck::Pod> VertexBytes for T {}

/// Safe descriptor for strided `float3` position views (`stride` in `12..=256`, `% 4 == 0`).
#[derive(Debug, Clone, Copy)]
pub struct PositionView<'a> {
    bytes: &'a [u8],
    stride: usize,
    vertex_count: usize,
}

impl<'a> PositionView<'a> {
    /// Validates and constructs a `PositionView` from raw bytes.
    #[allow(clippy::manual_is_multiple_of)]
    pub fn from_bytes(bytes: &'a [u8], vertex_count: usize, stride: usize) -> Result<Self, Error> {
        if !(12..=256).contains(&stride) || stride % 4 != 0 {
            return Err(Error::InvalidInput(
                "position stride must be 12..=256 and multiple of 4",
            ));
        }
        if vertex_count > 0 {
            let required = (vertex_count - 1)
                .checked_mul(stride)
                .and_then(|v| v.checked_add(12))
                .ok_or(Error::AllocationOverflow)?;
            if bytes.len() < required {
                return Err(Error::InvalidInput("position buffer too short"));
            }
        }
        Ok(Self {
            bytes,
            stride,
            vertex_count,
        })
    }

    /// Constructs a tightly packed `PositionView` from `&[[f32; 3]]`.
    pub fn from_slice(positions: &'a [[f32; 3]]) -> Self {
        Self {
            bytes: bytemuck::cast_slice(positions),
            stride: 12,
            vertex_count: positions.len(),
        }
    }

    #[inline]
    pub fn as_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    #[inline]
    pub fn stride(&self) -> usize {
        self.stride
    }

    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.vertex_count
    }
}

/// Safe descriptor for strided `float[attribute_count]` views (`attribute_count <= 32`, `stride <= 256`, `% 4 == 0`).
#[derive(Debug, Clone, Copy)]
pub struct AttributeView<'a> {
    bytes: &'a [u8],
    stride: usize,
    attribute_count: usize,
    vertex_count: usize,
}

impl<'a> AttributeView<'a> {
    /// Validates and constructs an `AttributeView` from raw bytes.
    #[allow(clippy::manual_is_multiple_of)]
    pub fn from_bytes(
        bytes: &'a [u8],
        vertex_count: usize,
        stride: usize,
        attribute_count: usize,
    ) -> Result<Self, Error> {
        if attribute_count > 32 || stride > 256 || stride % 4 != 0 || stride < attribute_count * 4 {
            return Err(Error::InvalidInput("invalid attribute view parameters"));
        }
        if vertex_count > 0 && attribute_count > 0 {
            let required = (vertex_count - 1)
                .checked_mul(stride)
                .and_then(|v| v.checked_add(attribute_count * 4))
                .ok_or(Error::AllocationOverflow)?;
            if bytes.len() < required {
                return Err(Error::InvalidInput("attribute buffer too short"));
            }
        }
        Ok(Self {
            bytes,
            stride,
            attribute_count,
            vertex_count,
        })
    }

    #[inline]
    pub fn as_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    #[inline]
    pub fn stride(&self) -> usize {
        self.stride
    }

    #[inline]
    pub fn attribute_count(&self) -> usize {
        self.attribute_count
    }

    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.vertex_count
    }
}
