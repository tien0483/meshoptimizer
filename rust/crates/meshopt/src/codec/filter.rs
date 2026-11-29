//! Vertex buffer filter encoders and decoders (Oct, Quat, Exp, Color).

use super::CodecError;

/// Exponent sharing mode for [`encode_filter_exp`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EncodeExpMode {
    /// Separate exponent per component (maximum quality).
    #[default]
    Separate = 0,
    /// Shared exponent across all components of each vector.
    SharedVector = 1,
    /// Shared exponent across all values of a given component.
    SharedComponent = 2,
    /// Separate exponent per component, clamped to 0.
    Clamped = 3,
}

/// Decodes octahedral-encoded unit vectors in-place (`stride` 4 or 8).
pub fn decode_filter_oct(
    _buffer: &mut [u8],
    _count: usize,
    _stride: usize,
) -> Result<(), CodecError> {
    todo!("decode_filter_oct")
}

/// Decodes 3-component quaternion encoding in-place (`stride` 8).
pub fn decode_filter_quat(
    _buffer: &mut [u8],
    _count: usize,
    _stride: usize,
) -> Result<(), CodecError> {
    todo!("decode_filter_quat")
}

/// Decodes exponential floating-point encoding in-place (`stride % 4 == 0`).
pub fn decode_filter_exp(
    _buffer: &mut [u8],
    _count: usize,
    _stride: usize,
) -> Result<(), CodecError> {
    todo!("decode_filter_exp")
}

/// Decodes YCoCg (+A) color encoding in-place (`stride` 4 or 8).
pub fn decode_filter_color(
    _buffer: &mut [u8],
    _count: usize,
    _stride: usize,
) -> Result<(), CodecError> {
    todo!("decode_filter_color")
}

/// Encodes unit vectors with `bits`-bit (`2..=16`) octahedral encoding.
#[cfg(feature = "alloc")]
pub fn encode_filter_oct(
    _destination: &mut [u8],
    _count: usize,
    _stride: usize,
    _bits: u32,
    _data: &[f32],
) -> Result<(), CodecError> {
    todo!("encode_filter_oct")
}

/// Encodes unit quaternions with `bits`-bit (`4..=16`) component encoding.
#[cfg(feature = "alloc")]
pub fn encode_filter_quat(
    _destination: &mut [u8],
    _count: usize,
    _stride: usize,
    _bits: u32,
    _data: &[f32],
) -> Result<(), CodecError> {
    todo!("encode_filter_quat")
}

/// Encodes finite floating-point data with 8-bit exponent and `bits`-bit (`1..=24`) mantissa.
#[cfg(feature = "alloc")]
pub fn encode_filter_exp(
    _destination: &mut [u8],
    _count: usize,
    _stride: usize,
    _bits: u32,
    _data: &[f32],
    _mode: EncodeExpMode,
) -> Result<(), CodecError> {
    todo!("encode_filter_exp")
}

/// Encodes RGBA colors in YCoCg (+A) space with `bits`-bit (`2..=16`) component encoding.
#[cfg(feature = "alloc")]
pub fn encode_filter_color(
    _destination: &mut [u8],
    _count: usize,
    _stride: usize,
    _bits: u32,
    _data: &[f32],
) -> Result<(), CodecError> {
    todo!("encode_filter_color")
}
