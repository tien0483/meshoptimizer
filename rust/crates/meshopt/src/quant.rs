//! Quantization primitives (`quantize_half`, `dequantize_half`, `quantize_float`, `quantize_unorm/snorm`, `compute_position_exponent`).

/// Quantizes a float into IEEE-754 fp16 (`u16`).
pub fn quantize_half(_v: f32) -> u16 {
    todo!("quantize_half")
}

/// Reverses fp16 quantization back to `f32`.
pub fn dequantize_half(_h: u16) -> f32 {
    todo!("dequantize_half")
}

/// Quantizes a float to `n` significant mantissa bits (`0..=23`).
pub fn quantize_float(_v: f32, _n: u32) -> f32 {
    todo!("quantize_float")
}

/// Computes a shared exponent suitable for 24-bit integer position quantization.
pub fn compute_position_exponent(
    _minv: [f32; 3],
    _maxv: [f32; 3],
    _min_exp: i32,
    _max_bits: u32,
) -> i32 {
    todo!("compute_position_exponent")
}

/// Quantizes a normalized float in `[0, 1]` to an `n`-bit unsigned integer.
#[inline]
pub fn quantize_unorm(_v: f32, _n: u32) -> i32 {
    todo!("quantize_unorm")
}

/// Quantizes a normalized float in `[-1, 1]` to an `n`-bit signed integer.
#[inline]
pub fn quantize_snorm(_v: f32, _n: u32) -> i32 {
    todo!("quantize_snorm")
}
