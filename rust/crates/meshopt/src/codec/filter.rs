//! Vertex buffer filter encoders and decoders (Oct, Quat, Exp, Color).
//!
//! Decoders operate in pure `#![no_std]` without heap allocation.

use crate::quant::{quantize_snorm, quantize_unorm};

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

#[inline]
fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7fff_ffff)
}

#[inline]
fn sqrt_f32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::sqrtf(x)
    }
    #[cfg(all(not(feature = "std"), not(feature = "libm")))]
    {
        if x.is_nan() || x < 0.0 {
            return f32::NAN;
        }
        if x == 0.0 || x == f32::INFINITY {
            return x;
        }
        let xd = x as f64;
        let mut y = f64::from_bits((xd.to_bits() >> 1) + 0x1ff8_0000_0000_0000);
        for _ in 0..5 {
            y = 0.5 * (y + xd / y);
        }
        y as f32
    }
}

#[inline]
fn round_to_i32(v: f32) -> i32 {
    (v + if v >= 0.0 { 0.5 } else { -0.5 }) as i32
}

#[inline]
fn check_buffer_len(buffer_len: usize, count: usize, stride: usize) -> Result<usize, CodecError> {
    let needed = count
        .checked_mul(stride)
        .ok_or(CodecError::InvalidArguments)?;
    if buffer_len < needed {
        return Err(CodecError::InvalidArguments);
    }
    Ok(needed)
}

#[inline]
fn read_i16_le(bytes: &[u8]) -> i16 {
    i16::from_le_bytes([bytes[0], bytes[1]])
}

#[inline]
fn write_i16_le(bytes: &mut [u8], v: i16) {
    let b = v.to_le_bytes();
    bytes[0] = b[0];
    bytes[1] = b[1];
}

#[inline]
fn read_u16_le(bytes: &[u8]) -> u16 {
    u16::from_le_bytes([bytes[0], bytes[1]])
}

#[inline]
fn write_u16_le(bytes: &mut [u8], v: u16) {
    let b = v.to_le_bytes();
    bytes[0] = b[0];
    bytes[1] = b[1];
}

#[inline]
fn decode_oct_components(x_in: f32, y_in: f32, z_in: f32, max: f32) -> (i32, i32, i32) {
    let z = z_in - abs_f32(x_in) - abs_f32(y_in);
    let t = if z >= 0.0 { 0.0 } else { z };

    let x = x_in + if x_in >= 0.0 { t } else { -t };
    let y = y_in + if y_in >= 0.0 { t } else { -t };

    let l = sqrt_f32(x * x + y * y + z * z);
    let s = if l == 0.0 { 0.0 } else { max / l };

    (
        round_to_i32(x * s),
        round_to_i32(y * s),
        round_to_i32(z * s),
    )
}

/// Decodes octahedral-encoded unit vectors in-place (`stride` 4 or 8).
pub fn decode_filter_oct(buffer: &mut [u8], count: usize, stride: usize) -> Result<(), CodecError> {
    if stride != 4 && stride != 8 {
        return Err(CodecError::InvalidArguments);
    }
    check_buffer_len(buffer.len(), count, stride)?;

    if stride == 4 {
        for i in 0..count {
            let elem = &mut buffer[i * 4..i * 4 + 4];
            let (xf, yf, zf) = decode_oct_components(
                (elem[0] as i8) as f32,
                (elem[1] as i8) as f32,
                (elem[2] as i8) as f32,
                127.0,
            );
            elem[0] = (xf as i8) as u8;
            elem[1] = (yf as i8) as u8;
            elem[2] = (zf as i8) as u8;
        }
    } else {
        for i in 0..count {
            let elem = &mut buffer[i * 8..i * 8 + 8];
            let (xf, yf, zf) = decode_oct_components(
                read_i16_le(&elem[0..2]) as f32,
                read_i16_le(&elem[2..4]) as f32,
                read_i16_le(&elem[4..6]) as f32,
                32767.0,
            );
            write_i16_le(&mut elem[0..2], xf as i16);
            write_i16_le(&mut elem[2..4], yf as i16);
            write_i16_le(&mut elem[4..6], zf as i16);
        }
    }

    Ok(())
}

/// Decodes 3-component quaternion encoding in-place (`stride` 8).
pub fn decode_filter_quat(
    buffer: &mut [u8],
    count: usize,
    stride: usize,
) -> Result<(), CodecError> {
    if stride != 8 {
        return Err(CodecError::InvalidArguments);
    }
    check_buffer_len(buffer.len(), count, stride)?;

    let scale = 32767.0 / sqrt_f32(2.0);

    for i in 0..count {
        let elem = &mut buffer[i * 8..i * 8 + 8];
        let q0 = read_i16_le(&elem[0..2]);
        let q1 = read_i16_le(&elem[2..4]);
        let q2 = read_i16_le(&elem[4..6]);
        let q3 = read_i16_le(&elem[6..8]);

        let sf = (q3 as i32) | 3;
        let s = sf as f32;

        let x = q0 as f32;
        let y = q1 as f32;
        let z = q2 as f32;

        let ws = s * s;
        let ww = ws * 2.0 - x * x - y * y - z * z;
        let w = sqrt_f32(if ww >= 0.0 { ww } else { 0.0 });

        let ss = scale / s;

        let xf = round_to_i32(x * ss) as i16;
        let yf = round_to_i32(y * ss) as i16;
        let zf = round_to_i32(z * ss) as i16;
        let wf = (w * ss + 0.5) as i16;

        let qc = (q3 & 3) as usize;
        let mut out = [0i16; 4];
        out[(qc + 1) & 3] = xf;
        out[(qc + 2) & 3] = yf;
        out[(qc + 3) & 3] = zf;
        out[qc] = wf;

        for (j, &val) in out.iter().enumerate() {
            write_i16_le(&mut elem[j * 2..j * 2 + 2], val);
        }
    }

    Ok(())
}

/// Decodes exponential floating-point encoding in-place (`stride % 4 == 0`).
pub fn decode_filter_exp(buffer: &mut [u8], count: usize, stride: usize) -> Result<(), CodecError> {
    if stride == 0 || !stride.is_multiple_of(4) {
        return Err(CodecError::InvalidArguments);
    }
    let needed = check_buffer_len(buffer.len(), count, stride)?;

    let elem_count = needed / 4;
    for i in 0..elem_count {
        let chunk = &mut buffer[i * 4..i * 4 + 4];
        let v = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let m = ((v << 8) as i32) >> 8;
        let e = (v as i32) >> 24;

        let exp_bits = ((e.wrapping_add(127)) as u32) << 23;
        let f = f32::from_bits(exp_bits) * (m as f32);
        chunk.copy_from_slice(&f.to_bits().to_le_bytes());
    }

    Ok(())
}

#[inline]
fn decode_color_sample(y: i32, co: i32, cg: i32, a: i32, max: f32) -> (i32, i32, i32, i32) {
    let mut as_val = a;
    as_val |= as_val >> 1;
    as_val |= as_val >> 2;
    as_val |= as_val >> 4;
    as_val |= as_val >> 8;

    if as_val == 0 {
        return (0, 0, 0, 0);
    }

    let r = y + co - cg;
    let g = y + cg;
    let b = y - co - cg;
    let a_exp = ((a << 1) & as_val) | (a & 1);

    let ss = max / (as_val as f32);

    (
        round_to_i32((r as f32) * ss),
        round_to_i32((g as f32) * ss),
        round_to_i32((b as f32) * ss),
        round_to_i32((a_exp as f32) * ss),
    )
}

/// Decodes YCoCg (+A) color encoding in-place (`stride` 4 or 8).
pub fn decode_filter_color(
    buffer: &mut [u8],
    count: usize,
    stride: usize,
) -> Result<(), CodecError> {
    if stride != 4 && stride != 8 {
        return Err(CodecError::InvalidArguments);
    }
    check_buffer_len(buffer.len(), count, stride)?;

    if stride == 4 {
        for i in 0..count {
            let elem = &mut buffer[i * 4..i * 4 + 4];
            let (rf, gf, bf, af) = decode_color_sample(
                i32::from(elem[0]),
                i32::from(elem[1] as i8),
                i32::from(elem[2] as i8),
                i32::from(elem[3]),
                255.0,
            );
            elem[0] = rf as u8;
            elem[1] = gf as u8;
            elem[2] = bf as u8;
            elem[3] = af as u8;
        }
    } else {
        for i in 0..count {
            let elem = &mut buffer[i * 8..i * 8 + 8];
            let (rf, gf, bf, af) = decode_color_sample(
                i32::from(read_u16_le(&elem[0..2])),
                i32::from(read_i16_le(&elem[2..4])),
                i32::from(read_i16_le(&elem[4..6])),
                i32::from(read_u16_le(&elem[6..8])),
                65535.0,
            );
            write_u16_le(&mut elem[0..2], rf as u16);
            write_u16_le(&mut elem[2..4], gf as u16);
            write_u16_le(&mut elem[4..6], bf as u16);
            write_u16_le(&mut elem[6..8], af as u16);
        }
    }

    Ok(())
}

/// Encodes unit vectors with `bits`-bit (`2..=16`) octahedral encoding.
pub fn encode_filter_oct(
    destination: &mut [u8],
    count: usize,
    stride: usize,
    bits: u32,
    data: &[f32],
) -> Result<(), CodecError> {
    if (stride != 4 && stride != 8) || !(2..=16).contains(&bits) || (stride == 4 && bits > 8) {
        return Err(CodecError::InvalidArguments);
    }
    check_buffer_len(destination.len(), count, stride)?;
    check_buffer_len(data.len(), count, 4)?;
    let bytebits = (stride * 2) as u32;

    for i in 0..count {
        let n = &data[i * 4..i * 4 + 4];
        let (mut nx, mut ny, nz, nw) = (n[0], n[1], n[2], n[3]);
        let nl = abs_f32(nx) + abs_f32(ny) + abs_f32(nz);
        let ns = if nl == 0.0 { 0.0 } else { 1.0 / nl };

        nx *= ns;
        ny *= ns;

        let u = if nz >= 0.0 {
            nx
        } else {
            (1.0 - abs_f32(ny)) * if nx >= 0.0 { 1.0 } else { -1.0 }
        };
        let v = if nz >= 0.0 {
            ny
        } else {
            (1.0 - abs_f32(nx)) * if ny >= 0.0 { 1.0 } else { -1.0 }
        };

        let fu = quantize_snorm(u, bits);
        let fv = quantize_snorm(v, bits);
        let fo = quantize_snorm(1.0, bits);
        let fw = quantize_snorm(nw, bytebits);

        let dst = &mut destination[i * stride..(i + 1) * stride];
        if stride == 4 {
            dst[0] = (fu as i8) as u8;
            dst[1] = (fv as i8) as u8;
            dst[2] = (fo as i8) as u8;
            dst[3] = (fw as i8) as u8;
        } else {
            write_i16_le(&mut dst[0..2], fu as i16);
            write_i16_le(&mut dst[2..4], fv as i16);
            write_i16_le(&mut dst[4..6], fo as i16);
            write_i16_le(&mut dst[6..8], fw as i16);
        }
    }

    Ok(())
}

/// Encodes unit quaternions with `bits`-bit (`4..=16`) component encoding.
pub fn encode_filter_quat(
    destination: &mut [u8],
    count: usize,
    stride: usize,
    bits: u32,
    data: &[f32],
) -> Result<(), CodecError> {
    if stride != 8 || !(4..=16).contains(&bits) {
        return Err(CodecError::InvalidArguments);
    }
    check_buffer_len(destination.len(), count, stride)?;
    check_buffer_len(data.len(), count, 4)?;
    let scaler = sqrt_f32(2.0);

    for i in 0..count {
        let q = &data[i * 4..i * 4 + 4];
        let dst = &mut destination[i * 8..i * 8 + 8];
        let mut qc = 0usize;
        if abs_f32(q[1]) > abs_f32(q[qc]) {
            qc = 1;
        }
        if abs_f32(q[2]) > abs_f32(q[qc]) {
            qc = 2;
        }
        if abs_f32(q[3]) > abs_f32(q[qc]) {
            qc = 3;
        }

        let sign = if q[qc] < 0.0 { -1.0 } else { 1.0 };

        let d0 = quantize_snorm(q[(qc + 1) & 3] * scaler * sign, bits) as i16;
        let d1 = quantize_snorm(q[(qc + 2) & 3] * scaler * sign, bits) as i16;
        let d2 = quantize_snorm(q[(qc + 3) & 3] * scaler * sign, bits) as i16;
        let d3 = ((quantize_snorm(1.0, bits) & !3) | (qc as i32)) as i16;

        write_i16_le(&mut dst[0..2], d0);
        write_i16_le(&mut dst[2..4], d1);
        write_i16_le(&mut dst[4..6], d2);
        write_i16_le(&mut dst[6..8], d3);
    }

    Ok(())
}

#[inline]
fn optlog2(v: f32) -> i32 {
    (((v.to_bits() >> 23) & 0xff) as i32) - 127 + 1
}

#[inline]
fn optexp2(e: i32) -> f32 {
    f32::from_bits(((e.wrapping_add(127)) as u32) << 23)
}

#[inline]
fn encode_exp_component(v: f32, exp_in: i32, bits: u32) -> u32 {
    let exp = exp_in - (bits as i32 - 1);
    const MMASK: i32 = (1 << 24) - 1;
    const MMAX: i32 = MMASK >> 1;

    let m = (v * optexp2(-exp) + if v >= 0.0 { 0.5 } else { -0.5 }) as i32;
    let m = m.min(MMAX);

    ((m & MMASK) as u32) | ((exp as u32) << 24)
}

fn encode_filter_exp_core(
    destination: &mut [u8],
    count: usize,
    stride: usize,
    bits: u32,
    src_data: Option<&[f32]>,
    mode: EncodeExpMode,
) -> Result<(), CodecError> {
    if stride == 0 || stride > 256 || !stride.is_multiple_of(4) || !(1..=24).contains(&bits) {
        return Err(CodecError::InvalidArguments);
    }
    check_buffer_len(destination.len(), count, stride)?;
    let stride_float = stride / 4;
    if let Some(data) = src_data {
        check_buffer_len(data.len(), count, stride_float)?;
    }

    const MIN_EXP: i32 = -100;
    let mut component_exp = [if mode == EncodeExpMode::Separate {
        0
    } else {
        MIN_EXP
    }; 64];

    let read_val = |i: usize, j: usize, dst: &[u8]| -> f32 {
        match src_data {
            Some(data) => data[i * stride_float + j],
            None => {
                let off = (i * stride_float + j) * 4;
                f32::from_le_bytes([dst[off], dst[off + 1], dst[off + 2], dst[off + 3]])
            }
        }
    };

    if mode == EncodeExpMode::SharedComponent {
        for i in 0..count {
            for (j, ce) in component_exp[..stride_float].iter_mut().enumerate() {
                let e = optlog2(read_val(i, j, destination));
                if *ce < e {
                    *ce = e;
                }
            }
        }
    }

    let mut row_vals = [0.0f32; 64];

    for i in 0..count {
        for (j, rv) in row_vals[..stride_float].iter_mut().enumerate() {
            *rv = read_val(i, j, destination);
        }

        let mut vector_exp = MIN_EXP;

        match mode {
            EncodeExpMode::SharedVector => {
                for &v in &row_vals[..stride_float] {
                    let e = optlog2(v);
                    if vector_exp < e {
                        vector_exp = e;
                    }
                }
            }
            EncodeExpMode::Separate => {
                for (&v, ce) in row_vals[..stride_float]
                    .iter()
                    .zip(component_exp[..stride_float].iter_mut())
                {
                    let e = optlog2(v);
                    if v != 0.0 {
                        *ce = MIN_EXP.max(e);
                    }
                }
            }
            EncodeExpMode::Clamped => {
                for (&v, ce) in row_vals[..stride_float]
                    .iter()
                    .zip(component_exp[..stride_float].iter_mut())
                {
                    let e = optlog2(v);
                    *ce = 0.max(e);
                }
            }
            EncodeExpMode::SharedComponent => {}
        }

        let dst_row = &mut destination[i * stride..(i + 1) * stride];
        for j in 0..stride_float {
            let exp = if mode == EncodeExpMode::SharedVector {
                vector_exp
            } else {
                component_exp[j]
            };
            let encoded = encode_exp_component(row_vals[j], exp, bits);
            dst_row[j * 4..j * 4 + 4].copy_from_slice(&encoded.to_le_bytes());
        }
    }

    Ok(())
}

/// Encodes finite floating-point data with 8-bit exponent and `bits`-bit (`1..=24`) mantissa.
pub fn encode_filter_exp(
    destination: &mut [u8],
    count: usize,
    stride: usize,
    bits: u32,
    data: &[f32],
    mode: EncodeExpMode,
) -> Result<(), CodecError> {
    encode_filter_exp_core(destination, count, stride, bits, Some(data), mode)
}

/// Encodes finite floating-point data in-place with 8-bit exponent and `bits`-bit (`1..=24`) mantissa.
pub fn encode_filter_exp_in_place(
    buffer: &mut [u8],
    count: usize,
    stride: usize,
    bits: u32,
    mode: EncodeExpMode,
) -> Result<(), CodecError> {
    encode_filter_exp_core(buffer, count, stride, bits, None, mode)
}

/// Encodes RGBA colors in YCoCg (+A) space with `bits`-bit (`2..=16`) component encoding.
pub fn encode_filter_color(
    destination: &mut [u8],
    count: usize,
    stride: usize,
    bits: u32,
    data: &[f32],
) -> Result<(), CodecError> {
    if (stride != 4 && stride != 8) || !(2..=16).contains(&bits) || (stride == 4 && bits > 8) {
        return Err(CodecError::InvalidArguments);
    }
    check_buffer_len(destination.len(), count, stride)?;
    check_buffer_len(data.len(), count, 4)?;
    for i in 0..count {
        let c = &data[i * 4..i * 4 + 4];
        let dst = &mut destination[i * stride..(i + 1) * stride];
        let fr = quantize_unorm(c[0], bits);
        let fg = quantize_unorm(c[1], bits);
        let fb = quantize_unorm(c[2], bits);

        let fco = (fr - fb) / 2;
        let tmp = fb + fco;
        let fcg = (fg - tmp) / 2;
        let fy = tmp + fcg;

        debug_assert!((((fy + fco - fcg) | (fy + fcg) | (fy - fco - fcg)) as u32) < (1u32 << bits));

        let fa = (quantize_unorm(c[3], bits) >> 1) | (1 << (bits - 1));

        if stride == 4 {
            dst[0] = fy as u8;
            dst[1] = fco as u8;
            dst[2] = fcg as u8;
            dst[3] = fa as u8;
        } else {
            write_u16_le(&mut dst[0..2], fy as u16);
            write_u16_le(&mut dst[2..4], fco as u16);
            write_u16_le(&mut dst[4..6], fcg as u16);
            write_u16_le(&mut dst[6..8], fa as u16);
        }
    }

    Ok(())
}
