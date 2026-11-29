//! Quantization primitives (`quantize_half`, `dequantize_half`, `quantize_float`, `quantize_unorm/snorm`, `compute_position_exponent`).

#[inline]
fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7fff_ffff)
}

#[inline]
fn ldexpf_pow2(exp: i32) -> f32 {
    if exp > 127 {
        f32::INFINITY
    } else if exp >= -126 {
        f32::from_bits(((exp + 127) as u32) << 23)
    } else if exp >= -149 {
        f32::from_bits(1u32 << (exp + 149))
    } else {
        0.0
    }
}

#[inline]
fn frexpf_nonneg(x: f32) -> (f32, i32) {
    let bits = x.to_bits() & 0x7fff_ffff;
    if bits == 0 || bits >= 0x7f80_0000 {
        return (x, 0);
    }
    if bits < 0x0080_0000 {
        // Subnormal: scale by 2^24 to normalize.
        let norm = x * 16_777_216.0;
        let nb = norm.to_bits() & 0x7fff_ffff;
        let exp = ((nb >> 23) as i32) - 126 - 24;
        let frac = f32::from_bits(0x3f00_0000 | (nb & 0x007f_ffff));
        return (frac, exp);
    }
    let exp = ((bits >> 23) as i32) - 126;
    let frac = f32::from_bits(0x3f00_0000 | (bits & 0x007f_ffff));
    (frac, exp)
}

#[inline]
fn floor_f32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.floor()
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::floorf(x)
    }
    #[cfg(all(not(feature = "std"), not(feature = "libm")))]
    {
        let bits = x.to_bits();
        let exp = ((bits >> 23) & 0xff) as i32 - 127;
        if exp >= 23 {
            return x;
        }
        let neg = (bits >> 31) != 0;
        if exp < 0 {
            if (bits & 0x7fff_ffff) == 0 {
                return x;
            }
            return if neg { -1.0 } else { 0.0 };
        }
        let frac_mask = (1u32 << (23 - exp)) - 1;
        if (bits & frac_mask) == 0 {
            return x;
        }
        let trunc = f32::from_bits(bits & !frac_mask);
        if neg {
            trunc - 1.0
        } else {
            trunc
        }
    }
}

#[inline]
fn ceil_f32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.ceil()
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::ceilf(x)
    }
    #[cfg(all(not(feature = "std"), not(feature = "libm")))]
    {
        -floor_f32(-x)
    }
}

/// Quantizes a float into IEEE-754 fp16 (`u16`).
pub fn quantize_half(v: f32) -> u16 {
    let ui = v.to_bits();

    let s = ((ui >> 16) & 0x8000) as i32;
    let em = (ui & 0x7fff_ffff) as i32;

    // bias exponent and round to nearest; 112 is relative exponent bias (127-15)
    let mut h = (em.wrapping_sub(112 << 23).wrapping_add(1 << 12)) >> 13;

    // underflow: flush to zero; 113 encodes exponent -14
    if em < (113 << 23) {
        h = 0;
    }

    // overflow: infinity; 143 encodes exponent 16
    if em >= (143 << 23) {
        h = 0x7c00;
    }

    // NaN; note that we convert all types of NaN to qNaN
    if em > (255 << 23) {
        h = 0x7e00;
    }

    (s | h) as u16
}

/// Reverses fp16 quantization back to `f32`.
pub fn dequantize_half(h: u16) -> f32 {
    let s = u32::from(h & 0x8000) << 16;
    let em = i32::from(h & 0x7fff);

    // bias exponent and pad mantissa with 0; 112 is relative exponent bias (127-15)
    let mut r = em.wrapping_add(112 << 10) << 13;

    // denormal: flush to zero
    if em < (1 << 10) {
        r = 0;
    }

    // infinity/NaN; preserve NaN payload
    if em >= (31 << 10) {
        r = r.wrapping_add(112 << 23);
    }

    f32::from_bits(s | (r as u32))
}

/// Quantizes a float to `n` significant mantissa bits (`0..=23`).
pub fn quantize_float(v: f32, n: u32) -> f32 {
    assert!(n <= 23);

    let mut ui = v.to_bits();

    let mask = (1u32 << (23 - n)) - 1;
    let round = (1u32 << (23 - n)) >> 1;

    let e = ui & 0x7f80_0000;
    let rui = ui.wrapping_add(round) & !mask;

    // round all numbers except inf/nan; this is important to make sure nan doesn't overflow into -0
    if e != 0x7f80_0000 {
        ui = rui;
    }

    // flush denormals (and -0.0) to zero
    if e == 0 {
        ui = 0;
    }

    f32::from_bits(ui)
}

/// Computes a shared exponent suitable for 24-bit integer position quantization.
pub fn compute_position_exponent(
    minv: [f32; 3],
    maxv: [f32; 3],
    min_exp: i32,
    max_bits: u32,
) -> i32 {
    assert!(min_exp >= -126);
    assert!((2..=24).contains(&max_bits));

    let mut exp = min_exp;

    // compute max absolute component to ensure that individual endpoints fit on a 24-bit signed grid
    let mut maxc = 0.0f32;
    for k in 0..3 {
        let a = abs_f32(minv[k]);
        let b = abs_f32(maxv[k]);
        if maxc < a {
            maxc = a;
        }
        if maxc < b {
            maxc = b;
        }
    }

    let (maxc_fr, maxc_exp) = frexpf_nonneg(maxc);

    // reserve 1 sign bit for 24-bit signed grid + 1 corner-case step if mantissa is near 1.0
    let maxc_off = 23 - i32::from(maxc_fr >= 1.0 - f32::EPSILON / 2.0);
    if exp < maxc_exp - maxc_off {
        exp = maxc_exp - maxc_off;
    }

    // compute effective range with conservative rounding
    let scale = ldexpf_pow2(-exp);
    let mut range = 0.0f32;

    for k in 0..3 {
        let a = floor_f32(minv[k] * scale);
        let v = ceil_f32(maxv[k] * scale);
        if range < v - a {
            range = v - a;
        }
    }

    let (range_fr, range_exp) = frexpf_nonneg(range);
    let max_bits_i32 = max_bits as i32;

    if range_exp > max_bits_i32 {
        exp += range_exp - max_bits_i32;

        // correct range if at the rounding boundary that would overflow max_bits
        if range_fr >= 1.0 - 1.0 / (((1u32 << max_bits) - 1) as f32) {
            exp += 1;
        }
    }

    exp
}

/// Quantizes a normalized float in `[0, 1]` to an `n`-bit unsigned integer.
#[inline]
pub fn quantize_unorm(v: f32, n: u32) -> i32 {
    let scale = ((1u32 << n) - 1) as f32;
    // Use C++ ternary comparisons so NaN maps to 0.0 rather than propagating NaN.
    let v = if v >= 0.0 { v } else { 0.0 };
    let v = if v <= 1.0 { v } else { 1.0 };
    (v * scale + 0.5) as i32
}

/// Quantizes a normalized float in `[-1, 1]` to an `n`-bit signed integer.
#[inline]
pub fn quantize_snorm(v: f32, n: u32) -> i32 {
    let scale = ((1u32 << (n - 1)) - 1) as f32;
    // Compute round before clamping and use C++ ternary comparisons so NaN maps to -scale.
    let round = if v >= 0.0 { 0.5 } else { -0.5 };
    let v = if v >= -1.0 { v } else { -1.0 };
    let v = if v <= 1.0 { v } else { 1.0 };
    (v * scale + round) as i32
}
