//! Opacity micromap (OMM) measurement, rasterization, and compaction.

#[cfg(feature = "alloc")]
use alloc::vec;

#[cfg(feature = "alloc")]
use crate::hash::murmur2_bytes;
#[cfg(feature = "alloc")]
use crate::index::Index;
use crate::Error;

#[inline]
fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7fff_ffff)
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
        if x.is_nan() || abs_f32(x) >= 8_388_608.0 {
            return x;
        }
        let i = x as i32;
        let fi = i as f32;
        if x < fi {
            fi - 1.0
        } else {
            fi
        }
    }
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
        if x <= 0.0 {
            return if x < 0.0 { f32::NAN } else { 0.0 };
        }
        if !x.is_finite() {
            return x;
        }
        let mut y = f32::from_bits((x.to_bits() >> 1) + (0x3f80_0000 >> 1));
        for _ in 0..5 {
            y = 0.5 * (y + x / y);
        }
        y
    }
}

#[cfg(feature = "alloc")]
#[inline]
fn log2_f32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.log2()
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::log2f(x)
    }
    #[cfg(all(not(feature = "std"), not(feature = "libm")))]
    {
        if x <= 0.0 {
            return f32::NEG_INFINITY;
        }
        let bits = x.to_bits();
        let exp = ((bits >> 23) & 0xff) as i32 - 127;
        let m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
        // Polynomial approximation on [1, 2)
        let y = (m - 1.0) / (m + 1.0);
        let y2 = y * y;
        let ln_m = 2.0 * y * (1.0 + y2 * (1.0 / 3.0 + y2 * (1.0 / 5.0 + y2 / 7.0)));
        exp as f32 + ln_m * core::f32::consts::LOG2_E
    }
}

/// 1-bit 2-state or 2-bit 4-state per micro-triangle, rounded up to whole bytes.
#[inline]
fn get_level_size(level: i32, states: i32) -> usize {
    ((1usize << (level * 2)) * (states as usize >> 1) + 7) >> 3
}

/// Returns the byte size of a single opacity micromap entry for `(level, states)`.
/// Works in pure `#![no_std]` without `alloc`.
pub fn opacity_map_entry_size(level: i32, states: i32) -> Result<usize, Error> {
    if !(0..=12).contains(&level) {
        return Err(Error::InvalidInput("level must be in 0..=12"));
    }
    if states != 2 && states != 4 {
        return Err(Error::InvalidInput("states must be 2 or 4"));
    }
    Ok(get_level_size(level, states))
}

struct Texture<'a> {
    data: &'a [u8],
    stride: usize,
    pitch: usize,
    width: u32,
    height: u32,
    widthf: f32,
    heightf: f32,
}

fn sample_texture(texture: &Texture<'_>, mut u: f32, mut v: f32) -> f32 {
    // Wrap texture coordinates; floor is expensive so only call it outside [0, 1] (+eps).
    if abs_f32(u - 0.5) > 0.5 {
        u -= floor_f32(u);
    }
    if abs_f32(v - 0.5) > 0.5 {
        v -= floor_f32(v);
    }

    // Convert from [0, 1] to 16.8 fixed point coordinates with texel centers on integer grid.
    let mut uf = (u * texture.widthf - 127.5) as i32;
    let mut vf = (v * texture.heightf - 127.5) as i32;

    if uf < 0 {
        uf = 0;
    }
    if vf < 0 {
        vf = 0;
    }

    let x = uf >> 8;
    let y = vf >> 8;
    let rx = uf & 255;
    let ry = vf & 255;

    if (x as u32) >= texture.width || (y as u32) >= texture.height {
        return 0.0;
    }

    let offset = (y as usize) * texture.pitch + (x as usize) * texture.stride;
    let offsetx = if x + 1 < texture.width as i32 {
        texture.stride
    } else {
        0
    };
    let offsety = if y + 1 < texture.height as i32 {
        texture.pitch
    } else {
        0
    };

    let a00 = i32::from(texture.data[offset]);
    let a10 = i32::from(texture.data[offset + offsetx]);
    let a01 = i32::from(texture.data[offset + offsety]);
    let a11 = i32::from(texture.data[offset + offsetx + offsety]);

    let ax0 = a00 * 256 + (a10 - a00) * rx;
    let ax1 = a01 * 256 + (a11 - a01) * rx;
    let axy = ax0 * 256 + (ax1 - ax0) * ry;

    (axy as f32) * (1.0 / (255.0 * 65536.0))
}

fn rasterize_edge(u0: f32, v0: f32, u1: f32, v1: f32, edgeres: i32, texture: &Texture<'_>) -> i32 {
    let edgestep = 1.0 / (edgeres + 1) as f32;
    let ud = (u1 - u0) * edgestep;
    let vd = (v1 - v0) * edgestep;
    let mut u = u0;
    let mut v = v0;

    let mut mask = 0i32;
    let mut count = 0i32;

    for i in 0..edgeres {
        u += ud;
        v += vd;

        let a = sample_texture(texture, u, v);
        let pass = i32::from(a >= 0.5);
        mask |= pass << i;
        count += pass;
    }

    mask | (count << 16)
}

#[allow(clippy::too_many_arguments)]
fn rasterize_opacity0<const STATES: i32>(
    result: &mut [u8],
    index: usize,
    a0: f32,
    a1: f32,
    a2: f32,
    ac: f32,
    e0: i32,
    e1: i32,
    e2: i32,
    edgeres: i32,
) {
    let mut coverage = (a0 + a1 + a2) * 0.12 + ac * 0.64;

    if edgeres > 0 {
        let edgescale = 1.0 / edgeres as f32;
        coverage = ac * 0.22
            + ((e0 >> 16) + (e1 >> 16) + (e2 >> 16)) as f32 * edgescale * 0.23
            + (a0 + a1 + a2) * 0.03;
    }

    if STATES == 2 {
        result[index / 8] |= u8::from(coverage >= 0.5) << (index % 8);
        return;
    }

    let transp = (a0 < 0.5) && (a1 < 0.5) && (a2 < 0.5) && (ac < 0.5);
    let opaque = (a0 > 0.5) && (a1 > 0.5) && (a2 > 0.5) && (ac > 0.5);

    let unknown = 2 + i32::from(coverage >= 0.5);
    let mut state = if transp || opaque {
        i32::from(opaque)
    } else {
        unknown
    };

    if edgeres > 0 && (transp || opaque) {
        let exp = if opaque { (1 << edgeres) - 1 } else { 0 };
        let eok = ((e0 & 0xffff) == exp) && ((e1 & 0xffff) == exp) && ((e2 & 0xffff) == exp);
        if !eok {
            state = unknown;
        }
    }

    result[index / 4] |= (state as u8) << ((index % 4) * 2);
}

fn rasterize_opacity1<const STATES: i32>(
    result: &mut [u8],
    index: usize,
    edgeres: i32,
    c0: [f32; 3],
    c1: [f32; 3],
    c2: [f32; 3],
    texture: &Texture<'_>,
) {
    let c01 = [
        (c0[0] + c1[0]) * 0.5,
        (c0[1] + c1[1]) * 0.5,
        sample_texture(texture, (c0[0] + c1[0]) * 0.5, (c0[1] + c1[1]) * 0.5),
    ];
    let c12 = [
        (c1[0] + c2[0]) * 0.5,
        (c1[1] + c2[1]) * 0.5,
        sample_texture(texture, (c1[0] + c2[0]) * 0.5, (c1[1] + c2[1]) * 0.5),
    ];
    let c20 = [
        (c2[0] + c0[0]) * 0.5,
        (c2[1] + c0[1]) * 0.5,
        sample_texture(texture, (c2[0] + c0[0]) * 0.5, (c2[1] + c0[1]) * 0.5),
    ];

    const EDGES: [[usize; 2]; 9] = [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 5],
        [5, 0],
        [5, 1],
        [1, 3],
        [3, 5],
    ];
    const TRIANGLES: [[usize; 6]; 4] = [
        [0, 1, 5, 0, 6, 5],
        [5, 3, 1, 8, 7, 6],
        [1, 2, 3, 1, 2, 7],
        [3, 5, 4, 8, 4, 3],
    ];

    let points = [c0, c01, c1, c12, c2, c20];
    let mut em = [0i32; 9];

    if edgeres > 0 {
        for (i, &[e0, e1]) in EDGES.iter().enumerate() {
            em[i] = rasterize_edge(
                points[e0][0],
                points[e0][1],
                points[e1][0],
                points[e1][1],
                edgeres,
                texture,
            );
        }
    }

    for (i, tri) in TRIANGLES.iter().enumerate() {
        let p0 = points[tri[0]];
        let p1 = points[tri[1]];
        let p2 = points[tri[2]];

        let uc = (p0[0] + p1[0] + p2[0]) * (1.0 / 3.0);
        let vc = (p0[1] + p1[1] + p2[1]) * (1.0 / 3.0);
        let ac = sample_texture(texture, uc, vc);

        rasterize_opacity0::<STATES>(
            result,
            index * 4 + i,
            p0[2],
            p1[2],
            p2[2],
            ac,
            em[tri[3]],
            em[tri[4]],
            em[tri[5]],
            edgeres,
        );
    }
}

fn rasterize_opacity_rec<const STATES: i32>(
    result: &mut [u8],
    index: usize,
    level: i32,
    edgeres: i32,
    c0: [f32; 3],
    c1: [f32; 3],
    c2: [f32; 3],
    texture: &Texture<'_>,
) {
    if level == 0 {
        let uc = (c0[0] + c1[0] + c2[0]) * (1.0 / 3.0);
        let vc = (c0[1] + c1[1] + c2[1]) * (1.0 / 3.0);
        let ac = sample_texture(texture, uc, vc);

        let (e0, e1, e2) = if edgeres > 0 {
            (
                rasterize_edge(c0[0], c0[1], c1[0], c1[1], edgeres, texture),
                rasterize_edge(c1[0], c1[1], c2[0], c2[1], edgeres, texture),
                rasterize_edge(c2[0], c2[1], c0[0], c0[1], edgeres, texture),
            )
        } else {
            (0, 0, 0)
        };

        rasterize_opacity0::<STATES>(result, index, c0[2], c1[2], c2[2], ac, e0, e1, e2, edgeres);
        return;
    }

    if level == 1 && edgeres > 0 {
        rasterize_opacity1::<STATES>(result, index, edgeres, c0, c1, c2, texture);
        return;
    }

    let c01 = [
        (c0[0] + c1[0]) * 0.5,
        (c0[1] + c1[1]) * 0.5,
        sample_texture(texture, (c0[0] + c1[0]) * 0.5, (c0[1] + c1[1]) * 0.5),
    ];
    let c12 = [
        (c1[0] + c2[0]) * 0.5,
        (c1[1] + c2[1]) * 0.5,
        sample_texture(texture, (c1[0] + c2[0]) * 0.5, (c1[1] + c2[1]) * 0.5),
    ];
    let c20 = [
        (c2[0] + c0[0]) * 0.5,
        (c2[1] + c0[1]) * 0.5,
        sample_texture(texture, (c2[0] + c0[0]) * 0.5, (c2[1] + c0[1]) * 0.5),
    ];

    rasterize_opacity_rec::<STATES>(result, index * 4, level - 1, edgeres, c0, c01, c20, texture);
    rasterize_opacity_rec::<STATES>(
        result,
        index * 4 + 1,
        level - 1,
        edgeres,
        c20,
        c12,
        c01,
        texture,
    );
    rasterize_opacity_rec::<STATES>(
        result,
        index * 4 + 2,
        level - 1,
        edgeres,
        c01,
        c1,
        c12,
        texture,
    );
    rasterize_opacity_rec::<STATES>(
        result,
        index * 4 + 3,
        level - 1,
        edgeres,
        c12,
        c20,
        c2,
        texture,
    );
}

/// Rasterizes opacity state for a single triangle entry in Vulkan bird order.
/// Works in pure `#![no_std]` without `alloc`.
pub fn opacity_map_rasterize(
    result: &mut [u8],
    level: i32,
    states: i32,
    uv0: [f32; 2],
    uv1: [f32; 2],
    uv2: [f32; 2],
    texture_data: &[u8],
    texture_stride: usize,
    texture_pitch: usize,
    texture_width: u32,
    texture_height: u32,
) -> Result<(), Error> {
    let entry_size = opacity_map_entry_size(level, states)?;
    if texture_width == 0 || texture_width > 16384 || texture_height == 0 || texture_height > 16384
    {
        return Err(Error::InvalidInput(
            "texture dimensions must be in 1..=16384",
        ));
    }
    if !(1..=4).contains(&texture_stride) {
        return Err(Error::InvalidInput("texture_stride must be in 1..=4"));
    }
    let min_pitch = texture_stride
        .checked_mul(texture_width as usize)
        .ok_or(Error::AllocationOverflow)?;
    if texture_pitch < min_pitch {
        return Err(Error::InvalidInput(
            "texture_pitch smaller than texture_stride * texture_width",
        ));
    }
    let required_tex = (texture_height as usize - 1)
        .checked_mul(texture_pitch)
        .and_then(|v| v.checked_add((texture_width as usize - 1) * texture_stride + 1))
        .ok_or(Error::AllocationOverflow)?;
    if texture_data.len() < required_tex {
        return Err(Error::InvalidInput("texture_data buffer too short"));
    }
    if result.len() < entry_size {
        return Err(Error::BufferTooSmall);
    }

    result[..entry_size].fill(0);

    let texture = Texture {
        data: texture_data,
        stride: texture_stride,
        pitch: texture_pitch,
        width: texture_width,
        height: texture_height,
        widthf: (texture_width as i32) as f32 * 256.0,
        heightf: (texture_height as i32) as f32 * 256.0,
    };

    let texture_area = ((texture_width as i32) as f32) * ((texture_height as i32) as f32);
    let uvarea =
        abs_f32((uv1[0] - uv0[0]) * (uv2[1] - uv0[1]) - (uv2[0] - uv0[0]) * (uv1[1] - uv0[1]))
            * 0.5
            * texture_area;
    let uvedge = sqrt_f32(uvarea) / (1u32 << level) as f32;

    let edgeres = ((uvedge * 0.75) as i32).clamp(0, 7);

    let c0 = [uv0[0], uv0[1], sample_texture(&texture, uv0[0], uv0[1])];
    let c1 = [uv1[0], uv1[1], sample_texture(&texture, uv1[0], uv1[1])];
    let c2 = [uv2[0], uv2[1], sample_texture(&texture, uv2[0], uv2[1])];

    if states == 2 {
        rasterize_opacity_rec::<2>(result, 0, level, edgeres, c0, c1, c2, &texture);
    } else {
        rasterize_opacity_rec::<4>(result, 0, level, edgeres, c0, c1, c2, &texture);
    }

    Ok(())
}

#[cfg(feature = "alloc")]
#[inline]
fn hash_buckets(count: usize) -> usize {
    let mut buckets = 1usize;
    while buckets < count + count / 4 {
        buckets *= 2;
    }
    buckets
}

#[cfg(feature = "alloc")]
#[inline]
fn quantize_subpixel(v: f32, size: u32) -> i32 {
    (v * ((size as i32 * 4) as f32) + if v >= 0.0 { 0.5 } else { -0.5 }) as i32
}

#[cfg(feature = "alloc")]
#[inline]
fn read_uv(vertex_uvs: &[u8], vertex_uvs_stride: usize, index: usize) -> [f32; 2] {
    let off = index * vertex_uvs_stride;
    let u = f32::from_ne_bytes(vertex_uvs[off..off + 4].try_into().unwrap());
    let v = f32::from_ne_bytes(vertex_uvs[off + 4..off + 8].try_into().unwrap());
    [u, v]
}

#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Default)]
struct TriangleOmm {
    uvs: [i32; 6],
    level: i32,
}

#[cfg(feature = "alloc")]
fn hash_triangle_omm(tri: &TriangleOmm) -> u32 {
    let mut bytes = [0u8; 24];
    for (i, &v) in tri.uvs.iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
    }
    murmur2_bytes(&bytes, tri.level as u32)
}

#[cfg(feature = "alloc")]
fn hash_lookup<FHash, FEq>(table: &mut [u32], key: u32, hash_fn: FHash, eq_fn: FEq) -> usize
where
    FHash: Fn(u32) -> u32,
    FEq: Fn(u32, u32) -> bool,
{
    let hashmod = table.len() - 1;
    let mut bucket = (hash_fn(key) as usize) & hashmod;

    for probe in 0..=hashmod {
        let item = table[bucket];
        if item == u32::MAX || eq_fn(item, key) {
            return bucket;
        }
        bucket = (bucket + probe + 1) & hashmod;
    }

    unreachable!("hash table is full")
}

/// Computes subdivision levels and deduplicated triangle sources for opacity micromaps.
#[cfg(feature = "alloc")]
#[allow(clippy::manual_is_multiple_of)]
pub fn opacity_map_measure<T: Index>(
    levels: &mut [u8],
    sources: &mut [u32],
    omm_indices: &mut [i32],
    indices: &[T],
    vertex_uvs: &[u8],
    vertex_count: usize,
    vertex_uvs_stride: usize,
    texture_width: u32,
    texture_height: u32,
    max_level: i32,
    target_edge: f32,
) -> Result<usize, Error> {
    if indices.len() % 3 != 0 {
        return Err(Error::InvalidInput("index count must be a multiple of 3"));
    }
    if !(8..=256).contains(&vertex_uvs_stride) || vertex_uvs_stride % 4 != 0 {
        return Err(Error::InvalidInput(
            "vertex_uvs_stride must be 8..=256 and multiple of 4",
        ));
    }
    if texture_width == 0 || texture_width > 16384 || texture_height == 0 || texture_height > 16384
    {
        return Err(Error::InvalidInput(
            "texture dimensions must be in 1..=16384",
        ));
    }
    if !(0..=12).contains(&max_level) {
        return Err(Error::InvalidInput("max_level must be in 0..=12"));
    }
    if target_edge < 0.0 || target_edge.is_nan() {
        return Err(Error::InvalidInput("target_edge must be >= 0"));
    }
    if vertex_count > 0 {
        let required = (vertex_count - 1)
            .checked_mul(vertex_uvs_stride)
            .and_then(|v| v.checked_add(8))
            .ok_or(Error::AllocationOverflow)?;
        if vertex_uvs.len() < required {
            return Err(Error::InvalidInput("vertex_uvs buffer too short"));
        }
    }

    let tri_count = indices.len() / 3;
    if levels.len() < tri_count || sources.len() < tri_count || omm_indices.len() < tri_count {
        return Err(Error::BufferTooSmall);
    }

    let texture_area = (texture_width as f32) * (texture_height as f32);
    let table_size = hash_buckets(tri_count);
    let mut table = vec![u32::MAX; table_size];
    let mut triangles = vec![TriangleOmm::default(); tri_count];
    let mut result = 0usize;

    for i in 0..tri_count {
        let a = indices[i * 3].to_u32() as usize;
        let b = indices[i * 3 + 1].to_u32() as usize;
        let c = indices[i * 3 + 2].to_u32() as usize;
        if a >= vertex_count || b >= vertex_count || c >= vertex_count {
            return Err(Error::InvalidInput("vertex index out of bounds"));
        }

        let [u0, v0] = read_uv(vertex_uvs, vertex_uvs_stride, a);
        let [u1, v1] = read_uv(vertex_uvs, vertex_uvs_stride, b);
        let [u2, v2] = read_uv(vertex_uvs, vertex_uvs_stride, c);

        let mut level = max_level;
        if target_edge > 0.0 {
            let uvarea = ((u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0)).abs() * 0.5 * texture_area;
            let ratio = sqrt_f32(uvarea) / target_edge;
            let levelf = log2_f32(if ratio > 1.0 { ratio } else { 1.0 });
            level = ((levelf + 0.5) as i32).clamp(0, max_level);
        }

        let tri = TriangleOmm {
            uvs: [
                quantize_subpixel(u0, texture_width),
                quantize_subpixel(v0, texture_height),
                quantize_subpixel(u1, texture_width),
                quantize_subpixel(v1, texture_height),
                quantize_subpixel(u2, texture_width),
                quantize_subpixel(v2, texture_height),
            ],
            level,
        };
        triangles[result] = tri;

        let bucket = hash_lookup(
            &mut table,
            result as u32,
            |idx| hash_triangle_omm(&triangles[idx as usize]),
            |lhs, rhs| {
                let lt = &triangles[lhs as usize];
                let rt = &triangles[rhs as usize];
                lt.level == rt.level && lt.uvs == rt.uvs
            },
        );

        if table[bucket] == u32::MAX {
            table[bucket] = result as u32;
            levels[result] = level as u8;
            sources[result] = i as u32;
            result += 1;
        }

        omm_indices[i] = table[bucket] as i32;
    }

    Ok(result)
}

#[cfg(feature = "alloc")]
fn get_special_index(data: &[u8], level: i32, states: i32) -> i32 {
    let first = i32::from(data[0]) & if states == 2 { 1 } else { 3 };
    let special = -(1 + first);

    if level == 0 {
        return special;
    }

    if level == 1 && states == 2 {
        return if i32::from(data[0] & 15) == ((-first) & 15) {
            special
        } else {
            0
        };
    }

    let expected = (first * if states == 2 { 0xff } else { 0x55 }) as u8;
    let size = get_level_size(level, states);
    if data[..size].iter().all(|&b| b == expected) {
        special
    } else {
        0
    }
}

#[cfg(feature = "alloc")]
fn hash_omm_entry(data: &[u8], offset: usize, level: u8, states: i32) -> u32 {
    let size = get_level_size(i32::from(level), states);
    let key = &data[offset..offset + size];

    let mut h = u32::from(level);
    if size < 4 {
        h ^= u32::from(key[0]) | (u32::from(key[size - 1]) << 8);
    } else {
        h = murmur2_bytes(key, h);
    }

    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    h
}

/// Compacts and deduplicates opacity micromap entries, returning the compacted entry count.
#[cfg(feature = "alloc")]
pub fn opacity_map_compact(
    data: &mut [u8],
    levels: &mut [u8],
    offsets: &mut [u32],
    omm_count: usize,
    omm_indices: &mut [i32],
    triangle_count: usize,
    states: i32,
) -> Result<usize, Error> {
    if states != 2 && states != 4 {
        return Err(Error::InvalidInput("states must be 2 or 4"));
    }
    if levels.len() < omm_count || offsets.len() < omm_count || omm_indices.len() < triangle_count {
        return Err(Error::BufferTooSmall);
    }

    let data_old = data.to_vec();
    let table_size = hash_buckets(omm_count);
    let mut table = vec![u32::MAX; table_size];
    let mut remap = vec![0i32; omm_count];

    let mut next = 0usize;
    let mut offset = 0usize;

    for i in 0..omm_count {
        let level = i32::from(levels[i]);
        if !(0..=12).contains(&level) {
            return Err(Error::InvalidInput("level must be in 0..=12"));
        }
        let size = get_level_size(level, states);
        let old_off = offsets[i] as usize;
        if old_off
            .checked_add(size)
            .is_none_or(|end| end > data_old.len())
        {
            return Err(Error::InvalidInput("OMM offset + size exceeds data length"));
        }
        let old = &data_old[old_off..old_off + size];

        let special = get_special_index(old, level, states);
        if special < 0 {
            remap[i] = special;
            continue;
        }

        if offset.checked_add(size).is_none_or(|end| end > data.len()) {
            return Err(Error::BufferTooSmall);
        }
        data[offset..offset + size].copy_from_slice(old);
        offsets[next] = offset as u32;
        levels[next] = level as u8;

        let bucket = hash_lookup(
            &mut table,
            next as u32,
            |idx| {
                hash_omm_entry(
                    data,
                    offsets[idx as usize] as usize,
                    levels[idx as usize],
                    states,
                )
            },
            |lhs, rhs| {
                let l = lhs as usize;
                let r = rhs as usize;
                if levels[l] != levels[r] {
                    return false;
                }
                let sz = get_level_size(i32::from(levels[l]), states);
                let lo = offsets[l] as usize;
                let ro = offsets[r] as usize;
                data[lo..lo + sz] == data[ro..ro + sz]
            },
        );

        if table[bucket] == u32::MAX {
            table[bucket] = next as u32;
            next += 1;
            offset += size;
        }

        remap[i] = table[bucket] as i32;
    }

    for idx in omm_indices[..triangle_count].iter_mut() {
        if *idx >= 0 {
            let u = *idx as usize;
            if u >= omm_count {
                return Err(Error::InvalidInput("omm_index out of bounds"));
            }
            *idx = remap[u];
        }
    }

    Ok(next)
}
