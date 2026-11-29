//! Meshlet builder, meshlet optimizer, bounds computation, and local index extraction.

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use crate::index::{Index, IndexSlice};
#[cfg(feature = "alloc")]
use crate::quant::quantize_snorm;
#[cfg(feature = "alloc")]
use crate::scratch::VecScratch;
#[cfg(feature = "alloc")]
use crate::stream::PositionView;
use crate::Error;

/// Maximum number of vertices per meshlet (8-bit local indices).
pub const K_MESHLET_MAX_VERTICES: usize = 256;

/// Maximum number of triangles per meshlet.
pub const K_MESHLET_MAX_TRIANGLES: usize = 512;

#[cfg(feature = "alloc")]
const K_MESHLET_MAX_SEEDS: usize = 256;
#[cfg(feature = "alloc")]
const K_MESHLET_ADD_SEEDS: usize = 4;
#[cfg(feature = "alloc")]
const K_MESHLET_MAX_TREE_DEPTH: i32 = 50;

/// Meshlet descriptor mirroring `meshopt_Meshlet`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Meshlet {
    pub vertex_offset: u32,
    pub triangle_offset: u32,
    pub vertex_count: u32,
    pub triangle_count: u32,
}

/// Cluster/sphere/cone bounding volumes mirroring `meshopt_Bounds`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Bounds {
    pub center: [f32; 3],
    pub radius: f32,
    pub cone_apex: [f32; 3],
    pub cone_axis: [f32; 3],
    pub cone_cutoff: f32,
    pub cone_axis_s8: [i8; 3],
    pub cone_cutoff_s8: i8,
}

#[cfg(feature = "alloc")]
#[inline]
fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7fff_ffff)
}

#[cfg(feature = "alloc")]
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
        if x <= 0.0 || !x.is_finite() {
            return if x == 0.0 {
                x
            } else if x < 0.0 {
                f32::NAN
            } else {
                x
            };
        }
        // Normal in f64 even for f32 subnormals; 5 Newton-Raphson steps give full f32 precision.
        let xd = x as f64;
        let mut yd = f64::from_bits(0x1ff7_a3be_a91d_0000 + (xd.to_bits() >> 1));
        for _ in 0..5 {
            yd = 0.5 * (yd + xd / yd);
        }
        yd as f32
    }
}

#[cfg(feature = "alloc")]
#[inline]
fn read_pos(positions: PositionView<'_>, index: usize) -> [f32; 3] {
    let base = index * positions.stride();
    let bytes = positions.as_bytes();
    [
        f32::from_ne_bytes([
            bytes[base],
            bytes[base + 1],
            bytes[base + 2],
            bytes[base + 3],
        ]),
        f32::from_ne_bytes([
            bytes[base + 4],
            bytes[base + 5],
            bytes[base + 6],
            bytes[base + 7],
        ]),
        f32::from_ne_bytes([
            bytes[base + 8],
            bytes[base + 9],
            bytes[base + 10],
            bytes[base + 11],
        ]),
    ]
}

#[cfg(feature = "alloc")]
#[inline]
fn read_radius(radii: Option<(&[u8], usize)>, index: usize) -> f32 {
    match radii {
        None => 0.0,
        Some((bytes, stride)) => {
            let base = index * stride;
            f32::from_ne_bytes([
                bytes[base],
                bytes[base + 1],
                bytes[base + 2],
                bytes[base + 3],
            ])
        }
    }
}

/// Returns the worst-case number of meshlets for `index_count`.
/// Note: for `build_meshlets_flex` and `build_meshlets_spatial`, pass `min_triangles`.
pub fn build_meshlets_bound(
    index_count: usize,
    max_vertices: usize,
    max_triangles: usize,
) -> usize {
    assert!(index_count.is_multiple_of(3));
    assert!((3..=K_MESHLET_MAX_VERTICES).contains(&max_vertices));
    assert!((1..=K_MESHLET_MAX_TRIANGLES).contains(&max_triangles));

    // Worst case is an unindexed stream where up to 2 vertex slots stay unpacked per meshlet.
    let max_vertices_conservative = max_vertices - 2;
    let meshlet_limit_vertices = index_count.div_ceil(max_vertices_conservative);
    let meshlet_limit_triangles = (index_count / 3).div_ceil(max_triangles);

    meshlet_limit_vertices.max(meshlet_limit_triangles)
}

/// Extracts meshlet-local vertex and triangle indices from absolute cluster indices.
/// Works in pure `#![no_std]` without `alloc`.
pub fn extract_meshlet_indices(
    vertices: &mut [u32],
    triangles: &mut [u8],
    indices: &[u32],
) -> Result<usize, Error> {
    if !indices.len().is_multiple_of(3) || indices.len() / 3 > K_MESHLET_MAX_TRIANGLES {
        return Err(Error::InvalidInput(
            "index count must be a multiple of 3 and <= 512 triangles",
        ));
    }
    if triangles.len() < indices.len() {
        return Err(Error::BufferTooSmall);
    }

    let mut unique = 0usize;
    let mut cache = [-1i16; 1024];

    for (i, &v) in indices.iter().enumerate() {
        let key = (v as usize) & (cache.len() - 1);
        let c = cache[key];

        if c >= 0 && vertices[c as usize] == v {
            triangles[i] = c as u8;
            continue;
        }

        if c < 0 {
            if unique >= K_MESHLET_MAX_VERTICES {
                return Err(Error::InvalidInput("meshlet exceeds 256 unique vertices"));
            }
            if unique >= vertices.len() {
                return Err(Error::BufferTooSmall);
            }
            cache[key] = unique as i16;
            triangles[i] = unique as u8;
            vertices[unique] = v;
            unique += 1;
            continue;
        }

        // Collision slow path: scan previously recorded vertices.
        let mut pos: i32 = -1;
        for (j, &existing) in vertices[..unique].iter().enumerate() {
            if existing == v {
                pos = j as i32;
                break;
            }
        }

        if pos < 0 {
            if unique >= K_MESHLET_MAX_VERTICES {
                return Err(Error::InvalidInput("meshlet exceeds 256 unique vertices"));
            }
            if unique >= vertices.len() {
                return Err(Error::BufferTooSmall);
            }
            pos = unique as i32;
            vertices[unique] = v;
            unique += 1;
        }

        cache[key] = pos as i16;
        triangles[i] = pos as u8;
    }

    Ok(unique)
}

#[cfg(feature = "alloc")]
fn compute_bounding_sphere<const AXES: usize>(
    count: usize,
    indices: Option<&[u32]>,
    get_pos: impl Fn(usize) -> [f32; 3],
    get_rad: impl Fn(usize) -> f32,
) -> [f32; 4] {
    const AXES_DIRS: [[f32; 3]; 7] = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.57735026, 0.57735026, 0.57735026],
        [-0.57735026, 0.57735026, 0.57735026],
        [0.57735026, -0.57735026, 0.57735026],
        [0.57735026, 0.57735026, -0.57735026],
    ];

    assert!(count > 0);
    assert!(AXES <= AXES_DIRS.len());

    let mut pmin = [0usize; 7];
    let mut pmax = [0usize; 7];
    let mut tmin = [f32::MAX; 7];
    let mut tmax = [-f32::MAX; 7];

    for i in 0..count {
        let v = indices.map_or(i, |idx| idx[i] as usize);
        let p = get_pos(v);
        let r = get_rad(v);

        for axis in 0..AXES {
            let ax = AXES_DIRS[axis];
            let tp = ax[0] * p[0] + ax[1] * p[1] + ax[2] * p[2];
            let tpmin = tp - r;
            let tpmax = tp + r;

            if tpmin < tmin[axis] {
                pmin[axis] = v;
                tmin[axis] = tpmin;
            }
            if tpmax > tmax[axis] {
                pmax[axis] = v;
                tmax[axis] = tpmax;
            }
        }
    }

    let mut paxis = 0usize;
    let mut paxisdr = 0.0f32;

    for axis in 0..AXES {
        let p1 = get_pos(pmin[axis]);
        let p2 = get_pos(pmax[axis]);
        let r1 = get_rad(pmin[axis]);
        let r2 = get_rad(pmax[axis]);

        let d2 = (p2[0] - p1[0]) * (p2[0] - p1[0])
            + (p2[1] - p1[1]) * (p2[1] - p1[1])
            + (p2[2] - p1[2]) * (p2[2] - p1[2]);
        let dr = sqrt_f32(d2) + r1 + r2;

        if dr > paxisdr {
            paxisdr = dr;
            paxis = axis;
        }
    }

    let p1 = get_pos(pmin[paxis]);
    let p2 = get_pos(pmax[paxis]);
    let r1 = get_rad(pmin[paxis]);
    let r2 = get_rad(pmax[paxis]);

    let paxisd = sqrt_f32(
        (p2[0] - p1[0]) * (p2[0] - p1[0])
            + (p2[1] - p1[1]) * (p2[1] - p1[1])
            + (p2[2] - p1[2]) * (p2[2] - p1[2]),
    );
    let paxisk = if paxisd > 0.0 {
        (paxisd + r2 - r1) / (2.0 * paxisd)
    } else {
        0.0
    };

    let mut center = [
        p1[0] + (p2[0] - p1[0]) * paxisk,
        p1[1] + (p2[1] - p1[1]) * paxisk,
        p1[2] + (p2[2] - p1[2]) * paxisk,
    ];
    let mut radius = paxisdr / 2.0;

    for i in 0..count {
        let v = indices.map_or(i, |idx| idx[i] as usize);
        let p = get_pos(v);
        let r = get_rad(v);

        let d2 = (p[0] - center[0]) * (p[0] - center[0])
            + (p[1] - center[1]) * (p[1] - center[1])
            + (p[2] - center[2]) * (p[2] - center[2]);
        let d = sqrt_f32(d2);

        if d + r > radius {
            let k = if d > 0.0 {
                (d + r - radius) / (2.0 * d)
            } else {
                0.0
            };
            center[0] += k * (p[0] - center[0]);
            center[1] += k * (p[1] - center[1]);
            center[2] += k * (p[2] - center[2]);
            radius = (radius + d + r) / 2.0;
        }
    }

    [center[0], center[1], center[2], radius]
}

#[cfg(feature = "alloc")]
fn compute_cluster_bounds_impl(
    indices: &[u32],
    corners: &[u32],
    positions: PositionView<'_>,
) -> Bounds {
    let mut normals = [[0.0f32; 4]; K_MESHLET_MAX_TRIANGLES];
    let mut triangles = 0usize;

    for i in (0..indices.len()).step_by(3) {
        let p0 = read_pos(positions, indices[i] as usize);
        let p1 = read_pos(positions, indices[i + 1] as usize);
        let p2 = read_pos(positions, indices[i + 2] as usize);

        let p10 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let p20 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];

        let mut nx = p10[1] * p20[2] - p10[2] * p20[1];
        let mut ny = p10[2] * p20[0] - p10[0] * p20[2];
        let mut nz = p10[0] * p20[1] - p10[1] * p20[0];

        let area = sqrt_f32(nx * nx + ny * ny + nz * nz);
        if area == 0.0 {
            continue;
        }

        nx /= area;
        ny /= area;
        nz /= area;

        normals[triangles] = [nx, ny, nz, -(nx * p0[0] + ny * p0[1] + nz * p0[2])];
        triangles += 1;
    }

    let mut bounds = Bounds::default();
    if triangles == 0 {
        return bounds;
    }

    let psphere = compute_bounding_sphere::<7>(
        corners.len(),
        Some(corners),
        |v| read_pos(positions, v),
        |_| 0.0,
    );
    let center = [psphere[0], psphere[1], psphere[2]];

    let nsphere = compute_bounding_sphere::<3>(
        triangles,
        None,
        |i| [normals[i][0], normals[i][1], normals[i][2]],
        |_| 0.0,
    );

    let mut axis = [nsphere[0], nsphere[1], nsphere[2]];
    let axislength = sqrt_f32(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
    let invaxislength = if axislength == 0.0 {
        0.0
    } else {
        1.0 / axislength
    };
    axis[0] *= invaxislength;
    axis[1] *= invaxislength;
    axis[2] *= invaxislength;

    let mut mindp = 1.0f32;
    for n in &normals[..triangles] {
        let dp = n[0] * axis[0] + n[1] * axis[1] + n[2] * axis[2];
        if dp < mindp {
            mindp = dp;
        }
    }

    bounds.center = center;
    bounds.radius = psphere[3];

    if mindp <= 0.1 {
        bounds.cone_cutoff = 1.0;
        bounds.cone_cutoff_s8 = 127;
        return bounds;
    }

    let mut maxt = 0.0f32;
    for n in &normals[..triangles] {
        let dc = center[0] * n[0] + center[1] * n[1] + center[2] * n[2] + n[3];
        let dn = axis[0] * n[0] + axis[1] * n[1] + axis[2] * n[2];
        debug_assert!(dn > 0.0);
        let t = dc / dn;
        if t > maxt {
            maxt = t;
        }
    }

    bounds.cone_apex = [
        center[0] - axis[0] * maxt,
        center[1] - axis[1] * maxt,
        center[2] - axis[2] * maxt,
    ];
    bounds.cone_axis = axis;
    bounds.cone_cutoff = sqrt_f32(1.0 - mindp * mindp);

    bounds.cone_axis_s8 = [
        quantize_snorm(bounds.cone_axis[0], 8) as i8,
        quantize_snorm(bounds.cone_axis[1], 8) as i8,
        quantize_snorm(bounds.cone_axis[2], 8) as i8,
    ];

    let e0 = abs_f32((bounds.cone_axis_s8[0] as f32) / 127.0 - bounds.cone_axis[0]);
    let e1 = abs_f32((bounds.cone_axis_s8[1] as f32) / 127.0 - bounds.cone_axis[1]);
    let e2 = abs_f32((bounds.cone_axis_s8[2] as f32) / 127.0 - bounds.cone_axis[2]);

    let cone_cutoff_s8 = (127.0 * (bounds.cone_cutoff + e0 + e1 + e2) + 1.0) as i32;
    bounds.cone_cutoff_s8 = if cone_cutoff_s8 > 127 {
        127
    } else {
        cone_cutoff_s8 as i8
    };

    bounds
}

/// Computes sphere and normal-cone bounds for an indexed cluster.
#[cfg(feature = "alloc")]
pub fn compute_cluster_bounds<T: Index>(
    indices: &[T],
    positions: PositionView<'_>,
) -> Result<Bounds, Error> {
    if !indices.len().is_multiple_of(3) || indices.len() / 3 > K_MESHLET_MAX_TRIANGLES {
        return Err(Error::InvalidInput(
            "index count must be a multiple of 3 and <= 512 triangles",
        ));
    }

    let vertex_count = positions.vertex_count();
    let mut cache = [u32::MAX; 512];
    let mut corners = [0u32; K_MESHLET_MAX_TRIANGLES * 3 + 1];
    let mut corner_count = 0usize;
    let mut flat_indices = [0u32; K_MESHLET_MAX_TRIANGLES * 3];

    for (i, &idx) in indices.iter().enumerate() {
        let v = idx.to_u32();
        if (v as usize) >= vertex_count {
            return Err(Error::InvalidInput("cluster index out of bounds"));
        }
        flat_indices[i] = v;

        let slot = &mut cache[(v as usize) & (cache.len() - 1)];
        corners[corner_count] = v;
        if *slot != v {
            corner_count += 1;
        }
        *slot = v;
    }

    Ok(compute_cluster_bounds_impl(
        &flat_indices[..indices.len()],
        &corners[..corner_count],
        positions,
    ))
}

/// Computes sphere and normal-cone bounds for a meshlet.
#[cfg(feature = "alloc")]
pub fn compute_meshlet_bounds(
    meshlet_vertices: &[u32],
    meshlet_triangles: &[u8],
    triangle_count: usize,
    positions: PositionView<'_>,
) -> Result<Bounds, Error> {
    if triangle_count > K_MESHLET_MAX_TRIANGLES {
        return Err(Error::InvalidInput("triangle_count exceeds 512"));
    }
    let index_count = triangle_count * 3;
    if meshlet_triangles.len() < index_count {
        return Err(Error::InvalidInput(
            "meshlet_triangles shorter than triangle_count * 3",
        ));
    }

    let vertex_count = positions.vertex_count();
    let mut indices = [0u32; K_MESHLET_MAX_TRIANGLES * 3];
    let mut corner_count = 0usize;

    for (i, &t) in meshlet_triangles[..index_count].iter().enumerate() {
        let t_usize = t as usize;
        if t_usize >= meshlet_vertices.len() {
            return Err(Error::InvalidInput(
                "meshlet triangle index exceeds meshlet_vertices",
            ));
        }
        let index = meshlet_vertices[t_usize];
        if (index as usize) >= vertex_count {
            return Err(Error::InvalidInput("meshlet vertex index out of bounds"));
        }
        indices[i] = index;
        if t_usize >= corner_count {
            corner_count = t_usize + 1;
        }
    }

    for &v in &meshlet_vertices[..corner_count] {
        if (v as usize) >= vertex_count {
            return Err(Error::InvalidInput("meshlet vertex index out of bounds"));
        }
    }

    Ok(compute_cluster_bounds_impl(
        &indices[..index_count],
        &meshlet_vertices[..corner_count],
        positions,
    ))
}

/// Computes bounding sphere around a set of points or spheres.
#[cfg(feature = "alloc")]
pub fn compute_sphere_bounds(
    positions: PositionView<'_>,
    radii: Option<(&[u8], usize)>,
) -> Result<Bounds, Error> {
    let count = positions.vertex_count();
    if let Some((r_bytes, r_stride)) = radii {
        if !(4..=256).contains(&r_stride) || !r_stride.is_multiple_of(4) {
            return Err(Error::InvalidInput(
                "radii stride must be 4..=256 and multiple of 4",
            ));
        }
        if count > 0 {
            let required = (count - 1)
                .checked_mul(r_stride)
                .and_then(|v| v.checked_add(4))
                .ok_or(Error::AllocationOverflow)?;
            if r_bytes.len() < required {
                return Err(Error::InvalidInput("radii buffer too short"));
            }
        }
    }

    if count == 0 {
        return Ok(Bounds::default());
    }

    let psphere = compute_bounding_sphere::<7>(
        count,
        None,
        |v| read_pos(positions, v),
        |v| read_radius(radii, v),
    );

    Ok(Bounds {
        center: [psphere[0], psphere[1], psphere[2]],
        radius: psphere[3],
        ..Bounds::default()
    })
}

/// Reorders meshlet vertices and triangles to maximize locality.
#[cfg(feature = "alloc")]
pub fn optimize_meshlet(
    meshlet_vertices: &mut [u32],
    meshlet_triangles: &mut [u8],
    triangle_count: usize,
    vertex_count: usize,
) -> Result<(), Error> {
    optimize_meshlet_level(
        meshlet_vertices,
        vertex_count,
        meshlet_triangles,
        triangle_count,
        0,
    )
}

/// Reorders meshlet vertices and triangles with optimization level `0..=9`.
#[cfg(feature = "alloc")]
pub fn optimize_meshlet_level(
    meshlet_vertices: &mut [u32],
    vertex_count: usize,
    meshlet_triangles: &mut [u8],
    triangle_count: usize,
    level: u8,
) -> Result<(), Error> {
    if triangle_count > K_MESHLET_MAX_TRIANGLES || vertex_count > K_MESHLET_MAX_VERTICES {
        return Err(Error::InvalidInput(
            "meshlet exceeds maximum vertex/triangle limits",
        ));
    }
    if level > 9 {
        return Err(Error::InvalidInput("optimization level must be in 0..=9"));
    }
    if meshlet_vertices.len() < vertex_count || meshlet_triangles.len() < triangle_count * 3 {
        return Err(Error::InvalidInput("meshlet buffers too small"));
    }

    let indices = &mut meshlet_triangles[..triangle_count * 3];
    let vertices = &mut meshlet_vertices[..vertex_count];

    let mut cache = [0u8; K_MESHLET_MAX_VERTICES];
    let mut cache_last: u8 = 128;
    const CACHE_CUTOFF: u8 = 3;

    let mut valence = [0u8; K_MESHLET_MAX_VERTICES];
    for i in 0..triangle_count {
        let a = indices[i * 3] as usize;
        let b = indices[i * 3 + 1] as usize;
        let c = indices[i * 3 + 2] as usize;
        if a >= vertex_count || b >= vertex_count || c >= vertex_count {
            return Err(Error::InvalidInput("meshlet triangle index out of range"));
        }
        valence[a] = valence[a].wrapping_add(1);
        valence[b] = valence[b].wrapping_add(1);
        valence[c] = valence[c].wrapping_add(1);
    }

    for i in 0..triangle_count {
        let mut next: i32 = -1;
        let mut next_score: i32 = -1;
        let mut edges: u8 = 0;

        for j in i..triangle_count {
            let a = indices[j * 3] as usize;
            let b = indices[j * 3 + 1] as usize;
            let c = indices[j * 3 + 2] as usize;

            let ad = cache_last.wrapping_sub(cache[a]);
            let bd = cache_last.wrapping_sub(cache[b]);
            let cd = cache_last.wrapping_sub(cache[c]);

            let matched = i32::from(ad < CACHE_CUTOFF)
                + i32::from(bd < CACHE_CUTOFF)
                + i32::from(cd < CACHE_CUTOFF);

            if level > 0 {
                let vmin = valence[a].min(valence[b]).min(valence[c]) as i32;
                let score = (matched * 1024 + (1023 - ad as i32 - bd as i32 - cd as i32)) * 256
                    + (255 - vmin);

                if score > next_score {
                    next = j as i32;
                    next_score = score;
                }

                if matched >= 2 {
                    edges += 1;
                    if edges >= level {
                        break;
                    }
                }
            } else {
                let score = matched;
                if score > next_score {
                    next = j as i32;
                    next_score = score;
                }
                if matched >= 2 {
                    break;
                }
            }
        }

        let next = next as usize;
        let a = indices[next * 3];
        let b = indices[next * 3 + 1];
        let c = indices[next * 3 + 2];

        indices.copy_within(i * 3..next * 3, (i + 1) * 3);
        indices[i * 3] = a;
        indices[i * 3 + 1] = b;
        indices[i * 3 + 2] = c;

        cache_last = cache_last.wrapping_add(1);
        cache[a as usize] = cache_last;
        cache[b as usize] = cache_last;
        cache[c as usize] = cache_last;

        valence[a as usize] = valence[a as usize].wrapping_sub(1);
        valence[b as usize] = valence[b as usize].wrapping_sub(1);
        valence[c as usize] = valence[c as usize].wrapping_sub(1);
    }

    if level >= 1 {
        cache[..vertex_count].fill(0);

        for i in 0..triangle_count {
            let mut a = indices[i * 3];
            let mut b = indices[i * 3 + 1];
            let mut c = indices[i * 3 + 2];

            if cache[a as usize] == 0 && cache[b as usize] != 0 && cache[c as usize] == 0 {
                (a, b, c) = (b, c, a);
            } else if cache[a as usize] == 0 && cache[b as usize] == 0 && cache[c as usize] == 0 {
                let mut needab = false;
                let mut needbc = false;
                let mut needca = false;

                let end = triangle_count.min(i + CACHE_CUTOFF as usize + 1);
                for j in (i + 1)..end {
                    let oa = indices[j * 3];
                    let ob = indices[j * 3 + 1];
                    let oc = indices[j * 3 + 2];

                    needab |= (oa == b && ob == a) || (ob == b && oc == a) || (oc == b && oa == a);
                    needbc |= (oa == c && ob == b) || (ob == c && oc == b) || (oc == c && oa == b);
                    needca |= (oa == a && ob == c) || (ob == a && oc == c) || (oc == a && oa == c);
                }

                if needab && !needbc {
                    (a, b, c) = (b, c, a);
                } else if (needab && !needca) || (!needab && needbc && !needca) {
                    (a, b, c) = (c, a, b);
                }
            }

            indices[i * 3] = a;
            indices[i * 3 + 1] = b;
            indices[i * 3 + 2] = c;

            cache[a as usize] = 1;
            cache[b as usize] = 1;
            cache[c as usize] = 1;
        }
    }

    let mut order = [0u32; K_MESHLET_MAX_VERTICES];
    let mut remap = [-1i16; K_MESHLET_MAX_VERTICES];
    let mut vertex_offset = 0usize;

    for idx in indices.iter_mut() {
        let slot = &mut remap[*idx as usize];
        if *slot < 0 {
            *slot = vertex_offset as i16;
            order[vertex_offset] = vertices[*idx as usize];
            vertex_offset += 1;
        }
        *idx = *slot as u8;
    }

    vertices[..vertex_offset].copy_from_slice(&order[..vertex_offset]);
    Ok(())
}

// -----------------------------------------------------------------------------
// Meshlet Builders (clusterizer.cpp)
// -----------------------------------------------------------------------------

#[cfg(feature = "alloc")]
struct TriangleAdjacency2 {
    counts: Vec<u32>,
    offsets: Vec<u32>,
    data: Vec<u32>,
}

#[cfg(feature = "alloc")]
fn build_triangle_adjacency(indices: &[u32], vertex_count: usize) -> TriangleAdjacency2 {
    let face_count = indices.len() / 3;
    let sparse = vertex_count > indices.len() && indices.len() < (1usize << 31);

    let mut counts = vec![0u32; vertex_count];
    let mut offsets = vec![0u32; vertex_count];
    let mut data = vec![0u32; indices.len()];

    if sparse {
        const SPARSE_SEEN: u32 = 1u32 << 31;
        for &v in indices {
            counts[v as usize] += 1;
        }
        let mut offset = 0u32;
        for &v in indices {
            let vi = v as usize;
            if (counts[vi] & SPARSE_SEEN) == 0 {
                offsets[vi] = offset;
                offset += counts[vi];
                counts[vi] |= SPARSE_SEEN;
            }
        }
        debug_assert_eq!(offset as usize, indices.len());

        for i in 0..face_count {
            let a = indices[i * 3] as usize;
            let b = indices[i * 3 + 1] as usize;
            let c = indices[i * 3 + 2] as usize;
            data[offsets[a] as usize] = i as u32;
            offsets[a] += 1;
            data[offsets[b] as usize] = i as u32;
            offsets[b] += 1;
            data[offsets[c] as usize] = i as u32;
            offsets[c] += 1;
        }

        for &v in indices {
            let vi = v as usize;
            if (counts[vi] & SPARSE_SEEN) != 0 {
                counts[vi] &= !SPARSE_SEEN;
                offsets[vi] -= counts[vi];
            }
        }
    } else {
        for &v in indices {
            counts[v as usize] += 1;
        }
        let mut offset = 0u32;
        for i in 0..vertex_count {
            offsets[i] = offset;
            offset += counts[i];
        }
        debug_assert_eq!(offset as usize, indices.len());

        for i in 0..face_count {
            let a = indices[i * 3] as usize;
            let b = indices[i * 3 + 1] as usize;
            let c = indices[i * 3 + 2] as usize;
            data[offsets[a] as usize] = i as u32;
            offsets[a] += 1;
            data[offsets[b] as usize] = i as u32;
            offsets[b] += 1;
            data[offsets[c] as usize] = i as u32;
            offsets[c] += 1;
        }

        for i in 0..vertex_count {
            offsets[i] -= counts[i];
        }
    }

    TriangleAdjacency2 {
        counts,
        offsets,
        data,
    }
}

#[cfg(feature = "alloc")]
fn clear_used(used: &mut [i16], indices: &[u32]) {
    if used.len() <= indices.len() {
        used.fill(-1);
    } else {
        for &v in indices {
            used[v as usize] = -1;
        }
    }
}

#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Default)]
struct Cone {
    px: f32,
    py: f32,
    pz: f32,
    nx: f32,
    ny: f32,
    nz: f32,
}

#[cfg(feature = "alloc")]
#[inline]
fn get_meshlet_score(distance: f32, spread: f32, cone_weight: f32, expected_radius: f32) -> f32 {
    let cone = 1.0 - spread * cone_weight;
    let cone_clamped = if cone < 1e-3 { 1e-3 } else { cone };
    (1.0 + distance / expected_radius * (1.0 - cone_weight)) * cone_clamped
}

#[cfg(feature = "alloc")]
#[inline]
fn get_meshlet_cone(acc: Cone, triangle_count: u32) -> Cone {
    let center_scale = if triangle_count == 0 {
        0.0
    } else {
        1.0 / (triangle_count as f32)
    };
    let axis_length = acc.nx * acc.nx + acc.ny * acc.ny + acc.nz * acc.nz;
    let axis_scale = if axis_length == 0.0 {
        0.0
    } else {
        1.0 / sqrt_f32(axis_length)
    };
    Cone {
        px: acc.px * center_scale,
        py: acc.py * center_scale,
        pz: acc.pz * center_scale,
        nx: acc.nx * axis_scale,
        ny: acc.ny * axis_scale,
        nz: acc.nz * axis_scale,
    }
}

#[cfg(feature = "alloc")]
fn compute_triangle_cones(
    triangles: &mut [Cone],
    indices: &[u32],
    positions: PositionView<'_>,
) -> f32 {
    let face_count = indices.len() / 3;
    let mut mesh_area = 0.0f32;

    for i in 0..face_count {
        let p0 = read_pos(positions, indices[i * 3] as usize);
        let p1 = read_pos(positions, indices[i * 3 + 1] as usize);
        let p2 = read_pos(positions, indices[i * 3 + 2] as usize);

        let p10 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let p20 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];

        let nx = p10[1] * p20[2] - p10[2] * p20[1];
        let ny = p10[2] * p20[0] - p10[0] * p20[2];
        let nz = p10[0] * p20[1] - p10[1] * p20[0];

        let area = sqrt_f32(nx * nx + ny * ny + nz * nz);
        let invarea = if area == 0.0 { 0.0 } else { 1.0 / area };

        triangles[i] = Cone {
            px: (p0[0] + p1[0] + p2[0]) / 3.0,
            py: (p0[1] + p1[1] + p2[1]) / 3.0,
            pz: (p0[2] + p1[2] + p2[2]) / 3.0,
            nx: nx * invarea,
            ny: ny * invarea,
            nz: nz * invarea,
        };
        mesh_area += area;
    }

    mesh_area
}

#[cfg(feature = "alloc")]
#[allow(clippy::too_many_arguments)]
fn append_meshlet(
    meshlet: &mut Meshlet,
    a: u32,
    b: u32,
    c: u32,
    used: &mut [i16],
    meshlets: &mut [Meshlet],
    meshlet_vertices: &mut [u32],
    meshlet_triangles: &mut [u8],
    meshlet_offset: usize,
    max_vertices: usize,
    max_triangles: usize,
    split: bool,
) -> Result<bool, Error> {
    let used_extra = usize::from(used[a as usize] < 0)
        + usize::from(used[b as usize] < 0)
        + usize::from(used[c as usize] < 0);
    let mut result = false;

    if (meshlet.vertex_count as usize) + used_extra > max_vertices
        || (meshlet.triangle_count as usize) >= max_triangles
        || split
    {
        if meshlet_offset >= meshlets.len() {
            return Err(Error::BufferTooSmall);
        }
        meshlets[meshlet_offset] = *meshlet;

        let vo = meshlet.vertex_offset as usize;
        let vc = meshlet.vertex_count as usize;
        for j in 0..vc {
            used[meshlet_vertices[vo + j] as usize] = -1;
        }

        meshlet.vertex_offset += meshlet.vertex_count;
        meshlet.triangle_offset += meshlet.triangle_count * 3;
        meshlet.vertex_count = 0;
        meshlet.triangle_count = 0;

        result = true;
    }

    for &v in &[a, b, c] {
        if used[v as usize] < 0 {
            let idx = (meshlet.vertex_offset + meshlet.vertex_count) as usize;
            if idx >= meshlet_vertices.len() {
                return Err(Error::BufferTooSmall);
            }
            used[v as usize] = meshlet.vertex_count as i16;
            meshlet_vertices[idx] = v;
            meshlet.vertex_count += 1;
        }
    }

    let tri_base = (meshlet.triangle_offset + meshlet.triangle_count * 3) as usize;
    if tri_base + 2 >= meshlet_triangles.len() {
        return Err(Error::BufferTooSmall);
    }
    meshlet_triangles[tri_base] = used[a as usize] as u8;
    meshlet_triangles[tri_base + 1] = used[b as usize] as u8;
    meshlet_triangles[tri_base + 2] = used[c as usize] as u8;
    meshlet.triangle_count += 1;

    Ok(result)
}

#[cfg(feature = "alloc")]
#[allow(clippy::too_many_arguments)]
fn get_neighbor_triangle(
    meshlet: &Meshlet,
    meshlet_cone: Cone,
    meshlet_vertices: &[u32],
    indices: &[u32],
    adjacency: &TriangleAdjacency2,
    triangles: &[Cone],
    used: &[i16],
    meshlet_expected_radius: f32,
    cone_weight: f32,
) -> u32 {
    let live_triangles = &adjacency.counts;
    let mut best_triangle = u32::MAX;
    let mut best_priority = 5i32;
    let mut best_score = f32::MAX;

    let vo = meshlet.vertex_offset as usize;
    let vc = meshlet.vertex_count as usize;

    for i in 0..vc {
        let index = meshlet_vertices[vo + i] as usize;
        let start = adjacency.offsets[index] as usize;
        let len = adjacency.counts[index] as usize;

        for &triangle in &adjacency.data[start..start + len] {
            let tri_base = (triangle as usize) * 3;
            let a = indices[tri_base] as usize;
            let b = indices[tri_base + 1] as usize;
            let c = indices[tri_base + 2] as usize;

            let extra = i32::from(used[a] < 0) + i32::from(used[b] < 0) + i32::from(used[c] < 0);
            debug_assert!(extra <= 2);

            let priority = if extra == 0 {
                0
            } else if live_triangles[a] == 1 || live_triangles[b] == 1 || live_triangles[c] == 1 {
                1
            } else if i32::from(live_triangles[a] == 2)
                + i32::from(live_triangles[b] == 2)
                + i32::from(live_triangles[c] == 2)
                >= 2
            {
                1 + extra
            } else {
                2 + extra
            };

            if priority > best_priority {
                continue;
            }

            let tri_cone = triangles[triangle as usize];
            let dx = tri_cone.px - meshlet_cone.px;
            let dy = tri_cone.py - meshlet_cone.py;
            let dz = tri_cone.pz - meshlet_cone.pz;
            let distance = sqrt_f32(dx * dx + dy * dy + dz * dz);
            let spread = tri_cone.nx * meshlet_cone.nx
                + tri_cone.ny * meshlet_cone.ny
                + tri_cone.nz * meshlet_cone.nz;

            let score = get_meshlet_score(distance, spread, cone_weight, meshlet_expected_radius);

            if priority < best_priority || score < best_score {
                best_triangle = triangle;
                best_priority = priority;
                best_score = score;
            }
        }
    }

    best_triangle
}

#[cfg(feature = "alloc")]
#[allow(clippy::too_many_arguments)]
fn append_seed_triangles(
    seeds_out: &mut [u32],
    meshlet: &Meshlet,
    meshlet_vertices: &[u32],
    indices: &[u32],
    adjacency: &TriangleAdjacency2,
    triangles: &[Cone],
    corner: [f32; 3],
) -> usize {
    let live_triangles = &adjacency.counts;
    let mut best_seeds = [u32::MAX; K_MESHLET_ADD_SEEDS];
    let mut best_live = [u32::MAX; K_MESHLET_ADD_SEEDS];
    let mut best_score = [f32::MAX; K_MESHLET_ADD_SEEDS];

    let vo = meshlet.vertex_offset as usize;
    let vc = meshlet.vertex_count as usize;

    for i in 0..vc {
        let index = meshlet_vertices[vo + i] as usize;
        let start = adjacency.offsets[index] as usize;
        let len = adjacency.counts[index] as usize;

        let mut best_neighbor = u32::MAX;
        let mut best_neighbor_live = u32::MAX;

        for &triangle in &adjacency.data[start..start + len] {
            let tri_base = (triangle as usize) * 3;
            let a = indices[tri_base] as usize;
            let b = indices[tri_base + 1] as usize;
            let c = indices[tri_base + 2] as usize;

            let live = live_triangles[a] + live_triangles[b] + live_triangles[c];
            if live < best_neighbor_live {
                best_neighbor = triangle;
                best_neighbor_live = live;
            }
        }

        if best_neighbor == u32::MAX {
            continue;
        }

        let tri = triangles[best_neighbor as usize];
        let dx = tri.px - corner[0];
        let dy = tri.py - corner[1];
        let dz = tri.pz - corner[2];
        let best_neighbor_score = sqrt_f32(dx * dx + dy * dy + dz * dz);

        for j in 0..K_MESHLET_ADD_SEEDS {
            if best_neighbor_live < best_live[j]
                || (best_neighbor_live == best_live[j] && best_neighbor_score <= best_score[j])
            {
                best_seeds[j] = best_neighbor;
                best_live[j] = best_neighbor_live;
                best_score[j] = best_neighbor_score;
                break;
            }
        }
    }

    let mut seed_count = 0usize;
    for &seed in &best_seeds {
        if seed != u32::MAX {
            seeds_out[seed_count] = seed;
            seed_count += 1;
        }
    }
    seed_count
}

#[cfg(feature = "alloc")]
fn prune_seed_triangles(seeds: &mut [u32], seed_count: usize, emitted_flags: &[u8]) -> usize {
    let mut result = 0usize;
    for i in 0..seed_count {
        let index = seeds[i];
        seeds[result] = index;
        if emitted_flags[index as usize] == 0 {
            result += 1;
        }
    }
    result
}

#[cfg(feature = "alloc")]
fn select_seed_triangle(
    seeds: &[u32],
    indices: &[u32],
    triangles: &[Cone],
    live_triangles: &[u32],
    corner: [f32; 3],
) -> u32 {
    let mut best_seed = u32::MAX;
    let mut best_live = u32::MAX;
    let mut best_score = f32::MAX;

    for &index in seeds {
        let tri_base = (index as usize) * 3;
        let a = indices[tri_base] as usize;
        let b = indices[tri_base + 1] as usize;
        let c = indices[tri_base + 2] as usize;

        let live = live_triangles[a] + live_triangles[b] + live_triangles[c];
        let tri = triangles[index as usize];
        let dx = tri.px - corner[0];
        let dy = tri.py - corner[1];
        let dz = tri.pz - corner[2];
        let score = sqrt_f32(dx * dx + dy * dy + dz * dz);

        if live < best_live || (live == best_live && score < best_score) {
            best_seed = index;
            best_live = live;
            best_score = score;
        }
    }

    best_seed
}

#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Default)]
struct KDNode {
    payload: u32, // f32 bits for branch split, or u32 index for leaf
    axis: u8,     // 3 for leaf, 0..=2 for branch
    children: u32,
}

#[cfg(feature = "alloc")]
impl KDNode {
    #[inline]
    fn split(&self) -> f32 {
        f32::from_bits(self.payload)
    }
}

#[cfg(feature = "alloc")]
#[inline]
fn cone_axis_coord(c: &Cone, axis: usize) -> f32 {
    match axis {
        0 => c.px,
        1 => c.py,
        _ => c.pz,
    }
}

#[cfg(feature = "alloc")]
fn kdtree_partition(indices: &mut [u32], points: &[Cone], axis: usize, pivot: f32) -> usize {
    let mut m = 0usize;
    for i in 0..indices.len() {
        let v = cone_axis_coord(&points[indices[i] as usize], axis);
        indices.swap(m, i);
        if v < pivot {
            m += 1;
        }
    }
    m
}

#[cfg(feature = "alloc")]
fn kdtree_build_leaf(offset: usize, nodes: &mut [KDNode], indices: &[u32]) -> usize {
    let count = indices.len();
    debug_assert!(offset + count <= nodes.len());

    nodes[offset] = KDNode {
        payload: indices[0],
        axis: 3,
        children: count as u32,
    };

    for i in 1..count {
        nodes[offset + i] = KDNode {
            payload: indices[i],
            axis: 3,
            children: u32::MAX >> 2,
        };
    }

    offset + count
}

#[cfg(feature = "alloc")]
fn kdtree_build(
    offset: usize,
    nodes: &mut [KDNode],
    points: &[Cone],
    indices: &mut [u32],
    leaf_size: usize,
    depth: i32,
) -> usize {
    let count = indices.len();
    debug_assert!(count > 0 && offset < nodes.len());

    if count <= leaf_size {
        return kdtree_build_leaf(offset, nodes, indices);
    }

    let mut mean = [0.0f32; 3];
    let mut vars = [0.0f32; 3];
    let mut runc = 1.0f32;

    for &idx in indices.iter() {
        let runs = 1.0 / runc;
        let pt = &points[idx as usize];
        let coords = [pt.px, pt.py, pt.pz];
        for k in 0..3 {
            let delta = coords[k] - mean[k];
            mean[k] += delta * runs;
            vars[k] += delta * (coords[k] - mean[k]);
        }
        runc += 1.0;
    }

    let axis = if vars[0] >= vars[1] && vars[0] >= vars[2] {
        0
    } else if vars[1] >= vars[2] {
        1
    } else {
        2
    };

    let split = mean[axis];
    let middle = kdtree_partition(indices, points, axis, split);

    if middle == 0 || middle == count || depth >= K_MESHLET_MAX_TREE_DEPTH {
        return kdtree_build_leaf(offset, nodes, indices);
    }

    if (middle <= leaf_size / 2 || middle >= count - leaf_size / 2) && count <= leaf_size * 8 {
        return kdtree_build_leaf(offset, nodes, indices);
    }

    let next_offset = kdtree_build(
        offset + 1,
        nodes,
        points,
        &mut indices[..middle],
        leaf_size,
        depth + 1,
    );

    debug_assert!(next_offset - offset > 1);
    nodes[offset] = KDNode {
        payload: split.to_bits(),
        axis: axis as u8,
        children: (next_offset - offset - 1) as u32,
    };

    kdtree_build(
        next_offset,
        nodes,
        points,
        &mut indices[middle..],
        leaf_size,
        depth + 1,
    )
}

#[cfg(feature = "alloc")]
fn kdtree_nearest(
    nodes: &mut [KDNode],
    root: usize,
    points: &[Cone],
    emitted_flags: &[u8],
    position: [f32; 3],
    result: &mut u32,
    limit: &mut f32,
) {
    let node = nodes[root];
    if node.children == 0 {
        return;
    }

    if node.axis == 3 {
        let mut inactive = true;
        for i in 0..node.children as usize {
            let index = nodes[root + i].payload;
            if emitted_flags[index as usize] != 0 {
                continue;
            }
            inactive = false;

            let pt = &points[index as usize];
            let dx = pt.px - position[0];
            let dy = pt.py - position[1];
            let dz = pt.pz - position[2];
            let distance = sqrt_f32(dx * dx + dy * dy + dz * dz);

            if distance < *limit {
                *result = index;
                *limit = distance;
            }
        }
        if inactive {
            nodes[root].children = 0;
        }
    } else {
        let delta = position[node.axis as usize] - node.split();
        let children = node.children as usize;
        let first = if delta <= 0.0 { 0 } else { children };
        let second = first ^ children;

        if (nodes[root + 1 + first].children | nodes[root + 1 + second].children) == 0 {
            nodes[root].children = 0;
        }

        kdtree_nearest(
            nodes,
            root + 1 + first,
            points,
            emitted_flags,
            position,
            result,
            limit,
        );

        if abs_f32(delta) <= *limit {
            kdtree_nearest(
                nodes,
                root + 1 + second,
                points,
                emitted_flags,
                position,
                result,
                limit,
            );
        }
    }
}

#[cfg(feature = "alloc")]
fn validate_meshlet_params(
    index_count: usize,
    max_vertices: usize,
    min_triangles: usize,
    max_triangles: usize,
) -> Result<(), Error> {
    if !index_count.is_multiple_of(3) {
        return Err(Error::InvalidInput("index count must be a multiple of 3"));
    }
    if !(3..=K_MESHLET_MAX_VERTICES).contains(&max_vertices) {
        return Err(Error::InvalidInput("max_vertices must be in 3..=256"));
    }
    if min_triangles < 1 || min_triangles > max_triangles || max_triangles > K_MESHLET_MAX_TRIANGLES
    {
        return Err(Error::InvalidInput(
            "triangle limits must satisfy 1 <= min_triangles <= max_triangles <= 512",
        ));
    }
    Ok(())
}

/// Splits a mesh into flexible-size meshlets between `min_triangles` and `max_triangles`.
#[cfg(feature = "alloc")]
pub fn build_meshlets_flex<T: Index>(
    meshlets: &mut [Meshlet],
    meshlet_vertices: &mut [u32],
    meshlet_triangles: &mut [u8],
    indices: &[T],
    positions: PositionView<'_>,
    max_vertices: usize,
    min_triangles: usize,
    max_triangles: usize,
    cone_weight: f32,
    split_factor: f32,
) -> Result<usize, Error> {
    validate_meshlet_params(indices.len(), max_vertices, min_triangles, max_triangles)?;
    if !(0.0..=1.0).contains(&cone_weight) {
        return Err(Error::InvalidInput("cone_weight must be in 0.0..=1.0"));
    }
    if split_factor.is_nan() || split_factor < 0.0 {
        return Err(Error::InvalidInput("split_factor must be >= 0.0"));
    }

    if indices.is_empty() {
        return Ok(0);
    }

    let vertex_count = positions.vertex_count();
    let mut idx_scratch = VecScratch::new();
    let index_slice = IndexSlice::new(indices, &mut idx_scratch)?;
    let indices_u32 = index_slice.as_slice();

    for &v in indices_u32 {
        if (v as usize) >= vertex_count {
            return Err(Error::InvalidInput("index exceeds vertex_count"));
        }
    }

    let mut adjacency = build_triangle_adjacency(indices_u32, vertex_count);
    let face_count = indices_u32.len() / 3;

    let mut emitted_flags = vec![0u8; face_count];
    let mut triangles = vec![Cone::default(); face_count];
    let mesh_area = compute_triangle_cones(&mut triangles, indices_u32, positions);

    let triangle_area_avg = if face_count == 0 {
        0.0
    } else {
        mesh_area / (face_count as f32) * 0.5
    };
    let meshlet_expected_radius = sqrt_f32(triangle_area_avg * (max_triangles as f32)) * 0.5;

    let mut kdindices: Vec<u32> = (0..face_count as u32).collect();
    let mut nodes = vec![KDNode::default(); face_count * 2];
    kdtree_build(0, &mut nodes, &triangles, &mut kdindices, 8, 0);

    let mut corner = [f32::MAX; 3];
    for tri in triangles.iter() {
        if corner[0] > tri.px {
            corner[0] = tri.px;
        }
        if corner[1] > tri.py {
            corner[1] = tri.py;
        }
        if corner[2] > tri.pz {
            corner[2] = tri.pz;
        }
    }

    let mut used = vec![0i16; vertex_count];
    clear_used(&mut used, indices_u32);

    let mut initial_seed = u32::MAX;
    let mut initial_score = f32::MAX;
    for (i, tri) in triangles.iter().enumerate() {
        let dx = tri.px - corner[0];
        let dy = tri.py - corner[1];
        let dz = tri.pz - corner[2];
        let score = sqrt_f32(dx * dx + dy * dy + dz * dz);
        if initial_seed == u32::MAX || score < initial_score {
            initial_seed = i as u32;
            initial_score = score;
        }
    }

    let mut seeds = [0u32; K_MESHLET_MAX_SEEDS];
    let mut seed_count = 0usize;

    let mut meshlet = Meshlet::default();
    let mut meshlet_offset = 0usize;
    let mut meshlet_cone_acc = Cone::default();

    loop {
        let meshlet_cone = get_meshlet_cone(meshlet_cone_acc, meshlet.triangle_count);

        let mut best_triangle = if meshlet_offset == 0 && meshlet.triangle_count == 0 {
            initial_seed
        } else {
            get_neighbor_triangle(
                &meshlet,
                meshlet_cone,
                meshlet_vertices,
                indices_u32,
                &adjacency,
                &triangles,
                &used,
                meshlet_expected_radius,
                cone_weight,
            )
        };

        let mut split = false;
        if best_triangle == u32::MAX {
            let position = [meshlet_cone.px, meshlet_cone.py, meshlet_cone.pz];
            let mut index = u32::MAX;
            let mut distance = f32::MAX;

            kdtree_nearest(
                &mut nodes,
                0,
                &triangles,
                &emitted_flags,
                position,
                &mut index,
                &mut distance,
            );

            best_triangle = index;
            split = (meshlet.triangle_count as usize) >= min_triangles
                && split_factor > 0.0
                && distance > meshlet_expected_radius * split_factor;
        }

        if best_triangle == u32::MAX {
            break;
        }

        let tri_base = (best_triangle as usize) * 3;
        let best_extra = usize::from(used[indices_u32[tri_base] as usize] < 0)
            + usize::from(used[indices_u32[tri_base + 1] as usize] < 0)
            + usize::from(used[indices_u32[tri_base + 2] as usize] < 0);

        if split
            || (meshlet.vertex_count as usize) + best_extra > max_vertices
            || (meshlet.triangle_count as usize) >= max_triangles
        {
            seed_count = prune_seed_triangles(&mut seeds, seed_count, &emitted_flags);
            seed_count = seed_count.min(K_MESHLET_MAX_SEEDS - K_MESHLET_ADD_SEEDS);
            seed_count += append_seed_triangles(
                &mut seeds[seed_count..],
                &meshlet,
                meshlet_vertices,
                indices_u32,
                &adjacency,
                &triangles,
                corner,
            );

            let best_seed = select_seed_triangle(
                &seeds[..seed_count],
                indices_u32,
                &triangles,
                &adjacency.counts,
                corner,
            );
            if best_seed != u32::MAX {
                best_triangle = best_seed;
            }
        }

        let bt = (best_triangle as usize) * 3;
        let a = indices_u32[bt];
        let b = indices_u32[bt + 1];
        let c = indices_u32[bt + 2];

        if append_meshlet(
            &mut meshlet,
            a,
            b,
            c,
            &mut used,
            meshlets,
            meshlet_vertices,
            meshlet_triangles,
            meshlet_offset,
            max_vertices,
            max_triangles,
            split,
        )? {
            meshlet_offset += 1;
            meshlet_cone_acc = Cone::default();
        }

        for k in 0..3 {
            let index = indices_u32[bt + k] as usize;
            let start = adjacency.offsets[index] as usize;
            let len = adjacency.counts[index] as usize;
            let neighbors = &mut adjacency.data[start..start + len];
            for i in 0..len {
                if neighbors[i] == best_triangle {
                    neighbors[i] = neighbors[len - 1];
                    adjacency.counts[index] -= 1;
                    break;
                }
            }
        }

        let tri_cone = triangles[best_triangle as usize];
        meshlet_cone_acc.px += tri_cone.px;
        meshlet_cone_acc.py += tri_cone.py;
        meshlet_cone_acc.pz += tri_cone.pz;
        meshlet_cone_acc.nx += tri_cone.nx;
        meshlet_cone_acc.ny += tri_cone.ny;
        meshlet_cone_acc.nz += tri_cone.nz;

        debug_assert_eq!(emitted_flags[best_triangle as usize], 0);
        emitted_flags[best_triangle as usize] = 1;
    }

    if meshlet.triangle_count > 0 {
        if meshlet_offset >= meshlets.len() {
            return Err(Error::BufferTooSmall);
        }
        meshlets[meshlet_offset] = meshlet;
        meshlet_offset += 1;
    }

    Ok(meshlet_offset)
}

/// Splits a mesh into meshlets using spatial/cone-weighted clustering.
#[cfg(feature = "alloc")]
pub fn build_meshlets<T: Index>(
    meshlets: &mut [Meshlet],
    meshlet_vertices: &mut [u32],
    meshlet_triangles: &mut [u8],
    indices: &[T],
    positions: PositionView<'_>,
    max_vertices: usize,
    max_triangles: usize,
    cone_weight: f32,
) -> Result<usize, Error> {
    build_meshlets_flex(
        meshlets,
        meshlet_vertices,
        meshlet_triangles,
        indices,
        positions,
        max_vertices,
        max_triangles,
        max_triangles,
        cone_weight,
        0.0,
    )
}

/// Splits a vertex-cache-optimized mesh into meshlets via linear scan.
#[cfg(feature = "alloc")]
pub fn build_meshlets_scan<T: Index>(
    meshlets: &mut [Meshlet],
    meshlet_vertices: &mut [u32],
    meshlet_triangles: &mut [u8],
    indices: &[T],
    vertex_count: usize,
    max_vertices: usize,
    max_triangles: usize,
) -> Result<usize, Error> {
    validate_meshlet_params(indices.len(), max_vertices, max_triangles, max_triangles)?;

    if indices.is_empty() {
        return Ok(0);
    }

    let mut idx_scratch = VecScratch::new();
    let index_slice = IndexSlice::new(indices, &mut idx_scratch)?;
    let indices_u32 = index_slice.as_slice();

    for &v in indices_u32 {
        if (v as usize) >= vertex_count {
            return Err(Error::InvalidInput("index exceeds vertex_count"));
        }
    }

    let mut used = vec![0i16; vertex_count];
    clear_used(&mut used, indices_u32);

    let mut meshlet = Meshlet::default();
    let mut meshlet_offset = 0usize;

    for i in (0..indices_u32.len()).step_by(3) {
        if append_meshlet(
            &mut meshlet,
            indices_u32[i],
            indices_u32[i + 1],
            indices_u32[i + 2],
            &mut used,
            meshlets,
            meshlet_vertices,
            meshlet_triangles,
            meshlet_offset,
            max_vertices,
            max_triangles,
            false,
        )? {
            meshlet_offset += 1;
        }
    }

    if meshlet.triangle_count > 0 {
        if meshlet_offset >= meshlets.len() {
            return Err(Error::BufferTooSmall);
        }
        meshlets[meshlet_offset] = meshlet;
        meshlet_offset += 1;
    }

    Ok(meshlet_offset)
}

// -----------------------------------------------------------------------------
// Raytracing BVH/SAH Spatial Builder (build_meshlets_spatial)
// -----------------------------------------------------------------------------

#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Default)]
struct BVHBox {
    min: [f32; 3],
    max: [f32; 3],
}

#[cfg(feature = "alloc")]
fn box_merge(accum: &mut BVHBox, other: &BVHBox) -> f32 {
    for k in 0..3 {
        if other.min[k] < accum.min[k] {
            accum.min[k] = other.min[k];
        }
        if other.max[k] > accum.max[k] {
            accum.max[k] = other.max[k];
        }
    }
    let sx = accum.max[0] - accum.min[0];
    let sy = accum.max[1] - accum.min[1];
    let sz = accum.max[2] - accum.min[2];
    sx * sy + sy * sz + sz * sx
}

#[cfg(feature = "alloc")]
#[inline]
fn radix_float(v: u32) -> u32 {
    let mask = ((v as i32) >> 31) as u32 | 0x8000_0000;
    v ^ mask
}

#[cfg(feature = "alloc")]
fn compute_bvh_histogram(data: &[f32]) -> [[u32; 3]; 1024] {
    let mut hist = [[0u32; 3]; 1024];

    for &f in data {
        let id = radix_float(f.to_bits()) as usize;
        hist[(id >> 2) & 1023][0] += 1;
        hist[(id >> 12) & 1023][1] += 1;
        hist[(id >> 22) & 1023][2] += 1;
    }

    let (mut sum0, mut sum1, mut sum2) = (0u32, 0u32, 0u32);
    for entry in &mut hist {
        let (hx, hy, hz) = (entry[0], entry[1], entry[2]);
        entry[0] = sum0;
        entry[1] = sum1;
        entry[2] = sum2;
        sum0 += hx;
        sum1 += hy;
        sum2 += hz;
    }

    hist
}

#[cfg(feature = "alloc")]
fn bvh_radix_pass(
    destination: &mut [u32],
    source: &[u32],
    keys: &[f32],
    hist: &mut [[u32; 3]; 1024],
    pass: usize,
) {
    let bitoff = pass * 10 + 2;
    for &src in source {
        let id = ((radix_float(keys[src as usize].to_bits()) >> bitoff) & 1023) as usize;
        destination[hist[id][pass] as usize] = src;
        hist[id][pass] += 1;
    }
}

#[cfg(feature = "alloc")]
fn bvh_prepare(
    boxes: &mut [BVHBox],
    centroids: &mut [f32],
    indices: &[u32],
    positions: PositionView<'_>,
) {
    let face_count = indices.len() / 3;
    for i in 0..face_count {
        let va = read_pos(positions, indices[i * 3] as usize);
        let vb = read_pos(positions, indices[i * 3 + 1] as usize);
        let vc = read_pos(positions, indices[i * 3 + 2] as usize);

        let b = &mut boxes[i];
        for k in 0..3 {
            b.min[k] = va[k].min(vb[k]).min(vc[k]);
            b.max[k] = va[k].max(vb[k]).max(vc[k]);
            centroids[i + face_count * k] = (b.min[k] + b.max[k]) / 2.0;
        }
    }
}

#[cfg(feature = "alloc")]
fn bvh_count_vertices(
    order: &[u32],
    used: &mut [i16],
    indices: &[u32],
    mut out: Option<&mut [u32]>,
) -> usize {
    let mut used_vertices = 0usize;
    for (i, &index) in order.iter().enumerate() {
        let base = (index as usize) * 3;
        let a = indices[base] as usize;
        let b = indices[base + 1] as usize;
        let c = indices[base + 2] as usize;

        used_vertices +=
            usize::from(used[a] < 0) + usize::from(used[b] < 0) + usize::from(used[c] < 0);
        used[a] = 1;
        used[b] = 1;
        used[c] = 1;

        if let Some(ref mut out_slice) = out {
            out_slice[i] = used_vertices as u32;
        }
    }

    for &index in order {
        let base = (index as usize) * 3;
        used[indices[base] as usize] = -1;
        used[indices[base + 1] as usize] = -1;
        used[indices[base + 2] as usize] = -1;
    }

    used_vertices
}

#[cfg(feature = "alloc")]
fn bvh_pack_leaf(boundary: &mut [u8]) {
    debug_assert!(!boundary.is_empty());
    boundary[0] = 1;
    boundary[1..].fill(0);
}

#[cfg(feature = "alloc")]
fn bvh_pack_tail(
    boundary: &mut [u8],
    order: &[u32],
    used: &mut [i16],
    indices: &[u32],
    max_vertices: usize,
    max_triangles: usize,
) {
    let count = order.len();
    let mut i = 0usize;
    while i < count {
        let chunk = if i + max_triangles <= count {
            max_triangles
        } else {
            count - i
        };

        if bvh_count_vertices(&order[i..i + chunk], used, indices, None) <= max_vertices {
            bvh_pack_leaf(&mut boundary[i..i + chunk]);
            i += chunk;
            continue;
        }

        let small = max_vertices / 3;
        debug_assert!(chunk > small);
        bvh_pack_leaf(&mut boundary[i..i + small]);
        i += small;
    }
}

#[cfg(feature = "alloc")]
#[inline]
fn bvh_divisible(count: usize, min: usize, max: usize) -> bool {
    if min * 2 <= max {
        count >= min
    } else {
        count % min <= (count / min) * (max - min)
    }
}

#[cfg(feature = "alloc")]
fn bvh_compute_area(areas: &mut [f32], boxes: &[BVHBox], order: &[u32]) {
    let count = order.len();
    let mut accuml = BVHBox {
        min: [f32::MAX; 3],
        max: [-f32::MAX; 3],
    };
    let mut accumr = accuml;

    for i in 0..count {
        let larea = box_merge(&mut accuml, &boxes[order[i] as usize]);
        let rarea = box_merge(&mut accumr, &boxes[order[count - 1 - i] as usize]);
        areas[i] = larea;
        areas[i + count] = rarea;
    }
}

#[cfg(feature = "alloc")]
#[allow(clippy::too_many_arguments)]
fn bvh_pivot(
    areas: &[f32],
    vertices: Option<&[u32]>,
    count: usize,
    step: usize,
    min: usize,
    max: usize,
    fill: f32,
    maxfill: usize,
) -> (usize, f32) {
    let aligned = count >= min * 2 && bvh_divisible(count, min, max);
    let end = if aligned { count - min } else { count - 1 };
    let rmaxfill = 1.0f32 / (maxfill as i32 as f32);

    let mut bestsplit = 0usize;
    let mut bestcost = f32::MAX;

    let mut i = min - 1;
    while i < end {
        let lsplit = i + 1;
        let rsplit = count - (i + 1);

        if !bvh_divisible(lsplit, min, max) || (aligned && !bvh_divisible(rsplit, min, max)) {
            i += step;
            continue;
        }

        let larea = areas[i];
        let rarea = areas[(count - 1 - (i + 1)) + count];
        let mut cost = larea * (lsplit as i32 as f32) + rarea * (rsplit as i32 as f32);

        if cost > bestcost {
            i += step;
            continue;
        }

        let lfill = vertices.map_or(lsplit, |v| v[i] as usize);
        let rfill = vertices.map_or(rsplit, |v| v[i] as usize);

        let lrest = (((lfill + maxfill - 1) as i32 as f32 * rmaxfill) as i32) * (maxfill as i32)
            - (lfill as i32);
        let rrest = (((rfill + maxfill - 1) as i32 as f32 * rmaxfill) as i32) * (maxfill as i32)
            - (rfill as i32);

        cost += fill * ((lrest as f32) * larea + (rrest as f32) * rarea);

        if cost < bestcost {
            bestcost = cost;
            bestsplit = i + 1;
        }

        i += step;
    }

    (bestsplit, bestcost)
}

#[cfg(feature = "alloc")]
fn bvh_partition(target: &mut [u32], order: &[u32], sides: &[u8], split: usize) {
    let count = order.len();
    let mut l = 0usize;
    let mut r = split;

    for &idx in order {
        let side = sides[idx as usize] as usize;
        target[if side != 0 { r } else { l }] = idx;
        l += 1 - side;
        r += side;
    }

    debug_assert_eq!(l, split);
    debug_assert_eq!(r, count);
}

#[cfg(feature = "alloc")]
struct BvhScratch {
    areas: Vec<f32>,
    vertices: Vec<u32>,
    sides: Vec<u8>,
    temp: Vec<u32>,
}

#[cfg(feature = "alloc")]
#[allow(clippy::too_many_arguments)]
fn bvh_split(
    boxes: &[BVHBox],
    orderx: &mut [u32],
    ordery: &mut [u32],
    orderz: &mut [u32],
    boundary: &mut [u8],
    depth: i32,
    scratch: &mut BvhScratch,
    used: &mut [i16],
    indices: &[u32],
    max_vertices: usize,
    min_triangles: usize,
    max_triangles: usize,
    fill_weight: f32,
) {
    let count = orderx.len();
    if count <= max_triangles && bvh_count_vertices(orderx, used, indices, None) <= max_vertices {
        bvh_pack_leaf(boundary);
        return;
    }

    let step = if min_triangles == max_triangles && count > max_triangles {
        max_triangles
    } else {
        1
    };
    let mint = if count <= max_triangles && max_vertices / 3 < min_triangles {
        max_vertices / 3
    } else {
        min_triangles
    };
    let maxfill = if count <= max_triangles {
        max_vertices
    } else {
        max_triangles
    };

    let mut bestk: i32 = -1;
    let mut bestsplit = 0usize;
    let mut bestcost = f32::MAX;

    let mut axes = [orderx, ordery, orderz];
    for (k, axis_order) in axes.iter().enumerate() {
        let areas = &mut scratch.areas[..count * 2];
        bvh_compute_area(areas, boxes, axis_order);

        let verts = if count <= max_triangles {
            let vslice = &mut scratch.vertices[..count];
            bvh_count_vertices(axis_order, used, indices, Some(vslice));
            Some(&*vslice)
        } else {
            None
        };

        let (axissplit, axiscost) = bvh_pivot(
            areas,
            verts,
            count,
            step,
            mint,
            max_triangles,
            fill_weight,
            maxfill,
        );

        if axissplit != 0 && axiscost < bestcost {
            bestk = k as i32;
            bestcost = axiscost;
            bestsplit = axissplit;
        }
    }

    if bestk < 0 || depth >= K_MESHLET_MAX_TREE_DEPTH {
        bvh_pack_tail(
            boundary,
            axes[0],
            used,
            indices,
            max_vertices,
            max_triangles,
        );
        return;
    }

    let bk = bestk as usize;
    for &idx in &axes[bk][..bestsplit] {
        scratch.sides[idx as usize] = 0;
    }
    for &idx in &axes[bk][bestsplit..count] {
        scratch.sides[idx as usize] = 1;
    }

    for (k, axis_order) in axes.iter_mut().enumerate() {
        if k == bk {
            continue;
        }
        scratch.temp[..count].copy_from_slice(axis_order);
        bvh_partition(
            axis_order,
            &scratch.temp[..count],
            &scratch.sides,
            bestsplit,
        );
    }

    let [ox, oy, oz] = axes;
    let (ox_l, ox_r) = ox.split_at_mut(bestsplit);
    let (oy_l, oy_r) = oy.split_at_mut(bestsplit);
    let (oz_l, oz_r) = oz.split_at_mut(bestsplit);
    let (b_l, b_r) = boundary.split_at_mut(bestsplit);

    bvh_split(
        boxes,
        ox_l,
        oy_l,
        oz_l,
        b_l,
        depth + 1,
        scratch,
        used,
        indices,
        max_vertices,
        min_triangles,
        max_triangles,
        fill_weight,
    );
    bvh_split(
        boxes,
        ox_r,
        oy_r,
        oz_r,
        b_r,
        depth + 1,
        scratch,
        used,
        indices,
        max_vertices,
        min_triangles,
        max_triangles,
        fill_weight,
    );
}

/// Splits a mesh into meshlets optimized for raytracing BVH quality.
#[cfg(feature = "alloc")]
pub fn build_meshlets_spatial<T: Index>(
    meshlets: &mut [Meshlet],
    meshlet_vertices: &mut [u32],
    meshlet_triangles: &mut [u8],
    indices: &[T],
    positions: PositionView<'_>,
    max_vertices: usize,
    min_triangles: usize,
    max_triangles: usize,
    fill_weight: f32,
) -> Result<usize, Error> {
    validate_meshlet_params(indices.len(), max_vertices, min_triangles, max_triangles)?;
    if fill_weight.is_nan() || fill_weight < 0.0 {
        return Err(Error::InvalidInput("fill_weight must be >= 0.0"));
    }

    if indices.is_empty() {
        return Ok(0);
    }

    let vertex_count = positions.vertex_count();
    let mut idx_scratch = VecScratch::new();
    let index_slice = IndexSlice::new(indices, &mut idx_scratch)?;
    let indices_u32 = index_slice.as_slice();

    for &v in indices_u32 {
        if (v as usize) >= vertex_count {
            return Err(Error::InvalidInput("index exceeds vertex_count"));
        }
    }

    let face_count = indices_u32.len() / 3;

    let mut boxes = vec![BVHBox::default(); face_count];
    let mut centroids = vec![0.0f32; face_count * 3];
    bvh_prepare(&mut boxes, &mut centroids, indices_u32, positions);

    let mut axes = vec![0u32; face_count * 3];
    let mut temp = vec![0u32; face_count];

    for k in 0..3 {
        let keys = &centroids[k * face_count..(k + 1) * face_count];
        let mut hist = compute_bvh_histogram(keys);
        for (i, slot) in temp.iter_mut().enumerate() {
            *slot = i as u32;
        }
        let order = &mut axes[k * face_count..(k + 1) * face_count];
        bvh_radix_pass(order, &temp, keys, &mut hist, 0);
        bvh_radix_pass(&mut temp, order, keys, &mut hist, 1);
        bvh_radix_pass(order, &temp, keys, &mut hist, 2);
    }

    drop(temp);
    drop(centroids);

    let mut used = vec![0i16; vertex_count];
    clear_used(&mut used, indices_u32);

    let mut boundary = vec![0u8; face_count];

    let (axes_x, axes_yz) = axes.split_at_mut(face_count);
    let (axes_y, axes_z) = axes_yz.split_at_mut(face_count);

    let mut bvh_scratch = BvhScratch {
        areas: vec![0.0f32; face_count * 2],
        vertices: vec![0u32; face_count],
        sides: vec![0u8; face_count],
        temp: vec![0u32; face_count],
    };

    bvh_split(
        &boxes,
        axes_x,
        axes_y,
        axes_z,
        &mut boundary,
        0,
        &mut bvh_scratch,
        &mut used,
        indices_u32,
        max_vertices,
        min_triangles,
        max_triangles,
        fill_weight,
    );

    let meshlet_count: usize = boundary.iter().map(|&b| b as usize).sum();
    let meshlet_bound = build_meshlets_bound(indices_u32.len(), max_vertices, min_triangles);

    let mut meshlet = Meshlet::default();
    let mut meshlet_offset = 0usize;
    let mut meshlet_pending = meshlet_count;

    for i in 0..face_count {
        let bflag = boundary[i];
        debug_assert!(bflag <= 1);
        let mut split = i > 0 && bflag == 1;

        if split
            && meshlet_count > meshlet_bound
            && meshlet_offset + meshlet_pending >= meshlet_bound
        {
            split = false;
        }

        let index = axes_x[i] as usize;
        let a = indices_u32[index * 3];
        let b = indices_u32[index * 3 + 1];
        let c = indices_u32[index * 3 + 2];

        if append_meshlet(
            &mut meshlet,
            a,
            b,
            c,
            &mut used,
            meshlets,
            meshlet_vertices,
            meshlet_triangles,
            meshlet_offset,
            max_vertices,
            max_triangles,
            split,
        )? {
            meshlet_offset += 1;
        }
        meshlet_pending -= bflag as usize;
    }

    if meshlet.triangle_count > 0 {
        if meshlet_offset >= meshlets.len() {
            return Err(Error::BufferTooSmall);
        }
        meshlets[meshlet_offset] = meshlet;
        meshlet_offset += 1;
    }

    debug_assert!(meshlet_offset <= meshlet_bound);
    Ok(meshlet_offset)
}
