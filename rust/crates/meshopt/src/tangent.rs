//! Tangent space and experimental normal generators.

use alloc::vec;
use bitflags::bitflags;

use crate::index::Index;
use crate::stream::PositionView;
use crate::Error;

bitflags! {
    /// Tangent generation options mirroring `meshopt_Tangent*`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct TangentOptions: u32 {
        /// Produce tangents compatible with MikkTSpace weighting and fallbacks.
        const COMPATIBLE = 1 << 0;
        /// Output zero tangents for vertices only connected to degenerate triangles.
        const ZERO_FALLBACK = 1 << 1;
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

#[cfg(feature = "experimental")]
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
        if x.is_nan() || x.abs() >= 8_388_608.0 {
            return x;
        }
        let i = x as i32;
        let fi = i as f32;
        if x > fi {
            fi + 1.0
        } else {
            fi
        }
    }
}

#[cfg(feature = "experimental")]
#[inline]
fn cos_f32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.cos()
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::cosf(x)
    }
    #[cfg(all(not(feature = "std"), not(feature = "libm")))]
    {
        use core::f32::consts::{FRAC_PI_2, PI};
        let mut t = x.abs();
        if t > PI {
            t %= 2.0 * PI;
            if t > PI {
                t = 2.0 * PI - t;
            }
        }
        let sign = if t > FRAC_PI_2 {
            t = PI - t;
            -1.0
        } else {
            1.0
        };
        let t2 = t * t;
        sign * (1.0 + t2 * (-0.5 + t2 * (1.0 / 24.0 + t2 * (-1.0 / 720.0 + t2 / 40320.0))))
    }
}

#[inline]
fn read_f32_3(bytes: &[u8], stride: usize, index: usize) -> [f32; 3] {
    let off = index * stride;
    [
        f32::from_ne_bytes(bytes[off..off + 4].try_into().unwrap()),
        f32::from_ne_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
        f32::from_ne_bytes(bytes[off + 8..off + 12].try_into().unwrap()),
    ]
}

#[inline]
fn read_f32_2(bytes: &[u8], stride: usize, index: usize) -> [f32; 2] {
    let off = index * stride;
    [
        f32::from_ne_bytes(bytes[off..off + 4].try_into().unwrap()),
        f32::from_ne_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
    ]
}

#[inline]
fn read_u32_3(bytes: &[u8], stride: usize, index: usize) -> [u32; 3] {
    let off = index * stride;
    [
        u32::from_ne_bytes(bytes[off..off + 4].try_into().unwrap()),
        u32::from_ne_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
        u32::from_ne_bytes(bytes[off + 8..off + 12].try_into().unwrap()),
    ]
}

#[inline]
fn read_u32_2(bytes: &[u8], stride: usize, index: usize) -> [u32; 2] {
    let off = index * stride;
    [
        u32::from_ne_bytes(bytes[off..off + 4].try_into().unwrap()),
        u32::from_ne_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
    ]
}

#[derive(Clone, Copy, Default)]
struct Tangent {
    x: f32,
    y: f32,
    z: f32,
    w: f32,
}

#[cfg(feature = "experimental")]
#[derive(Clone, Copy, Default)]
struct Normal {
    x: f32,
    y: f32,
    z: f32,
    id: i32,
}

fn compute_face_tangents<T: Index>(
    result: &mut [Tangent],
    indices: Option<&[T]>,
    positions: PositionView<'_>,
    vertex_uvs: &[u8],
    vertex_uvs_stride: usize,
) {
    let pos_bytes = positions.as_bytes();
    let pos_stride = positions.stride();

    for (i, out) in result.iter_mut().enumerate() {
        let (a, b, c) = match indices {
            Some(idx) => (
                idx[i * 3].to_u32() as usize,
                idx[i * 3 + 1].to_u32() as usize,
                idx[i * 3 + 2].to_u32() as usize,
            ),
            None => (i * 3, i * 3 + 1, i * 3 + 2),
        };

        let pa = read_f32_3(pos_bytes, pos_stride, a);
        let pb = read_f32_3(pos_bytes, pos_stride, b);
        let pc = read_f32_3(pos_bytes, pos_stride, c);

        let ta = read_f32_2(vertex_uvs, vertex_uvs_stride, a);
        let tb = read_f32_2(vertex_uvs, vertex_uvs_stride, b);
        let tc = read_f32_2(vertex_uvs, vertex_uvs_stride, c);

        let dp1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let dp2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let dt1 = [tb[0] - ta[0], tb[1] - ta[1]];
        let dt2 = [tc[0] - ta[0], tc[1] - ta[1]];

        let rx = dt2[1] * dp1[0] - dt1[1] * dp2[0];
        let ry = dt2[1] * dp1[1] - dt1[1] * dp2[1];
        let rz = dt2[1] * dp1[2] - dt1[1] * dp2[2];

        let det = dt1[0] * dt2[1] - dt1[1] * dt2[0];
        let mut rw = if det == 0.0 {
            0.0
        } else if det > 0.0 {
            1.0
        } else {
            -1.0
        };

        if pa == pb || pa == pc || pb == pc {
            rw = 0.0;
        }

        let rl = sqrt_f32(rx * rx + ry * ry + rz * rz);
        let rs = if rl != 0.0 { rw / rl } else { 0.0 };

        *out = Tangent {
            x: rx * rs,
            y: ry * rs,
            z: rz * rs,
            w: rw,
        };
    }
}

#[cfg(feature = "experimental")]
fn compute_face_normals<T: Index>(
    result: &mut [Normal],
    indices: Option<&[T]>,
    positions: PositionView<'_>,
) {
    let pos_bytes = positions.as_bytes();
    let pos_stride = positions.stride();

    for (i, out) in result.iter_mut().enumerate() {
        let (a, b, c) = match indices {
            Some(idx) => (
                idx[i * 3].to_u32() as usize,
                idx[i * 3 + 1].to_u32() as usize,
                idx[i * 3 + 2].to_u32() as usize,
            ),
            None => (i * 3, i * 3 + 1, i * 3 + 2),
        };

        let pa = read_f32_3(pos_bytes, pos_stride, a);
        let pb = read_f32_3(pos_bytes, pos_stride, b);
        let pc = read_f32_3(pos_bytes, pos_stride, c);

        let dp1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let dp2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];

        let nx = dp1[1] * dp2[2] - dp1[2] * dp2[1];
        let ny = dp1[2] * dp2[0] - dp1[0] * dp2[2];
        let nz = dp1[0] * dp2[1] - dp1[1] * dp2[0];

        let nl = sqrt_f32(nx * nx + ny * ny + nz * nz);
        let ns = if nl != 0.0 { 1.0 / nl } else { 0.0 };

        *out = Normal {
            x: nx * ns,
            y: ny * ns,
            z: nz * ns,
            id: i32::from(nl != 0.0),
        };
    }
}

#[inline]
fn hash_buckets(count: usize) -> usize {
    let mut buckets = 1usize;
    while buckets < count + count / 4 {
        buckets *= 2;
    }
    buckets
}

#[allow(clippy::too_many_arguments)]
fn build_vertex_remap<const POSITION_ONLY: bool>(
    remap: &mut [u32],
    vertex_count: usize,
    positions: PositionView<'_>,
    vertex_normals: &[u8],
    vertex_normals_stride: usize,
    vertex_uvs: &[u8],
    vertex_uvs_stride: usize,
) {
    let pos_bytes = positions.as_bytes();
    let pos_stride = positions.stride();

    let table_size = hash_buckets(vertex_count);
    let mut table = vec![u32::MAX; table_size];
    let hashmod = table_size - 1;

    let hash_vertex = |index: usize| -> usize {
        let p = read_u32_3(pos_bytes, pos_stride, index);
        let mut x = if p[0] == 0x8000_0000 { 0 } else { p[0] };
        let mut y = if p[1] == 0x8000_0000 { 0 } else { p[1] };
        let mut z = if p[2] == 0x8000_0000 { 0 } else { p[2] };

        x ^= x >> 17;
        y ^= y >> 17;
        z ^= z >> 17;

        if POSITION_ONLY {
            return (x.wrapping_mul(73_856_093)
                ^ y.wrapping_mul(19_349_663)
                ^ z.wrapping_mul(83_492_791)) as usize;
        }

        let n = read_u32_3(vertex_normals, vertex_normals_stride, index);
        let t = read_u32_2(vertex_uvs, vertex_uvs_stride, index);

        x ^= if n[0] == 0x8000_0000 { 0 } else { n[0] >> 15 };
        y ^= if n[1] == 0x8000_0000 { 0 } else { n[1] >> 15 };
        z ^= if n[2] == 0x8000_0000 { 0 } else { n[2] >> 15 };

        let mut w = (t[0] ^ t[1]) & 0x7fff_ffff;
        w ^= w >> 13;

        (x.wrapping_mul(73_856_093)
            ^ y.wrapping_mul(19_349_663)
            ^ z.wrapping_mul(83_492_791)
            ^ w.wrapping_mul(50_331_653)) as usize
    };

    let equal_vertex = |lhs: usize, rhs: usize| -> bool {
        let lp = read_f32_3(pos_bytes, pos_stride, lhs);
        let rp = read_f32_3(pos_bytes, pos_stride, rhs);
        if lp != rp {
            return false;
        }
        if POSITION_ONLY {
            return true;
        }
        let ln = read_f32_3(vertex_normals, vertex_normals_stride, lhs);
        let rn = read_f32_3(vertex_normals, vertex_normals_stride, rhs);
        let lt = read_f32_2(vertex_uvs, vertex_uvs_stride, lhs);
        let rt = read_f32_2(vertex_uvs, vertex_uvs_stride, rhs);
        ln == rn && lt == rt
    };

    for (i, remap_slot) in remap.iter_mut().enumerate().take(vertex_count) {
        let mut bucket = hash_vertex(i) & hashmod;
        for probe in 0..=hashmod {
            let item = table[bucket];
            if item == u32::MAX {
                table[bucket] = i as u32;
                *remap_slot = i as u32;
                break;
            }
            if equal_vertex(item as usize, i) {
                *remap_slot = item;
                break;
            }
            bucket = (bucket + probe + 1) & hashmod;
        }
    }
}

struct CornerAdjacency {
    offsets: alloc::vec::Vec<u32>,
    data: alloc::vec::Vec<u32>,
}

fn build_corner_adjacency<T: Index>(
    indices: Option<&[T]>,
    index_count: usize,
    remap: &[u32],
    vertex_count: usize,
) -> CornerAdjacency {
    let mut offsets = vec![0u32; vertex_count + 1];
    let mut data = vec![0u32; index_count];
    let face_count = index_count / 3;

    for i in 0..index_count {
        let v = match indices {
            Some(idx) => remap[idx[i].to_u32() as usize],
            None => remap[i],
        } as usize;
        offsets[v + 1] += 1;
    }

    let mut offset = 0u32;
    for off in offsets[1..].iter_mut() {
        let count = *off;
        *off = offset;
        offset += count;
    }

    for i in 0..face_count {
        for k in 0..3 {
            let v = match indices {
                Some(idx) => remap[idx[i * 3 + k].to_u32() as usize],
                None => remap[i * 3 + k],
            } as usize;
            let dst = offsets[v + 1] as usize;
            offsets[v + 1] += 1;
            data[dst] = ((i as u32) << 2) | (k as u32);
        }
    }

    offsets[0] = 0;
    CornerAdjacency { offsets, data }
}

#[inline]
fn follow2(parents: &mut [u32], mut index: u32) -> u32 {
    while index != parents[index as usize] {
        let parent = parents[index as usize];
        parents[index as usize] = parents[parent as usize];
        index = parent;
    }
    index
}

fn merge_tangent_groups<T: Index>(
    groups: &mut [u32],
    facegroups: &mut [u32],
    facesign: &mut [u8],
    data: &[u32],
    indices: Option<&[T]>,
    remap: &[u32],
) {
    const NEXT: [usize; 4] = [1, 2, 0, 1];
    let count = data.len();

    for i in 0..count {
        let ti = (data[i] >> 2) as usize;
        let ci_corner = (data[i] & 3) as usize;
        let cib = ti * 3 + NEXT[ci_corner];
        let cic = ti * 3 + NEXT[ci_corner + 1];

        let nib = match indices {
            Some(idx) => remap[idx[cib].to_u32() as usize],
            None => remap[cib],
        };
        let nic = match indices {
            Some(idx) => remap[idx[cic].to_u32() as usize],
            None => remap[cic],
        };

        for &dj in &data[(i + 1)..count] {
            let tj = (dj >> 2) as usize;
            let cj_corner = (dj & 3) as usize;
            let cjb = tj * 3 + NEXT[cj_corner];
            let cjc = tj * 3 + NEXT[cj_corner + 1];

            let njb = match indices {
                Some(idx) => remap[idx[cjb].to_u32() as usize],
                None => remap[cjb],
            };
            let njc = match indices {
                Some(idx) => remap[idx[cjc].to_u32() as usize],
                None => remap[cjc],
            };

            if (njb == nic || njc == nib) && (facesign[ti] | facesign[tj]) != 3 {
                if (facesign[ti] & facesign[tj]) == 0 {
                    let gti = follow2(facegroups, ti as u32) as usize;
                    let gtj = follow2(facegroups, tj as u32) as usize;

                    if gti != gtj {
                        if (facesign[gti] | facesign[gtj]) == 3 {
                            continue;
                        }
                        facegroups[gtj] = gti as u32;
                        facesign[gti] |= facesign[gtj];
                    }
                }

                let gi = follow2(groups, (ti * 3 + ci_corner) as u32);
                let gj = follow2(groups, (tj * 3 + cj_corner) as u32);
                if gi != gj {
                    groups[gj as usize] = gi;
                }
            }
        }
    }
}

#[cfg(feature = "experimental")]
fn merge_normal_groups<T: Index>(
    groups: &mut [u32],
    data: &[u32],
    indices: Option<&[T]>,
    remap: &[u32],
    face_normals: &[Normal],
    crease_cutoff: f32,
) {
    const NEXT: [usize; 4] = [1, 2, 0, 1];
    let count = data.len();

    for i in 0..count {
        let ti = (data[i] >> 2) as usize;
        let ci_corner = (data[i] & 3) as usize;
        let ci = ti * 3 + ci_corner;
        let cib = ti * 3 + NEXT[ci_corner];
        let cic = ti * 3 + NEXT[ci_corner + 1];

        let nib = match indices {
            Some(idx) => remap[idx[cib].to_u32() as usize],
            None => remap[cib],
        };
        let nic = match indices {
            Some(idx) => remap[idx[cic].to_u32() as usize],
            None => remap[cic],
        };
        let fi = face_normals[ti];

        for &dj in &data[(i + 1)..count] {
            let tj = (dj >> 2) as usize;
            let cj_corner = (dj & 3) as usize;
            let cj = tj * 3 + cj_corner;
            let cjb = tj * 3 + NEXT[cj_corner];
            let cjc = tj * 3 + NEXT[cj_corner + 1];

            let njb = match indices {
                Some(idx) => remap[idx[cjb].to_u32() as usize],
                None => remap[cjb],
            };
            let njc = match indices {
                Some(idx) => remap[idx[cjc].to_u32() as usize],
                None => remap[cjc],
            };
            let fj = face_normals[tj];

            if (njb == nic || njc == nib)
                && fi.x * fj.x + fi.y * fj.y + fi.z * fj.z > crease_cutoff
                && fi.id == fj.id
                && fi.id != 0
            {
                let gi = follow2(groups, ci as u32);
                let gj = follow2(groups, cj as u32);
                if gi != gj {
                    groups[gj as usize] = gi;
                }
            } else if (njb == nic || njc == nib) && (fi.id == 0) != (fj.id == 0) {
                let cd = if fi.id != 0 { cj } else { ci };
                let cn = if fi.id != 0 { ci } else { cj };
                if groups[cd] == cd as u32 {
                    groups[cd] = follow2(groups, cn as u32);
                }
            }
        }
    }
}

#[inline]
fn optacos(x: f32) -> f32 {
    let ax = x.abs().min(1.0);
    let r = (1.570_337 + ax * (-0.205_397_2 + ax * 0.051_477_86)) * sqrt_f32(1.0 - ax);
    if x < 0.0 {
        core::f32::consts::PI - r
    } else {
        r
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_tangents<T: Index>(
    result: &mut [f32],
    groups: &[u32],
    indices: Option<&[T]>,
    index_count: usize,
    face_tangents: &[Tangent],
    positions: PositionView<'_>,
    vertex_normals: &[u8],
    vertex_normals_stride: usize,
    options: TangentOptions,
) {
    const NEXT: [usize; 4] = [1, 2, 0, 1];
    let pos_bytes = positions.as_bytes();
    let pos_stride = positions.stride();
    let face_count = index_count / 3;

    for (i, &t) in face_tangents.iter().enumerate().take(face_count) {
        if t.w == 0.0 {
            continue;
        }

        for k in 0..3 {
            let grp = groups[i * 3 + k] as usize;
            let (a, b, c) = match indices {
                Some(idx) => (
                    idx[i * 3 + k].to_u32() as usize,
                    idx[i * 3 + NEXT[k]].to_u32() as usize,
                    idx[i * 3 + NEXT[k + 1]].to_u32() as usize,
                ),
                None => (i * 3 + k, i * 3 + NEXT[k], i * 3 + NEXT[k + 1]),
            };

            let pa = read_f32_3(pos_bytes, pos_stride, a);
            let pb = read_f32_3(pos_bytes, pos_stride, b);
            let pc = read_f32_3(pos_bytes, pos_stride, c);
            let n = read_f32_3(vertex_normals, vertex_normals_stride, a);

            let sd = t.x * n[0] + t.y * n[1] + t.z * n[2];
            let sx = t.x - n[0] * sd;
            let sy = t.y - n[1] * sd;
            let sz = t.z - n[2] * sd;
            let sl = sqrt_f32(sx * sx + sy * sy + sz * sz);

            let mut dp1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
            let mut dp2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];

            let dp1d = dp1[0] * n[0] + dp1[1] * n[1] + dp1[2] * n[2];
            let dp2d = dp2[0] * n[0] + dp2[1] * n[1] + dp2[2] * n[2];

            dp1[0] -= n[0] * dp1d;
            dp1[1] -= n[1] * dp1d;
            dp1[2] -= n[2] * dp1d;
            dp2[0] -= n[0] * dp2d;
            dp2[1] -= n[1] * dp2d;
            dp2[2] -= n[2] * dp2d;

            let dp1l = dp1[0] * dp1[0] + dp1[1] * dp1[1] + dp1[2] * dp1[2];
            let dp2l = dp2[0] * dp2[0] + dp2[1] * dp2[1] + dp2[2] * dp2[2];
            let dpl = sqrt_f32(dp1l * dp2l);

            let cosa =
                (dp1[0] * dp2[0] + dp1[1] * dp2[1] + dp1[2] * dp2[2]) * if dpl == 0.0 { 0.0 } else { 1.0 / dpl };
            let angle = optacos(cosa);

            let mut w = angle * if sl == 0.0 { 0.0 } else { 1.0 / sl };
            if !options.contains(TangentOptions::COMPATIBLE) {
                w *= dpl;
            }

            result[grp * 4] += sx * w;
            result[grp * 4 + 1] += sy * w;
            result[grp * 4 + 2] += sz * w;
        }
    }
}

#[cfg(feature = "experimental")]
fn accumulate_normals<T: Index>(
    result: &mut [f32],
    groups: &[u32],
    indices: Option<&[T]>,
    index_count: usize,
    face_normals: &[Normal],
    positions: PositionView<'_>,
) {
    const NEXT: [usize; 4] = [1, 2, 0, 1];
    let pos_bytes = positions.as_bytes();
    let pos_stride = positions.stride();
    let face_count = index_count / 3;

    for (i, &n) in face_normals.iter().enumerate().take(face_count) {
        for k in 0..3 {
            let grp = groups[i * 3 + k] as usize;
            let (a, b, c) = match indices {
                Some(idx) => (
                    idx[i * 3 + k].to_u32() as usize,
                    idx[i * 3 + NEXT[k]].to_u32() as usize,
                    idx[i * 3 + NEXT[k + 1]].to_u32() as usize,
                ),
                None => (i * 3 + k, i * 3 + NEXT[k], i * 3 + NEXT[k + 1]),
            };

            let pa = read_f32_3(pos_bytes, pos_stride, a);
            let pb = read_f32_3(pos_bytes, pos_stride, b);
            let pc = read_f32_3(pos_bytes, pos_stride, c);

            let dp1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
            let dp2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];

            let dp1l = dp1[0] * dp1[0] + dp1[1] * dp1[1] + dp1[2] * dp1[2];
            let dp2l = dp2[0] * dp2[0] + dp2[1] * dp2[1] + dp2[2] * dp2[2];
            let dpl = sqrt_f32(dp1l * dp2l);

            let cosa =
                (dp1[0] * dp2[0] + dp1[1] * dp2[1] + dp1[2] * dp2[2]) * if dpl == 0.0 { 0.0 } else { 1.0 / dpl };
            let angle = optacos(cosa);
            let w = angle * dpl;

            result[grp * 3] += n.x * w;
            result[grp * 3 + 1] += n.y * w;
            result[grp * 3 + 2] += n.z * w;
        }
    }
}

#[cfg(feature = "experimental")]
fn smooth_normals(
    result: &mut [f32],
    scratch: &mut [f32],
    groups: &[u32],
    index_count: usize,
    face_normals: &[Normal],
    alpha: f32,
) {
    const NEXT: [usize; 4] = [1, 2, 0, 1];
    let face_count = index_count / 3;

    scratch[..index_count * 4].fill(0.0);

    for (i, fnrm) in face_normals.iter().enumerate().take(face_count) {
        if fnrm.id == 0 {
            continue;
        }

        for k in 0..3 {
            let ga = groups[i * 3 + k] as usize;
            let gb = groups[i * 3 + NEXT[k]] as usize;

            let na = [result[ga * 3], result[ga * 3 + 1], result[ga * 3 + 2]];
            let nb = [result[gb * 3], result[gb * 3 + 1], result[gb * 3 + 2]];

            let dp = na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2];
            let w = if dp > 0.0 { dp * dp } else { 0.0 };

            let nx = (nb[0] - na[0]) * w;
            let ny = (nb[1] - na[1]) * w;
            let nz = (nb[2] - na[2]) * w;

            scratch[ga * 4] += nx;
            scratch[ga * 4 + 1] += ny;
            scratch[ga * 4 + 2] += nz;
            scratch[ga * 4 + 3] += 1.0;

            scratch[gb * 4] -= nx;
            scratch[gb * 4 + 1] -= ny;
            scratch[gb * 4 + 2] -= nz;
            scratch[gb * 4 + 3] += 1.0;
        }
    }

    for i in 0..index_count {
        if groups[i] as usize == i && scratch[i * 4 + 3] > 0.0 {
            let sw = alpha / scratch[i * 4 + 3];
            let rx = result[i * 3] + scratch[i * 4] * sw;
            let ry = result[i * 3 + 1] + scratch[i * 4 + 1] * sw;
            let rz = result[i * 3 + 2] + scratch[i * 4 + 2] * sw;

            let rl = sqrt_f32(rx * rx + ry * ry + rz * rz);
            let rs = if rl == 0.0 { 0.0 } else { 1.0 / rl };

            result[i * 3] = rx * rs;
            result[i * 3 + 1] = ry * rs;
            result[i * 3 + 2] = rz * rs;
        }
    }
}

#[allow(clippy::manual_is_multiple_of)]
fn validate_indices<T: Index>(
    indices: Option<&[T]>,
    vertex_count: usize,
) -> Result<usize, Error> {
    let index_count = match indices {
        Some(idx) => {
            for &v in idx {
                if v.to_u32() as usize >= vertex_count {
                    return Err(Error::InvalidInput("vertex index out of bounds"));
                }
            }
            idx.len()
        }
        None => vertex_count,
    };

    if index_count % 3 != 0 {
        return Err(Error::InvalidInput("index count must be a multiple of 3"));
    }
    if index_count >= (3usize << 30) {
        return Err(Error::InvalidInput("index count exceeds 30-bit face limit"));
    }
    Ok(index_count)
}

/// Computes per-corner tangent vectors (`[f32; 4]` per corner: `xyz` + `w` orientation `+/-1`).
#[allow(clippy::manual_is_multiple_of)]
pub fn generate_tangents<T: Index>(
    result: &mut [f32],
    indices: Option<&[T]>,
    positions: PositionView<'_>,
    vertex_normals: &[u8],
    vertex_normals_stride: usize,
    vertex_uvs: &[u8],
    vertex_uvs_stride: usize,
    options: TangentOptions,
) -> Result<(), Error> {
    let vertex_count = positions.vertex_count();
    let index_count = validate_indices(indices, vertex_count)?;

    if !(12..=256).contains(&vertex_normals_stride) || vertex_normals_stride % 4 != 0 {
        return Err(Error::InvalidInput(
            "vertex_normals_stride must be 12..=256 and multiple of 4",
        ));
    }
    if !(8..=256).contains(&vertex_uvs_stride) || vertex_uvs_stride % 4 != 0 {
        return Err(Error::InvalidInput(
            "vertex_uvs_stride must be 8..=256 and multiple of 4",
        ));
    }
    if vertex_count > 0 {
        let req_norm = (vertex_count - 1)
            .checked_mul(vertex_normals_stride)
            .and_then(|v| v.checked_add(12))
            .ok_or(Error::AllocationOverflow)?;
        if vertex_normals.len() < req_norm {
            return Err(Error::InvalidInput("vertex_normals buffer too short"));
        }
        let req_uv = (vertex_count - 1)
            .checked_mul(vertex_uvs_stride)
            .and_then(|v| v.checked_add(8))
            .ok_or(Error::AllocationOverflow)?;
        if vertex_uvs.len() < req_uv {
            return Err(Error::InvalidInput("vertex_uvs buffer too short"));
        }
    }
    let req_out = index_count
        .checked_mul(4)
        .ok_or(Error::AllocationOverflow)?;
    if result.len() < req_out {
        return Err(Error::BufferTooSmall);
    }

    let face_count = index_count / 3;
    let mut remap = vec![0u32; vertex_count];
    build_vertex_remap::<false>(
        &mut remap,
        vertex_count,
        positions,
        vertex_normals,
        vertex_normals_stride,
        vertex_uvs,
        vertex_uvs_stride,
    );

    let adjacency = build_corner_adjacency(indices, index_count, &remap, vertex_count);
    let mut face_tangents = vec![Tangent::default(); face_count];
    compute_face_tangents(
        &mut face_tangents,
        indices,
        positions,
        vertex_uvs,
        vertex_uvs_stride,
    );

    let mut groups: alloc::vec::Vec<u32> = (0..index_count as u32).collect();
    let mut facegroups: alloc::vec::Vec<u32> = (0..face_count as u32).collect();
    let mut facesign: alloc::vec::Vec<u8> = face_tangents
        .iter()
        .map(|t| u8::from(t.w > 0.0) | (u8::from(t.w < 0.0) << 1))
        .collect();

    for i in 0..vertex_count {
        let start = adjacency.offsets[i] as usize;
        let end = adjacency.offsets[i + 1] as usize;
        if end != start {
            merge_tangent_groups(
                &mut groups,
                &mut facegroups,
                &mut facesign,
                &adjacency.data[start..end],
                indices,
                &remap,
            );
        }
    }

    for i in 0..index_count {
        groups[i] = follow2(&mut groups, i as u32);
    }

    result[..req_out].fill(0.0);
    accumulate_tangents(
        result,
        &groups,
        indices,
        index_count,
        &face_tangents,
        positions,
        vertex_normals,
        vertex_normals_stride,
        options,
    );

    for i in 0..face_count {
        let fg = follow2(&mut facegroups, i as u32) as usize;
        let w = if (facesign[fg] & 1) != 0 { 1.0 } else { -1.0 };
        result[(i * 3) * 4 + 3] = w;
        result[(i * 3 + 1) * 4 + 3] = w;
        result[(i * 3 + 2) * 4 + 3] = w;
    }

    for i in 0..index_count {
        if groups[i] as usize == i {
            let r0 = result[i * 4];
            let r1 = result[i * 4 + 1];
            let r2 = result[i * 4 + 2];
            let l = sqrt_f32(r0 * r0 + r1 * r1 + r2 * r2);
            let s = if l == 0.0 { 0.0 } else { 1.0 / l };

            result[i * 4] = if l == 0.0 && !options.contains(TangentOptions::ZERO_FALLBACK) {
                1.0
            } else {
                r0 * s
            };
            result[i * 4 + 1] = r1 * s;
            result[i * 4 + 2] = r2 * s;
        }
    }

    for i in 0..index_count {
        let g = groups[i] as usize;
        if g != i {
            result[i * 4] = result[g * 4];
            result[i * 4 + 1] = result[g * 4 + 1];
            result[i * 4 + 2] = result[g * 4 + 2];
        }
    }

    Ok(())
}

/// Experimental: Computes per-corner normal vectors (`[f32; 3]` per corner) with crease angle and smoothing.
#[cfg(feature = "experimental")]
pub fn generate_normals<T: Index>(
    result: &mut [f32],
    indices: Option<&[T]>,
    positions: PositionView<'_>,
    crease_angle: f32,
    smoothing: f32,
) -> Result<(), Error> {
    let vertex_count = positions.vertex_count();
    let index_count = validate_indices(indices, vertex_count)?;

    if !(0.0..=core::f32::consts::PI).contains(&crease_angle) {
        return Err(Error::InvalidInput(
            "crease_angle must be in 0..=PI",
        ));
    }
    if smoothing < 0.0 || smoothing.is_nan() {
        return Err(Error::InvalidInput("smoothing must be >= 0"));
    }
    let req_out = index_count
        .checked_mul(3)
        .ok_or(Error::AllocationOverflow)?;
    if result.len() < req_out {
        return Err(Error::BufferTooSmall);
    }

    let face_count = index_count / 3;
    let crease_cutoff = cos_f32(crease_angle);

    let mut remap = vec![0u32; vertex_count];
    build_vertex_remap::<true>(&mut remap, vertex_count, positions, &[], 0, &[], 0);

    let adjacency = build_corner_adjacency(indices, index_count, &remap, vertex_count);
    let mut face_normals = vec![Normal::default(); face_count];
    compute_face_normals(&mut face_normals, indices, positions);

    let mut groups: alloc::vec::Vec<u32> = (0..index_count as u32).collect();
    for i in 0..vertex_count {
        let start = adjacency.offsets[i] as usize;
        let end = adjacency.offsets[i + 1] as usize;
        if end != start {
            merge_normal_groups(
                &mut groups,
                &adjacency.data[start..end],
                indices,
                &remap,
                &face_normals,
                crease_cutoff,
            );
        }
    }

    for i in 0..index_count {
        groups[i] = follow2(&mut groups, i as u32);
    }

    result[..req_out].fill(0.0);
    accumulate_normals(
        result,
        &groups,
        indices,
        index_count,
        &face_normals,
        positions,
    );

    for i in 0..index_count {
        if groups[i] as usize == i {
            let r0 = result[i * 3];
            let r1 = result[i * 3 + 1];
            let r2 = result[i * 3 + 2];
            let l = sqrt_f32(r0 * r0 + r1 * r1 + r2 * r2);
            let s = if l == 0.0 { 0.0 } else { 1.0 / l };
            result[i * 3] = r0 * s;
            result[i * 3 + 1] = r1 * s;
            result[i * 3 + 2] = r2 * s;
        }
    }

    if smoothing > 0.0 {
        let passes = (ceil_f32(smoothing) as i32).min(10);
        let mut scratch = vec![0.0f32; index_count * 4];
        for pass in 0..passes {
            let rem = smoothing - pass as f32;
            let alpha = 0.5 * rem.min(1.0);
            smooth_normals(
                result,
                &mut scratch,
                &groups,
                index_count,
                &face_normals,
                alpha,
            );
        }
    }

    for i in 0..index_count {
        let g = groups[i] as usize;
        if g != i {
            result[i * 3] = result[g * 3];
            result[i * 3 + 1] = result[g * 3 + 1];
            result[i * 3 + 2] = result[g * 3 + 2];
        }
    }

    Ok(())
}
