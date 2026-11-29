//! QEM mesh simplifier, sloppy/prune/point-cloud simplifiers, and scale helper.

use alloc::vec;
use alloc::vec::Vec;
use bitflags::bitflags;

use crate::hash::{hash_buckets, hash_lookup, hash_teschner};
use crate::index::{Index, IndexMutGuard, IndexSlice};
use crate::stream::{AttributeView, PositionView};
use crate::Error;

const MAX_ATTRIBUTES: usize = 32;
const EMPTY_U32: u32 = u32::MAX;
const FLT_MAX: f32 = f32::MAX;

const SIMPLIFY_INTERNAL_SOLVE: u32 = 1 << 29;
const SIMPLIFY_INTERNAL_DEBUG: u32 = 1 << 30;

bitflags! {
    /// Simplification options mirroring `meshopt_Simplify*`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct SimplifyOptions: u32 {
        /// Do not move vertices located on the topological border.
        const LOCK_BORDER = 1 << 0;
        /// Improve performance assuming input indices are a sparse subset of the mesh.
        const SPARSE = 1 << 1;
        /// Treat error limit and resulting error as absolute instead of relative to mesh extents.
        const ERROR_ABSOLUTE = 1 << 2;
        /// Remove disconnected parts of the mesh incrementally.
        const PRUNE = 1 << 3;
        /// Produce more regular triangle sizes and shapes during simplification.
        const REGULARIZE = 1 << 4;
        /// Allow collapses across attribute discontinuities unless protected by `VertexLock::PROTECT`.
        const PERMISSIVE = 1 << 5;
        /// Produce more regular triangle sizes and shapes at a small cost to quality.
        const REGULARIZE_LIGHT = 1 << 6;
        /// Experimental: Try to preserve fold lines between opposite-facing triangles.
        #[cfg(feature = "experimental")]
        const PRESERVE_FOLDS = 1 << 7;
        /// Experimental: Clamp attribute error to match position error scale.
        #[cfg(feature = "experimental")]
        const ERROR_CLAMPED = 1 << 8;
    }
}

bitflags! {
    /// Per-vertex simplification flags mirroring `meshopt_SimplifyVertex_*`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VertexLock: u8 {
        /// Do not move this vertex.
        const LOCK = 1 << 0;
        /// Protect attribute discontinuity at this vertex (used with `SimplifyOptions::PERMISSIVE`).
        const PROTECT = 1 << 1;
        /// Increase priority for this vertex.
        const PRIORITY = 1 << 2;
    }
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
        if x <= 0.0 {
            return if x == 0.0 { x } else { f32::NAN };
        }
        if !x.is_finite() {
            return x;
        }
        let mut y = f32::from_bits((x.to_bits() >> 1) + 0x1fc0_0000);
        for _ in 0..4 {
            y = 0.5 * (y + x / y);
        }
        y
    }
}

#[inline]
fn read_f32(bytes: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[inline]
fn write_f32(bytes: &mut [u8], offset: usize, value: f32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

#[inline]
fn read_pos(bytes: &[u8], stride: usize, index: usize) -> [f32; 3] {
    let off = index * stride;
    [
        read_f32(bytes, off),
        read_f32(bytes, off + 4),
        read_f32(bytes, off + 8),
    ]
}

#[inline]
fn read_pos_bits(bytes: &[u8], stride: usize, index: usize) -> [u32; 3] {
    let off = index * stride;
    [
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]),
        u32::from_le_bytes([
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ]),
        u32::from_le_bytes([
            bytes[off + 8],
            bytes[off + 9],
            bytes[off + 10],
            bytes[off + 11],
        ]),
    ]
}

#[derive(Clone, Copy, Default)]
struct Edge {
    next: u32,
    prev: u32,
}

struct EdgeAdjacency {
    offsets: Vec<u32>,
    data: Vec<Edge>,
}

impl EdgeAdjacency {
    fn new(index_count: usize, vertex_count: usize) -> Self {
        Self {
            offsets: vec![0; vertex_count + 1],
            data: vec![Edge::default(); index_count],
        }
    }

    fn update(&mut self, indices: &[u32], remap: Option<&[u32]>) {
        let vertex_count = self.offsets.len() - 1;
        let face_count = indices.len() / 3;

        self.offsets[1..].fill(0);

        for &idx in indices {
            let v = match remap {
                Some(r) => r[idx as usize] as usize,
                None => idx as usize,
            };
            debug_assert!(v < vertex_count);
            self.offsets[1 + v] += 1;
        }

        let mut offset = 0u32;
        for slot in &mut self.offsets[1..] {
            let count = *slot;
            *slot = offset;
            offset += count;
        }
        debug_assert_eq!(offset as usize, indices.len());

        for i in 0..face_count {
            let mut a = indices[i * 3] as usize;
            let mut b = indices[i * 3 + 1] as usize;
            let mut c = indices[i * 3 + 2] as usize;

            if let Some(r) = remap {
                a = r[a] as usize;
                b = r[b] as usize;
                c = r[c] as usize;
            }

            let oa = self.offsets[1 + a] as usize;
            self.data[oa] = Edge {
                next: b as u32,
                prev: c as u32,
            };
            self.offsets[1 + a] += 1;

            let ob = self.offsets[1 + b] as usize;
            self.data[ob] = Edge {
                next: c as u32,
                prev: a as u32,
            };
            self.offsets[1 + b] += 1;

            let oc = self.offsets[1 + c] as usize;
            self.data[oc] = Edge {
                next: a as u32,
                prev: b as u32,
            };
            self.offsets[1 + c] += 1;
        }

        self.offsets[0] = 0;
        debug_assert_eq!(self.offsets[vertex_count] as usize, indices.len());
    }

    #[inline]
    fn edges(&self, vertex: usize) -> &[Edge] {
        let start = self.offsets[vertex] as usize;
        let end = self.offsets[vertex + 1] as usize;
        &self.data[start..end]
    }
}

#[inline]
fn hash_position(bytes: &[u8], stride: usize, sparse_remap: Option<&[u32]>, index: u32) -> usize {
    let ri = match sparse_remap {
        Some(sr) => sr[index as usize] as usize,
        None => index as usize,
    };
    let [mut x, mut y, mut z] = read_pos_bits(bytes, stride, ri);

    // Replace negative zero with zero so -0.0 and +0.0 hash identically.
    if x == 0x8000_0000 {
        x = 0;
    }
    if y == 0x8000_0000 {
        y = 0;
    }
    if z == 0x8000_0000 {
        z = 0;
    }

    // Scramble bits to make sure that integer coordinates have entropy in lower bits.
    x ^= x >> 17;
    y ^= y >> 17;
    z ^= z >> 17;

    hash_teschner(x as i32, y as i32, z as i32) as usize
}

#[inline]
fn equal_position(
    bytes: &[u8],
    stride: usize,
    sparse_remap: Option<&[u32]>,
    lhs: u32,
    rhs: u32,
) -> bool {
    let li = match sparse_remap {
        Some(sr) => sr[lhs as usize] as usize,
        None => lhs as usize,
    };
    let ri = match sparse_remap {
        Some(sr) => sr[rhs as usize] as usize,
        None => rhs as usize,
    };
    let lv = read_pos(bytes, stride, li);
    let rv = read_pos(bytes, stride, ri);
    lv[0] == rv[0] && lv[1] == rv[1] && lv[2] == rv[2]
}

fn build_position_remap(
    remap: &mut [u32],
    mut wedge: Option<&mut [u32]>,
    pos_bytes: &[u8],
    pos_stride: usize,
    vertex_count: usize,
    sparse_remap: Option<&[u32]>,
) {
    let table_size = hash_buckets(vertex_count);
    let mut table = vec![EMPTY_U32; table_size];

    for (i, slot) in remap.iter_mut().enumerate().take(vertex_count) {
        let index = i as u32;
        let bucket = hash_lookup(
            &table,
            &index,
            EMPTY_U32,
            |&k| hash_position(pos_bytes, pos_stride, sparse_remap, k),
            |&a, &b| equal_position(pos_bytes, pos_stride, sparse_remap, a, b),
        );
        if table[bucket] == EMPTY_U32 {
            table[bucket] = index;
        }
        *slot = table[bucket];
    }

    if let Some(ref mut wedge) = wedge {
        for (i, w) in wedge.iter_mut().enumerate().take(vertex_count) {
            *w = i as u32;
        }
        for (i, &r) in remap.iter().enumerate().take(vertex_count) {
            if r != i as u32 {
                let r = r as usize;
                wedge[i] = wedge[r];
                wedge[r] = i as u32;
            }
        }
    }
}

fn build_sparse_remap(indices: &mut [u32], vertex_count: usize) -> (Vec<u32>, usize) {
    // Size hash table from index_count (bounded by vertex_count) so sparse calls stay O(index_count).
    let max_unique = indices.len().min(vertex_count);
    let revremap_size = hash_buckets(max_unique);
    let mut revremap = vec![EMPTY_U32; revremap_size];
    let mut remap = Vec::new();

    for slot in indices.iter_mut() {
        let index = *slot;
        let bucket = hash_lookup(
            &revremap,
            &index,
            EMPTY_U32,
            |&id| cell_hash(None, id),
            |&lhs, &rhs| remap[lhs as usize] == rhs,
        );

        if revremap[bucket] == EMPTY_U32 {
            let dense = remap.len() as u32;
            remap.push(index);
            revremap[bucket] = dense;
        }

        *slot = revremap[bucket];
    }

    let unique = remap.len();
    (remap, unique)
}

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum VertexKind {
    Manifold = 0,
    Border = 1,
    Seam = 2,
    Complex = 3,
    Fringe = 4,
    Locked = 5,
}

const KIND_COUNT: usize = 6;

const CAN_COLLAPSE: [[u8; KIND_COUNT]; KIND_COUNT] = [
    [1, 1, 1, 1, 1, 1],
    [0, 1, 0, 0, 1, 1],
    [0, 0, 1, 0, 0, 1],
    [0, 0, 0, 1, 1, 1],
    [0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 0],
];

const HAS_OPPOSITE: [[u8; KIND_COUNT]; KIND_COUNT] = [
    [1, 1, 1, 1, 1, 1],
    [1, 0, 1, 0, 0, 0],
    [1, 1, 1, 0, 0, 1],
    [1, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0],
    [1, 0, 1, 0, 0, 0],
];

#[inline]
fn has_edge(adjacency: &EdgeAdjacency, a: u32, b: u32) -> bool {
    adjacency
        .edges(a as usize)
        .iter()
        .any(|edge| edge.next == b)
}

#[inline]
fn has_edge_welded(
    adjacency: &EdgeAdjacency,
    a: u32,
    b: u32,
    remap: &[u32],
    wedge: &[u32],
) -> bool {
    let target_r = remap[b as usize];
    let mut v = a;
    loop {
        if adjacency
            .edges(v as usize)
            .iter()
            .any(|edge| remap[edge.next as usize] == target_r)
        {
            return true;
        }
        v = wedge[v as usize];
        if v == a {
            break;
        }
    }
    false
}

fn classify_vertices(
    result: &mut [u8],
    loop_arr: &mut [u32],
    loopback: &mut [u32],
    vertex_count: usize,
    adjacency: &EdgeAdjacency,
    remap: &[u32],
    wedge: &[u32],
    vertex_lock: Option<&[u8]>,
    sparse_remap: Option<&[u32]>,
    options: SimplifyOptions,
) {
    loop_arr[..vertex_count].fill(EMPTY_U32);
    loopback[..vertex_count].fill(EMPTY_U32);

    // openinc aliases loopback, openout aliases loop_arr
    for i in 0..vertex_count {
        let vertex = i as u32;
        for edge in adjacency.edges(i) {
            let target = edge.next;
            if target == vertex {
                loopback[i] = vertex;
                loop_arr[i] = vertex;
            } else if !has_edge(adjacency, target, vertex) {
                let t = target as usize;
                loopback[t] = if loopback[t] == EMPTY_U32 {
                    vertex
                } else {
                    target
                };
                loop_arr[i] = if loop_arr[i] == EMPTY_U32 {
                    target
                } else {
                    vertex
                };
            }
        }
    }

    for i in 0..vertex_count {
        let vi = i as u32;
        if remap[i] == vi {
            if wedge[i] == vi {
                let openi = loopback[i];
                let openo = loop_arr[i];

                if openi == EMPTY_U32 && openo == EMPTY_U32 {
                    result[i] = VertexKind::Manifold as u8;
                } else if openi != EMPTY_U32
                    && openo != EMPTY_U32
                    && remap[openi as usize] == remap[openo as usize]
                    && openi != vi
                {
                    result[i] = VertexKind::Seam as u8;
                } else if openi != vi && openo != vi {
                    result[i] = VertexKind::Border as u8;
                } else {
                    result[i] = VertexKind::Locked as u8;
                }
            } else if wedge[wedge[i] as usize] == vi {
                let w = wedge[i];
                let openiv = loopback[i];
                let openov = loop_arr[i];
                let openiw = loopback[w as usize];
                let openow = loop_arr[w as usize];

                if openiv != EMPTY_U32
                    && openiv != vi
                    && openov != EMPTY_U32
                    && openov != vi
                    && openiw != EMPTY_U32
                    && openiw != w
                    && openow != EMPTY_U32
                    && openow != w
                    && remap[openiv as usize] == remap[openow as usize]
                    && remap[openov as usize] == remap[openiw as usize]
                    && remap[openiv as usize] != remap[openov as usize]
                {
                    result[i] = VertexKind::Seam as u8;
                } else {
                    result[i] = VertexKind::Locked as u8;
                }
            } else {
                result[i] = VertexKind::Locked as u8;
            }
        } else {
            debug_assert!(remap[i] < vi);
            result[i] = result[remap[i] as usize];
        }
    }

    if options.contains(SimplifyOptions::PERMISSIVE) {
        for i in 0..vertex_count {
            if result[i] == VertexKind::Seam as u8 || result[i] == VertexKind::Locked as u8 {
                if remap[i] != i as u32 {
                    result[i] = result[remap[i] as usize];
                    continue;
                }

                let mut v = i as u32;
                let mut protect = false;
                loop {
                    let rv = match sparse_remap {
                        Some(sr) => sr[v as usize] as usize,
                        None => v as usize,
                    };
                    if let Some(locks) = vertex_lock {
                        protect |= (locks[rv] & VertexLock::PROTECT.bits()) != 0;
                    }
                    v = wedge[v as usize];
                    if v == i as u32 {
                        break;
                    }
                }

                let mut border = false;
                loop {
                    for edge in adjacency.edges(v as usize) {
                        border |= !has_edge_welded(adjacency, edge.next, v, remap, wedge);
                    }
                    v = wedge[v as usize];
                    if v == i as u32 {
                        break;
                    }
                }

                if !protect {
                    result[i] = if border {
                        VertexKind::Fringe as u8
                    } else {
                        VertexKind::Complex as u8
                    };
                }
            }
        }
    }

    if let Some(locks) = vertex_lock {
        for i in 0..vertex_count {
            let ri = match sparse_remap {
                Some(sr) => sr[i] as usize,
                None => i,
            };
            if (locks[ri] & VertexLock::LOCK.bits()) != 0 {
                result[remap[i] as usize] = VertexKind::Locked as u8;
            }
        }

        for i in 0..vertex_count {
            if result[remap[i] as usize] == VertexKind::Locked as u8 {
                result[i] = VertexKind::Locked as u8;
            }
        }
    }

    if options.contains(SimplifyOptions::LOCK_BORDER) {
        for kind in &mut result[..vertex_count] {
            if *kind == VertexKind::Border as u8 || *kind == VertexKind::Fringe as u8 {
                *kind = VertexKind::Locked as u8;
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Vector3 {
    x: f32,
    y: f32,
    z: f32,
}

fn rescale_positions(
    mut result: Option<&mut [Vector3]>,
    pos_bytes: &[u8],
    pos_stride: usize,
    vertex_count: usize,
    sparse_remap: Option<&[u32]>,
    out_offset: Option<&mut [f32; 3]>,
) -> f32 {
    let mut minv = [FLT_MAX; 3];
    let mut maxv = [-FLT_MAX; 3];

    for i in 0..vertex_count {
        let ri = match sparse_remap {
            Some(sr) => sr[i] as usize,
            None => i,
        };
        let v = read_pos(pos_bytes, pos_stride, ri);

        if let Some(ref mut res) = result {
            res[i] = Vector3 {
                x: v[0],
                y: v[1],
                z: v[2],
            };
        }

        for j in 0..3 {
            let vj = v[j];
            if minv[j] > vj {
                minv[j] = vj;
            }
            if maxv[j] < vj {
                maxv[j] = vj;
            }
        }
    }

    let mut extent = 0.0f32;
    for j in 0..3 {
        let d = maxv[j] - minv[j];
        if d > extent {
            extent = d;
        }
    }

    if let Some(res) = result {
        let scale = if extent == 0.0 { 0.0 } else { 1.0 / extent };
        for p in &mut res[..vertex_count] {
            p.x = (p.x - minv[0]) * scale;
            p.y = (p.y - minv[1]) * scale;
            p.z = (p.z - minv[2]) * scale;
        }
    }

    if let Some(off) = out_offset {
        *off = minv;
    }

    extent
}

fn rescale_attributes(
    result: &mut [f32],
    attr_bytes: &[u8],
    attr_stride: usize,
    vertex_count: usize,
    attribute_weights: &[f32],
    attribute_count: usize,
    attribute_remap: &[u32],
    sparse_remap: Option<&[u32]>,
) {
    for i in 0..vertex_count {
        let ri = match sparse_remap {
            Some(sr) => sr[i] as usize,
            None => i,
        };
        let base = ri * attr_stride;
        for k in 0..attribute_count {
            let rk = attribute_remap[k] as usize;
            let a = read_f32(attr_bytes, base + rk * 4);
            result[i * attribute_count + k] = a * attribute_weights[rk];
        }
    }
}

fn finalize_vertices(
    pos_bytes: &mut [u8],
    pos_stride: usize,
    mut attr_bytes: Option<&mut [u8]>,
    attr_stride: usize,
    attribute_weights: &[f32],
    attribute_count: usize,
    vertex_count: usize,
    vertex_positions: &[Vector3],
    vertex_attributes: &[f32],
    sparse_remap: Option<&[u32]>,
    attribute_remap: &[u32],
    vertex_scale: f32,
    vertex_offset: &[f32; 3],
    vertex_kind: &[u8],
    vertex_update: &[u8],
    vertex_lock: Option<&[u8]>,
) {
    for i in 0..vertex_count {
        if vertex_update[i] == 0 {
            continue;
        }

        let ri = match sparse_remap {
            Some(sr) => sr[i] as usize,
            None => i,
        };

        if let Some(locks) = vertex_lock {
            if (locks[ri] & VertexLock::LOCK.bits()) != 0 {
                continue;
            }
        }

        if vertex_kind[i] != VertexKind::Locked as u8 {
            let p = vertex_positions[i];
            let base = ri * pos_stride;
            write_f32(pos_bytes, base, p.x * vertex_scale + vertex_offset[0]);
            write_f32(pos_bytes, base + 4, p.y * vertex_scale + vertex_offset[1]);
            write_f32(pos_bytes, base + 8, p.z * vertex_scale + vertex_offset[2]);
        }

        if attribute_count > 0 {
            if let Some(ref mut abytes) = attr_bytes {
                let sa = &vertex_attributes[i * attribute_count..];
                let base = ri * attr_stride;
                for k in 0..attribute_count {
                    let rk = attribute_remap[k] as usize;
                    write_f32(abytes, base + rk * 4, sa[k] / attribute_weights[rk]);
                }
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Quadric {
    a00: f32,
    a11: f32,
    a22: f32,
    a10: f32,
    a20: f32,
    a21: f32,
    b0: f32,
    b1: f32,
    b2: f32,
    c: f32,
    w: f32,
}

#[derive(Clone, Copy, Default)]
struct QuadricGrad {
    gx: f32,
    gy: f32,
    gz: f32,
    gw: f32,
}

#[derive(Clone, Copy, Default)]
struct Reservoir {
    x: f32,
    y: f32,
    z: f32,
    r: f32,
    g: f32,
    b: f32,
    w: f32,
}

#[derive(Clone, Copy, Default)]
struct Collapse {
    v0: u32,
    v1: u32,
    error_or_bidi: u32,
}

impl Collapse {
    #[inline]
    fn bidi(self) -> bool {
        self.error_or_bidi != 0
    }

    #[inline]
    fn error(self) -> f32 {
        f32::from_bits(self.error_or_bidi)
    }

    #[inline]
    fn error_ui(self) -> u32 {
        self.error_or_bidi
    }

    #[inline]
    fn set_error(&mut self, error: f32) {
        self.error_or_bidi = error.to_bits();
    }
}

#[inline]
fn normalize_vec3(v: &mut Vector3) -> f32 {
    let length = sqrt_f32(v.x * v.x + v.y * v.y + v.z * v.z);
    if length > 0.0 {
        v.x /= length;
        v.y /= length;
        v.z /= length;
    }
    length
}

#[inline]
fn quadric_add(q: &mut Quadric, r: &Quadric) {
    q.a00 += r.a00;
    q.a11 += r.a11;
    q.a22 += r.a22;
    q.a10 += r.a10;
    q.a20 += r.a20;
    q.a21 += r.a21;
    q.b0 += r.b0;
    q.b1 += r.b1;
    q.b2 += r.b2;
    q.c += r.c;
    q.w += r.w;
}

#[inline]
fn quadric_grad_add(g: &mut QuadricGrad, r: &QuadricGrad) {
    g.gx += r.gx;
    g.gy += r.gy;
    g.gz += r.gz;
    g.gw += r.gw;
}

#[inline]
fn quadric_grad_add_slice(g: &mut [QuadricGrad], r: &[QuadricGrad]) {
    for (dst, src) in g.iter_mut().zip(r.iter()) {
        quadric_grad_add(dst, src);
    }
}

#[inline]
fn quadric_eval(q: &Quadric, v: Vector3) -> f32 {
    let mut rx = (q.b0 + q.a10 * v.y) * 2.0;
    let mut ry = (q.b1 + q.a21 * v.z) * 2.0;
    let mut rz = (q.b2 + q.a20 * v.x) * 2.0;

    rx += q.a00 * v.x;
    ry += q.a11 * v.y;
    rz += q.a22 * v.z;

    q.c + rx * v.x + ry * v.y + rz * v.z
}

#[inline]
fn quadric_error(q: &Quadric, v: Vector3) -> f32 {
    let r = quadric_eval(q, v);
    let s = if q.w == 0.0 { 0.0 } else { 1.0 / q.w };
    abs_f32(r) * s
}

#[inline]
fn quadric_error_attr(
    q: &Quadric,
    g: &[QuadricGrad],
    attribute_count: usize,
    v: Vector3,
    va: &[f32],
    clamped: bool,
) -> f32 {
    let mut r = quadric_eval(q, v);
    for k in 0..attribute_count {
        let a = va[k];
        let gk = &g[k];
        let gv = v.x * gk.gx + v.y * gk.gy + v.z * gk.gz + gk.gw;
        r += a * (a * q.w - 2.0 * gv);
    }
    let e = abs_f32(r);
    if clamped {
        if e < q.w {
            e
        } else {
            q.w
        }
    } else {
        e
    }
}

#[inline]
fn quadric_from_plane(a: f32, b: f32, c: f32, d: f32, w: f32) -> Quadric {
    let aw = a * w;
    let bw = b * w;
    let cw = c * w;
    let dw = d * w;

    Quadric {
        a00: a * aw,
        a11: b * bw,
        a22: c * cw,
        a10: a * bw,
        a20: a * cw,
        a21: b * cw,
        b0: a * dw,
        b1: b * dw,
        b2: c * dw,
        c: d * dw,
        w,
    }
}

#[inline]
fn quadric_from_point(x: f32, y: f32, z: f32, w: f32) -> Quadric {
    Quadric {
        a00: w,
        a11: w,
        a22: w,
        a10: 0.0,
        a20: 0.0,
        a21: 0.0,
        b0: -x * w,
        b1: -y * w,
        b2: -z * w,
        c: (x * x + y * y + z * z) * w,
        w,
    }
}

fn quadric_from_triangle(p0: Vector3, p1: Vector3, p2: Vector3, weight: f32) -> Quadric {
    let p10 = Vector3 {
        x: p1.x - p0.x,
        y: p1.y - p0.y,
        z: p1.z - p0.z,
    };
    let p20 = Vector3 {
        x: p2.x - p0.x,
        y: p2.y - p0.y,
        z: p2.z - p0.z,
    };

    let mut normal = Vector3 {
        x: p10.y * p20.z - p10.z * p20.y,
        y: p10.z * p20.x - p10.x * p20.z,
        z: p10.x * p20.y - p10.y * p20.x,
    };
    let area = normalize_vec3(&mut normal);
    let distance = normal.x * p0.x + normal.y * p0.y + normal.z * p0.z;

    quadric_from_plane(
        normal.x,
        normal.y,
        normal.z,
        -distance,
        sqrt_f32(area) * weight,
    )
}

fn quadric_from_triangle_edge(p0: Vector3, p1: Vector3, p2: Vector3, weight: f32) -> Quadric {
    let p10 = Vector3 {
        x: p1.x - p0.x,
        y: p1.y - p0.y,
        z: p1.z - p0.z,
    };

    let lengthsq = p10.x * p10.x + p10.y * p10.y + p10.z * p10.z;
    let length = sqrt_f32(lengthsq);

    let p20 = Vector3 {
        x: p2.x - p0.x,
        y: p2.y - p0.y,
        z: p2.z - p0.z,
    };
    let p20p = p20.x * p10.x + p20.y * p10.y + p20.z * p10.z;

    let mut perp = Vector3 {
        x: p20.x * lengthsq - p10.x * p20p,
        y: p20.y * lengthsq - p10.y * p20p,
        z: p20.z * lengthsq - p10.z * p20p,
    };
    normalize_vec3(&mut perp);

    let distance = perp.x * p0.x + perp.y * p0.y + perp.z * p0.z;
    quadric_from_plane(perp.x, perp.y, perp.z, -distance, length * weight)
}

fn quadric_from_attributes(
    g: &mut [QuadricGrad],
    p0: Vector3,
    p1: Vector3,
    p2: Vector3,
    va0: &[f32],
    va1: &[f32],
    va2: &[f32],
    attribute_count: usize,
) -> Quadric {
    let p10 = Vector3 {
        x: p1.x - p0.x,
        y: p1.y - p0.y,
        z: p1.z - p0.z,
    };
    let p20 = Vector3 {
        x: p2.x - p0.x,
        y: p2.y - p0.y,
        z: p2.z - p0.z,
    };

    let normal = Vector3 {
        x: p10.y * p20.z - p10.z * p20.y,
        y: p10.z * p20.x - p10.x * p20.z,
        z: p10.x * p20.y - p10.y * p20.x,
    };
    let area = sqrt_f32(normal.x * normal.x + normal.y * normal.y + normal.z * normal.z) * 0.5;
    let w = area;

    let d00 = p10.x * p10.x + p10.y * p10.y + p10.z * p10.z;
    let d01 = p10.x * p20.x + p10.y * p20.y + p10.z * p20.z;
    let d11 = p20.x * p20.x + p20.y * p20.y + p20.z * p20.z;
    let denom = d00 * d11 - d01 * d01;
    let denomr = if denom == 0.0 { 0.0 } else { 1.0 / denom };

    let gx1 = (d11 * p10.x - d01 * p20.x) * denomr;
    let gx2 = (d00 * p20.x - d01 * p10.x) * denomr;
    let gy1 = (d11 * p10.y - d01 * p20.y) * denomr;
    let gy2 = (d00 * p20.y - d01 * p10.y) * denomr;
    let gz1 = (d11 * p10.z - d01 * p20.z) * denomr;
    let gz2 = (d00 * p20.z - d01 * p10.z) * denomr;

    let mut q = Quadric {
        w,
        ..Quadric::default()
    };

    for k in 0..attribute_count {
        let a0 = va0[k];
        let a1 = va1[k];
        let a2 = va2[k];

        let gx = gx1 * (a1 - a0) + gx2 * (a2 - a0);
        let gy = gy1 * (a1 - a0) + gy2 * (a2 - a0);
        let gz = gz1 * (a1 - a0) + gz2 * (a2 - a0);
        let gw = a0 - p0.x * gx - p0.y * gy - p0.z * gz;

        q.a00 += w * (gx * gx);
        q.a11 += w * (gy * gy);
        q.a22 += w * (gz * gz);

        q.a10 += w * (gy * gx);
        q.a20 += w * (gz * gx);
        q.a21 += w * (gz * gy);

        q.b0 += w * (gx * gw);
        q.b1 += w * (gy * gw);
        q.b2 += w * (gz * gw);

        q.c += w * (gw * gw);

        g[k] = QuadricGrad {
            gx: w * gx,
            gy: w * gy,
            gz: w * gz,
            gw: w * gw,
        };
    }

    q
}

fn quadric_volume_gradient(p0: Vector3, p1: Vector3, p2: Vector3) -> QuadricGrad {
    let p10 = Vector3 {
        x: p1.x - p0.x,
        y: p1.y - p0.y,
        z: p1.z - p0.z,
    };
    let p20 = Vector3 {
        x: p2.x - p0.x,
        y: p2.y - p0.y,
        z: p2.z - p0.z,
    };

    let mut normal = Vector3 {
        x: p10.y * p20.z - p10.z * p20.y,
        y: p10.z * p20.x - p10.x * p20.z,
        z: p10.x * p20.y - p10.y * p20.x,
    };
    let area = normalize_vec3(&mut normal) * 0.5;

    QuadricGrad {
        gx: normal.x * area,
        gy: normal.y * area,
        gz: normal.z * area,
        gw: (-p0.x * normal.x - p0.y * normal.y - p0.z * normal.z) * area,
    }
}

fn quadric_solve(q: &Quadric, gv: &QuadricGrad) -> Option<Vector3> {
    let a00 = q.a00;
    let a11 = q.a11;
    let a22 = q.a22;
    let a10 = q.a10;
    let a20 = q.a20;
    let a21 = q.a21;
    let x0 = -q.b0;
    let x1 = -q.b1;
    let x2 = -q.b2;

    let eps = 1e-6 * q.w;

    let d0 = a00;
    let l10 = a10 / d0;
    let l20 = a20 / d0;

    let d1 = a11 - a10 * l10;
    let dl21 = a21 - a20 * l10;
    let l21 = dl21 / d1;

    let d2 = a22 - a20 * l20 - dl21 * l21;

    let y0 = x0;
    let y1 = x1 - l10 * y0;
    let y2 = x2 - l20 * y0 - l21 * y1;

    let z0 = y0 / d0;
    let z1 = y1 / d1;
    let z2 = y2 / d2;

    let a30 = gv.gx;
    let a31 = gv.gy;
    let a32 = gv.gz;
    let x3 = -gv.gw;

    let l30 = a30 / d0;
    let dl31 = a31 - a30 * l10;
    let l31 = dl31 / d1;
    let dl32 = a32 - a30 * l20 - dl31 * l21;
    let l32 = dl32 / d2;
    let d3 = 0.0 - a30 * l30 - dl31 * l31 - dl32 * l32;

    let y3 = x3 - l30 * y0 - l31 * y1 - l32 * y2;
    let z3 = if abs_f32(d3) > eps { y3 / d3 } else { 0.0 };

    let lambda = z3;
    let pz = z2 - l32 * lambda;
    let py = z1 - l21 * pz - l31 * lambda;
    let px = z0 - l10 * py - l20 * pz - l30 * lambda;

    if abs_f32(d0) > eps && abs_f32(d1) > eps && abs_f32(d2) > eps {
        Some(Vector3 {
            x: px,
            y: py,
            z: pz,
        })
    } else {
        None
    }
}

fn quadric_reduce_attributes(q: &mut Quadric, a: &Quadric, g: &[QuadricGrad]) {
    q.a00 += a.a00 * q.w;
    q.a11 += a.a11 * q.w;
    q.a22 += a.a22 * q.w;
    q.a10 += a.a10 * q.w;
    q.a20 += a.a20 * q.w;
    q.a21 += a.a21 * q.w;
    q.b0 += a.b0 * q.w;
    q.b1 += a.b1 * q.w;
    q.b2 += a.b2 * q.w;

    let iaw = if a.w == 0.0 { 0.0 } else { q.w / a.w };

    for gk in g {
        q.a00 -= (gk.gx * gk.gx) * iaw;
        q.a11 -= (gk.gy * gk.gy) * iaw;
        q.a22 -= (gk.gz * gk.gz) * iaw;
        q.a10 -= (gk.gx * gk.gy) * iaw;
        q.a20 -= (gk.gx * gk.gz) * iaw;
        q.a21 -= (gk.gy * gk.gz) * iaw;

        q.b0 -= (gk.gx * gk.gw) * iaw;
        q.b1 -= (gk.gy * gk.gw) * iaw;
        q.b2 -= (gk.gz * gk.gw) * iaw;
    }
}

fn fill_face_quadrics(
    vertex_quadrics: &mut [Quadric],
    mut volume_gradients: Option<&mut [QuadricGrad]>,
    indices: &[u32],
    vertex_positions: &[Vector3],
    remap: &[u32],
) {
    for tri in indices.as_chunks::<3>().0 {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;

        let q = quadric_from_triangle(
            vertex_positions[i0],
            vertex_positions[i1],
            vertex_positions[i2],
            1.0,
        );

        quadric_add(&mut vertex_quadrics[remap[i0] as usize], &q);
        quadric_add(&mut vertex_quadrics[remap[i1] as usize], &q);
        quadric_add(&mut vertex_quadrics[remap[i2] as usize], &q);

        if let Some(ref mut vg) = volume_gradients {
            let gv = quadric_volume_gradient(
                vertex_positions[i0],
                vertex_positions[i1],
                vertex_positions[i2],
            );
            quadric_grad_add(&mut vg[remap[i0] as usize], &gv);
            quadric_grad_add(&mut vg[remap[i1] as usize], &gv);
            quadric_grad_add(&mut vg[remap[i2] as usize], &gv);
        }
    }
}

fn fill_vertex_quadrics(
    vertex_quadrics: &mut [Quadric],
    vertex_positions: &[Vector3],
    vertex_count: usize,
    remap: &[u32],
    vertex_lock: Option<&[u8]>,
    sparse_remap: Option<&[u32]>,
    options: SimplifyOptions,
) {
    let factor = if options.contains(SimplifyOptions::REGULARIZE_LIGHT) {
        1e-2
    } else if options.contains(SimplifyOptions::REGULARIZE) {
        1e-1
    } else {
        1e-7
    };

    for i in 0..vertex_count {
        if remap[i] != i as u32 {
            continue;
        }

        let ri = match sparse_remap {
            Some(sr) => sr[i] as usize,
            None => i,
        };
        let priority = match vertex_lock {
            Some(locks) => (locks[ri] & VertexLock::PRIORITY.bits()) != 0,
            None => false,
        };

        let p = vertex_positions[i];
        let w = vertex_quadrics[i].w * if priority { 1.0 } else { factor };
        let q = quadric_from_point(p.x, p.y, p.z, w);
        quadric_add(&mut vertex_quadrics[i], &q);
    }
}

fn fill_edge_quadrics(
    vertex_quadrics: &mut [Quadric],
    indices: &[u32],
    vertex_positions: &[Vector3],
    remap: &[u32],
    vertex_kind: &[u8],
    loop_arr: &[u32],
    loopback: &[u32],
) {
    const NEXT: [usize; 4] = [1, 2, 0, 1];
    const EDGE_WEIGHT_SEAM: f32 = 0.5;
    const EDGE_WEIGHT_BORDER: f32 = 10.0;

    for tri in indices.as_chunks::<3>().0 {
        for e in 0..3 {
            let i0 = tri[e];
            let i1 = tri[NEXT[e]];

            let k0 = vertex_kind[i0 as usize];
            let k1 = vertex_kind[i1 as usize];

            if k0 == VertexKind::Manifold as u8 || k1 == VertexKind::Manifold as u8 {
                continue;
            }

            if k0 != VertexKind::Border as u8
                && k0 != VertexKind::Seam as u8
                && k0 != VertexKind::Fringe as u8
                && k1 != VertexKind::Border as u8
                && k1 != VertexKind::Seam as u8
                && k1 != VertexKind::Fringe as u8
            {
                continue;
            }

            if (k0 == VertexKind::Border as u8 || k0 == VertexKind::Seam as u8)
                && loop_arr[i0 as usize] != i1
            {
                continue;
            }

            if (k1 == VertexKind::Border as u8 || k1 == VertexKind::Seam as u8)
                && loopback[i1 as usize] != i0
            {
                continue;
            }

            if (k0 == VertexKind::Fringe as u8 || k1 == VertexKind::Fringe as u8)
                && (k0 == VertexKind::Complex as u8 || k1 == VertexKind::Complex as u8)
            {
                continue;
            }

            let i2 = tri[NEXT[e + 1]];
            let edge_weight = if k0 == VertexKind::Seam as u8 || k1 == VertexKind::Seam as u8 {
                EDGE_WEIGHT_SEAM
            } else {
                EDGE_WEIGHT_BORDER
            };

            let mut q = quadric_from_triangle_edge(
                vertex_positions[i0 as usize],
                vertex_positions[i1 as usize],
                vertex_positions[i2 as usize],
                edge_weight,
            );
            let mut qt = quadric_from_triangle(
                vertex_positions[i0 as usize],
                vertex_positions[i1 as usize],
                vertex_positions[i2 as usize],
                edge_weight,
            );
            qt.w = 0.0;
            quadric_add(&mut q, &qt);

            quadric_add(&mut vertex_quadrics[remap[i0 as usize] as usize], &q);
            quadric_add(&mut vertex_quadrics[remap[i1 as usize] as usize], &q);
        }
    }
}

#[cfg(feature = "experimental")]
fn opposite_vertex(adjacency: &EdgeAdjacency, a: u32, b: u32, remap: &[u32], wedge: &[u32]) -> u32 {
    let rb = remap[b as usize];
    let mut v = a;
    let mut r = EMPTY_U32;
    loop {
        for edge in adjacency.edges(v as usize) {
            if remap[edge.next as usize] == rb {
                r = if r == EMPTY_U32 { edge.prev } else { a };
            }
        }
        v = wedge[v as usize];
        if v == a {
            break;
        }
    }
    if r == a {
        EMPTY_U32
    } else {
        r
    }
}

#[cfg(feature = "experimental")]
fn fill_fold_quadrics(
    vertex_quadrics: &mut [Quadric],
    adjacency: &EdgeAdjacency,
    vertex_positions: &[Vector3],
    vertex_count: usize,
    remap: &[u32],
    wedge: &[u32],
) {
    for i0 in 0..vertex_count {
        for edge in adjacency.edges(i0) {
            let i1 = edge.next;
            let i2 = edge.prev;

            if remap[i1 as usize] > remap[i0] {
                continue;
            }

            let i3 = opposite_vertex(adjacency, i1, i0 as u32, remap, wedge);
            if i3 == EMPTY_U32 {
                continue;
            }

            let p0 = vertex_positions[i0];
            let p1 = vertex_positions[i1 as usize];
            let p2 = vertex_positions[i2 as usize];
            let p3 = vertex_positions[i3 as usize];

            let p10 = Vector3 {
                x: p1.x - p0.x,
                y: p1.y - p0.y,
                z: p1.z - p0.z,
            };
            let p20 = Vector3 {
                x: p2.x - p0.x,
                y: p2.y - p0.y,
                z: p2.z - p0.z,
            };
            let p30 = Vector3 {
                x: p3.x - p0.x,
                y: p3.y - p0.y,
                z: p3.z - p0.z,
            };

            let normal = Vector3 {
                x: p10.y * p20.z - p10.z * p20.y,
                y: p10.z * p20.x - p10.x * p20.z,
                z: p10.x * p20.y - p10.y * p20.x,
            };
            let opposite = Vector3 {
                x: p30.y * p10.z - p30.z * p10.y,
                y: p30.z * p10.x - p30.x * p10.z,
                z: p30.x * p10.y - p30.y * p10.x,
            };

            let nl = sqrt_f32(normal.x * normal.x + normal.y * normal.y + normal.z * normal.z);
            let ol = sqrt_f32(
                opposite.x * opposite.x + opposite.y * opposite.y + opposite.z * opposite.z,
            );

            if normal.x * opposite.x + normal.y * opposite.y + normal.z * opposite.z
                >= -0.85 * nl * ol
            {
                continue;
            }

            let mut q = quadric_from_triangle_edge(p0, p1, p2, 1.0);
            let qo = quadric_from_triangle_edge(p0, p1, p3, 1.0);
            quadric_add(&mut q, &qo);

            quadric_add(&mut vertex_quadrics[remap[i0] as usize], &q);
            quadric_add(&mut vertex_quadrics[remap[i1 as usize] as usize], &q);
        }
    }
}

fn fill_attribute_quadrics(
    attribute_quadrics: &mut [Quadric],
    attribute_gradients: &mut [QuadricGrad],
    indices: &[u32],
    vertex_positions: &[Vector3],
    vertex_attributes: &[f32],
    attribute_count: usize,
) {
    let mut g = [QuadricGrad::default(); MAX_ATTRIBUTES];
    for tri in indices.as_chunks::<3>().0 {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;

        let qa = quadric_from_attributes(
            &mut g[..attribute_count],
            vertex_positions[i0],
            vertex_positions[i1],
            vertex_positions[i2],
            &vertex_attributes[i0 * attribute_count..],
            &vertex_attributes[i1 * attribute_count..],
            &vertex_attributes[i2 * attribute_count..],
            attribute_count,
        );

        quadric_add(&mut attribute_quadrics[i0], &qa);
        quadric_add(&mut attribute_quadrics[i1], &qa);
        quadric_add(&mut attribute_quadrics[i2], &qa);

        quadric_grad_add_slice(
            &mut attribute_gradients[i0 * attribute_count..(i0 + 1) * attribute_count],
            &g[..attribute_count],
        );
        quadric_grad_add_slice(
            &mut attribute_gradients[i1 * attribute_count..(i1 + 1) * attribute_count],
            &g[..attribute_count],
        );
        quadric_grad_add_slice(
            &mut attribute_gradients[i2 * attribute_count..(i2 + 1) * attribute_count],
            &g[..attribute_count],
        );
    }
}

#[inline]
fn has_triangle_flip(a: Vector3, b: Vector3, c: Vector3, d: Vector3) -> bool {
    let eb = Vector3 {
        x: b.x - a.x,
        y: b.y - a.y,
        z: b.z - a.z,
    };
    let ec = Vector3 {
        x: c.x - a.x,
        y: c.y - a.y,
        z: c.z - a.z,
    };
    let ed = Vector3 {
        x: d.x - a.x,
        y: d.y - a.y,
        z: d.z - a.z,
    };

    let nbc = Vector3 {
        x: eb.y * ec.z - eb.z * ec.y,
        y: eb.z * ec.x - eb.x * ec.z,
        z: eb.x * ec.y - eb.y * ec.x,
    };
    let nbd = Vector3 {
        x: eb.y * ed.z - eb.z * ed.y,
        y: eb.z * ed.x - eb.x * ed.z,
        z: eb.x * ed.y - eb.y * ed.x,
    };

    let ndp = nbc.x * nbd.x + nbc.y * nbd.y + nbc.z * nbd.z;
    let abc = nbc.x * nbc.x + nbc.y * nbc.y + nbc.z * nbc.z;
    let abd = nbd.x * nbd.x + nbd.y * nbd.y + nbd.z * nbd.z;

    ndp <= 0.25 * sqrt_f32(abc * abd)
}

fn has_triangle_flips_collapse(
    adjacency: &EdgeAdjacency,
    vertex_positions: &[Vector3],
    collapse_remap: &[u32],
    i0: u32,
    i1: u32,
) -> bool {
    debug_assert_eq!(collapse_remap[i0 as usize], i0);
    debug_assert_eq!(collapse_remap[i1 as usize], i1);

    let v0 = vertex_positions[i0 as usize];
    let v1 = vertex_positions[i1 as usize];

    for edge in adjacency.edges(i0 as usize) {
        let a = collapse_remap[edge.next as usize];
        let b = collapse_remap[edge.prev as usize];

        if a == i1 || b == i1 || a == b {
            continue;
        }

        if has_triangle_flip(
            vertex_positions[a as usize],
            vertex_positions[b as usize],
            v0,
            v1,
        ) {
            return true;
        }
    }

    false
}

fn has_triangle_flips_solve(
    adjacency: &EdgeAdjacency,
    vertex_positions: &[Vector3],
    i0: u32,
    v1: Vector3,
) -> bool {
    let v0 = vertex_positions[i0 as usize];
    for edge in adjacency.edges(i0 as usize) {
        let a = edge.next as usize;
        let b = edge.prev as usize;
        if has_triangle_flip(vertex_positions[a], vertex_positions[b], v0, v1) {
            return true;
        }
    }
    false
}

fn get_neighborhood_radius(
    adjacency: &EdgeAdjacency,
    vertex_positions: &[Vector3],
    i0: usize,
) -> f32 {
    let v0 = vertex_positions[i0];
    let mut result = 0.0f32;

    for edge in adjacency.edges(i0) {
        let va = vertex_positions[edge.next as usize];
        let vb = vertex_positions[edge.prev as usize];

        let da = (va.x - v0.x) * (va.x - v0.x)
            + (va.y - v0.y) * (va.y - v0.y)
            + (va.z - v0.z) * (va.z - v0.z);
        let db = (vb.x - v0.x) * (vb.x - v0.x)
            + (vb.y - v0.y) * (vb.y - v0.y)
            + (vb.z - v0.z) * (vb.z - v0.z);

        if result < da {
            result = da;
        }
        if result < db {
            result = db;
        }
    }

    sqrt_f32(result)
}

#[inline]
fn get_complex_target(
    v: u32,
    target: u32,
    remap: &[u32],
    loop_arr: &[u32],
    loopback: &[u32],
) -> u32 {
    let r = remap[target as usize];
    let lv = loop_arr[v as usize];
    let lbv = loopback[v as usize];
    if lv != EMPTY_U32 && remap[lv as usize] == r {
        lv
    } else if lbv != EMPTY_U32 && remap[lbv as usize] == r {
        lbv
    } else {
        target
    }
}

fn bound_edge_collapses(
    adjacency: &EdgeAdjacency,
    vertex_count: usize,
    index_count: usize,
    vertex_kind: &[u8],
) -> usize {
    let mut dual_count = 0usize;
    for (i, &k) in vertex_kind.iter().enumerate().take(vertex_count) {
        let e = adjacency.edges(i).len();
        if k == VertexKind::Manifold as u8 || k == VertexKind::Seam as u8 {
            dual_count += e;
        }
    }
    debug_assert!(dual_count <= index_count);
    (index_count - dual_count / 2) + 3
}

fn pick_edge_collapses(
    collapses: &mut [Collapse],
    indices: &[u32],
    remap: &[u32],
    vertex_kind: &[u8],
    loop_arr: &[u32],
    loopback: &[u32],
) -> usize {
    const NEXT: [usize; 3] = [1, 2, 0];
    let collapse_capacity = collapses.len();
    let mut collapse_count = 0usize;

    for tri in indices.as_chunks::<3>().0 {
        if collapse_count + 3 > collapse_capacity {
            break;
        }

        for e in 0..3 {
            let i0 = tri[e];
            let i1 = tri[NEXT[e]];

            if remap[i0 as usize] == remap[i1 as usize] {
                continue;
            }

            let k0 = vertex_kind[i0 as usize] as usize;
            let k1 = vertex_kind[i1 as usize] as usize;

            if (CAN_COLLAPSE[k0][k1] | CAN_COLLAPSE[k1][k0]) == 0 {
                continue;
            }

            if HAS_OPPOSITE[k0][k1] != 0 && remap[i1 as usize] > remap[i0 as usize] {
                continue;
            }

            if (k0 == VertexKind::Border as usize || k0 == VertexKind::Seam as usize)
                && k1 != VertexKind::Manifold as usize
                && loop_arr[i0 as usize] != i1
            {
                continue;
            }
            if (k1 == VertexKind::Border as usize || k1 == VertexKind::Seam as usize)
                && k0 != VertexKind::Manifold as usize
                && loopback[i1 as usize] != i0
            {
                continue;
            }

            if (CAN_COLLAPSE[k0][k1] & CAN_COLLAPSE[k1][k0]) != 0 {
                collapses[collapse_count] = Collapse {
                    v0: i0,
                    v1: i1,
                    error_or_bidi: 1,
                };
                collapse_count += 1;
            } else {
                let (e0, e1) = if CAN_COLLAPSE[k0][k1] != 0 {
                    (i0, i1)
                } else {
                    (i1, i0)
                };
                collapses[collapse_count] = Collapse {
                    v0: e0,
                    v1: e1,
                    error_or_bidi: 0,
                };
                collapse_count += 1;
            }
        }
    }

    collapse_count
}

fn rank_edge_collapses(
    collapses: &mut [Collapse],
    vertex_positions: &[Vector3],
    vertex_attributes: &[f32],
    vertex_quadrics: &[Quadric],
    attribute_quadrics: &[Quadric],
    attribute_gradients: &[QuadricGrad],
    attribute_count: usize,
    remap: &[u32],
    wedge: &[u32],
    vertex_kind: &[u8],
    loop_arr: &[u32],
    loopback: &[u32],
    clamped: bool,
) {
    for c in collapses.iter_mut() {
        let i0 = c.v0;
        let i1 = c.v1;
        let bidi = c.bidi();

        let mut ei = quadric_error(
            &vertex_quadrics[remap[i0 as usize] as usize],
            vertex_positions[i1 as usize],
        );
        let mut ej = if bidi {
            quadric_error(
                &vertex_quadrics[remap[i1 as usize] as usize],
                vertex_positions[i0 as usize],
            )
        } else {
            FLT_MAX
        };

        if attribute_count > 0 {
            ei += quadric_error_attr(
                &attribute_quadrics[i0 as usize],
                &attribute_gradients[i0 as usize * attribute_count..],
                attribute_count,
                vertex_positions[i1 as usize],
                &vertex_attributes[i1 as usize * attribute_count..],
                clamped,
            );
            if bidi {
                ej += quadric_error_attr(
                    &attribute_quadrics[i1 as usize],
                    &attribute_gradients[i1 as usize * attribute_count..],
                    attribute_count,
                    vertex_positions[i0 as usize],
                    &vertex_attributes[i0 as usize * attribute_count..],
                    clamped,
                );
            }

            if vertex_kind[i0 as usize] == VertexKind::Seam as u8 {
                let s0 = wedge[i0 as usize];
                let s1_raw = if loop_arr[i0 as usize] == i1 {
                    loopback[s0 as usize]
                } else {
                    loop_arr[s0 as usize]
                };
                debug_assert_eq!(wedge[s0 as usize], i0);
                debug_assert!(s1_raw != EMPTY_U32 && remap[s1_raw as usize] == remap[i1 as usize]);

                let s1 = if s1_raw != EMPTY_U32 {
                    s1_raw
                } else {
                    wedge[i1 as usize]
                };

                ei += quadric_error_attr(
                    &attribute_quadrics[s0 as usize],
                    &attribute_gradients[s0 as usize * attribute_count..],
                    attribute_count,
                    vertex_positions[s1 as usize],
                    &vertex_attributes[s1 as usize * attribute_count..],
                    clamped,
                );
                if bidi {
                    ej += quadric_error_attr(
                        &attribute_quadrics[s1 as usize],
                        &attribute_gradients[s1 as usize * attribute_count..],
                        attribute_count,
                        vertex_positions[s0 as usize],
                        &vertex_attributes[s0 as usize * attribute_count..],
                        clamped,
                    );
                }
            } else {
                if vertex_kind[i0 as usize] == VertexKind::Complex as u8
                    || vertex_kind[i0 as usize] == VertexKind::Fringe as u8
                {
                    let mut v = wedge[i0 as usize];
                    while v != i0 {
                        let t = get_complex_target(v, i1, remap, loop_arr, loopback);
                        ei += quadric_error_attr(
                            &attribute_quadrics[v as usize],
                            &attribute_gradients[v as usize * attribute_count..],
                            attribute_count,
                            vertex_positions[t as usize],
                            &vertex_attributes[t as usize * attribute_count..],
                            clamped,
                        );
                        v = wedge[v as usize];
                    }
                }

                if (vertex_kind[i1 as usize] == VertexKind::Complex as u8
                    || vertex_kind[i1 as usize] == VertexKind::Fringe as u8)
                    && bidi
                {
                    let mut v = wedge[i1 as usize];
                    while v != i1 {
                        let t = get_complex_target(v, i0, remap, loop_arr, loopback);
                        ej += quadric_error_attr(
                            &attribute_quadrics[v as usize],
                            &attribute_gradients[v as usize * attribute_count..],
                            attribute_count,
                            vertex_positions[t as usize],
                            &vertex_attributes[t as usize * attribute_count..],
                            clamped,
                        );
                        v = wedge[v as usize];
                    }
                }
            }
        }

        let rev = bidi && (ej < ei);
        c.v0 = if rev { i1 } else { i0 };
        c.v1 = if rev { i0 } else { i1 };
        c.set_error(if ej < ei { ej } else { ei });
    }
}

fn sort_edge_collapses(sort_order: &mut [u32], collapses: &[Collapse]) {
    const SORT_BITS: u32 = 12;
    const SORT_BINS: usize = 2048 + 512;

    let mut histogram = [0u32; SORT_BINS];

    for c in collapses {
        let error = c.error_ui();
        let key = ((error << 1) >> (32 - SORT_BITS)) as usize;
        let key = key.min(SORT_BINS - 1);
        histogram[key] += 1;
    }

    let mut histogram_sum = 0usize;
    for slot in &mut histogram {
        let count = *slot as usize;
        *slot = histogram_sum as u32;
        histogram_sum += count;
    }
    debug_assert_eq!(histogram_sum, collapses.len());

    for (i, c) in collapses.iter().enumerate() {
        let error = c.error_ui();
        let key = ((error << 1) >> (32 - SORT_BITS)) as usize;
        let key = key.min(SORT_BINS - 1);
        sort_order[histogram[key] as usize] = i as u32;
        histogram[key] += 1;
    }
}

fn perform_edge_collapses(
    collapse_remap: &mut [u32],
    collapse_locked: &mut [u8],
    collapses: &[Collapse],
    collapse_order: &[u32],
    remap: &[u32],
    wedge: &[u32],
    vertex_kind: &[u8],
    loop_arr: &[u32],
    loopback: &[u32],
    vertex_positions: &[Vector3],
    adjacency: &EdgeAdjacency,
    triangle_collapse_goal: usize,
    error_limit: f32,
    result_error: &mut f32,
) -> usize {
    let mut edge_collapses = 0usize;
    let mut triangle_collapses = 0usize;
    let mut edge_collapse_goal = triangle_collapse_goal / 2;

    for &order_idx in collapse_order {
        let c = collapses[order_idx as usize];
        let cerr = c.error();

        if cerr > error_limit {
            break;
        }
        if triangle_collapses >= triangle_collapse_goal {
            break;
        }

        let error_goal = if edge_collapse_goal < collapses.len() {
            1.5 * collapses[collapse_order[edge_collapse_goal] as usize].error()
        } else {
            FLT_MAX
        };

        if cerr > error_goal
            && cerr > *result_error
            && triangle_collapses > triangle_collapse_goal / 6
        {
            break;
        }

        let i0 = c.v0;
        let i1 = c.v1;

        let r0 = remap[i0 as usize];
        let r1 = remap[i1 as usize];
        let kind = vertex_kind[i0 as usize];

        if (collapse_locked[r0 as usize] | collapse_locked[r1 as usize]) != 0 {
            continue;
        }

        if has_triangle_flips_collapse(adjacency, vertex_positions, collapse_remap, r0, r1) {
            edge_collapse_goal += 1;
            continue;
        }

        debug_assert_eq!(collapse_remap[r0 as usize], r0);
        debug_assert_eq!(collapse_remap[r1 as usize], r1);

        if kind == VertexKind::Complex as u8 || kind == VertexKind::Fringe as u8 {
            collapse_remap[i0 as usize] = i1;
            let mut v = wedge[i0 as usize];
            while v != i0 {
                collapse_remap[v as usize] = get_complex_target(v, i1, remap, loop_arr, loopback);
                v = wedge[v as usize];
            }
        } else if kind == VertexKind::Seam as u8 {
            let s0 = wedge[i0 as usize];
            let s1_raw = if loop_arr[i0 as usize] == i1 {
                loopback[s0 as usize]
            } else {
                loop_arr[s0 as usize]
            };
            debug_assert_eq!(wedge[s0 as usize], i0);
            debug_assert!(s1_raw != EMPTY_U32 && remap[s1_raw as usize] == r1);
            debug_assert!(kind != vertex_kind[i1 as usize] || s1_raw == wedge[i1 as usize]);
            debug_assert!(loop_arr[i0 as usize] == i1 || loopback[i0 as usize] == i1);
            debug_assert!(loop_arr[s0 as usize] == s1_raw || loopback[s0 as usize] == s1_raw);

            let s1 = if s1_raw != EMPTY_U32 {
                s1_raw
            } else {
                wedge[i1 as usize]
            };

            collapse_remap[i0 as usize] = i1;
            collapse_remap[s0 as usize] = s1;
        } else {
            debug_assert_eq!(wedge[i0 as usize], i0);
            collapse_remap[i0 as usize] = i1;
        }

        collapse_locked[r0 as usize] = 1;
        collapse_locked[r1 as usize] = 1;

        triangle_collapses += if kind == VertexKind::Border as u8 {
            1
        } else {
            2
        };
        edge_collapses += 1;

        if *result_error < cerr {
            *result_error = cerr;
        }
    }

    edge_collapses
}

fn update_quadrics(
    collapse_remap: &[u32],
    vertex_count: usize,
    vertex_quadrics: &mut [Quadric],
    mut volume_gradients: Option<&mut [QuadricGrad]>,
    attribute_quadrics: &mut [Quadric],
    attribute_gradients: &mut [QuadricGrad],
    attribute_count: usize,
    vertex_positions: &[Vector3],
    remap: &[u32],
    vertex_error: &mut f32,
) {
    for (i, &i1_u32) in collapse_remap.iter().enumerate().take(vertex_count) {
        if i1_u32 == i as u32 {
            continue;
        }

        let i0 = i;
        let i1 = i1_u32 as usize;

        let r0 = remap[i0] as usize;
        let r1 = remap[i1] as usize;

        if i0 == r0 {
            let q0 = vertex_quadrics[r0];
            quadric_add(&mut vertex_quadrics[r1], &q0);

            if let Some(ref mut vg) = volume_gradients {
                let gv0 = vg[r0];
                quadric_grad_add(&mut vg[r1], &gv0);
            }
        }

        if attribute_count > 0 {
            let qa0 = attribute_quadrics[i0];
            quadric_add(&mut attribute_quadrics[i1], &qa0);

            let src_start = i0 * attribute_count;
            let dst_start = i1 * attribute_count;
            for k in 0..attribute_count {
                let g0 = attribute_gradients[src_start + k];
                quadric_grad_add(&mut attribute_gradients[dst_start + k], &g0);
            }

            if i0 == r0 {
                let derr = quadric_error(&vertex_quadrics[r0], vertex_positions[r1]);
                if *vertex_error < derr {
                    *vertex_error = derr;
                }
            }
        }
    }
}

fn solve_positions(
    vertex_positions: &mut [Vector3],
    vertex_count: usize,
    vertex_quadrics: &[Quadric],
    volume_gradients: Option<&[QuadricGrad]>,
    attribute_quadrics: &[Quadric],
    attribute_gradients: &[QuadricGrad],
    attribute_count: usize,
    remap: &[u32],
    wedge: &[u32],
    adjacency: &EdgeAdjacency,
    vertex_kind: &[u8],
    vertex_update: &[u8],
) {
    for i in 0..vertex_count {
        if vertex_update[i] == 0 {
            continue;
        }

        if vertex_kind[i] != VertexKind::Manifold as u8
            && vertex_kind[i] != VertexKind::Complex as u8
        {
            continue;
        }

        if remap[i] != i as u32 {
            vertex_positions[i] = vertex_positions[remap[i] as usize];
            continue;
        }

        let vp = vertex_positions[i];
        let mut q = vertex_quadrics[i];
        let mut gv = QuadricGrad::default();

        let r = quadric_from_point(vp.x, vp.y, vp.z, q.w * 1e-4);
        quadric_add(&mut q, &r);

        if attribute_count > 0 {
            let mut v = i as u32;
            loop {
                quadric_reduce_attributes(
                    &mut q,
                    &attribute_quadrics[v as usize],
                    &attribute_gradients
                        [v as usize * attribute_count..(v as usize + 1) * attribute_count],
                );
                v = wedge[v as usize];
                if v == i as u32 {
                    break;
                }
            }

            if let Some(vg) = volume_gradients {
                gv = vg[i];
            }
        }

        let Some(p) = quadric_solve(&q, &gv) else {
            continue;
        };

        let nr = get_neighborhood_radius(adjacency, vertex_positions, i);
        let dp =
            (p.x - vp.x) * (p.x - vp.x) + (p.y - vp.y) * (p.y - vp.y) + (p.z - vp.z) * (p.z - vp.z);

        if dp > nr * nr {
            continue;
        }

        if has_triangle_flips_solve(adjacency, vertex_positions, i as u32, p) {
            continue;
        }

        if quadric_error(&vertex_quadrics[i], p)
            > quadric_error(&vertex_quadrics[i], vp) * 1.5 + 1e-6
        {
            continue;
        }

        vertex_positions[i] = p;
    }
}

fn solve_attributes(
    vertex_positions: &[Vector3],
    vertex_attributes: &mut [f32],
    vertex_count: usize,
    attribute_quadrics: &[Quadric],
    attribute_gradients: &[QuadricGrad],
    attribute_count: usize,
    remap: &[u32],
    wedge: &[u32],
    vertex_kind: &[u8],
    vertex_update: &[u8],
) {
    for i in 0..vertex_count {
        if vertex_update[i] == 0 {
            continue;
        }
        if remap[i] != i as u32 {
            continue;
        }

        for k in 0..attribute_count {
            let mut shared = EMPTY_U32;

            if vertex_kind[i] == VertexKind::Complex as u8
                || vertex_kind[i] == VertexKind::Fringe as u8
            {
                shared = i as u32;
                let mut v = wedge[i];
                while v != i as u32 {
                    if vertex_attributes[v as usize * attribute_count + k]
                        != vertex_attributes[i * attribute_count + k]
                    {
                        shared = EMPTY_U32;
                    } else if shared != EMPTY_U32
                        && attribute_quadrics[v as usize].w > attribute_quadrics[shared as usize].w
                    {
                        shared = v;
                    }
                    v = wedge[v as usize];
                }
            }

            let mut v = i as u32;
            loop {
                let r = if shared == EMPTY_U32 { v } else { shared } as usize;
                let p = vertex_positions[i];
                let a = &attribute_quadrics[r];
                let g = &attribute_gradients[r * attribute_count + k];

                let iw = if a.w == 0.0 { 0.0 } else { 1.0 / a.w };
                let av = (g.gx * p.x + g.gy * p.y + g.gz * p.z + g.gw) * iw;

                vertex_attributes[v as usize * attribute_count + k] = av;
                v = wedge[v as usize];
                if v == i as u32 {
                    break;
                }
            }
        }
    }
}

fn remap_index_buffer(
    indices: &mut [u32],
    index_count: usize,
    collapse_remap: &[u32],
    remap: &[u32],
) -> usize {
    let mut write = 0usize;
    let mut i = 0usize;
    while i < index_count {
        let v0 = collapse_remap[indices[i] as usize];
        let v1 = collapse_remap[indices[i + 1] as usize];
        let v2 = collapse_remap[indices[i + 2] as usize];

        debug_assert_eq!(collapse_remap[v0 as usize], v0);
        debug_assert_eq!(collapse_remap[v1 as usize], v1);
        debug_assert_eq!(collapse_remap[v2 as usize], v2);

        let r0 = remap[v0 as usize];
        let r1 = remap[v1 as usize];
        let r2 = remap[v2 as usize];

        if r0 != r1 && r0 != r2 && r1 != r2 {
            indices[write] = v0;
            indices[write + 1] = v1;
            indices[write + 2] = v2;
            write += 3;
        }
        i += 3;
    }
    write
}

fn remap_edge_loops(loop_arr: &mut [u32], collapse_remap: &[u32]) {
    for i in 0..loop_arr.len() {
        let l = loop_arr[i];
        if l != EMPTY_U32 {
            let r = collapse_remap[l as usize];
            if i as u32 == r {
                let ll = loop_arr[l as usize];
                loop_arr[i] = if ll != EMPTY_U32 {
                    collapse_remap[ll as usize]
                } else {
                    EMPTY_U32
                };
            } else {
                loop_arr[i] = r;
            }
        }
    }
}

#[inline]
fn follow(parents: &mut [u32], mut index: u32) -> u32 {
    while index != parents[index as usize] {
        let parent = parents[index as usize];
        parents[index as usize] = parents[parent as usize];
        index = parent;
    }
    index
}

fn build_components(
    components: &mut [u32],
    vertex_count: usize,
    indices: &[u32],
    remap: &[u32],
) -> usize {
    const NEXT: [usize; 4] = [1, 2, 0, 1];

    for (i, c) in components.iter_mut().enumerate().take(vertex_count) {
        *c = i as u32;
    }

    for tri in indices.as_chunks::<3>().0 {
        for e in 0..3 {
            let i0 = tri[e];
            let i1 = tri[NEXT[e]];

            let mut r0 = remap[i0 as usize];
            let mut r1 = remap[i1 as usize];

            r0 = follow(components, r0);
            r1 = follow(components, r1);

            if r0 != r1 {
                if r0 < r1 {
                    components[r1 as usize] = r0;
                } else {
                    components[r0 as usize] = r1;
                }
            }
        }
    }

    for i in 0..vertex_count {
        if remap[i] == i as u32 {
            components[i] = follow(components, i as u32);
        }
    }

    let mut next_component = 0u32;
    for i in 0..vertex_count {
        if remap[i] == i as u32 {
            let root = components[i] as usize;
            debug_assert!(root <= i);
            components[i] = if root == i {
                let id = next_component;
                next_component += 1;
                id
            } else {
                components[root]
            };
        } else {
            debug_assert!(remap[i] < i as u32);
            components[i] = components[remap[i] as usize];
        }
    }

    next_component as usize
}

fn measure_components(
    component_errors: &mut [f32],
    component_count: usize,
    components: &[u32],
    vertex_positions: &[Vector3],
) {
    component_errors[..component_count * 4].fill(0.0);

    for (&c, &v) in components.iter().zip(vertex_positions.iter()) {
        let ci = c as usize;
        debug_assert!(ci < component_count);
        component_errors[ci * 4] += v.x;
        component_errors[ci * 4 + 1] += v.y;
        component_errors[ci * 4 + 2] += v.z;
        component_errors[ci * 4 + 3] += 1.0;
    }

    for i in 0..component_count {
        let w = component_errors[i * 4 + 3];
        let iw = if w == 0.0 { 0.0 } else { 1.0 / w };
        component_errors[i * 4] *= iw;
        component_errors[i * 4 + 1] *= iw;
        component_errors[i * 4 + 2] *= iw;
        component_errors[i * 4 + 3] = 0.0;
    }

    for (&c, &v) in components.iter().zip(vertex_positions.iter()) {
        let ci = c as usize;
        let dx = v.x - component_errors[ci * 4];
        let dy = v.y - component_errors[ci * 4 + 1];
        let dz = v.z - component_errors[ci * 4 + 2];
        let r = dx * dx + dy * dy + dz * dz;
        if component_errors[ci * 4 + 3] < r {
            component_errors[ci * 4 + 3] = r;
        }
    }

    for i in 0..component_count {
        component_errors[i] = component_errors[i * 4 + 3];
    }
}

fn prune_components(
    indices: &mut [u32],
    index_count: usize,
    components: &[u32],
    component_errors: &[f32],
    error_cutoff: f32,
    nexterror: &mut f32,
) -> usize {
    let mut write = 0usize;
    let mut min_error = FLT_MAX;

    let mut i = 0usize;
    while i < index_count {
        let v0 = indices[i];
        let v1 = indices[i + 1];
        let v2 = indices[i + 2];
        let c = components[v0 as usize] as usize;
        debug_assert_eq!(c, components[v1 as usize] as usize);
        debug_assert_eq!(c, components[v2 as usize] as usize);

        if component_errors[c] > error_cutoff {
            if min_error > component_errors[c] {
                min_error = component_errors[c];
            }
            indices[write] = v0;
            indices[write + 1] = v1;
            indices[write + 2] = v2;
            write += 3;
        }
        i += 3;
    }

    *nexterror = min_error;
    write
}

#[inline]
fn cell_hash(vertex_ids: Option<&[u32]>, i: u32) -> usize {
    let mut h = match vertex_ids {
        Some(ids) => ids[i as usize],
        None => i,
    };
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    h as usize
}

fn compute_vertex_ids(
    vertex_ids: &mut [u32],
    vertex_positions: &[Vector3],
    vertex_lock: Option<&[u8]>,
    grid_size: i32,
) {
    debug_assert!((1..=1024).contains(&grid_size));
    let cell_scale = (grid_size - 1) as f32;

    for (i, &v) in vertex_positions.iter().enumerate() {
        let xi = (v.x * cell_scale + 0.5) as i32;
        let yi = (v.y * cell_scale + 0.5) as i32;
        let zi = (v.z * cell_scale + 0.5) as i32;

        let locked = match vertex_lock {
            Some(locks) => (locks[i] & VertexLock::LOCK.bits()) != 0,
            None => false,
        };

        if locked {
            vertex_ids[i] = (1u32 << 30) | (i as u32);
        } else {
            vertex_ids[i] = ((xi as u32) << 20) | ((yi as u32) << 10) | (zi as u32);
        }
    }
}

fn count_triangles(vertex_ids: &[u32], indices: &[u32]) -> usize {
    let mut result = 0usize;
    for tri in indices.as_chunks::<3>().0 {
        let id0 = vertex_ids[tri[0] as usize];
        let id1 = vertex_ids[tri[1] as usize];
        let id2 = vertex_ids[tri[2] as usize];
        if id0 != id1 && id0 != id2 && id1 != id2 {
            result += 1;
        }
    }
    result
}

fn fill_vertex_cells(table: &mut [u32], vertex_cells: &mut [u32], vertex_ids: &[u32]) -> usize {
    table.fill(EMPTY_U32);
    let mut result = 0usize;

    for i in 0..vertex_ids.len() {
        let key = i as u32;
        let bucket = hash_lookup(
            table,
            &key,
            EMPTY_U32,
            |&k| cell_hash(Some(vertex_ids), k),
            |&a, &b| vertex_ids[a as usize] == vertex_ids[b as usize],
        );

        if table[bucket] == EMPTY_U32 {
            table[bucket] = key;
            vertex_cells[i] = result as u32;
            result += 1;
        } else {
            vertex_cells[i] = vertex_cells[table[bucket] as usize];
        }
    }

    result
}

fn count_vertex_cells(table: &mut [u32], vertex_ids: &[u32]) -> usize {
    table.fill(EMPTY_U32);
    let mut result = 0usize;

    for &id in vertex_ids {
        let bucket = hash_lookup(
            table,
            &id,
            EMPTY_U32,
            |&k| cell_hash(None, k),
            |&a, &b| a == b,
        );
        if table[bucket] == EMPTY_U32 {
            result += 1;
        }
        table[bucket] = id;
    }

    result
}

fn fill_cell_quadrics(
    cell_quadrics: &mut [Quadric],
    indices: &[u32],
    vertex_positions: &[Vector3],
    vertex_cells: &[u32],
) {
    for tri in indices.as_chunks::<3>().0 {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;

        let c0 = vertex_cells[i0] as usize;
        let c1 = vertex_cells[i1] as usize;
        let c2 = vertex_cells[i2] as usize;

        let single_cell = c0 == c1 && c0 == c2;
        let q = quadric_from_triangle(
            vertex_positions[i0],
            vertex_positions[i1],
            vertex_positions[i2],
            if single_cell { 3.0 } else { 1.0 },
        );

        if single_cell {
            quadric_add(&mut cell_quadrics[c0], &q);
        } else {
            quadric_add(&mut cell_quadrics[c0], &q);
            quadric_add(&mut cell_quadrics[c1], &q);
            quadric_add(&mut cell_quadrics[c2], &q);
        }
    }
}

fn fill_cell_reservoirs(
    cell_reservoirs: &mut [Reservoir],
    vertex_positions: &[Vector3],
    colors: Option<(&[u8], usize)>,
    vertex_cells: &[u32],
) {
    for (i, &v) in vertex_positions.iter().enumerate() {
        let cell = vertex_cells[i] as usize;
        let r = &mut cell_reservoirs[cell];
        let color = match colors {
            Some((bytes, stride)) => read_pos(bytes, stride, i),
            None => [0.0, 0.0, 0.0],
        };

        r.x += v.x;
        r.y += v.y;
        r.z += v.z;
        r.r += color[0];
        r.g += color[1];
        r.b += color[2];
        r.w += 1.0;
    }

    for r in cell_reservoirs.iter_mut() {
        let iw = if r.w == 0.0 { 0.0 } else { 1.0 / r.w };
        r.x *= iw;
        r.y *= iw;
        r.z *= iw;
        r.r *= iw;
        r.g *= iw;
        r.b *= iw;
    }
}

fn fill_cell_remap_quadric(
    cell_remap: &mut [u32],
    cell_errors: &mut [f32],
    vertex_cells: &[u32],
    cell_quadrics: &[Quadric],
    vertex_positions: &[Vector3],
) {
    cell_remap.fill(EMPTY_U32);
    for (i, &pos) in vertex_positions.iter().enumerate() {
        let cell = vertex_cells[i] as usize;
        let error = quadric_error(&cell_quadrics[cell], pos);
        if cell_remap[cell] == EMPTY_U32 || cell_errors[cell] > error {
            cell_remap[cell] = i as u32;
            cell_errors[cell] = error;
        }
    }
}

fn fill_cell_remap_reservoir(
    cell_remap: &mut [u32],
    cell_errors: &mut [f32],
    vertex_cells: &[u32],
    cell_reservoirs: &[Reservoir],
    vertex_positions: &[Vector3],
    colors: Option<(&[u8], usize)>,
    color_weight: f32,
) {
    cell_remap.fill(EMPTY_U32);
    for (i, &v) in vertex_positions.iter().enumerate() {
        let cell = vertex_cells[i] as usize;
        let r = cell_reservoirs[cell];
        let color = match colors {
            Some((bytes, stride)) => read_pos(bytes, stride, i),
            None => [0.0, 0.0, 0.0],
        };

        let pos_error =
            (v.x - r.x) * (v.x - r.x) + (v.y - r.y) * (v.y - r.y) + (v.z - r.z) * (v.z - r.z);
        let col_error = (color[0] - r.r) * (color[0] - r.r)
            + (color[1] - r.g) * (color[1] - r.g)
            + (color[2] - r.b) * (color[2] - r.b);
        let error = pos_error + color_weight * col_error;

        if cell_remap[cell] == EMPTY_U32 || cell_errors[cell] > error {
            cell_remap[cell] = i as u32;
            cell_errors[cell] = error;
        }
    }
}

#[inline]
fn triangle_hash(indices: &[u32], i: u32) -> usize {
    let base = i as usize * 3;
    hash_teschner(
        indices[base] as i32,
        indices[base + 1] as i32,
        indices[base + 2] as i32,
    ) as usize
}

#[inline]
fn triangle_equal(indices: &[u32], lhs: u32, rhs: u32) -> bool {
    let lb = lhs as usize * 3;
    let rb = rhs as usize * 3;
    indices[lb] == indices[rb]
        && indices[lb + 1] == indices[rb + 1]
        && indices[lb + 2] == indices[rb + 2]
}

fn filter_triangles(
    destination: &mut [u32],
    tritable: &mut [u32],
    indices: &[u32],
    vertex_cells: &[u32],
    cell_remap: &[u32],
) -> usize {
    tritable.fill(EMPTY_U32);
    let mut result = 0usize;

    for tri in indices.as_chunks::<3>().0 {
        let c0 = vertex_cells[tri[0] as usize] as usize;
        let c1 = vertex_cells[tri[1] as usize] as usize;
        let c2 = vertex_cells[tri[2] as usize] as usize;

        if c0 != c1 && c0 != c2 && c1 != c2 {
            let mut a = cell_remap[c0];
            let mut b = cell_remap[c1];
            let mut c = cell_remap[c2];

            if b < a && b < c {
                let t = a;
                a = b;
                b = c;
                c = t;
            } else if c < a && c < b {
                let t = c;
                c = b;
                b = a;
                a = t;
            }

            destination[result * 3] = a;
            destination[result * 3 + 1] = b;
            destination[result * 3 + 2] = c;

            let key = result as u32;
            let bucket = hash_lookup(
                tritable,
                &key,
                EMPTY_U32,
                |&k| triangle_hash(destination, k),
                |&lhs, &rhs| triangle_equal(destination, lhs, rhs),
            );

            if tritable[bucket] == EMPTY_U32 {
                tritable[bucket] = key;
                result += 1;
            }
        }
    }

    result * 3
}

#[inline]
fn interpolate(y: f32, x0: f32, y0: f32, x1: f32, y1: f32, x2: f32, y2: f32) -> f32 {
    let num = (y1 - y) * (x1 - x2) * (x1 - x0) * (y2 - y0);
    let den = (y2 - y) * (x1 - x2) * (y0 - y1) + (y0 - y) * (x1 - x0) * (y1 - y2);
    x1 + if den == 0.0 { 0.0 } else { num / den }
}

fn validate_triangle_indices_generic<T: Index>(
    indices: &[T],
    vertex_count: usize,
) -> Result<(), Error> {
    if !indices.len().is_multiple_of(3) {
        return Err(Error::InvalidInput("index count must be a multiple of 3"));
    }
    if indices.len() > u32::MAX as usize || vertex_count >= u32::MAX as usize {
        return Err(Error::AllocationOverflow);
    }
    for &idx in indices {
        if idx.to_u32() as usize >= vertex_count {
            return Err(Error::InvalidInput("vertex index out of bounds"));
        }
    }
    Ok(())
}

fn validate_simplify_edge_inputs<T: Index>(
    indices: &[T],
    vertex_count: usize,
    has_attributes: bool,
    attr_stride: usize,
    attribute_weights: &[f32],
    attribute_count: usize,
    vertex_lock: Option<&[u8]>,
    target_index_count: usize,
    target_error: f32,
    options: SimplifyOptions,
) -> Result<(), Error> {
    validate_triangle_indices_generic(indices, vertex_count)?;

    if !T::IS_U32 && (options.bits() & SIMPLIFY_INTERNAL_DEBUG) != 0 {
        return Err(Error::InvalidInput(
            "internal debug flag requires u32 indices",
        ));
    }
    if (options.bits() & SIMPLIFY_INTERNAL_DEBUG) != 0
        && !options.contains(SimplifyOptions::SPARSE)
        && vertex_count >= (1 << 28)
    {
        return Err(Error::InvalidInput(
            "vertex_count exceeds internal debug limit",
        ));
    }
    if target_index_count > indices.len() {
        return Err(Error::InvalidInput(
            "target_index_count exceeds index count",
        ));
    }
    if target_error.is_nan() || target_error < 0.0 {
        return Err(Error::InvalidInput("target_error must be non-negative"));
    }
    if attribute_count > MAX_ATTRIBUTES {
        return Err(Error::InvalidInput("attribute_count exceeds 32"));
    }
    if attr_stride > 256 || !attr_stride.is_multiple_of(4) || attr_stride < attribute_count * 4 {
        return Err(Error::InvalidInput("invalid attribute stride"));
    }
    if attribute_count > 0 {
        if !has_attributes {
            return Err(Error::InvalidInput(
                "vertex_attributes required when attribute_count > 0",
            ));
        }
        if attribute_weights.len() < attribute_count {
            return Err(Error::InvalidInput(
                "attribute_weights shorter than attribute_count",
            ));
        }
        for &w in &attribute_weights[..attribute_count] {
            if w.is_nan() || w < 0.0 {
                return Err(Error::InvalidInput("attribute weight must be non-negative"));
            }
        }
    }
    if let Some(locks) = vertex_lock {
        if locks.len() < vertex_count {
            return Err(Error::InvalidInput("vertex_lock shorter than vertex_count"));
        }
    }

    Ok(())
}

enum BufRef<'a> {
    Ro(&'a [u8]),
    Rw(&'a mut [u8]),
}

impl<'a> BufRef<'a> {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Ro(s) => s,
            Self::Rw(s) => s,
        }
    }

    #[inline]
    fn as_bytes_mut(&mut self) -> Option<&mut [u8]> {
        match self {
            Self::Ro(_) => None,
            Self::Rw(s) => Some(s),
        }
    }
}

fn simplify_edge(
    result: &mut [u32],
    mut pos_buf: BufRef<'_>,
    pos_stride: usize,
    vertex_count_orig: usize,
    mut attr_buf: Option<BufRef<'_>>,
    attr_stride: usize,
    attribute_weights: &[f32],
    mut attribute_count: usize,
    vertex_lock: Option<&[u8]>,
    target_index_count: usize,
    target_error: f32,
    options: SimplifyOptions,
    result_error_out: Option<&mut f32>,
) -> Result<usize, Error> {
    let index_count = result.len();

    let mut sparse_storage: Option<Vec<u32>> = None;
    let mut vertex_count = vertex_count_orig;
    if options.contains(SimplifyOptions::SPARSE) {
        let (sremap, unique) = build_sparse_remap(result, vertex_count_orig);
        vertex_count = unique;
        sparse_storage = Some(sremap);
    }
    let sparse_remap = sparse_storage.as_deref();

    let mut adjacency = EdgeAdjacency::new(index_count, vertex_count);
    adjacency.update(result, None);

    let mut remap = vec![0u32; vertex_count];
    let mut wedge = vec![0u32; vertex_count];
    build_position_remap(
        &mut remap,
        Some(&mut wedge),
        pos_buf.as_bytes(),
        pos_stride,
        vertex_count,
        sparse_remap,
    );

    let mut vertex_kind = vec![0u8; vertex_count];
    let mut loop_arr = vec![0u32; vertex_count];
    let mut loopback = vec![0u32; vertex_count];
    classify_vertices(
        &mut vertex_kind,
        &mut loop_arr,
        &mut loopback,
        vertex_count,
        &adjacency,
        &remap,
        &wedge,
        vertex_lock,
        sparse_remap,
        options,
    );

    let mut vertex_positions = vec![Vector3::default(); vertex_count];
    let mut vertex_offset = [0.0f32; 3];
    let vertex_scale = rescale_positions(
        Some(&mut vertex_positions),
        pos_buf.as_bytes(),
        pos_stride,
        vertex_count,
        sparse_remap,
        Some(&mut vertex_offset),
    );

    let mut vertex_attributes = Vec::new();
    let mut attribute_remap = [0u32; MAX_ATTRIBUTES];
    if attribute_count > 0 {
        let mut attributes_used = 0usize;
        for (i, &w) in attribute_weights[..attribute_count].iter().enumerate() {
            if w > 0.0 {
                attribute_remap[attributes_used] = i as u32;
                attributes_used += 1;
            }
        }
        attribute_count = attributes_used;
        if attribute_count > 0 {
            vertex_attributes.resize(vertex_count * attribute_count, 0.0);
            if let Some(ref abuf) = attr_buf {
                rescale_attributes(
                    &mut vertex_attributes,
                    abuf.as_bytes(),
                    attr_stride,
                    vertex_count,
                    attribute_weights,
                    attribute_count,
                    &attribute_remap,
                    sparse_remap,
                );
            }
        }
    }

    let mut vertex_quadrics = vec![Quadric::default(); vertex_count];
    let mut attribute_quadrics = Vec::new();
    let mut attribute_gradients = Vec::new();
    let mut volume_gradients = Vec::new();

    if attribute_count > 0 {
        attribute_quadrics.resize(vertex_count, Quadric::default());
        attribute_gradients.resize(vertex_count * attribute_count, QuadricGrad::default());
        if (options.bits() & SIMPLIFY_INTERNAL_SOLVE) != 0 {
            volume_gradients.resize(vertex_count, QuadricGrad::default());
        }
    }

    let use_volume_gradients = !volume_gradients.is_empty();
    fill_face_quadrics(
        &mut vertex_quadrics,
        if use_volume_gradients {
            Some(&mut volume_gradients)
        } else {
            None
        },
        result,
        &vertex_positions,
        &remap,
    );
    fill_vertex_quadrics(
        &mut vertex_quadrics,
        &vertex_positions,
        vertex_count,
        &remap,
        vertex_lock,
        sparse_remap,
        options,
    );
    fill_edge_quadrics(
        &mut vertex_quadrics,
        result,
        &vertex_positions,
        &remap,
        &vertex_kind,
        &loop_arr,
        &loopback,
    );

    #[cfg(feature = "experimental")]
    if options.contains(SimplifyOptions::PRESERVE_FOLDS) {
        fill_fold_quadrics(
            &mut vertex_quadrics,
            &adjacency,
            &vertex_positions,
            vertex_count,
            &remap,
            &wedge,
        );
    }

    if attribute_count > 0 {
        fill_attribute_quadrics(
            &mut attribute_quadrics,
            &mut attribute_gradients,
            result,
            &vertex_positions,
            &vertex_attributes,
            attribute_count,
        );
    }

    let mut components = Vec::new();
    let mut component_errors = Vec::new();
    let mut component_count = 0usize;
    let mut component_nexterror = 0.0f32;

    if options.contains(SimplifyOptions::PRUNE) {
        components.resize(vertex_count, 0);
        component_count = build_components(&mut components, vertex_count, result, &remap);
        component_errors.resize(component_count * 4, 0.0);
        measure_components(
            &mut component_errors,
            component_count,
            &components,
            &vertex_positions,
        );
        component_nexterror = FLT_MAX;
        for &err in &component_errors[..component_count] {
            if component_nexterror > err {
                component_nexterror = err;
            }
        }
    }

    let collapse_capacity =
        bound_edge_collapses(&adjacency, vertex_count, index_count, &vertex_kind);
    let mut edge_collapses = vec![Collapse::default(); collapse_capacity];
    let mut collapse_order = vec![0u32; collapse_capacity];
    let mut collapse_remap = vec![0u32; vertex_count];
    let mut collapse_locked = vec![0u8; vertex_count];

    let mut result_count = index_count;
    let mut result_error = 0.0f32;
    let mut vertex_error = 0.0f32;

    let error_scale = if options.contains(SimplifyOptions::ERROR_ABSOLUTE) {
        vertex_scale
    } else {
        1.0
    };
    let error_scale_sq = error_scale * error_scale;
    let error_limit = if error_scale_sq == 0.0 {
        if target_error == 0.0 {
            0.0
        } else {
            FLT_MAX
        }
    } else {
        (target_error * target_error) / error_scale_sq
    };

    #[cfg(feature = "experimental")]
    let error_clamped = options.contains(SimplifyOptions::ERROR_CLAMPED);
    #[cfg(not(feature = "experimental"))]
    let error_clamped = false;

    while result_count > target_index_count {
        adjacency.update(&result[..result_count], Some(&remap));

        let edge_collapse_count = pick_edge_collapses(
            &mut edge_collapses,
            &result[..result_count],
            &remap,
            &vertex_kind,
            &loop_arr,
            &loopback,
        );
        debug_assert!(edge_collapse_count <= collapse_capacity);

        if edge_collapse_count == 0 {
            break;
        }

        rank_edge_collapses(
            &mut edge_collapses[..edge_collapse_count],
            &vertex_positions,
            &vertex_attributes,
            &vertex_quadrics,
            &attribute_quadrics,
            &attribute_gradients,
            attribute_count,
            &remap,
            &wedge,
            &vertex_kind,
            &loop_arr,
            &loopback,
            error_clamped,
        );

        sort_edge_collapses(
            &mut collapse_order[..edge_collapse_count],
            &edge_collapses[..edge_collapse_count],
        );

        let triangle_collapse_goal = (result_count - target_index_count) / 3;

        for (i, slot) in collapse_remap.iter_mut().enumerate().take(vertex_count) {
            *slot = i as u32;
        }
        collapse_locked.fill(0);

        let collapses = perform_edge_collapses(
            &mut collapse_remap,
            &mut collapse_locked,
            &edge_collapses[..edge_collapse_count],
            &collapse_order[..edge_collapse_count],
            &remap,
            &wedge,
            &vertex_kind,
            &loop_arr,
            &loopback,
            &vertex_positions,
            &adjacency,
            triangle_collapse_goal,
            error_limit,
            &mut result_error,
        );

        if collapses == 0 {
            break;
        }

        update_quadrics(
            &collapse_remap,
            vertex_count,
            &mut vertex_quadrics,
            if use_volume_gradients {
                Some(&mut volume_gradients)
            } else {
                None
            },
            &mut attribute_quadrics,
            &mut attribute_gradients,
            attribute_count,
            &vertex_positions,
            &remap,
            &mut vertex_error,
        );

        if attribute_count == 0 {
            vertex_error = result_error;
        }

        remap_edge_loops(&mut loop_arr, &collapse_remap);
        remap_edge_loops(&mut loopback, &collapse_remap);

        result_count = remap_index_buffer(result, result_count, &collapse_remap, &remap);

        if options.contains(SimplifyOptions::PRUNE)
            && result_count > target_index_count
            && component_nexterror <= vertex_error
        {
            result_count = prune_components(
                result,
                result_count,
                &components,
                &component_errors,
                vertex_error,
                &mut component_nexterror,
            );
        }
    }

    let mut component_nextstale = true;
    while options.contains(SimplifyOptions::PRUNE)
        && result_count > target_index_count
        && component_nexterror <= error_limit
    {
        let component_cutoff = if component_nexterror * 1.5 < error_limit {
            component_nexterror * 1.5
        } else {
            error_limit
        };

        let mut component_maxerror = 0.0f32;
        for &err in &component_errors[..component_count] {
            if err > component_maxerror && err <= component_cutoff {
                component_maxerror = err;
            }
        }

        let new_count = prune_components(
            result,
            result_count,
            &components,
            &component_errors,
            component_cutoff,
            &mut component_nexterror,
        );
        if new_count == result_count && !component_nextstale {
            break;
        }

        component_nextstale = false;
        result_count = new_count;
        if result_error < component_maxerror {
            result_error = component_maxerror;
        }
        if vertex_error < component_maxerror {
            vertex_error = component_maxerror;
        }
    }

    if (options.bits() & SIMPLIFY_INTERNAL_SOLVE) != 0 {
        let vertex_update = &mut collapse_locked;
        vertex_update.fill(0);

        for &v in &result[..result_count] {
            vertex_update[remap[v as usize] as usize] = 1;
            vertex_update[v as usize] = 1;
        }

        adjacency.update(&result[..result_count], Some(&remap));

        solve_positions(
            &mut vertex_positions,
            vertex_count,
            &vertex_quadrics,
            if use_volume_gradients {
                Some(&volume_gradients)
            } else {
                None
            },
            &attribute_quadrics,
            &attribute_gradients,
            attribute_count,
            &remap,
            &wedge,
            &adjacency,
            &vertex_kind,
            vertex_update,
        );

        if attribute_count > 0 {
            solve_attributes(
                &vertex_positions,
                &mut vertex_attributes,
                vertex_count,
                &attribute_quadrics,
                &attribute_gradients,
                attribute_count,
                &remap,
                &wedge,
                &vertex_kind,
                vertex_update,
            );
        }

        if let Some(pos_bytes) = pos_buf.as_bytes_mut() {
            let attr_bytes = attr_buf.as_mut().and_then(BufRef::as_bytes_mut);
            finalize_vertices(
                pos_bytes,
                pos_stride,
                attr_bytes,
                attr_stride,
                attribute_weights,
                attribute_count,
                vertex_count,
                &vertex_positions,
                &vertex_attributes,
                sparse_remap,
                &attribute_remap,
                vertex_scale,
                &vertex_offset,
                &vertex_kind,
                vertex_update,
                vertex_lock,
            );
        }
    }

    if (options.bits() & SIMPLIFY_INTERNAL_DEBUG) != 0 && sparse_remap.is_none() {
        debug_assert!(KIND_COUNT <= 8 && vertex_count < (1 << 28));
        let mut i = 0usize;
        while i < result_count {
            let a = result[i] as usize;
            let b = result[i + 1] as usize;
            let c = result[i + 2] as usize;

            result[i] |= (u32::from(vertex_kind[a]) << 28)
                | (u32::from(loop_arr[a] == b as u32 || loopback[b] == a as u32) << 31);
            result[i + 1] |= (u32::from(vertex_kind[b]) << 28)
                | (u32::from(loop_arr[b] == c as u32 || loopback[c] == b as u32) << 31);
            result[i + 2] |= (u32::from(vertex_kind[c]) << 28)
                | (u32::from(loop_arr[c] == a as u32 || loopback[a] == c as u32) << 31);
            i += 3;
        }
    }

    if let Some(sr) = sparse_remap {
        for slot in &mut result[..result_count] {
            *slot = sr[*slot as usize];
        }
    }

    if let Some(out) = result_error_out {
        *out = sqrt_f32(result_error) * error_scale;
    }

    Ok(result_count)
}

/// Simplifies `indices` into `destination` using QEM, returning the new index count.
pub fn simplify<T: Index>(
    destination: &mut [T],
    indices: &[T],
    positions: PositionView<'_>,
    target_index_count: usize,
    target_error: f32,
    options: SimplifyOptions,
    result_error: Option<&mut f32>,
) -> Result<usize, Error> {
    simplify_with_attributes(
        destination,
        indices,
        positions,
        None,
        &[],
        None,
        target_index_count,
        target_error,
        options,
        result_error,
    )
}

/// Simplifies `indices` into `destination` using QEM with attribute error metrics.
pub fn simplify_with_attributes<T: Index>(
    destination: &mut [T],
    indices: &[T],
    positions: PositionView<'_>,
    attributes: Option<AttributeView<'_>>,
    attribute_weights: &[f32],
    vertex_lock: Option<&[u8]>,
    target_index_count: usize,
    target_error: f32,
    options: SimplifyOptions,
    result_error: Option<&mut f32>,
) -> Result<usize, Error> {
    if (options.bits() & SIMPLIFY_INTERNAL_SOLVE) != 0 {
        return Err(Error::InvalidInput(
            "internal solve flag is not allowed; use simplify_with_update",
        ));
    }
    if destination.len() < indices.len() {
        return Err(Error::BufferTooSmall);
    }

    let (attr_buf, attr_stride, attr_count) = match attributes {
        Some(av) => {
            if av.vertex_count() != positions.vertex_count() {
                return Err(Error::InvalidInput("attribute vertex_count mismatch"));
            }
            (
                Some(BufRef::Ro(av.as_bytes())),
                av.stride(),
                av.attribute_count(),
            )
        }
        None => (None, 0, 0),
    };

    validate_simplify_edge_inputs(
        indices,
        positions.vertex_count(),
        attr_buf.is_some(),
        attr_stride,
        attribute_weights,
        attr_count,
        vertex_lock,
        target_index_count,
        target_error,
        options,
    )?;

    if indices.is_empty()
        || (target_index_count == indices.len() && (options.bits() & SIMPLIFY_INTERNAL_DEBUG) == 0)
    {
        destination[..indices.len()].copy_from_slice(indices);
        if let Some(out) = result_error {
            *out = 0.0;
        }
        return Ok(indices.len());
    }

    let mut scratch = crate::scratch::BumpScratch::new();
    let dst_len = indices.len();
    let mut dst_guard = IndexMutGuard::new(&mut destination[..dst_len], false, &mut scratch)?;
    let dst_u32 = dst_guard.as_mut_slice();
    for (dst, &src) in dst_u32.iter_mut().zip(indices.iter()) {
        *dst = src.to_u32();
    }

    simplify_edge(
        dst_u32,
        BufRef::Ro(positions.as_bytes()),
        positions.stride(),
        positions.vertex_count(),
        attr_buf,
        attr_stride,
        attribute_weights,
        attr_count,
        vertex_lock,
        target_index_count,
        target_error,
        options,
        result_error,
    )
}

/// Simplifies `indices` in-place and destructively updates `vertex_positions` and `vertex_attributes`.
pub fn simplify_with_update<T: Index>(
    indices: &mut [T],
    vertex_positions: &mut [u8],
    vertex_count: usize,
    vertex_positions_stride: usize,
    vertex_attributes: Option<&mut [u8]>,
    vertex_attributes_stride: usize,
    attribute_weights: &[f32],
    attribute_count: usize,
    vertex_lock: Option<&[u8]>,
    target_index_count: usize,
    target_error: f32,
    options: SimplifyOptions,
    result_error: Option<&mut f32>,
) -> Result<usize, Error> {
    let _ = PositionView::from_bytes(vertex_positions, vertex_count, vertex_positions_stride)?;
    if attribute_count > MAX_ATTRIBUTES
        || vertex_attributes_stride > 256
        || !vertex_attributes_stride.is_multiple_of(4)
        || vertex_attributes_stride < attribute_count * 4
    {
        return Err(Error::InvalidInput("invalid attribute parameters"));
    }
    if attribute_count > 0 {
        let Some(ref abytes) = vertex_attributes else {
            return Err(Error::InvalidInput(
                "vertex_attributes required when attribute_count > 0",
            ));
        };
        let _ = AttributeView::from_bytes(
            abytes,
            vertex_count,
            vertex_attributes_stride,
            attribute_count,
        )?;
    }

    let internal_options =
        SimplifyOptions::from_bits_retain(options.bits() | SIMPLIFY_INTERNAL_SOLVE);
    validate_simplify_edge_inputs(
        indices,
        vertex_count,
        vertex_attributes.is_some(),
        vertex_attributes_stride,
        attribute_weights,
        attribute_count,
        vertex_lock,
        target_index_count,
        target_error,
        internal_options,
    )?;

    if indices.is_empty() {
        if let Some(out) = result_error {
            *out = 0.0;
        }
        return Ok(0);
    }

    let index_len = indices.len();
    let mut scratch = crate::scratch::BumpScratch::new();
    let mut inout_guard = IndexMutGuard::new(indices, true, &mut scratch)?;
    let inout_u32 = inout_guard.as_mut_slice();

    simplify_edge(
        &mut inout_u32[..index_len],
        BufRef::Rw(vertex_positions),
        vertex_positions_stride,
        vertex_count,
        vertex_attributes.map(BufRef::Rw),
        vertex_attributes_stride,
        attribute_weights,
        attribute_count,
        vertex_lock,
        target_index_count,
        target_error,
        internal_options,
        result_error,
    )
}

/// Sloppy mesh simplifier prioritizing speed over topology preservation.
pub fn simplify_sloppy<T: Index>(
    destination: &mut [T],
    indices: &[T],
    positions: PositionView<'_>,
    vertex_lock: Option<&[u8]>,
    target_index_count: usize,
    target_error: f32,
    result_error: Option<&mut f32>,
) -> Result<usize, Error> {
    let vertex_count = positions.vertex_count();
    validate_triangle_indices_generic(indices, vertex_count)?;
    if target_index_count > indices.len() {
        return Err(Error::InvalidInput(
            "target_index_count exceeds index count",
        ));
    }
    if target_error.is_nan() || target_error < 0.0 {
        return Err(Error::InvalidInput("target_error must be non-negative"));
    }
    if let Some(locks) = vertex_lock {
        if locks.len() < vertex_count {
            return Err(Error::InvalidInput("vertex_lock shorter than vertex_count"));
        }
        if vertex_count >= (1 << 30) {
            return Err(Error::InvalidInput(
                "vertex_count exceeds sloppy lock limit",
            ));
        }
    }

    if indices.is_empty() {
        if let Some(out) = result_error {
            *out = 1.0;
        }
        return Ok(0);
    }

    let mut scratch = crate::scratch::BumpScratch::new();
    let idx_slice = IndexSlice::new(indices, &mut scratch)?;
    let indices_u32 = idx_slice.as_slice();

    let target_cell_count = target_index_count / 6;

    let mut vertex_positions = vec![Vector3::default(); vertex_count];
    rescale_positions(
        Some(&mut vertex_positions),
        positions.as_bytes(),
        positions.stride(),
        vertex_count,
        None,
        None,
    );

    let mut vertex_ids = vec![0u32; vertex_count];
    const INTERPOLATION_PASSES: i32 = 5;

    let clamped_err = if target_error < 1e-3 {
        1e-3
    } else if target_error < 1.0 {
        target_error
    } else {
        1.0
    };
    let mut min_grid = (1.0f32 / clamped_err) as i32;
    let mut max_grid = 1025i32;
    let mut min_triangles = 0usize;
    let mut max_triangles = indices_u32.len() / 3;

    if min_grid > 1 || vertex_lock.is_some() {
        compute_vertex_ids(&mut vertex_ids, &vertex_positions, vertex_lock, min_grid);
        min_triangles = count_triangles(&vertex_ids, indices_u32);
    }

    let mut next_grid_size = (sqrt_f32(target_cell_count as f32) + 0.5) as i32;

    for pass in 0..(10 + INTERPOLATION_PASSES) {
        if min_triangles >= target_index_count / 3 || max_grid - min_grid <= 1 {
            break;
        }

        let mut grid_size = next_grid_size;
        if grid_size <= min_grid {
            grid_size = min_grid + 1;
        } else if grid_size >= max_grid {
            grid_size = max_grid - 1;
        }

        compute_vertex_ids(&mut vertex_ids, &vertex_positions, vertex_lock, grid_size);
        let triangles = count_triangles(&vertex_ids, indices_u32);

        let tip = interpolate(
            (target_index_count / 3) as f32,
            min_grid as f32,
            min_triangles as f32,
            grid_size as f32,
            triangles as f32,
            max_grid as f32,
            max_triangles as f32,
        );

        if triangles <= target_index_count / 3 {
            min_grid = grid_size;
            min_triangles = triangles;
        } else {
            max_grid = grid_size;
            max_triangles = triangles;
        }

        next_grid_size = if pass < INTERPOLATION_PASSES {
            (tip + 0.5) as i32
        } else {
            (min_grid + max_grid) / 2
        };
    }

    if min_triangles == 0 {
        if let Some(out) = result_error {
            *out = 1.0;
        }
        return Ok(0);
    }

    let table_size = hash_buckets(vertex_count);
    let mut table = vec![EMPTY_U32; table_size];
    let mut vertex_cells = vec![0u32; vertex_count];

    compute_vertex_ids(&mut vertex_ids, &vertex_positions, vertex_lock, min_grid);
    let cell_count = fill_vertex_cells(&mut table, &mut vertex_cells, &vertex_ids);

    let mut cell_quadrics = vec![Quadric::default(); cell_count];
    fill_cell_quadrics(
        &mut cell_quadrics,
        indices_u32,
        &vertex_positions,
        &vertex_cells,
    );

    let mut cell_remap = vec![0u32; cell_count];
    let mut cell_errors = vec![0.0f32; cell_count];
    fill_cell_remap_quadric(
        &mut cell_remap,
        &mut cell_errors,
        &vertex_cells,
        &cell_quadrics,
        &vertex_positions,
    );

    let mut err_max = 0.0f32;
    for &e in &cell_errors {
        if err_max < e {
            err_max = e;
        }
    }

    let tritable_size = hash_buckets(min_triangles);
    let mut tritable = vec![EMPTY_U32; tritable_size];

    let write = if T::IS_U32 && destination.len() >= min_triangles * 3 {
        let dst_u32 = T::as_u32_slice_mut(destination).expect("T::IS_U32 implies u32");
        filter_triangles(
            dst_u32,
            &mut tritable,
            indices_u32,
            &vertex_cells,
            &cell_remap,
        )
    } else {
        let mut temp_out = vec![0u32; min_triangles * 3];
        let write = filter_triangles(
            &mut temp_out,
            &mut tritable,
            indices_u32,
            &vertex_cells,
            &cell_remap,
        );

        if destination.len() < write {
            return Err(Error::BufferTooSmall);
        }
        if !T::IS_U32 {
            for &src in &temp_out[..write] {
                if src as usize > T::MAX_VALUE {
                    return Err(Error::IndexOverflow);
                }
            }
        }
        for (dst, &src) in destination[..write].iter_mut().zip(&temp_out[..write]) {
            *dst = T::from_u32(src);
        }
        write
    };

    if let Some(out) = result_error {
        *out = sqrt_f32(err_max);
    }

    Ok(write)
}

/// Removes small isolated parts of the mesh below `target_error`.
pub fn simplify_prune<T: Index>(
    destination: &mut [T],
    indices: &[T],
    positions: PositionView<'_>,
    target_error: f32,
) -> Result<usize, Error> {
    let vertex_count = positions.vertex_count();
    if target_error.is_nan() || target_error < 0.0 {
        return Err(Error::InvalidInput("target_error must be non-negative"));
    }
    if destination.len() < indices.len() {
        return Err(Error::BufferTooSmall);
    }
    validate_triangle_indices_generic(indices, vertex_count)?;

    if indices.is_empty() {
        return Ok(0);
    }

    let mut scratch = crate::scratch::BumpScratch::new();
    let dst_len = indices.len();
    let mut dst_guard = IndexMutGuard::new(&mut destination[..dst_len], false, &mut scratch)?;
    let dst_u32 = dst_guard.as_mut_slice();
    for (dst, &src) in dst_u32.iter_mut().zip(indices.iter()) {
        *dst = src.to_u32();
    }

    let mut remap = vec![0u32; vertex_count];
    build_position_remap(
        &mut remap,
        None,
        positions.as_bytes(),
        positions.stride(),
        vertex_count,
        None,
    );

    let mut vertex_positions = vec![Vector3::default(); vertex_count];
    rescale_positions(
        Some(&mut vertex_positions),
        positions.as_bytes(),
        positions.stride(),
        vertex_count,
        None,
        None,
    );

    let mut components = vec![0u32; vertex_count];
    let component_count = build_components(&mut components, vertex_count, dst_u32, &remap);

    let mut component_errors = vec![0.0f32; component_count * 4];
    measure_components(
        &mut component_errors,
        component_count,
        &components,
        &vertex_positions,
    );

    let mut component_nexterror = 0.0f32;
    let index_len = dst_u32.len();
    let result_count = prune_components(
        dst_u32,
        index_len,
        &components,
        &component_errors,
        target_error * target_error,
        &mut component_nexterror,
    );

    Ok(result_count)
}

/// Point cloud simplifier returning selected vertex indices into `destination`.
pub fn simplify_points(
    destination: &mut [u32],
    positions: PositionView<'_>,
    colors: Option<(&[u8], usize)>,
    color_weight: f32,
    target_vertex_count: usize,
) -> Result<usize, Error> {
    let vertex_count = positions.vertex_count();
    if vertex_count >= u32::MAX as usize {
        return Err(Error::AllocationOverflow);
    }
    if let Some((color_bytes, color_stride)) = colors {
        if !(12..=256).contains(&color_stride) || !color_stride.is_multiple_of(4) {
            return Err(Error::InvalidInput(
                "color stride must be 12..=256 and multiple of 4",
            ));
        }
        if vertex_count > 0 {
            let required = (vertex_count - 1)
                .checked_mul(color_stride)
                .and_then(|v| v.checked_add(12))
                .ok_or(Error::AllocationOverflow)?;
            if color_bytes.len() < required {
                return Err(Error::InvalidInput("color buffer too short"));
            }
        }
    }
    if target_vertex_count > vertex_count {
        return Err(Error::InvalidInput(
            "target_vertex_count exceeds vertex_count",
        ));
    }

    if target_vertex_count == 0 {
        return Ok(0);
    }

    let mut vertex_positions = vec![Vector3::default(); vertex_count];
    rescale_positions(
        Some(&mut vertex_positions),
        positions.as_bytes(),
        positions.stride(),
        vertex_count,
        None,
        None,
    );

    let mut vertex_ids = vec![0u32; vertex_count];
    let table_size = hash_buckets(vertex_count);
    let mut table = vec![EMPTY_U32; table_size];

    const INTERPOLATION_PASSES: i32 = 5;
    let mut min_grid = 0i32;
    let mut max_grid = 1025i32;
    let mut min_vertices = 0usize;
    let mut max_vertices = vertex_count;

    let mut next_grid_size = (sqrt_f32(target_vertex_count as f32) + 0.5) as i32;

    for pass in 0..(10 + INTERPOLATION_PASSES) {
        debug_assert!(min_vertices < target_vertex_count);
        debug_assert!(max_grid - min_grid > 1);

        let mut grid_size = next_grid_size;
        if grid_size <= min_grid {
            grid_size = min_grid + 1;
        } else if grid_size >= max_grid {
            grid_size = max_grid - 1;
        }

        compute_vertex_ids(&mut vertex_ids, &vertex_positions, None, grid_size);
        let vertices = count_vertex_cells(&mut table, &vertex_ids);

        let tip = interpolate(
            target_vertex_count as f32,
            min_grid as f32,
            min_vertices as f32,
            grid_size as f32,
            vertices as f32,
            max_grid as f32,
            max_vertices as f32,
        );

        if vertices <= target_vertex_count {
            min_grid = grid_size;
            min_vertices = vertices;
        } else {
            max_grid = grid_size;
            max_vertices = vertices;
        }

        if vertices == target_vertex_count || max_grid - min_grid <= 1 {
            break;
        }

        next_grid_size = if pass < INTERPOLATION_PASSES {
            (tip + 0.5) as i32
        } else {
            (min_grid + max_grid) / 2
        };
    }

    if min_vertices == 0 {
        return Ok(0);
    }

    let mut vertex_cells = vec![0u32; vertex_count];
    compute_vertex_ids(&mut vertex_ids, &vertex_positions, None, min_grid);
    let cell_count = fill_vertex_cells(&mut table, &mut vertex_cells, &vertex_ids);

    let mut cell_reservoirs = vec![Reservoir::default(); cell_count];
    fill_cell_reservoirs(
        &mut cell_reservoirs,
        &vertex_positions,
        colors,
        &vertex_cells,
    );

    let mut cell_remap = vec![0u32; cell_count];
    let mut cell_errors = vec![0.0f32; cell_count];

    let color_weight_scaled = color_weight
        * if min_grid == 1 {
            1.0
        } else {
            1.0 / ((min_grid - 1) as f32)
        };

    fill_cell_remap_reservoir(
        &mut cell_remap,
        &mut cell_errors,
        &vertex_cells,
        &cell_reservoirs,
        &vertex_positions,
        colors,
        color_weight_scaled * color_weight_scaled,
    );

    debug_assert!(cell_count <= target_vertex_count);
    if destination.len() < cell_count {
        return Err(Error::BufferTooSmall);
    }
    destination[..cell_count].copy_from_slice(&cell_remap);

    Ok(cell_count)
}

/// Returns the error scaling factor between absolute and relative extents.
pub fn simplify_scale(positions: PositionView<'_>) -> Result<f32, Error> {
    Ok(rescale_positions(
        None,
        positions.as_bytes(),
        positions.stride(),
        positions.vertex_count(),
        None,
        None,
    ))
}
