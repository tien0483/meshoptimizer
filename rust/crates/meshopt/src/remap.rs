//! Vertex remapping, triangle filtering, shadow index buffers, and position remap.

use core::cell::RefCell;

use crate::hash::{hash_buckets, hash_lookup, hash_teschner, murmur2_bytes};
use crate::index::{Index, IndexMutGuard, IndexSlice};
use crate::scratch::BumpScratch;
use crate::stream::{PositionView, VertexStream};
use crate::Error;

const EMPTY_U32: u32 = u32::MAX;

trait VertexKeyHash {
    fn hash(&self, index: u32) -> usize;
    fn equal(&self, lhs: u32, rhs: u32) -> bool;
}

struct VertexHasher<'a> {
    vertices: &'a [u8],
    size: usize,
    stride: usize,
}

impl<'a> VertexKeyHash for VertexHasher<'a> {
    #[inline]
    fn hash(&self, index: u32) -> usize {
        let off = index as usize * self.stride;
        murmur2_bytes(&self.vertices[off..off + self.size], 0) as usize
    }

    #[inline]
    fn equal(&self, lhs: u32, rhs: u32) -> bool {
        let lo = lhs as usize * self.stride;
        let ro = rhs as usize * self.stride;
        self.vertices[lo..lo + self.size] == self.vertices[ro..ro + self.size]
    }
}

struct VertexStreamHasher<'a> {
    streams: &'a [VertexStream<'a>],
}

impl<'a> VertexKeyHash for VertexStreamHasher<'a> {
    #[inline]
    fn hash(&self, index: u32) -> usize {
        let mut h = 0u32;
        for s in self.streams {
            let off = index as usize * s.stride;
            h = murmur2_bytes(&s.data[off..off + s.size], h);
        }
        h as usize
    }

    #[inline]
    fn equal(&self, lhs: u32, rhs: u32) -> bool {
        for s in self.streams {
            let lo = lhs as usize * s.stride;
            let ro = rhs as usize * s.stride;
            if s.data[lo..lo + s.size] != s.data[ro..ro + s.size] {
                return false;
            }
        }
        true
    }
}

struct VertexCustomHasher<'a, F> {
    positions: PositionView<'a>,
    callback: RefCell<Option<F>>,
}

impl<'a, F: FnMut(u32, u32) -> bool> VertexCustomHasher<'a, F> {
    #[inline]
    fn read_pos_bits(&self, index: u32) -> [u32; 3] {
        let off = index as usize * self.positions.stride();
        let b = &self.positions.as_bytes()[off..off + 12];
        [
            u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
        ]
    }
}

impl<'a, F: FnMut(u32, u32) -> bool> VertexKeyHash for VertexCustomHasher<'a, F> {
    #[inline]
    fn hash(&self, index: u32) -> usize {
        let [mut x, mut y, mut z] = self.read_pos_bits(index);

        // replace negative zero with zero
        if x == 0x8000_0000 {
            x = 0;
        }
        if y == 0x8000_0000 {
            y = 0;
        }
        if z == 0x8000_0000 {
            z = 0;
        }

        // scramble bits to make sure that integer coordinates have entropy in lower bits
        x ^= x >> 17;
        y ^= y >> 17;
        z ^= z >> 17;

        hash_teschner(x as i32, y as i32, z as i32) as usize
    }

    #[inline]
    fn equal(&self, lhs: u32, rhs: u32) -> bool {
        let lb = self.read_pos_bits(lhs);
        let rb = self.read_pos_bits(rhs);

        let lp = [
            f32::from_bits(lb[0]),
            f32::from_bits(lb[1]),
            f32::from_bits(lb[2]),
        ];
        let rp = [
            f32::from_bits(rb[0]),
            f32::from_bits(rb[1]),
            f32::from_bits(rb[2]),
        ];

        if lp[0] != rp[0] || lp[1] != rp[1] || lp[2] != rp[2] {
            return false;
        }

        let mut cb = self.callback.borrow_mut();
        match cb.as_mut() {
            Some(f) => f(lhs, rhs),
            None => true,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct TriangleKey {
    a: u32,
    b: u32,
    c: u32,
}

impl Default for TriangleKey {
    #[inline]
    fn default() -> Self {
        Self {
            a: EMPTY_U32,
            b: EMPTY_U32,
            c: EMPTY_U32,
        }
    }
}

fn validate_vertex_buffer(
    vertices: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    vertex_stride: usize,
) -> Result<(), Error> {
    if vertex_size == 0 || vertex_size > 256 || vertex_stride < vertex_size {
        return Err(Error::InvalidInput("invalid vertex size or stride"));
    }
    if vertex_count > 0 {
        let required = (vertex_count - 1)
            .checked_mul(vertex_stride)
            .and_then(|v| v.checked_add(vertex_size))
            .ok_or(Error::AllocationOverflow)?;
        if vertices.len() < required {
            return Err(Error::InvalidInput("vertex buffer too short"));
        }
    }
    Ok(())
}

fn validate_streams(streams: &[VertexStream<'_>], vertex_count: usize) -> Result<(), Error> {
    if streams.is_empty() || streams.len() > 16 {
        return Err(Error::InvalidInput("stream count must be 1..=16"));
    }
    for s in streams {
        validate_vertex_buffer(s.data, vertex_count, s.size, s.stride)?;
    }
    Ok(())
}

/// Builds a position remap mapping each vertex `0..vertex_count` to the first vertex
/// with identical `float3` bytes (matching `buildPositionRemap` in `src/indexgenerator.cpp`).
pub(crate) fn build_position_remap(
    remap: &mut [u32],
    positions: PositionView<'_>,
    scratch: &BumpScratch,
) -> Result<(), Error> {
    let vertex_count = positions.vertex_count();
    debug_assert!(remap.len() >= vertex_count);

    let hasher = VertexHasher {
        vertices: positions.as_bytes(),
        size: 12,
        stride: positions.stride(),
    };

    let table_size = hash_buckets(vertex_count);
    let mut table = scratch.alloc_nested::<u32>(table_size)?;
    table.fill(EMPTY_U32);

    for (i, slot) in remap[..vertex_count].iter_mut().enumerate() {
        let index = i as u32;
        let bucket = hash_lookup(
            &table,
            &index,
            EMPTY_U32,
            |&k| hasher.hash(k),
            |&a, &b| hasher.equal(a, b),
        );
        if table[bucket] == EMPTY_U32 {
            table[bucket] = index;
        }
        *slot = table[bucket];
    }

    Ok(())
}

fn generate_vertex_remap_impl<H: VertexKeyHash>(
    remap: &mut [u32],
    indices: Option<&[u32]>,
    vertex_count: usize,
    hasher: &H,
    scratch: &BumpScratch,
) -> Result<usize, Error> {
    let index_count = match indices {
        Some(idx) => idx.len(),
        None => vertex_count,
    };

    remap[..vertex_count].fill(EMPTY_U32);

    let table_size = hash_buckets(vertex_count);
    let mut table = scratch.alloc_nested::<u32>(table_size)?;
    table.fill(EMPTY_U32);

    let mut next_vertex: u32 = 0;

    for i in 0..index_count {
        let index = match indices {
            Some(idx) => idx[i],
            None => i as u32,
        };
        if (index as usize) >= vertex_count {
            return Err(Error::InvalidInput("index out of bounds"));
        }

        if remap[index as usize] != EMPTY_U32 {
            continue;
        }

        let bucket = hash_lookup(
            &table,
            &index,
            EMPTY_U32,
            |&k| hasher.hash(k),
            |&a, &b| hasher.equal(a, b),
        );

        if table[bucket] == EMPTY_U32 {
            table[bucket] = index;
            remap[index as usize] = next_vertex;
            next_vertex += 1;
        } else {
            let existing = table[bucket];
            debug_assert!(remap[existing as usize] != EMPTY_U32);
            remap[index as usize] = remap[existing as usize];
        }
    }

    debug_assert!(next_vertex as usize <= vertex_count);
    Ok(next_vertex as usize)
}

fn filter_index_buffer_impl(
    destination: &mut [u32],
    indices: &[u32],
    remap: &[u32],
    vertex_count: usize,
    scratch: &BumpScratch,
) -> Result<usize, Error> {
    let empty = TriangleKey::default();
    let face_count = indices.len() / 3;
    let table_size = hash_buckets(face_count);
    let mut table = scratch.alloc_nested::<TriangleKey>(table_size)?;
    table.fill(empty);

    let mut write = 0;

    for i in 0..face_count {
        let a = indices[i * 3];
        let b = indices[i * 3 + 1];
        let c = indices[i * 3 + 2];
        if (a as usize) >= vertex_count
            || (b as usize) >= vertex_count
            || (c as usize) >= vertex_count
        {
            return Err(Error::InvalidInput("index out of bounds"));
        }

        let mut ra = remap[a as usize];
        let mut rb = remap[b as usize];
        let mut rc = remap[c as usize];

        if ra == rb || ra == rc || rb == rc {
            continue;
        }

        // canonicalize triangle wrt winding preserving rotation
        if rb < ra && rb < rc {
            (ra, rb, rc) = (rb, rc, ra);
        } else if rc < ra && rc < rb {
            (ra, rb, rc) = (rc, ra, rb);
        }

        let key = TriangleKey {
            a: ra,
            b: rb,
            c: rc,
        };
        let bucket = hash_lookup(
            &table,
            &key,
            empty,
            |k| hash_teschner(k.a as i32, k.b as i32, k.c as i32) as usize,
            |lhs, rhs| lhs == rhs,
        );

        if table[bucket].a != EMPTY_U32 {
            continue;
        }

        table[bucket] = key;

        destination[write] = a;
        destination[write + 1] = b;
        destination[write + 2] = c;
        write += 3;
    }

    Ok(write)
}

fn generate_shadow_buffer_impl<H: VertexKeyHash>(
    destination: &mut [u32],
    indices: &[u32],
    vertex_count: usize,
    hasher: &H,
    scratch: &BumpScratch,
) -> Result<(), Error> {
    let mut remap = scratch.alloc_nested::<u32>(vertex_count)?;
    remap.fill(EMPTY_U32);

    let table_size = hash_buckets(vertex_count);
    let mut table = scratch.alloc_nested::<u32>(table_size)?;
    table.fill(EMPTY_U32);

    for (dst, &index) in destination[..indices.len()].iter_mut().zip(indices.iter()) {
        if (index as usize) >= vertex_count {
            return Err(Error::InvalidInput("index out of bounds"));
        }

        if remap[index as usize] == EMPTY_U32 {
            let bucket = hash_lookup(
                &table,
                &index,
                EMPTY_U32,
                |&k| hasher.hash(k),
                |&a, &b| hasher.equal(a, b),
            );
            if table[bucket] == EMPTY_U32 {
                table[bucket] = index;
            }
            remap[index as usize] = table[bucket];
        }

        *dst = remap[index as usize];
    }

    Ok(())
}

/// Generates a vertex remap table from a single vertex buffer and optional index buffer.
/// Returns the number of unique vertices.
pub fn generate_vertex_remap<T: Index>(
    destination: &mut [u32],
    indices: Option<&[T]>,
    vertices: &[u8],
    vertex_count: usize,
    vertex_size: usize,
) -> Result<usize, Error> {
    if destination.len() < vertex_count {
        return Err(Error::BufferTooSmall);
    }
    validate_vertex_buffer(vertices, vertex_count, vertex_size, vertex_size)?;

    let mut idx_scratch = BumpScratch::new();
    let idx_slice = match indices {
        Some(idx) => Some(IndexSlice::new(idx, &mut idx_scratch)?),
        None => None,
    };

    let scratch = BumpScratch::new();
    let hasher = VertexHasher {
        vertices,
        size: vertex_size,
        stride: vertex_size,
    };

    generate_vertex_remap_impl(
        destination,
        idx_slice.as_ref().map(IndexSlice::as_slice),
        vertex_count,
        &hasher,
        &scratch,
    )
}

/// Generates a vertex remap table from multiple vertex streams (at most 16) and optional index buffer.
/// Returns the number of unique vertices.
pub fn generate_vertex_remap_multi<T: Index>(
    destination: &mut [u32],
    indices: Option<&[T]>,
    vertex_count: usize,
    streams: &[VertexStream<'_>],
) -> Result<usize, Error> {
    if destination.len() < vertex_count {
        return Err(Error::BufferTooSmall);
    }
    validate_streams(streams, vertex_count)?;

    let mut idx_scratch = BumpScratch::new();
    let idx_slice = match indices {
        Some(idx) => Some(IndexSlice::new(idx, &mut idx_scratch)?),
        None => None,
    };

    let scratch = BumpScratch::new();
    let hasher = VertexStreamHasher { streams };

    generate_vertex_remap_impl(
        destination,
        idx_slice.as_ref().map(IndexSlice::as_slice),
        vertex_count,
        &hasher,
        &scratch,
    )
}

/// Generates a vertex remap table using position equality followed by an optional custom predicate.
pub fn generate_vertex_remap_custom<T: Index, F: FnMut(u32, u32) -> bool>(
    destination: &mut [u32],
    indices: Option<&[T]>,
    positions: PositionView<'_>,
    callback: Option<F>,
) -> Result<usize, Error> {
    let vertex_count = positions.vertex_count();
    if destination.len() < vertex_count {
        return Err(Error::BufferTooSmall);
    }

    let mut idx_scratch = BumpScratch::new();
    let idx_slice = match indices {
        Some(idx) => Some(IndexSlice::new(idx, &mut idx_scratch)?),
        None => None,
    };

    let scratch = BumpScratch::new();
    let hasher = VertexCustomHasher {
        positions,
        callback: RefCell::new(callback),
    };

    generate_vertex_remap_impl(
        destination,
        idx_slice.as_ref().map(IndexSlice::as_slice),
        vertex_count,
        &hasher,
        &scratch,
    )
}

/// Generates a remapped vertex buffer from `vertices` and `remap`.
pub fn remap_vertex_buffer(
    destination: &mut [u8],
    vertices: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    remap: &[u32],
) -> Result<(), Error> {
    validate_vertex_buffer(vertices, vertex_count, vertex_size, vertex_size)?;
    if remap.len() < vertex_count {
        return Err(Error::InvalidInput("remap slice shorter than vertex_count"));
    }

    for (i, &dst_idx) in remap[..vertex_count].iter().enumerate() {
        if dst_idx == EMPTY_U32 {
            continue;
        }
        let dst_idx = dst_idx as usize;
        if dst_idx >= vertex_count {
            return Err(Error::InvalidInput("remap target out of bounds"));
        }
        let dst_end = (dst_idx + 1)
            .checked_mul(vertex_size)
            .ok_or(Error::AllocationOverflow)?;
        if destination.len() < dst_end {
            return Err(Error::BufferTooSmall);
        }
        let src_off = i * vertex_size;
        let dst_off = dst_idx * vertex_size;
        destination[dst_off..dst_off + vertex_size]
            .copy_from_slice(&vertices[src_off..src_off + vertex_size]);
    }

    Ok(())
}

/// Remaps a vertex buffer in-place using `remap`.
pub fn remap_vertex_buffer_in_place(
    vertices: &mut [u8],
    vertex_count: usize,
    vertex_size: usize,
    remap: &[u32],
) -> Result<(), Error> {
    validate_vertex_buffer(vertices, vertex_count, vertex_size, vertex_size)?;
    if remap.len() < vertex_count {
        return Err(Error::InvalidInput("remap slice shorter than vertex_count"));
    }

    let total_bytes = vertex_count
        .checked_mul(vertex_size)
        .ok_or(Error::AllocationOverflow)?;

    let scratch = BumpScratch::new();
    let mut copy = scratch.alloc_nested::<u8>(total_bytes)?;
    copy.copy_from_slice(&vertices[..total_bytes]);

    remap_vertex_buffer(vertices, &copy, vertex_count, vertex_size, remap)
}

/// Generates a remapped index buffer from `indices` (or `0..destination.len()` if `None`) and `remap`.
pub fn remap_index_buffer<T: Index>(
    destination: &mut [T],
    indices: Option<&[T]>,
    remap: &[u32],
) -> Result<(), Error> {
    if let Some(idx) = indices {
        if destination.len() < idx.len() {
            return Err(Error::BufferTooSmall);
        }
        if destination.len() != idx.len() {
            return Err(Error::InvalidInput(
                "destination and indices lengths must match",
            ));
        }
    }

    let index_count = destination.len();
    for i in 0..index_count {
        let src = match indices {
            Some(idx) => idx[i].to_u32() as usize,
            None => i,
        };
        if src >= remap.len() || remap[src] == EMPTY_U32 {
            return Err(Error::InvalidInput("index out of bounds or unmapped"));
        }
        let mapped = remap[src];
        if (mapped as usize) > T::MAX_VALUE {
            return Err(Error::IndexOverflow);
        }
        destination[i] = T::from_u32(mapped);
    }

    Ok(())
}

/// Remaps an index buffer in-place using `remap`.
pub fn remap_index_buffer_in_place<T: Index>(
    indices: &mut [T],
    remap: &[u32],
) -> Result<(), Error> {
    for slot in indices.iter_mut() {
        let src = slot.to_u32() as usize;
        if src >= remap.len() || remap[src] == EMPTY_U32 {
            return Err(Error::InvalidInput("index out of bounds or unmapped"));
        }
        let mapped = remap[src];
        if (mapped as usize) > T::MAX_VALUE {
            return Err(Error::IndexOverflow);
        }
        *slot = T::from_u32(mapped);
    }
    Ok(())
}

/// Filters out degenerate and duplicate triangles (preserving opposite windings).
pub fn filter_index_buffer<T: Index>(
    destination: &mut [T],
    indices: &[T],
    vertices: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    vertex_stride: usize,
) -> Result<usize, Error> {
    if !indices.len().is_multiple_of(3) {
        return Err(Error::InvalidInput("index count must be a multiple of 3"));
    }
    if destination.len() < indices.len() {
        return Err(Error::BufferTooSmall);
    }
    validate_vertex_buffer(vertices, vertex_count, vertex_size, vertex_stride)?;

    let mut idx_scratch = BumpScratch::new();
    let idx_slice = IndexSlice::new(indices, &mut idx_scratch)?;

    let mut dst_scratch = BumpScratch::new();
    let mut dst_guard =
        IndexMutGuard::new(&mut destination[..indices.len()], false, &mut dst_scratch)?;

    let scratch = BumpScratch::new();
    let hasher = VertexHasher {
        vertices,
        size: vertex_size,
        stride: vertex_stride,
    };

    let mut remap = scratch.alloc_nested::<u32>(vertex_count)?;
    generate_vertex_remap_impl(
        &mut remap,
        Some(idx_slice.as_slice()),
        vertex_count,
        &hasher,
        &scratch,
    )?;

    filter_index_buffer_impl(
        dst_guard.as_mut_slice(),
        idx_slice.as_slice(),
        &remap,
        vertex_count,
        &scratch,
    )
}

/// Filters out degenerate and duplicate triangles using multiple vertex streams (at most 16).
pub fn filter_index_buffer_multi<T: Index>(
    destination: &mut [T],
    indices: &[T],
    vertex_count: usize,
    streams: &[VertexStream<'_>],
) -> Result<usize, Error> {
    if !indices.len().is_multiple_of(3) {
        return Err(Error::InvalidInput("index count must be a multiple of 3"));
    }
    if destination.len() < indices.len() {
        return Err(Error::BufferTooSmall);
    }
    validate_streams(streams, vertex_count)?;

    let mut idx_scratch = BumpScratch::new();
    let idx_slice = IndexSlice::new(indices, &mut idx_scratch)?;

    let mut dst_scratch = BumpScratch::new();
    let mut dst_guard =
        IndexMutGuard::new(&mut destination[..indices.len()], false, &mut dst_scratch)?;

    let scratch = BumpScratch::new();
    let hasher = VertexStreamHasher { streams };

    let mut remap = scratch.alloc_nested::<u32>(vertex_count)?;
    generate_vertex_remap_impl(
        &mut remap,
        Some(idx_slice.as_slice()),
        vertex_count,
        &hasher,
        &scratch,
    )?;

    filter_index_buffer_impl(
        dst_guard.as_mut_slice(),
        idx_slice.as_slice(),
        &remap,
        vertex_count,
        &scratch,
    )
}

/// Filters out degenerate and duplicate triangles in-place.
pub fn filter_index_buffer_in_place<T: Index>(
    indices: &mut [T],
    vertices: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    vertex_stride: usize,
) -> Result<usize, Error> {
    if !indices.len().is_multiple_of(3) {
        return Err(Error::InvalidInput("index count must be a multiple of 3"));
    }
    validate_vertex_buffer(vertices, vertex_count, vertex_size, vertex_stride)?;

    let scratch = BumpScratch::new();
    let mut copy = scratch.alloc_nested::<u32>(indices.len())?;
    for (dst, &src) in copy.iter_mut().zip(indices.iter()) {
        *dst = src.to_u32();
    }

    let mut dst_scratch = BumpScratch::new();
    let mut dst_guard = IndexMutGuard::new(indices, false, &mut dst_scratch)?;

    let hasher = VertexHasher {
        vertices,
        size: vertex_size,
        stride: vertex_stride,
    };

    let mut remap = scratch.alloc_nested::<u32>(vertex_count)?;
    generate_vertex_remap_impl(&mut remap, Some(&copy), vertex_count, &hasher, &scratch)?;

    filter_index_buffer_impl(
        dst_guard.as_mut_slice(),
        &copy,
        &remap,
        vertex_count,
        &scratch,
    )
}

/// Generates a shadow/Z-prepass index buffer mapping equivalent vertices to their first occurrence.
pub fn generate_shadow_index_buffer<T: Index>(
    destination: &mut [T],
    indices: &[T],
    vertices: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    vertex_stride: usize,
) -> Result<(), Error> {
    if !indices.len().is_multiple_of(3) {
        return Err(Error::InvalidInput("index count must be a multiple of 3"));
    }
    if destination.len() < indices.len() {
        return Err(Error::BufferTooSmall);
    }
    validate_vertex_buffer(vertices, vertex_count, vertex_size, vertex_stride)?;

    let mut idx_scratch = BumpScratch::new();
    let idx_slice = IndexSlice::new(indices, &mut idx_scratch)?;

    let mut dst_scratch = BumpScratch::new();
    let mut dst_guard =
        IndexMutGuard::new(&mut destination[..indices.len()], false, &mut dst_scratch)?;

    let scratch = BumpScratch::new();
    let hasher = VertexHasher {
        vertices,
        size: vertex_size,
        stride: vertex_stride,
    };

    generate_shadow_buffer_impl(
        dst_guard.as_mut_slice(),
        idx_slice.as_slice(),
        vertex_count,
        &hasher,
        &scratch,
    )
}

/// Generates a shadow/Z-prepass index buffer using multiple vertex streams (at most 16).
pub fn generate_shadow_index_buffer_multi<T: Index>(
    destination: &mut [T],
    indices: &[T],
    vertex_count: usize,
    streams: &[VertexStream<'_>],
) -> Result<(), Error> {
    if !indices.len().is_multiple_of(3) {
        return Err(Error::InvalidInput("index count must be a multiple of 3"));
    }
    if destination.len() < indices.len() {
        return Err(Error::BufferTooSmall);
    }
    validate_streams(streams, vertex_count)?;

    let mut idx_scratch = BumpScratch::new();
    let idx_slice = IndexSlice::new(indices, &mut idx_scratch)?;

    let mut dst_scratch = BumpScratch::new();
    let mut dst_guard =
        IndexMutGuard::new(&mut destination[..indices.len()], false, &mut dst_scratch)?;

    let scratch = BumpScratch::new();
    let hasher = VertexStreamHasher { streams };

    generate_shadow_buffer_impl(
        dst_guard.as_mut_slice(),
        idx_slice.as_slice(),
        vertex_count,
        &hasher,
        &scratch,
    )
}

/// Generates a remap table mapping all vertices with identical positions to the same existing index.
pub fn generate_position_remap(
    destination: &mut [u32],
    positions: PositionView<'_>,
) -> Result<(), Error> {
    let vertex_count = positions.vertex_count();
    if destination.len() < vertex_count {
        return Err(Error::BufferTooSmall);
    }

    let scratch = BumpScratch::new();
    let hasher: VertexCustomHasher<'_, fn(u32, u32) -> bool> = VertexCustomHasher {
        positions,
        callback: RefCell::new(None),
    };

    let table_size = hash_buckets(vertex_count);
    let mut table = scratch.alloc_nested::<u32>(table_size)?;
    table.fill(EMPTY_U32);

    for (i, slot) in destination[..vertex_count].iter_mut().enumerate() {
        let index = i as u32;
        let bucket = hash_lookup(
            &table,
            &index,
            EMPTY_U32,
            |&k| hasher.hash(k),
            |&a, &b| hasher.equal(a, b),
        );
        if table[bucket] == EMPTY_U32 {
            table[bucket] = index;
        }
        *slot = table[bucket];
    }

    Ok(())
}
