//! Topology index buffer generators (adjacency, tessellation, provoking).

use crate::hash::{hash_buckets, hash_lookup, murmur64b_pair};
use crate::index::{Index, IndexMutGuard, IndexSlice};
use crate::remap::build_position_remap;
use crate::scratch::BumpScratch;
use crate::stream::PositionView;
use crate::Error;

const EMPTY_U32: u32 = u32::MAX;
const EMPTY_U64: u64 = u64::MAX;

#[inline]
fn hash_edge(remap: &[u32], edge: u64) -> usize {
    let e0 = (edge >> 32) as usize;
    let e1 = (edge as u32) as usize;
    murmur64b_pair(remap[e0], remap[e1]) as usize
}

#[inline]
fn equal_edge(remap: &[u32], lhs: u64, rhs: u64) -> bool {
    let l0 = (lhs >> 32) as usize;
    let l1 = (lhs as u32) as usize;
    let r0 = (rhs >> 32) as usize;
    let r1 = (rhs as u32) as usize;
    remap[l0] == remap[r0] && remap[l1] == remap[r1]
}

/// Generates a 6-vertex-per-triangle adjacency index buffer (`destination.len() >= indices.len() * 2`).
pub fn generate_adjacency_index_buffer<T: Index>(
    destination: &mut [T],
    indices: &[T],
    positions: PositionView<'_>,
) -> Result<(), Error> {
    if !indices.len().is_multiple_of(3) {
        return Err(Error::InvalidInput("index count must be a multiple of 3"));
    }
    let out_len = indices
        .len()
        .checked_mul(2)
        .ok_or(Error::AllocationOverflow)?;
    if destination.len() < out_len {
        return Err(Error::BufferTooSmall);
    }

    let vertex_count = positions.vertex_count();
    let scratch = BumpScratch::new();

    let mut remap = scratch.alloc_nested::<u32>(vertex_count)?;
    build_position_remap(&mut remap, positions, &scratch)?;

    let mut idx_scratch = BumpScratch::new();
    let idx_slice = IndexSlice::new(indices, &mut idx_scratch)?;
    let idx = idx_slice.as_slice();

    let mut dst_scratch = BumpScratch::new();
    let mut dst_guard = IndexMutGuard::new(&mut destination[..out_len], false, &mut dst_scratch)?;
    let dst = dst_guard.as_mut_slice();

    let edge_table_size = hash_buckets(idx.len());
    let mut edge_table = scratch.alloc_nested::<u64>(edge_table_size)?;
    edge_table.fill(EMPTY_U64);
    let mut edge_vertex_table = scratch.alloc_nested::<u32>(edge_table_size)?;
    edge_vertex_table.fill(EMPTY_U32);

    const NEXT: [usize; 4] = [1, 2, 0, 1];

    for i in (0..idx.len()).step_by(3) {
        for e in 0..3 {
            let i0 = idx[i + e];
            let i1 = idx[i + NEXT[e]];
            let i2 = idx[i + NEXT[e + 1]];
            if (i0 as usize) >= vertex_count
                || (i1 as usize) >= vertex_count
                || (i2 as usize) >= vertex_count
            {
                return Err(Error::InvalidInput("index out of bounds"));
            }

            let edge = (u64::from(i0) << 32) | u64::from(i1);
            let bucket = hash_lookup(
                &edge_table,
                &edge,
                EMPTY_U64,
                |&k| hash_edge(&remap, k),
                |&a, &b| equal_edge(&remap, a, b),
            );
            if edge_table[bucket] == EMPTY_U64 {
                edge_table[bucket] = edge;
                edge_vertex_table[bucket] = i2;
            }
        }
    }

    for i in (0..idx.len()).step_by(3) {
        let mut patch = [0u32; 6];
        for e in 0..3 {
            let i0 = idx[i + e];
            let i1 = idx[i + NEXT[e]];

            // opposite edge
            let edge = (u64::from(i1) << 32) | u64::from(i0);
            let bucket = hash_lookup(
                &edge_table,
                &edge,
                EMPTY_U64,
                |&k| hash_edge(&remap, k),
                |&a, &b| equal_edge(&remap, a, b),
            );

            patch[e * 2] = i0;
            patch[e * 2 + 1] = if edge_table[bucket] == EMPTY_U64 {
                i0
            } else {
                edge_vertex_table[bucket]
            };
        }

        dst[i * 2..i * 2 + 6].copy_from_slice(&patch);
    }

    Ok(())
}

/// Generates a 12-vertex-per-triangle PN-AEN tessellation index buffer (`destination.len() >= indices.len() * 4`).
pub fn generate_tessellation_index_buffer<T: Index>(
    destination: &mut [T],
    indices: &[T],
    positions: PositionView<'_>,
) -> Result<(), Error> {
    if !indices.len().is_multiple_of(3) {
        return Err(Error::InvalidInput("index count must be a multiple of 3"));
    }
    let out_len = indices
        .len()
        .checked_mul(4)
        .ok_or(Error::AllocationOverflow)?;
    if destination.len() < out_len {
        return Err(Error::BufferTooSmall);
    }

    let vertex_count = positions.vertex_count();
    let scratch = BumpScratch::new();

    let mut remap = scratch.alloc_nested::<u32>(vertex_count)?;
    build_position_remap(&mut remap, positions, &scratch)?;

    let mut idx_scratch = BumpScratch::new();
    let idx_slice = IndexSlice::new(indices, &mut idx_scratch)?;
    let idx = idx_slice.as_slice();

    let mut dst_scratch = BumpScratch::new();
    let mut dst_guard = IndexMutGuard::new(&mut destination[..out_len], false, &mut dst_scratch)?;
    let dst = dst_guard.as_mut_slice();

    let edge_table_size = hash_buckets(idx.len());
    let mut edge_table = scratch.alloc_nested::<u64>(edge_table_size)?;
    edge_table.fill(EMPTY_U64);

    const NEXT: [usize; 3] = [1, 2, 0];

    for i in (0..idx.len()).step_by(3) {
        for e in 0..3 {
            let i0 = idx[i + e];
            let i1 = idx[i + NEXT[e]];
            if (i0 as usize) >= vertex_count || (i1 as usize) >= vertex_count {
                return Err(Error::InvalidInput("index out of bounds"));
            }

            let edge = (u64::from(i0) << 32) | u64::from(i1);
            let bucket = hash_lookup(
                &edge_table,
                &edge,
                EMPTY_U64,
                |&k| hash_edge(&remap, k),
                |&a, &b| equal_edge(&remap, a, b),
            );
            if edge_table[bucket] == EMPTY_U64 {
                edge_table[bucket] = edge;
            }
        }
    }

    for i in (0..idx.len()).step_by(3) {
        let mut patch = [0u32; 12];
        for e in 0..3 {
            let i0 = idx[i + e];
            let i1 = idx[i + NEXT[e]];

            // opposite edge
            let edge = (u64::from(i1) << 32) | u64::from(i0);
            let bucket = hash_lookup(
                &edge_table,
                &edge,
                EMPTY_U64,
                |&k| hash_edge(&remap, k),
                |&a, &b| equal_edge(&remap, a, b),
            );
            let mut oppe = edge_table[bucket];
            if oppe == EMPTY_U64 {
                oppe = edge;
            }

            // triangle index (0, 1, 2)
            patch[e] = i0;
            // opposite edge (3, 4; 5, 6; 7, 8)
            patch[3 + e * 2] = oppe as u32;
            patch[3 + e * 2 + 1] = (oppe >> 32) as u32;
            // dominant vertex (9, 10, 11)
            patch[9 + e] = remap[i0 as usize];
        }

        dst[i * 4..i * 4 + 12].copy_from_slice(&patch);
    }

    Ok(())
}

/// Generates a provoking-vertex index buffer and reorder table, returning the reorder table size.
pub fn generate_provoking_index_buffer<T: Index>(
    destination: &mut [T],
    reorder: &mut [u32],
    indices: &[T],
    vertex_count: usize,
) -> Result<usize, Error> {
    if !indices.len().is_multiple_of(3) {
        return Err(Error::InvalidInput("index count must be a multiple of 3"));
    }
    if destination.len() < indices.len() {
        return Err(Error::BufferTooSmall);
    }
    let max_reorder = vertex_count
        .checked_add(indices.len() / 3)
        .ok_or(Error::AllocationOverflow)?;
    if reorder.len() < max_reorder {
        return Err(Error::BufferTooSmall);
    }

    let mut idx_scratch = BumpScratch::new();
    let idx_slice = IndexSlice::new(indices, &mut idx_scratch)?;
    let idx = idx_slice.as_slice();

    let mut dst_scratch = BumpScratch::new();
    let mut dst_guard = IndexMutGuard::new(&mut destination[..idx.len()], false, &mut dst_scratch)?;
    let dst = dst_guard.as_mut_slice();

    let scratch = BumpScratch::new();
    let mut remap = scratch.alloc_nested::<u32>(vertex_count)?;
    remap.fill(EMPTY_U32);

    // 8-bit counters matching C++ valence heuristic
    let mut valence = scratch.alloc_nested::<u8>(vertex_count)?;
    valence.fill(0);

    for &index in idx {
        if (index as usize) >= vertex_count {
            return Err(Error::InvalidInput("index out of bounds"));
        }
        valence[index as usize] = valence[index as usize].wrapping_add(1);
    }

    let mut reorder_offset: usize = 0;

    // Pass 1: assign provoking vertices
    for i in (0..idx.len()).step_by(3) {
        let mut a = idx[i];
        let mut b = idx[i + 1];
        let mut c = idx[i + 2];

        let va = if remap[a as usize] == EMPTY_U32 {
            u32::from(valence[a as usize])
        } else {
            EMPTY_U32
        };
        let vb = if remap[b as usize] == EMPTY_U32 {
            u32::from(valence[b as usize])
        } else {
            EMPTY_U32
        };
        let vc = if remap[c as usize] == EMPTY_U32 {
            u32::from(valence[c as usize])
        } else {
            EMPTY_U32
        };

        if vb != EMPTY_U32 && vb <= va && vb <= vc {
            (a, b, c) = (b, c, a);
        } else if vc != EMPTY_U32 && vc <= va && vc <= vb {
            (a, b, c) = (c, a, b);
        }

        if reorder_offset > T::MAX_VALUE {
            return Err(Error::IndexOverflow);
        }
        let newidx = reorder_offset as u32;

        if remap[a as usize] == EMPTY_U32 {
            remap[a as usize] = newidx;
        }

        reorder[reorder_offset] = a;
        reorder_offset += 1;

        dst[i] = newidx;
        dst[i + 1] = b;
        dst[i + 2] = c;

        valence[a as usize] = valence[a as usize].wrapping_sub(1);
        valence[b as usize] = valence[b as usize].wrapping_sub(1);
        valence[c as usize] = valence[c as usize].wrapping_sub(1);
    }

    // Pass 2: remap or clone non-provoking vertices
    let mut step = 1usize;
    let mut i = 1usize;
    while i < idx.len() {
        let index = dst[i];
        if remap[index as usize] == EMPTY_U32 {
            if reorder_offset > T::MAX_VALUE {
                return Err(Error::IndexOverflow);
            }
            let newidx = reorder_offset as u32;
            remap[index as usize] = newidx;
            reorder[reorder_offset] = index;
            reorder_offset += 1;
        }
        dst[i] = remap[index as usize];
        i += step;
        step ^= 3;
    }

    debug_assert!(reorder_offset <= max_reorder);
    Ok(reorder_offset)
}
