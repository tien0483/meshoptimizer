//! Vertex transform cache optimizers (Forsyth LRU, strip-oriented, Tipsify FIFO).

use alloc::vec;

use crate::index::{Index, IndexMutGuard, IndexSlice};
use crate::scratch::BumpScratch;
use crate::Error;

const CACHE_SIZE_MAX: usize = 16;
const VALENCE_MAX: usize = 8;

struct VertexScoreTable {
    cache: [f32; 1 + CACHE_SIZE_MAX],
    live: [f32; 1 + VALENCE_MAX],
}

// Tuned to minimize the ACMR of a GPU that has a cache profile similar to NVidia and AMD.
const VERTEX_SCORE_TABLE: VertexScoreTable = VertexScoreTable {
    cache: [
        0.0, 0.779, 0.791, 0.789, 0.981, 0.843, 0.726, 0.847, 0.882, 0.867, 0.799, 0.642, 0.613,
        0.600, 0.568, 0.372, 0.234,
    ],
    live: [0.0, 0.995, 0.713, 0.450, 0.404, 0.059, 0.005, 0.147, 0.006],
};

// Tuned to minimize the encoded index buffer size.
const VERTEX_SCORE_TABLE_STRIP: VertexScoreTable = VertexScoreTable {
    cache: [
        0.0, 1.000, 1.000, 1.000, 0.453, 0.561, 0.490, 0.459, 0.179, 0.526, 0.000, 0.227, 0.184,
        0.490, 0.112, 0.050, 0.131,
    ],
    live: [0.0, 0.956, 0.786, 0.577, 0.558, 0.618, 0.549, 0.499, 0.489],
};

struct TriangleAdjacency {
    counts: alloc::vec::Vec<u32>,
    offsets: alloc::vec::Vec<u32>,
    data: alloc::vec::Vec<u32>,
}

fn build_triangle_adjacency(
    indices: &[u32],
    vertex_count: usize,
) -> Result<TriangleAdjacency, Error> {
    let index_count = indices.len();
    let face_count = index_count / 3;

    let mut counts = vec![0u32; vertex_count];
    let mut offsets = vec![0u32; vertex_count];
    let mut data = vec![0u32; index_count];

    for &idx in indices {
        let v = idx as usize;
        if v >= vertex_count {
            return Err(Error::InvalidInput("vertex index out of bounds"));
        }
        counts[v] += 1;
    }

    let mut offset = 0u32;
    for i in 0..vertex_count {
        offsets[i] = offset;
        offset += counts[i];
    }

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

    Ok(TriangleAdjacency {
        counts,
        offsets,
        data,
    })
}

#[inline]
fn vertex_score(table: &VertexScoreTable, cache_position: isize, live_triangles: u32) -> f32 {
    let live_clamped = (live_triangles as usize).min(VALENCE_MAX);
    table.cache[(1 + cache_position) as usize] + table.live[live_clamped]
}

#[inline]
fn get_next_triangle_dead_end(input_cursor: &mut u32, emitted_flags: &[u8]) -> u32 {
    let face_count = emitted_flags.len() as u32;
    while *input_cursor < face_count {
        let idx = *input_cursor;
        if emitted_flags[idx as usize] == 0 {
            return idx;
        }
        *input_cursor += 1;
    }
    u32::MAX
}

fn optimize_vertex_cache_table_u32(
    destination: &mut [u32],
    indices: &[u32],
    vertex_count: usize,
    table: &VertexScoreTable,
) -> Result<(), Error> {
    let index_count = indices.len();
    if index_count == 0 {
        return Ok(());
    }
    if vertex_count == 0 {
        return Err(Error::InvalidInput(
            "vertex_count must be > 0 for non-empty mesh",
        ));
    }

    let cache_size = 16usize;
    let face_count = index_count / 3;

    let mut adjacency = build_triangle_adjacency(indices, vertex_count)?;
    let mut emitted_flags = vec![0u8; face_count];

    let mut vertex_scores = vec![0.0f32; vertex_count];
    for (score, &live) in vertex_scores.iter_mut().zip(adjacency.counts.iter()) {
        *score = vertex_score(table, -1, live);
    }

    let mut triangle_scores = vec![0.0f32; face_count];
    for i in 0..face_count {
        let a = indices[i * 3] as usize;
        let b = indices[i * 3 + 1] as usize;
        let c = indices[i * 3 + 2] as usize;
        triangle_scores[i] = vertex_scores[a] + vertex_scores[b] + vertex_scores[c];
    }

    let mut cache_a = [0u32; CACHE_SIZE_MAX + 4];
    let mut cache_b = [0u32; CACHE_SIZE_MAX + 4];
    let mut cache_is_a = true;
    let mut cache_count = 0usize;

    let mut current_triangle = 0u32;
    let mut input_cursor = 1u32;
    let mut output_triangle = 0usize;

    while current_triangle != u32::MAX {
        let tri_idx = current_triangle as usize;
        let a = indices[tri_idx * 3];
        let b = indices[tri_idx * 3 + 1];
        let c = indices[tri_idx * 3 + 2];

        destination[output_triangle * 3] = a;
        destination[output_triangle * 3 + 1] = b;
        destination[output_triangle * 3 + 2] = c;
        output_triangle += 1;

        emitted_flags[tri_idx] = 1;
        triangle_scores[tri_idx] = 0.0;

        let (cache_old, cache_new) = if cache_is_a {
            (&cache_a[..cache_count], &mut cache_b)
        } else {
            (&cache_b[..cache_count], &mut cache_a)
        };

        let mut cache_write = 0usize;
        cache_new[cache_write] = a;
        cache_write += 1;
        cache_new[cache_write] = b;
        cache_write += 1;
        cache_new[cache_write] = c;
        cache_write += 1;

        for &index in cache_old {
            cache_new[cache_write] = index;
            cache_write += ((index != a) & (index != b) & (index != c)) as usize;
        }

        cache_is_a = !cache_is_a;
        cache_count = cache_write.min(cache_size);

        // Remove emitted triangle from adjacency data
        for &index in &[a, b, c] {
            let v = index as usize;
            let start = adjacency.offsets[v] as usize;
            let count = adjacency.counts[v] as usize;
            let neighbors = &mut adjacency.data[start..start + count];

            for i in 0..count {
                if neighbors[i] == current_triangle {
                    neighbors[i] = neighbors[count - 1];
                    adjacency.counts[v] -= 1;
                    break;
                }
            }
        }

        let cache = if cache_is_a {
            &cache_a[..cache_write]
        } else {
            &cache_b[..cache_write]
        };

        let mut best_triangle = u32::MAX;
        let mut best_score = 0.0f32;

        for (i, &index) in cache.iter().enumerate() {
            let v = index as usize;
            let live = adjacency.counts[v];
            if live == 0 {
                continue;
            }

            let cache_position = if i >= cache_size { -1 } else { i as isize };
            let score = vertex_score(table, cache_position, live);
            let score_diff = score - vertex_scores[v];
            vertex_scores[v] = score;

            let start = adjacency.offsets[v] as usize;
            let end = start + live as usize;
            for &tri in &adjacency.data[start..end] {
                let tri_u = tri as usize;
                let tri_score = triangle_scores[tri_u] + score_diff;
                if best_score < tri_score {
                    best_triangle = tri;
                    best_score = tri_score;
                }
                triangle_scores[tri_u] = tri_score;
            }
        }

        current_triangle = best_triangle;
        if current_triangle == u32::MAX {
            current_triangle = get_next_triangle_dead_end(&mut input_cursor, &emitted_flags);
        }
    }

    Ok(())
}

fn get_next_vertex_dead_end(
    dead_end: &[u32],
    dead_end_top: &mut usize,
    input_cursor: &mut u32,
    live_triangles: &[u32],
) -> u32 {
    while *dead_end_top > 0 {
        *dead_end_top -= 1;
        let vertex = dead_end[*dead_end_top];
        if live_triangles[vertex as usize] > 0 {
            return vertex;
        }
    }

    let vertex_count = live_triangles.len() as u32;
    while *input_cursor < vertex_count {
        let idx = *input_cursor;
        if live_triangles[idx as usize] > 0 {
            return idx;
        }
        *input_cursor += 1;
    }

    u32::MAX
}

fn get_next_vertex_neighbor(
    next_candidates: &[u32],
    live_triangles: &[u32],
    cache_timestamps: &[u32],
    timestamp: u32,
    cache_size: u32,
) -> u32 {
    let mut best_candidate = u32::MAX;
    let mut best_priority = -1i32;

    for &vertex in next_candidates {
        let v = vertex as usize;
        let live = live_triangles[v];
        if live > 0 {
            let mut priority = 0i32;
            if 2 * live + timestamp - cache_timestamps[v] <= cache_size {
                priority = (timestamp - cache_timestamps[v]) as i32;
            }
            if priority > best_priority {
                best_candidate = vertex;
                best_priority = priority;
            }
        }
    }

    best_candidate
}

fn optimize_vertex_cache_fifo_u32(
    destination: &mut [u32],
    indices: &[u32],
    vertex_count: usize,
    cache_size: u32,
) -> Result<(), Error> {
    if cache_size < 3 {
        return Err(Error::InvalidInput("cache_size must be at least 3"));
    }

    let index_count = indices.len();
    if index_count == 0 {
        return Ok(());
    }
    if vertex_count == 0 {
        return Err(Error::InvalidInput(
            "vertex_count must be > 0 for non-empty mesh",
        ));
    }

    let face_count = index_count / 3;
    let adjacency = build_triangle_adjacency(indices, vertex_count)?;

    let mut live_triangles = adjacency.counts.clone();
    let mut cache_timestamps = vec![0u32; vertex_count];
    let mut dead_end = vec![0u32; index_count];
    let mut dead_end_top = 0usize;
    let mut emitted_flags = vec![0u8; face_count];

    let mut current_vertex = 0u32;
    let mut timestamp = cache_size + 1;
    let mut input_cursor = 1u32;
    let mut output_triangle = 0usize;

    while current_vertex != u32::MAX {
        let next_candidates_start = dead_end_top;

        let cv = current_vertex as usize;
        let start = adjacency.offsets[cv] as usize;
        let end = start + adjacency.counts[cv] as usize;

        for &triangle in &adjacency.data[start..end] {
            let tri_u = triangle as usize;
            if emitted_flags[tri_u] == 0 {
                let a = indices[tri_u * 3];
                let b = indices[tri_u * 3 + 1];
                let c = indices[tri_u * 3 + 2];

                destination[output_triangle * 3] = a;
                destination[output_triangle * 3 + 1] = b;
                destination[output_triangle * 3 + 2] = c;
                output_triangle += 1;

                dead_end[dead_end_top] = a;
                dead_end[dead_end_top + 1] = b;
                dead_end[dead_end_top + 2] = c;
                dead_end_top += 3;

                live_triangles[a as usize] -= 1;
                live_triangles[b as usize] -= 1;
                live_triangles[c as usize] -= 1;

                if timestamp - cache_timestamps[a as usize] > cache_size {
                    cache_timestamps[a as usize] = timestamp;
                    timestamp += 1;
                }
                if timestamp - cache_timestamps[b as usize] > cache_size {
                    cache_timestamps[b as usize] = timestamp;
                    timestamp += 1;
                }
                if timestamp - cache_timestamps[c as usize] > cache_size {
                    cache_timestamps[c as usize] = timestamp;
                    timestamp += 1;
                }

                emitted_flags[tri_u] = 1;
            }
        }

        let next_candidates = &dead_end[next_candidates_start..dead_end_top];
        current_vertex = get_next_vertex_neighbor(
            next_candidates,
            &live_triangles,
            &cache_timestamps,
            timestamp,
            cache_size,
        );

        if current_vertex == u32::MAX {
            current_vertex = get_next_vertex_dead_end(
                &dead_end,
                &mut dead_end_top,
                &mut input_cursor,
                &live_triangles,
            );
        }
    }

    Ok(())
}

fn validate_vcache_args(dst_len: usize, src_len: usize) -> Result<(), Error> {
    if !src_len.is_multiple_of(3) {
        return Err(Error::InvalidInput("index count must be a multiple of 3"));
    }
    if dst_len < src_len {
        return Err(Error::BufferTooSmall);
    }
    Ok(())
}

fn run_table_out_of_place<T: Index>(
    destination: &mut [T],
    indices: &[T],
    vertex_count: usize,
    table: &VertexScoreTable,
) -> Result<(), Error> {
    validate_vcache_args(destination.len(), indices.len())?;
    let mut scratch_src = BumpScratch::new();
    let mut scratch_dst = BumpScratch::new();
    let src = IndexSlice::new(indices, &mut scratch_src)?;
    let mut dst = IndexMutGuard::new(&mut destination[..indices.len()], false, &mut scratch_dst)?;
    optimize_vertex_cache_table_u32(dst.as_mut_slice(), src.as_slice(), vertex_count, table)?;
    dst.finish();
    Ok(())
}

fn run_table_in_place<T: Index>(
    indices: &mut [T],
    vertex_count: usize,
    table: &VertexScoreTable,
) -> Result<(), Error> {
    validate_vcache_args(indices.len(), indices.len())?;
    let copy: alloc::vec::Vec<u32> = indices.iter().map(|&src| src.to_u32()).collect();
    let mut scratch_dst = BumpScratch::new();
    let mut dst = IndexMutGuard::new(indices, false, &mut scratch_dst)?;
    optimize_vertex_cache_table_u32(dst.as_mut_slice(), &copy, vertex_count, table)?;
    dst.finish();
    Ok(())
}

/// Reorders `indices` into `destination` to reduce GPU vertex shader invocations (Forsyth LRU).
pub fn optimize_vertex_cache<T: Index>(
    destination: &mut [T],
    indices: &[T],
    vertex_count: usize,
) -> Result<(), Error> {
    run_table_out_of_place(destination, indices, vertex_count, &VERTEX_SCORE_TABLE)
}

/// In-place version of [`optimize_vertex_cache`].
pub fn optimize_vertex_cache_in_place<T: Index>(
    indices: &mut [T],
    vertex_count: usize,
) -> Result<(), Error> {
    run_table_in_place(indices, vertex_count, &VERTEX_SCORE_TABLE)
}

/// Reorders `indices` into `destination` for strip-like caches and improved compression.
pub fn optimize_vertex_cache_strip<T: Index>(
    destination: &mut [T],
    indices: &[T],
    vertex_count: usize,
) -> Result<(), Error> {
    run_table_out_of_place(
        destination,
        indices,
        vertex_count,
        &VERTEX_SCORE_TABLE_STRIP,
    )
}

/// In-place version of [`optimize_vertex_cache_strip`].
pub fn optimize_vertex_cache_strip_in_place<T: Index>(
    indices: &mut [T],
    vertex_count: usize,
) -> Result<(), Error> {
    run_table_in_place(indices, vertex_count, &VERTEX_SCORE_TABLE_STRIP)
}

/// Reorders `indices` into `destination` using a Tipsify FIFO cache of size `cache_size`.
pub fn optimize_vertex_cache_fifo<T: Index>(
    destination: &mut [T],
    indices: &[T],
    vertex_count: usize,
    cache_size: u32,
) -> Result<(), Error> {
    validate_vcache_args(destination.len(), indices.len())?;
    let mut scratch_src = BumpScratch::new();
    let mut scratch_dst = BumpScratch::new();
    let src = IndexSlice::new(indices, &mut scratch_src)?;
    let mut dst = IndexMutGuard::new(&mut destination[..indices.len()], false, &mut scratch_dst)?;
    optimize_vertex_cache_fifo_u32(dst.as_mut_slice(), src.as_slice(), vertex_count, cache_size)?;
    dst.finish();
    Ok(())
}

/// In-place version of [`optimize_vertex_cache_fifo`].
pub fn optimize_vertex_cache_fifo_in_place<T: Index>(
    indices: &mut [T],
    vertex_count: usize,
    cache_size: u32,
) -> Result<(), Error> {
    validate_vcache_args(indices.len(), indices.len())?;
    let copy: alloc::vec::Vec<u32> = indices.iter().map(|&src| src.to_u32()).collect();
    let mut scratch_dst = BumpScratch::new();
    let mut dst = IndexMutGuard::new(indices, false, &mut scratch_dst)?;
    optimize_vertex_cache_fifo_u32(dst.as_mut_slice(), &copy, vertex_count, cache_size)?;
    dst.finish();
    Ok(())
}
