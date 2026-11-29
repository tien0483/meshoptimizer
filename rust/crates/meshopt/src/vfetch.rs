//! Vertex fetch cache optimizers.

use alloc::vec;

use crate::index::Index;
use crate::Error;

fn validate_vertex_buffer(
    buf_len: usize,
    vertex_count: usize,
    vertex_size: usize,
) -> Result<usize, Error> {
    if vertex_size == 0 || vertex_size > 256 {
        return Err(Error::InvalidInput("vertex_size must be in 1..=256"));
    }
    let total = vertex_count
        .checked_mul(vertex_size)
        .ok_or(Error::AllocationOverflow)?;
    if buf_len < total {
        return Err(Error::InvalidInput(
            "vertex buffer shorter than vertex_count * vertex_size",
        ));
    }
    Ok(total)
}

/// Reorders vertices into `destination` and updates `indices` in-place to reduce memory fetches.
/// Returns the number of unique referenced vertices.
pub fn optimize_vertex_fetch<T: Index>(
    destination: &mut [u8],
    indices: &mut [T],
    vertices: &[u8],
    vertex_count: usize,
    vertex_size: usize,
) -> Result<usize, Error> {
    validate_vertex_buffer(vertices.len(), vertex_count, vertex_size)?;

    if indices.is_empty() {
        return Ok(0);
    }

    let mut vertex_remap = vec![u32::MAX; vertex_count];
    let mut next_vertex = 0usize;

    for idx_ref in indices.iter_mut() {
        let index = idx_ref.to_u32() as usize;
        if index >= vertex_count {
            return Err(Error::InvalidInput("vertex index out of bounds"));
        }

        let mut remap = vertex_remap[index];
        if remap == u32::MAX {
            let dst_start = next_vertex * vertex_size;
            let dst_end = dst_start + vertex_size;
            if destination.len() < dst_end {
                return Err(Error::BufferTooSmall);
            }
            let src_start = index * vertex_size;
            let src_end = src_start + vertex_size;
            destination[dst_start..dst_end].copy_from_slice(&vertices[src_start..src_end]);

            remap = next_vertex as u32;
            vertex_remap[index] = remap;
            next_vertex += 1;
        }

        *idx_ref = T::from_u32(remap);
    }

    Ok(next_vertex)
}

/// In-place version of [`optimize_vertex_fetch`] mutating both `vertices` and `indices`.
pub fn optimize_vertex_fetch_in_place<T: Index>(
    indices: &mut [T],
    vertices: &mut [u8],
    vertex_count: usize,
    vertex_size: usize,
) -> Result<usize, Error> {
    let total = validate_vertex_buffer(vertices.len(), vertex_count, vertex_size)?;
    if indices.is_empty() {
        return Ok(0);
    }
    let copy = vertices[..total].to_vec();
    optimize_vertex_fetch(vertices, indices, &copy, vertex_count, vertex_size)
}

/// Generates a vertex fetch remap table (`destination.len() >= vertex_count`).
/// Returns the number of unique referenced vertices.
pub fn optimize_vertex_fetch_remap<T: Index>(
    destination: &mut [u32],
    indices: &[T],
    vertex_count: usize,
) -> Result<usize, Error> {
    if destination.len() < vertex_count {
        return Err(Error::BufferTooSmall);
    }

    destination[..vertex_count].fill(u32::MAX);

    let mut next_vertex = 0u32;
    for &idx in indices {
        let index = idx.to_u32() as usize;
        if index >= vertex_count {
            return Err(Error::InvalidInput("vertex index out of bounds"));
        }

        if destination[index] == u32::MAX {
            destination[index] = next_vertex;
            next_vertex += 1;
        }
    }

    Ok(next_vertex as usize)
}
