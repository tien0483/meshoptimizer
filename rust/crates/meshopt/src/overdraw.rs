//! Overdraw optimizer (hard/soft cluster boundaries + 11-bit counting sort).

use alloc::vec;
use alloc::vec::Vec;

use crate::index::{Index, IndexMutGuard, IndexSlice};
use crate::quant::quantize_unorm;
use crate::scratch::BumpScratch;
use crate::stream::PositionView;
use crate::Error;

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
        let mut y = f32::from_bits((x.to_bits() >> 1) + 0x1fc0_0000);
        for _ in 0..4 {
            y = 0.5 * (y + x / y);
        }
        y
    }
}

#[inline]
fn read_pos(positions: PositionView<'_>, index: usize) -> [f32; 3] {
    let off = index * positions.stride();
    let b = &positions.as_bytes()[off..off + 12];
    [
        f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        f32::from_le_bytes([b[4], b[5], b[6], b[7]]),
        f32::from_le_bytes([b[8], b[9], b[10], b[11]]),
    ]
}

fn calculate_sort_data(
    sort_data: &mut [f32],
    indices: &[u32],
    positions: PositionView<'_>,
    clusters: &[u32],
) {
    let vertex_count = positions.vertex_count();
    let index_count = indices.len();
    let cluster_count = clusters.len();

    let mut mesh_centroid = [0.0f32; 3];
    for i in 0..vertex_count {
        let p = read_pos(positions, i);
        mesh_centroid[0] += p[0];
        mesh_centroid[1] += p[1];
        mesh_centroid[2] += p[2];
    }

    mesh_centroid[0] /= vertex_count as f32;
    mesh_centroid[1] /= vertex_count as f32;
    mesh_centroid[2] /= vertex_count as f32;

    for cluster in 0..cluster_count {
        let cluster_begin = clusters[cluster] as usize * 3;
        let cluster_end = if cluster + 1 < cluster_count {
            clusters[cluster + 1] as usize * 3
        } else {
            index_count
        };

        let mut cluster_area = 0.0f32;
        let mut cluster_centroid = [0.0f32; 3];
        let mut cluster_normal = [0.0f32; 3];

        let mut i = cluster_begin;
        while i < cluster_end {
            let p0 = read_pos(positions, indices[i] as usize);
            let p1 = read_pos(positions, indices[i + 1] as usize);
            let p2 = read_pos(positions, indices[i + 2] as usize);

            let p10 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let p20 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];

            let normalx = p10[1] * p20[2] - p10[2] * p20[1];
            let normaly = p10[2] * p20[0] - p10[0] * p20[2];
            let normalz = p10[0] * p20[1] - p10[1] * p20[0];

            let area = sqrt_f32(normalx * normalx + normaly * normaly + normalz * normalz);

            cluster_centroid[0] += (p0[0] + p1[0] + p2[0]) * (area / 3.0);
            cluster_centroid[1] += (p0[1] + p1[1] + p2[1]) * (area / 3.0);
            cluster_centroid[2] += (p0[2] + p1[2] + p2[2]) * (area / 3.0);
            cluster_normal[0] += normalx;
            cluster_normal[1] += normaly;
            cluster_normal[2] += normalz;
            cluster_area += area;

            i += 3;
        }

        let inv_cluster_area = if cluster_area == 0.0 {
            0.0
        } else {
            1.0 / cluster_area
        };
        cluster_centroid[0] *= inv_cluster_area;
        cluster_centroid[1] *= inv_cluster_area;
        cluster_centroid[2] *= inv_cluster_area;

        let cluster_normal_length = sqrt_f32(
            cluster_normal[0] * cluster_normal[0]
                + cluster_normal[1] * cluster_normal[1]
                + cluster_normal[2] * cluster_normal[2],
        );
        let inv_cluster_normal_length = if cluster_normal_length == 0.0 {
            0.0
        } else {
            1.0 / cluster_normal_length
        };
        cluster_normal[0] *= inv_cluster_normal_length;
        cluster_normal[1] *= inv_cluster_normal_length;
        cluster_normal[2] *= inv_cluster_normal_length;

        let centroid_vector = [
            cluster_centroid[0] - mesh_centroid[0],
            cluster_centroid[1] - mesh_centroid[1],
            cluster_centroid[2] - mesh_centroid[2],
        ];

        sort_data[cluster] = centroid_vector[0] * cluster_normal[0]
            + centroid_vector[1] * cluster_normal[1]
            + centroid_vector[2] * cluster_normal[2];
    }
}

fn calculate_sort_order_radix(sort_order: &mut [u32], sort_data: &[f32], sort_keys: &mut [u16]) {
    let cluster_count = sort_data.len();

    let mut sort_data_max = 1e-3f32;
    for &d in sort_data {
        let dpa = abs_f32(d);
        if sort_data_max < dpa {
            sort_data_max = dpa;
        }
    }

    const SORT_BITS: u32 = 11;
    const BUCKETS: usize = 1 << SORT_BITS;

    for i in 0..cluster_count {
        let sort_key = 0.5 - 0.5 * (sort_data[i] / sort_data_max);
        sort_keys[i] = (quantize_unorm(sort_key, SORT_BITS) as u16) & ((BUCKETS as u16) - 1);
    }

    let mut histogram = [0u32; BUCKETS];
    for &key in &sort_keys[..cluster_count] {
        histogram[key as usize] += 1;
    }

    let mut histogram_sum = 0usize;
    for bucket in &mut histogram {
        let count = *bucket as usize;
        *bucket = histogram_sum as u32;
        histogram_sum += count;
    }

    for (i, &key) in sort_keys[..cluster_count].iter().enumerate() {
        let k = key as usize;
        sort_order[histogram[k] as usize] = i as u32;
        histogram[k] += 1;
    }
}

#[inline]
fn update_cache(
    a: u32,
    b: u32,
    c: u32,
    cache_size: u32,
    cache_timestamps: &mut [u32],
    timestamp: &mut u32,
) -> u32 {
    let mut cache_misses = 0u32;

    if timestamp.wrapping_sub(cache_timestamps[a as usize]) > cache_size {
        cache_timestamps[a as usize] = *timestamp;
        *timestamp += 1;
        cache_misses += 1;
    }
    if timestamp.wrapping_sub(cache_timestamps[b as usize]) > cache_size {
        cache_timestamps[b as usize] = *timestamp;
        *timestamp += 1;
        cache_misses += 1;
    }
    if timestamp.wrapping_sub(cache_timestamps[c as usize]) > cache_size {
        cache_timestamps[c as usize] = *timestamp;
        *timestamp += 1;
        cache_misses += 1;
    }

    cache_misses
}

fn generate_hard_boundaries(
    indices: &[u32],
    cache_size: u32,
    cache_timestamps: &mut [u32],
) -> Vec<u32> {
    cache_timestamps.fill(0);
    let mut timestamp = cache_size + 1;
    let face_count = indices.len() / 3;
    let mut result = Vec::new();

    for i in 0..face_count {
        let m = update_cache(
            indices[i * 3],
            indices[i * 3 + 1],
            indices[i * 3 + 2],
            cache_size,
            cache_timestamps,
            &mut timestamp,
        );

        if i == 0 || m == 3 {
            result.push(i as u32);
        }
    }

    result
}

fn generate_soft_boundaries(
    indices: &[u32],
    clusters: &[u32],
    cache_size: u32,
    threshold: f32,
    cache_timestamps: &mut [u32],
) -> Vec<u32> {
    cache_timestamps.fill(0);
    let mut timestamp = 0u32;
    let face_count = indices.len() / 3;
    let cluster_count = clusters.len();
    let mut result = Vec::with_capacity(cluster_count);

    for it in 0..cluster_count {
        let start = clusters[it] as usize;
        let end = if it + 1 < cluster_count {
            clusters[it + 1] as usize
        } else {
            face_count
        };

        timestamp += cache_size + 1;

        let mut cluster_misses = 0u32;
        for i in start..end {
            cluster_misses += update_cache(
                indices[i * 3],
                indices[i * 3 + 1],
                indices[i * 3 + 2],
                cache_size,
                cache_timestamps,
                &mut timestamp,
            );
        }

        let cluster_threshold = threshold * (cluster_misses as f32 / (end - start) as f32);

        result.push(start as u32);

        timestamp += cache_size + 1;
        let mut running_misses = 0u32;
        let mut running_faces = 0u32;

        for i in start..end {
            let m = update_cache(
                indices[i * 3],
                indices[i * 3 + 1],
                indices[i * 3 + 2],
                cache_size,
                cache_timestamps,
                &mut timestamp,
            );

            running_misses += m;
            running_faces += 1;

            if (running_misses as f32 / running_faces as f32) <= cluster_threshold {
                result.push((i + 1) as u32);
                timestamp += cache_size + 1;
                running_misses = 0;
                running_faces = 0;
            }
        }

        if result.last().copied() != Some(start as u32) {
            result.pop();
        }
    }

    result
}

fn optimize_overdraw_u32(
    destination: &mut [u32],
    indices: &[u32],
    positions: PositionView<'_>,
    threshold: f32,
) -> Result<(), Error> {
    let index_count = indices.len();
    let vertex_count = positions.vertex_count();
    if index_count == 0 {
        return Ok(());
    }
    if vertex_count == 0 {
        return Err(Error::InvalidInput(
            "vertex_count must be > 0 for non-empty mesh",
        ));
    }

    for &idx in indices {
        if (idx as usize) >= vertex_count {
            return Err(Error::InvalidInput("vertex index out of bounds"));
        }
    }

    let cache_size = 16u32;
    let mut cache_timestamps = vec![0u32; vertex_count];

    let hard_clusters = generate_hard_boundaries(indices, cache_size, &mut cache_timestamps);
    let clusters = generate_soft_boundaries(
        indices,
        &hard_clusters,
        cache_size,
        threshold,
        &mut cache_timestamps,
    );

    let cluster_count = clusters.len();
    let mut sort_data = vec![0.0f32; cluster_count];
    calculate_sort_data(&mut sort_data, indices, positions, &clusters);

    let mut sort_keys = vec![0u16; cluster_count];
    let mut sort_order = vec![0u32; cluster_count];
    calculate_sort_order_radix(&mut sort_order, &sort_data, &mut sort_keys);

    let mut offset = 0usize;
    for &cluster_u32 in &sort_order {
        let cluster = cluster_u32 as usize;
        let cluster_begin = clusters[cluster] as usize * 3;
        let cluster_end = if cluster + 1 < cluster_count {
            clusters[cluster + 1] as usize * 3
        } else {
            index_count
        };
        let len = cluster_end - cluster_begin;
        destination[offset..offset + len].copy_from_slice(&indices[cluster_begin..cluster_end]);
        offset += len;
    }

    Ok(())
}

/// Reorders vertex-cache-optimized `indices` into `destination` to reduce pixel overdraw.
pub fn optimize_overdraw<T: Index>(
    destination: &mut [T],
    indices: &[T],
    positions: PositionView<'_>,
    threshold: f32,
) -> Result<(), Error> {
    if !indices.len().is_multiple_of(3) {
        return Err(Error::InvalidInput("index count must be a multiple of 3"));
    }
    if destination.len() < indices.len() {
        return Err(Error::BufferTooSmall);
    }

    let mut scratch_src = BumpScratch::new();
    let mut scratch_dst = BumpScratch::new();
    let src = IndexSlice::new(indices, &mut scratch_src)?;
    let mut dst = IndexMutGuard::new(&mut destination[..indices.len()], false, &mut scratch_dst)?;
    optimize_overdraw_u32(dst.as_mut_slice(), src.as_slice(), positions, threshold)?;
    dst.finish();
    Ok(())
}

/// In-place version of [`optimize_overdraw`].
pub fn optimize_overdraw_in_place<T: Index>(
    indices: &mut [T],
    positions: PositionView<'_>,
    threshold: f32,
) -> Result<(), Error> {
    if !indices.len().is_multiple_of(3) {
        return Err(Error::InvalidInput("index count must be a multiple of 3"));
    }

    let copy: Vec<u32> = indices.iter().map(|&src| src.to_u32()).collect();
    let mut scratch_dst = BumpScratch::new();
    let mut dst = IndexMutGuard::new(indices, false, &mut scratch_dst)?;
    optimize_overdraw_u32(dst.as_mut_slice(), &copy, positions, threshold)?;
    dst.finish();
    Ok(())
}
