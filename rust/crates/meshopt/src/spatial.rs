//! Spatial sorting and point clustering (Morton / radix).

use alloc::vec;

use crate::index::{Index, IndexSlice};
use crate::scratch::VecScratch;
use crate::stream::PositionView;
use crate::Error;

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

/// Inserts two 0 bits after each of the 20 low bits of `x`.
#[inline]
fn part1_by_2(mut x: u64) -> u64 {
    x &= 0x000f_ffff;
    x = (x ^ (x << 32)) & 0x000f_0000_0000_ffff;
    x = (x ^ (x << 16)) & 0x000f_0000_ff00_00ff;
    x = (x ^ (x << 8)) & 0x000f_00f0_0f00_f00f;
    x = (x ^ (x << 4)) & 0x00c3_0c30_c30c_30c3;
    x = (x ^ (x << 2)) & 0x0249_2492_4924_9249;
    x
}

fn compute_order(result: &mut [u64], positions: PositionView<'_>, morton: bool) {
    let vertex_count = positions.vertex_count();
    let mut minv = [f32::MAX; 3];
    let mut maxv = [-f32::MAX; 3];

    for i in 0..vertex_count {
        let v = read_pos(positions, i);
        for j in 0..3 {
            if minv[j] > v[j] {
                minv[j] = v[j];
            }
            if maxv[j] < v[j] {
                maxv[j] = v[j];
            }
        }
    }

    let mut extent = 0.0f32;
    for j in 0..3 {
        let span = maxv[j] - minv[j];
        if span > extent {
            extent = span;
        }
    }

    let scale = if extent == 0.0 { 0.0 } else { 65535.0 / extent };

    for (i, slot) in result[..vertex_count].iter_mut().enumerate() {
        let v = read_pos(positions, i);
        let x = ((v[0] - minv[0]) * scale + 0.5) as i32 as u64;
        let y = ((v[1] - minv[1]) * scale + 0.5) as i32 as u64;
        let z = ((v[2] - minv[2]) * scale + 0.5) as i32 as u64;

        *slot = if morton {
            part1_by_2(x) | (part1_by_2(y) << 1) | (part1_by_2(z) << 2)
        } else {
            x | (y << 20) | (z << 40)
        };
    }
}

fn radix_sort_10(destination: &mut [u32], source: &[u32], keys: &[u16]) {
    let mut hist = [0u32; 1024];

    for &k in keys {
        hist[k as usize] += 1;
    }

    let mut sum = 0u32;
    for slot in &mut hist {
        let h = *slot;
        *slot = sum;
        sum += h;
    }
    debug_assert_eq!(sum as usize, source.len());

    for &src in source {
        let id = keys[src as usize] as usize;
        destination[hist[id] as usize] = src;
        hist[id] += 1;
    }
}

fn compute_histogram_8x2(data: &[u16]) -> [[u32; 2]; 256] {
    let mut hist = [[0u32; 2]; 256];

    for &id in data {
        hist[(id as usize) & 255][0] += 1;
        hist[((id as usize) >> 8) & 255][1] += 1;
    }

    let (mut sum0, mut sum1) = (0u32, 0u32);
    for entry in &mut hist {
        let (h0, h1) = (entry[0], entry[1]);
        entry[0] = sum0;
        entry[1] = sum1;
        sum0 += h0;
        sum1 += h1;
    }
    debug_assert_eq!(sum0 as usize, data.len());
    debug_assert_eq!(sum1 as usize, data.len());

    hist
}

fn radix_pass_8(
    destination: &mut [u32],
    source: &[u32],
    keys: &[u16],
    hist: &mut [[u32; 2]; 256],
    pass: usize,
) {
    let bitoff = pass * 8;
    for &src in source {
        let id = ((keys[src as usize] >> bitoff) & 255) as usize;
        destination[hist[id][pass] as usize] = src;
        hist[id][pass] += 1;
    }
}

fn partition_points(target: &mut [u32], order: &[u32], sides: &[u8], split: usize) {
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

#[allow(clippy::too_many_arguments)]
fn split_points(
    destination: &mut [u32],
    orderx: &mut [u32],
    ordery: &mut [u32],
    orderz: &mut [u32],
    keys: &[u64],
    temp: &mut [u32],
    sides: &mut [u8],
    cluster_size: usize,
) {
    let count = orderx.len();
    if count <= cluster_size {
        destination[..count].copy_from_slice(orderx);
        return;
    }

    let mut axes = [orderx, ordery, orderz];
    let mut bestk: i32 = -1;
    let mut bestdim = 0u32;

    const MASK: u64 = (1 << 20) - 1;
    for (k, axis_order) in axes.iter().enumerate() {
        let hi = ((keys[axis_order[count - 1] as usize] >> (k * 20)) & MASK) as u32;
        let lo = ((keys[axis_order[0] as usize] >> (k * 20)) & MASK) as u32;
        let dim = hi - lo;
        if dim >= bestdim {
            bestk = k as i32;
            bestdim = dim;
        }
    }

    debug_assert!(bestk >= 0);
    let bk = bestk as usize;

    let split = (count / 2).div_ceil(cluster_size) * cluster_size;
    debug_assert!(split > 0 && split < count);

    for &idx in &axes[bk][..split] {
        sides[idx as usize] = 0;
    }
    for &idx in &axes[bk][split..count] {
        sides[idx as usize] = 1;
    }

    for (k, axis_order) in axes.iter_mut().enumerate() {
        if k == bk {
            continue;
        }
        temp[..count].copy_from_slice(axis_order);
        partition_points(axis_order, &temp[..count], sides, split);
    }

    let [ox, oy, oz] = axes;
    let (ox_l, ox_r) = ox.split_at_mut(split);
    let (oy_l, oy_r) = oy.split_at_mut(split);
    let (oz_l, oz_r) = oz.split_at_mut(split);
    let (dest_l, dest_r) = destination.split_at_mut(split);

    split_points(dest_l, ox_l, oy_l, oz_l, keys, temp, sides, cluster_size);
    split_points(dest_r, ox_r, oy_r, oz_r, keys, temp, sides, cluster_size);
}

/// Generates a remap table reordering points for spatial locality.
pub fn spatial_sort_remap(
    destination: &mut [u32],
    positions: PositionView<'_>,
) -> Result<(), Error> {
    let vertex_count = positions.vertex_count();
    if destination.len() < vertex_count {
        return Err(Error::BufferTooSmall);
    }
    if vertex_count == 0 {
        return Ok(());
    }

    let mut keys = vec![0u64; vertex_count];
    compute_order(&mut keys, positions, true);

    let mut order_scratch = vec![0u32; vertex_count];
    let mut keyk = vec![0u16; vertex_count];

    for (i, slot) in destination[..vertex_count].iter_mut().enumerate() {
        *slot = i as u32;
    }

    // 5-pass 10-bit radix sort ending with the sorted permutation in `order_scratch`.
    for k in 0..5 {
        for i in 0..vertex_count {
            keyk[i] = ((keys[i] >> (k * 10)) & 1023) as u16;
        }
        if k % 2 == 0 {
            radix_sort_10(&mut order_scratch, &destination[..vertex_count], &keyk);
        } else {
            radix_sort_10(&mut destination[..vertex_count], &order_scratch, &keyk);
        }
    }

    for (i, &orig) in order_scratch.iter().enumerate() {
        destination[orig as usize] = i as u32;
    }

    Ok(())
}

/// Reorders triangles for spatial locality into `destination`.
pub fn spatial_sort_triangles<T: Index>(
    destination: &mut [T],
    indices: &[T],
    positions: PositionView<'_>,
) -> Result<(), Error> {
    if !indices.len().is_multiple_of(3) {
        return Err(Error::InvalidInput("index count must be a multiple of 3"));
    }
    if destination.len() < indices.len() {
        return Err(Error::BufferTooSmall);
    }
    if indices.is_empty() {
        return Ok(());
    }

    let face_count = indices.len() / 3;
    let vertex_count = positions.vertex_count();

    let mut idx_scratch = VecScratch::new();
    let index_slice = IndexSlice::new(indices, &mut idx_scratch)?;
    let indices_u32 = index_slice.as_slice();

    let mut centroids = vec![[0.0f32; 3]; face_count];

    for i in 0..face_count {
        let a = indices_u32[i * 3] as usize;
        let b = indices_u32[i * 3 + 1] as usize;
        let c = indices_u32[i * 3 + 2] as usize;
        if a >= vertex_count || b >= vertex_count || c >= vertex_count {
            return Err(Error::InvalidInput("triangle index exceeds vertex_count"));
        }

        let va = read_pos(positions, a);
        let vb = read_pos(positions, b);
        let vc = read_pos(positions, c);

        centroids[i] = [
            (va[0] + vb[0] + vc[0]) / 3.0,
            (va[1] + vb[1] + vc[1]) / 3.0,
            (va[2] + vb[2] + vc[2]) / 3.0,
        ];
    }

    let mut remap = vec![0u32; face_count];
    spatial_sort_remap(&mut remap, PositionView::from_slice(&centroids))?;

    for i in 0..face_count {
        let r = remap[i] as usize;
        destination[r * 3] = indices[i * 3];
        destination[r * 3 + 1] = indices[i * 3 + 1];
        destination[r * 3 + 2] = indices[i * 3 + 2];
    }

    Ok(())
}

/// In-place version of [`spatial_sort_triangles`].
pub fn spatial_sort_triangles_in_place<T: Index>(
    indices: &mut [T],
    positions: PositionView<'_>,
) -> Result<(), Error> {
    if !indices.len().is_multiple_of(3) {
        return Err(Error::InvalidInput("index count must be a multiple of 3"));
    }
    if indices.is_empty() {
        return Ok(());
    }

    let copy = indices.to_vec();
    spatial_sort_triangles(indices, &copy, positions)
}

/// Reorders points into chunks of `cluster_size` optimized for spatial locality.
pub fn spatial_cluster_points(
    destination: &mut [u32],
    positions: PositionView<'_>,
    cluster_size: usize,
) -> Result<(), Error> {
    if cluster_size == 0 {
        return Err(Error::InvalidInput("cluster_size must be > 0"));
    }
    let vertex_count = positions.vertex_count();
    if destination.len() < vertex_count {
        return Err(Error::BufferTooSmall);
    }
    if vertex_count == 0 {
        return Ok(());
    }

    let mut keys = vec![0u64; vertex_count];
    compute_order(&mut keys, positions, false);

    let mut order = vec![0u32; vertex_count * 3];
    let mut temp = vec![0u32; vertex_count];
    let mut keyk = vec![0u16; vertex_count];

    for k in 0..3 {
        for i in 0..vertex_count {
            keyk[i] = (keys[i] >> (k * 20)) as u16;
        }

        let mut hist = compute_histogram_8x2(&keyk);
        let axis_order = &mut order[k * vertex_count..(k + 1) * vertex_count];
        for (i, slot) in axis_order.iter_mut().enumerate() {
            *slot = i as u32;
        }

        radix_pass_8(&mut temp, axis_order, &keyk, &mut hist, 0);
        radix_pass_8(axis_order, &temp, &keyk, &mut hist, 1);
    }

    drop(keyk);
    let mut sides = vec![0u8; vertex_count];

    let (order_x, order_yz) = order.split_at_mut(vertex_count);
    let (order_y, order_z) = order_yz.split_at_mut(vertex_count);

    split_points(
        &mut destination[..vertex_count],
        order_x,
        order_y,
        order_z,
        &keys,
        &mut temp,
        &mut sides,
        cluster_size,
    );

    Ok(())
}
