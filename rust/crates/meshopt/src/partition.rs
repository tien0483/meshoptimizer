//! Cluster partitioner (Kurita agglomerative + Welford spatial cleanup).

use alloc::vec;
use alloc::vec::Vec;

use crate::index::{Index, IndexSlice};
use crate::scratch::VecScratch;
use crate::stream::PositionView;
use crate::Error;

const K_MERGE_DEPTH_CUTOFF: i32 = 40;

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
        let xd = x as f64;
        let mut yd = f64::from_bits(0x1ff7_a3be_a91d_0000 + (xd.to_bits() >> 1));
        for _ in 0..5 {
            yd = 0.5 * (yd + xd / yd);
        }
        yd as f32
    }
}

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

struct ClusterAdjacency {
    offsets: Vec<u32>,
    clusters: Vec<u32>,
    shared: Vec<u32>,
}

fn filter_cluster_indices(
    data: &mut [u32],
    offsets: &mut [u32],
    cluster_indices: &[u32],
    cluster_index_counts: &[u32],
    used: &mut [u8],
) {
    let cluster_count = cluster_index_counts.len();
    let mut cluster_start = 0usize;
    let mut cluster_write = 0usize;

    for (i, &count) in cluster_index_counts.iter().enumerate() {
        offsets[i] = cluster_write as u32;
        let count_usize = count as usize;

        for j in 0..count_usize {
            let v = cluster_indices[cluster_start + j] as usize;
            data[cluster_write] = v as u32;
            if used[v] == 0 {
                cluster_write += 1;
            }
            used[v] = 1;
        }

        for j in (offsets[i] as usize)..cluster_write {
            used[data[j] as usize] = 0;
        }

        cluster_start += count_usize;
    }

    debug_assert_eq!(cluster_start, cluster_indices.len());
    offsets[cluster_count] = cluster_write as u32;
}

fn compute_cluster_bounds_centroid(
    indices: &[u32],
    positions: PositionView<'_>,
) -> ([f32; 3], f32) {
    let mut center = [0.0f32; 3];
    for &idx in indices {
        let p = read_pos(positions, idx as usize);
        center[0] += p[0];
        center[1] += p[1];
        center[2] += p[2];
    }

    if !indices.is_empty() {
        let inv = 1.0 / (indices.len() as f32);
        center[0] *= inv;
        center[1] *= inv;
        center[2] *= inv;
    }

    let mut radiussq = 0.0f32;
    for &idx in indices {
        let p = read_pos(positions, idx as usize);
        let d2 = (p[0] - center[0]) * (p[0] - center[0])
            + (p[1] - center[1]) * (p[1] - center[1])
            + (p[2] - center[2]) * (p[2] - center[2]);
        if d2 > radiussq {
            radiussq = d2;
        }
    }

    (center, sqrt_f32(radiussq))
}

fn build_cluster_adjacency(
    cluster_indices: &[u32],
    cluster_offsets: &[u32],
    cluster_count: usize,
    vertex_count: usize,
) -> ClusterAdjacency {
    let mut ref_offsets = vec![0u32; vertex_count + 1];
    for i in 0..cluster_count {
        for j in (cluster_offsets[i] as usize)..(cluster_offsets[i + 1] as usize) {
            ref_offsets[cluster_indices[j] as usize] += 1;
        }
    }

    let mut total_adjacency = 0usize;
    for i in 0..cluster_count {
        let mut count = 0usize;
        for j in (cluster_offsets[i] as usize)..(cluster_offsets[i + 1] as usize) {
            count += (ref_offsets[cluster_indices[j] as usize] - 1) as usize;
        }
        total_adjacency += count.min(cluster_count.saturating_sub(1));
    }

    let mut offsets = vec![0u32; cluster_count + 1];
    let mut clusters = vec![0u32; total_adjacency];
    let mut shared = vec![0u32; total_adjacency];

    let mut total_refs = 0usize;
    for slot in &mut ref_offsets[..vertex_count] {
        let count = *slot as usize;
        *slot = total_refs as u32;
        total_refs += count;
    }

    let mut ref_data = vec![0u32; total_refs];
    for i in 0..cluster_count {
        let start = cluster_offsets[i] as usize;
        let end = cluster_offsets[i + 1] as usize;
        for &v in &cluster_indices[start..end] {
            let vi = v as usize;
            ref_data[ref_offsets[vi] as usize] = i as u32;
            ref_offsets[vi] += 1;
        }
    }

    ref_offsets.copy_within(0..vertex_count, 1);
    ref_offsets[0] = 0;

    let mut slots = vec![u32::MAX; cluster_count];

    offsets[0] = 0;
    for i in 0..cluster_count {
        let base = offsets[i] as usize;
        let mut count = 0usize;

        let cstart = cluster_offsets[i] as usize;
        let cend = cluster_offsets[i + 1] as usize;
        for &v in &cluster_indices[cstart..cend] {
            let vi = v as usize;
            let rstart = ref_offsets[vi] as usize;
            let rend = ref_offsets[vi + 1] as usize;

            for &c in &ref_data[rstart..rend] {
                if c == i as u32 {
                    continue;
                }
                let slot = slots[c as usize] as usize;
                if slot < count && clusters[base + slot] == c {
                    shared[base + slot] += 1;
                } else {
                    slots[c as usize] = count as u32;
                    clusters[base + count] = c;
                    shared[base + count] = 1;
                    count += 1;
                }
            }
        }

        offsets[i + 1] = offsets[i] + (count as u32);
    }

    debug_assert!((offsets[cluster_count] as usize) <= total_adjacency);

    ClusterAdjacency {
        offsets,
        clusters,
        shared,
    }
}

#[derive(Clone, Copy, Default)]
struct ClusterGroup {
    group: i32,
    next: i32,
    size: u32,
    vertices: u32,
    center: [f32; 3],
    radius: f32,
}

#[derive(Clone, Copy, Default)]
struct GroupOrder {
    id: u32,
    order: i32,
}

fn heap_push(heap: &mut [GroupOrder], size: &mut usize, item: GroupOrder) {
    heap[*size] = item;
    *size += 1;

    let mut i = *size - 1;
    while i > 0 && heap[i].order < heap[(i - 1) / 2].order {
        let p = (i - 1) / 2;
        heap.swap(i, p);
        i = p;
    }
}

fn heap_pop(heap: &mut [GroupOrder], size: &mut usize) -> GroupOrder {
    debug_assert!(*size > 0);
    let top = heap[0];
    *size -= 1;
    heap[0] = heap[*size];

    let mut i = 0usize;
    while i * 2 + 1 < *size {
        let mut j = i * 2 + 1;
        if j + 1 < *size && heap[j + 1].order < heap[j].order {
            j += 1;
        }
        if heap[j].order >= heap[i].order {
            break;
        }
        heap.swap(i, j);
        i = j;
    }

    top
}

fn merge_bounds(target: &mut ClusterGroup, source: &ClusterGroup) {
    let r1 = target.radius;
    let r2 = source.radius;
    let dx = source.center[0] - target.center[0];
    let dy = source.center[1] - target.center[1];
    let dz = source.center[2] - target.center[2];
    let d = sqrt_f32(dx * dx + dy * dy + dz * dz);

    if d + r1 < r2 {
        target.center = source.center;
        target.radius = source.radius;
        return;
    }

    if d + r2 > r1 {
        let k = if d > 0.0 {
            (d + r2 - r1) / (2.0 * d)
        } else {
            0.0
        };
        target.center[0] += dx * k;
        target.center[1] += dy * k;
        target.center[2] += dz * k;
        target.radius = (d + r2 + r1) / 2.0;
    }
}

fn bounds_score(target: &ClusterGroup, source: &ClusterGroup) -> f32 {
    let r1 = target.radius;
    let r2 = source.radius;
    let dx = source.center[0] - target.center[0];
    let dy = source.center[1] - target.center[1];
    let dz = source.center[2] - target.center[2];
    let d = sqrt_f32(dx * dx + dy * dy + dz * dz);

    let mr = if d + r1 < r2 {
        r2
    } else if d + r2 < r1 {
        r1
    } else {
        (d + r2 + r1) / 2.0
    };

    if mr > 0.0 {
        r1 / mr
    } else {
        0.0
    }
}

fn pick_group_to_merge(
    groups: &[ClusterGroup],
    id: usize,
    adjacency: &ClusterAdjacency,
    max_partition_size: usize,
    use_bounds: bool,
    shared_acc: &mut [u32],
) -> (i32, u32) {
    debug_assert!(groups[id].size > 0);
    let group_rsqrt = 1.0 / sqrt_f32((groups[id].vertices as i32) as f32);

    let mut best_group: i32 = -1;
    let mut best_score = 0.0f32;
    let mut best_shared = 0u32;

    let mut ci = id as i32;
    while ci >= 0 {
        let c_idx = ci as usize;
        let start = adjacency.offsets[c_idx] as usize;
        let end = adjacency.offsets[c_idx + 1] as usize;
        for adj in start..end {
            let other = groups[adjacency.clusters[adj] as usize].group;
            if other >= 0 {
                shared_acc[other as usize] += adjacency.shared[adj];
            }
        }
        ci = groups[c_idx].next;
    }

    let mut ci = id as i32;
    while ci >= 0 {
        let c_idx = ci as usize;
        let start = adjacency.offsets[c_idx] as usize;
        let end = adjacency.offsets[c_idx + 1] as usize;
        for adj in start..end {
            let other = groups[adjacency.clusters[adj] as usize].group;
            if other < 0 {
                continue;
            }
            let other_usize = other as usize;
            if shared_acc[other_usize] == 0 {
                continue;
            }

            let shared = shared_acc[other_usize];
            shared_acc[other_usize] = 0;

            debug_assert!(groups[other_usize].size > 0);
            if (groups[id].size as usize) + (groups[other_usize].size as usize) > max_partition_size
            {
                continue;
            }

            let other_rsqrt = 1.0 / sqrt_f32((groups[other_usize].vertices as i32) as f32);
            let mut score = ((shared as i32) as f32) * (group_rsqrt + other_rsqrt);

            if use_bounds {
                score *= 1.0 + 0.4 * bounds_score(&groups[id], &groups[other_usize]);
            }

            if score > best_score {
                best_group = other;
                best_score = score;
                best_shared = shared;
            }
        }
        ci = groups[c_idx].next;
    }

    (best_group, best_shared)
}

fn merge_leaf(
    groups: &mut [ClusterGroup],
    order: &[u32],
    target_partition_size: usize,
    max_partition_size: usize,
) {
    for &id_u32 in order {
        let id = id_u32 as usize;
        if groups[id].size == 0 || (groups[id].size as usize) >= target_partition_size {
            continue;
        }

        let mut best_score = -1.0f32;
        let mut best_group: i32 = -1;

        for &other_u32 in order {
            let other = other_u32 as usize;
            if id == other || groups[other].size == 0 {
                continue;
            }
            if (groups[id].size as usize) + (groups[other].size as usize) > max_partition_size {
                continue;
            }

            let score = bounds_score(&groups[id], &groups[other]);
            if score > best_score {
                best_score = score;
                best_group = other as i32;
            }
        }

        if best_group != -1 {
            let best_idx = best_group as usize;
            let mut tail = best_idx;
            while groups[tail].next >= 0 {
                tail = groups[tail].next as usize;
            }
            groups[tail].next = id as i32;

            groups[best_idx].size += groups[id].size;
            groups[id].size = 0;

            let id_copy = groups[id];
            merge_bounds(&mut groups[best_idx], &id_copy);
            groups[id].radius = 0.0;
        }
    }
}

fn merge_partition(order: &mut [u32], groups: &[ClusterGroup], axis: usize, pivot: f32) -> usize {
    let mut m = 0usize;
    for i in 0..order.len() {
        let v = groups[order[i] as usize].center[axis];
        order.swap(m, i);
        if v < pivot {
            m += 1;
        }
    }
    m
}

fn merge_spatial(
    groups: &mut [ClusterGroup],
    order: &mut [u32],
    target_partition_size: usize,
    max_partition_size: usize,
    leaf_size: usize,
    depth: i32,
) {
    let count = order.len();
    let total: usize = order
        .iter()
        .map(|&idx| groups[idx as usize].size as usize)
        .sum();

    if total <= max_partition_size || count <= leaf_size {
        merge_leaf(groups, order, target_partition_size, max_partition_size);
        return;
    }

    let mut mean = [0.0f32; 3];
    let mut vars = [0.0f32; 3];
    let mut runc = 1.0f32;

    for &idx in order.iter() {
        let runs = 1.0 / runc;
        let point = groups[idx as usize].center;
        for k in 0..3 {
            let delta = point[k] - mean[k];
            mean[k] += delta * runs;
            vars[k] += delta * (point[k] - mean[k]);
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
    let mut middle = merge_partition(order, groups, axis, split);

    if middle <= leaf_size / 2 || count - middle <= leaf_size / 2 || depth >= K_MERGE_DEPTH_CUTOFF {
        middle = count / 2;
    }

    let (left, right) = order.split_at_mut(middle);
    merge_spatial(
        groups,
        left,
        target_partition_size,
        max_partition_size,
        leaf_size,
        depth + 1,
    );
    merge_spatial(
        groups,
        right,
        target_partition_size,
        max_partition_size,
        leaf_size,
        depth + 1,
    );
}

/// Partitions clusters into groups of similar size around `target_partition_size`.
/// Returns the total number of partitions.
pub fn partition_clusters<T: Index>(
    destination: &mut [u32],
    cluster_indices: &[T],
    cluster_index_counts: &[u32],
    positions: Option<PositionView<'_>>,
    vertex_count: usize,
    target_partition_size: usize,
) -> Result<usize, Error> {
    if target_partition_size == 0 {
        return Err(Error::InvalidInput("target_partition_size must be > 0"));
    }

    let cluster_count = cluster_index_counts.len();
    if destination.len() < cluster_count {
        return Err(Error::BufferTooSmall);
    }

    let mut total_count = 0usize;
    for &c in cluster_index_counts {
        if c == 0 {
            return Err(Error::InvalidInput("cluster index count must be > 0"));
        }
        total_count = total_count
            .checked_add(c as usize)
            .ok_or(Error::AllocationOverflow)?;
    }
    if total_count != cluster_indices.len() {
        return Err(Error::InvalidInput(
            "sum of cluster_index_counts must equal cluster_indices.len()",
        ));
    }

    if let Some(pos) = positions {
        if pos.vertex_count() < vertex_count {
            return Err(Error::InvalidInput(
                "position buffer shorter than vertex_count",
            ));
        }
    }

    if cluster_count == 0 {
        return Ok(0);
    }

    let mut idx_scratch = VecScratch::new();
    let index_slice = IndexSlice::new(cluster_indices, &mut idx_scratch)?;
    let cluster_indices_u32 = index_slice.as_slice();

    for &v in cluster_indices_u32 {
        if (v as usize) >= vertex_count {
            return Err(Error::InvalidInput("cluster index exceeds vertex_count"));
        }
    }

    let max_partition_size = target_partition_size.saturating_add(target_partition_size / 3);

    let mut used = vec![0u8; vertex_count];
    let mut cluster_newindices = vec![0u32; cluster_indices_u32.len()];
    let mut cluster_offsets = vec![0u32; cluster_count + 1];

    filter_cluster_indices(
        &mut cluster_newindices,
        &mut cluster_offsets,
        cluster_indices_u32,
        cluster_index_counts,
        &mut used,
    );

    let adjacency = build_cluster_adjacency(
        &cluster_newindices,
        &cluster_offsets,
        cluster_count,
        vertex_count,
    );

    let mut groups = vec![ClusterGroup::default(); cluster_count];
    let mut order = vec![GroupOrder::default(); cluster_count];
    let mut pending = 0usize;
    let mut shared_acc = vec![0u32; cluster_count];

    for i in 0..cluster_count {
        let start = cluster_offsets[i] as usize;
        let end = cluster_offsets[i + 1] as usize;
        let verts = (end - start) as u32;
        debug_assert!(verts > 0);

        let (center, radius) = match positions {
            Some(pos) => compute_cluster_bounds_centroid(&cluster_newindices[start..end], pos),
            None => ([0.0; 3], 0.0),
        };

        groups[i] = ClusterGroup {
            group: i as i32,
            next: -1,
            size: 1,
            vertices: verts,
            center,
            radius,
        };

        let item = GroupOrder {
            id: i as u32,
            order: verts as i32,
        };
        heap_push(&mut order, &mut pending, item);
    }

    while pending > 0 {
        let mut top = heap_pop(&mut order, &mut pending);
        let top_id = top.id as usize;

        if groups[top_id].size == 0 {
            continue;
        }

        let mut i = top_id as i32;
        while i >= 0 {
            debug_assert_eq!(groups[i as usize].group, top_id as i32);
            groups[i as usize].group = -1;
            i = groups[i as usize].next;
        }

        if (groups[top_id].size as usize) >= target_partition_size {
            continue;
        }

        let (best_group, best_shared) = pick_group_to_merge(
            &groups,
            top_id,
            &adjacency,
            max_partition_size,
            positions.is_some(),
            &mut shared_acc,
        );

        if best_group == -1 {
            continue;
        }

        let best_idx = best_group as usize;
        let mut tail = top_id;
        while groups[tail].next >= 0 {
            tail = groups[tail].next as usize;
        }
        groups[tail].next = best_group;

        groups[top_id].size += groups[best_idx].size;
        groups[top_id].vertices += groups[best_idx].vertices;
        groups[top_id].vertices = if groups[top_id].vertices > best_shared {
            groups[top_id].vertices - best_shared
        } else {
            1
        };

        groups[best_idx].size = 0;
        groups[best_idx].vertices = 0;

        if positions.is_some() {
            let best_copy = groups[best_idx];
            merge_bounds(&mut groups[top_id], &best_copy);
            groups[best_idx].radius = 0.0;
        }

        let mut i = top_id as i32;
        while i >= 0 {
            groups[i as usize].group = top_id as i32;
            i = groups[i as usize].next;
        }

        top.order = groups[top_id].vertices as i32;
        heap_push(&mut order, &mut pending, top);
    }

    if positions.is_some() {
        let mut merge_order = Vec::with_capacity(cluster_count);
        for (i, g) in groups.iter().enumerate() {
            if g.size > 0 {
                merge_order.push(i as u32);
            }
        }
        merge_spatial(
            &mut groups,
            &mut merge_order,
            target_partition_size,
            max_partition_size,
            8,
            0,
        );
    }

    let mut next_group = 0usize;
    for i in 0..cluster_count {
        if groups[i].size == 0 {
            continue;
        }
        let mut j = i as i32;
        while j >= 0 {
            destination[j as usize] = next_group as u32;
            j = groups[j as usize].next;
        }
        next_group += 1;
    }

    debug_assert!(next_group <= cluster_count);
    Ok(next_group)
}
