//! Cluster partitioner (Kurita agglomerative + Welford spatial cleanup).

use crate::index::Index;
use crate::stream::PositionView;
use crate::Error;

/// Partitions clusters into groups of similar size around `target_partition_size`.
/// Returns the total number of partitions.
pub fn partition_clusters<T: Index>(
    _destination: &mut [u32],
    _cluster_indices: &[T],
    _cluster_index_counts: &[u32],
    _positions: Option<PositionView<'_>>,
    _vertex_count: usize,
    _target_partition_size: usize,
) -> Result<usize, Error> {
    todo!("partition_clusters")
}
