//! Continuous LOD DAG builder and per-level BVH forest (`demo/clusterlod.h`).

use crate::stream::{AttributeView, PositionView};
use crate::Error;

/// Configuration for [`build`], mirroring `clodConfig`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    pub max_vertices: usize,
    pub min_triangles: usize,
    pub max_triangles: usize,

    pub partition_spatial: bool,
    pub partition_sort: bool,
    pub partition_size: usize,

    pub cluster_spatial: bool,
    pub cluster_fill_weight: f32,
    pub cluster_split_factor: f32,

    pub simplify_ratio: f32,
    pub simplify_threshold: f32,
    pub simplify_error_merge_previous: f32,
    pub simplify_error_merge_additive: f32,
    pub simplify_error_factor_sloppy: f32,
    pub simplify_error_edge_limit: f32,
    pub simplify_error_clamped: bool,
    pub simplify_permissive: bool,
    pub simplify_fallback_permissive: bool,
    pub simplify_fallback_sloppy: bool,
    pub simplify_regularize: bool,
    pub simplify_preserve_folds: bool,
    pub simplify_dilate_borders: bool,

    pub optimize_bounds: bool,
    pub optimize_clusters: bool,
    pub optimize_clusters_level: i32,
}

impl Config {
    /// Default configuration optimized for rasterization (`clodDefaultConfig`).
    pub fn default_raster(_max_triangles: usize) -> Self {
        todo!("Config::default_raster")
    }

    /// Default configuration optimized for raytracing (`clodDefaultConfigRT`).
    pub fn default_rt(_max_triangles: usize) -> Self {
        todo!("Config::default_rt")
    }
}

/// Input mesh descriptor mirroring `clodMesh`.
pub struct Mesh<'a> {
    pub indices: &'a [u32],
    pub positions: PositionView<'a>,
    pub attributes: Option<AttributeView<'a>>,
    pub vertex_lock: Option<&'a [u8]>,
    pub attribute_weights: &'a [f32],
    pub attribute_protect_mask: u32,
}

/// Cluster/group bounding sphere and error metric mirroring `clodBounds`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Bounds {
    pub center: [f32; 3],
    pub radius: f32,
    pub error: f32,
}

/// Generated cluster mirroring `clodCluster`.
#[derive(Debug, Clone, Copy)]
pub struct Cluster<'a> {
    pub refined: i32,
    pub bounds: Bounds,
    pub indices: &'a [u32],
    pub vertex_count: usize,
}

/// Generated DAG group mirroring `clodGroup`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Group {
    pub depth: i32,
    pub simplified: Bounds,
}

/// BVH node mirroring `clodNode`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Node {
    pub bounds: Bounds,
    pub group: i32,
    pub child_offset: u32,
    pub child_count: u32,
}

/// Builds a continuous LOD DAG, invoking `output` for each generated group.
pub fn build<F>(
    _config: Config,
    _mesh: Mesh<'_>,
    _output: F,
) -> Result<(), Error>
where
    F: FnMut(Group, &[Cluster<'_>]) -> i32,
{
    todo!("clusterlod::build")
}

/// Extracts meshlet-local vertex and triangle indices from cluster indices.
pub fn local_indices(
    _vertices: &mut [u32],
    _triangles: &mut [u8],
    _indices: &[u32],
) -> Result<usize, Error> {
    todo!("clusterlod::local_indices")
}

/// Upper bound on the number of nodes [`build_hierarchy`] can produce.
pub fn build_hierarchy_bound(
    _group_count: usize,
    _node_width: usize,
    _level_count: usize,
) -> usize {
    todo!("clusterlod::build_hierarchy_bound")
}

/// Builds a per-level spatial BVH forest over groups produced by [`build`].
pub fn build_hierarchy(
    _nodes: &mut [Node],
    _groups: &[Group],
    _node_width: usize,
    _level_count: usize,
) -> Result<usize, Error> {
    todo!("clusterlod::build_hierarchy")
}
