//! Meshlet builder, meshlet optimizer, bounds computation, and local index extraction.

#[cfg(feature = "alloc")]
use crate::index::Index;
#[cfg(feature = "alloc")]
use crate::stream::PositionView;
use crate::Error;

/// Meshlet descriptor mirroring `meshopt_Meshlet`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Meshlet {
    pub vertex_offset: u32,
    pub triangle_offset: u32,
    pub vertex_count: u32,
    pub triangle_count: u32,
}

/// Cluster/sphere/cone bounding volumes mirroring `meshopt_Bounds`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Bounds {
    pub center: [f32; 3],
    pub radius: f32,
    pub cone_apex: [f32; 3],
    pub cone_axis: [f32; 3],
    pub cone_cutoff: f32,
    pub cone_axis_s8: [i8; 3],
    pub cone_cutoff_s8: i8,
}

/// Splits a mesh into meshlets using spatial/cone-weighted clustering.
#[cfg(feature = "alloc")]
pub fn build_meshlets<T: Index>(
    _meshlets: &mut [Meshlet],
    _meshlet_vertices: &mut [u32],
    _meshlet_triangles: &mut [u8],
    _indices: &[T],
    _positions: PositionView<'_>,
    _max_vertices: usize,
    _max_triangles: usize,
    _cone_weight: f32,
) -> Result<usize, Error> {
    todo!("build_meshlets")
}

/// Splits a vertex-cache-optimized mesh into meshlets via linear scan.
#[cfg(feature = "alloc")]
pub fn build_meshlets_scan<T: Index>(
    _meshlets: &mut [Meshlet],
    _meshlet_vertices: &mut [u32],
    _meshlet_triangles: &mut [u8],
    _indices: &[T],
    _vertex_count: usize,
    _max_vertices: usize,
    _max_triangles: usize,
) -> Result<usize, Error> {
    todo!("build_meshlets_scan")
}

/// Splits a mesh into flexible-size meshlets between `min_triangles` and `max_triangles`.
#[cfg(feature = "alloc")]
pub fn build_meshlets_flex<T: Index>(
    _meshlets: &mut [Meshlet],
    _meshlet_vertices: &mut [u32],
    _meshlet_triangles: &mut [u8],
    _indices: &[T],
    _positions: PositionView<'_>,
    _max_vertices: usize,
    _min_triangles: usize,
    _max_triangles: usize,
    _cone_weight: f32,
    _split_factor: f32,
) -> Result<usize, Error> {
    todo!("build_meshlets_flex")
}

/// Splits a mesh into meshlets optimized for raytracing BVH quality.
#[cfg(feature = "alloc")]
pub fn build_meshlets_spatial<T: Index>(
    _meshlets: &mut [Meshlet],
    _meshlet_vertices: &mut [u32],
    _meshlet_triangles: &mut [u8],
    _indices: &[T],
    _positions: PositionView<'_>,
    _max_vertices: usize,
    _min_triangles: usize,
    _max_triangles: usize,
    _fill_weight: f32,
) -> Result<usize, Error> {
    todo!("build_meshlets_spatial")
}

/// Returns the worst-case number of meshlets for `index_count`.
/// Note: for `build_meshlets_flex` and `build_meshlets_spatial`, pass `min_triangles`.
pub fn build_meshlets_bound(
    _index_count: usize,
    _max_vertices: usize,
    _max_triangles: usize,
) -> usize {
    todo!("build_meshlets_bound")
}

/// Reorders meshlet vertices and triangles to maximize locality.
#[cfg(feature = "alloc")]
pub fn optimize_meshlet(
    _meshlet_vertices: &mut [u32],
    _meshlet_triangles: &mut [u8],
    _triangle_count: usize,
    _vertex_count: usize,
) -> Result<(), Error> {
    todo!("optimize_meshlet")
}

/// Reorders meshlet vertices and triangles with optimization level `0..=9`.
#[cfg(feature = "alloc")]
pub fn optimize_meshlet_level(
    _meshlet_vertices: &mut [u32],
    _vertex_count: usize,
    _meshlet_triangles: &mut [u8],
    _triangle_count: usize,
    _level: u8,
) -> Result<(), Error> {
    todo!("optimize_meshlet_level")
}

/// Computes sphere and normal-cone bounds for an indexed cluster.
#[cfg(feature = "alloc")]
pub fn compute_cluster_bounds<T: Index>(
    _indices: &[T],
    _positions: PositionView<'_>,
) -> Result<Bounds, Error> {
    todo!("compute_cluster_bounds")
}

/// Computes sphere and normal-cone bounds for a meshlet.
#[cfg(feature = "alloc")]
pub fn compute_meshlet_bounds(
    _meshlet_vertices: &[u32],
    _meshlet_triangles: &[u8],
    _triangle_count: usize,
    _positions: PositionView<'_>,
) -> Result<Bounds, Error> {
    todo!("compute_meshlet_bounds")
}

/// Computes bounding sphere around a set of points or spheres.
#[cfg(feature = "alloc")]
pub fn compute_sphere_bounds(
    _positions: PositionView<'_>,
    _radii: Option<(&[u8], usize)>,
) -> Result<Bounds, Error> {
    todo!("compute_sphere_bounds")
}

/// Extracts meshlet-local vertex and triangle indices from absolute cluster indices.
/// Works in pure `#![no_std]` without `alloc`.
pub fn extract_meshlet_indices(
    _vertices: &mut [u32],
    _triangles: &mut [u8],
    _indices: &[u32],
) -> Result<usize, Error> {
    todo!("extract_meshlet_indices")
}
