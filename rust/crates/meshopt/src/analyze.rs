//! Vertex cache, vertex fetch, overdraw, and coverage analyzers.

use crate::index::Index;
use crate::stream::PositionView;
use crate::Error;

/// Statistics returned by [`analyze_vertex_cache`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VertexCacheStatistics {
    pub vertices_transformed: u32,
    pub warps_executed: u32,
    pub acmr: f32,
    pub atvr: f32,
}

/// Statistics returned by [`analyze_vertex_fetch`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VertexFetchStatistics {
    pub bytes_fetched: u32,
    pub overfetch: f32,
}

/// Statistics returned by [`analyze_overdraw`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct OverdrawStatistics {
    pub pixels_covered: u32,
    pub pixels_shaded: u32,
    pub overdraw: f32,
}

/// Statistics returned by [`analyze_coverage`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CoverageStatistics {
    pub coverage: [f32; 3],
    pub extent: f32,
}

/// Analyzes vertex transform cache efficiency using a simplified FIFO model.
pub fn analyze_vertex_cache<T: Index>(
    _indices: &[T],
    _vertex_count: usize,
    _cache_size: u32,
    _warp_size: u32,
    _primgroup_size: u32,
) -> Result<VertexCacheStatistics, Error> {
    todo!("analyze_vertex_cache")
}

/// Analyzes vertex fetch cache efficiency using a simplified direct-mapped model.
pub fn analyze_vertex_fetch<T: Index>(
    _indices: &[T],
    _vertex_count: usize,
    _vertex_size: usize,
) -> Result<VertexFetchStatistics, Error> {
    todo!("analyze_vertex_fetch")
}

/// Analyzes pixel overdraw using a 256x256x2 software rasterizer.
pub fn analyze_overdraw<T: Index>(
    _indices: &[T],
    _positions: PositionView<'_>,
) -> Result<OverdrawStatistics, Error> {
    todo!("analyze_overdraw")
}

/// Analyzes viewport coverage from each axis using a software rasterizer.
pub fn analyze_coverage<T: Index>(
    _indices: &[T],
    _positions: PositionView<'_>,
) -> Result<CoverageStatistics, Error> {
    todo!("analyze_coverage")
}
