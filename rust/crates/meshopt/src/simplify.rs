//! QEM mesh simplifier, sloppy/prune/point-cloud simplifiers, and scale helper.

use bitflags::bitflags;

use crate::index::Index;
use crate::stream::{AttributeView, PositionView};
use crate::Error;

bitflags! {
    /// Simplification options mirroring `meshopt_Simplify*`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct SimplifyOptions: u32 {
        /// Do not move vertices located on the topological border.
        const LOCK_BORDER = 1 << 0;
        /// Improve performance assuming input indices are a sparse subset of the mesh.
        const SPARSE = 1 << 1;
        /// Treat error limit and resulting error as absolute instead of relative to mesh extents.
        const ERROR_ABSOLUTE = 1 << 2;
        /// Remove disconnected parts of the mesh incrementally.
        const PRUNE = 1 << 3;
        /// Produce more regular triangle sizes and shapes during simplification.
        const REGULARIZE = 1 << 4;
        /// Allow collapses across attribute discontinuities unless protected by `VertexLock::PROTECT`.
        const PERMISSIVE = 1 << 5;
        /// Produce more regular triangle sizes and shapes at a small cost to quality.
        const REGULARIZE_LIGHT = 1 << 6;
        /// Experimental: Try to preserve fold lines between opposite-facing triangles.
        #[cfg(feature = "experimental")]
        const PRESERVE_FOLDS = 1 << 7;
        /// Experimental: Clamp attribute error to match position error scale.
        #[cfg(feature = "experimental")]
        const ERROR_CLAMPED = 1 << 8;
    }
}

bitflags! {
    /// Per-vertex simplification flags mirroring `meshopt_SimplifyVertex_*`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct VertexLock: u8 {
        /// Do not move this vertex.
        const LOCK = 1 << 0;
        /// Protect attribute discontinuity at this vertex (used with `SimplifyOptions::PERMISSIVE`).
        const PROTECT = 1 << 1;
        /// Increase priority for this vertex.
        const PRIORITY = 1 << 2;
    }
}

/// Simplifies `indices` into `destination` using QEM, returning the new index count.
pub fn simplify<T: Index>(
    _destination: &mut [T],
    _indices: &[T],
    _positions: PositionView<'_>,
    _target_index_count: usize,
    _target_error: f32,
    _options: SimplifyOptions,
    _result_error: Option<&mut f32>,
) -> Result<usize, Error> {
    todo!("simplify")
}

/// Simplifies `indices` into `destination` using QEM with attribute error metrics.
pub fn simplify_with_attributes<T: Index>(
    _destination: &mut [T],
    _indices: &[T],
    _positions: PositionView<'_>,
    _attributes: Option<AttributeView<'_>>,
    _attribute_weights: &[f32],
    _vertex_lock: Option<&[u8]>,
    _target_index_count: usize,
    _target_error: f32,
    _options: SimplifyOptions,
    _result_error: Option<&mut f32>,
) -> Result<usize, Error> {
    todo!("simplify_with_attributes")
}

/// Simplifies `indices` in-place and destructively updates `vertex_positions` and `vertex_attributes`.
pub fn simplify_with_update<T: Index>(
    _indices: &mut [T],
    _vertex_positions: &mut [u8],
    _vertex_count: usize,
    _vertex_positions_stride: usize,
    _vertex_attributes: Option<&mut [u8]>,
    _vertex_attributes_stride: usize,
    _attribute_weights: &[f32],
    _attribute_count: usize,
    _vertex_lock: Option<&[u8]>,
    _target_index_count: usize,
    _target_error: f32,
    _options: SimplifyOptions,
    _result_error: Option<&mut f32>,
) -> Result<usize, Error> {
    todo!("simplify_with_update")
}

/// Sloppy mesh simplifier prioritizing speed over topology preservation.
pub fn simplify_sloppy<T: Index>(
    _destination: &mut [T],
    _indices: &[T],
    _positions: PositionView<'_>,
    _vertex_lock: Option<&[u8]>,
    _target_index_count: usize,
    _target_error: f32,
    _result_error: Option<&mut f32>,
) -> Result<usize, Error> {
    todo!("simplify_sloppy")
}

/// Removes small isolated parts of the mesh below `target_error`.
pub fn simplify_prune<T: Index>(
    _destination: &mut [T],
    _indices: &[T],
    _positions: PositionView<'_>,
    _target_error: f32,
) -> Result<usize, Error> {
    todo!("simplify_prune")
}

/// Point cloud simplifier returning selected vertex indices into `destination`.
pub fn simplify_points(
    _destination: &mut [u32],
    _positions: PositionView<'_>,
    _colors: Option<(&[u8], usize)>,
    _color_weight: f32,
    _target_vertex_count: usize,
) -> Result<usize, Error> {
    todo!("simplify_points")
}

/// Returns the error scaling factor between absolute and relative extents.
pub fn simplify_scale(_positions: PositionView<'_>) -> Result<f32, Error> {
    todo!("simplify_scale")
}
