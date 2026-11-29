//! Tangent space and experimental normal generators.

use bitflags::bitflags;

use crate::index::Index;
use crate::stream::PositionView;
use crate::Error;

bitflags! {
    /// Tangent generation options mirroring `meshopt_Tangent*`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct TangentOptions: u32 {
        /// Produce tangents compatible with MikkTSpace weighting and fallbacks.
        const COMPATIBLE = 1 << 0;
        /// Output zero tangents for vertices only connected to degenerate triangles.
        const ZERO_FALLBACK = 1 << 1;
    }
}

/// Computes per-corner tangent vectors (`[f32; 4]` per corner: `xyz` + `w` orientation `+/-1`).
pub fn generate_tangents<T: Index>(
    _result: &mut [f32],
    _indices: Option<&[T]>,
    _positions: PositionView<'_>,
    _vertex_normals: &[u8],
    _vertex_normals_stride: usize,
    _vertex_uvs: &[u8],
    _vertex_uvs_stride: usize,
    _options: TangentOptions,
) -> Result<(), Error> {
    todo!("generate_tangents")
}

/// Experimental: Computes per-corner normal vectors (`[f32; 3]` per corner) with crease angle and smoothing.
#[cfg(feature = "experimental")]
pub fn generate_normals<T: Index>(
    _result: &mut [f32],
    _indices: Option<&[T]>,
    _positions: PositionView<'_>,
    _crease_angle: f32,
    _smoothing: f32,
) -> Result<(), Error> {
    todo!("generate_normals")
}
