//! Experimental voxel remesher (Shell / Solve).

use bitflags::bitflags;

use crate::index::Index;
use crate::stream::PositionView;
use crate::Error;

bitflags! {
    /// Remeshing flags mirroring `meshopt_Remesh*`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct RemeshOptions: u32 {
        /// Produce a two-sided shell wrapping surfaces of the original mesh.
        const SHELL = 1 << 0;
        /// Compute optimal output positions approximating the original surface.
        const SOLVE = 1 << 1;
    }
}

/// Generates a remeshed triangle soup into `destination` (`[f32; 3]` per corner),
/// returning the number of generated triangles (or upper bound if `destination` is `None`).
pub fn remesh<T: Index>(
    _destination: Option<&mut [f32]>,
    _max_triangle_count: usize,
    _indices: &[T],
    _positions: PositionView<'_>,
    _resolution: u32,
    _options: RemeshOptions,
) -> Result<usize, Error> {
    todo!("remesh")
}

/// Computes the upper bound on triangle count for [`remesh`].
pub fn remesh_bound<T: Index>(
    _indices: &[T],
    _positions: PositionView<'_>,
    _resolution: u32,
    _options: RemeshOptions,
) -> Result<usize, Error> {
    todo!("remesh_bound")
}
