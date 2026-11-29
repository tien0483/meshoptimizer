//! Vertex cache, vertex fetch, overdraw, and coverage analyzers.

use alloc::vec;
use alloc::vec::Vec;

use crate::index::{Index, IndexSlice};
use crate::scratch::BumpScratch;
use crate::stream::PositionView;
use crate::Error;

const VIEWPORT: usize = 256;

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

fn analyze_vertex_cache_u32(
    indices: &[u32],
    vertex_count: usize,
    cache_size: u32,
    warp_size: u32,
    primgroup_size: u32,
) -> Result<VertexCacheStatistics, Error> {
    if !indices.len().is_multiple_of(3) {
        return Err(Error::InvalidInput("index count must be a multiple of 3"));
    }
    if cache_size < 3 {
        return Err(Error::InvalidInput("cache_size must be at least 3"));
    }
    if warp_size != 0 && warp_size < 3 {
        return Err(Error::InvalidInput("warp_size must be 0 or >= 3"));
    }

    let mut result = VertexCacheStatistics::default();
    if indices.is_empty() {
        return Ok(result);
    }

    let mut warp_offset = 0u32;
    let mut primgroup_offset = 0u32;

    let mut cache_timestamps = vec![0u32; vertex_count];
    let mut timestamp = cache_size + 1;

    let mut i = 0usize;
    while i < indices.len() {
        let a = indices[i] as usize;
        let b = indices[i + 1] as usize;
        let c = indices[i + 2] as usize;
        if a >= vertex_count || b >= vertex_count || c >= vertex_count {
            return Err(Error::InvalidInput("vertex index out of bounds"));
        }

        let ac = timestamp.wrapping_sub(cache_timestamps[a]) > cache_size;
        let bc = timestamp.wrapping_sub(cache_timestamps[b]) > cache_size;
        let cc = timestamp.wrapping_sub(cache_timestamps[c]) > cache_size;

        if (primgroup_size != 0 && primgroup_offset == primgroup_size)
            || (warp_size != 0 && warp_offset + ac as u32 + bc as u32 + cc as u32 > warp_size)
        {
            result.warps_executed += (warp_offset > 0) as u32;
            warp_offset = 0;
            primgroup_offset = 0;
            timestamp += cache_size + 1;
        }

        for j in 0..3 {
            let index = indices[i + j] as usize;
            if timestamp.wrapping_sub(cache_timestamps[index]) > cache_size {
                cache_timestamps[index] = timestamp;
                timestamp += 1;
                result.vertices_transformed += 1;
                warp_offset += 1;
            }
        }

        primgroup_offset += 1;
        i += 3;
    }

    let unique_vertex_count = cache_timestamps.iter().filter(|&&t| t > 0).count();
    result.warps_executed += (warp_offset > 0) as u32;
    result.acmr = result.vertices_transformed as f32 / (indices.len() / 3) as f32;
    result.atvr = if unique_vertex_count == 0 {
        0.0
    } else {
        result.vertices_transformed as f32 / unique_vertex_count as f32
    };

    Ok(result)
}

/// Analyzes vertex transform cache efficiency using a simplified FIFO model.
pub fn analyze_vertex_cache<T: Index>(
    indices: &[T],
    vertex_count: usize,
    cache_size: u32,
    warp_size: u32,
    primgroup_size: u32,
) -> Result<VertexCacheStatistics, Error> {
    let mut scratch = BumpScratch::new();
    let src = IndexSlice::new(indices, &mut scratch)?;
    analyze_vertex_cache_u32(
        src.as_slice(),
        vertex_count,
        cache_size,
        warp_size,
        primgroup_size,
    )
}

fn analyze_vertex_fetch_u32(
    indices: &[u32],
    vertex_count: usize,
    vertex_size: usize,
) -> Result<VertexFetchStatistics, Error> {
    if vertex_size == 0 || vertex_size > 256 {
        return Err(Error::InvalidInput("vertex_size must be in 1..=256"));
    }

    let mut result = VertexFetchStatistics::default();
    if indices.is_empty() {
        return Ok(result);
    }

    let mut vertex_visited = vec![0u8; vertex_count];

    const CACHE_LINE: usize = 64;
    const CACHE_SIZE: usize = 128 * 1024;
    let cache_lines = CACHE_SIZE / CACHE_LINE;
    let mut cache = vec![0usize; cache_lines];

    for &idx in indices {
        let index = idx as usize;
        if index >= vertex_count {
            return Err(Error::InvalidInput("vertex index out of bounds"));
        }

        vertex_visited[index] = 1;

        let start_address = index * vertex_size;
        let end_address = start_address + vertex_size;

        let start_tag = start_address / CACHE_LINE;
        let end_tag = end_address.div_ceil(CACHE_LINE);

        for tag in start_tag..end_tag {
            let line = tag % cache_lines;
            if cache[line] != tag + 1 {
                result.bytes_fetched += CACHE_LINE as u32;
            }
            cache[line] = tag + 1;
        }
    }

    let unique_vertex_count: usize = vertex_visited.iter().map(|&v| v as usize).sum();
    result.overfetch = if unique_vertex_count == 0 {
        0.0
    } else {
        result.bytes_fetched as f32 / (unique_vertex_count * vertex_size) as f32
    };

    Ok(result)
}

/// Analyzes vertex fetch cache efficiency using a simplified direct-mapped model.
pub fn analyze_vertex_fetch<T: Index>(
    indices: &[T],
    vertex_count: usize,
    vertex_size: usize,
) -> Result<VertexFetchStatistics, Error> {
    let mut scratch = BumpScratch::new();
    let src = IndexSlice::new(indices, &mut scratch)?;
    analyze_vertex_fetch_u32(src.as_slice(), vertex_count, vertex_size)
}

struct OverdrawBuffer {
    z: Vec<f32>,
    overdraw: Vec<u32>,
}

impl OverdrawBuffer {
    fn new() -> Self {
        let len = VIEWPORT * VIEWPORT * 2;
        Self {
            z: vec![0.0; len],
            overdraw: vec![0; len],
        }
    }

    fn clear(&mut self) {
        self.z.fill(0.0);
        self.overdraw.fill(0);
    }

    #[inline]
    fn idx(y: usize, x: usize, sign: usize) -> usize {
        (y * VIEWPORT + x) * 2 + sign
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_depth_gradients(
    x1: f32,
    y1: f32,
    z1: f32,
    x2: f32,
    y2: f32,
    z2: f32,
    x3: f32,
    y3: f32,
    z3: f32,
) -> (f32, f32, f32) {
    let det = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1);
    let invdet = if det == 0.0 { 0.0 } else { 1.0 / det };

    let dzdx = ((z2 - z1) * (y3 - y1) - (y2 - y1) * (z3 - z1)) * invdet;
    let dzdy = ((x2 - x1) * (z3 - z1) - (z2 - z1) * (x3 - x1)) * invdet;

    (det, dzdx, dzdy)
}

#[allow(clippy::too_many_arguments)]
fn rasterize(
    buffer: &mut OverdrawBuffer,
    v1x: f32,
    v1y: f32,
    mut v1z: f32,
    mut v2x: f32,
    mut v2y: f32,
    v2z: f32,
    mut v3x: f32,
    mut v3y: f32,
    v3z: f32,
) {
    let (det, mut dzx, mut dzy) =
        compute_depth_gradients(v1x, v1y, v1z, v2x, v2y, v2z, v3x, v3y, v3z);
    let sign = if det > 0.0 { 1usize } else { 0usize };

    if sign != 0 {
        core::mem::swap(&mut v2x, &mut v3x);
        core::mem::swap(&mut v2y, &mut v3y);

        v1z = VIEWPORT as f32 - v1z;
        dzx = -dzx;
        dzy = -dzy;
    }

    let x1 = (16.0f32 * v1x + 0.5f32) as i32;
    let x2 = (16.0f32 * v2x + 0.5f32) as i32;
    let x3 = (16.0f32 * v3x + 0.5f32) as i32;

    let y1 = (16.0f32 * v1y + 0.5f32) as i32;
    let y2 = (16.0f32 * v2y + 0.5f32) as i32;
    let y3 = (16.0f32 * v3y + 0.5f32) as i32;

    let minx = ((x1.min(x2).min(x3) + 7) >> 4).max(0);
    let miny = ((y1.min(y2).min(y3) + 7) >> 4).max(0);
    let maxx = ((x1.max(x2).max(x3) + 7) >> 4).min(VIEWPORT as i32);
    let maxy = ((y1.max(y2).max(y3) + 7) >> 4).min(VIEWPORT as i32);

    let dx12 = x1 - x2;
    let dx23 = x2 - x3;
    let dx31 = x3 - x1;

    let dy12 = y1 - y2;
    let dy23 = y2 - y3;
    let dy31 = y3 - y1;

    let tl1 = (dy12 < 0 || (dy12 == 0 && dx12 > 0)) as i32;
    let tl2 = (dy23 < 0 || (dy23 == 0 && dx23 > 0)) as i32;
    let tl3 = (dy31 < 0 || (dy31 == 0 && dx31 > 0)) as i32;

    let fx = (minx << 4) + 8;
    let fy = (miny << 4) + 8;
    let mut cy1 = dx12
        .wrapping_mul(fy - y1)
        .wrapping_sub(dy12.wrapping_mul(fx - x1))
        .wrapping_add(tl1 - 1);
    let mut cy2 = dx23
        .wrapping_mul(fy - y2)
        .wrapping_sub(dy23.wrapping_mul(fx - x2))
        .wrapping_add(tl2 - 1);
    let mut cy3 = dx31
        .wrapping_mul(fy - y3)
        .wrapping_sub(dy31.wrapping_mul(fx - x3))
        .wrapping_add(tl3 - 1);
    let mut zy = v1z + (dzx * (fx - x1) as f32 + dzy * (fy - y1) as f32) * (1.0 / 16.0);

    let step_x1 = ((dy12 as u32) << 4) as i32;
    let step_x2 = ((dy23 as u32) << 4) as i32;
    let step_x3 = ((dy31 as u32) << 4) as i32;
    let step_y1 = ((dx12 as u32) << 4) as i32;
    let step_y2 = ((dx23 as u32) << 4) as i32;
    let step_y3 = ((dx31 as u32) << 4) as i32;

    for y in miny..maxy {
        let mut cx1 = cy1;
        let mut cx2 = cy2;
        let mut cx3 = cy3;
        let mut zx = zy;

        for x in minx..maxx {
            if (cx1 | cx2 | cx3) >= 0 {
                let idx = OverdrawBuffer::idx(y as usize, x as usize, sign);
                if zx >= buffer.z[idx] {
                    buffer.z[idx] = zx;
                    buffer.overdraw[idx] += 1;
                }
            }

            cx1 = cx1.wrapping_sub(step_x1);
            cx2 = cx2.wrapping_sub(step_x2);
            cx3 = cx3.wrapping_sub(step_x3);
            zx += dzx;
        }

        cy1 = cy1.wrapping_add(step_y1);
        cy2 = cy2.wrapping_add(step_y2);
        cy3 = cy3.wrapping_add(step_y3);
        zy += dzy;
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

fn transform_triangles(
    triangles: &mut [f32],
    indices: &[u32],
    positions: PositionView<'_>,
) -> Result<f32, Error> {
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
        let d = maxv[j] - minv[j];
        if extent < d {
            extent = d;
        }
    }

    let scale = if extent == 0.0 {
        0.0
    } else {
        VIEWPORT as f32 / extent
    };

    for (i, &idx) in indices.iter().enumerate() {
        let index = idx as usize;
        if index >= vertex_count {
            return Err(Error::InvalidInput("vertex index out of bounds"));
        }
        let v = read_pos(positions, index);
        triangles[i * 3] = (v[0] - minv[0]) * scale;
        triangles[i * 3 + 1] = (v[1] - minv[1]) * scale;
        triangles[i * 3 + 2] = (v[2] - minv[2]) * scale;
    }

    Ok(extent)
}

fn rasterize_triangles(
    buffer: &mut OverdrawBuffer,
    triangles: &[f32],
    index_count: usize,
    axis: usize,
) {
    let mut i = 0usize;
    while i < index_count {
        let vn0 = &triangles[3 * i..3 * i + 3];
        let vn1 = &triangles[3 * (i + 1)..3 * (i + 1) + 3];
        let vn2 = &triangles[3 * (i + 2)..3 * (i + 2) + 3];

        match axis {
            0 => rasterize(
                buffer, vn0[2], vn0[1], vn0[0], vn1[2], vn1[1], vn1[0], vn2[2], vn2[1], vn2[0],
            ),
            1 => rasterize(
                buffer, vn0[0], vn0[2], vn0[1], vn1[0], vn1[2], vn1[1], vn2[0], vn2[2], vn2[1],
            ),
            _ => rasterize(
                buffer, vn0[1], vn0[0], vn0[2], vn1[1], vn1[0], vn1[2], vn2[1], vn2[0], vn2[2],
            ),
        }

        i += 3;
    }
}

fn analyze_overdraw_u32(
    indices: &[u32],
    positions: PositionView<'_>,
) -> Result<OverdrawStatistics, Error> {
    if !indices.len().is_multiple_of(3) {
        return Err(Error::InvalidInput("index count must be a multiple of 3"));
    }

    let mut result = OverdrawStatistics::default();
    if indices.is_empty() {
        return Ok(result);
    }

    let mut triangles = vec![0.0f32; indices.len() * 3];
    transform_triangles(&mut triangles, indices, positions)?;

    let mut buffer = OverdrawBuffer::new();

    for axis in 0..3 {
        buffer.clear();
        rasterize_triangles(&mut buffer, &triangles, indices.len(), axis);

        for &overdraw in &buffer.overdraw {
            result.pixels_covered += (overdraw > 0) as u32;
            result.pixels_shaded += overdraw;
        }
    }

    result.overdraw = if result.pixels_covered != 0 {
        result.pixels_shaded as f32 / result.pixels_covered as f32
    } else {
        0.0
    };

    Ok(result)
}

/// Analyzes pixel overdraw using a 256x256x2 software rasterizer.
pub fn analyze_overdraw<T: Index>(
    indices: &[T],
    positions: PositionView<'_>,
) -> Result<OverdrawStatistics, Error> {
    let mut scratch = BumpScratch::new();
    let src = IndexSlice::new(indices, &mut scratch)?;
    analyze_overdraw_u32(src.as_slice(), positions)
}

fn analyze_coverage_u32(
    indices: &[u32],
    positions: PositionView<'_>,
) -> Result<CoverageStatistics, Error> {
    if !indices.len().is_multiple_of(3) {
        return Err(Error::InvalidInput("index count must be a multiple of 3"));
    }

    let mut result = CoverageStatistics::default();
    if indices.is_empty() {
        return Ok(result);
    }

    let mut triangles = vec![0.0f32; indices.len() * 3];
    let extent = transform_triangles(&mut triangles, indices, positions)?;

    let mut buffer = OverdrawBuffer::new();

    for axis in 0..3 {
        buffer.clear();
        rasterize_triangles(&mut buffer, &triangles, indices.len(), axis);

        let mut covered = 0u32;
        for px in buffer.overdraw.as_chunks::<2>().0 {
            covered += ((px[0] | px[1]) > 0) as u32;
        }

        result.coverage[axis] = covered as f32 / (VIEWPORT * VIEWPORT) as f32;
    }

    result.extent = extent;

    Ok(result)
}

/// Analyzes viewport coverage from each axis using a software rasterizer.
pub fn analyze_coverage<T: Index>(
    indices: &[T],
    positions: PositionView<'_>,
) -> Result<CoverageStatistics, Error> {
    let mut scratch = BumpScratch::new();
    let src = IndexSlice::new(indices, &mut scratch)?;
    analyze_coverage_u32(src.as_slice(), positions)
}
