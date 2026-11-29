//! Experimental voxel remesher (Shell / Solve).

use alloc::vec;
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
        if x <= 0.0 {
            return if x < 0.0 { f32::NAN } else { 0.0 };
        }
        if !x.is_finite() {
            return x;
        }
        let mut y = f32::from_bits((x.to_bits() >> 1) + (0x3f80_0000 >> 1));
        for _ in 0..5 {
            y = 0.5 * (y + x / y);
        }
        y
    }
}

struct Case {
    code: u8,
    altmode: u8,
    triangles: [u16; 5],
    alternate: [u16; 5],
}

const BASE_CASES: [Case; 24] = [
    Case {
        code: 0x00,
        altmode: 0,
        triangles: [0; 5],
        alternate: [0; 5],
    },
    Case {
        code: 0x01,
        altmode: 0,
        triangles: [0; 5],
        alternate: [0; 5],
    },
    Case {
        code: 0x03,
        altmode: 0,
        triangles: [0; 5],
        alternate: [0; 5],
    },
    Case {
        code: 0x06,
        altmode: 0,
        triangles: [0; 5],
        alternate: [0; 5],
    },
    Case {
        code: 0x07,
        altmode: 0,
        triangles: [0x120, 0, 0, 0, 0],
        alternate: [0; 5],
    },
    Case {
        code: 0x0f,
        altmode: 2,
        triangles: [0x130, 0x032, 0, 0, 0],
        alternate: [0x321, 0x120, 0, 0, 0],
    },
    Case {
        code: 0x16,
        altmode: 1,
        triangles: [0x124, 0x142, 0, 0, 0],
        alternate: [0; 5],
    },
    Case {
        code: 0x17,
        altmode: 0,
        triangles: [0x124, 0, 0, 0, 0],
        alternate: [0; 5],
    },
    Case {
        code: 0x18,
        altmode: 0,
        triangles: [0; 5],
        alternate: [0; 5],
    },
    Case {
        code: 0x19,
        altmode: 1,
        triangles: [0x043, 0x403, 0, 0, 0],
        alternate: [0; 5],
    },
    Case {
        code: 0x1b,
        altmode: 1,
        triangles: [0x134, 0x430, 0, 0, 0],
        alternate: [0x410, 0x013, 0, 0, 0],
    },
    Case {
        code: 0x1d,
        altmode: 1,
        triangles: [0x243, 0x340, 0, 0, 0],
        alternate: [0x320, 0x024, 0, 0, 0],
    },
    Case {
        code: 0x1e,
        altmode: 1,
        triangles: [0x142, 0x432, 0x341, 0, 0],
        alternate: [0x132, 0, 0, 0, 0],
    },
    Case {
        code: 0x1f,
        altmode: 2,
        triangles: [0x412, 0x213, 0, 0, 0],
        alternate: [0x134, 0x432, 0, 0, 0],
    },
    Case {
        code: 0x3c,
        altmode: 1,
        triangles: [0x345, 0x324, 0x543, 0x423, 0],
        alternate: [0; 5],
    },
    Case {
        code: 0x3d,
        altmode: 1,
        triangles: [0x253, 0x524, 0x350, 0, 0],
        alternate: [0x240, 0x504, 0x320, 0, 0],
    },
    Case {
        code: 0x3f,
        altmode: 2,
        triangles: [0x325, 0x524, 0, 0, 0],
        alternate: [0x243, 0x345, 0, 0, 0],
    },
    Case {
        code: 0x69,
        altmode: 1,
        triangles: [0x035, 0x560, 0x306, 0x536, 0],
        alternate: [0; 5],
    },
    Case {
        code: 0x6b,
        altmode: 1,
        triangles: [0x063, 0x605, 0x365, 0, 0],
        alternate: [0x305, 0, 0, 0, 0],
    },
    Case {
        code: 0x6f,
        altmode: 1,
        triangles: [0x365, 0x560, 0, 0, 0],
        alternate: [0x530, 0x036, 0, 0, 0],
    },
    Case {
        code: 0x7e,
        altmode: 0,
        triangles: [0x142, 0x536, 0, 0, 0],
        alternate: [0; 5],
    },
    Case {
        code: 0x7f,
        altmode: 0,
        triangles: [0x365, 0, 0, 0, 0],
        alternate: [0; 5],
    },
    Case {
        code: 0xf0,
        altmode: 2,
        triangles: [0x547, 0x746, 0, 0, 0],
        alternate: [0x465, 0x567, 0, 0, 0],
    },
    Case {
        code: 0xff,
        altmode: 0,
        triangles: [0; 5],
        alternate: [0; 5],
    },
];

struct RemeshTables {
    triangle_table: [[[u16; 5]; 2]; 256],
    triangle_count: [u8; 256],
    triangle_alt: [u8; 256],
}

const fn build_remesh_tables() -> RemeshTables {
    const ROTATIONS: [[u8; 8]; 2] = [[2, 3, 6, 7, 0, 1, 4, 5], [4, 0, 6, 2, 5, 1, 7, 3]];

    let mut triangle_table = [[[0u16; 5]; 2]; 256];
    let mut triangle_count = [0u8; 256];
    let mut triangle_alt = [0u8; 256];
    let mut filled = [0u8; 256];

    let mut i = 0;
    while i < BASE_CASES.len() {
        let c = &BASE_CASES[i];
        let code = c.code as usize;
        triangle_table[code][0] = c.triangles;
        triangle_table[code][1] = if c.altmode != 0 {
            c.alternate
        } else {
            c.triangles
        };
        triangle_alt[code] = c.altmode;
        filled[code] = 1;
        i += 1;
    }

    let mut pass = 0;
    while pass < 3 {
        let mut code = 0;
        while code < 256 {
            if filled[code] == 1 {
                let mut r = 0;
                while r < 2 {
                    let mut rotated = 0u8;
                    let mut bit = 0;
                    while bit < 8 {
                        rotated |= (((code >> bit) & 1) as u8) << ROTATIONS[r][bit];
                        bit += 1;
                    }
                    let rot_idx = rotated as usize;
                    if filled[rot_idx] == 0 {
                        let mut k = 0;
                        while k < 2 {
                            let mut j = 0;
                            while j < 5 && triangle_table[code][k][j] != 0 {
                                let tri = triangle_table[code][k][j];
                                let v0 = ROTATIONS[r][((tri >> 8) & 0xf) as usize] as u16;
                                let v1 = ROTATIONS[r][((tri >> 4) & 0xf) as usize] as u16;
                                let v2 = ROTATIONS[r][(tri & 0xf) as usize] as u16;
                                triangle_table[rot_idx][k][j] = (v0 << 8) | (v1 << 4) | v2;
                                j += 1;
                            }
                            k += 1;
                        }
                        triangle_alt[rot_idx] = triangle_alt[code];
                        filled[rot_idx] = 1;
                    }
                    r += 1;
                }
                filled[code] = 2;
            }
            code += 1;
        }
        pass += 1;
    }

    let mut code = 0;
    while code < 256 {
        let mut count = 0;
        while count < 5 && triangle_table[code][0][count] != 0 {
            count += 1;
        }
        triangle_count[code] = count as u8;
        code += 1;
    }

    RemeshTables {
        triangle_table,
        triangle_count,
        triangle_alt,
    }
}

static REMESH_TABLES: RemeshTables = build_remesh_tables();

#[derive(Clone, Copy, Default)]
struct Voxel {
    coord: u32,
    octants: u8,
    px: f32,
    py: f32,
    pz: f32,
    w: f32,
    a00: f32,
    a11: f32,
    a22: f32,
    a10: f32,
    a20: f32,
    a21: f32,
    b0: f32,
    b1: f32,
    b2: f32,
    c: f32,
}

#[inline]
fn voxel_accumulate(vox: &mut Voxel, px: f32, py: f32, pz: f32, w: f32) {
    vox.px += px * w;
    vox.py += py * w;
    vox.pz += pz * w;
    vox.w += w;
}

#[inline]
fn voxel_accumulate_q(vox: &mut Voxel, a: f32, b: f32, c: f32, d: f32, w: f32) {
    let aw = a * w;
    let bw = b * w;
    let cw = c * w;
    let dw = d * w;

    vox.a00 += a * aw;
    vox.a11 += b * bw;
    vox.a22 += c * cw;
    vox.a10 += a * bw;
    vox.a20 += a * cw;
    vox.a21 += b * cw;
    vox.b0 += a * dw;
    vox.b1 += b * dw;
    vox.b2 += c * dw;
    vox.c += d * dw;
}

#[inline]
fn voxel_error(vox: &Voxel, x: f32, y: f32, z: f32) -> f32 {
    let rx = (vox.b0 + vox.a10 * y) * 2.0 + vox.a00 * x;
    let ry = (vox.b1 + vox.a21 * z) * 2.0 + vox.a11 * y;
    let rz = (vox.b2 + vox.a20 * x) * 2.0 + vox.a22 * z;
    (vox.c + rx * x + ry * y + rz * z).abs()
}

fn voxel_solve(vox: &Voxel, lambda: f32) -> Option<[f32; 3]> {
    let rw = lambda * vox.w;
    let a00 = rw + vox.a00;
    let a11 = rw + vox.a11;
    let a22 = rw + vox.a22;
    let a10 = vox.a10;
    let a20 = vox.a20;
    let a21 = vox.a21;
    let x0 = lambda * vox.px - vox.b0;
    let x1 = lambda * vox.py - vox.b1;
    let x2 = lambda * vox.pz - vox.b2;

    let eps = 1e-6 * vox.w;

    let d0 = a00;
    let l10 = a10 / d0;
    let l20 = a20 / d0;

    let d1 = a11 - a10 * l10;
    let dl21 = a21 - a20 * l10;
    let l21 = dl21 / d1;

    let d2 = a22 - a20 * l20 - dl21 * l21;

    let y0 = x0;
    let y1 = x1 - l10 * y0;
    let y2 = x2 - l20 * y0 - l21 * y1;

    let z0 = y0 / d0;
    let z1 = y1 / d1;
    let z2 = y2 / d2;

    let rz = z2;
    let ry = z1 - l21 * rz;
    let rx = z0 - l10 * ry - l20 * rz;

    if d0.abs() > eps && d1.abs() > eps && d2.abs() > eps {
        Some([rx, ry, rz])
    } else {
        None
    }
}

#[inline]
fn read_pos(positions: PositionView<'_>, index: usize) -> [f32; 3] {
    let bytes = positions.as_bytes();
    let off = index * positions.stride();
    [
        f32::from_ne_bytes(bytes[off..off + 4].try_into().unwrap()),
        f32::from_ne_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
        f32::from_ne_bytes(bytes[off + 8..off + 12].try_into().unwrap()),
    ]
}

fn measure_grid(positions: PositionView<'_>, resolution: i32) -> (f32, [f32; 3]) {
    let mut minv = [f32::MAX; 3];
    let mut maxv = [-f32::MAX; 3];

    for i in 0..positions.vertex_count() {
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
        if d > extent {
            extent = d;
        }
    }

    extent *= (resolution as f32 + 1e-2) / (resolution as f32);
    let scale = if extent == 0.0 {
        0.0
    } else {
        (resolution - 2) as f32 / extent
    };

    let mut offset = [0.0f32; 3];
    for j in 0..3 {
        offset[j] = minv[j] - (extent - (maxv[j] - minv[j])) * 0.5;
    }

    (scale, offset)
}

#[allow(clippy::too_many_arguments)]
fn voxelize<T: Index>(
    grid: &mut [u8],
    rowmap: &[u32],
    mut voxels: Option<&mut [Voxel]>,
    indices: &[T],
    positions: PositionView<'_>,
    resolution: i32,
    scale: f32,
    offset: [f32; 3],
    options: RemeshOptions,
) {
    let res = resolution as usize;
    let cutoff = resolution - 3;

    for tri in indices.as_chunks::<3>().0 {
        let va = read_pos(positions, tri[0].to_u32() as usize);
        let vb = read_pos(positions, tri[1].to_u32() as usize);
        let vc = read_pos(positions, tri[2].to_u32() as usize);

        let e = [vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]];
        let f = [vc[0] - va[0], vc[1] - va[1], vc[2] - va[2]];
        let g = [vc[0] - vb[0], vc[1] - vb[1], vc[2] - vb[2]];

        let el2 = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
        let fl2 = f[0] * f[0] + f[1] * f[1] + f[2] * f[2];
        let gl2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
        let max_edge = sqrt_f32(el2.max(fl2).max(gl2));

        let samples = ((max_edge * scale * 2.0) as i32).clamp(1, resolution * 2);

        let mut nx = e[1] * f[2] - e[2] * f[1];
        let mut ny = e[2] * f[0] - e[0] * f[2];
        let mut nz = e[0] * f[1] - e[1] * f[0];
        let area = sqrt_f32(nx * nx + ny * ny + nz * nz);
        if area == 0.0 || !area.is_finite() {
            continue;
        }

        let ns = 1.0 / area;
        nx *= ns;
        ny *= ns;
        nz *= ns;

        let sx = va[0] - offset[0];
        let sy = va[1] - offset[1];
        let sz = va[2] - offset[2];
        let sr = if samples > 1 {
            1.0 / samples as f32
        } else {
            1.0
        };
        let weight = area / ((samples + 1) * (samples + 2)) as f32;

        for u in 0..=samples {
            for v in 0..=(samples - u) {
                let su = u as f32 * sr;
                let sv = v as f32 * sr;
                let px = sx + su * e[0] + sv * f[0];
                let py = sy + su * e[1] + sv * f[1];
                let pz = sz + su * e[2] + sv * f[2];

                let hx = (px * (scale * 2.0)) as i32;
                let hy = (py * (scale * 2.0)) as i32;
                let hz = (pz * (scale * 2.0)) as i32;

                let mut x = hx >> 1;
                let mut y = hy >> 1;
                let mut z = hz >> 1;

                if (x as u32) >= (cutoff as u32) {
                    x = cutoff;
                }
                if (y as u32) >= (cutoff as u32) {
                    y = cutoff;
                }
                if (z as u32) >= (cutoff as u32) {
                    z = cutoff;
                }

                let row = (y as usize + 1) + res * (z as usize + 1);
                let idx = (x as usize + 1) + res * row;

                if let Some(vox_slice) = voxels.as_deref_mut() {
                    let vox = &mut vox_slice[rowmap[row] as usize + (grid[idx] as usize - 1)];
                    vox.coord = ((x as u32) << 20) | ((y as u32) << 10) | (z as u32);
                    vox.octants |= 1u8 << ((hx & 1) | ((hy & 1) << 1) | ((hz & 1) << 2));

                    voxel_accumulate(vox, px, py, pz, weight);
                    if options.contains(RemeshOptions::SOLVE) {
                        let distance = nx * px + ny * py + nz * pz;
                        voxel_accumulate_q(vox, nx, ny, nz, -distance, weight);
                    }
                } else {
                    grid[idx] = 1;
                }
            }
        }
    }
}

fn rowpack(grid: &mut [u8], rowmap: &mut [u32], resolution: usize) -> usize {
    let mut result = 0usize;
    let slice = resolution * resolution;

    for i in 0..slice {
        let data = &mut grid[i * resolution..(i + 1) * resolution];
        if data.iter().all(|&b| b == 0) {
            rowmap[i] = u32::MAX;
            continue;
        }

        let mut count = 0usize;
        for cell in data.iter_mut() {
            count += *cell as usize;
            *cell = if *cell != 0 { count as u8 } else { 0 };
        }
        rowmap[i] = result as u32;
        result += count;
    }

    result
}

#[inline]
fn solidify_queue(row: usize, worklist: &mut [u32], queued: &mut [u8], pending: &mut usize) {
    if queued[row] != 0 {
        return;
    }
    queued[row] = 1;
    worklist[*pending] = row as u32;
    *pending += 1;
}

fn solidify(grid: &mut [u8], rowmap: &[u32], resolution: usize) {
    let slice = resolution * resolution;
    let mut worklist = vec![0u32; slice];
    let mut queued = vec![0u8; slice];
    let mut pending = 0usize;

    for z in 1..(resolution - 1) {
        for y in 1..(resolution - 1) {
            let row = y + resolution * z;
            if rowmap[row] == u32::MAX {
                continue;
            }
            let data = &mut grid[resolution * row..resolution * (row + 1)];
            for cell in data[1..(resolution - 1)].iter_mut() {
                if *cell == 0 {
                    *cell = 0xff;
                }
            }
        }
    }

    for z in 0..resolution {
        for y in 0..resolution {
            solidify_queue(y + resolution * z, &mut worklist, &mut queued, &mut pending);
        }
    }

    while pending > 0 {
        pending -= 1;
        let row = worklist[pending] as usize;
        queued[row] = 0;

        let row_start = resolution * row;
        if rowmap[row] != u32::MAX {
            for x in 1..(resolution - 1) {
                if grid[row_start + x] == 0xff && grid[row_start + x - 1] == 0 {
                    grid[row_start + x] = 0;
                }
            }
            for x in (1..(resolution - 1)).rev() {
                if grid[row_start + x] == 0xff && grid[row_start + x + 1] == 0 {
                    grid[row_start + x] = 0;
                }
            }
        }

        let y = (row % resolution) as i32;
        let z = (row / resolution) as i32;
        let res_i = resolution as i32;

        for (dy, dz) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
            let yn = y + dy;
            let zn = z + dz;
            if yn < 1 || yn >= res_i - 1 || zn < 1 || zn >= res_i - 1 {
                continue;
            }
            let nrow = (yn as usize) + resolution * (zn as usize);
            if rowmap[nrow] == u32::MAX {
                continue;
            }
            let nrow_start = resolution * nrow;
            let mut changed = 0u8;
            for x in 1..(resolution - 1) {
                let rep = if grid[row_start + x] == 0 && grid[nrow_start + x] == 0xff {
                    0
                } else {
                    grid[nrow_start + x]
                };
                changed |= rep ^ grid[nrow_start + x];
                grid[nrow_start + x] = rep;
            }
            if changed != 0 {
                solidify_queue(nrow, &mut worklist, &mut queued, &mut pending);
            }
        }
    }
}

fn solve(voxels: &mut [Voxel], scale: f32, options: RemeshOptions) {
    let factor = 3e-2f32;
    let cutoff = 3.0 / (scale * scale);
    let rscale = 1.0 / scale;

    for vox in voxels.iter_mut() {
        let mut px = vox.px / vox.w;
        let mut py = vox.py / vox.w;
        let mut pz = vox.pz / vox.w;

        let cx = (((vox.coord >> 20) & 1023) as i32) as f32 * rscale;
        let cy = (((vox.coord >> 10) & 1023) as i32) as f32 * rscale;
        let cz = ((vox.coord & 1023) as i32) as f32 * rscale;

        if options.contains(RemeshOptions::SOLVE) {
            if let Some([sx, sy, sz]) = voxel_solve(vox, factor) {
                let d = (sx - px) * (sx - px) + (sy - py) * (sy - py) + (sz - pz) * (sz - pz);
                if d < cutoff {
                    px = sx.clamp(cx, cx + rscale);
                    py = sy.clamp(cy, cy + rscale);
                    pz = sz.clamp(cz, cz + rscale);
                }
            }
        }

        vox.px = px;
        vox.py = py;
        vox.pz = pz;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn emit_vertex(
    out: &mut [f32],
    x: usize,
    y: usize,
    z: usize,
    corner: usize,
    grid: &[u8],
    rowmap: &[u32],
    voxels: &[Voxel],
    resolution: usize,
    offset: [f32; 3],
) {
    let ox = corner & 1;
    let oy = (corner >> 1) & 1;
    let oz = (corner >> 2) & 1;

    let row = (y + oy) + resolution * (z + oz);
    let idx = (x + ox) + resolution * row;
    let vox = &voxels[rowmap[row] as usize + (grid[idx] as usize - 1)];

    out[0] = vox.px + offset[0];
    out[1] = vox.py + offset[1];
    out[2] = vox.pz + offset[2];
}

#[allow(clippy::too_many_arguments)]
fn octant_decider(
    x: usize,
    y: usize,
    z: usize,
    cube: usize,
    grid: &[u8],
    rowmap: &[u32],
    voxels: &[Voxel],
    resolution: usize,
) -> bool {
    for c in 0..8 {
        if (cube & (1 << c)) != 0 {
            let ox = c & 1;
            let oy = (c >> 1) & 1;
            let oz = (c >> 2) & 1;

            let row = (y + oy) + resolution * (z + oz);
            let idx = (x + ox) + resolution * row;
            if grid[idx] == 0xff {
                continue;
            }
            let vox = &voxels[rowmap[row] as usize + (grid[idx] as usize - 1)];
            if (vox.octants & (1u8 << (7 - c))) != 0 {
                return false;
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn quadric_decider(
    x: usize,
    y: usize,
    z: usize,
    cube: usize,
    grid: &[u8],
    rowmap: &[u32],
    voxels: &[Voxel],
    resolution: usize,
    rscale: f32,
) -> bool {
    let quad = ((REMESH_TABLES.triangle_table[cube][0][0] as u32) << 4)
        | ((REMESH_TABLES.triangle_table[cube][0][1] as u32) & 0xf);

    let mut corners = [&voxels[0]; 4];
    for (i, slot) in corners.iter_mut().enumerate() {
        let c = ((quad >> (12 - i * 4)) & 0xf) as usize;
        let row = (y + ((c >> 1) & 1)) + resolution * (z + ((c >> 2) & 1));
        let idx = (x + (c & 1)) + resolution * row;
        *slot = &voxels[rowmap[row] as usize + (grid[idx] as usize - 1)];
    }

    let [va, vb, vc, vd] = corners;
    let sum = Voxel {
        a00: (va.a00 + vd.a00) + (vb.a00 + vc.a00),
        a11: (va.a11 + vd.a11) + (vb.a11 + vc.a11),
        a22: (va.a22 + vd.a22) + (vb.a22 + vc.a22),
        a10: (va.a10 + vd.a10) + (vb.a10 + vc.a10),
        a20: (va.a20 + vd.a20) + (vb.a20 + vc.a20),
        a21: (va.a21 + vd.a21) + (vb.a21 + vc.a21),
        b0: (va.b0 + vd.b0) + (vb.b0 + vc.b0),
        b1: (va.b1 + vd.b1) + (vb.b1 + vc.b1),
        b2: (va.b2 + vd.b2) + (vb.b2 + vc.b2),
        c: (va.c + vd.c) + (vb.c + vc.c),
        w: (va.w + vd.w) + (vb.w + vc.w),
        ..Voxel::default()
    };

    let error0 = voxel_error(
        &sum,
        (vb.px + vc.px) * 0.5,
        (vb.py + vc.py) * 0.5,
        (vb.pz + vc.pz) * 0.5,
    );
    let error1 = voxel_error(
        &sum,
        (va.px + vd.px) * 0.5,
        (va.py + vd.py) * 0.5,
        (va.pz + vd.pz) * 0.5,
    );

    error0 > sum.w * (0.1 * 0.1 * rscale * rscale) && error1 < error0 * (0.85 * 0.85)
}

#[allow(clippy::too_many_arguments)]
fn polygonize(
    mut destination: Option<&mut [f32]>,
    max_triangle_count: usize,
    grid: &[u8],
    rowmap: &[u32],
    voxels: &[Voxel],
    resolution: usize,
    scale: f32,
    offset: [f32; 3],
    options: RemeshOptions,
) -> usize {
    let mut result = 0usize;
    let slice = resolution * resolution;
    let rscale = 1.0 / scale;

    for z in 0..(resolution - 1) {
        for y in 0..(resolution - 1) {
            let row = y + resolution * z;
            if (rowmap[row]
                & rowmap[row + 1]
                & rowmap[row + resolution]
                & rowmap[row + resolution + 1])
                == u32::MAX
            {
                continue;
            }

            let base = resolution * row;
            let mut last = usize::from(grid[base] != 0)
                | (usize::from(grid[base + resolution] != 0) << 2)
                | (usize::from(grid[base + slice] != 0) << 4)
                | (usize::from(grid[base + slice + resolution] != 0) << 6);

            for x in 0..(resolution - 1) {
                let next = usize::from(grid[base + x + 1] != 0)
                    | (usize::from(grid[base + x + 1 + resolution] != 0) << 2)
                    | (usize::from(grid[base + x + 1 + slice] != 0) << 4)
                    | (usize::from(grid[base + x + 1 + slice + resolution] != 0) << 6);

                let cube = last | (next << 1);
                last = next;

                if cube == 0 || cube == 0xff {
                    continue;
                }

                let Some(dst) = destination.as_deref_mut() else {
                    result += REMESH_TABLES.triangle_count[cube] as usize;
                    continue;
                };

                let alt = match REMESH_TABLES.triangle_alt[cube] {
                    1 => usize::from(octant_decider(
                        x, y, z, cube, grid, rowmap, voxels, resolution,
                    )),
                    2 if options.contains(RemeshOptions::SOLVE) => usize::from(quadric_decider(
                        x, y, z, cube, grid, rowmap, voxels, resolution, rscale,
                    )),
                    _ => 0,
                };

                let tris = &REMESH_TABLES.triangle_table[cube][alt];
                for &tri in tris {
                    if tri == 0 {
                        break;
                    }
                    if result < max_triangle_count {
                        let out = &mut dst[result * 9..(result + 1) * 9];
                        emit_vertex(
                            &mut out[0..3],
                            x,
                            y,
                            z,
                            ((tri >> 8) & 0xf) as usize,
                            grid,
                            rowmap,
                            voxels,
                            resolution,
                            offset,
                        );
                        emit_vertex(
                            &mut out[3..6],
                            x,
                            y,
                            z,
                            ((tri >> 4) & 0xf) as usize,
                            grid,
                            rowmap,
                            voxels,
                            resolution,
                            offset,
                        );
                        emit_vertex(
                            &mut out[6..9],
                            x,
                            y,
                            z,
                            (tri & 0xf) as usize,
                            grid,
                            rowmap,
                            voxels,
                            resolution,
                            offset,
                        );
                    }
                    result += 1;
                }
            }
        }
    }

    result
}

/// Generates a remeshed triangle soup into `destination` (`[f32; 3]` per corner),
/// returning the number of generated triangles (or upper bound if `destination` is `None`).
#[allow(clippy::manual_is_multiple_of)]
pub fn remesh<T: Index>(
    destination: Option<&mut [f32]>,
    max_triangle_count: usize,
    indices: &[T],
    positions: PositionView<'_>,
    resolution: u32,
    options: RemeshOptions,
) -> Result<usize, Error> {
    if indices.len() % 3 != 0 {
        return Err(Error::InvalidInput("index count must be a multiple of 3"));
    }
    if !(4..=256).contains(&resolution) {
        return Err(Error::InvalidInput("resolution must be in 4..=256"));
    }
    let vertex_count = positions.vertex_count();
    for &idx in indices {
        if idx.to_u32() as usize >= vertex_count {
            return Err(Error::InvalidInput("vertex index out of bounds"));
        }
    }
    if let Some(dst) = destination.as_deref() {
        let required = max_triangle_count
            .checked_mul(9)
            .ok_or(Error::AllocationOverflow)?;
        if dst.len() < required {
            return Err(Error::BufferTooSmall);
        }
    }
    if indices.is_empty() || vertex_count == 0 {
        return Ok(0);
    }

    let res_i = resolution as i32;
    let res = resolution as usize;

    let (scale, offset) = measure_grid(positions, res_i);
    let mut grid = vec![0u8; res * res * res];
    voxelize(
        &mut grid,
        &[],
        None,
        indices,
        positions,
        res_i,
        scale,
        offset,
        options,
    );

    let mut rowmap = vec![0u32; res * res];
    let voxel_count = rowpack(&mut grid, &mut rowmap, res);

    let mut voxels = if destination.is_some() {
        vec![Voxel::default(); voxel_count]
    } else {
        vec::Vec::new()
    };

    if !options.contains(RemeshOptions::SHELL) {
        solidify(&mut grid, &rowmap, res);
    }

    if destination.is_some() {
        voxelize(
            &mut grid,
            &rowmap,
            Some(&mut voxels),
            indices,
            positions,
            res_i,
            scale,
            offset,
            options,
        );
        solve(&mut voxels, scale, options);
    }

    Ok(polygonize(
        destination,
        max_triangle_count,
        &grid,
        &rowmap,
        &voxels,
        res,
        scale,
        offset,
        options,
    ))
}

/// Computes the upper bound on triangle count for [`remesh`].
pub fn remesh_bound<T: Index>(
    indices: &[T],
    positions: PositionView<'_>,
    resolution: u32,
    options: RemeshOptions,
) -> Result<usize, Error> {
    remesh(None, 0, indices, positions, resolution, options)
}
