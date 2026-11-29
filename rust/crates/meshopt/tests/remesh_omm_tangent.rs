//! Ported C++ tests (`opacityMap`, `opacityMapRasterize0`, `opacityMapSpecial`,
//! `tangentsBasic`, `tangentDegenerate`, `normalsBasic`, `normalsDegenerate`)
//! plus voxel remesher (`Shell` / `Solve`, resolution `[4..=256]`) and `-0.0` hash equivalence.

use meshopt::{omm, quant, remesh, tangent, Error, PositionView};

#[test]
fn opacity_map() {
    const TRIANGLE_COUNT: usize = 6;
    const VERTEX_COUNT: usize = 8;

    #[rustfmt::skip]
    let indices: [u32; TRIANGLE_COUNT * 3] = [
        // 4 corner triangles
        0, 4, 7,
        1, 5, 4,
        2, 6, 5,
        3, 7, 6,
        // 2 center triangles (2x larger)
        4, 6, 5, // flipped from correct orientation to produce the same OMM to test compaction
        4, 6, 7,
    ];

    #[rustfmt::skip]
    let uvs: [f32; VERTEX_COUNT * 2] = [
        0.0, 0.0,
        1.0, 0.0,
        1.0, 1.0,
        0.0, 1.0,
        0.5, 0.0,
        1.0, 0.5,
        0.5, 1.0,
        0.0, 0.5,
    ];

    const TEXTURE_SIZE: u32 = 32;
    let mut texture = [0u8; (TEXTURE_SIZE * TEXTURE_SIZE) as usize];

    let center = TEXTURE_SIZE as f32 * 0.5;
    let radius = 10.0f32;

    for y in 0..TEXTURE_SIZE {
        for x in 0..TEXTURE_SIZE {
            let dx = x as f32 + 0.5 - center;
            let dy = y as f32 + 0.5 - center;
            let dc = radius - (dx * dx + dy * dy).sqrt();
            texture[(y * TEXTURE_SIZE + x) as usize] = quant::quantize_unorm(dc + 0.5, 8) as u8;
        }
    }

    let target_edge = 2.5f32;
    let max_level = 4i32;

    let mut histogram = [[0i32; 4]; 2];

    for (k, hist) in histogram.iter_mut().enumerate() {
        let states = 2i32 << k;

        let mut levels = [0u8; TRIANGLE_COUNT];
        let mut sources = [0u32; TRIANGLE_COUNT];
        let mut omm_indices = [0i32; TRIANGLE_COUNT];

        let omm_count = omm::opacity_map_measure(
            &mut levels,
            &mut sources,
            &mut omm_indices,
            &indices,
            bytemuck::cast_slice(&uvs),
            VERTEX_COUNT,
            core::mem::size_of::<f32>() * 2,
            TEXTURE_SIZE,
            TEXTURE_SIZE,
            max_level,
            target_edge,
        )
        .unwrap();
        assert!(omm_count <= TRIANGLE_COUNT);

        assert_eq!(levels[0], 2);
        assert_eq!(levels[1], 2);
        assert_eq!(levels[2], 2);
        assert_eq!(levels[3], 2);
        assert_eq!(levels[4], 3);
        assert_eq!(levels[5], 3);

        let mut offsets = vec![0u32; omm_count];
        let mut data_size = 0usize;
        for i in 0..omm_count {
            offsets[i] = data_size as u32;
            data_size += omm::opacity_map_entry_size(i32::from(levels[i]), states).unwrap();
        }

        let mut data = vec![0u8; data_size];

        for i in 0..omm_count {
            let tri = sources[i] as usize;
            assert!(tri < TRIANGLE_COUNT);

            let i0 = indices[tri * 3] as usize;
            let i1 = indices[tri * 3 + 1] as usize;
            let i2 = indices[tri * 3 + 2] as usize;

            let uv0 = [uvs[i0 * 2], uvs[i0 * 2 + 1]];
            let uv1 = [uvs[i1 * 2], uvs[i1 * 2 + 1]];
            let uv2 = [uvs[i2 * 2], uvs[i2 * 2 + 1]];

            omm::opacity_map_rasterize(
                &mut data[offsets[i] as usize..],
                i32::from(levels[i]),
                states,
                uv0,
                uv1,
                uv2,
                &texture,
                1,
                TEXTURE_SIZE as usize,
                TEXTURE_SIZE,
                TEXTURE_SIZE,
            )
            .unwrap();

            let micro_triangle_count = 1usize << (levels[i] * 2);
            for j in 0..micro_triangle_count {
                let byte = data[offsets[i] as usize + (j >> if states == 2 { 3 } else { 2 })];
                let shift = if states == 2 { j & 7 } else { (j & 3) * 2 };
                let state = ((byte >> shift) & (states as u8 - 1)) as usize;
                hist[state] += 1;
            }
        }

        let compact_count = omm::opacity_map_compact(
            &mut data,
            &mut levels,
            &mut offsets,
            omm_count,
            &mut omm_indices,
            TRIANGLE_COUNT,
            states,
        )
        .unwrap();
        assert!(compact_count <= omm_count);

        let new_size = if compact_count == 0 {
            0
        } else {
            offsets[compact_count - 1] as usize
                + omm::opacity_map_entry_size(i32::from(levels[compact_count - 1]), states).unwrap()
        };
        data.resize(new_size, 0);

        for &idx in &omm_indices {
            assert!(idx < 0 || (idx as usize) < compact_count);
        }

        assert_eq!(levels[0], 3);
        assert_eq!(levels[1], 3);
        assert_eq!(&omm_indices[0..4], &[-1, -1, -1, -1]);
        assert_eq!(compact_count, 1);
        assert_eq!(omm_indices[4], 0);
        assert_eq!(omm_indices[5], 0);
    }

    assert_eq!(histogram[0][0], histogram[1][0] + histogram[1][2]);
    assert_eq!(histogram[0][1], histogram[1][1] + histogram[1][3]);

    let opaque = histogram[0][1] as f32 / (histogram[0][0] + histogram[0][1]) as f32;
    let known = (histogram[1][0] + histogram[1][1]) as f32
        / (histogram[1][0] + histogram[1][1] + histogram[1][2] + histogram[1][3]) as f32;

    assert!((opaque - 0.36).abs() < 1e-2);
    assert!((known - 0.76).abs() < 1e-2);
}

#[test]
fn opacity_map_rasterize0() {
    const TEXTURE_SIZE: u32 = 32;
    let mut texture = [0u8; (TEXTURE_SIZE * TEXTURE_SIZE) as usize];

    let center = TEXTURE_SIZE as f32 * 0.5;
    let radius = 10.0f32;

    for y in 0..TEXTURE_SIZE {
        for x in 0..TEXTURE_SIZE {
            let dx = x as f32 + 0.5 - center;
            let dy = y as f32 + 0.5 - center;
            let dc = radius - (dx * dx + dy * dy).sqrt();
            texture[(y * TEXTURE_SIZE + x) as usize] = quant::quantize_unorm(dc + 0.5, 8) as u8;
        }
    }

    let uv0 = [0.0f32, 0.0];
    let uv1 = [1.0f32, 0.0];
    let uv2 = [0.0f32, 1.0];
    let uv3 = [0.5f32, 0.0];
    let uv4 = [0.0f32, 0.5];
    let uv5 = [0.5f32, 0.5];

    let mut r0 = [0u8; 1];
    let mut r1 = [0u8; 1];
    let mut r2 = [0u8; 1];
    omm::opacity_map_rasterize(
        &mut r0,
        0,
        4,
        uv0,
        uv1,
        uv2,
        &texture,
        1,
        TEXTURE_SIZE as usize,
        TEXTURE_SIZE,
        TEXTURE_SIZE,
    )
    .unwrap();
    omm::opacity_map_rasterize(
        &mut r1,
        0,
        4,
        uv0,
        uv3,
        uv4,
        &texture,
        1,
        TEXTURE_SIZE as usize,
        TEXTURE_SIZE,
        TEXTURE_SIZE,
    )
    .unwrap();
    omm::opacity_map_rasterize(
        &mut r2,
        0,
        4,
        uv5,
        uv3,
        uv4,
        &texture,
        1,
        TEXTURE_SIZE as usize,
        TEXTURE_SIZE,
        TEXTURE_SIZE,
    )
    .unwrap();

    assert_eq!(r0[0], 2); // unknown-transparent
    assert_eq!(r1[0], 0); // transparent
    assert_eq!(r2[0], 3); // unknown-opaque
}

fn opacity_map_special_index(level: i32, states: i32, value: u8) -> i32 {
    let size = omm::opacity_map_entry_size(level, states).unwrap();
    let mut data = vec![value; size];
    let mut levels = [level as u8];
    let mut offsets = [0u32];
    let mut omm_indices = [0i32];

    let compact_count = omm::opacity_map_compact(
        &mut data,
        &mut levels,
        &mut offsets,
        1,
        &mut omm_indices,
        1,
        states,
    )
    .unwrap();
    assert_eq!(compact_count, 0);
    omm_indices[0]
}

#[test]
fn opacity_map_special() {
    for level in 0..=2 {
        assert_eq!(opacity_map_special_index(level, 2, 0x00), -1);
        assert_eq!(opacity_map_special_index(level, 2, 0xff), -2);

        assert_eq!(opacity_map_special_index(level, 4, 0x00), -1);
        assert_eq!(opacity_map_special_index(level, 4, 0x55), -2);
        assert_eq!(opacity_map_special_index(level, 4, 0xaa), -3);
        assert_eq!(opacity_map_special_index(level, 4, 0xff), -4);
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TangentVertex {
    px: f32,
    py: f32,
    pz: f32,
    nx: f32,
    ny: f32,
    nz: f32,
    tx: f32,
    ty: f32,
}

#[test]
fn tangents_basic() {
    let vertices = [
        TangentVertex {
            px: 0.0,
            py: 0.0,
            pz: 0.0,
            nx: -0.28,
            ny: 0.0,
            nz: 0.96,
            tx: 0.0,
            ty: 0.0,
        },
        TangentVertex {
            px: 1.0,
            py: 0.0,
            pz: 0.0,
            nx: 0.28,
            ny: 0.0,
            nz: 0.96,
            tx: 1.0,
            ty: 0.0,
        },
        TangentVertex {
            px: 1.0,
            py: 1.0,
            pz: 0.0,
            nx: 0.28,
            ny: 0.0,
            nz: 0.96,
            tx: 1.0,
            ty: 1.0,
        },
        TangentVertex {
            px: 0.0,
            py: 0.0,
            pz: 0.0,
            nx: -0.28,
            ny: 0.0,
            nz: 0.96,
            tx: 0.0,
            ty: 0.0,
        },
        TangentVertex {
            px: 1.0,
            py: 1.0,
            pz: 0.0,
            nx: 0.28,
            ny: 0.0,
            nz: 0.96,
            tx: 1.0,
            ty: 1.0,
        },
        TangentVertex {
            px: 0.0,
            py: 1.0,
            pz: 0.0,
            nx: -0.28,
            ny: 0.0,
            nz: 0.96,
            tx: 0.0,
            ty: 1.0,
        },
    ];

    let bytes: &[u8] = bytemuck::cast_slice(&vertices);
    let stride = core::mem::size_of::<TangentVertex>();
    let pos_view = PositionView::from_bytes(bytes, 6, stride).unwrap();

    let mut tangents = [0.0f32; 6 * 4];
    tangent::generate_tangents::<u32>(
        &mut tangents,
        None,
        pos_view,
        &bytes[12..],
        stride,
        &bytes[24..],
        stride,
        tangent::TangentOptions::empty(),
    )
    .unwrap();

    let left = [0.96f32, 0.0, 0.28, 1.0];
    let right = [0.96f32, 0.0, -0.28, 1.0];
    let expected = [left, right, right, left, right, left];

    for i in 0..6 {
        for k in 0..4 {
            assert!(
                (tangents[i * 4 + k] - expected[i][k]).abs() < 1e-3,
                "corner {i} comp {k}: got {}, expected {}",
                tangents[i * 4 + k],
                expected[i][k]
            );
        }
    }

    for k in 0..4 {
        assert_eq!(tangents[k], tangents[3 * 4 + k]);
        assert_eq!(tangents[2 * 4 + k], tangents[4 * 4 + k]);
    }
}

#[test]
fn tangent_degenerate() {
    let vertices = [
        TangentVertex {
            px: 0.0,
            py: 0.0,
            pz: 0.0,
            nx: 0.0,
            ny: 0.0,
            nz: 1.0,
            tx: 0.0,
            ty: 0.0,
        },
        TangentVertex {
            px: 1.0,
            py: 1.0,
            pz: 0.0,
            nx: 0.0,
            ny: 0.0,
            nz: 1.0,
            tx: 1.0,
            ty: 1.0,
        },
        TangentVertex {
            px: 2.0,
            py: 2.0,
            pz: 0.0,
            nx: 0.0,
            ny: 0.0,
            nz: 1.0,
            tx: 2.0,
            ty: 2.0,
        },
        TangentVertex {
            px: -1.0,
            py: -2.0,
            pz: 1.0,
            nx: 0.0,
            ny: 0.0,
            nz: 1.0,
            tx: 0.0,
            ty: -2.0,
        },
        TangentVertex {
            px: 0.0,
            py: 1.0,
            pz: 1.0,
            nx: 0.0,
            ny: 0.0,
            nz: 1.0,
            tx: 1.0,
            ty: 0.0,
        },
        TangentVertex {
            px: -1.0,
            py: 0.0,
            pz: 0.0,
            nx: 0.0,
            ny: 0.0,
            nz: 1.0,
            tx: 1.0,
            ty: 0.0,
        },
    ];

    let indices: [u32; 12] = [0, 3, 1, 0, 1, 2, 1, 4, 2, 2, 5, 0];

    let bytes: &[u8] = bytemuck::cast_slice(&vertices);
    let stride = core::mem::size_of::<TangentVertex>();
    let pos_view = PositionView::from_bytes(bytes, 6, stride).unwrap();

    let mut tangents = [0.0f32; 12 * 4];
    tangent::generate_tangents(
        &mut tangents,
        Some(&indices),
        pos_view,
        &bytes[12..],
        stride,
        &bytes[24..],
        stride,
        tangent::TangentOptions::COMPATIBLE,
    )
    .unwrap();

    let vx = 0.0836f32;
    let vy = 0.9965f32;
    let expected: [[f32; 4]; 12] = [
        [1.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 1.0],
        [vx, vy, 0.0, 1.0],
        [1.0, 0.0, 0.0, 1.0],
        [vx, vy, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [vx, vy, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0, -1.0],
    ];

    for i in 0..12 {
        for k in 0..4 {
            assert!(
                (tangents[i * 4 + k] - expected[i][k]).abs() < 1e-3,
                "corner {i} comp {k}: got {}, expected {}",
                tangents[i * 4 + k],
                expected[i][k]
            );
        }
    }
}

#[test]
fn tangent_zero_fallback_and_neg_zero_hash() {
    // Isolated degenerate triangle with ZERO_FALLBACK vs default (1, 0, 0) fallback
    let deg_pos = [[0.0f32, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
    let deg_norm = [[0.0f32, 0.0, 1.0]; 3];
    let deg_uv = [[0.0f32, 0.0]; 3];
    let mut out_default = [0.0f32; 12];
    let mut out_zero = [0.0f32; 12];

    tangent::generate_tangents::<u32>(
        &mut out_default,
        None,
        PositionView::from_slice(&deg_pos),
        bytemuck::cast_slice(&deg_norm),
        12,
        bytemuck::cast_slice(&deg_uv),
        8,
        tangent::TangentOptions::empty(),
    )
    .unwrap();
    assert_eq!(&out_default[0..4], &[1.0, 0.0, 0.0, -1.0]);

    tangent::generate_tangents::<u32>(
        &mut out_zero,
        None,
        PositionView::from_slice(&deg_pos),
        bytemuck::cast_slice(&deg_norm),
        12,
        bytemuck::cast_slice(&deg_uv),
        8,
        tangent::TangentOptions::ZERO_FALLBACK,
    )
    .unwrap();
    assert_eq!(&out_zero[0..4], &[0.0, 0.0, 0.0, -1.0]);

    // -0.0f hash equivalence: unindexed quad where shared diagonal vertices use -0.0 vs +0.0
    let nz = -0.0f32;
    let vertices = [
        TangentVertex {
            px: 0.0,
            py: nz,
            pz: 0.0,
            nx: -0.28,
            ny: nz,
            nz: 0.96,
            tx: 0.0,
            ty: nz,
        },
        TangentVertex {
            px: 1.0,
            py: 0.0,
            pz: 0.0,
            nx: 0.28,
            ny: 0.0,
            nz: 0.96,
            tx: 1.0,
            ty: 0.0,
        },
        TangentVertex {
            px: 1.0,
            py: 1.0,
            pz: 0.0,
            nx: 0.28,
            ny: 0.0,
            nz: 0.96,
            tx: 1.0,
            ty: 1.0,
        },
        TangentVertex {
            px: nz,
            py: 0.0,
            pz: nz,
            nx: -0.28,
            ny: 0.0,
            nz: 0.96,
            tx: nz,
            ty: 0.0,
        },
        TangentVertex {
            px: 1.0,
            py: 1.0,
            pz: nz,
            nx: 0.28,
            ny: nz,
            nz: 0.96,
            tx: 1.0,
            ty: 1.0,
        },
        TangentVertex {
            px: 0.0,
            py: 1.0,
            pz: 0.0,
            nx: -0.28,
            ny: 0.0,
            nz: 0.96,
            tx: 0.0,
            ty: 1.0,
        },
    ];
    let bytes: &[u8] = bytemuck::cast_slice(&vertices);
    let stride = core::mem::size_of::<TangentVertex>();
    let mut tangents = [0.0f32; 6 * 4];
    tangent::generate_tangents::<u32>(
        &mut tangents,
        None,
        PositionView::from_bytes(bytes, 6, stride).unwrap(),
        &bytes[12..],
        stride,
        &bytes[24..],
        stride,
        tangent::TangentOptions::empty(),
    )
    .unwrap();

    for k in 0..4 {
        assert_eq!(tangents[k], tangents[3 * 4 + k]);
        assert_eq!(tangents[2 * 4 + k], tangents[4 * 4 + k]);
    }
}

#[test]
fn normals_basic() {
    let vertices = [
        [-1.0f32, -0.57735, 0.0],
        [1.0, -0.57735, 0.0],
        [0.0, 1.15470, 0.0],
        [0.0, 0.0, 0.38],
    ];
    let indices: [u32; 12] = [0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3];

    let mut normals = [0.0f32; 12 * 3];
    tangent::generate_normals(
        &mut normals,
        Some(&indices),
        PositionView::from_slice(&vertices),
        core::f32::consts::PI / 3.0,
        0.0,
    )
    .unwrap();

    let base = [0.0f32, 0.0, -1.0];
    let side0 = [-0.2707f32, -0.1563, 0.9499];
    let side1 = [0.2707f32, -0.1563, 0.9499];
    let side2 = [0.0f32, 0.3126, 0.9499];
    let apex = [0.0f32, 0.0, 1.0];

    let expected = [
        base, base, base, side0, side1, apex, side1, side2, apex, side2, side0, apex,
    ];

    for i in 0..12 {
        for k in 0..3 {
            assert!(
                (normals[i * 3 + k] - expected[i][k]).abs() < 1e-3,
                "corner {i} comp {k}: got {}, expected {}",
                normals[i * 3 + k],
                expected[i][k]
            );
        }
    }

    for k in 0..3 {
        assert_eq!(normals[3 * 3 + k], normals[10 * 3 + k]);
        assert_eq!(normals[4 * 3 + k], normals[6 * 3 + k]);
        assert_eq!(normals[7 * 3 + k], normals[9 * 3 + k]);
        assert_eq!(normals[5 * 3 + k], normals[8 * 3 + k]);
        assert_eq!(normals[5 * 3 + k], normals[11 * 3 + k]);
    }
}

#[test]
fn normals_degenerate() {
    let vertices = [
        [0.0f32, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 0.5, 0.0],
    ];
    let indices: [u32; 9] = [0, 1, 2, 0, 2, 3, 0, 3, 4];

    let mut normals = [0.0f32; 9 * 3];
    tangent::generate_normals(
        &mut normals,
        Some(&indices),
        PositionView::from_slice(&vertices),
        core::f32::consts::PI * 3.0 / 4.0,
        0.0,
    )
    .unwrap();

    let negative = [0.0f32, 0.0, -1.0];
    let positive = [0.0f32, 0.0, 1.0];
    let expected = [
        negative, negative, negative, negative, negative, positive, positive, positive, positive,
    ];

    for i in 0..9 {
        for k in 0..3 {
            assert!(
                (normals[i * 3 + k] - expected[i][k]).abs() < 1e-3,
                "corner {i} comp {k}: got {}, expected {}",
                normals[i * 3 + k],
                expected[i][k]
            );
        }
    }

    // Also verify smoothing > 0 produces unit normals
    let mut smoothed = [0.0f32; 9 * 3];
    tangent::generate_normals(
        &mut smoothed,
        Some(&indices),
        PositionView::from_slice(&vertices),
        core::f32::consts::PI * 3.0 / 4.0,
        1.5,
    )
    .unwrap();
    for c in 0..9 {
        let len =
            (smoothed[c * 3].powi(2) + smoothed[c * 3 + 1].powi(2) + smoothed[c * 3 + 2].powi(2))
                .sqrt();
        assert!(
            (len - 1.0).abs() < 1e-4,
            "smoothed normal {c} not unit: {len}"
        );
    }
}

#[test]
fn remesh_cube_shell_and_solve() {
    let positions = [
        [0.0f32, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    #[rustfmt::skip]
    let indices: [u32; 36] = [
        0, 2, 1, 0, 3, 2, // -Z
        4, 5, 6, 4, 6, 7, // +Z
        0, 1, 5, 0, 5, 4, // -Y
        2, 3, 7, 2, 7, 6, // +Y
        0, 4, 7, 0, 7, 3, // -X
        1, 2, 6, 1, 6, 5, // +X
    ];
    let pos_view = PositionView::from_slice(&positions);

    // Resolution bounds check: [4..=256]
    assert!(matches!(
        remesh::remesh_bound(&indices, pos_view, 3, remesh::RemeshOptions::empty()),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        remesh::remesh_bound(&indices, pos_view, 257, remesh::RemeshOptions::empty()),
        Err(Error::InvalidInput(_))
    ));
    assert!(remesh::remesh_bound(&indices, pos_view, 4, remesh::RemeshOptions::empty()).is_ok());

    let modes = [
        remesh::RemeshOptions::empty(),
        remesh::RemeshOptions::SHELL,
        remesh::RemeshOptions::SOLVE,
        remesh::RemeshOptions::SHELL | remesh::RemeshOptions::SOLVE,
    ];

    for &opts in &modes {
        for &res in &[4u32, 12, 24] {
            let bound = remesh::remesh_bound(&indices, pos_view, res, opts).unwrap();
            let count_none = remesh::remesh(None, 0, &indices, pos_view, res, opts).unwrap();
            assert_eq!(bound, count_none);
            assert!(bound > 0);

            let mut dst = vec![0.0f32; bound * 9];
            let count =
                remesh::remesh(Some(&mut dst), bound, &indices, pos_view, res, opts).unwrap();
            assert!(count > 0 && count <= bound);

            for &v in &dst[..count * 9] {
                assert!(v.is_finite());
                assert!((-0.5..=1.5).contains(&v), "vertex out of bounds: {v}");
            }

            // Capacity truncation: returns full count without overflowing smaller buffer
            if count > 2 {
                let mut small = vec![0.0f32; 2 * 9];
                let full_count =
                    remesh::remesh(Some(&mut small), 2, &indices, pos_view, res, opts).unwrap();
                assert_eq!(full_count, count);
                assert_eq!(&small[..18], &dst[..18]);
            }
        }
    }
}

#[test]
fn remesh_max_resolution_256() {
    let positions = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let indices = [0u32, 1, 2];
    let pos_view = PositionView::from_slice(&positions);
    let bound =
        remesh::remesh_bound(&indices, pos_view, 256, remesh::RemeshOptions::SHELL).unwrap();
    assert!(bound > 0);
}
