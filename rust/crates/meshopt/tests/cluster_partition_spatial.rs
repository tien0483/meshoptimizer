//! TDD test suite for `cluster`, `partition`, and `spatial` modules,
//! porting all 13 bounds/meshlet/partition tests from `demo/tests.cpp` plus
//! Review Focus #5 (`build_meshlets_bound` with `min_triangles`),
//! `build_meshlets_scan`, `optimize_meshlet_level`, `compute_meshlet_bounds`,
//! and `spatial` module tests.

use meshopt::cluster::{
    build_meshlets, build_meshlets_bound, build_meshlets_flex, build_meshlets_scan,
    build_meshlets_spatial, compute_cluster_bounds, compute_meshlet_bounds, compute_sphere_bounds,
    extract_meshlet_indices, optimize_meshlet, optimize_meshlet_level, Bounds, Meshlet,
};
use meshopt::partition::partition_clusters;
use meshopt::spatial::{
    spatial_cluster_points, spatial_sort_remap, spatial_sort_triangles,
    spatial_sort_triangles_in_place,
};
use meshopt::PositionView;

#[test]
fn test_cluster_bounds_degenerate() {
    let vbd = [[0.0f32, 0.0, 0.0]; 3];
    let ibd = [0u32, 0, 0];
    let ib1 = [0u32, 1, 2];

    // all of the bounds below are degenerate as they use 0 triangles,
    // one topology-degenerate triangle and one position-degenerate triangle respectively
    let bounds0 = compute_cluster_bounds::<u32>(&[], PositionView::from_slice(&[])).unwrap();
    let boundsd = compute_cluster_bounds(&ibd, PositionView::from_slice(&vbd)).unwrap();
    let bounds1 = compute_cluster_bounds(&ib1, PositionView::from_slice(&vbd)).unwrap();

    assert_eq!(bounds0.center, [0.0, 0.0, 0.0]);
    assert_eq!(bounds0.radius, 0.0);
    assert_eq!(boundsd.center, [0.0, 0.0, 0.0]);
    assert_eq!(boundsd.radius, 0.0);
    assert_eq!(bounds1.center, [0.0, 0.0, 0.0]);
    assert_eq!(bounds1.radius, 0.0);

    let vb1 = [[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let ib2 = [0u32, 1, 2, 0, 2, 1];

    // these bounds have a degenerate cone since the cluster has two triangles with opposite normals
    let bounds2 = compute_cluster_bounds(&ib2, PositionView::from_slice(&vb1)).unwrap();

    assert_eq!(bounds2.cone_apex, [0.0, 0.0, 0.0]);
    assert_eq!(bounds2.cone_axis, [0.0, 0.0, 0.0]);
    assert_eq!(bounds2.cone_cutoff, 1.0);
    assert_eq!(bounds2.cone_axis_s8, [0, 0, 0]);
    assert_eq!(bounds2.cone_cutoff_s8, 127);

    // however, the bounding sphere needs to be intact (here we only check bbox for simplicity)
    assert!(bounds2.center[0] - bounds2.radius <= 0.0 && bounds2.center[0] + bounds2.radius >= 1.0);
    assert!(bounds2.center[1] - bounds2.radius <= 0.0 && bounds2.center[1] + bounds2.radius >= 1.0);
    assert!(bounds2.center[2] - bounds2.radius <= 0.0 && bounds2.center[2] + bounds2.radius >= 1.0);
}

#[test]
fn test_sphere_bounds() {
    #[rustfmt::skip]
    let vbr: [f32; 16] = [
        0.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 2.0,
        1.0, 0.0, 1.0, 3.0,
    ];

    let bytes: &[u8] = bytemuck::cast_slice(&vbr);
    let pos_view = PositionView::from_bytes(bytes, 4, 16).unwrap();

    // without the radius, the center is inside the tetrahedron
    let bounds = compute_sphere_bounds(pos_view, None).unwrap();
    assert!((bounds.center[0] - 0.5).abs() < 1e-2);
    assert!((bounds.center[1] - 0.5).abs() < 1e-2);
    assert!((bounds.center[2] - 0.5).abs() < 1e-2);
    assert!(bounds.radius < 0.87);

    // when using the radius, the last sphere envelops the entire set
    let boundsr = compute_sphere_bounds(pos_view, Some((&bytes[12..], 16))).unwrap();
    assert!((boundsr.center[0] - 1.0).abs() < 1e-2);
    assert!((boundsr.center[1] - 0.0).abs() < 1e-2);
    assert!((boundsr.center[2] - 1.0).abs() < 1e-2);
    assert!((boundsr.radius - 3.0).abs() < 1e-2);

    // empty point set returns zeroed Bounds
    let empty_bounds = compute_sphere_bounds(PositionView::from_slice(&[]), None).unwrap();
    assert_eq!(empty_bounds, Bounds::default());
}

#[test]
fn test_extract_meshlet() {
    // 15 and 1039 collide in low 10 bits (1039 & 1023 == 15)
    let indices = [0u32, 7, 15, 1039, 7, 15];

    let mut vertices = [0u32; 4];
    let mut triangles = [0u8; 6];
    let unique = extract_meshlet_indices(&mut vertices, &mut triangles, &indices).unwrap();
    assert_eq!(unique, 4);

    // verify the invariant: vertices[triangles[i]] == indices[i]
    for i in 0..6 {
        assert_eq!(vertices[triangles[i] as usize], indices[i]);
    }

    assert_eq!(vertices, [0, 7, 15, 1039]);
    assert_eq!(triangles, [0, 1, 2, 3, 1, 2]);
}

#[test]
fn test_meshlets_empty() {
    let vbd = [[0.0f32; 3]; 4];
    let mut ml = [Meshlet::default(); 1];
    let mut mv = [0u32; 4];
    let mut mt = [0u8; 8];
    let mc = build_meshlets::<u32>(
        &mut ml,
        &mut mv,
        &mut mt,
        &[],
        PositionView::from_slice(&vbd),
        64,
        64,
        0.0,
    )
    .unwrap();
    assert_eq!(mc, 0);
}

#[test]
fn test_meshlets_dense() {
    let vbd = [[0.0f32; 3]; 4];
    let ibd = [0u32, 2, 1, 1, 2, 3];

    let mut ml = [Meshlet::default(); 1];
    let mut mv = [0u32; 4];
    let mut mt = [0u8; 8];
    let mc = build_meshlets(
        &mut ml,
        &mut mv,
        &mut mt,
        &ibd,
        PositionView::from_slice(&vbd),
        64,
        64,
        0.0,
    )
    .unwrap();

    assert_eq!(mc, 1);
    assert_eq!(ml[0].triangle_count, 2);
    assert_eq!(ml[0].vertex_count, 4);

    let tri0 = [mv[mt[0] as usize], mv[mt[1] as usize], mv[mt[2] as usize]];
    let tri1 = [mv[mt[3] as usize], mv[mt[4] as usize], mv[mt[5] as usize]];

    assert_eq!(tri0, ibd[0..3]);
    assert_eq!(tri1, ibd[3..6]);
}

#[test]
fn test_meshlets_sparse() {
    let vbd = [[0.0f32; 3]; 16];
    let ibd = [0u32, 7, 15, 15, 7, 3];

    let mut ml = [Meshlet::default(); 1];
    let mut mv = [0u32; 4];
    let mut mt = [0u8; 8];
    let mc = build_meshlets(
        &mut ml,
        &mut mv,
        &mut mt,
        &ibd,
        PositionView::from_slice(&vbd),
        64,
        64,
        0.0,
    )
    .unwrap();

    assert_eq!(mc, 1);
    assert_eq!(ml[0].triangle_count, 2);
    assert_eq!(ml[0].vertex_count, 4);

    let tri0 = [mv[mt[0] as usize], mv[mt[1] as usize], mv[mt[2] as usize]];
    let tri1 = [mv[mt[3] as usize], mv[mt[4] as usize], mv[mt[5] as usize]];

    assert_eq!(tri0, ibd[0..3]);
    assert_eq!(tri1, ibd[3..6]);
}

#[test]
fn test_meshlets_flex() {
    // two tetrahedrons far apart
    let vb: [[f32; 3]; 8] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [10.0, 0.0, 0.0],
        [11.0, 0.0, 0.0],
        [10.0, 1.0, 0.0],
        [10.0, 0.0, 1.0],
    ];

    let ib: [u32; 24] = [
        0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2, // tet 0
        4, 5, 6, 4, 6, 7, 4, 7, 5, 5, 7, 6, // tet 1
    ];

    // up to 2 meshlets with min_triangles=4
    assert_eq!(build_meshlets_bound(2 * 4 * 3, 16, 4), 2);

    let mut ml = [Meshlet::default(); 2];
    let mut mv = [0u32; 2 * 16];
    let mut mt = [0u8; 2 * 8 * 3];

    let pos = PositionView::from_slice(&vb);

    // with regular function, we should get one meshlet (maxt=8) or two (maxt=4)
    assert_eq!(
        build_meshlets(&mut ml, &mut mv, &mut mt, &ib, pos, 16, 8, 0.0).unwrap(),
        1
    );
    assert_eq!(ml[0].triangle_count, 8);
    assert_eq!(ml[0].vertex_count, 8);

    assert_eq!(
        build_meshlets(&mut ml, &mut mv, &mut mt, &ib, pos, 16, 4, 0.0).unwrap(),
        2
    );
    assert_eq!(ml[0].triangle_count, 4);
    assert_eq!(ml[0].vertex_count, 4);
    assert_eq!(ml[1].triangle_count, 4);
    assert_eq!(ml[1].vertex_count, 4);

    // with flex function and mint=4 maxt=8 we should get one meshlet if split_factor is zero,
    // or large enough to accommodate both
    assert_eq!(
        build_meshlets_flex(&mut ml, &mut mv, &mut mt, &ib, pos, 16, 4, 8, 0.0, 0.0).unwrap(),
        1
    );
    assert_eq!(ml[0].triangle_count, 8);
    assert_eq!(ml[0].vertex_count, 8);

    assert_eq!(
        build_meshlets_flex(&mut ml, &mut mv, &mut mt, &ib, pos, 16, 4, 8, 0.0, 10.0).unwrap(),
        1
    );
    assert_eq!(ml[0].triangle_count, 8);
    assert_eq!(ml[0].vertex_count, 8);

    // however, with a smaller split factor we should get two meshlets
    assert_eq!(
        build_meshlets_flex(&mut ml, &mut mv, &mut mt, &ib, pos, 16, 4, 8, 0.0, 1.0).unwrap(),
        2
    );
    assert_eq!(ml[0].triangle_count, 4);
    assert_eq!(ml[0].vertex_count, 4);
    assert_eq!(ml[1].triangle_count, 4);
    assert_eq!(ml[1].vertex_count, 4);
}

#[test]
fn test_meshlets_max() {
    let mut vb = [[0.0f32; 3]; 16 * 16];
    let mut ib = [0u32; 15 * 15 * 2 * 3];

    // 16x16 grid of vertices, 15x15 grid of triangles
    for y in 0..16 {
        for x in 0..16 {
            vb[y * 16 + x] = [x as f32, y as f32, 0.0];
        }
    }

    for y in 0..15 {
        for x in 0..15 {
            let base = (y * 15 + x) * 6;
            ib[base] = (y * 16 + x) as u32;
            ib[base + 1] = (y * 16 + x + 1) as u32;
            ib[base + 2] = ((y + 1) * 16 + x) as u32;
            ib[base + 3] = ((y + 1) * 16 + x) as u32;
            ib[base + 4] = (y * 16 + x + 1) as u32;
            ib[base + 5] = ((y + 1) * 16 + x + 1) as u32;
        }
    }

    let mut ml = [Meshlet::default(); 1];
    let mut mv = [0u32; 16 * 16];
    let mut mt = [0u8; 15 * 15 * 2 * 3 + 3];

    let mc = build_meshlets(
        &mut ml,
        &mut mv,
        &mut mt,
        &ib,
        PositionView::from_slice(&vb),
        256,
        512,
        0.0,
    )
    .unwrap();
    assert_eq!(mc, 1);
    assert_eq!(ml[0].triangle_count, 450);
    assert_eq!(ml[0].vertex_count, 256);

    optimize_meshlet(
        &mut mv,
        &mut mt,
        ml[0].triangle_count as usize,
        ml[0].vertex_count as usize,
    )
    .unwrap();

    // check sequential ordering of remapped indices
    let mut vmax: i32 = -1;
    for &idx in &mt[..450 * 3] {
        assert!((idx as i32) <= vmax + 1);
        vmax = vmax.max(idx as i32);
    }
}

#[test]
fn test_meshlets_spatial() {
    // two tetrahedrons far apart
    let vb: [[f32; 3]; 8] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [10.0, 0.0, 0.0],
        [11.0, 0.0, 0.0],
        [10.0, 1.0, 0.0],
        [10.0, 0.0, 1.0],
    ];

    let ib: [u32; 24] = [
        0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2, // tet 0
        4, 5, 6, 4, 6, 7, 4, 7, 5, 5, 7, 6, // tet 1
    ];

    // up to 2 meshlets with min_triangles=4
    assert_eq!(build_meshlets_bound(2 * 4 * 3, 16, 4), 2);

    let mut ml = [Meshlet::default(); 2];
    let mut mv = [0u32; 2 * 16];
    let mut mt = [0u8; 2 * 8 * 3];

    let pos = PositionView::from_slice(&vb);

    // with strict limits, we should get one meshlet (maxt=8) or two (maxt=4)
    assert_eq!(
        build_meshlets_spatial(&mut ml, &mut mv, &mut mt, &ib, pos, 16, 8, 8, 0.0).unwrap(),
        1
    );
    assert_eq!(ml[0].triangle_count, 8);
    assert_eq!(ml[0].vertex_count, 8);

    assert_eq!(
        build_meshlets_spatial(&mut ml, &mut mv, &mut mt, &ib, pos, 16, 4, 4, 0.0).unwrap(),
        2
    );
    assert_eq!(ml[0].triangle_count, 4);
    assert_eq!(ml[0].vertex_count, 4);
    assert_eq!(ml[1].triangle_count, 4);
    assert_eq!(ml[1].vertex_count, 4);

    // with maxv=4 we should get two meshlets since we can't accommodate both
    assert_eq!(
        build_meshlets_spatial(&mut ml, &mut mv, &mut mt, &ib, pos, 4, 4, 8, 0.0).unwrap(),
        2
    );
    assert_eq!(ml[0].triangle_count, 4);
    assert_eq!(ml[0].vertex_count, 4);
    assert_eq!(ml[1].triangle_count, 4);
    assert_eq!(ml[1].vertex_count, 4);
}

#[test]
fn test_meshlets_spatial_deep() {
    const N: usize = 400;
    let max_vertices = 4;
    let max_triangles = 4;

    let mut vb = vec![[0.0f32; 3]; N + 1];
    let mut ib = vec![0u32; N * 3];

    for i in 0..N {
        let p = 1.2f32.powi(i as i32);
        vb[i + 1] = [p, p, p];
        ib[i * 3] = 0;
        ib[i * 3 + 1] = (i + 1) as u32;
        ib[i * 3 + 2] = (i + 1) as u32;
    }

    let max_meshlets = build_meshlets_bound(N * 3, max_vertices, max_triangles);
    let mut meshlets = vec![Meshlet::default(); max_meshlets];
    let mut meshlet_vertices = vec![0u32; N * 3];
    let mut meshlet_triangles = vec![0u8; N * 3];

    let result = build_meshlets_spatial(
        &mut meshlets,
        &mut meshlet_vertices,
        &mut meshlet_triangles,
        &ib,
        PositionView::from_slice(&vb),
        max_vertices,
        max_triangles,
        max_triangles,
        0.0,
    )
    .unwrap();
    assert_eq!(result, N);

    // Degenerate triangles [0, i+1, i+1] must deduplicate repeated vertices per meshlet
    for m in &meshlets[..result] {
        assert_eq!(m.triangle_count, 1);
        assert_eq!(m.vertex_count, 2);
        let vo = m.vertex_offset as usize;
        assert_ne!(meshlet_vertices[vo], meshlet_vertices[vo + 1]);
    }
}

#[test]
fn test_partition_basic() {
    // 0   1   2
    //     3
    // 4 5 6 7 8
    //     9
    // 10 11  12
    #[rustfmt::skip]
    let ci: [u32; 24] = [
        0, 1, 3, 4, 5, 6,
        1, 2, 3, 6, 7, 8,
        4, 5, 6, 9, 10, 11,
        6, 7, 8, 9, 11, 12,
    ];
    let cc = [6u32, 6, 6, 6];
    let mut part = [0u32; 4];

    assert_eq!(
        partition_clusters(&mut part, &ci, &cc, None, 13, 1).unwrap(),
        4
    );
    assert_eq!(part, [0, 1, 2, 3]);

    assert_eq!(
        partition_clusters(&mut part, &ci, &cc, None, 13, 2).unwrap(),
        2
    );
    assert_eq!(part, [0, 0, 1, 1]);

    assert_eq!(
        partition_clusters(&mut part, &ci, &cc, None, 13, 4).unwrap(),
        1
    );
    assert_eq!(part, [0, 0, 0, 0]);
}

#[test]
fn test_partition_spatial() {
    #[rustfmt::skip]
    let ci: [u32; 9] = [
        0, 1, 2,
        0, 3, 4,
        0, 5, 6,
    ];
    let vb: [[f32; 3]; 7] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 2.0, 0.0],
        [2.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ];
    let cc = [3u32, 3, 3];
    let mut part = [0u32; 3];

    assert_eq!(
        partition_clusters(&mut part, &ci, &cc, None, 7, 2).unwrap(),
        2
    );
    assert_eq!(part, [0, 0, 1]);

    assert_eq!(
        partition_clusters(
            &mut part,
            &ci,
            &cc,
            Some(PositionView::from_slice(&vb)),
            7,
            2,
        )
        .unwrap(),
        2
    );
    assert_eq!(part, [0, 1, 0]);
}

#[test]
fn test_partition_spatial_merge() {
    #[rustfmt::skip]
    let ci: [u32; 9] = [
        0, 1, 2,
        3, 4, 5,
        6, 7, 8,
    ];
    let vb: [[f32; 3]; 9] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [2.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [10.0, 1.0, 0.0],
        [10.0, 2.0, 0.0],
    ];
    let cc = [3u32, 3, 3];
    let mut part = [0u32; 3];

    assert_eq!(
        partition_clusters(&mut part, &ci, &cc, None, 9, 2).unwrap(),
        3
    );
    assert_eq!(part, [0, 1, 2]);

    assert_eq!(
        partition_clusters(
            &mut part,
            &ci,
            &cc,
            Some(PositionView::from_slice(&vb)),
            9,
            2,
        )
        .unwrap(),
        2
    );
    assert_eq!(part, [0, 0, 1]);
}

#[test]
fn test_build_meshlets_bound_flex_and_spatial_min_triangles() {
    // Review Focus #5: callers of build_meshlets_flex / build_meshlets_spatial MUST pass
    // min_triangles (not max_triangles) to build_meshlets_bound.
    // Build 4 well-separated tetrahedra (16 tris, 16 verts).
    let mut vb = Vec::with_capacity(16);
    let mut ib = Vec::with_capacity(48);
    for t in 0..4usize {
        let base_x = (t as f32) * 100.0;
        let base_v = (t * 4) as u32;
        vb.push([base_x, 0.0, 0.0]);
        vb.push([base_x + 1.0, 0.0, 0.0]);
        vb.push([base_x, 1.0, 0.0]);
        vb.push([base_x, 0.0, 1.0]);
        ib.extend_from_slice(&[
            base_v,
            base_v + 1,
            base_v + 2,
            base_v,
            base_v + 2,
            base_v + 3,
            base_v,
            base_v + 3,
            base_v + 1,
            base_v + 1,
            base_v + 3,
            base_v + 2,
        ]);
    }

    let pos = PositionView::from_slice(&vb);
    let min_t = 4;
    let max_t = 16;
    let max_v = 64;

    // Using max_triangles would allocate only 1 meshlet, which is insufficient when split_factor=1.0 splits into 4!
    let bound_max = build_meshlets_bound(ib.len(), max_v, max_t);
    assert_eq!(bound_max, 1);

    let bound_min = build_meshlets_bound(ib.len(), max_v, min_t);
    assert_eq!(bound_min, 4);

    let mut ml = vec![Meshlet::default(); bound_min];
    let mut mv = vec![0u32; ib.len()];
    let mut mt = vec![0u8; ib.len()];

    let mc_flex = build_meshlets_flex(
        &mut ml, &mut mv, &mut mt, &ib, pos, max_v, min_t, max_t, 0.0, 1.0,
    )
    .unwrap();
    assert_eq!(mc_flex, 4);
    assert!(mc_flex <= bound_min);

    // Unbalanced spatial layout (1 tet at x=0, 5 tets at x=1000..) with min_t=4, max_t=16, max_v=64:
    // bound(max_t=16) is 2, but unbalanced SAH split produces >= 3 meshlets (bounded by min_t=4 -> 6).
    let mut vb_unbal = Vec::with_capacity(24);
    let mut ib_unbal = Vec::with_capacity(72);
    for t in 0..6usize {
        let base_x = if t == 0 {
            0.0
        } else {
            1000.0 + (t as f32) * 10.0
        };
        let base_v = (t * 4) as u32;
        vb_unbal.push([base_x, 0.0, 0.0]);
        vb_unbal.push([base_x + 1.0, 0.0, 0.0]);
        vb_unbal.push([base_x, 1.0, 0.0]);
        vb_unbal.push([base_x, 0.0, 1.0]);
        ib_unbal.extend_from_slice(&[
            base_v,
            base_v + 1,
            base_v + 2,
            base_v,
            base_v + 2,
            base_v + 3,
            base_v,
            base_v + 3,
            base_v + 1,
            base_v + 1,
            base_v + 3,
            base_v + 2,
        ]);
    }
    let bound_spatial_max = build_meshlets_bound(ib_unbal.len(), max_v, max_t);
    let bound_spatial_min = build_meshlets_bound(ib_unbal.len(), max_v, min_t);
    assert_eq!(bound_spatial_max, 2);
    assert_eq!(bound_spatial_min, 6);

    let mut ml_sp = vec![Meshlet::default(); bound_spatial_min];
    let mut mv_sp = vec![0u32; ib_unbal.len()];
    let mut mt_sp = vec![0u8; ib_unbal.len()];
    let mc_spatial = build_meshlets_spatial(
        &mut ml_sp,
        &mut mv_sp,
        &mut mt_sp,
        &ib_unbal,
        PositionView::from_slice(&vb_unbal),
        max_v,
        min_t,
        max_t,
        0.0,
    )
    .unwrap();
    assert!(mc_spatial > bound_spatial_max && mc_spatial <= bound_spatial_min);
}

#[test]
fn test_build_meshlets_scan_optimize_levels_and_bounds() {
    let vb: [[f32; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ];
    let ib16: [u16; 6] = [0, 1, 2, 2, 1, 3];

    let bound = build_meshlets_bound(ib16.len(), 3, 1);
    assert_eq!(bound, 6);
    assert_eq!(build_meshlets_bound(ib16.len(), 4, 2), 3);

    let mut ml = vec![Meshlet::default(); bound];
    let mut mv = vec![0u32; ib16.len()];
    let mut mt = vec![0u8; ib16.len()];

    let mc = build_meshlets_scan(&mut ml, &mut mv, &mut mt, &ib16, 4, 4, 2).unwrap();
    assert_eq!(mc, 1);
    assert_eq!(ml[0].triangle_count, 2);
    assert_eq!(ml[0].vertex_count, 4);

    // Compute bounds from meshlet and compare against compute_cluster_bounds
    let pos = PositionView::from_slice(&vb);
    let mb = compute_meshlet_bounds(
        &mv[..ml[0].vertex_count as usize],
        &mt[..ml[0].triangle_count as usize * 3],
        ml[0].triangle_count as usize,
        pos,
    )
    .unwrap();
    let cb = compute_cluster_bounds(&ib16, pos).unwrap();
    assert!((mb.radius - cb.radius).abs() < 1e-5);
    assert!((mb.cone_axis[2] - 1.0).abs() < 1e-4 || (mb.cone_axis[2] + 1.0).abs() < 1e-4);

    // Optimize at level 3 and verify sequential vertex ordering and triangle preservation
    optimize_meshlet_level(
        &mut mv[..ml[0].vertex_count as usize],
        ml[0].vertex_count as usize,
        &mut mt[..ml[0].triangle_count as usize * 3],
        ml[0].triangle_count as usize,
        3,
    )
    .unwrap();
    let mut vmax: i32 = -1;
    for &idx in &mt[..ml[0].triangle_count as usize * 3] {
        assert!((idx as i32) <= vmax + 1);
        vmax = vmax.max(idx as i32);
    }
    let mut resolved: Vec<[u32; 3]> = (0..ml[0].triangle_count as usize)
        .map(|t| {
            let mut tri = [
                mv[mt[t * 3] as usize],
                mv[mt[t * 3 + 1] as usize],
                mv[mt[t * 3 + 2] as usize],
            ];
            // Canonicalize cyclic rotation (level >= 1 may rotate corners while preserving winding)
            while tri[0] > tri[1] || tri[0] > tri[2] {
                tri = [tri[1], tri[2], tri[0]];
            }
            tri
        })
        .collect();
    resolved.sort();
    assert_eq!(resolved, vec![[0, 1, 2], [1, 3, 2]]);
}

#[test]
fn test_spatial_sort_remap() {
    let pts: [[f32; 3]; 8] = [
        [10.0, 10.0, 10.0],
        [0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [0.0, 10.0, 0.0],
        [0.0, 0.0, 10.0],
        [10.0, 10.0, 0.0],
        [10.0, 0.0, 10.0],
        [0.0, 10.0, 10.0],
    ];
    let mut remap = [0u32; 8];
    spatial_sort_remap(&mut remap, PositionView::from_slice(&pts)).unwrap();

    // Must be a valid permutation of 0..8
    let mut seen = [false; 8];
    for &r in &remap {
        seen[r as usize] = true;
    }
    assert!(seen.iter().all(|&s| s));

    // Origin (index 1) has Morton code 0 -> mapped to 0; far corner (index 0) -> mapped to 7
    assert_eq!(remap[1], 0);
    assert_eq!(remap[0], 7);

    // Empty / singleton edge cases
    spatial_sort_remap(&mut [], PositionView::from_slice(&[])).unwrap();
    let mut one = [42u32; 1];
    spatial_sort_remap(&mut one, PositionView::from_slice(&[[1.0, 2.0, 3.0]])).unwrap();
    assert_eq!(one, [0]);
}

#[test]
fn test_spatial_sort_triangles_and_in_place() {
    // 4 disjoint triangles located along +X in reverse order
    let mut vb = Vec::new();
    let mut ib = Vec::new();
    for i in (0..4usize).rev() {
        let x = (i as f32) * 10.0;
        let base = (vb.len()) as u32;
        vb.push([x, 0.0, 0.0]);
        vb.push([x + 1.0, 0.0, 0.0]);
        vb.push([x, 1.0, 0.0]);
        ib.extend_from_slice(&[base, base + 1, base + 2]);
    }

    let pos = PositionView::from_slice(&vb);
    let mut sorted = vec![0u32; ib.len()];
    spatial_sort_triangles(&mut sorted, &ib, pos).unwrap();

    // Centroids should now be monotonically increasing in X
    for t in 0..3 {
        let c0 = vb[sorted[t * 3] as usize][0];
        let c1 = vb[sorted[(t + 1) * 3] as usize][0];
        assert!(c0 < c1);
    }

    // In-place variant produces identical result (also test u16)
    let mut ib16: Vec<u16> = ib.iter().map(|&v| v as u16).collect();
    spatial_sort_triangles_in_place(&mut ib16, pos).unwrap();
    let sorted16: Vec<u32> = ib16.iter().map(|&v| v as u32).collect();
    assert_eq!(sorted16, sorted);
}

#[test]
fn test_spatial_cluster_points() {
    // 10 points in two distant clusters (5 near origin, 5 near x=100)
    let mut pts = Vec::new();
    for i in 0..5 {
        pts.push([100.0 + (i as f32) * 0.1, 0.0, 0.0]);
        pts.push([(i as f32) * 0.1, 0.0, 0.0]);
    }
    let mut dest = [0u32; 10];
    spatial_cluster_points(&mut dest, PositionView::from_slice(&pts), 5).unwrap();

    // Must be a valid permutation of 0..10
    let mut seen = [false; 10];
    for &idx in &dest {
        seen[idx as usize] = true;
    }
    assert!(seen.iter().all(|&s| s));

    // Chunk 0 (first 5) and Chunk 1 (next 5) should each be spatially coherent (either all < 1.0 or all > 99.0)
    let chunk0_near_zero = dest[..5].iter().all(|&i| pts[i as usize][0] < 1.0);
    let chunk0_near_100 = dest[..5].iter().all(|&i| pts[i as usize][0] > 99.0);
    assert!(chunk0_near_zero || chunk0_near_100);

    let chunk1_near_zero = dest[5..].iter().all(|&i| pts[i as usize][0] < 1.0);
    let chunk1_near_100 = dest[5..].iter().all(|&i| pts[i as usize][0] > 99.0);
    assert!(chunk1_near_zero || chunk1_near_100);
    assert_ne!(chunk0_near_zero, chunk1_near_zero);

    // Non-multiple chunk size (cluster_size = 4 -> chunks of 4, 4, 2)
    let mut dest4 = [0u32; 10];
    spatial_cluster_points(&mut dest4, PositionView::from_slice(&pts), 4).unwrap();
    let mut seen4 = [false; 10];
    for &idx in &dest4 {
        seen4[idx as usize] = true;
    }
    assert!(seen4.iter().all(|&s| s));
}

#[test]
fn test_error_bounds_and_overflow_guards() {
    // Malformed meshlet_vertices with an unreferenced out-of-bounds slot below corner_count
    let vb = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let mv = [0u32, 999, 1, 2];
    let mt = [0u8, 2, 3];
    assert!(compute_meshlet_bounds(&mv, &mt, 1, PositionView::from_slice(&vb)).is_err());

    // Huge target_partition_size must not overflow target + target / 3
    let ci = [0u32, 1, 2];
    let cc = [3u32];
    let mut part = [0u32; 1];
    assert_eq!(
        partition_clusters(&mut part, &ci, &cc, None, 3, usize::MAX).unwrap(),
        1
    );
    assert_eq!(part, [0]);
}
