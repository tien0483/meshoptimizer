use meshopt::{analyze, overdraw, stripify, vcache, vfetch, PositionView};

fn make_grid_mesh(w: usize, h: usize) -> (Vec<[f32; 3]>, Vec<u32>) {
    let mut positions = Vec::with_capacity((w + 1) * (h + 1));
    for y in 0..=h {
        for x in 0..=w {
            positions.push([x as f32, y as f32, 0.0]);
        }
    }

    let mut indices = Vec::with_capacity(w * h * 6);
    for y in 0..h {
        for x in 0..w {
            let i0 = (y * (w + 1) + x) as u32;
            let i1 = i0 + 1;
            let i2 = i0 + (w + 1) as u32;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i1, i2, i2, i1, i3]);
        }
    }

    (positions, indices)
}

fn canonicalize_triangles(indices: &[u32]) -> Vec<[u32; 3]> {
    let mut tris: Vec<[u32; 3]> = indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|&[a, b, c]| {
            // Preserve winding by rotating so minimum vertex is first
            if a <= b && a <= c {
                [a, b, c]
            } else if b <= a && b <= c {
                [b, c, a]
            } else {
                [c, a, b]
            }
        })
        .collect();
    tris.sort_unstable();
    tris
}

#[test]
fn empty_mesh() {
    let mut empty_u32: [u32; 0] = [];
    let mut empty_u16: [u16; 0] = [];
    let empty_pos = PositionView::from_slice(&[]);
    let mut empty_bytes: [u8; 0] = [];

    vcache::optimize_vertex_cache(&mut empty_u32, &[], 0).unwrap();
    vcache::optimize_vertex_cache_in_place(&mut empty_u32, 0).unwrap();
    vcache::optimize_vertex_cache_strip(&mut empty_u32, &[], 0).unwrap();
    vcache::optimize_vertex_cache_strip_in_place(&mut empty_u32, 0).unwrap();
    vcache::optimize_vertex_cache_fifo(&mut empty_u32, &[], 0, 16).unwrap();
    vcache::optimize_vertex_cache_fifo_in_place(&mut empty_u32, 0, 16).unwrap();

    overdraw::optimize_overdraw(&mut empty_u32, &[], empty_pos, 1.0).unwrap();
    overdraw::optimize_overdraw_in_place(&mut empty_u32, empty_pos, 1.0).unwrap();

    assert_eq!(
        vfetch::optimize_vertex_fetch(&mut empty_bytes, &mut empty_u32, &[], 0, 12).unwrap(),
        0
    );
    assert_eq!(
        vfetch::optimize_vertex_fetch_in_place(&mut empty_u32, &mut empty_bytes, 0, 12).unwrap(),
        0
    );
    assert_eq!(
        vfetch::optimize_vertex_fetch_remap::<u32>(&mut empty_u32, &[], 0).unwrap(),
        0
    );

    assert_eq!(stripify::stripify_bound(0), 0);
    assert_eq!(stripify::unstripify_bound(0), 0);
    assert_eq!(
        stripify::stripify(&mut empty_u16, &[], 0, 0xffff).unwrap(),
        0
    );
    assert_eq!(
        stripify::unstripify(&mut empty_u16, &[], 0xffff).unwrap(),
        0
    );

    let vcs = analyze::analyze_vertex_cache::<u32>(&[], 0, 16, 0, 0).unwrap();
    assert_eq!(vcs.vertices_transformed, 0);
    assert_eq!(vcs.warps_executed, 0);

    let vfs = analyze::analyze_vertex_fetch::<u32>(&[], 0, 12).unwrap();
    assert_eq!(vfs.bytes_fetched, 0);

    let ods = analyze::analyze_overdraw::<u32>(&[], empty_pos).unwrap();
    assert_eq!(ods.pixels_covered, 0);
    assert_eq!(ods.pixels_shaded, 0);

    let cov = analyze::analyze_coverage::<u32>(&[], empty_pos).unwrap();
    assert_eq!(cov.coverage, [0.0, 0.0, 0.0]);
}

#[test]
fn vcache_forsyth_and_tipsify_acmr_atvr() {
    let (positions, mut indices) = make_grid_mesh(16, 16);
    let vertex_count = positions.len();

    // Scramble triangles deterministically (reverse + stride) so initial ACMR is poor
    let mut scrambled = Vec::with_capacity(indices.len());
    let tri_count = indices.len() / 3;
    for i in 0..tri_count {
        let t = (i * 17) % tri_count;
        // Not a permutation if gcd(17, tri_count) != 1, use a simple coprime or reverse blocks
        let _ = t;
    }
    // Reverse triangle order and interleave odds/evens
    for i in (0..tri_count).step_by(2).rev() {
        scrambled.extend_from_slice(&indices[i * 3..i * 3 + 3]);
    }
    for i in (1..tri_count).step_by(2) {
        scrambled.extend_from_slice(&indices[i * 3..i * 3 + 3]);
    }
    indices = scrambled;

    let base_stats = analyze::analyze_vertex_cache(&indices, vertex_count, 16, 0, 0).unwrap();
    let expected_tris = canonicalize_triangles(&indices);

    // Forsyth LRU
    let mut lru_out = vec![0u32; indices.len()];
    vcache::optimize_vertex_cache(&mut lru_out, &indices, vertex_count).unwrap();
    assert_eq!(canonicalize_triangles(&lru_out), expected_tris);

    let lru_stats = analyze::analyze_vertex_cache(&lru_out, vertex_count, 16, 0, 0).unwrap();
    assert!(
        lru_stats.acmr < base_stats.acmr,
        "Forsyth ACMR {} should be < baseline {}",
        lru_stats.acmr,
        base_stats.acmr
    );
    assert!(
        lru_stats.acmr < 0.75,
        "Forsyth ACMR {} too high",
        lru_stats.acmr
    );
    assert!(
        lru_stats.atvr < 1.5,
        "Forsyth ATVR {} too high",
        lru_stats.atvr
    );

    // Forsyth in-place matches out-of-place
    let mut lru_in_place = indices.clone();
    vcache::optimize_vertex_cache_in_place(&mut lru_in_place, vertex_count).unwrap();
    assert_eq!(lru_in_place, lru_out);

    // Strip-oriented Forsyth
    let mut strip_out = vec![0u32; indices.len()];
    vcache::optimize_vertex_cache_strip(&mut strip_out, &indices, vertex_count).unwrap();
    assert_eq!(canonicalize_triangles(&strip_out), expected_tris);
    let strip_stats = analyze::analyze_vertex_cache(&strip_out, vertex_count, 16, 0, 0).unwrap();
    assert!(strip_stats.acmr < base_stats.acmr);

    let mut strip_in_place = indices.clone();
    vcache::optimize_vertex_cache_strip_in_place(&mut strip_in_place, vertex_count).unwrap();
    assert_eq!(strip_in_place, strip_out);

    // Tipsify FIFO
    let mut fifo_out = vec![0u32; indices.len()];
    vcache::optimize_vertex_cache_fifo(&mut fifo_out, &indices, vertex_count, 16).unwrap();
    assert_eq!(canonicalize_triangles(&fifo_out), expected_tris);
    let fifo_stats = analyze::analyze_vertex_cache(&fifo_out, vertex_count, 16, 0, 0).unwrap();
    assert!(
        fifo_stats.acmr < base_stats.acmr,
        "Tipsify ACMR {} should be < baseline {}",
        fifo_stats.acmr,
        base_stats.acmr
    );
    assert!(
        fifo_stats.acmr < 0.85,
        "Tipsify ACMR {} too high",
        fifo_stats.acmr
    );

    let mut fifo_in_place = indices.clone();
    vcache::optimize_vertex_cache_fifo_in_place(&mut fifo_in_place, vertex_count, 16).unwrap();
    assert_eq!(fifo_in_place, fifo_out);

    // u16 support
    let indices_u16: Vec<u16> = indices.iter().map(|&i| i as u16).collect();
    let mut lru_u16 = vec![0u16; indices_u16.len()];
    vcache::optimize_vertex_cache(&mut lru_u16, &indices_u16, vertex_count).unwrap();
    let lru_u16_as_u32: Vec<u32> = lru_u16.iter().map(|&i| i as u32).collect();
    assert_eq!(lru_u16_as_u32, lru_out);
}

#[test]
fn overdraw_hard_soft_clusters_and_threshold() {
    // 4 stacked unit quads at z = 0.0, 0.25, 0.5, 0.75 facing +Z, ordered back-to-front
    // (centroid further from camera at +Z is z=0.0, closer is z=0.75).
    // With a camera looking from +Z (or centroid-based dot product), sorting should reduce overdraw
    // or at least preserve triangles and respect threshold.
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    for layer in 0..4 {
        let z = layer as f32 * 0.25;
        let base = (layer * 4) as u32;
        positions.push([0.0f32, 0.0, z]);
        positions.push([1.0, 0.0, z]);
        positions.push([1.0, 1.0, z]);
        positions.push([0.0, 1.0, z]);
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    let pos_view = PositionView::from_slice(&positions);

    let mut out_tight = vec![0u32; indices.len()];
    overdraw::optimize_overdraw(&mut out_tight, &indices, pos_view, 1.0).unwrap();
    assert_eq!(
        canonicalize_triangles(&out_tight),
        canonicalize_triangles(&indices)
    );

    let mut out_relaxed = vec![0u32; indices.len()];
    overdraw::optimize_overdraw(&mut out_relaxed, &indices, pos_view, 1.05).unwrap();
    assert_eq!(
        canonicalize_triangles(&out_relaxed),
        canonicalize_triangles(&indices)
    );

    let mut in_place = indices.clone();
    overdraw::optimize_overdraw_in_place(&mut in_place, pos_view, 1.05).unwrap();
    assert_eq!(in_place, out_relaxed);

    // Check ACMR stays within threshold
    let base_vc = analyze::analyze_vertex_cache(&indices, positions.len(), 16, 0, 0).unwrap();
    let opt_vc = analyze::analyze_vertex_cache(&out_relaxed, positions.len(), 16, 0, 0).unwrap();
    assert!(opt_vc.acmr <= base_vc.acmr * 1.05 + 1e-4);
}

#[test]
fn vfetch_remap_and_in_place() {
    // 6 vertices, but indices reference them in reverse/sparse order (vertex 2 is unused)
    let vertices: [[f32; 3]; 6] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [9.0, 9.0, 9.0], // unused
        [3.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [5.0, 0.0, 0.0],
    ];
    let orig_indices = [5u32, 3, 0, 4, 3, 1];
    let vbytes = bytemuck::cast_slice::<[f32; 3], u8>(&vertices);

    // 1. optimize_vertex_fetch_remap
    let mut remap = [0u32; 6];
    let unique = vfetch::optimize_vertex_fetch_remap(&mut remap, &orig_indices, 6).unwrap();
    assert_eq!(unique, 5);
    assert_eq!(remap[5], 0);
    assert_eq!(remap[3], 1);
    assert_eq!(remap[0], 2);
    assert_eq!(remap[4], 3);
    assert_eq!(remap[1], 4);
    assert_eq!(remap[2], u32::MAX);

    // 2. optimize_vertex_fetch (out-of-place)
    let mut dst_bytes = vec![0u8; unique * 12];
    let mut indices = orig_indices;
    let unique2 =
        vfetch::optimize_vertex_fetch(&mut dst_bytes, &mut indices, vbytes, 6, 12).unwrap();
    assert_eq!(unique2, 5);
    assert_eq!(indices, [0, 1, 2, 3, 1, 4]);
    let dst_verts: &[[f32; 3]] = bytemuck::cast_slice(&dst_bytes);
    assert_eq!(dst_verts[0], vertices[5]);
    assert_eq!(dst_verts[1], vertices[3]);
    assert_eq!(dst_verts[2], vertices[0]);
    assert_eq!(dst_verts[3], vertices[4]);
    assert_eq!(dst_verts[4], vertices[1]);

    // 3. optimize_vertex_fetch_in_place
    let mut inplace_bytes = vbytes.to_vec();
    let mut inplace_indices = orig_indices;
    let unique3 =
        vfetch::optimize_vertex_fetch_in_place(&mut inplace_indices, &mut inplace_bytes, 6, 12)
            .unwrap();
    assert_eq!(unique3, 5);
    assert_eq!(inplace_indices, indices);
    assert_eq!(&inplace_bytes[..unique * 12], &dst_bytes[..]);

    // Vertex fetch stats: 5 * 12 = 60 bytes fits in a single 64-byte cache line
    let vfs = analyze::analyze_vertex_fetch(&indices, unique, 12).unwrap();
    assert_eq!(vfs.bytes_fetched, 64);
    assert!((vfs.overfetch - (64.0 / 60.0)).abs() < 1e-5);
}

#[test]
fn stripify_unstripify_bounds_and_roundtrip() {
    let (positions, indices) = make_grid_mesh(8, 8);
    let vertex_count = positions.len();

    let mut vcache_indices = vec![0u32; indices.len()];
    vcache::optimize_vertex_cache(&mut vcache_indices, &indices, vertex_count).unwrap();

    // Bounds check
    let sbound = stripify::stripify_bound(vcache_indices.len());
    assert!(sbound >= vcache_indices.len() / 3 * 3);

    // Stripify with restart index
    let mut strip = vec![0u32; sbound];
    let slen = stripify::stripify(&mut strip, &vcache_indices, vertex_count, u32::MAX).unwrap();
    assert!(slen <= sbound);
    assert!(
        slen < vcache_indices.len(),
        "strip length {} should be < {}",
        slen,
        vcache_indices.len()
    );

    let ubound = stripify::unstripify_bound(slen);
    let mut roundtrip = vec![0u32; ubound];
    let ulen = stripify::unstripify(&mut roundtrip, &strip[..slen], u32::MAX).unwrap();
    assert_eq!(ulen, vcache_indices.len());
    assert_eq!(
        canonicalize_triangles(&roundtrip[..ulen]),
        canonicalize_triangles(&vcache_indices)
    );

    // Stripify with restart_index = 0 (degenerate stitching)
    let mut strip_deg = vec![0u32; sbound];
    let slen_deg = stripify::stripify(&mut strip_deg, &vcache_indices, vertex_count, 0).unwrap();
    assert!(slen_deg <= sbound);

    let ubound_deg = stripify::unstripify_bound(slen_deg);
    let mut roundtrip_deg = vec![0u32; ubound_deg];
    let ulen_deg = stripify::unstripify(&mut roundtrip_deg, &strip_deg[..slen_deg], 0).unwrap();
    // Degenerates are filtered out by unstripify
    assert_eq!(ulen_deg, vcache_indices.len());
    assert_eq!(
        canonicalize_triangles(&roundtrip_deg[..ulen_deg]),
        canonicalize_triangles(&vcache_indices)
    );
}

#[test]
fn analyze_overdraw_and_coverage_rasterizer() {
    // Two overlapping quads covering the full viewport [0,1]^2 at z=0 and z=1
    let positions: [[f32; 3]; 8] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let indices = [0u32, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
    let pos_view = PositionView::from_slice(&positions);

    let od = analyze::analyze_overdraw(&indices, pos_view).unwrap();
    assert!(od.pixels_covered > 0);
    assert!(od.pixels_shaded >= od.pixels_covered);
    // Two full-overlap quads -> overdraw ~ 2.0
    assert!(
        (od.overdraw - 2.0).abs() < 0.05,
        "expected overdraw ~2.0, got {}",
        od.overdraw
    );

    let cov = analyze::analyze_coverage(&indices, pos_view).unwrap();
    // From Z axis (index 2), unit square covers ~1.0 of viewport; from X and Y (thickness 1 in Z, 1 in X/Y), also ~1.0
    assert!(
        cov.coverage[2] > 0.95,
        "Z coverage {} too low",
        cov.coverage[2]
    );
    assert!((cov.extent - 1.0).abs() < 1e-4);
}
