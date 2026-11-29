use meshopt::{remap, topology, Error, PositionView, VertexStream};

#[test]
fn test_generate_vertex_remap_and_buffers() {
    // Vertices: 0 and 3 are identical; 1 is unique; 2 is unique; 4 is unreferenced.
    let vertices: [[f32; 3]; 5] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
        [9.0, 9.0, 9.0],
    ];
    let bytes = bytemuck::cast_slice(&vertices);
    let indices = [0u32, 1, 2, 3, 1, 2];

    let mut remap_table = [0u32; 5];
    let unique = remap::generate_vertex_remap(&mut remap_table, Some(&indices), bytes, 5, 12)
        .expect("generate_vertex_remap");
    assert_eq!(unique, 3);
    assert_eq!(remap_table, [0, 1, 2, 0, u32::MAX]);

    let mut remapped_vb = vec![0u8; unique * 12];
    remap::remap_vertex_buffer(&mut remapped_vb, bytes, 5, 12, &remap_table)
        .expect("remap_vertex_buffer");
    let expected_vb: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    assert_eq!(remapped_vb, bytemuck::cast_slice(&expected_vb));

    // In-place vertex remap
    let mut in_place_vb = bytes.to_vec();
    remap::remap_vertex_buffer_in_place(&mut in_place_vb, 5, 12, &remap_table)
        .expect("remap_vertex_buffer_in_place");
    assert_eq!(
        &in_place_vb[..unique * 12],
        bytemuck::cast_slice(&expected_vb)
    );

    // Index remap (out-of-place and in-place)
    let mut remapped_ib = [0u32; 6];
    remap::remap_index_buffer(&mut remapped_ib, Some(&indices), &remap_table)
        .expect("remap_index_buffer");
    assert_eq!(remapped_ib, [0, 1, 2, 0, 1, 2]);

    let mut in_place_ib = indices;
    remap::remap_index_buffer_in_place(&mut in_place_ib, &remap_table)
        .expect("remap_index_buffer_in_place");
    assert_eq!(in_place_ib, [0, 1, 2, 0, 1, 2]);

    // None indices for generate_vertex_remap & remap_index_buffer
    let mut seq_remap = [0u32; 5];
    let seq_unique = remap::generate_vertex_remap::<u32>(&mut seq_remap, None, bytes, 5, 12)
        .expect("generate_vertex_remap None");
    assert_eq!(seq_unique, 4);
    assert_eq!(seq_remap, [0, 1, 2, 0, 3]);

    let mut seq_ib = [0u16; 5];
    remap::remap_index_buffer(&mut seq_ib, None, &seq_remap).expect("remap_index_buffer None u16");
    assert_eq!(seq_ib, [0, 1, 2, 0, 3]);
}

#[test]
fn test_generate_vertex_remap_multi() {
    let pos: [[f32; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ];
    let uv: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.5, 0.5]];

    let streams = [
        VertexStream::new(bytemuck::cast_slice(&pos), 12, 12, 4).unwrap(),
        VertexStream::new(bytemuck::cast_slice(&uv), 8, 8, 4).unwrap(),
    ];
    let indices = [0u16, 1, 2, 3];
    let mut remap_table = [0u32; 4];

    let unique = remap::generate_vertex_remap_multi(&mut remap_table, Some(&indices), 4, &streams)
        .expect("generate_vertex_remap_multi");
    assert_eq!(unique, 3);
    assert_eq!(remap_table, [0, 1, 0, 2]);
}

#[test]
fn test_remap_custom() {
    // Ported from demo/tests.cpp: remapCustom
    let vb: [[f32; 3]; 6] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, -0.0, 1.0],
    ];
    let positions = PositionView::from_slice(&vb);
    let mut remap_table = [0u32; 6];

    let res = remap::generate_vertex_remap_custom::<u32, fn(u32, u32) -> bool>(
        &mut remap_table,
        None,
        positions,
        None,
    )
    .expect("generate_vertex_remap_custom None");
    assert_eq!(res, 4);
    assert_eq!(remap_table, [0, 1, 2, 3, 1, 3]);

    let res = remap::generate_vertex_remap_custom(
        &mut remap_table,
        None::<&[u32]>,
        positions,
        Some(|_, _| true),
    )
    .expect("generate_vertex_remap_custom true");
    assert_eq!(res, 4);
    assert_eq!(remap_table, [0, 1, 2, 3, 1, 3]);

    let res = remap::generate_vertex_remap_custom(
        &mut remap_table,
        None::<&[u32]>,
        positions,
        Some(|_, _| false),
    )
    .expect("generate_vertex_remap_custom false");
    assert_eq!(res, 6);
    assert_eq!(remap_table, [0, 1, 2, 3, 4, 5]);
}

#[test]
fn test_filter_triangles() {
    // Ported from demo/tests.cpp: filterTriangles
    // v0/v3 match fully; v0/v4 match on prefix only
    let vb: [[u32; 3]; 5] = [[1, 0, 10], [2, 0, 20], [3, 0, 30], [1, 1, 10], [1, 1, 99]];
    let vb_bytes = bytemuck::cast_slice(&vb);

    let ib: [u32; 15] = [
        0, 1, 2, //
        3, 1, 2, // dup of (0,1,2)
        4, 1, 2, // dup prefix
        2, 1, 0, // opposite winding of (0,1,2)
        0, 4, 1, // degen prefix
    ];

    // prefix only: vertex key is first 4 bytes, stride 12
    let mut sib = [0u32; 15];
    let slen =
        remap::filter_index_buffer(&mut sib, &ib, vb_bytes, 5, 4, 12).expect("filter_index_buffer");
    let expected_s = [0u32, 1, 2, 2, 1, 0];
    assert_eq!(slen, expected_s.len());
    assert_eq!(&sib[..slen], &expected_s);

    // in-place variant
    let mut sib_inplace = ib;
    let slen_inplace = remap::filter_index_buffer_in_place(&mut sib_inplace, vb_bytes, 5, 4, 12)
        .expect("filter_index_buffer_in_place");
    assert_eq!(slen_inplace, expected_s.len());
    assert_eq!(&sib_inplace[..slen_inplace], &expected_s);

    // prefix+suffix: vertex key is first 4 and last 4 bytes
    let streams = [
        VertexStream::new(vb_bytes, 4, 12, 5).unwrap(),
        VertexStream::new(&vb_bytes[8..], 4, 12, 5).unwrap(),
    ];
    let mut mib = [0u32; 15];
    let mlen = remap::filter_index_buffer_multi(&mut mib, &ib, 5, &streams)
        .expect("filter_index_buffer_multi");
    let expected_m = [0u32, 1, 2, 4, 1, 2, 2, 1, 0, 0, 4, 1];
    assert_eq!(mlen, expected_m.len());
    assert_eq!(&mib[..mlen], &expected_m);
}

#[test]
fn test_shadow_index_buffer_and_multi() {
    let vb: [[u32; 3]; 5] = [[1, 0, 10], [2, 0, 20], [3, 0, 30], [1, 1, 10], [1, 1, 99]];
    let vb_bytes = bytemuck::cast_slice(&vb);
    let ib: [u32; 6] = [0, 1, 2, 3, 4, 2];

    // Prefix only (first 4 bytes): 0, 3, 4 all have key 1 -> map to 0
    let mut shadow = [0u32; 6];
    remap::generate_shadow_index_buffer(&mut shadow, &ib, vb_bytes, 5, 4, 12)
        .expect("generate_shadow_index_buffer");
    assert_eq!(shadow, [0, 1, 2, 0, 0, 2]);

    // Multi (first 4 + last 4 bytes): 0 and 3 match (1, 10), 4 is distinct (1, 99)
    let streams = [
        VertexStream::new(vb_bytes, 4, 12, 5).unwrap(),
        VertexStream::new(&vb_bytes[8..], 4, 12, 5).unwrap(),
    ];
    let mut shadow_multi = [0u16; 6];
    let ib_u16: [u16; 6] = [0, 1, 2, 3, 4, 2];
    remap::generate_shadow_index_buffer_multi(&mut shadow_multi, &ib_u16, 5, &streams)
        .expect("generate_shadow_index_buffer_multi");
    assert_eq!(shadow_multi, [0, 1, 2, 0, 4, 2]);
}

#[test]
fn test_generate_position_remap() {
    let vb: [[f32; 3]; 6] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, -0.0, 1.0],
    ];
    let mut dst = [0u32; 6];
    remap::generate_position_remap(&mut dst, PositionView::from_slice(&vb))
        .expect("generate_position_remap");
    assert_eq!(dst, [0, 1, 2, 3, 1, 3]);
}

#[test]
fn test_adjacency() {
    // Ported from demo/tests.cpp: adjacency
    // 0 1/4
    // 2/5 3
    let vb: [[f32; 3]; 6] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let ib: [u32; 6] = [0, 1, 2, 5, 4, 3];
    let mut adjib = [0u32; 12];
    topology::generate_adjacency_index_buffer(&mut adjib, &ib, PositionView::from_slice(&vb))
        .expect("generate_adjacency_index_buffer");

    let expected: [u32; 12] = [
        // patch 0
        0, 0, 1, 3, 2, 2, //
        // patch 1
        5, 0, 4, 4, 3, 3,
    ];
    assert_eq!(adjib, expected);
}

#[test]
fn test_tessellation() {
    // Ported from demo/tests.cpp: tessellation
    let vb: [[f32; 3]; 6] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let ib: [u32; 6] = [0, 1, 2, 5, 4, 3];
    let mut tessib = [0u32; 24];
    topology::generate_tessellation_index_buffer(&mut tessib, &ib, PositionView::from_slice(&vb))
        .expect("generate_tessellation_index_buffer");

    let expected: [u32; 24] = [
        // patch 0
        0, 1, 2, 0, 1, 4, 5, 2, 0, 0, 1, 2, //
        // patch 1
        5, 4, 3, 2, 1, 4, 3, 3, 5, 2, 1, 3,
    ];
    assert_eq!(tessib, expected);
}

#[test]
fn test_provoking() {
    // Ported from demo/tests.cpp: provoking
    // 0 1 2
    // 3 4 5
    let ib: [u32; 15] = [
        0, 1, 3, //
        3, 1, 4, //
        1, 2, 4, //
        4, 2, 5, //
        0, 2, 4, //
    ];

    let mut pib = [0u32; 15];
    let mut pre = [0u32; 6 + 5];
    let res = topology::generate_provoking_index_buffer(&mut pib, &mut pre, &ib, 6)
        .expect("generate_provoking_index_buffer");

    let expected_ib: [u32; 15] = [
        0, 5, 1, //
        1, 4, 0, //
        2, 4, 1, //
        3, 4, 2, //
        4, 5, 2, //
    ];
    let expected_re: [u32; 6] = [3, 1, 2, 5, 4, 0];

    assert_eq!(res, 6);
    assert_eq!(pib, expected_ib);
    assert_eq!(&pre[..res], &expected_re);
}

#[test]
fn test_provoking_u16_overflow() {
    // 65536 triangles with 1 vertex -> reorder_offset == 65536, max index == 65535 (fits in u16).
    let tri_ok = (u16::MAX as usize) + 1;
    let ib_ok = vec![0u16; tri_ok * 3];
    let mut pib_ok = vec![0u16; tri_ok * 3];
    let mut pre_ok = vec![0u32; 1 + tri_ok];
    let res = topology::generate_provoking_index_buffer(&mut pib_ok, &mut pre_ok, &ib_ok, 1)
        .expect("65536 vertices (indices 0..=65535) fit in u16");
    assert_eq!(res, tri_ok);

    // 65537 triangles with 1 vertex -> newidx reaches 65536 > u16::MAX -> IndexOverflow.
    let tri_count = (u16::MAX as usize) + 2;
    let ib = vec![0u16; tri_count * 3];
    let mut pib = vec![0u16; tri_count * 3];
    let mut pre = vec![0u32; 1 + tri_count];

    let err = topology::generate_provoking_index_buffer(&mut pib, &mut pre, &ib, 1)
        .expect_err("expected IndexOverflow when newidx exceeds u16::MAX");
    assert_eq!(err, Error::IndexOverflow);
}
