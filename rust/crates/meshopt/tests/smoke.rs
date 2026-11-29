//! Phase 0 end-to-end smoke test suite (expected RED with `not yet implemented` until modules are implemented).

use meshopt::{
    cluster, clusterlod, codec, omm, overdraw, quant, remap, simplify, tangent, vcache, vfetch,
    PositionView, VERSION,
};

#[test]
fn smoke_version_and_quant() {
    assert_eq!(VERSION, 1030);
    let h = quant::quantize_half(1.5);
    let f = quant::dequantize_half(h);
    assert!((f - 1.5).abs() < 1e-3);
    assert_eq!(quant::quantize_unorm(0.5, 8), 128);
    assert_eq!(quant::quantize_snorm(-0.5, 8), -64);
    let _exp = quant::compute_position_exponent([0.0; 3], [1.0; 3], -10, 16);
}

#[test]
fn smoke_remap_and_gpu_pipeline() {
    let positions = [
        [0.0f32, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
    ];
    let indices = [0u32, 1, 2, 3, 1, 2];
    let mut remap_table = [0u32; 4];
    let unique = remap::generate_vertex_remap(
        &mut remap_table,
        Some(&indices),
        bytemuck::cast_slice(&positions),
        4,
        12,
    )
    .unwrap();
    let mut remapped_indices = [0u32; 6];
    remap::remap_index_buffer(&mut remapped_indices, Some(&indices), &remap_table).unwrap();

    let mut vcache_indices = [0u32; 6];
    vcache::optimize_vertex_cache(&mut vcache_indices, &remapped_indices, unique).unwrap();

    let pos_view = PositionView::from_slice(&positions[..unique]);
    let mut overdraw_indices = [0u32; 6];
    overdraw::optimize_overdraw(&mut overdraw_indices, &vcache_indices, pos_view, 1.05).unwrap();

    let mut fetch_remap = [0u32; 4];
    let _ =
        vfetch::optimize_vertex_fetch_remap(&mut fetch_remap, &overdraw_indices, unique).unwrap();
}

#[test]
fn smoke_codec_roundtrip() {
    let vertices = [0u8; 64];
    let bound = codec::vertex::encode_vertex_buffer_bound(4, 16);
    let mut encoded = vec![0u8; bound];
    let written = codec::vertex::encode_vertex_buffer(&mut encoded, &vertices, 4, 16).unwrap();
    let mut decoded = [0u8; 64];
    codec::vertex::decode_vertex_buffer(&mut decoded, 4, 16, &encoded[..written]).unwrap();
    assert_eq!(decoded, vertices);

    let indices = [0u32, 1, 2];
    let ibound = codec::index::encode_index_buffer_bound(3, 3);
    let mut ibuf = vec![0u8; ibound];
    let iwritten = codec::index::encode_index_buffer(&mut ibuf, &indices).unwrap();
    let mut idecoded = [0u32; 3];
    codec::index::decode_index_buffer(&mut idecoded, &ibuf[..iwritten]).unwrap();
    assert_eq!(idecoded, indices);
}

#[test]
fn smoke_simplify_and_meshlets() {
    let positions = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let indices = [0u32, 1, 2];
    let pos_view = PositionView::from_slice(&positions);

    let mut simplified = [0u32; 3];
    let _count = simplify::simplify(
        &mut simplified,
        &indices,
        pos_view,
        3,
        0.01,
        simplify::SimplifyOptions::empty(),
        None,
    )
    .unwrap();

    let max_meshlets = cluster::build_meshlets_bound(3, 64, 124);
    let mut meshlets = vec![cluster::Meshlet::default(); max_meshlets];
    let mut meshlet_vertices = vec![0u32; 3];
    let mut meshlet_triangles = vec![0u8; 3];
    let _mcount = cluster::build_meshlets(
        &mut meshlets,
        &mut meshlet_vertices,
        &mut meshlet_triangles,
        &indices,
        pos_view,
        64,
        124,
        0.0,
    )
    .unwrap();
}

#[test]
fn smoke_omm_and_tangents() {
    let entry_size = omm::opacity_map_entry_size(2, 2).unwrap();
    let mut omm_buf = vec![0u8; entry_size];
    let tex = [255u8; 16];
    omm::opacity_map_rasterize(
        &mut omm_buf,
        2,
        2,
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        &tex,
        1,
        4,
        4,
        4,
    )
    .unwrap();

    let positions = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let normals = [[0.0f32, 0.0, 1.0]; 3];
    let uvs = [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let mut tangents_out = [0.0f32; 12];
    tangent::generate_tangents::<u32>(
        &mut tangents_out,
        None,
        PositionView::from_slice(&positions),
        bytemuck::cast_slice(&normals),
        12,
        bytemuck::cast_slice(&uvs),
        8,
        tangent::TangentOptions::empty(),
    )
    .unwrap();
}

#[test]
fn smoke_clusterlod_dag() {
    let config = clusterlod::Config::default_raster(64);
    let positions = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let indices = [0u32, 1, 2];
    let mesh = clusterlod::Mesh {
        indices: &indices,
        positions: PositionView::from_slice(&positions),
        attributes: None,
        vertex_lock: None,
        attribute_weights: &[],
        attribute_protect_mask: 0,
    };
    let mut groups = Vec::new();
    clusterlod::build(config, mesh, |group, _clusters| {
        let id = groups.len() as i32;
        groups.push(group);
        id
    })
    .unwrap();
}
