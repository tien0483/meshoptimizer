#![allow(clippy::approx_constant, clippy::excessive_precision)]

use bytemuck::{cast_slice, cast_slice_mut, Pod, Zeroable};
use meshopt::codec::filter::{
    decode_filter_color, decode_filter_exp, decode_filter_oct, decode_filter_quat,
    encode_filter_color, encode_filter_exp, encode_filter_exp_in_place, encode_filter_oct,
    encode_filter_quat, EncodeExpMode,
};
use meshopt::codec::index::decode_index_version;
use meshopt::codec::vertex::{
    decode_vertex_buffer, decode_vertex_version, encode_vertex_buffer_bound,
    encode_vertex_buffer_level,
};
use meshopt::codec::{CodecError, EncodeVersion, EncodeVertexOptions};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
struct Pv {
    px: u16,
    py: u16,
    pz: u16,
    nu: u8,
    nv: u8,
    tx: u16,
    ty: u16,
}

const VERTEX_BUFFER: [Pv; 4] = [
    Pv {
        px: 0,
        py: 0,
        pz: 0,
        nu: 0,
        nv: 0,
        tx: 0,
        ty: 0,
    },
    Pv {
        px: 300,
        py: 0,
        pz: 0,
        nu: 0,
        nv: 0,
        tx: 500,
        ty: 0,
    },
    Pv {
        px: 0,
        py: 300,
        pz: 0,
        nu: 0,
        nv: 0,
        tx: 0,
        ty: 500,
    },
    Pv {
        px: 300,
        py: 300,
        pz: 0,
        nu: 0,
        nv: 0,
        tx: 500,
        ty: 500,
    },
];

const VERTEX_DATA_V0: [u8; 85] = [
    0xa0, 0x01, 0x3f, 0x00, 0x00, 0x00, 0x58, 0x57, 0x58, 0x01, 0x26, 0x00, 0x00, 0x00, 0x01, 0x0c,
    0x00, 0x00, 0x00, 0x58, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x3f, 0x00,
    0x00, 0x00, 0x17, 0x18, 0x17, 0x01, 0x26, 0x00, 0x00, 0x00, 0x01, 0x0c, 0x00, 0x00, 0x00, 0x17,
    0x01, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00,
];

const VERTEX_DATA_V1: [u8; 44] = [
    0xa1, 0xee, 0xaa, 0xee, 0x00, 0x4b, 0x4b, 0x4b, 0x00, 0x00, 0x4b, 0x00, 0x00, 0x7d, 0x7d, 0x7d,
    0x00, 0x00, 0x7d, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x62, 0x00, 0x62,
];

const VERTEX_DATA_V1_CUSTOM: [u8; 103] = [
    0xa1, 0xd4, 0x94, 0xd4, 0x01, 0x0e, 0x00, 0x58, 0x57, 0x58, 0x02, 0x02, 0x12, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x58, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x0e, 0x00, 0x7d, 0x7d, 0x7d, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7d, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x62,
];

fn encode_with_version(
    vertices: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    level: u8,
    version: EncodeVersion,
) -> Vec<u8> {
    let mut buffer = vec![0u8; encode_vertex_buffer_bound(vertex_count, vertex_size)];
    let size = encode_vertex_buffer_level(
        &mut buffer,
        vertices,
        vertex_count,
        vertex_size,
        EncodeVertexOptions { level, version },
    )
    .unwrap();
    buffer.truncate(size);
    buffer
}

#[test]
fn decode_vertex_v0() {
    let mut decoded = [Pv::zeroed(); 4];
    assert_eq!(
        decode_vertex_buffer(
            cast_slice_mut(&mut decoded),
            4,
            core::mem::size_of::<Pv>(),
            &VERTEX_DATA_V0
        ),
        Ok(())
    );
    assert_eq!(decoded, VERTEX_BUFFER);
}

#[test]
fn decode_vertex_v0_more() {
    let expected: [u8; 64] = [
        0, 0, 0, 0, 0, 1, 2, 8, 0, 2, 4, 16, 0, 3, 6, 24, 0, 4, 8, 32, 0, 5, 10, 40, 0, 6, 12, 48,
        0, 7, 14, 56, 0, 8, 16, 64, 0, 9, 18, 72, 0, 10, 20, 80, 0, 11, 22, 88, 0, 12, 24, 96, 0,
        13, 26, 104, 0, 14, 28, 112, 0, 15, 30, 120,
    ];
    let input: [u8; 65] = [
        0xa0, 0x00, 0x01, 0x2a, 0xaa, 0xaa, 0xaa, 0x02, 0x04, 0x44, 0x44, 0x44, 0x44, 0x44, 0x44,
        0x44, 0x03, 0x00, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
        0x10, 0x10, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00,
    ];

    let mut decoded = [0u8; 64];
    assert_eq!(decode_vertex_buffer(&mut decoded, 16, 4, &input), Ok(()));
    assert_eq!(decoded, expected);
}

#[test]
fn decode_vertex_v0_mode2() {
    let expected: [u8; 64] = [
        0, 0, 0, 0, 4, 5, 6, 7, 8, 10, 12, 14, 12, 15, 18, 21, 16, 20, 24, 28, 20, 25, 30, 35, 24,
        30, 36, 42, 28, 35, 42, 49, 32, 40, 48, 56, 36, 45, 54, 63, 40, 50, 60, 70, 44, 55, 66, 77,
        48, 60, 72, 84, 52, 65, 78, 91, 56, 70, 84, 98, 60, 75, 90, 105,
    ];
    let input: [u8; 69] = [
        0xa0, 0x02, 0x08, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x02, 0x0a, 0xaa, 0xaa, 0xaa,
        0xaa, 0xaa, 0xaa, 0xaa, 0x02, 0x0c, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x02, 0x0e,
        0xee, 0xee, 0xee, 0xee, 0xee, 0xee, 0xee, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ];

    let mut decoded = [0u8; 64];
    assert_eq!(decode_vertex_buffer(&mut decoded, 16, 4, &input), Ok(()));
    assert_eq!(decoded, expected);
}

#[test]
fn decode_vertex_v1() {
    let mut decoded = [Pv::zeroed(); 4];
    assert_eq!(
        decode_vertex_buffer(
            cast_slice_mut(&mut decoded),
            4,
            core::mem::size_of::<Pv>(),
            &VERTEX_DATA_V1
        ),
        Ok(())
    );
    assert_eq!(decoded, VERTEX_BUFFER);
}

#[test]
fn decode_vertex_v1_custom() {
    let mut decoded = [Pv::zeroed(); 4];
    assert_eq!(
        decode_vertex_buffer(
            cast_slice_mut(&mut decoded),
            4,
            core::mem::size_of::<Pv>(),
            &VERTEX_DATA_V1_CUSTOM
        ),
        Ok(())
    );
    assert_eq!(decoded, VERTEX_BUFFER);
}

#[test]
fn decode_vertex_v1_deltas() {
    let expected: [u16; 64] = [
        248, 248, 240, 240, 249, 250, 243, 244, 250, 252, 246, 248, 251, 254, 249, 252, 252, 256,
        252, 256, 253, 258, 255, 260, 254, 260, 258, 264, 255, 262, 261, 268, 256, 264, 264, 272,
        257, 262, 267, 268, 258, 260, 270, 264, 259, 258, 273, 260, 260, 256, 276, 256, 261, 254,
        279, 252, 262, 252, 282, 248, 263, 250, 285, 244,
    ];
    let input: [u8; 59] = [
        0xa1, 0x99, 0x99, 0x01, 0x2a, 0xaa, 0xaa, 0xaa, 0x02, 0x04, 0x44, 0x44, 0x44, 0x43, 0x33,
        0x33, 0x33, 0x02, 0x06, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x02, 0x08, 0x88, 0x88,
        0x88, 0x87, 0x77, 0x77, 0x77, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0xf8, 0x00, 0xf8, 0x00, 0xf0, 0x00, 0xf0, 0x00, 0x01, 0x01,
    ];

    let mut decoded = [0u16; 64];
    assert_eq!(
        decode_vertex_buffer(cast_slice_mut(&mut decoded), 16, 8, &input),
        Ok(())
    );
    assert_eq!(decoded, expected);
}

#[test]
fn decode_vertex_v1_bit_xor_rotate() {
    // Review Focus #3: pins C++ left-rotation `(v << r) | (v >> ((32 - r) & 31))`
    // in Channel 2 XOR-rotate decoding (distinct from the JS reference decoder right-rotate bug).
    let encoded: [u8; 61] = [
        0xa1, 0xab, 0xab, 0xfa, 0xff, 0x00, 0x02, 0x02, 0x02, 0x00, 0xa5, 0xc2, 0x3a, 0x00, 0xab,
        0xf9, 0x57, 0x00, 0x95, 0x42, 0x85, 0x00, 0xdd, 0xca, 0x6d, 0x00, 0xac, 0x1a, 0x50, 0x00,
        0x5c, 0x99, 0xfe, 0x00, 0x4d, 0x0c, 0x39, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x70, 0x00, 0x00, 0x00, 0x00, 0x80, 0x07, 0x0c, 0x22, 0x26, 0x3b, 0x86, 0x00, 0x00, 0x12,
        0x00,
    ];
    let expected: [u32; 16] = [
        0, 112, 201818112, 2252023330, 1, 29, 1188167680, 1600748723, 2, 126, 1739489280,
        1696368920, 3, 155, 621084672, 1218163169,
    ];

    let mut decoded = [0u32; 16];
    assert_eq!(
        decode_vertex_buffer(cast_slice_mut(&mut decoded), 4, 16, &encoded),
        Ok(())
    );
    assert_eq!(decoded, expected);
}

#[test]
fn vertex_codec_version_sweep_all_12_tests() {
    let pv_size = core::mem::size_of::<Pv>();
    let pv_bytes: &[u8] = cast_slice(&VERTEX_BUFFER);

    for version in [EncodeVersion::V0, EncodeVersion::V1] {
        // 1. encodeVertexMemorySafe
        let buffer = encode_with_version(pv_bytes, 4, pv_size, 2, version);
        for i in 0..=buffer.len() {
            let mut shortbuffer = vec![0u8; i];
            let res = encode_vertex_buffer_level(
                &mut shortbuffer,
                pv_bytes,
                4,
                pv_size,
                EncodeVertexOptions { level: 2, version },
            );
            if i == buffer.len() {
                assert_eq!(res, Ok(buffer.len()));
            } else {
                assert_eq!(res, Err(CodecError::InvalidArguments));
            }
        }

        // 2. decodeVertexMemorySafe
        let mut decoded_pv = [Pv::zeroed(); 4];
        for i in 0..=buffer.len() {
            let res =
                decode_vertex_buffer(cast_slice_mut(&mut decoded_pv), 4, pv_size, &buffer[..i]);
            if i == buffer.len() {
                assert_eq!(res, Ok(()));
                assert_eq!(decoded_pv, VERTEX_BUFFER);
            } else {
                let err = res.unwrap_err();
                assert!(matches!(
                    err,
                    CodecError::CorruptStream | CodecError::TrailingBytes
                ));
                assert!((err as i32) < 0);
            }
        }

        // 3. decodeVertexRejectExtraBytes
        let mut largebuffer = buffer.clone();
        largebuffer.push(0);
        let err = decode_vertex_buffer(cast_slice_mut(&mut decoded_pv), 4, pv_size, &largebuffer)
            .unwrap_err();
        assert_eq!(err, CodecError::TrailingBytes);
        assert_eq!(err as i32, -3);

        // 4. decodeVertexRejectMalformedHeaders
        let mut brokenbuffer = buffer.clone();
        brokenbuffer[0] = 0;
        let err = decode_vertex_buffer(cast_slice_mut(&mut decoded_pv), 4, pv_size, &brokenbuffer)
            .unwrap_err();
        assert_eq!(err, CodecError::InvalidHeader);
        assert_eq!(err as i32, -1);

        // 5. decodeVertexBitGroups
        let mut bg_data = [0u8; 16 * 4];
        for i in 0..16 {
            bg_data[i * 4] = 0;
            bg_data[i * 4 + 1] = i as u8;
            bg_data[i * 4 + 2] = (i * 2) as u8;
            bg_data[i * 4 + 3] = (i * 8) as u8;
        }
        let bg_enc = encode_with_version(&bg_data, 16, 4, 2, version);
        let mut bg_dec = [0u8; 16 * 4];
        assert_eq!(decode_vertex_buffer(&mut bg_dec, 16, 4, &bg_enc), Ok(()));
        assert_eq!(bg_dec, bg_data);

        // 6. decodeVertexBitGroupSentinels
        let mut bgs_data = [0u8; 16 * 4];
        for i in 0..16 {
            if i == 7 || i == 13 {
                bgs_data[i * 4..i * 4 + 4].fill(42);
            } else {
                bgs_data[i * 4] = 0;
                bgs_data[i * 4 + 1] = i as u8;
                bgs_data[i * 4 + 2] = (i * 2) as u8;
                bgs_data[i * 4 + 3] = (i * 8) as u8;
            }
        }
        let bgs_enc = encode_with_version(&bgs_data, 16, 4, 2, version);
        let mut bgs_dec = [0u8; 16 * 4];
        assert_eq!(decode_vertex_buffer(&mut bgs_dec, 16, 4, &bgs_enc), Ok(()));
        assert_eq!(bgs_dec, bgs_data);

        // 7. decodeVertexBitGroupSentinelCount
        let expected_sc: [u8; 13 * 4] = [
            0xff, 0, 0, 0, 0xfe, 0, 0, 0, 0xfd, 0, 0, 0, 0xfd, 0, 0, 0, 0xfd, 0, 0, 0, 0xfc, 0, 0,
            0, 0xfb, 0, 0, 0, 0xfb, 0, 0, 0, 0xfa, 0, 0, 0, 0xfa, 0, 0, 0, 0xf9, 0, 0, 0, 0xf9, 0,
            0, 0, 0xf8, 0, 0, 0,
        ];
        let input_sc: [u8; 40] = [
            0xa1, 0xa9, 0x01, 0xfc, 0x3c, 0xcc, 0xcc, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
            0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        ];
        let mut dec_sc = [0u8; 13 * 4];
        assert_eq!(decode_vertex_buffer(&mut dec_sc, 13, 4, &input_sc), Ok(()));
        assert_eq!(dec_sc, expected_sc);

        // 8. decodeVertexDeltas
        let mut delta_data = [0u16; 16 * 4];
        for i in 0..16 {
            let tri = if i < 8 { i } else { 16 - i };
            delta_data[i * 4] = (0xf8 + i) as u16;
            delta_data[i * 4 + 1] = (0xf8 + tri * 2) as u16;
            delta_data[i * 4 + 2] = (0xf0 + i * 3) as u16;
            delta_data[i * 4 + 3] = (0xf0 + tri * 4) as u16;
        }
        let delta_enc = encode_with_version(cast_slice(&delta_data), 16, 8, 2, version);
        let mut delta_dec = [0u16; 16 * 4];
        assert_eq!(
            decode_vertex_buffer(cast_slice_mut(&mut delta_dec), 16, 8, &delta_enc),
            Ok(())
        );
        assert_eq!(delta_dec, delta_data);

        // 9. decodeVertexBitXor
        let mut xor_data = [0u32; 16 * 4];
        for i in 0..16u32 {
            xor_data[(i * 4) as usize] = i;
            xor_data[(i * 4 + 1) as usize] = i << 2;
            xor_data[(i * 4 + 2) as usize] = i << 15;
            xor_data[(i * 4 + 3) as usize] = i << 28;
        }
        let xor_enc = encode_with_version(cast_slice(&xor_data), 16, 16, 3, version);
        let mut xor_dec = [0u32; 16 * 4];
        assert_eq!(
            decode_vertex_buffer(cast_slice_mut(&mut xor_dec), 16, 16, &xor_enc),
            Ok(())
        );
        assert_eq!(xor_dec, xor_data);

        // 10. decodeVertexLarge
        let mut large_data = [0u8; 128 * 4];
        for i in 0..128 {
            large_data[i * 4] = 0;
            large_data[i * 4 + 1] = i as u8;
            large_data[i * 4 + 2] = (i * 2) as u8;
            large_data[i * 4 + 3] = (i * 8) as u8;
        }
        let large_enc = encode_with_version(&large_data, 128, 4, 2, version);
        let mut large_dec = [0u8; 128 * 4];
        assert_eq!(
            decode_vertex_buffer(&mut large_dec, 128, 4, &large_enc),
            Ok(())
        );
        assert_eq!(large_dec, large_data);

        // 11. decodeVertexSmall
        let mut small_data = [0u8; 13 * 4];
        for i in 0..13 {
            small_data[i * 4] = 0;
            small_data[i * 4 + 1] = i as u8;
            small_data[i * 4 + 2] = (i * 2) as u8;
            small_data[i * 4 + 3] = (i * 8) as u8;
        }
        let small_enc = encode_with_version(&small_data, 13, 4, 2, version);
        let mut small_dec = [0u8; 13 * 4];
        assert_eq!(
            decode_vertex_buffer(&mut small_dec, 13, 4, &small_enc),
            Ok(())
        );
        assert_eq!(small_dec, small_data);

        // 12. encodeVertexEmpty
        let empty_enc = encode_with_version(&[], 0, 16, 2, version);
        assert_eq!(decode_vertex_buffer(&mut [], 0, 16, &empty_enc), Ok(()));
    }
}

#[test]
fn decode_version_cases() {
    assert_eq!(decode_vertex_version(b"\xa0"), Ok(EncodeVersion::V0));
    assert_eq!(decode_vertex_version(b"\xa1"), Ok(EncodeVersion::V1));
    assert_eq!(decode_vertex_version(b"\xa1hello"), Ok(EncodeVersion::V1));

    assert_eq!(decode_vertex_version(b""), Err(CodecError::InvalidHeader));
    assert_eq!(
        decode_vertex_version(b"\xa7"),
        Err(CodecError::InvalidHeader)
    );
    assert_eq!(
        decode_vertex_version(b"\xb1"),
        Err(CodecError::InvalidHeader)
    );

    assert_eq!(decode_index_version(b"\xe0"), Ok(EncodeVersion::V0));
    assert_eq!(decode_index_version(b"\xd1"), Ok(EncodeVersion::V1));
    assert_eq!(decode_index_version(b"\xe1hello"), Ok(EncodeVersion::V1));

    assert_eq!(decode_index_version(b""), Err(CodecError::InvalidHeader));
    assert_eq!(
        decode_index_version(b"\xa7"),
        Err(CodecError::InvalidHeader)
    );
    assert_eq!(
        decode_index_version(b"\xa1"),
        Err(CodecError::InvalidHeader)
    );
}

#[test]
fn decode_filter_oct8_aligned_and_tail() {
    let data: [u8; 16] = [
        0, 1, 127, 0, 0, 187, 127, 1, 255, 1, 127, 0, 14, 130, 127, 1,
    ];
    let expected: [u8; 16] = [0, 1, 127, 0, 0, 159, 82, 1, 255, 1, 127, 0, 1, 130, 241, 1];

    let mut full = data;
    assert_eq!(decode_filter_oct(&mut full, 4, 4), Ok(()));
    assert_eq!(full, expected);

    let mut tail = [0u8; 12];
    tail.copy_from_slice(&data[..12]);
    assert_eq!(decode_filter_oct(&mut tail, 3, 4), Ok(()));
    assert_eq!(tail, expected[..12]);
}

#[test]
fn decode_filter_oct12_aligned_and_tail() {
    let data: [u16; 16] = [
        0, 1, 2047, 0, 0, 1870, 2047, 1, 2017, 1, 2047, 0, 14, 1300, 2047, 1,
    ];
    let expected: [u16; 16] = [
        0, 16, 32767, 0, 0, 32621, 3088, 1, 32764, 16, 471, 0, 307, 28541, 16093, 1,
    ];

    let mut full = data;
    assert_eq!(decode_filter_oct(cast_slice_mut(&mut full), 4, 8), Ok(()));
    assert_eq!(full, expected);

    let mut tail = [0u16; 12];
    tail.copy_from_slice(&data[..12]);
    assert_eq!(decode_filter_oct(cast_slice_mut(&mut tail), 3, 8), Ok(()));
    assert_eq!(tail, expected[..12]);
}

#[test]
fn decode_filter_quat12_aligned_and_tail() {
    let data: [u16; 16] = [
        0, 1, 0, 0x7fc, 0, 1870, 0, 0x7fd, 2017, 1, 0, 0x7fe, 14, 1300, 0, 0x7ff,
    ];
    let expected: [u16; 16] = [
        32767, 0, 11, 0, 0, 25013, 0, 21166, 11, 0, 23504, 22830, 158, 14715, 0, 29277,
    ];

    let mut full = data;
    assert_eq!(decode_filter_quat(cast_slice_mut(&mut full), 4, 8), Ok(()));
    assert_eq!(full, expected);

    let mut tail = [0u16; 12];
    tail.copy_from_slice(&data[..12]);
    assert_eq!(decode_filter_quat(cast_slice_mut(&mut tail), 3, 8), Ok(()));
    assert_eq!(tail, expected[..12]);
}

#[test]
fn decode_filter_exp_aligned_and_tail() {
    let data: [u32; 4] = [0, 0xff000003, 0x02fffff7, 0xfe7fffff];
    let expected: [u32; 4] = [0, 0x3fc00000, 0xc2100000, 0x49fffffe];

    let mut full = data;
    assert_eq!(decode_filter_exp(cast_slice_mut(&mut full), 4, 4), Ok(()));
    assert_eq!(full, expected);

    let mut tail = [0u32; 3];
    tail.copy_from_slice(&data[..3]);
    assert_eq!(decode_filter_exp(cast_slice_mut(&mut tail), 3, 4), Ok(()));
    assert_eq!(tail, expected[..3]);
}

#[test]
fn encode_filter_oct8_aligned_and_tail() {
    let data: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.7071068, 0.0, 0.707168, 1.0, -0.7071068, 0.0,
        -0.707168, 1.0,
    ];
    let expected: [u8; 16] = [
        0x7f, 0, 0x7f, 0, 0, 0x81, 0x7f, 0, 0x3f, 0, 0x7f, 0x7f, 0x81, 0x40, 0x7f, 0x7f,
    ];

    for count in [4usize, 3usize] {
        let mut encoded = vec![0u8; count * 4];
        assert_eq!(
            encode_filter_oct(&mut encoded, count, 4, 8, &data[..count * 4]),
            Ok(())
        );
        assert_eq!(encoded, expected[..count * 4]);

        assert_eq!(decode_filter_oct(&mut encoded, count, 4), Ok(()));
        for (i, &b) in encoded.iter().enumerate() {
            let s = (b as i8) as f32 / 127.0;
            assert!((s - data[i]).abs() < 1e-2);
        }
    }
}

#[test]
fn encode_filter_oct12_aligned_and_tail() {
    let data: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.7071068, 0.0, 0.707168, 1.0, -0.7071068, 0.0,
        -0.707168, 1.0,
    ];
    let expected: [u16; 16] = [
        0x7ff, 0, 0x7ff, 0, 0x0, 0xf801, 0x7ff, 0, 0x3ff, 0, 0x7ff, 0x7fff, 0xf801, 0x400, 0x7ff,
        0x7fff,
    ];

    for count in [4usize, 3usize] {
        let mut encoded = vec![0u16; count * 4];
        assert_eq!(
            encode_filter_oct(
                cast_slice_mut(&mut encoded),
                count,
                8,
                12,
                &data[..count * 4]
            ),
            Ok(())
        );
        assert_eq!(encoded, expected[..count * 4]);

        assert_eq!(
            decode_filter_oct(cast_slice_mut(&mut encoded), count, 8),
            Ok(())
        );
        for (i, &w) in encoded.iter().enumerate() {
            let s = (w as i16) as f32 / 32767.0;
            assert!((s - data[i]).abs() < 1e-3);
        }
    }
}

#[test]
fn encode_filter_quat12_aligned_and_tail() {
    let data: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.7071068, 0.0, 0.0, 0.707168, -0.7071068, 0.0,
        0.0, -0.707168,
    ];
    let expected: [u16; 16] = [
        0, 0, 0, 0x7fc, 0, 0, 0, 0x7fd, 0x7ff, 0, 0, 0x7ff, 0x7ff, 0, 0, 0x7ff,
    ];

    for count in [4usize, 3usize] {
        let mut encoded = vec![0u16; count * 4];
        assert_eq!(
            encode_filter_quat(
                cast_slice_mut(&mut encoded),
                count,
                8,
                12,
                &data[..count * 4]
            ),
            Ok(())
        );
        assert_eq!(encoded, expected[..count * 4]);

        assert_eq!(
            decode_filter_quat(cast_slice_mut(&mut encoded), count, 8),
            Ok(())
        );
        for i in 0..count {
            let dx = (encoded[i * 4] as i16) as f32 / 32767.0;
            let dy = (encoded[i * 4 + 1] as i16) as f32 / 32767.0;
            let dz = (encoded[i * 4 + 2] as i16) as f32 / 32767.0;
            let dw = (encoded[i * 4 + 3] as i16) as f32 / 32767.0;

            let dp = data[i * 4] * dx
                + data[i * 4 + 1] * dy
                + data[i * 4 + 2] * dz
                + data[i * 4 + 3] * dw;
            assert!((dp.abs() - 1.0).abs() < 1e-4);
        }
    }
}

#[test]
fn encode_filter_exp_modes_and_tail() {
    let data: [f32; 4] = [1.0, -23.4, -0.1, 11.0];
    let expected1: [u32; 4] = [0xf3002000, 0xf7ffd133, 0xefffcccd, 0xf6002c00];
    let expected2: [u32; 4] = [0xf7000200, 0xf7ffd133, 0xf6ffff9a, 0xf6002c00];
    let expected3: [u32; 4] = [0xf3002000, 0xf7ffd133, 0xf3fffccd, 0xf7001600];

    for (mode, expected) in [
        (EncodeExpMode::Separate, expected1),
        (EncodeExpMode::SharedVector, expected2),
        (EncodeExpMode::SharedComponent, expected3),
    ] {
        let mut encoded = [0u32; 4];
        assert_eq!(
            encode_filter_exp(cast_slice_mut(&mut encoded), 2, 8, 15, &data, mode),
            Ok(())
        );
        assert_eq!(encoded, expected);

        assert_eq!(
            decode_filter_exp(cast_slice_mut(&mut encoded), 2, 8),
            Ok(())
        );
        let decoded: &[f32] = cast_slice(&encoded);
        for i in 0..4 {
            assert!((decoded[i] - data[i]).abs() < 1e-3);
        }
    }

    // Also verify count=4 and tail-unaligned count=3 at stride=4
    for count in [4usize, 3usize] {
        for mode in [
            EncodeExpMode::Separate,
            EncodeExpMode::SharedVector,
            EncodeExpMode::SharedComponent,
            EncodeExpMode::Clamped,
        ] {
            let mut encoded = vec![0u32; count];
            assert_eq!(
                encode_filter_exp(
                    cast_slice_mut(&mut encoded),
                    count,
                    4,
                    15,
                    &data[..count],
                    mode
                ),
                Ok(())
            );
            assert_eq!(
                decode_filter_exp(cast_slice_mut(&mut encoded), count, 4),
                Ok(())
            );
            let decoded: &[f32] = cast_slice(&encoded);
            for i in 0..count {
                assert!((decoded[i] - data[i]).abs() < 1e-3);
            }
        }
    }
}

#[test]
fn encode_filter_exp_zero() {
    let data: [f32; 4] = [0.0, -0.0, 1.1754944e-38, -1.1754944e-38];
    let expected: [u32; 4] = [0xf2000000, 0xf2000000, 0x8e000000, 0x8e000000];

    for count in [4usize, 3usize] {
        let mut encoded = vec![0u32; count];
        assert_eq!(
            encode_filter_exp(
                cast_slice_mut(&mut encoded),
                count,
                4,
                15,
                &data[..count],
                EncodeExpMode::Separate
            ),
            Ok(())
        );
        assert_eq!(encoded, expected[..count]);

        assert_eq!(
            decode_filter_exp(cast_slice_mut(&mut encoded), count, 4),
            Ok(())
        );
        let decoded: &[f32] = cast_slice(&encoded);
        for &v in decoded {
            assert_eq!(v, 0.0);
        }
    }
}

#[test]
fn encode_filter_exp_overflow() {
    let data: [f32; 4] = [0.99999994, -0.99999994, 255.99998, 1.0];
    let expected: [u32; 4] = [0xe97fffff, 0xe9800000, 0xf17fffff, 0xea400000];
    let expected_decoded: [f32; 4] = [0.99999988, -1.0, 255.99997, 1.0];

    for count in [4usize, 3usize] {
        let mut encoded = vec![0u32; count];
        assert_eq!(
            encode_filter_exp(
                cast_slice_mut(&mut encoded),
                count,
                4,
                24,
                &data[..count],
                EncodeExpMode::Separate
            ),
            Ok(())
        );
        assert_eq!(encoded, expected[..count]);

        assert_eq!(
            decode_filter_exp(cast_slice_mut(&mut encoded), count, 4),
            Ok(())
        );
        let decoded: &[f32] = cast_slice(&encoded);
        assert_eq!(decoded, &expected_decoded[..count]);
    }
}

#[test]
fn encode_filter_exp_zero_shared() {
    let data: [f32; 4] = [0.0, 0.1, -0.025, -0.0];
    let expected1: [u32; 4] = [0xef000000, 0xef003333, 0xedffcccd, 0xed000000];
    let expected2: [u32; 4] = [0xed000000, 0xef003333, 0xedffcccd, 0xef000000];

    for (mode, expected) in [
        (EncodeExpMode::SharedVector, expected1),
        (EncodeExpMode::SharedComponent, expected2),
    ] {
        let mut encoded = [0u32; 4];
        assert_eq!(
            encode_filter_exp(cast_slice_mut(&mut encoded), 2, 8, 15, &data, mode),
            Ok(())
        );
        assert_eq!(encoded, expected);

        assert_eq!(
            decode_filter_exp(cast_slice_mut(&mut encoded), 2, 8),
            Ok(())
        );
        let decoded: &[f32] = cast_slice(&encoded);
        for i in 0..4 {
            assert!((decoded[i] - data[i]).abs() < 1e-5);
        }
        assert_eq!(decoded[0], 0.0);
        assert_eq!(decoded[3], 0.0);
    }

    // Tail-unaligned count=3 with stride=4
    for mode in [EncodeExpMode::SharedVector, EncodeExpMode::SharedComponent] {
        let mut encoded = [0u32; 3];
        assert_eq!(
            encode_filter_exp(cast_slice_mut(&mut encoded), 3, 4, 15, &data[..3], mode),
            Ok(())
        );
        assert_eq!(
            decode_filter_exp(cast_slice_mut(&mut encoded), 3, 4),
            Ok(())
        );
        let decoded: &[f32] = cast_slice(&encoded);
        assert_eq!(decoded[0], 0.0);
        for i in 0..3 {
            assert!((decoded[i] - data[i]).abs() < 1e-5);
        }
    }
}

#[test]
fn encode_filter_exp_alias_in_place() {
    let data: [f32; 4] = [1.0, -23.4, -0.1, 11.0];
    let expected1: [u32; 4] = [0xf3002000, 0xf7ffd133, 0xefffcccd, 0xf6002c00];
    let expected2: [u32; 4] = [0xf7000200, 0xf7ffd133, 0xf6ffff9a, 0xf6002c00];
    let expected3: [u32; 4] = [0xf3002000, 0xf7ffd133, 0xf3fffccd, 0xf7001600];

    for (mode, expected) in [
        (EncodeExpMode::Separate, expected1),
        (EncodeExpMode::SharedVector, expected2),
        (EncodeExpMode::SharedComponent, expected3),
    ] {
        let mut buf = data;
        assert_eq!(
            encode_filter_exp_in_place(cast_slice_mut(&mut buf), 2, 8, 15, mode),
            Ok(())
        );
        let out: &[u32] = cast_slice(&buf);
        assert_eq!(out, expected);
    }

    // Tail-unaligned count=3 in-place
    let mut tail_buf = [data[0], data[1], data[2]];
    assert_eq!(
        encode_filter_exp_in_place(
            cast_slice_mut(&mut tail_buf),
            3,
            4,
            15,
            EncodeExpMode::Separate
        ),
        Ok(())
    );
    let out: &[u32] = cast_slice(&tail_buf);
    assert_eq!(out, &expected1[..3]);
}

#[test]
fn encode_filter_exp_clamp() {
    let data: [f32; 4] = [1.0, -23.4, -0.1, 11.0];
    let expected: [u32; 4] = [0xf3002000, 0xf7ffd133, 0xf2fff99a, 0xf6002c00];

    let mut encoded = [0u32; 4];
    assert_eq!(
        encode_filter_exp(
            cast_slice_mut(&mut encoded),
            2,
            8,
            15,
            &data,
            EncodeExpMode::Clamped
        ),
        Ok(())
    );
    assert_eq!(encoded, expected);

    assert_eq!(
        decode_filter_exp(cast_slice_mut(&mut encoded), 2, 8),
        Ok(())
    );
    let decoded: &[f32] = cast_slice(&encoded);
    for i in 0..4 {
        assert!((decoded[i] - data[i]).abs() < 1e-3);
    }

    // Tail-unaligned count=3 with stride=4
    let mut tail = [0u32; 3];
    assert_eq!(
        encode_filter_exp(
            cast_slice_mut(&mut tail),
            3,
            4,
            15,
            &data[..3],
            EncodeExpMode::Clamped
        ),
        Ok(())
    );
    assert_eq!(tail, expected[..3]);
}

#[test]
fn encode_filter_color8_aligned_and_tail() {
    let data: [f32; 16] = [
        1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.25, 0.4, 0.4, 0.4, 0.75,
    ];
    let expected: [u8; 16] = [
        0x40, 0x7f, 0xc1, 0xff, 0x7f, 0x00, 0x7f, 0xc0, 0x40, 0x81, 0xc0, 0xa0, 0x66, 0x00, 0x00,
        0xdf,
    ];

    for count in [4usize, 3usize] {
        let mut encoded = vec![0u8; count * 4];
        assert_eq!(
            encode_filter_color(&mut encoded, count, 4, 8, &data[..count * 4]),
            Ok(())
        );
        assert_eq!(encoded, expected[..count * 4]);

        assert_eq!(decode_filter_color(&mut encoded, count, 4), Ok(()));
        for (i, &b) in encoded.iter().enumerate() {
            assert!((b as f32 / 255.0 - data[i]).abs() < 1e-2);
        }
        if count == 4 {
            assert_eq!(encoded[12], encoded[13]);
            assert_eq!(encoded[12], encoded[14]);
        }
    }
}

#[test]
fn encode_filter_color12_aligned_and_tail() {
    let data: [f32; 16] = [
        1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.25, 0.4, 0.4, 0.4, 0.75,
    ];
    let expected: [u16; 16] = [
        0x0400, 0x07ff, 0xfc01, 0x0fff, 0x07ff, 0x0000, 0x07ff, 0x0c00, 0x0400, 0xf801, 0xfc00,
        0x0a00, 0x0666, 0x0000, 0x0000, 0x0dff,
    ];

    for count in [4usize, 3usize] {
        let mut encoded = vec![0u16; count * 4];
        assert_eq!(
            encode_filter_color(
                cast_slice_mut(&mut encoded),
                count,
                8,
                12,
                &data[..count * 4]
            ),
            Ok(())
        );
        assert_eq!(encoded, expected[..count * 4]);

        assert_eq!(
            decode_filter_color(cast_slice_mut(&mut encoded), count, 8),
            Ok(())
        );
        for (i, &w) in encoded.iter().enumerate() {
            assert!((w as f32 / 65535.0 - data[i]).abs() < 1e-3);
        }
        if count == 4 {
            assert_eq!(encoded[12], encoded[13]);
            assert_eq!(encoded[12], encoded[14]);
        }
    }
}

#[test]
fn decode_filter_color_alpha_zero_guard() {
    // Guard against division by zero / Inf / NaN when alpha byte/word is 0
    let mut buf8 = [0x40u8, 0x10, 0xf0, 0x00, 0x7f, 0x00, 0x00, 0xc0];
    assert_eq!(decode_filter_color(&mut buf8, 2, 4), Ok(()));
    assert_eq!(&buf8[..4], &[0, 0, 0, 0]);
    assert_eq!(buf8[7], 128);

    let mut buf16 = [
        0x0400u16, 0x0100, 0xff00, 0x0000, 0x07ff, 0x0000, 0x0000, 0x0c00,
    ];
    assert_eq!(
        decode_filter_color(cast_slice_mut(&mut buf16), 2, 8),
        Ok(())
    );
    assert_eq!(&buf16[..4], &[0, 0, 0, 0]);
}

#[test]
fn decode_filter_color_vectors_aligned_and_tail() {
    let encoded8: [u8; 16] = [
        0x40, 0x7f, 0xc1, 0xff, 0x7f, 0x00, 0x7f, 0xc0, 0x40, 0x81, 0xc0, 0xa0, 0x66, 0x00, 0x00,
        0xdf,
    ];
    let expected8: [u8; 16] = [
        254, 1, 0, 255, 0, 254, 0, 128, 1, 0, 255, 64, 102, 102, 102, 191,
    ];

    for count in [4usize, 3usize] {
        let mut buf = encoded8[..count * 4].to_vec();
        assert_eq!(decode_filter_color(&mut buf, count, 4), Ok(()));
        assert_eq!(buf, expected8[..count * 4]);
    }

    let encoded12: [u16; 16] = [
        0x0400, 0x07ff, 0xfc01, 0x0fff, 0x07ff, 0x0000, 0x07ff, 0x0c00, 0x0400, 0xf801, 0xfc00,
        0x0a00, 0x0666, 0x0000, 0x0000, 0x0dff,
    ];
    let expected12: [u16; 16] = [
        65519, 16, 0, 65535, 0, 65519, 0, 32776, 16, 0, 65535, 16388, 26214, 26214, 26214, 49147,
    ];

    for count in [4usize, 3usize] {
        let mut buf = encoded12[..count * 4].to_vec();
        assert_eq!(
            decode_filter_color(cast_slice_mut(&mut buf), count, 8),
            Ok(())
        );
        assert_eq!(buf, expected12[..count * 4]);
    }
}

#[test]
fn vertex_codec_levels_and_error_cases() {
    let pv_size = core::mem::size_of::<Pv>();
    let pv_bytes: &[u8] = cast_slice(&VERTEX_BUFFER);

    // V0 level 2 matches VERTEX_DATA_V0 wire format bit-for-bit
    let v0_enc = encode_with_version(pv_bytes, 4, pv_size, 2, EncodeVersion::V0);
    assert_eq!(v0_enc, VERTEX_DATA_V0);

    // All public levels (0..=3) and internal levels (4..=9) roundtrip cleanly in both V0 and V1
    for version in [EncodeVersion::V0, EncodeVersion::V1] {
        for level in 0..=9 {
            let enc = encode_with_version(pv_bytes, 4, pv_size, level, version);
            let mut dec = [Pv::zeroed(); 4];
            assert_eq!(
                decode_vertex_buffer(cast_slice_mut(&mut dec), 4, pv_size, &enc),
                Ok(())
            );
            assert_eq!(dec, VERTEX_BUFFER);
        }
    }

    // Channel type 3 (& 3 == 3) is rejected as CorruptStream (-2)
    let mut bad_ch = VERTEX_DATA_V1;
    let last = bad_ch.len() - 1;
    bad_ch[last] = 0x03;
    let mut dec = [Pv::zeroed(); 4];
    assert_eq!(
        decode_vertex_buffer(cast_slice_mut(&mut dec), 4, pv_size, &bad_ch),
        Err(CodecError::CorruptStream)
    );
}

#[test]
fn invalid_arguments_validation() {
    let mut buf = [0u8; 64];
    let src = [0u8; 64];
    let fsrc = [0.0f32; 16];

    // Vertex codec validation
    assert_eq!(
        encode_vertex_buffer_level(&mut buf, &src, 1, 0, EncodeVertexOptions::default()),
        Err(CodecError::InvalidArguments)
    );
    assert_eq!(
        encode_vertex_buffer_level(&mut buf, &src, 1, 6, EncodeVertexOptions::default()),
        Err(CodecError::InvalidArguments)
    );
    assert_eq!(
        encode_vertex_buffer_level(&mut buf, &src, 1, 260, EncodeVertexOptions::default()),
        Err(CodecError::InvalidArguments)
    );
    assert_eq!(
        encode_vertex_buffer_level(
            &mut buf,
            &src,
            1,
            16,
            EncodeVertexOptions {
                level: 10,
                version: EncodeVersion::V1
            }
        ),
        Err(CodecError::InvalidArguments)
    );
    assert_eq!(
        encode_vertex_buffer_level(&mut buf, &src[..8], 1, 16, EncodeVertexOptions::default()),
        Err(CodecError::InvalidArguments)
    );
    assert_eq!(
        decode_vertex_buffer(&mut buf, 1, 6, &VERTEX_DATA_V1),
        Err(CodecError::InvalidArguments)
    );
    assert_eq!(
        decode_vertex_buffer(&mut buf[..8], 1, 16, &VERTEX_DATA_V1),
        Err(CodecError::InvalidArguments)
    );

    // Filter codec validation
    assert_eq!(
        decode_filter_oct(&mut buf, 1, 6),
        Err(CodecError::InvalidArguments)
    );
    assert_eq!(
        decode_filter_oct(&mut buf[..2], 1, 4),
        Err(CodecError::InvalidArguments)
    );
    assert_eq!(
        decode_filter_quat(&mut buf, 1, 4),
        Err(CodecError::InvalidArguments)
    );
    assert_eq!(
        decode_filter_exp(&mut buf, 1, 6),
        Err(CodecError::InvalidArguments)
    );
    assert_eq!(
        decode_filter_color(&mut buf, 1, 12),
        Err(CodecError::InvalidArguments)
    );
    assert_eq!(
        encode_filter_oct(&mut buf, 1, 4, 1, &fsrc),
        Err(CodecError::InvalidArguments)
    );
    assert_eq!(
        encode_filter_oct(&mut buf, 1, 4, 12, &fsrc),
        Err(CodecError::InvalidArguments)
    );
    assert_eq!(
        encode_filter_quat(&mut buf, 1, 8, 3, &fsrc),
        Err(CodecError::InvalidArguments)
    );
    assert_eq!(
        encode_filter_exp(&mut buf, 1, 260, 8, &fsrc, EncodeExpMode::Separate),
        Err(CodecError::InvalidArguments)
    );
    assert_eq!(
        encode_filter_exp(&mut buf, 1, 4, 25, &fsrc, EncodeExpMode::Separate),
        Err(CodecError::InvalidArguments)
    );
    assert_eq!(
        encode_filter_color(&mut buf, 1, 4, 12, &fsrc),
        Err(CodecError::InvalidArguments)
    );
}
