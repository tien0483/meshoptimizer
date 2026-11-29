use meshopt::codec::meshlet::{
    decode_meshlet, decode_meshlet_raw, encode_meshlet, encode_meshlet_bound,
};
use meshopt::codec::CodecError;
use meshopt::index::{MeshletTriangle, MeshletVertex};

const TRIANGLES_BASIC: [u8; 5 * 3] = [
    0, 1, 2, //
    2, 1, 3, //
    3, 5, 4, //
    2, 0, 6, //
    6, 6, 6, //
];

const VERTICES_BASIC: [u32; 7] = [
    5,         //
    12,        //
    140,       //
    0,         //
    12389,     //
    123456789, //
    7,         //
];

const TRIANGLES_BASIC_VECT: [u8; 5 * 3] = [
    0, 1, 2, //
    2, 1, 3, //
    4, 3, 5, //
    2, 0, 6, //
    6, 6, 6, //
];

const ENCODED_BASIC: [u8; 46] = [
    0x0a, 0x0c, 0xfe, 0x19, 0x01, 0xc8, 0x60, 0x00, 0x00, 0x5e, 0x39, 0xb7, 0x0e, 0x1d, 0x9a, 0xb7,
    0x0e, 0x00, 0x00, 0x00, 0x00, 0x04, 0x03, 0x05, 0x02, 0x00, 0x06, 0x06, 0x06, 0x06, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x87, 0xff, 0x2c, 0xff, 0x0f,
];

const TRIANGLES_TYPICAL: [u8; 44 * 3] = [
    0, 1, 2, 0, 2, 3, 3, 2, 4, 3, 4, 5, 0, 3, 6, 6, 3, 5, 0, 6, 7, 7, 6, 8, //
    8, 6, 5, 7, 8, 9, 8, 5, 10, 10, 5, 4, 10, 4, 11, 11, 4, 12, 11, 12, 13, 10, 11, 14, //
    10, 14, 8, 14, 11, 15, 15, 11, 13, 15, 13, 16, 15, 16, 14, 16, 13, 17, 14, 16, 18, 14, 18,
    8, //
    18, 16, 19, 19, 16, 20, 20, 16, 17, 20, 17, 21, 20, 21, 22, 20, 22, 19, 22, 21, 23, 19, 22,
    24, //
    19, 24, 25, 19, 25, 18, 18, 25, 26, 18, 26, 8, 8, 26, 9, 22, 23, 27, 22, 27, 24, 27, 23,
    28, //
    27, 28, 29, 27, 29, 24, 29, 28, 30, 24, 29, 31, //
];

const VERTICES_TYPICAL: [u32; 32] = [
    10, 11, 9, 12, 8, 13, 14, 15, 16, 17, 18, 19, 0, 20, 21, 22, //
    23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, //
];

const ENCODED_TYPICAL: [u8; 53] = [
    0x14, 0x05, 0x04, 0x09, 0x08, 0x27, 0x26, 0x05, 0x05, 0x04, 0x08, 0x0d, 0x0e, 0x08, 0x11, 0x13,
    0x12, 0x08, 0x09, 0x16, 0x17, 0x18, 0x18, 0x0d, 0x03, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x0c,
    0x02, 0x38, 0x24, 0x43, 0x34, 0x20, 0x80, 0x61, 0x03, 0x61, 0x16, 0x26, 0x03, 0x10, 0x66, 0x10,
    0x12, 0xe3, 0x61, 0x10, 0x66,
];

trait ReadTri {
    fn pack_u32(self) -> u32;
}

impl ReadTri for [u8; 3] {
    fn pack_u32(self) -> u32 {
        u32::from(self[0]) | (u32::from(self[1]) << 8) | (u32::from(self[2]) << 16)
    }
}

impl ReadTri for u32 {
    fn pack_u32(self) -> u32 {
        self
    }
}

fn validate_decode_meshlet<V, T>(
    data: &[u8],
    vertices: &[u32],
    triangles: &[u8],
    triangle_count: usize,
    rv: &mut [V],
    rt: &mut [T],
    v_from_u32: impl Fn(u32) -> V,
) where
    V: MeshletVertex + PartialEq + core::fmt::Debug,
    T: MeshletTriangle + ReadTri,
{
    decode_meshlet(Some(rv), vertices.len(), rt, triangle_count, data).unwrap();

    for (j, &expected) in vertices.iter().enumerate() {
        assert_eq!(rv[j], v_from_u32(expected));
    }

    for j in 0..triangle_count {
        let a = u32::from(triangles[j * 3]);
        let b = u32::from(triangles[j * 3 + 1]);
        let c = u32::from(triangles[j * 3 + 2]);

        let tri = rt[j].pack_u32();

        let abc = a | (b << 8) | (c << 16);
        let bca = b | (c << 8) | (a << 16);
        let cab = c | (a << 8) | (b << 16);

        assert!(
            tri == abc || tri == bca || tri == cab,
            "triangle {j} mismatch: got {tri:#08x}, expected one of abc={abc:#08x}, bca={bca:#08x}, cab={cab:#08x}"
        );
    }
}

#[test]
fn encode_meshlet_bound_test() {
    let bound = encode_meshlet_bound(7, 5);

    let mut enc = [0u8; 256];
    let size = encode_meshlet(&mut enc, Some(&VERTICES_BASIC), &TRIANGLES_BASIC, 5).unwrap();
    assert!(size > 0 && size <= bound);

    let err = encode_meshlet(
        &mut enc[..size - 1],
        Some(&VERTICES_BASIC),
        &TRIANGLES_BASIC,
        5,
    )
    .unwrap_err();
    assert_eq!(err, CodecError::InvalidArguments);
}

#[test]
fn decode_meshlet_safety() {
    let mut encb = [0u8; 256];
    let size = encode_meshlet(&mut encb, Some(&VERTICES_BASIC), &TRIANGLES_BASIC, 5).unwrap();
    assert!(size > 0);
    let enc = &encb[..size];

    // All 4 combinations of {2,4}-byte vertex x {3,4}-byte triangle with 4-byte aligned tail padding
    let mut rv4 = [0u32; 7];
    let mut rt4 = [0u32; 5];
    validate_decode_meshlet(
        enc,
        &VERTICES_BASIC,
        &TRIANGLES_BASIC,
        5,
        &mut rv4,
        &mut rt4,
        |v| v,
    );

    // align(5 * 3, 4) = 16 bytes => 6 elements of [u8; 3] (18 bytes)
    let mut rt3 = [[0u8; 3]; 6];
    validate_decode_meshlet(
        enc,
        &VERTICES_BASIC,
        &TRIANGLES_BASIC,
        5,
        &mut rv4,
        &mut rt3,
        |v| v,
    );

    // align(7 * 2, 4) = 16 bytes => 8 elements of u16
    let mut rv2 = [0u16; 8];
    validate_decode_meshlet(
        enc,
        &VERTICES_BASIC,
        &TRIANGLES_BASIC,
        5,
        &mut rv2,
        &mut rt4,
        |v| v as u16,
    );
    validate_decode_meshlet(
        enc,
        &VERTICES_BASIC,
        &TRIANGLES_BASIC,
        5,
        &mut rv2,
        &mut rt3,
        |v| v as u16,
    );

    // Prefix and suffix truncation sweeps for (u32, u32)
    for i in 1..size {
        let err = decode_meshlet(Some(&mut rv4), 7, &mut rt4, 5, &enc[..i]).unwrap_err();
        assert!(
            matches!(err, CodecError::CorruptStream | CodecError::TrailingBytes),
            "prefix {i}: unexpected {err:?}"
        );
        let err = decode_meshlet(Some(&mut rv4), 7, &mut rt4, 5, &enc[i..]).unwrap_err();
        assert!(
            matches!(err, CodecError::CorruptStream | CodecError::TrailingBytes),
            "suffix {i}: unexpected {err:?}"
        );
    }

    // Prefix and suffix truncation sweeps for (u16, [u8; 3])
    for i in 1..size {
        let err = decode_meshlet(Some(&mut rv2), 7, &mut rt3, 5, &enc[..i]).unwrap_err();
        assert!(
            matches!(err, CodecError::CorruptStream | CodecError::TrailingBytes),
            "short prefix {i}: unexpected {err:?}"
        );
        let err = decode_meshlet(Some(&mut rv2), 7, &mut rt3, 5, &enc[i..]).unwrap_err();
        assert!(
            matches!(err, CodecError::CorruptStream | CodecError::TrailingBytes),
            "short suffix {i}: unexpected {err:?}"
        );
    }

    // decode_meshlet_raw requires 16-byte aligned output buffers: align_up(7, 4) = 8, align_up(5, 4) = 8
    let mut rvr = [0u32; 8];
    let mut rtr = [0u32; 8];
    for i in 1..size {
        let err = decode_meshlet_raw(Some(&mut rvr), 7, &mut rtr, 5, &enc[..i]).unwrap_err();
        assert!(
            matches!(err, CodecError::CorruptStream | CodecError::TrailingBytes),
            "raw prefix {i}: unexpected {err:?}"
        );
        let err = decode_meshlet_raw(Some(&mut rvr), 7, &mut rtr, 5, &enc[i..]).unwrap_err();
        assert!(
            matches!(err, CodecError::CorruptStream | CodecError::TrailingBytes),
            "raw suffix {i}: unexpected {err:?}"
        );
    }

    // decode_meshlet == decode_meshlet_raw parity
    decode_meshlet(Some(&mut rv4), 7, &mut rt4, 5, enc).unwrap();
    decode_meshlet_raw(Some(&mut rvr), 7, &mut rtr, 5, enc).unwrap();
    assert_eq!(&rv4[..7], &rvr[..7]);
    assert_eq!(&rt4[..5], &rtr[..5]);
}

#[test]
fn decode_meshlet_alignment_contracts() {
    let mut encb = [0u8; 256];
    let size = encode_meshlet(&mut encb, Some(&VERTICES_BASIC), &TRIANGLES_BASIC, 5).unwrap();
    let enc = &encb[..size];

    // Undersized tail padding for decode_meshlet (u16 needs 8, [u8; 3] needs 6 for 5 tris)
    let mut rv2_short = [0u16; 7];
    let mut rt4 = [0u32; 5];
    assert_eq!(
        decode_meshlet(Some(&mut rv2_short), 7, &mut rt4, 5, enc),
        Err(CodecError::InvalidArguments)
    );

    let mut rv4 = [0u32; 7];
    let mut rt3_short = [[0u8; 3]; 5];
    assert_eq!(
        decode_meshlet(Some(&mut rv4), 7, &mut rt3_short, 5, enc),
        Err(CodecError::InvalidArguments)
    );

    // Undersized 16-byte alignment for decode_meshlet_raw
    let mut rvr_short = [0u32; 7];
    let mut rtr = [0u32; 8];
    assert_eq!(
        decode_meshlet_raw(Some(&mut rvr_short), 7, &mut rtr, 5, enc),
        Err(CodecError::InvalidArguments)
    );

    let mut rvr = [0u32; 8];
    let mut rtr_short = [0u32; 5];
    assert_eq!(
        decode_meshlet_raw(Some(&mut rvr), 7, &mut rtr_short, 5, enc),
        Err(CodecError::InvalidArguments)
    );
}

#[test]
fn decode_meshlet_basic() {
    let mut rv = [0u32; 7];
    let mut rt = [[0u8; 3]; 6];
    decode_meshlet(Some(&mut rv), 7, &mut rt, 5, &ENCODED_BASIC).unwrap();

    assert_eq!(rv, VERTICES_BASIC);
    let rt_bytes: Vec<u8> = rt[..5].iter().flat_map(|t| *t).collect();
    assert_eq!(rt_bytes.as_slice(), &TRIANGLES_BASIC_VECT);

    // Verify encode_meshlet reproduces ENCODED_BASIC bit-for-bit
    let mut re_enc = [0u8; 256];
    let size =
        encode_meshlet(&mut re_enc, Some(&VERTICES_BASIC), &TRIANGLES_BASIC_VECT, 5).unwrap();
    assert_eq!(&re_enc[..size], &ENCODED_BASIC);
}

#[test]
fn decode_meshlet_typical() {
    let mut rv = [0u32; 32];
    let mut rt = [[0u8; 3]; 44];
    decode_meshlet(Some(&mut rv), 32, &mut rt, 44, &ENCODED_TYPICAL).unwrap();

    assert_eq!(rv, VERTICES_TYPICAL);
    let rt_bytes: Vec<u8> = rt.iter().flat_map(|t| *t).collect();
    assert_eq!(rt_bytes.as_slice(), &TRIANGLES_TYPICAL);

    // Verify encode_meshlet reproduces ENCODED_TYPICAL bit-for-bit
    let mut re_enc = [0u8; 512];
    let size =
        encode_meshlet(&mut re_enc, Some(&VERTICES_TYPICAL), &TRIANGLES_TYPICAL, 44).unwrap();
    assert_eq!(&re_enc[..size], &ENCODED_TYPICAL);
}
