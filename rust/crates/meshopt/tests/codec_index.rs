use meshopt::codec::index::{
    decode_index_buffer, decode_index_sequence, decode_index_version, encode_index_buffer,
    encode_index_buffer_bound, encode_index_buffer_with_options, encode_index_sequence,
    encode_index_sequence_bound, encode_index_sequence_with_options,
};
use meshopt::codec::{CodecError, EncodeIndexOptions, EncodeVersion};

const INDEX_BUFFER: [u32; 12] = [0, 1, 2, 2, 1, 3, 4, 6, 5, 7, 8, 9];

const INDEX_DATA_V0: [u8; 27] = [
    0xe0, 0xf0, 0x10, 0xfe, 0xff, 0xf0, 0x0c, 0xff, 0x02, 0x02, 0x02, 0x00, 0x76, 0x87, 0x56, 0x67,
    0x78, 0xa9, 0x86, 0x65, 0x89, 0x68, 0x98, 0x01, 0x69, 0x00, 0x00,
];

const INDEX_BUFFER_TRICKY: [u32; 15] = [0, 1, 2, 2, 1, 3, 0, 1, 2, 2, 1, 5, 2, 1, 4];

const INDEX_DATA_V1: [u8; 24] = [
    0xe1, 0xf0, 0x10, 0xfe, 0x1f, 0x3d, 0x00, 0x0a, 0x00, 0x76, 0x87, 0x56, 0x67, 0x78, 0xa9, 0x86,
    0x65, 0x89, 0x68, 0x98, 0x01, 0x69, 0x00, 0x00,
];

const INDEX_SEQUENCE: [u32; 6] = [0, 1, 51, 2, 49, 1000];

const INDEX_SEQUENCE_V1: [u8; 13] = [
    0xd1, 0x00, 0x04, 0xcd, 0x01, 0x04, 0x07, 0x98, 0x1f, 0x00, 0x00, 0x00, 0x00,
];

#[test]
fn decode_index_v0() {
    let mut decoded = [0u32; INDEX_BUFFER.len()];
    assert_eq!(decode_index_buffer(&mut decoded, &INDEX_DATA_V0), Ok(()));
    assert_eq!(decoded, INDEX_BUFFER);
}

#[test]
fn decode_index_v1() {
    let mut decoded = [0u32; INDEX_BUFFER_TRICKY.len()];
    assert_eq!(decode_index_buffer(&mut decoded, &INDEX_DATA_V1), Ok(()));
    assert_eq!(decoded, INDEX_BUFFER_TRICKY);
}

#[test]
fn decode_index_v1_more() {
    let input: [u8; 27] = [
        0xe1, 0xf0, 0x10, 0xfe, 0xff, 0xf0, 0x0c, 0xff, 0x02, 0x02, 0x02, 0x00, 0x76, 0x87, 0x56,
        0x67, 0x78, 0xa9, 0x86, 0x65, 0x89, 0x68, 0x98, 0x01, 0x69, 0x00, 0x00,
    ];
    let ib: [u32; 12] = [0, 1, 2, 2, 1, 3, 4, 6, 5, 7, 8, 9];

    let mut decoded = [0u32; 12];
    assert_eq!(decode_index_buffer(&mut decoded, &input), Ok(()));
    assert_eq!(decoded, ib);
}

#[test]
fn decode_index_v1_three_edges() {
    let input: [u8; 21] = [
        0xe1, 0xf0, 0x20, 0x30, 0x40, 0x00, 0x76, 0x87, 0x56, 0x67, 0x78, 0xa9, 0x86, 0x65, 0x89,
        0x68, 0x98, 0x01, 0x69, 0x00, 0x00,
    ];
    let ib: [u32; 12] = [0, 1, 2, 1, 0, 3, 2, 1, 4, 0, 2, 5];

    let mut decoded = [0u32; 12];
    assert_eq!(decode_index_buffer(&mut decoded, &input), Ok(()));
    assert_eq!(decoded, ib);
}

#[test]
fn decode_index_16() {
    let vertex_count = 10;
    let mut buffer = vec![0u8; encode_index_buffer_bound(INDEX_BUFFER.len(), vertex_count)];
    let size = encode_index_buffer(&mut buffer, &INDEX_BUFFER).unwrap();
    buffer.truncate(size);

    let mut decoded = [0u16; INDEX_BUFFER.len()];
    assert_eq!(decode_index_buffer(&mut decoded, &buffer), Ok(()));
    for (d, e) in decoded.iter().zip(INDEX_BUFFER.iter()) {
        assert_eq!(*d as u32, *e);
    }
}

#[test]
fn encode_index_memory_safe() {
    let vertex_count = 10;
    let mut buffer = vec![0u8; encode_index_buffer_bound(INDEX_BUFFER.len(), vertex_count)];
    let exact_size = encode_index_buffer(&mut buffer, &INDEX_BUFFER).unwrap();

    for i in 0..=exact_size {
        let mut shortbuffer = vec![0u8; i];
        let result = encode_index_buffer(&mut shortbuffer, &INDEX_BUFFER);
        if i == exact_size {
            assert_eq!(result, Ok(exact_size));
        } else {
            assert_eq!(result, Err(CodecError::InvalidArguments));
        }
    }
}

#[test]
fn decode_index_memory_safe() {
    let vertex_count = 10;
    let mut buffer = vec![0u8; encode_index_buffer_bound(INDEX_BUFFER.len(), vertex_count)];
    let exact_size = encode_index_buffer(&mut buffer, &INDEX_BUFFER).unwrap();
    buffer.truncate(exact_size);

    let mut decoded = [0u32; INDEX_BUFFER.len()];
    for i in 0..=buffer.len() {
        let result = decode_index_buffer(&mut decoded, &buffer[..i]);
        if i == buffer.len() {
            assert_eq!(result, Ok(()));
            assert_eq!(decoded, INDEX_BUFFER);
        } else {
            let err = result.unwrap_err();
            assert!(matches!(
                err,
                CodecError::CorruptStream | CodecError::TrailingBytes
            ));
            assert!((err as i32) < 0);
        }
    }
}

#[test]
fn decode_index_reject_extra_bytes() {
    let vertex_count = 10;
    let mut buffer = vec![0u8; encode_index_buffer_bound(INDEX_BUFFER.len(), vertex_count)];
    let exact_size = encode_index_buffer(&mut buffer, &INDEX_BUFFER).unwrap();
    buffer.truncate(exact_size);
    buffer.push(0);

    let mut decoded = [0u32; INDEX_BUFFER.len()];
    let err = decode_index_buffer(&mut decoded, &buffer).unwrap_err();
    assert_eq!(err, CodecError::TrailingBytes);
    assert_eq!(err as i32, -3);
}

#[test]
fn decode_index_reject_malformed_headers() {
    let vertex_count = 10;
    let mut buffer = vec![0u8; encode_index_buffer_bound(INDEX_BUFFER.len(), vertex_count)];
    let exact_size = encode_index_buffer(&mut buffer, &INDEX_BUFFER).unwrap();
    buffer.truncate(exact_size);
    buffer[0] = 0;

    let mut decoded = [0u32; INDEX_BUFFER.len()];
    let err = decode_index_buffer(&mut decoded, &buffer).unwrap_err();
    assert_eq!(err, CodecError::InvalidHeader);
    assert_eq!(err as i32, -1);
}

#[test]
fn decode_index_reject_invalid_version() {
    let vertex_count = 10;
    let mut buffer = vec![0u8; encode_index_buffer_bound(INDEX_BUFFER.len(), vertex_count)];
    let exact_size = encode_index_buffer(&mut buffer, &INDEX_BUFFER).unwrap();
    buffer.truncate(exact_size);
    buffer[0] |= 0x0f;

    let mut decoded = [0u32; INDEX_BUFFER.len()];
    let err = decode_index_buffer(&mut decoded, &buffer).unwrap_err();
    assert_eq!(err, CodecError::InvalidHeader);
    assert_eq!(err as i32, -1);
}

#[test]
fn decode_index_malformed_vbyte() {
    let input: [u8; 39] = [
        0xe1, 0x20, 0x20, 0x20, 0xff, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
        0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0xff, 0xff, 0xff, 0xff, 0x20, 0x20,
        0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
    ];

    let mut decoded = [0u32; 66];
    let err = decode_index_buffer(&mut decoded, &input).unwrap_err();
    assert!(matches!(
        err,
        CodecError::CorruptStream | CodecError::TrailingBytes
    ));
    assert!((err as i32) < 0);
}

#[test]
fn roundtrip_index_tricky() {
    let vertex_count = 6;
    let mut buffer = vec![0u8; encode_index_buffer_bound(INDEX_BUFFER_TRICKY.len(), vertex_count)];
    let exact_size = encode_index_buffer(&mut buffer, &INDEX_BUFFER_TRICKY).unwrap();
    buffer.truncate(exact_size);

    assert_eq!(buffer, INDEX_DATA_V1);

    let mut decoded = [0u32; INDEX_BUFFER_TRICKY.len()];
    assert_eq!(decode_index_buffer(&mut decoded, &buffer), Ok(()));
    assert_eq!(decoded, INDEX_BUFFER_TRICKY);

    // Also verify V0 bit-exact roundtrip for INDEX_BUFFER
    let mut v0_buf = vec![0u8; encode_index_buffer_bound(INDEX_BUFFER.len(), 10)];
    let v0_size = encode_index_buffer_with_options(
        &mut v0_buf,
        &INDEX_BUFFER,
        EncodeIndexOptions {
            version: EncodeVersion::V0,
        },
    )
    .unwrap();
    v0_buf.truncate(v0_size);
    assert_eq!(v0_buf, INDEX_DATA_V0);
}

#[test]
fn encode_index_empty() {
    let mut buffer = vec![0u8; encode_index_buffer_bound(0, 0)];
    let exact_size = encode_index_buffer::<u32>(&mut buffer, &[]).unwrap();
    buffer.truncate(exact_size);

    let mut decoded: [u32; 0] = [];
    assert_eq!(decode_index_buffer(&mut decoded, &buffer), Ok(()));
}

#[test]
fn decode_index_sequence_v1() {
    let mut decoded = [0u32; INDEX_SEQUENCE.len()];
    assert_eq!(
        decode_index_sequence(&mut decoded, &INDEX_SEQUENCE_V1),
        Ok(())
    );
    assert_eq!(decoded, INDEX_SEQUENCE);

    let mut encoded = vec![0u8; encode_index_sequence_bound(INDEX_SEQUENCE.len(), 1001)];
    let size = encode_index_sequence_with_options(
        &mut encoded,
        &INDEX_SEQUENCE,
        EncodeIndexOptions {
            version: EncodeVersion::V1,
        },
    )
    .unwrap();
    encoded.truncate(size);
    assert_eq!(encoded, INDEX_SEQUENCE_V1);
}

#[test]
fn decode_index_sequence_16() {
    let vertex_count = 1001;
    let mut buffer = vec![0u8; encode_index_sequence_bound(INDEX_SEQUENCE.len(), vertex_count)];
    let size = encode_index_sequence(&mut buffer, &INDEX_SEQUENCE).unwrap();
    buffer.truncate(size);

    let mut decoded = [0u16; INDEX_SEQUENCE.len()];
    assert_eq!(decode_index_sequence(&mut decoded, &buffer), Ok(()));
    for (d, e) in decoded.iter().zip(INDEX_SEQUENCE.iter()) {
        assert_eq!(*d as u32, *e);
    }
}

#[test]
fn encode_index_sequence_memory_safe() {
    let vertex_count = 1001;
    let mut buffer = vec![0u8; encode_index_sequence_bound(INDEX_SEQUENCE.len(), vertex_count)];
    let exact_size = encode_index_sequence(&mut buffer, &INDEX_SEQUENCE).unwrap();

    for i in 0..=exact_size {
        let mut shortbuffer = vec![0u8; i];
        let result = encode_index_sequence(&mut shortbuffer, &INDEX_SEQUENCE);
        if i == exact_size {
            assert_eq!(result, Ok(exact_size));
        } else {
            assert_eq!(result, Err(CodecError::InvalidArguments));
        }
    }
}

#[test]
fn decode_index_sequence_memory_safe() {
    let vertex_count = 1001;
    let mut buffer = vec![0u8; encode_index_sequence_bound(INDEX_SEQUENCE.len(), vertex_count)];
    let exact_size = encode_index_sequence(&mut buffer, &INDEX_SEQUENCE).unwrap();
    buffer.truncate(exact_size);

    let mut decoded = [0u32; INDEX_SEQUENCE.len()];
    for i in 0..=buffer.len() {
        let result = decode_index_sequence(&mut decoded, &buffer[..i]);
        if i == buffer.len() {
            assert_eq!(result, Ok(()));
            assert_eq!(decoded, INDEX_SEQUENCE);
        } else {
            let err = result.unwrap_err();
            assert!(matches!(
                err,
                CodecError::CorruptStream | CodecError::TrailingBytes
            ));
            assert!((err as i32) < 0);
        }
    }
}

#[test]
fn decode_index_sequence_reject_extra_bytes() {
    let vertex_count = 1001;
    let mut buffer = vec![0u8; encode_index_sequence_bound(INDEX_SEQUENCE.len(), vertex_count)];
    let exact_size = encode_index_sequence(&mut buffer, &INDEX_SEQUENCE).unwrap();
    buffer.truncate(exact_size);
    buffer.push(0);

    let mut decoded = [0u32; INDEX_SEQUENCE.len()];
    let err = decode_index_sequence(&mut decoded, &buffer).unwrap_err();
    assert_eq!(err, CodecError::TrailingBytes);
    assert_eq!(err as i32, -3);
}

#[test]
fn decode_index_sequence_reject_malformed_headers() {
    let vertex_count = 1001;
    let mut buffer = vec![0u8; encode_index_sequence_bound(INDEX_SEQUENCE.len(), vertex_count)];
    let exact_size = encode_index_sequence(&mut buffer, &INDEX_SEQUENCE).unwrap();
    buffer.truncate(exact_size);
    buffer[0] = 0;

    let mut decoded = [0u32; INDEX_SEQUENCE.len()];
    let err = decode_index_sequence(&mut decoded, &buffer).unwrap_err();
    assert_eq!(err, CodecError::InvalidHeader);
    assert_eq!(err as i32, -1);
}

#[test]
fn decode_index_sequence_reject_invalid_version() {
    let vertex_count = 1001;
    let mut buffer = vec![0u8; encode_index_sequence_bound(INDEX_SEQUENCE.len(), vertex_count)];
    let exact_size = encode_index_sequence(&mut buffer, &INDEX_SEQUENCE).unwrap();
    buffer.truncate(exact_size);
    buffer[0] |= 0x0f;

    let mut decoded = [0u32; INDEX_SEQUENCE.len()];
    let err = decode_index_sequence(&mut decoded, &buffer).unwrap_err();
    assert_eq!(err, CodecError::InvalidHeader);
    assert_eq!(err as i32, -1);
}

#[test]
fn encode_index_sequence_empty() {
    let mut buffer = vec![0u8; encode_index_sequence_bound(0, 0)];
    let exact_size = encode_index_sequence::<u32>(&mut buffer, &[]).unwrap();
    buffer.truncate(exact_size);

    let mut decoded: [u32; 0] = [];
    assert_eq!(decode_index_sequence(&mut decoded, &buffer), Ok(()));
}

#[test]
fn decode_index_version_cases() {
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
    assert_eq!(decode_index_version(b"").unwrap_err() as i32, -1);
}
