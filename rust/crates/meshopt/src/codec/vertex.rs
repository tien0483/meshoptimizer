//! Vertex buffer compression and decompression (`0xa0`/`0xa1`).
//!
//! Decoders operate in pure `#![no_std]` without heap allocation using fixed stack buffers.

use super::EncodeVertexOptions;
use super::{CodecError, EncodeVersion, MAX_DECODE_VERTEX_VERSION, VERTEX_HEADER};

const VERTEX_BLOCK_SIZE_BYTES: usize = 8192;
const VERTEX_BLOCK_MAX_SIZE: usize = 256;
const BYTE_GROUP_SIZE: usize = 16;
const BYTE_GROUP_DECODE_LIMIT: usize = 24;
const TAIL_MIN_SIZE_V0: usize = 32;
const TAIL_MIN_SIZE_V1: usize = 24;

const BITS_V0: [u8; 4] = [0, 2, 4, 8];
const BITS_V1: [u8; 5] = [0, 1, 2, 4, 8];

const ENCODE_DEFAULT_LEVEL: u8 = 2;

#[inline]
fn validate_vertex_size(vertex_size: usize) -> Result<(), CodecError> {
    if vertex_size == 0 || vertex_size > 256 || !vertex_size.is_multiple_of(4) {
        return Err(CodecError::InvalidArguments);
    }
    Ok(())
}

#[inline]
const fn get_vertex_block_size(vertex_size: usize) -> usize {
    let result = (VERTEX_BLOCK_SIZE_BYTES / vertex_size) & !(BYTE_GROUP_SIZE - 1);
    if result < VERTEX_BLOCK_MAX_SIZE {
        result
    } else {
        VERTEX_BLOCK_MAX_SIZE
    }
}

#[inline]
const fn rotate_left32(v: u32, r: u32) -> u32 {
    let shift = r & 31;
    (v << shift) | (v >> ((32 - shift) & 31))
}

#[inline]
const fn reverse_bits_u8(byte: u8) -> u8 {
    (((byte as u64).wrapping_mul(0x8020_0802) & 0x0008_8442_2110).wrapping_mul(0x0001_0101_0101)
        >> 32) as u8
}

#[inline]
const fn unzigzag8(v: u8) -> u8 {
    0u8.wrapping_sub(v & 1) ^ (v >> 1)
}

#[inline]
const fn unzigzag16(v: u16) -> u16 {
    0u16.wrapping_sub(v & 1) ^ (v >> 1)
}

#[inline]
const fn zigzag8(v: u8) -> u8 {
    0u8.wrapping_sub(v >> 7) ^ (v << 1)
}

#[inline]
const fn zigzag16(v: u16) -> u16 {
    0u16.wrapping_sub(v >> 15) ^ (v << 1)
}

#[inline]
fn encode_bytes_group_zero(buffer: &[u8]) -> bool {
    let v0 = u64::from_le_bytes(buffer[0..8].try_into().unwrap());
    let v1 = u64::from_le_bytes(buffer[8..16].try_into().unwrap());
    (v0 | v1) == 0
}

#[inline]
fn encode_bytes_group_measure(buffer: &[u8], bits: u8) -> usize {
    if bits == 0 {
        return if encode_bytes_group_zero(buffer) {
            0
        } else {
            usize::MAX
        };
    }

    if bits == 8 {
        return BYTE_GROUP_SIZE;
    }

    let v0 = u64::from_le_bytes(buffer[0..8].try_into().unwrap());
    let v1 = u64::from_le_bytes(buffer[8..16].try_into().unwrap());

    let sent = ((1u64 << bits) - 1).wrapping_mul(0x0101_0101_0101_0101);
    let mask = 0x8080_8080_8080_8080u64;

    let m0 = (((v0 | mask).wrapping_sub(sent)) | v0) & mask;
    let m1 = (((v1 | mask).wrapping_sub(sent)) | v1) & mask;

    let rest = ((((m0 >> 7) + (m1 >> 7)).wrapping_mul(0x0101_0101_0101_0101)) >> 56) as usize;
    (BYTE_GROUP_SIZE / 8) * (bits as usize) + rest
}

fn encode_bytes_group(data: &mut [u8], mut pos: usize, buffer: &[u8], bits: u8) -> usize {
    if bits == 0 {
        return pos;
    }

    if bits == 8 {
        data[pos..pos + BYTE_GROUP_SIZE].copy_from_slice(&buffer[..BYTE_GROUP_SIZE]);
        return pos + BYTE_GROUP_SIZE;
    }

    let byte_size = 8usize >> (bits >> 1);
    let sentinel = (1u8 << bits) - 1;

    for i in (0..BYTE_GROUP_SIZE).step_by(byte_size) {
        let mut byte = 0u8;

        for k in 0..byte_size {
            let v = buffer[i + k];
            let enc = if v >= sentinel { sentinel } else { v };
            byte <<= bits;
            byte |= enc;
        }

        if bits == 1 {
            byte = reverse_bits_u8(byte);
        }

        data[pos] = byte;
        pos += 1;
    }

    for &v in &buffer[..BYTE_GROUP_SIZE] {
        data[pos] = v;
        pos += usize::from(v >= sentinel);
    }

    pos
}

fn encode_bytes(
    data: &mut [u8],
    mut pos: usize,
    buffer: &[u8],
    buffer_size: usize,
    bits: &[u8],
) -> Result<usize, CodecError> {
    let header_size = (buffer_size / BYTE_GROUP_SIZE).div_ceil(4);
    if data.len() - pos < header_size {
        return Err(CodecError::InvalidArguments);
    }

    let header_pos = pos;
    data[header_pos..header_pos + header_size].fill(0);
    pos += header_size;

    let mut last_bits: i32 = -1;

    for i in (0..buffer_size).step_by(BYTE_GROUP_SIZE) {
        if data.len() - pos < BYTE_GROUP_DECODE_LIMIT {
            return Err(CodecError::InvalidArguments);
        }

        let group = &buffer[i..i + BYTE_GROUP_SIZE];
        let mut best_bitk = 3usize;
        let mut best_size = encode_bytes_group_measure(group, bits[best_bitk]);

        for (bitk, &b) in bits[..3].iter().enumerate() {
            let size = encode_bytes_group_measure(group, b);
            if size < best_size
                || (size == best_size && i32::from(b) == last_bits && bits[best_bitk] != 8)
            {
                best_bitk = bitk;
                best_size = size;
            }
        }

        let header_offset = i / BYTE_GROUP_SIZE;
        data[header_pos + header_offset / 4] |= (best_bitk as u8) << ((header_offset % 4) * 2);

        let best_bits = bits[best_bitk];
        pos = encode_bytes_group(data, pos, group, best_bits);
        last_bits = i32::from(best_bits);
    }

    Ok(pos)
}

fn encode_deltas(
    buffer: &mut [u8],
    vertex_data: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    last_vertex_init: &[u8],
    k: usize,
    channel: u8,
) {
    let mut prev = [0u8; 4];
    prev.copy_from_slice(&last_vertex_init[k..k + 4]);

    match channel & 3 {
        0 => {
            for i in 0..vertex_count {
                let v_base = i * vertex_size + k;
                for lane in 0..4 {
                    let v = vertex_data[v_base + lane];
                    buffer[lane * VERTEX_BLOCK_MAX_SIZE + i] = zigzag8(v.wrapping_sub(prev[lane]));
                    prev[lane] = v;
                }
            }
        }
        1 => {
            for i in 0..vertex_count {
                let v_base = i * vertex_size + k;
                for lane in 0..2 {
                    let off = lane * 2;
                    let p = u16::from_le_bytes([prev[off], prev[off + 1]]);
                    let v = u16::from_le_bytes([
                        vertex_data[v_base + off],
                        vertex_data[v_base + off + 1],
                    ]);
                    let d = zigzag16(v.wrapping_sub(p)).to_le_bytes();
                    buffer[off * VERTEX_BLOCK_MAX_SIZE + i] = d[0];
                    buffer[(off + 1) * VERTEX_BLOCK_MAX_SIZE + i] = d[1];
                    prev[off] = vertex_data[v_base + off];
                    prev[off + 1] = vertex_data[v_base + off + 1];
                }
            }
        }
        2 => {
            let rot = u32::from(channel >> 4);
            for i in 0..vertex_count {
                let v_base = i * vertex_size + k;
                let p = u32::from_le_bytes(prev);
                let v_bytes: [u8; 4] = vertex_data[v_base..v_base + 4].try_into().unwrap();
                let v = u32::from_le_bytes(v_bytes);
                let d = rotate_left32(v ^ p, rot).to_le_bytes();
                for (lane, &db) in d.iter().enumerate() {
                    buffer[lane * VERTEX_BLOCK_MAX_SIZE + i] = db;
                }
                prev = v_bytes;
            }
        }
        _ => unreachable!("unsupported channel encoding"),
    }
}

#[inline]
const fn estimate_bits(v: u8) -> usize {
    if v <= 15 {
        if v <= 3 {
            if v == 0 {
                0
            } else {
                2
            }
        } else {
            4
        }
    } else {
        8
    }
}

fn estimate_rotate(
    vertex_data: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    k: usize,
    group_size: usize,
) -> usize {
    let mut sizes = [0usize; 8];
    let mut offset = k;
    let mut last = u32::from_le_bytes(vertex_data[offset..offset + 4].try_into().unwrap());

    for i in (0..vertex_count).step_by(group_size) {
        let mut bitg = 0u32;
        let end = (i + group_size).min(vertex_count);

        for _ in i..end {
            let v = u32::from_le_bytes(vertex_data[offset..offset + 4].try_into().unwrap());
            bitg |= v ^ last;
            last = v;
            offset += vertex_size;
        }

        for (j, size_slot) in sizes.iter_mut().enumerate() {
            let bitr = rotate_left32(bitg, j as u32);
            *size_slot += estimate_bits((bitr & 0xff) as u8)
                + estimate_bits(((bitr >> 8) & 0xff) as u8)
                + estimate_bits(((bitr >> 16) & 0xff) as u8)
                + estimate_bits(((bitr >> 24) & 0xff) as u8);
        }
    }

    let mut best_rot = 0usize;
    for rot in 1..8 {
        if sizes[rot] < sizes[best_rot] {
            best_rot = rot;
        }
    }

    best_rot
}

fn estimate_channel(
    vertex_data: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    k: usize,
    vertex_block_size: usize,
    block_skip: usize,
    max_channel: usize,
    xor_rot: usize,
) -> usize {
    let mut blocks = [0u8; VERTEX_BLOCK_MAX_SIZE * 4];
    let mut last_vertex = [0u8; 256];
    let mut sizes = [0usize; 3];

    for i in (0..vertex_count).step_by(vertex_block_size * block_skip) {
        let block_size = (vertex_count - i).min(vertex_block_size);
        let block_size_aligned = (block_size + BYTE_GROUP_SIZE - 1) & !(BYTE_GROUP_SIZE - 1);

        let prev_idx = if i == 0 { 0 } else { i - 1 };
        last_vertex[..vertex_size]
            .copy_from_slice(&vertex_data[prev_idx * vertex_size..(prev_idx + 1) * vertex_size]);

        if block_size < block_size_aligned {
            for j in 0..4 {
                blocks[j * VERTEX_BLOCK_MAX_SIZE + block_size
                    ..j * VERTEX_BLOCK_MAX_SIZE + block_size_aligned]
                    .fill(0);
            }
        }

        let block_src = &vertex_data[i * vertex_size..];

        for (channel, size_slot) in sizes[..max_channel].iter_mut().enumerate() {
            let ch_enc = if channel == 2 {
                (channel | (xor_rot << 4)) as u8
            } else {
                channel as u8
            };
            encode_deltas(
                &mut blocks,
                block_src,
                block_size,
                vertex_size,
                &last_vertex,
                k,
                ch_enc,
            );

            for j in 0..4 {
                let block = &blocks[j * VERTEX_BLOCK_MAX_SIZE..];
                for ig in (0..block_size).step_by(BYTE_GROUP_SIZE) {
                    let g = &block[ig..ig + BYTE_GROUP_SIZE];
                    let s1 = encode_bytes_group_measure(g, 1);
                    let s2 = encode_bytes_group_measure(g, 2);
                    let s4 = encode_bytes_group_measure(g, 4);
                    let s8 = encode_bytes_group_measure(g, 8);
                    *size_slot += s1.min(s2).min(s4).min(s8);
                }
            }
        }
    }

    let mut best_channel = 0usize;
    for channel in 1..max_channel {
        if sizes[channel] < sizes[best_channel] {
            best_channel = channel;
        }
    }

    if best_channel == 2 {
        best_channel | (xor_rot << 4)
    } else {
        best_channel
    }
}

fn estimate_control_zero(buffer: &[u8], vertex_count_aligned: usize) -> bool {
    (0..vertex_count_aligned)
        .step_by(BYTE_GROUP_SIZE)
        .all(|i| encode_bytes_group_zero(&buffer[i..i + BYTE_GROUP_SIZE]))
}

fn estimate_control(
    buffer: &[u8],
    vertex_count: usize,
    vertex_count_aligned: usize,
    level: u8,
) -> u8 {
    if estimate_control_zero(buffer, vertex_count_aligned) {
        return 2;
    }

    if level == 0 {
        return 1;
    }

    let header_size = (vertex_count_aligned / BYTE_GROUP_SIZE).div_ceil(4);
    let mut est_bytes0 = header_size;
    let mut est_bytes1 = header_size;

    for i in (0..vertex_count_aligned).step_by(BYTE_GROUP_SIZE) {
        let g = &buffer[i..i + BYTE_GROUP_SIZE];
        let s0 = encode_bytes_group_measure(g, 0);
        let s1 = encode_bytes_group_measure(g, 1);
        let s2 = encode_bytes_group_measure(g, 2);
        let s4 = encode_bytes_group_measure(g, 4);
        let s8 = encode_bytes_group_measure(g, 8);

        let s124 = s1.min(s2).min(s4);
        est_bytes0 = est_bytes0.saturating_add(s124.min(s0));
        est_bytes1 = est_bytes1.saturating_add(s124.min(s8));
    }

    if est_bytes0 < vertex_count || est_bytes1 < vertex_count {
        if est_bytes0 < est_bytes1 {
            0
        } else {
            1
        }
    } else {
        3
    }
}

fn encode_vertex_block(
    data: &mut [u8],
    mut pos: usize,
    vertex_data: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    last_vertex: &mut [u8],
    channels: &[u8],
    version: u8,
    level: u8,
) -> Result<usize, CodecError> {
    let mut buffers = [0u8; VERTEX_BLOCK_MAX_SIZE * 4];
    let vertex_count_aligned = (vertex_count + BYTE_GROUP_SIZE - 1) & !(BYTE_GROUP_SIZE - 1);

    let control_size = if version == 0 { 0 } else { vertex_size / 4 };
    if data.len() - pos < control_size {
        return Err(CodecError::InvalidArguments);
    }

    let control_pos = pos;
    data[control_pos..control_pos + control_size].fill(0);
    pos += control_size;

    for k in 0..vertex_size {
        if k % 4 == 0 {
            let ch = if version == 0 { 0 } else { channels[k / 4] };
            encode_deltas(
                &mut buffers,
                vertex_data,
                vertex_count,
                vertex_size,
                last_vertex,
                k,
                ch,
            );
        }

        let plane_start = (k % 4) * VERTEX_BLOCK_MAX_SIZE;

        let ctrl = if version != 0 {
            let c = estimate_control(
                &buffers[plane_start..],
                vertex_count,
                vertex_count_aligned,
                level,
            );
            data[control_pos + k / 4] |= c << ((k % 4) * 2);
            c
        } else {
            0
        };

        if ctrl == 3 {
            if data.len() - pos < vertex_count {
                return Err(CodecError::InvalidArguments);
            }
            data[pos..pos + vertex_count]
                .copy_from_slice(&buffers[plane_start..plane_start + vertex_count]);
            pos += vertex_count;
        } else if ctrl != 2 {
            let bits = if version == 0 {
                &BITS_V0[..]
            } else {
                &BITS_V1[ctrl as usize..ctrl as usize + 4]
            };
            pos = encode_bytes(
                data,
                pos,
                &buffers[plane_start..],
                vertex_count_aligned,
                bits,
            )?;
        }
    }

    let last_start = vertex_size * (vertex_count - 1);
    last_vertex[..vertex_size].copy_from_slice(&vertex_data[last_start..last_start + vertex_size]);

    Ok(pos)
}

fn decode_bytes_group(data: &[u8], mut pos: usize, buffer: &mut [u8], bits: u8) -> usize {
    match bits {
        0 => {
            buffer[..BYTE_GROUP_SIZE].fill(0);
            pos
        }
        1 => {
            let mut var_pos = pos + 2;
            let mut out = 0usize;

            for _ in 0..2 {
                let mut byte = reverse_bits_u8(data[pos]);
                pos += 1;

                for _ in 0..8 {
                    let enc = byte >> 7;
                    byte <<= 1;
                    let is_sent = enc == 1;
                    buffer[out] = if is_sent { data[var_pos] } else { 0 };
                    var_pos += usize::from(is_sent);
                    out += 1;
                }
            }

            var_pos
        }
        2 => {
            let mut var_pos = pos + 4;
            let mut out = 0usize;

            for _ in 0..4 {
                let mut byte = data[pos];
                pos += 1;

                for _ in 0..4 {
                    let enc = byte >> 6;
                    byte <<= 2;
                    let is_sent = enc == 3;
                    buffer[out] = if is_sent { data[var_pos] } else { enc };
                    var_pos += usize::from(is_sent);
                    out += 1;
                }
            }

            var_pos
        }
        4 => {
            let mut var_pos = pos + 8;
            let mut out = 0usize;

            for _ in 0..8 {
                let mut byte = data[pos];
                pos += 1;

                for _ in 0..2 {
                    let enc = byte >> 4;
                    byte <<= 4;
                    let is_sent = enc == 15;
                    buffer[out] = if is_sent { data[var_pos] } else { enc };
                    var_pos += usize::from(is_sent);
                    out += 1;
                }
            }

            var_pos
        }
        8 => {
            buffer[..BYTE_GROUP_SIZE].copy_from_slice(&data[pos..pos + BYTE_GROUP_SIZE]);
            pos + BYTE_GROUP_SIZE
        }
        _ => unreachable!("unexpected bit length"),
    }
}

fn decode_bytes(
    data: &[u8],
    mut pos: usize,
    buffer: &mut [u8],
    buffer_size: usize,
    bits: &[u8],
) -> Result<usize, CodecError> {
    let header_size = (buffer_size / BYTE_GROUP_SIZE).div_ceil(4);
    if data.len() - pos < header_size {
        return Err(CodecError::CorruptStream);
    }

    let header_pos = pos;
    pos += header_size;

    for i in (0..buffer_size).step_by(BYTE_GROUP_SIZE) {
        if data.len() - pos < BYTE_GROUP_DECODE_LIMIT {
            return Err(CodecError::CorruptStream);
        }

        let header_offset = i / BYTE_GROUP_SIZE;
        let bitsk =
            ((data[header_pos + header_offset / 4] >> ((header_offset % 4) * 2)) & 3) as usize;
        pos = decode_bytes_group(data, pos, &mut buffer[i..i + BYTE_GROUP_SIZE], bits[bitsk]);
    }

    Ok(pos)
}

fn decode_deltas4(
    buffer: &[u8],
    transposed: &mut [u8],
    k: usize,
    vertex_count: usize,
    vertex_size: usize,
    last_vertex: &[u8],
    channel: u8,
) -> Result<(), CodecError> {
    match channel & 3 {
        0 => {
            for lane in 0..4 {
                let mut p = last_vertex[lane];
                let mut vertex_offset = k + lane;
                let plane = &buffer[lane * vertex_count..];

                for &d in &plane[..vertex_count] {
                    let v = unzigzag8(d).wrapping_add(p);
                    transposed[vertex_offset] = v;
                    p = v;
                    vertex_offset += vertex_size;
                }
            }
            Ok(())
        }
        1 => {
            for lane in 0..2 {
                let off = lane * 2;
                let mut p = u16::from_le_bytes([last_vertex[off], last_vertex[off + 1]]);
                let mut vertex_offset = k + off;
                let plane0 = &buffer[off * vertex_count..];
                let plane1 = &buffer[(off + 1) * vertex_count..];

                for i in 0..vertex_count {
                    let raw = u16::from_le_bytes([plane0[i], plane1[i]]);
                    let v = unzigzag16(raw).wrapping_add(p);
                    let bytes = v.to_le_bytes();
                    transposed[vertex_offset] = bytes[0];
                    transposed[vertex_offset + 1] = bytes[1];
                    p = v;
                    vertex_offset += vertex_size;
                }
            }
            Ok(())
        }
        2 => {
            let rot = (32 - u32::from(channel >> 4)) & 31;
            let mut p = u32::from_le_bytes(last_vertex[0..4].try_into().unwrap());
            let mut vertex_offset = k;

            for i in 0..vertex_count {
                let raw = u32::from_le_bytes([
                    buffer[i],
                    buffer[vertex_count + i],
                    buffer[vertex_count * 2 + i],
                    buffer[vertex_count * 3 + i],
                ]);
                let v = rotate_left32(raw, rot) ^ p;
                let bytes = v.to_le_bytes();
                transposed[vertex_offset..vertex_offset + 4].copy_from_slice(&bytes);
                p = v;
                vertex_offset += vertex_size;
            }
            Ok(())
        }
        _ => Err(CodecError::CorruptStream),
    }
}

fn decode_vertex_block(
    data: &[u8],
    mut pos: usize,
    vertex_data: &mut [u8],
    vertex_count: usize,
    vertex_size: usize,
    last_vertex: &mut [u8],
    channels: &[u8],
    version: u8,
) -> Result<usize, CodecError> {
    let mut buffer = [0u8; VERTEX_BLOCK_MAX_SIZE * 4];
    let mut transposed = [0u8; VERTEX_BLOCK_SIZE_BYTES];

    let vertex_count_aligned = (vertex_count + BYTE_GROUP_SIZE - 1) & !(BYTE_GROUP_SIZE - 1);

    let control_size = if version == 0 { 0 } else { vertex_size / 4 };
    if data.len() - pos < control_size {
        return Err(CodecError::CorruptStream);
    }

    let control_pos = pos;
    pos += control_size;

    for k in (0..vertex_size).step_by(4) {
        let ctrl_byte = if version == 0 {
            0
        } else {
            data[control_pos + k / 4]
        };

        for j in 0..4 {
            let ctrl = (ctrl_byte >> (j * 2)) & 3;
            let plane_off = j * vertex_count;

            if ctrl == 3 {
                if data.len() - pos < vertex_count {
                    return Err(CodecError::CorruptStream);
                }
                buffer[plane_off..plane_off + vertex_count]
                    .copy_from_slice(&data[pos..pos + vertex_count]);
                pos += vertex_count;
            } else if ctrl == 2 {
                buffer[plane_off..plane_off + vertex_count].fill(0);
            } else {
                let bits = if version == 0 {
                    &BITS_V0[..]
                } else {
                    &BITS_V1[ctrl as usize..ctrl as usize + 4]
                };
                pos = decode_bytes(
                    data,
                    pos,
                    &mut buffer[plane_off..],
                    vertex_count_aligned,
                    bits,
                )?;
            }
        }

        let channel = if version == 0 { 0 } else { channels[k / 4] };
        decode_deltas4(
            &buffer,
            &mut transposed,
            k,
            vertex_count,
            vertex_size,
            &last_vertex[k..k + 4],
            channel,
        )?;
    }

    let block_bytes = vertex_count * vertex_size;
    vertex_data[..block_bytes].copy_from_slice(&transposed[..block_bytes]);
    last_vertex[..vertex_size].copy_from_slice(&transposed[block_bytes - vertex_size..block_bytes]);

    Ok(pos)
}

/// Encodes vertex data into `buffer` using default options (`level = 2, version = V1`).
pub fn encode_vertex_buffer(
    buffer: &mut [u8],
    vertices: &[u8],
    vertex_count: usize,
    vertex_size: usize,
) -> Result<usize, CodecError> {
    encode_vertex_buffer_level(
        buffer,
        vertices,
        vertex_count,
        vertex_size,
        EncodeVertexOptions {
            level: ENCODE_DEFAULT_LEVEL,
            version: EncodeVersion::default(),
        },
    )
}

/// Encodes vertex data into `buffer` with explicit compression `level` (`0..=3` public, `0..=9` internal) and `version`.
pub fn encode_vertex_buffer_level(
    buffer: &mut [u8],
    vertices: &[u8],
    vertex_count: usize,
    vertex_size: usize,
    options: EncodeVertexOptions,
) -> Result<usize, CodecError> {
    validate_vertex_size(vertex_size)?;
    if options.level > 9 {
        return Err(CodecError::InvalidArguments);
    }

    let expected_vertices_len = vertex_count
        .checked_mul(vertex_size)
        .ok_or(CodecError::InvalidArguments)?;
    if vertices.len() < expected_vertices_len {
        return Err(CodecError::InvalidArguments);
    }

    if buffer.is_empty() {
        return Err(CodecError::InvalidArguments);
    }

    let version = options.version as u8;
    let level = options.level;

    buffer[0] = VERTEX_HEADER | version;
    let mut pos = 1usize;

    let mut first_vertex = [0u8; 256];
    if vertex_count > 0 {
        first_vertex[..vertex_size].copy_from_slice(&vertices[..vertex_size]);
    }

    let mut last_vertex = [0u8; 256];
    last_vertex[..vertex_size].copy_from_slice(&first_vertex[..vertex_size]);

    let vertex_block_size = get_vertex_block_size(vertex_size);

    let mut channels = [0u8; 64];
    if version != 0 && level > 1 && vertex_count > 1 {
        for k in (0..vertex_size).step_by(4) {
            let rot = if level >= 3 {
                estimate_rotate(vertices, vertex_count, vertex_size, k, 16)
            } else {
                0
            };
            let channel = estimate_channel(
                vertices,
                vertex_count,
                vertex_size,
                k,
                vertex_block_size,
                3,
                if level >= 3 { 3 } else { 2 },
                rot,
            );
            channels[k / 4] = channel as u8;
        }
    }

    let mut vertex_offset = 0usize;
    while vertex_offset < vertex_count {
        let block_size = (vertex_count - vertex_offset).min(vertex_block_size);
        let block_src = &vertices[vertex_offset * vertex_size..];

        pos = encode_vertex_block(
            buffer,
            pos,
            block_src,
            block_size,
            vertex_size,
            &mut last_vertex[..vertex_size],
            &channels,
            version,
            level,
        )?;
        vertex_offset += block_size;
    }

    let tail_size = vertex_size + if version == 0 { 0 } else { vertex_size / 4 };
    let tail_size_min = if version == 0 {
        TAIL_MIN_SIZE_V0
    } else {
        TAIL_MIN_SIZE_V1
    };
    let tail_size_pad = tail_size.max(tail_size_min);

    if buffer.len() - pos < tail_size_pad {
        return Err(CodecError::InvalidArguments);
    }

    if tail_size < tail_size_pad {
        let pad = tail_size_pad - tail_size;
        buffer[pos..pos + pad].fill(0);
        pos += pad;
    }

    buffer[pos..pos + vertex_size].copy_from_slice(&first_vertex[..vertex_size]);
    pos += vertex_size;

    if version != 0 {
        let ch_len = vertex_size / 4;
        buffer[pos..pos + ch_len].copy_from_slice(&channels[..ch_len]);
        pos += ch_len;
    }

    Ok(pos)
}

/// Returns the worst-case encoded byte size for [`encode_vertex_buffer`].
pub fn encode_vertex_buffer_bound(vertex_count: usize, vertex_size: usize) -> usize {
    assert!(vertex_size > 0 && vertex_size <= 256 && vertex_size.is_multiple_of(4));

    let vertex_block_size = get_vertex_block_size(vertex_size);
    let vertex_block_count = vertex_count.div_ceil(vertex_block_size);

    let vertex_block_control_size = vertex_size / 4;
    let vertex_byte_header_size = (vertex_block_size / BYTE_GROUP_SIZE).div_ceil(4);
    let vertex_byte_data_size = vertex_block_size;

    let tail_size = vertex_size + (vertex_size / 4);
    let tail_size_min = TAIL_MIN_SIZE_V0.max(TAIL_MIN_SIZE_V1);
    let tail_size_pad = tail_size.max(tail_size_min);

    1 + vertex_block_count
        * (vertex_block_control_size
            + vertex_size * (vertex_byte_header_size + vertex_byte_data_size))
        + tail_size_pad
}

/// Decodes vertex data from `buffer` into `destination`.
/// Works in pure `#![no_std]` without `alloc`.
pub fn decode_vertex_buffer(
    destination: &mut [u8],
    vertex_count: usize,
    vertex_size: usize,
    buffer: &[u8],
) -> Result<(), CodecError> {
    validate_vertex_size(vertex_size)?;

    let expected_dest_len = vertex_count
        .checked_mul(vertex_size)
        .ok_or(CodecError::InvalidArguments)?;
    if destination.len() < expected_dest_len {
        return Err(CodecError::InvalidArguments);
    }

    if buffer.is_empty() {
        return Err(CodecError::CorruptStream);
    }

    let data_header = buffer[0];
    if (data_header & 0xf0) != VERTEX_HEADER {
        return Err(CodecError::InvalidHeader);
    }

    let version = data_header & 0x0f;
    if version > MAX_DECODE_VERTEX_VERSION {
        return Err(CodecError::InvalidHeader);
    }

    let tail_size = vertex_size + if version == 0 { 0 } else { vertex_size / 4 };
    let tail_size_min = if version == 0 {
        TAIL_MIN_SIZE_V0
    } else {
        TAIL_MIN_SIZE_V1
    };
    let tail_size_pad = tail_size.max(tail_size_min);

    let mut pos = 1usize;
    let data_end = buffer.len();

    if data_end - pos < tail_size_pad {
        return Err(CodecError::CorruptStream);
    }

    let tail = &buffer[data_end - tail_size..data_end];
    let mut last_vertex = [0u8; 256];
    last_vertex[..vertex_size].copy_from_slice(&tail[..vertex_size]);

    let channels = if version == 0 {
        &[][..]
    } else {
        &tail[vertex_size..]
    };

    let vertex_block_size = get_vertex_block_size(vertex_size);
    let mut vertex_offset = 0usize;

    while vertex_offset < vertex_count {
        let block_size = (vertex_count - vertex_offset).min(vertex_block_size);
        let out_start = vertex_offset * vertex_size;
        let out_end = out_start + block_size * vertex_size;

        pos = decode_vertex_block(
            buffer,
            pos,
            &mut destination[out_start..out_end],
            block_size,
            vertex_size,
            &mut last_vertex[..vertex_size],
            channels,
            version,
        )?;
        vertex_offset += block_size;
    }

    if data_end - pos != tail_size_pad {
        return Err(CodecError::TrailingBytes);
    }

    Ok(())
}

/// Returns the encoded vertex format version from `buffer`, or `Err(CodecError::InvalidHeader)`.
pub fn decode_vertex_version(buffer: &[u8]) -> Result<EncodeVersion, CodecError> {
    if buffer.is_empty() {
        return Err(CodecError::InvalidHeader);
    }

    let header = buffer[0];
    if (header & 0xf0) != VERTEX_HEADER {
        return Err(CodecError::InvalidHeader);
    }

    match header & 0x0f {
        0 => Ok(EncodeVersion::V0),
        1 => Ok(EncodeVersion::V1),
        _ => Err(CodecError::InvalidHeader),
    }
}
