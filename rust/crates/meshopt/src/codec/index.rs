//! Index buffer (`0xe0`/`0xe1`) and index sequence (`0xd0`/`0xd1`) compression and decompression.
//!
//! All functions operate in pure `#![no_std]` without heap allocation using fixed stack FIFOs.

use crate::index::Index;

use super::{
    CodecError, EncodeIndexOptions, EncodeVersion, INDEX_HEADER, MAX_DECODE_INDEX_VERSION,
    SEQUENCE_HEADER,
};

/// Static `codeaux` frequency table appended as a 16-byte tail to encoded index buffers.
const CODE_AUX_ENCODING_TABLE: [u8; 16] = [
    0x00, 0x76, 0x87, 0x56, 0x67, 0x78, 0xa9, 0x86, 0x65, 0x89, 0x68, 0x98, 0x01, 0x69, 0x00, 0x00,
];

const ROTATIONS: [usize; 5] = [0, 1, 2, 0, 1];

type EdgeFifo16 = [[u32; 2]; 16];
type VertexFifo16 = [u32; 16];

#[inline]
fn rotate_triangle(b: u32, c: u32, next: u32) -> usize {
    if b == next {
        1
    } else if c == next {
        2
    } else {
        0
    }
}

#[inline]
fn get_edge_fifo(fifo: &EdgeFifo16, a: u32, b: u32, c: u32, offset: usize) -> Option<usize> {
    let ab = ((a as u64) << 32) | (b as u64);
    let bc = ((b as u64) << 32) | (c as u64);
    let ca = ((c as u64) << 32) | (a as u64);

    for i in 0..16 {
        let index = offset.wrapping_sub(1 + i) & 15;
        let e = ((fifo[index][0] as u64) << 32) | (fifo[index][1] as u64);

        if e == ab {
            return Some(i << 2);
        }
        if e == bc {
            return Some((i << 2) | 1);
        }
        if e == ca {
            return Some((i << 2) | 2);
        }
    }

    None
}

#[inline]
fn push_edge_fifo(fifo: &mut EdgeFifo16, a: u32, b: u32, offset: &mut usize) {
    fifo[*offset] = [a, b];
    *offset = (*offset + 1) & 15;
}

#[inline]
fn get_vertex_fifo(fifo: &VertexFifo16, v: u32, offset: usize) -> Option<usize> {
    for i in 0..16 {
        let index = offset.wrapping_sub(1 + i) & 15;
        if fifo[index] == v {
            return Some(i);
        }
    }

    None
}

#[inline]
fn push_vertex_fifo(fifo: &mut VertexFifo16, v: u32, offset: &mut usize, cond: bool) {
    fifo[*offset] = v;
    *offset = (*offset + usize::from(cond)) & 15;
}

#[inline]
fn encode_vbyte(buffer: &mut [u8], pos: &mut usize, mut v: u32) {
    loop {
        buffer[*pos] = ((v & 127) as u8) | if v > 127 { 128 } else { 0 };
        *pos += 1;
        v >>= 7;
        if v == 0 {
            break;
        }
    }
}

#[inline]
fn decode_vbyte(buffer: &[u8], pos: &mut usize) -> u32 {
    let lead = buffer[*pos];
    *pos += 1;

    if lead < 128 {
        return lead as u32;
    }

    let mut result = (lead & 127) as u32;
    let mut shift = 7u32;

    // Capped at 4 extra bytes (5 bytes total) so malformed streams always terminate.
    for _ in 0..4 {
        let group = buffer[*pos];
        *pos += 1;
        result |= ((group & 127) as u32) << shift;
        shift += 7;

        if group < 128 {
            break;
        }
    }

    result
}

#[inline]
fn encode_index(buffer: &mut [u8], pos: &mut usize, index: u32, last: u32) {
    let d = index.wrapping_sub(last);
    let v = (d << 1) ^ (((d as i32) >> 31) as u32);
    encode_vbyte(buffer, pos, v);
}

#[inline]
fn decode_index(buffer: &[u8], pos: &mut usize, last: u32) -> u32 {
    let v = decode_vbyte(buffer, pos);
    let d = (v >> 1) ^ 0u32.wrapping_sub(v & 1);
    last.wrapping_add(d)
}

#[inline]
fn get_code_aux_index(v: u8, table: &[u8; 16]) -> Option<usize> {
    table.iter().position(|&entry| entry == v)
}

#[inline]
fn write_triangle<T: Index>(destination: &mut [T], tri_idx: usize, a: u32, b: u32, c: u32) {
    let base = tri_idx * 3;
    destination[base] = T::from_u32(a);
    destination[base + 1] = T::from_u32(b);
    destination[base + 2] = T::from_u32(c);
}

/// Encodes a triangle-list index buffer into `buffer` using default options (`version = V1`).
pub fn encode_index_buffer<T: Index>(
    buffer: &mut [u8],
    indices: &[T],
) -> Result<usize, CodecError> {
    encode_index_buffer_with_options(buffer, indices, EncodeIndexOptions::default())
}

/// Encodes a triangle-list index buffer into `buffer` with explicit [`EncodeIndexOptions`].
pub fn encode_index_buffer_with_options<T: Index>(
    buffer: &mut [u8],
    indices: &[T],
    options: EncodeIndexOptions,
) -> Result<usize, CodecError> {
    if !indices.len().is_multiple_of(3) {
        return Err(CodecError::InvalidArguments);
    }

    let tri_count = indices.len() / 3;
    if buffer.len() < 1 + tri_count + 16 {
        return Err(CodecError::InvalidArguments);
    }

    let ver = options.version as u8;
    buffer[0] = INDEX_HEADER | ver;

    let mut edgefifo: EdgeFifo16 = [[0xffff_ffff; 2]; 16];
    let mut vertexfifo: VertexFifo16 = [0xffff_ffff; 16];
    let mut edgefifooffset = 0usize;
    let mut vertexfifooffset = 0usize;

    let mut next = 0u32;
    let mut last = 0u32;

    let mut code_pos = 1usize;
    let mut data_pos = 1 + tri_count;
    let data_safe_end = buffer.len() - 16;

    let fecmax = if ver >= 1 { 13usize } else { 15usize };

    for i in (0..indices.len()).step_by(3) {
        if data_pos > data_safe_end {
            return Err(CodecError::InvalidArguments);
        }

        let i0 = indices[i].to_u32();
        let i1 = indices[i + 1].to_u32();
        let i2 = indices[i + 2].to_u32();

        if let Some(fer) =
            get_edge_fifo(&edgefifo, i0, i1, i2, edgefifooffset).filter(|&fer| (fer >> 2) < 15)
        {
            let order = &ROTATIONS[fer & 3..];
            let tri = [i0, i1, i2];
            let a = tri[order[0]];
            let b = tri[order[1]];
            let c = tri[order[2]];

            let fe = fer >> 2;
            let fc = get_vertex_fifo(&vertexfifo, c, vertexfifooffset);

            let mut fec = match fc {
                Some(fc_val) if (1..fecmax).contains(&fc_val) => fc_val,
                _ if c == next => {
                    next = next.wrapping_add(1);
                    0
                }
                _ => 15,
            };

            if fec == 15 && ver >= 1 {
                if c.wrapping_add(1) == last {
                    fec = 13;
                    last = c;
                }
                if c == last.wrapping_add(1) {
                    fec = 14;
                    last = c;
                }
            }

            buffer[code_pos] = ((fe << 4) | fec) as u8;
            code_pos += 1;

            if fec == 15 {
                encode_index(buffer, &mut data_pos, c, last);
                last = c;
            }

            if fec == 0 || fec >= fecmax {
                push_vertex_fifo(&mut vertexfifo, c, &mut vertexfifooffset, true);
            }

            push_edge_fifo(&mut edgefifo, c, b, &mut edgefifooffset);
            push_edge_fifo(&mut edgefifo, a, c, &mut edgefifooffset);
            continue;
        }

        let rotation = rotate_triangle(i1, i2, next);
        let order = &ROTATIONS[rotation..];
        let tri = [i0, i1, i2];
        let a = tri[order[0]];
        let b = tri[order[1]];
        let c = tri[order[2]];

        let mut reset = false;
        if a == 0 && b == 1 && c == 2 && next > 0 && ver >= 1 {
            reset = true;
            next = 0;
            vertexfifo = [0xffff_ffff; 16];
        }

        let fb = get_vertex_fifo(&vertexfifo, b, vertexfifooffset);
        let fc = get_vertex_fifo(&vertexfifo, c, vertexfifooffset);

        let fea = if a == next {
            next = next.wrapping_add(1);
            0
        } else {
            15
        };
        let feb = match fb {
            Some(fb_val) if fb_val < 14 => fb_val + 1,
            _ if b == next => {
                next = next.wrapping_add(1);
                0
            }
            _ => 15,
        };
        let fec = match fc {
            Some(fc_val) if fc_val < 14 => fc_val + 1,
            _ if c == next => {
                next = next.wrapping_add(1);
                0
            }
            _ => 15,
        };

        let codeaux = ((feb << 4) | fec) as u8;
        let codeauxindex = get_code_aux_index(codeaux, &CODE_AUX_ENCODING_TABLE);

        if let Some(idx) = codeauxindex.filter(|&idx| fea == 0 && idx < 14 && !reset) {
            buffer[code_pos] = ((15 << 4) | idx) as u8;
            code_pos += 1;
        } else {
            buffer[code_pos] = ((15 << 4) | 14 | fea) as u8;
            code_pos += 1;
            buffer[data_pos] = codeaux;
            data_pos += 1;
        }

        if fea == 15 {
            encode_index(buffer, &mut data_pos, a, last);
            last = a;
        }
        if feb == 15 {
            encode_index(buffer, &mut data_pos, b, last);
            last = b;
        }
        if fec == 15 {
            encode_index(buffer, &mut data_pos, c, last);
            last = c;
        }

        if fea == 0 || fea == 15 {
            push_vertex_fifo(&mut vertexfifo, a, &mut vertexfifooffset, true);
        }
        if feb == 0 || feb == 15 {
            push_vertex_fifo(&mut vertexfifo, b, &mut vertexfifooffset, true);
        }
        if fec == 0 || fec == 15 {
            push_vertex_fifo(&mut vertexfifo, c, &mut vertexfifooffset, true);
        }

        push_edge_fifo(&mut edgefifo, b, a, &mut edgefifooffset);
        push_edge_fifo(&mut edgefifo, c, b, &mut edgefifooffset);
        push_edge_fifo(&mut edgefifo, a, c, &mut edgefifooffset);
    }

    if data_pos > data_safe_end {
        return Err(CodecError::InvalidArguments);
    }

    buffer[data_pos..data_pos + 16].copy_from_slice(&CODE_AUX_ENCODING_TABLE);
    Ok(data_pos + 16)
}

/// Returns the worst-case encoded byte size for [`encode_index_buffer`].
pub fn encode_index_buffer_bound(index_count: usize, vertex_count: usize) -> usize {
    let mut vertex_bits = 1u32;
    while vertex_bits < 32 && vertex_count > (1usize << vertex_bits) {
        vertex_bits += 1;
    }

    let vertex_groups = (vertex_bits + 1).div_ceil(7);
    1 + (index_count / 3) * (2 + 3 * vertex_groups as usize) + 16
}

/// Decodes a compressed index buffer into `destination`.
/// Works in pure `#![no_std]` without `alloc`.
pub fn decode_index_buffer<T: Index>(
    destination: &mut [T],
    buffer: &[u8],
) -> Result<(), CodecError> {
    if !destination.len().is_multiple_of(3) {
        return Err(CodecError::InvalidArguments);
    }

    let tri_count = destination.len() / 3;
    if buffer.len() < 1 + tri_count + 16 {
        return Err(CodecError::CorruptStream);
    }

    if (buffer[0] & 0xf0) != INDEX_HEADER {
        return Err(CodecError::InvalidHeader);
    }

    let version = buffer[0] & 0x0f;
    if version > MAX_DECODE_INDEX_VERSION {
        return Err(CodecError::InvalidHeader);
    }

    let mut edgefifo: EdgeFifo16 = [[0xffff_ffff; 2]; 16];
    let mut vertexfifo: VertexFifo16 = [0xffff_ffff; 16];
    let mut edgefifooffset = 0usize;
    let mut vertexfifooffset = 0usize;

    let mut next = 0u32;
    let mut last = 0u32;

    let fecmax = if version >= 1 { 13usize } else { 15usize };

    let code_end = 1 + tri_count;
    let mut data_pos = code_end;
    let data_safe_end = buffer.len() - 16;
    let codeaux_table = &buffer[data_safe_end..];

    for (tri_idx, &codetri) in buffer[1..code_end].iter().enumerate() {
        if codetri < 0xf0 {
            let fe = (codetri >> 4) as usize;
            let edge_idx = edgefifooffset.wrapping_sub(1 + fe) & 15;
            let a = edgefifo[edge_idx][0];
            let b = edgefifo[edge_idx][1];
            let c: u32;

            let fec = (codetri & 15) as usize;

            if fec < fecmax {
                let cf = vertexfifo[vertexfifooffset.wrapping_sub(1 + fec) & 15];
                c = if fec == 0 { next } else { cf };
                let fec0 = fec == 0;
                next = next.wrapping_add(u32::from(fec0));
                push_vertex_fifo(&mut vertexfifo, c, &mut vertexfifooffset, fec0);
            } else {
                if data_pos > data_safe_end {
                    return Err(CodecError::CorruptStream);
                }

                c = if fec != 15 {
                    last.wrapping_add((fec as i32 * 2 - 27) as u32)
                } else {
                    decode_index(buffer, &mut data_pos, last)
                };
                last = c;

                push_vertex_fifo(&mut vertexfifo, c, &mut vertexfifooffset, true);
            }

            push_edge_fifo(&mut edgefifo, c, b, &mut edgefifooffset);
            push_edge_fifo(&mut edgefifo, a, c, &mut edgefifooffset);

            write_triangle(destination, tri_idx, a, b, c);
        } else if codetri < 0xfe {
            let codeaux = codeaux_table[(codetri & 15) as usize];
            let feb = (codeaux >> 4) as usize;
            let fec = (codeaux & 15) as usize;

            let a = next;
            next = next.wrapping_add(1);

            let bf = vertexfifo[vertexfifooffset.wrapping_sub(feb) & 15];
            let b = if feb == 0 { next } else { bf };
            let feb0 = feb == 0;
            next = next.wrapping_add(u32::from(feb0));

            let cf = vertexfifo[vertexfifooffset.wrapping_sub(fec) & 15];
            let c = if fec == 0 { next } else { cf };
            let fec0 = fec == 0;
            next = next.wrapping_add(u32::from(fec0));

            write_triangle(destination, tri_idx, a, b, c);

            push_vertex_fifo(&mut vertexfifo, a, &mut vertexfifooffset, true);
            push_vertex_fifo(&mut vertexfifo, b, &mut vertexfifooffset, feb0);
            push_vertex_fifo(&mut vertexfifo, c, &mut vertexfifooffset, fec0);

            push_edge_fifo(&mut edgefifo, b, a, &mut edgefifooffset);
            push_edge_fifo(&mut edgefifo, c, b, &mut edgefifooffset);
            push_edge_fifo(&mut edgefifo, a, c, &mut edgefifooffset);
        } else {
            if data_pos > data_safe_end {
                return Err(CodecError::CorruptStream);
            }

            let codeaux = buffer[data_pos];
            data_pos += 1;

            let fea = if codetri == 0xfe { 0usize } else { 15usize };
            let feb = (codeaux >> 4) as usize;
            let fec = (codeaux & 15) as usize;

            if codeaux == 0 {
                next = 0;
            }

            let mut a = if fea == 0 {
                let v = next;
                next = next.wrapping_add(1);
                v
            } else {
                0
            };
            let mut b = if feb == 0 {
                let v = next;
                next = next.wrapping_add(1);
                v
            } else {
                vertexfifo[vertexfifooffset.wrapping_sub(feb) & 15]
            };
            let mut c = if fec == 0 {
                let v = next;
                next = next.wrapping_add(1);
                v
            } else {
                vertexfifo[vertexfifooffset.wrapping_sub(fec) & 15]
            };

            if fea == 15 {
                a = decode_index(buffer, &mut data_pos, last);
                last = a;
            }
            if feb == 15 {
                b = decode_index(buffer, &mut data_pos, last);
                last = b;
            }
            if fec == 15 {
                c = decode_index(buffer, &mut data_pos, last);
                last = c;
            }

            write_triangle(destination, tri_idx, a, b, c);

            push_vertex_fifo(&mut vertexfifo, a, &mut vertexfifooffset, true);
            push_vertex_fifo(
                &mut vertexfifo,
                b,
                &mut vertexfifooffset,
                feb == 0 || feb == 15,
            );
            push_vertex_fifo(
                &mut vertexfifo,
                c,
                &mut vertexfifooffset,
                fec == 0 || fec == 15,
            );

            push_edge_fifo(&mut edgefifo, b, a, &mut edgefifooffset);
            push_edge_fifo(&mut edgefifo, c, b, &mut edgefifooffset);
            push_edge_fifo(&mut edgefifo, a, c, &mut edgefifooffset);
        }
    }

    if data_pos != data_safe_end {
        return Err(CodecError::TrailingBytes);
    }

    Ok(())
}

/// Returns the encoded index format version from `buffer`.
pub fn decode_index_version(buffer: &[u8]) -> Result<EncodeVersion, CodecError> {
    if buffer.is_empty() {
        return Err(CodecError::InvalidHeader);
    }

    let header = buffer[0];
    if (header & 0xf0) != INDEX_HEADER && (header & 0xf0) != SEQUENCE_HEADER {
        return Err(CodecError::InvalidHeader);
    }

    match header & 0x0f {
        0 => Ok(EncodeVersion::V0),
        1 => Ok(EncodeVersion::V1),
        _ => Err(CodecError::InvalidHeader),
    }
}

/// Encodes an arbitrary index sequence into `buffer` using default options (`version = V1`).
pub fn encode_index_sequence<T: Index>(
    buffer: &mut [u8],
    indices: &[T],
) -> Result<usize, CodecError> {
    encode_index_sequence_with_options(buffer, indices, EncodeIndexOptions::default())
}

/// Encodes an arbitrary index sequence into `buffer` with explicit [`EncodeIndexOptions`].
pub fn encode_index_sequence_with_options<T: Index>(
    buffer: &mut [u8],
    indices: &[T],
    options: EncodeIndexOptions,
) -> Result<usize, CodecError> {
    if buffer.len() < 1 + indices.len() + 4 {
        return Err(CodecError::InvalidArguments);
    }

    buffer[0] = SEQUENCE_HEADER | (options.version as u8);

    let mut last = [0u32; 2];
    let mut current = 0usize;

    let mut data_pos = 1usize;
    let data_safe_end = buffer.len() - 4;

    for &idx in indices {
        if data_pos >= data_safe_end {
            return Err(CodecError::InvalidArguments);
        }

        let index = idx.to_u32();
        let cd = index.wrapping_sub(last[current]) as i32;
        if cd.unsigned_abs() >= 30 {
            current ^= 1;
        }

        let d = index.wrapping_sub(last[current]);
        let v = (d << 1) ^ (((d as i32) >> 31) as u32);

        encode_vbyte(buffer, &mut data_pos, (v << 1) | (current as u32));
        last[current] = index;
    }

    if data_pos > data_safe_end {
        return Err(CodecError::InvalidArguments);
    }

    buffer[data_pos..data_pos + 4].fill(0);
    Ok(data_pos + 4)
}

/// Returns the worst-case encoded byte size for [`encode_index_sequence`].
pub fn encode_index_sequence_bound(index_count: usize, vertex_count: usize) -> usize {
    let mut vertex_bits = 1u32;
    while vertex_bits < 32 && vertex_count > (1usize << vertex_bits) {
        vertex_bits += 1;
    }

    let vertex_groups = (vertex_bits + 2).div_ceil(7);
    1 + index_count * (vertex_groups as usize) + 4
}

/// Decodes a compressed index sequence into `destination`.
/// Works in pure `#![no_std]` without `alloc`.
pub fn decode_index_sequence<T: Index>(
    destination: &mut [T],
    buffer: &[u8],
) -> Result<(), CodecError> {
    if buffer.len() < 1 + destination.len() + 4 {
        return Err(CodecError::CorruptStream);
    }

    if (buffer[0] & 0xf0) != SEQUENCE_HEADER {
        return Err(CodecError::InvalidHeader);
    }

    let version = buffer[0] & 0x0f;
    if version > MAX_DECODE_INDEX_VERSION {
        return Err(CodecError::InvalidHeader);
    }

    let mut data_pos = 1usize;
    let data_safe_end = buffer.len() - 4;
    let mut last = [0u32; 2];

    for dst in destination.iter_mut() {
        if data_pos >= data_safe_end {
            return Err(CodecError::CorruptStream);
        }

        let mut v = decode_vbyte(buffer, &mut data_pos);
        let current = (v & 1) as usize;
        v >>= 1;

        let d = (v >> 1) ^ 0u32.wrapping_sub(v & 1);
        let index = last[current].wrapping_add(d);
        last[current] = index;

        *dst = T::from_u32(index);
    }

    if data_pos != data_safe_end {
        return Err(CodecError::TrailingBytes);
    }

    Ok(())
}
