//! Headerless meshlet compression and decompression.

use crate::index::{MeshletTriangle, MeshletVertex};

use super::CodecError;

#[cfg(feature = "alloc")]
type EdgeFifo8 = [[u32; 2]; 8];

#[cfg(feature = "alloc")]
#[inline]
fn rotate_triangle(a: u32, b: u32, c: u32) -> usize {
    if a > b && a > c {
        1
    } else if b > c {
        2
    } else {
        0
    }
}

#[cfg(feature = "alloc")]
#[inline]
fn get_edge_fifo8(fifo: &EdgeFifo8, a: u32, b: u32, c: u32, offset: usize) -> Option<usize> {
    for i in 0..8 {
        let index = offset.wrapping_sub(1).wrapping_sub(i) & 7;
        let [e0, e1] = fifo[index];

        if e0 == a && e1 == b {
            return Some(i << 2);
        }
        if e0 == b && e1 == c {
            return Some((i << 2) | 1);
        }
        if e0 == c && e1 == a {
            return Some((i << 2) | 2);
        }
    }

    None
}

#[cfg(feature = "alloc")]
#[inline]
fn push_edge_fifo8(fifo: &mut EdgeFifo8, a: u32, b: u32, offset: &mut usize) {
    fifo[*offset] = [a, b];
    *offset = (*offset + 1) & 7;
}

#[cfg(feature = "alloc")]
fn encode_triangles(
    codes: &mut [u8],
    extra: &mut [u8],
    triangles: &[u8],
    triangle_count: usize,
) -> usize {
    const ROTATIONS: [usize; 5] = [0, 1, 2, 0, 1];

    let mut edge_fifo: EdgeFifo8 = [[u32::MAX; 2]; 8];
    let mut edge_fifo_offset = 0usize;
    let mut next = 0u32;

    codes[..triangle_count.div_ceil(2)].fill(0);

    let mut extra_len = 0usize;

    for i in 0..triangle_count {
        let t0 = u32::from(triangles[i * 3]);
        let t1 = u32::from(triangles[i * 3 + 1]);
        let t2 = u32::from(triangles[i * 3 + 2]);

        let fer = get_edge_fifo8(&edge_fifo, t0, t1, t2, edge_fifo_offset);

        if let Some(fer) = fer.filter(|&f| (f >> 2) < 6) {
            let order = &ROTATIONS[(fer & 3)..];
            let a = u32::from(triangles[i * 3 + order[0]]);
            let b = u32::from(triangles[i * 3 + order[1]]);
            let c = u32::from(triangles[i * 3 + order[2]]);

            let fec = if c == next {
                next += 1;
                0
            } else {
                1
            };

            let code = ((fer >> 2) * 2 + fec) as u8;
            codes[i / 2] |= code << ((i & 1) * 4);

            if fec != 0 {
                extra[extra_len] = c as u8;
                extra_len += 1;
            }

            push_edge_fifo8(&mut edge_fifo, c, b, &mut edge_fifo_offset);
            push_edge_fifo8(&mut edge_fifo, a, c, &mut edge_fifo_offset);
        } else {
            let rotation = rotate_triangle(t0, t1, t2);
            let order = &ROTATIONS[rotation..];
            let a = u32::from(triangles[i * 3 + order[0]]);
            let b = u32::from(triangles[i * 3 + order[1]]);
            let c = u32::from(triangles[i * 3 + order[2]]);

            let fea = if a == next && b == next + 1 && c == next + 2 {
                next += 1;
                0
            } else {
                1
            };
            let feb = if b == next && c == next + 1 {
                next += 1;
                0
            } else {
                1
            };
            let fec = if c == next {
                next += 1;
                0
            } else {
                1
            };

            debug_assert!(fea == 1 || feb == 0);
            debug_assert!(feb == 1 || fec == 0);

            let code = (12 + fea + feb + fec) as u8;
            codes[i / 2] |= code << ((i & 1) * 4);

            if fea != 0 {
                extra[extra_len] = a as u8;
                extra_len += 1;
            }
            if feb != 0 {
                extra[extra_len] = b as u8;
                extra_len += 1;
            }
            if fec != 0 {
                extra[extra_len] = c as u8;
                extra_len += 1;
            }

            push_edge_fifo8(&mut edge_fifo, c, b, &mut edge_fifo_offset);
            push_edge_fifo8(&mut edge_fifo, a, c, &mut edge_fifo_offset);
        }
    }

    extra_len
}

#[cfg(feature = "alloc")]
fn encode_vertices(ctrl: &mut [u8], data: &mut [u8], vertices: &[u32]) -> usize {
    let vertex_count = vertices.len();
    ctrl[..vertex_count.div_ceil(4)].fill(0);

    let mut data_len = 0usize;
    let mut last = u32::MAX;

    for i in (0..vertex_count).step_by(4) {
        let mut gv = [0u32; 4];

        for k in 0..4 {
            if i + k < vertex_count {
                let d = vertices[i + k].wrapping_sub(last).wrapping_sub(1);
                let v = (d << 1) ^ ((d as i32 >> 31) as u32);
                gv[k] = v;
                last = vertices[i + k];
            }
        }

        // If any value needs 4 bytes, or if *all* values need 3 bytes, use 4 bytes for all values.
        let use4 = (gv[0] | gv[1] | gv[2] | gv[3]) > 0x00ff_ffff
            || (gv[0] > 0xffff && gv[1] > 0xffff && gv[2] > 0xffff && gv[3] > 0xffff);

        for (k, &v) in gv.iter().enumerate() {
            let code: u8 = if use4 {
                3
            } else if v == 0 {
                0
            } else if v < 256 {
                1
            } else if v < 65536 {
                2
            } else {
                3
            };

            if code > 0 {
                data[data_len] = (v & 0xff) as u8;
                data_len += 1;
            }
            if code > 1 {
                data[data_len] = ((v >> 8) & 0xff) as u8;
                data_len += 1;
            }
            if code > 2 {
                data[data_len] = ((v >> 16) & 0xff) as u8;
                data_len += 1;
            }
            if use4 {
                data[data_len] = ((v >> 24) & 0xff) as u8;
                data_len += 1;
            }

            ctrl[i / 4] |= ((code & 1) << k) | ((code >> 1) << (k + 4));
        }
    }

    data_len
}

/// Encodes a single meshlet's vertex references and micro-triangle indices into `buffer`.
#[cfg(feature = "alloc")]
pub fn encode_meshlet(
    buffer: &mut [u8],
    vertices: Option<&[u32]>,
    triangles: &[u8],
    triangle_count: usize,
) -> Result<usize, CodecError> {
    let vertices = vertices.unwrap_or(&[]);
    let vertex_count = vertices.len();

    if vertex_count > 256 || triangle_count > 256 || triangles.len() < triangle_count * 3 {
        return Err(CodecError::InvalidArguments);
    }

    let mut codes = [0u8; 256 / 2];
    let mut extra = [0u8; 256 * 3];
    let codes_size = triangle_count.div_ceil(2);
    let extra_size = encode_triangles(&mut codes, &mut extra, triangles, triangle_count);

    let mut ctrl = [0u8; 256 / 4];
    let mut data = [0u8; 256 * 4];
    let ctrl_size = vertex_count.div_ceil(4);
    let data_size = encode_vertices(&mut ctrl, &mut data, vertices);

    let gap_size = 16usize.saturating_sub(codes_size + ctrl_size);
    let result = codes_size + extra_size + ctrl_size + data_size + gap_size;

    if result > buffer.len() {
        return Err(CodecError::InvalidArguments);
    }

    let mut offset = 0usize;
    buffer[offset..offset + data_size].copy_from_slice(&data[..data_size]);
    offset += data_size;
    buffer[offset..offset + extra_size].copy_from_slice(&extra[..extra_size]);
    offset += extra_size;
    buffer[offset..offset + gap_size].fill(0);
    offset += gap_size;
    buffer[offset..offset + ctrl_size].copy_from_slice(&ctrl[..ctrl_size]);
    offset += ctrl_size;
    buffer[offset..offset + codes_size].copy_from_slice(&codes[..codes_size]);

    Ok(result)
}

/// Returns the worst-case encoded byte size for [`encode_meshlet`].
pub fn encode_meshlet_bound(max_vertices: usize, max_triangles: usize) -> usize {
    let codes_size = max_triangles.div_ceil(2);
    let extra_size = max_triangles * 3;
    let ctrl_size = max_vertices.div_ceil(4);
    let data_size = ctrl_size * 16;
    let gap_size = 16usize.saturating_sub(codes_size + ctrl_size);

    codes_size + extra_size + ctrl_size + data_size + gap_size
}

fn decode_vertices<V: MeshletVertex>(
    mut vertices: Option<&mut [V]>,
    vertex_count: usize,
    ctrl: &[u8],
    buffer: &[u8],
    bound: usize,
) -> Result<usize, CodecError> {
    let mut pos = 0usize;
    let mut last = u32::MAX;
    let mut i = 0usize;

    while i < vertex_count {
        if pos > bound {
            return Err(CodecError::CorruptStream);
        }

        let code4 = ctrl[i / 4];

        for k in 0..4 {
            let code = ((code4 >> k) & 1) | ((code4 >> (k + 3)) & 2);
            let length = if code4 == 0xff { 4 } else { code as usize };

            // `pos <= bound` and `bound + 16 <= buffer.len()`, and `pos` advances by at most 12
            // before the last lane, so reading 4 bytes is always in bounds.
            let word = u32::from_le_bytes([
                buffer[pos],
                buffer[pos + 1],
                buffer[pos + 2],
                buffer[pos + 3],
            ]);
            let mask = if length == 4 {
                u32::MAX
            } else {
                (1u32 << (8 * length)) - 1
            };
            let v = word & mask;

            let d = (v >> 1) ^ (v & 1).wrapping_neg();
            let r = last.wrapping_add(d).wrapping_add(1);

            if i + k < vertex_count {
                if let Some(verts) = vertices.as_deref_mut() {
                    verts[i + k] = V::from_u32(r);
                }
            }

            pos += length;
            last = r;
        }

        i += 4;
    }

    Ok(pos)
}

fn decode_triangles<T: MeshletTriangle>(
    triangles: &mut [T],
    triangle_count: usize,
    codes: &[u8],
    buffer: &[u8],
    mut pos: usize,
    bound: usize,
) -> Result<usize, CodecError> {
    let mut next = 0u32;
    let mut fifo = [0u32; 3]; // two edge fifo entries in one u32: 0xcbac

    for (i, dst) in triangles.iter_mut().take(triangle_count).enumerate() {
        if pos > bound {
            return Err(CodecError::CorruptStream);
        }

        let code = ((codes[i / 2] >> ((i & 1) * 4)) & 0xf) as u32;
        let tri = if code < 12 {
            let mut edge = fifo[(code / 4) as usize];
            edge >>= (code << 3) & 16;

            let ec = (code & 1) as usize;
            let e = u32::from(buffer[pos]);
            let c = if ec != 0 { e } else { next };
            pos += ec;
            next += 1 - ec as u32;

            ((edge & 0xff) << 16) | (edge & 0xff00) | c | (c << 24)
        } else {
            let fea = usize::from(code > 12);
            let feb = usize::from(code > 13);
            let fec = usize::from(code > 14);

            let ea = u32::from(buffer[pos]);
            let a = if fea != 0 { ea } else { next };
            pos += fea;
            next += 1 - fea as u32;

            let eb = u32::from(buffer[pos]);
            let b = if feb != 0 { eb } else { next };
            pos += feb;
            next += 1 - feb as u32;

            let ec = u32::from(buffer[pos]);
            let c = if fec != 0 { ec } else { next };
            pos += fec;
            next += 1 - fec as u32;

            c | (a << 8) | (b << 16) | (c << 24)
        };

        *dst = T::from_packed_u32(tri >> 8);

        fifo[2] = fifo[1];
        fifo[1] = fifo[0];
        fifo[0] = tri;
    }

    Ok(pos)
}

fn decode_meshlet_impl<V: MeshletVertex, T: MeshletTriangle>(
    vertices: Option<&mut [V]>,
    vertex_count: usize,
    triangles: &mut [T],
    triangle_count: usize,
    buffer: &[u8],
) -> Result<(), CodecError> {
    let codes_size = triangle_count.div_ceil(2);
    let ctrl_size = vertex_count.div_ceil(4);
    let gap_size = 16usize.saturating_sub(codes_size + ctrl_size);

    if buffer.len() < codes_size + ctrl_size + gap_size {
        return Err(CodecError::CorruptStream);
    }

    let end = buffer.len();
    let codes_start = end - codes_size;
    let ctrl_start = codes_start - ctrl_size;
    let bound = ctrl_start - gap_size;

    let codes = &buffer[codes_start..end];
    let ctrl = &buffer[ctrl_start..codes_start];

    let pos = decode_vertices(vertices, vertex_count, ctrl, buffer, bound)?;
    let pos = decode_triangles(triangles, triangle_count, codes, buffer, pos, bound)?;

    if pos == bound {
        Ok(())
    } else {
        Err(CodecError::TrailingBytes)
    }
}

/// Decodes a compressed meshlet into caller-provided `vertices` and `triangles` buffers.
/// Works in pure `#![no_std]` without `alloc`.
pub fn decode_meshlet<V: MeshletVertex, T: MeshletTriangle>(
    vertices: Option<&mut [V]>,
    vertex_count: usize,
    triangles: &mut [T],
    triangle_count: usize,
    buffer: &[u8],
) -> Result<(), CodecError> {
    if vertex_count > 256 || triangle_count > 256 {
        return Err(CodecError::InvalidArguments);
    }

    let req_v_bytes = (vertex_count * V::BYTE_SIZE + 3) & !3;
    match &vertices {
        None if vertex_count != 0 => return Err(CodecError::InvalidArguments),
        Some(v) if v.len() * V::BYTE_SIZE < req_v_bytes => {
            return Err(CodecError::InvalidArguments)
        }
        _ => {}
    }

    let req_t_bytes = (triangle_count * T::BYTE_SIZE + 3) & !3;
    if triangles.len() * T::BYTE_SIZE < req_t_bytes {
        return Err(CodecError::InvalidArguments);
    }

    decode_meshlet_impl(vertices, vertex_count, triangles, triangle_count, buffer)
}

/// Decodes a compressed meshlet into 16-byte-aligned `u32` vertex and packed `u32` triangle buffers.
/// Works in pure `#![no_std]` without `alloc`.
pub fn decode_meshlet_raw(
    vertices: Option<&mut [u32]>,
    vertex_count: usize,
    triangles: &mut [u32],
    triangle_count: usize,
    buffer: &[u8],
) -> Result<(), CodecError> {
    if vertex_count > 256 || triangle_count > 256 {
        return Err(CodecError::InvalidArguments);
    }

    let req_v = (vertex_count + 3) & !3;
    match &vertices {
        None if vertex_count != 0 => return Err(CodecError::InvalidArguments),
        Some(v) if v.len() < req_v => return Err(CodecError::InvalidArguments),
        _ => {}
    }

    let req_t = (triangle_count + 3) & !3;
    if triangles.len() < req_t {
        return Err(CodecError::InvalidArguments);
    }

    decode_meshlet_impl(vertices, vertex_count, triangles, triangle_count, buffer)
}
