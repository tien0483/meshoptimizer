//! Triangle stripification and unstripification.

use alloc::vec;

use crate::index::{Index, IndexMutGuard, IndexSlice};
use crate::scratch::BumpScratch;
use crate::Error;

const BUFFER_CAPACITY: usize = 12;

fn find_strip_first(buffer: &[[u32; 3]], valence: &[u8], hint: [u32; 3]) -> usize {
    let mut index = 0usize;
    let mut iv = u32::MAX;

    for (i, tri) in buffer.iter().enumerate() {
        if *tri == hint {
            return i;
        }

        let va = valence[tri[0] as usize];
        let vb = valence[tri[1] as usize];
        let vc = valence[tri[2] as usize];
        let v = va.min(vb).min(vc) as u32;

        if v < iv {
            index = i;
            iv = v;
        }
    }

    index
}

fn find_strip_next(buffer: &[[u32; 3]], e0: u32, e1: u32) -> i32 {
    let e = ((e0 as u64) << 32) | (e1 as u64);

    for (i, &[a, b, c]) in buffer.iter().enumerate() {
        let ab = ((a as u64) << 32) | (b as u64);
        let bc = ((b as u64) << 32) | (c as u64);
        let ca = ((c as u64) << 32) | (a as u64);

        if e == ab {
            return ((i as i32) << 2) | 2;
        } else if e == bc {
            return (i as i32) << 2;
        } else if e == ca {
            return ((i as i32) << 2) | 1;
        }
    }

    -1
}

#[inline]
fn count_shared_vertices(tri: [u32; 3], valence: &[u8]) -> u32 {
    let va = valence[tri[0] as usize];
    let vb = valence[tri[1] as usize];
    let vc = valence[tri[2] as usize];
    (va > 1) as u32 + (vb > 1) as u32 + (vc > 1) as u32
}

#[inline]
fn push_strip(dst: &mut [u32], strip_size: &mut usize, val: u32) -> Result<(), Error> {
    if *strip_size >= dst.len() {
        return Err(Error::BufferTooSmall);
    }
    dst[*strip_size] = val;
    *strip_size += 1;
    Ok(())
}

fn stripify_u32(
    destination: &mut [u32],
    indices: &[u32],
    vertex_count: usize,
    restart_index: u32,
) -> Result<usize, Error> {
    let index_count = indices.len();
    if index_count == 0 {
        return Ok(0);
    }
    if vertex_count == 0 {
        return Err(Error::InvalidInput(
            "vertex_count must be > 0 for non-empty mesh",
        ));
    }

    let mut valence = vec![0u8; vertex_count];
    for &idx in indices {
        let v = idx as usize;
        if v >= vertex_count {
            return Err(Error::InvalidInput("vertex index out of bounds"));
        }
        valence[v] = valence[v].wrapping_add(1);
    }

    let mut buffer = [[0u32; 3]; BUFFER_CAPACITY];
    let mut buffer_size = 0usize;
    let mut index_offset = 0usize;

    let mut strip = [0u32; 2];
    let mut parity = 0u32;
    let mut strip_size = 0usize;

    let mut next: i32 = -1;
    let mut skipped = [0u32; 3];

    while buffer_size > 0 || index_offset < index_count {
        while buffer_size < BUFFER_CAPACITY && index_offset < index_count {
            buffer[buffer_size] = [
                indices[index_offset],
                indices[index_offset + 1],
                indices[index_offset + 2],
            ];
            buffer_size += 1;
            index_offset += 3;
        }

        if next >= 0 {
            let i = (next >> 2) as usize;
            let [a, b, c] = buffer[i];
            let v = buffer[i][(next & 3) as usize];

            buffer.copy_within(i + 1..buffer_size, i);
            buffer_size -= 1;

            valence[a as usize] = valence[a as usize].wrapping_sub(1);
            valence[b as usize] = valence[b as usize].wrapping_sub(1);
            valence[c as usize] = valence[c as usize].wrapping_sub(1);

            let cont = if valence[strip[1] as usize] != 0 {
                let (e0, e1) = if parity != 0 {
                    (strip[1], v)
                } else {
                    (v, strip[1])
                };
                find_strip_next(&buffer[..buffer_size], e0, e1)
            } else {
                -1
            };

            let swap = if valence[strip[0] as usize] != 0 {
                let (e0, e1) = if parity != 0 {
                    (v, strip[0])
                } else {
                    (strip[0], v)
                };
                find_strip_next(&buffer[..buffer_size], e0, e1)
            } else {
                -1
            };

            let mut cont_final = cont;
            if cont >= 0 && swap >= 0 {
                let use_swap = count_shared_vertices(buffer[(swap >> 2) as usize], &valence)
                    < count_shared_vertices(buffer[(cont >> 2) as usize], &valence);
                let skipped_idx = if use_swap { cont } else { swap } >> 2;
                skipped = buffer[skipped_idx as usize];
                if use_swap {
                    cont_final = -1;
                }
            }

            if cont_final < 0 && swap >= 0 {
                push_strip(destination, &mut strip_size, strip[0])?;
                push_strip(destination, &mut strip_size, v)?;
                strip[1] = v;
                next = swap;
            } else {
                push_strip(destination, &mut strip_size, v)?;
                strip[0] = strip[1];
                strip[1] = v;
                parity ^= 1;
                next = cont_final;
            }
        } else {
            let i = find_strip_first(&buffer[..buffer_size], &valence, skipped);
            let [mut a, mut b, mut c] = buffer[i];

            buffer.copy_within(i + 1..buffer_size, i);
            buffer_size -= 1;

            valence[a as usize] = valence[a as usize].wrapping_sub(1);
            valence[b as usize] = valence[b as usize].wrapping_sub(1);
            valence[c as usize] = valence[c as usize].wrapping_sub(1);

            let ea = find_strip_next(&buffer[..buffer_size], c, b);
            let eb = find_strip_next(&buffer[..buffer_size], a, c);
            let ec = find_strip_next(&buffer[..buffer_size], b, a);

            let mut mine = i32::MAX;
            if ea >= 0 && mine > ea {
                mine = ea;
            }
            if eb >= 0 && mine > eb {
                mine = eb;
            }
            if ec >= 0 && mine > ec {
                mine = ec;
            }

            if ea == mine {
                next = ea;
            } else if eb == mine {
                let t = a;
                a = b;
                b = c;
                c = t;
                next = eb;
            } else if ec == mine {
                let t = c;
                c = b;
                b = a;
                a = t;
                next = ec;
            }

            if restart_index != 0 {
                if strip_size != 0 {
                    push_strip(destination, &mut strip_size, restart_index)?;
                }
                push_strip(destination, &mut strip_size, a)?;
                push_strip(destination, &mut strip_size, b)?;
                push_strip(destination, &mut strip_size, c)?;

                strip[0] = b;
                strip[1] = c;
                parity = 1;
            } else {
                if strip_size != 0 {
                    push_strip(destination, &mut strip_size, strip[1])?;
                    push_strip(destination, &mut strip_size, a)?;
                }

                let (e0, e1) = if parity != 0 { (c, b) } else { (b, c) };
                push_strip(destination, &mut strip_size, a)?;
                push_strip(destination, &mut strip_size, e0)?;
                push_strip(destination, &mut strip_size, e1)?;

                strip[0] = e0;
                strip[1] = e1;
                parity ^= 1;
            }
        }
    }

    Ok(strip_size)
}

fn unstripify_u32(
    destination: &mut [u32],
    indices: &[u32],
    restart_index: u32,
) -> Result<usize, Error> {
    let index_count = indices.len();
    if index_count == 0 {
        return Ok(0);
    }
    if index_count < 3 {
        return Err(Error::InvalidInput("strip index count must be 0 or >= 3"));
    }

    let mut offset = 0usize;
    let mut start = 0usize;

    for i in 0..index_count {
        if restart_index != 0 && indices[i] == restart_index {
            start = i + 1;
        } else if i - start >= 2 {
            let mut a = indices[i - 2];
            let mut b = indices[i - 1];
            let c = indices[i];

            if ((i - start) & 1) != 0 {
                core::mem::swap(&mut a, &mut b);
            }

            if a != b && a != c && b != c {
                if offset + 3 > destination.len() {
                    return Err(Error::BufferTooSmall);
                }
                destination[offset] = a;
                destination[offset + 1] = b;
                destination[offset + 2] = c;
                offset += 3;
            }
        }
    }

    Ok(offset)
}

/// Converts a vertex-cache-optimized triangle list to a triangle strip.
pub fn stripify<T: Index>(
    destination: &mut [T],
    indices: &[T],
    vertex_count: usize,
    restart_index: u32,
) -> Result<usize, Error> {
    if !indices.len().is_multiple_of(3) {
        return Err(Error::InvalidInput("index count must be a multiple of 3"));
    }
    if indices.is_empty() {
        return Ok(0);
    }

    let mut scratch_src = BumpScratch::new();
    let mut scratch_dst = BumpScratch::new();
    let src = IndexSlice::new(indices, &mut scratch_src)?;
    let mut dst = IndexMutGuard::new(destination, false, &mut scratch_dst)?;
    let len = stripify_u32(
        dst.as_mut_slice(),
        src.as_slice(),
        vertex_count,
        restart_index,
    )?;
    dst.finish();
    Ok(len)
}

/// Returns the worst-case output index count for [`stripify`].
#[inline]
pub fn stripify_bound(index_count: usize) -> usize {
    (index_count / 3) * 5
}

/// Converts a triangle strip back to a triangle list.
pub fn unstripify<T: Index>(
    destination: &mut [T],
    indices: &[T],
    restart_index: u32,
) -> Result<usize, Error> {
    if indices.is_empty() {
        return Ok(0);
    }

    let mut scratch_src = BumpScratch::new();
    let mut scratch_dst = BumpScratch::new();
    let src = IndexSlice::new(indices, &mut scratch_src)?;
    let mut dst = IndexMutGuard::new(destination, false, &mut scratch_dst)?;
    let len = unstripify_u32(dst.as_mut_slice(), src.as_slice(), restart_index)?;
    dst.finish();
    Ok(len)
}

/// Returns the worst-case output index count for [`unstripify`].
#[inline]
pub fn unstripify_bound(index_count: usize) -> usize {
    if index_count == 0 {
        0
    } else {
        (index_count - 2) * 3
    }
}
