//! Core primitives TDD suite: quantization, allocator/scratch, index adapter, vertex streams, and hashing.
#![allow(clippy::excessive_precision, clippy::approx_constant)]

use meshopt::hash::{hash_buckets, hash_lookup, hash_teschner, murmur2, murmur2_bytes, murmur64b};
use meshopt::index::{Index, IndexMutGuard, IndexSlice};
use meshopt::quant::{
    compute_position_exponent, dequantize_half, quantize_float, quantize_half, quantize_snorm,
    quantize_unorm,
};
use meshopt::scratch::{AtomicBlockPool, BumpScratch, Scratch, VecScratch};
use meshopt::stream::{AttributeView, PositionView, VertexStream};
use meshopt::Error;

#[test]
fn test_quantize_float() {
    let zero = 0.0f32;

    assert_eq!(quantize_float(1.2345, 23), 1.2345);
    assert_eq!(quantize_float(1.2345, 16), 1.2344971);
    assert_eq!(quantize_float(1.2345, 8), 1.2343750);
    assert_eq!(quantize_float(1.2345, 4), 1.25);
    assert_eq!(quantize_float(1.2345, 1), 1.0);
    assert_eq!(quantize_float(1.0, 0), 1.0);

    assert_eq!(quantize_float(1.0 / zero, 0), f32::INFINITY);
    assert_eq!(quantize_float(-1.0 / zero, 0), f32::NEG_INFINITY);

    let nanf = quantize_float(zero / zero, 8);
    assert!(nanf.is_nan());

    // -0.0f32 flushes to +0.0f32
    assert_eq!(quantize_float(-0.0, 8).to_bits(), 0x0000_0000);
}

#[test]
fn test_quantize_half() {
    let zero = 0.0f32;

    // normal
    assert_eq!(quantize_half(1.2345), 0x3cf0);

    // overflow
    assert_eq!(quantize_half(65535.0), 0x7c00);
    assert_eq!(quantize_half(-65535.0), 0xfc00);

    // large
    assert_eq!(quantize_half(65000.0), 0x7bef);
    assert_eq!(quantize_half(-65000.0), 0xfbef);

    // small
    assert_eq!(quantize_half(0.125), 0x3000);
    assert_eq!(quantize_half(-0.125), 0xb000);

    // very small
    assert_eq!(quantize_half(1e-4), 0x068e);
    assert_eq!(quantize_half(-1e-4), 0x868e);

    // underflow
    assert_eq!(quantize_half(1e-5), 0x0000);
    assert_eq!(quantize_half(-1e-5), 0x8000);

    // exponent underflow
    assert_eq!(quantize_half(1e-20), 0x0000);
    assert_eq!(quantize_half(-1e-20), 0x8000);

    // exponent overflow
    assert_eq!(quantize_half(1e20), 0x7c00);
    assert_eq!(quantize_half(-1e20), 0xfc00);

    // inf
    assert_eq!(quantize_half(1.0 / zero), 0x7c00);
    assert_eq!(quantize_half(-1.0 / zero), 0xfc00);

    // -0.0 preservation
    assert_eq!(quantize_half(-0.0), 0x8000);

    // nan
    let nanh = quantize_half(zero / zero);
    assert!(nanh == 0x7e00 || nanh == 0xfe00);
}

#[test]
fn test_dequantize_half() {
    let zero = 0.0f32;

    // normal
    assert_eq!(dequantize_half(0x3cf0), 1.234375);

    // large
    assert_eq!(dequantize_half(0x7bef), 64992.0);
    assert_eq!(dequantize_half(0xfbef), -64992.0);

    // small
    assert_eq!(dequantize_half(0x3000), 0.125);
    assert_eq!(dequantize_half(0xb000), -0.125);

    // very small
    assert_eq!(dequantize_half(0x068e), 1.00016594e-4);
    assert_eq!(dequantize_half(0x868e), -1.00016594e-4);

    // denormal & -0.0f preservation on 0x80ff
    assert_eq!(dequantize_half(0x00ff), 0.0);
    assert_eq!(dequantize_half(0x00ff).to_bits(), 0x0000_0000);
    assert_eq!(dequantize_half(0x80ff), 0.0); // -0.0f == 0.0f in IEEE
    assert_eq!(dequantize_half(0x80ff).to_bits(), 0x8000_0000);
    assert_eq!(1.0 / dequantize_half(0x80ff), -1.0 / zero);

    // inf
    assert_eq!(dequantize_half(0x7c00), 1.0 / zero);
    assert_eq!(dequantize_half(0xfc00), -1.0 / zero);

    // nan & payload preservation
    let nanf = dequantize_half(0x7e00);
    assert!(nanf.is_nan());
    assert!(dequantize_half(0x7e01).is_nan());
    assert!(dequantize_half(0xfe01).is_nan());
}

fn validate_position_exponent(
    minv: [f32; 3],
    maxv: [f32; 3],
    min_exponent: i32,
    max_bits: u32,
) -> i32 {
    let exponent = compute_position_exponent(minv, maxv, min_exponent, max_bits);

    let anchor_min = -(1i32 << 23);
    let anchor_max = (1i32 << 23) - 1;
    let range_max = (1u32 << max_bits) - 1;

    let scale = 2.0f32.powi(-exponent);

    for k in 0..3 {
        let lo = minv[k] * scale;
        let hi = maxv[k] * scale;

        let lo_neg = (lo - 0.5).ceil() as i32;
        let lo_pos = (lo + 0.5).floor() as i32;
        assert!(anchor_min <= lo_neg);
        assert!(lo_neg <= lo_pos);
        assert!(lo_pos <= anchor_max);

        let hi_neg = (hi - 0.5).ceil() as i32;
        let hi_pos = (hi + 0.5).floor() as i32;
        assert!(anchor_min <= hi_neg);
        assert!(hi_neg <= hi_pos);
        assert!(hi_pos <= anchor_max);

        assert!(((hi_pos - lo_neg) as u32) <= range_max);
    }

    exponent
}

#[test]
fn test_compute_position_exponent() {
    let minv = [-1.0, 2.0, 10.0];
    let maxv = [1.0, 2.5, 20.0];
    assert_eq!(validate_position_exponent(minv, maxv, -16, 16), -12);
    assert_eq!(validate_position_exponent(minv, maxv, -10, 16), -10);

    let minirr = [-3.14159265, -2.7182818, -1.41321356];
    let maxirr = [3.14159265, 2.7182818, 1.41321356];
    assert_eq!(validate_position_exponent(minirr, maxirr, -16, 16), -13);

    let point = [1000000.0, 0.0, 0.0];
    assert_eq!(validate_position_exponent(point, point, -16, 16), -3);

    let negpoint = [-1000000.0, 0.0, 0.0];
    assert_eq!(validate_position_exponent(negpoint, negpoint, -16, 16), -3);

    let asym_min = [0.0, -1000.0, 0.0];
    let asym_max = [1e-3, 1000.0, 1.0];
    assert_eq!(validate_position_exponent(asym_min, asym_max, -16, 16), -5);

    let zero = [0.0, 0.0, 0.0];
    assert_eq!(validate_position_exponent(zero, zero, -16, 16), -16);

    let range_min = [0.0, 0.0, 0.0];
    let range_max = [65535.0, 0.0, 0.0];
    assert_eq!(validate_position_exponent(range_min, range_max, 0, 16), 0);

    let range_over = [65536.0, 0.0, 0.0];
    assert_eq!(validate_position_exponent(range_min, range_over, 0, 16), 1);

    let range_dgf_min = [0.4, 0.0, 0.0];
    let range_dgf_max = [65535.5625, 0.0, 0.0];
    assert_eq!(
        validate_position_exponent(range_dgf_min, range_dgf_max, 0, 16),
        1
    );

    let range_half_min = [-1.0, 0.0, 0.0];
    let range_half_max = [131069.0, 0.0, 0.0];
    assert_eq!(
        validate_position_exponent(range_half_min, range_half_max, 0, 16),
        2
    );

    let anchor_max = [8388607.0, 0.0, 0.0];
    assert_eq!(validate_position_exponent(anchor_max, anchor_max, 0, 16), 0);

    let anchor_over = [8388608.0, 0.0, 0.0];
    assert_eq!(
        validate_position_exponent(anchor_over, anchor_over, 0, 16),
        1
    );

    let anchor_min = [-8388608.0, 0.0, 0.0];
    assert_eq!(validate_position_exponent(anchor_min, anchor_min, 0, 16), 1);

    let posunit = [1.0, 0.0, 0.0];
    assert_eq!(validate_position_exponent(posunit, posunit, -23, 16), -22);

    let negunit = [-1.0, 0.0, 0.0];
    assert_eq!(validate_position_exponent(negunit, negunit, -23, 16), -22);

    let ties = [0.5, -0.5, 2.5];
    assert_eq!(validate_position_exponent(ties, ties, 0, 16), 0);

    let tie_min = [-0.5, 0.0, 0.0];
    let tie_max = [0.5, 0.0, 0.0];
    assert_eq!(validate_position_exponent(tie_min, tie_max, 0, 16), 0);

    let bits21_max = [2097151.0, 0.0, 0.0];
    assert_eq!(validate_position_exponent(range_min, bits21_max, 0, 21), 0);

    let anchor_half = [8388607.5, 0.0, 0.0];
    assert_eq!(
        validate_position_exponent(anchor_half, anchor_half, 0, 16),
        1
    );
}

#[test]
fn test_quantize_unorm_and_snorm_including_nan() {
    // Review Focus #1: C++ ternary clamping turns NaN into 0 (unorm) and -127 (snorm), NOT NaN
    assert_eq!(quantize_unorm(f32::NAN, 8), 0);
    assert_eq!(quantize_snorm(f32::NAN, 8), -127);

    // Normal & clamping checks
    assert_eq!(quantize_unorm(0.0, 8), 0);
    assert_eq!(quantize_unorm(0.5, 8), 128);
    assert_eq!(quantize_unorm(1.0, 8), 255);
    assert_eq!(quantize_unorm(-0.5, 8), 0);
    assert_eq!(quantize_unorm(1.5, 8), 255);

    assert_eq!(quantize_snorm(0.0, 8), 0);
    assert_eq!(quantize_snorm(0.5, 8), 64);
    assert_eq!(quantize_snorm(-0.5, 8), -64);
    assert_eq!(quantize_snorm(1.0, 8), 127);
    assert_eq!(quantize_snorm(-1.0, 8), -127);
    assert_eq!(quantize_snorm(2.0, 8), 127);
    assert_eq!(quantize_snorm(-2.0, 8), -127);
}

#[test]
fn test_scratch_lifo_and_limits() {
    // VecScratch: max 24 nested blocks, LIFO, overflow guard
    let mut vec_scratch = VecScratch::new();
    assert_eq!(vec_scratch.active_blocks(), 0);

    {
        let mut s = vec_scratch.alloc_nested::<u32>(4).unwrap();
        assert_eq!(s.as_slice(), &[0, 0, 0, 0]);
        s.as_mut_slice()[2] = 42;
        assert_eq!(s[2], 42);
        assert_eq!(vec_scratch.active_blocks(), 1);
    }
    assert_eq!(vec_scratch.active_blocks(), 0);
    {
        let s = vec_scratch.alloc_slice::<u32>(2).unwrap();
        assert_eq!(s.as_slice(), &[0, 0]);
    }
    assert_eq!(vec_scratch.active_blocks(), 0);

    // Overflow guard
    assert_eq!(
        vec_scratch.alloc_slice::<u32>(usize::MAX).err(),
        Some(Error::AllocationOverflow)
    );

    // Nested 24 blocks limit via shared allocation
    let mut guards = Vec::new();
    for i in 0..VecScratch::MAX_BLOCKS {
        let mut g = vec_scratch.alloc_nested::<u32>(2).unwrap();
        g[0] = i as u32;
        guards.push(g);
    }
    assert_eq!(vec_scratch.active_blocks(), 24);
    assert_eq!(
        vec_scratch.alloc_nested::<u32>(1).err(),
        Some(Error::ScratchLimitExceeded)
    );
    // Drop in LIFO order
    while let Some(g) = guards.pop() {
        drop(g);
    }
    assert_eq!(vec_scratch.active_blocks(), 0);

    // BumpScratch: reuse capacity without growing when dropped in LIFO order
    let mut bump = BumpScratch::with_capacity(256);
    let cap = bump.capacity();
    assert!(cap >= 256);
    {
        let mut a = bump.alloc_nested::<u32>(4).unwrap();
        a[0] = 7;
        let mut b = bump.alloc_nested::<u32>(4).unwrap();
        b[0] = 9;
        assert_eq!(a[0], 7);
        assert_eq!(b[0], 9);
        drop(b);
        drop(a);
    }
    assert_eq!(bump.capacity(), cap);
    assert_eq!(
        bump.alloc_slice::<u32>(usize::MAX).err(),
        Some(Error::AllocationOverflow)
    );
}

#[test]
fn test_atomic_block_pool_cache_affinity() {
    // Invalid configs
    assert!(matches!(
        AtomicBlockPool::<64>::new(65, 64),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        AtomicBlockPool::<64>::new(1, 8),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        AtomicBlockPool::<64>::new(2, usize::MAX),
        Err(Error::AllocationOverflow)
    ));

    // Mirror customAllocatorCache(2, 48)
    let pool = AtomicBlockPool::<64>::new(2, 48).unwrap();
    assert_eq!(pool.block_count(), 2);
    assert_eq!(pool.block_size(), 48);
    assert_eq!(pool.free_blocks_mask(), 0b11);
    assert_eq!(pool.fallback_count(), 0);

    let local = pool.local();
    {
        // 36 bytes (9 x f32) fits into the 48-byte block
        let _a = local.alloc_nested::<f32>(9).unwrap();
        assert_eq!(pool.fallback_count(), 0);
        // One block claimed
        assert_eq!(pool.free_blocks_mask().count_ones(), 1);
        let claimed_mask = 0b11 ^ pool.free_blocks_mask();

        // 12 bytes (3 x u32) does NOT fit after 36 bytes (aligned to 48) -> falls back
        let _b = local.alloc_nested::<u32>(3).unwrap();
        assert_eq!(pool.fallback_count(), 1);

        drop(_b);
        drop(_a);
        // Both released -> block returned to pool
        assert_eq!(pool.free_blocks_mask(), 0b11);

        // Re-acquiring from the same local cache prefers the same block (affinity)
        let _c = local.alloc_nested::<f32>(4).unwrap();
        assert_eq!(0b11 ^ pool.free_blocks_mask(), claimed_mask);
    }
    assert_eq!(pool.free_blocks_mask(), 0b11);
}

#[test]
fn test_index_adapter_zero_copy_and_widening() {
    let mut scratch = VecScratch::new();

    // u32 read-only is zero-copy
    let u32_in = [10u32, 20, 30, 40];
    let slice_u32 = IndexSlice::new(&u32_in, &mut scratch).unwrap();
    assert!(matches!(slice_u32, IndexSlice::Borrowed(_)));
    assert_eq!(slice_u32.as_slice().as_ptr(), u32_in.as_ptr());
    drop(slice_u32);
    assert_eq!(scratch.active_blocks(), 0);

    // u16 read-only widens into scratch
    let u16_in = [1u16, 2, 3, 65535];
    let slice_u16 = IndexSlice::new(&u16_in, &mut scratch).unwrap();
    assert!(matches!(slice_u16, IndexSlice::Owned(_)));
    assert_eq!(slice_u16.as_slice(), &[1u32, 2, 3, 65535]);
    drop(slice_u16);
    assert_eq!(scratch.active_blocks(), 0);

    // u32 mutable is zero-copy
    let mut u32_buf = [5u32, 6, 7];
    let u32_ptr = u32_buf.as_ptr();
    {
        let mut guard = IndexMutGuard::new(&mut u32_buf, true, &mut scratch).unwrap();
        assert!(matches!(guard, IndexMutGuard::Borrowed(_)));
        assert_eq!(guard.as_mut_slice().as_ptr(), u32_ptr);
        guard.as_mut_slice()[1] = 99;
        guard.finish();
    }
    assert_eq!(u32_buf, [5, 99, 7]);
    assert_eq!(scratch.active_blocks(), 0);

    // u16 mutable in_place=true widens on entry and narrows on drop/finish
    let mut u16_buf = [10u16, 20, 30];
    {
        let mut guard = IndexMutGuard::new(&mut u16_buf, true, &mut scratch).unwrap();
        assert!(matches!(guard, IndexMutGuard::Owned { .. }));
        assert_eq!(guard.as_mut_slice(), &[10, 20, 30]);
        guard.as_mut_slice()[0] += 100;
        guard.finish();
    }
    assert_eq!(u16_buf, [110, 20, 30]);
    assert_eq!(scratch.active_blocks(), 0);

    // u16 mutable in_place=false starts zeroed and narrows on drop
    let mut u16_out = [999u16; 3];
    {
        let mut guard = IndexMutGuard::new(&mut u16_out, false, &mut scratch).unwrap();
        assert_eq!(guard.as_mut_slice(), &[0, 0, 0]);
        guard.as_mut_slice().copy_from_slice(&[7, 8, 9]);
    }
    assert_eq!(u16_out, [7, 8, 9]);
    assert_eq!(scratch.active_blocks(), 0);
    assert_eq!(u16::MAX_VALUE, u16::MAX as usize);
    assert_eq!(u32::MAX_VALUE, u32::MAX as usize);
}

#[test]
fn test_vertex_stream_and_views_validation() {
    let buf = [0u8; 64];

    // VertexStream
    assert!(VertexStream::new(&buf, 12, 16, 4).is_ok()); // (4-1)*16 + 12 = 60 <= 64
    assert!(VertexStream::new(&[], 12, 16, 0).is_ok());
    assert!(VertexStream::new(&buf, 0, 16, 1).is_err());
    assert!(VertexStream::new(&buf, 257, 257, 1).is_err());
    assert!(VertexStream::new(&buf, 16, 12, 1).is_err());
    assert!(VertexStream::new(&buf, 12, 16, 5).is_err()); // (5-1)*16 + 12 = 76 > 64
    assert_eq!(
        VertexStream::new(&buf, 12, usize::MAX, 2).err(),
        Some(Error::AllocationOverflow)
    );

    // PositionView
    let positions = [[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]];
    let pv = PositionView::from_slice(&positions);
    assert_eq!(pv.stride(), 12);
    assert_eq!(pv.vertex_count(), 2);
    assert_eq!(pv.as_bytes().len(), 24);

    assert!(PositionView::from_bytes(&buf, 4, 16).is_ok());
    assert!(PositionView::from_bytes(&[], 0, 12).is_ok());
    assert!(PositionView::from_bytes(&buf, 1, 8).is_err()); // stride < 12
    assert!(PositionView::from_bytes(&buf, 1, 260).is_err()); // stride > 256
    assert!(PositionView::from_bytes(&buf, 1, 14).is_err()); // stride % 4 != 0
    assert!(PositionView::from_bytes(&buf, 5, 16).is_err()); // too short

    // AttributeView
    assert!(AttributeView::from_bytes(&buf, 4, 16, 3).is_ok());
    assert!(AttributeView::from_bytes(&[], 0, 16, 0).is_ok());
    assert!(AttributeView::from_bytes(&buf, 1, 16, 33).is_err()); // attr_count > 32
    assert!(AttributeView::from_bytes(&buf, 1, 260, 1).is_err()); // stride > 256
    assert!(AttributeView::from_bytes(&buf, 1, 14, 1).is_err()); // stride % 4 != 0
    assert!(AttributeView::from_bytes(&buf, 1, 8, 3).is_err()); // stride < attr_count * 4
    assert!(AttributeView::from_bytes(&buf, 5, 16, 3).is_err()); // too short
}

#[test]
fn test_hashing_and_open_addressed_table() {
    assert_eq!(
        murmur2(&[1, 2, 3], 0),
        murmur2_bytes(&[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0], 0)
    );
    assert_ne!(murmur2(&[1, 2, 3], 0), murmur2(&[1, 2, 4], 0));
    assert_ne!(murmur64b(b"meshopt", 0), murmur64b(b"meshopt", 1));
    assert_ne!(hash_teschner(1, 2, 3), hash_teschner(1, 2, 4));

    assert_eq!(hash_buckets(0), 1);
    assert_eq!(hash_buckets(1), 1);
    assert_eq!(hash_buckets(3), 4);
    assert_eq!(hash_buckets(4), 8); // 4 + 1 = 5 -> 8
    assert_eq!(hash_buckets(100), 128); // 100 + 25 = 125 -> 128

    let buckets = hash_buckets(8);
    let mut table = vec![u32::MAX; buckets];
    for key in 0..8u32 {
        let idx = hash_lookup(
            &table,
            &key,
            u32::MAX,
            |&k| (k as usize).wrapping_mul(2654435761) ^ (k as usize),
            |&a, &b| a == b,
        );
        table[idx] = key;
    }
    for key in 0..8u32 {
        let idx = hash_lookup(
            &table,
            &key,
            u32::MAX,
            |&k| (k as usize).wrapping_mul(2654435761) ^ (k as usize),
            |&a, &b| a == b,
        );
        assert_eq!(table[idx], key);
    }

    // Tail bytes 1, 2, 3 in murmur2_bytes
    assert_ne!(murmur2_bytes(&[1], 0), 0);
    assert_ne!(murmur2_bytes(&[1, 2], 0), murmur2_bytes(&[1], 0));
    assert_ne!(murmur2_bytes(&[1, 2, 3], 0), murmur2_bytes(&[1, 2], 0));

    // Large count must not infinite-loop
    assert!(hash_buckets(usize::MAX).is_power_of_two());
}

#[test]
#[should_panic(expected = "LIFO")]
fn test_bump_scratch_non_lifo_panics() {
    let bump = BumpScratch::with_capacity(128);
    let a = bump.alloc_nested::<u32>(4).unwrap();
    let b = bump.alloc_nested::<u32>(4).unwrap();
    drop(a); // out-of-order drop must panic
    drop(b);
}

#[test]
fn test_bump_fallback_and_pool_bounds() {
    let bump = BumpScratch::with_capacity(16);
    let a = bump.alloc_nested::<u32>(4).unwrap(); // fills 16 bytes
    let b = bump.alloc_nested::<u32>(8).unwrap(); // exceeds capacity while `a` is live -> Vec fallback
    assert_eq!(a.len(), 4);
    assert_eq!(b.len(), 8);
    drop(b);
    drop(a);

    let empty_pool = AtomicBlockPool::<64>::new(0, 0).unwrap();
    assert_eq!(empty_pool.block_count(), 0);
    assert_eq!(empty_pool.free_blocks_mask(), 0);

    let full_pool = AtomicBlockPool::<64>::new(64, 32).unwrap();
    assert_eq!(full_pool.block_count(), 64);
    assert_eq!(full_pool.free_blocks_mask(), !0u64);
}
