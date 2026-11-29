//! Hashing utilities (MurmurHash2, Teschner spatial hash, Murmur64B) and open-addressed hash table.

/// MurmurHash2 over `u32` words, matching `hashUpdate` in `src/indexgenerator.cpp`.
pub fn murmur2(data: &[u32], seed: u32) -> u32 {
    const M: u32 = 0x5bd1_e995;
    const R: u32 = 24;

    let mut h = seed;
    for &word in data {
        let mut k = word;
        k = k.wrapping_mul(M);
        k ^= k >> R;
        k = k.wrapping_mul(M);

        h = h.wrapping_mul(M);
        h ^= k;
    }
    h
}

/// MurmurHash2 over raw byte slices, matching `hashUpdate` in `src/indexgenerator.cpp`.
pub fn murmur2_bytes(data: &[u8], seed: u32) -> u32 {
    const M: u32 = 0x5bd1_e995;
    const R: u32 = 24;

    let mut h = seed;
    let mut i = 0;
    while i + 4 <= data.len() {
        let mut k = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
        k = k.wrapping_mul(M);
        k ^= k >> R;
        k = k.wrapping_mul(M);

        h = h.wrapping_mul(M);
        h ^= k;
        i += 4;
    }

    let rem = &data[i..];
    if !rem.is_empty() {
        let tail = u32::from(rem[0])
            | (u32::from(rem[rem.len() / 2]) << 8)
            | (u32::from(rem[rem.len() - 1]) << 16);
        h ^= tail;
        h = h.wrapping_mul(M);
        h ^= h >> R;
    }

    h
}

/// 64-bit MurmurHash64B over byte slices.
pub fn murmur64b(data: &[u8], seed: u64) -> u64 {
    const M: u32 = 0x5bd1_e995;
    const R: u32 = 24;

    let len = data.len();
    let mut h1 = (seed as u32) ^ (len as u32);
    let mut h2 = (seed >> 32) as u32;

    let mut i = 0;
    while i + 8 <= len {
        let mut k1 = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
        k1 = k1.wrapping_mul(M);
        k1 ^= k1 >> R;
        k1 = k1.wrapping_mul(M);
        h1 = h1.wrapping_mul(M);
        h1 ^= k1;

        let mut k2 = u32::from_le_bytes([data[i + 4], data[i + 5], data[i + 6], data[i + 7]]);
        k2 = k2.wrapping_mul(M);
        k2 ^= k2 >> R;
        k2 = k2.wrapping_mul(M);
        h2 = h2.wrapping_mul(M);
        h2 ^= k2;

        i += 8;
    }

    if i + 4 <= len {
        let mut k1 = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
        k1 = k1.wrapping_mul(M);
        k1 ^= k1 >> R;
        k1 = k1.wrapping_mul(M);
        h1 = h1.wrapping_mul(M);
        h1 ^= k1;
        i += 4;
    }

    let rem = len - i;
    if rem >= 3 {
        h2 ^= u32::from(data[i + 2]) << 16;
    }
    if rem >= 2 {
        h2 ^= u32::from(data[i + 1]) << 8;
    }
    if rem >= 1 {
        h2 ^= u32::from(data[i]);
        h2 = h2.wrapping_mul(M);
    }

    h1 ^= h2 >> 18;
    h1 = h1.wrapping_mul(M);
    h2 ^= h1 >> 22;
    h2 = h2.wrapping_mul(M);
    h1 ^= h2 >> 17;
    h1 = h1.wrapping_mul(M);
    h2 ^= h1 >> 19;
    h2 = h2.wrapping_mul(M);

    (u64::from(h1) << 32) | u64::from(h2)
}

/// MurmurHash64B finalizer for a pair of `u32` keys, matching `EdgeHasher` in `src/indexgenerator.cpp`.
#[inline]
pub fn murmur64b_pair(mut h1: u32, mut h2: u32) -> u32 {
    const M: u32 = 0x5bd1_e995;
    h1 ^= h2 >> 18;
    h1 = h1.wrapping_mul(M);
    h2 ^= h1 >> 22;
    h2 = h2.wrapping_mul(M);
    h1 ^= h2 >> 17;
    h1 = h1.wrapping_mul(M);
    h2 ^= h1 >> 19;
    h2 = h2.wrapping_mul(M);
    h2
}

/// Teschner 3D spatial hash.
#[inline]
pub fn hash_teschner(x: i32, y: i32, z: i32) -> u32 {
    (x as u32).wrapping_mul(73_856_093)
        ^ (y as u32).wrapping_mul(19_349_663)
        ^ (z as u32).wrapping_mul(83_492_791)
}

/// Computes the power-of-two bucket count for `count` items with <= 80% load factor.
#[inline]
pub fn hash_buckets(count: usize) -> usize {
    let target = count.saturating_add(count / 4);
    target
        .checked_next_power_of_two()
        .unwrap_or(1usize << (usize::BITS - 1))
}

/// Open-addressed quadratic-probing lookup, returning the index of the matching or empty bucket.
pub fn hash_lookup<T: PartialEq>(
    table: &[T],
    key: &T,
    empty: T,
    hash_fn: impl Fn(&T) -> usize,
    eq_fn: impl Fn(&T, &T) -> bool,
) -> usize {
    let buckets = table.len();
    debug_assert!(buckets > 0 && buckets.is_power_of_two());

    let hashmod = buckets - 1;
    let mut bucket = hash_fn(key) & hashmod;

    for probe in 0..=hashmod {
        let item = &table[bucket];
        if *item == empty || eq_fn(item, key) {
            return bucket;
        }
        bucket = (bucket + probe + 1) & hashmod;
    }

    unreachable!("hash table is full")
}
