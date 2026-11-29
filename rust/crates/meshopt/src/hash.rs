//! Hashing utilities (MurmurHash2, Teschner spatial hash, Murmur64B) and open-addressed hash table.

/// MurmurHash2 over `u32` words.
pub fn murmur2(_data: &[u32], _seed: u32) -> u32 {
    todo!("murmur2")
}

/// 64-bit MurmurHash64B.
pub fn murmur64b(_data: &[u8], _seed: u64) -> u64 {
    todo!("murmur64b")
}

/// Teschner 3D spatial hash.
pub fn hash_teschner(_x: i32, _y: i32, _z: i32) -> u32 {
    todo!("hash_teschner")
}
