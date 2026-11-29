//! LIFO temporary scratch allocator mirroring `meshopt_Allocator` (max 24 nested blocks).

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use crate::Error;

/// Scoped slice allocated from a [`Scratch`] arena.
#[cfg(feature = "alloc")]
pub enum ScratchSlice<'a, T> {
    Owned(Vec<T>),
    Borrowed(&'a mut [T]),
}

#[cfg(feature = "alloc")]
impl<'a, T> ScratchSlice<'a, T> {
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        match self {
            Self::Owned(v) => v,
            Self::Borrowed(s) => s,
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Owned(v) => v,
            Self::Borrowed(s) => s,
        }
    }
}

#[cfg(feature = "alloc")]
impl<'a, T> core::ops::Deref for ScratchSlice<'a, T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

#[cfg(feature = "alloc")]
impl<'a, T> core::ops::DerefMut for ScratchSlice<'a, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

/// LIFO temporary scratch allocator mirroring `meshopt_Allocator` (max 24 nested blocks).
#[cfg(feature = "alloc")]
pub trait Scratch {
    /// Allocates space for `len` zeroed/default `T` values, returning a scoped guard.
    fn alloc_slice<T: Copy + Default>(&mut self, len: usize) -> Result<ScratchSlice<'_, T>, Error>;
}

/// No-op/placeholder `Scratch` marker for `#![no_std]` builds without `alloc`.
#[cfg(not(feature = "alloc"))]
pub trait Scratch {}

/// Simple `Vec`-backed scratch allocator.
#[cfg(feature = "alloc")]
#[derive(Debug, Default)]
pub struct VecScratch {
    active_blocks: usize,
}

#[cfg(feature = "alloc")]
impl VecScratch {
    pub const MAX_BLOCKS: usize = 24;

    #[inline]
    pub fn new() -> Self {
        Self { active_blocks: 0 }
    }

    #[inline]
    pub fn active_blocks(&self) -> usize {
        self.active_blocks
    }
}

#[cfg(feature = "alloc")]
impl Scratch for VecScratch {
    fn alloc_slice<T: Copy + Default>(&mut self, _len: usize) -> Result<ScratchSlice<'_, T>, Error> {
        todo!("VecScratch::alloc_slice")
    }
}

/// Reusable bump-pointer scratch arena.
#[cfg(feature = "alloc")]
#[derive(Debug, Default)]
pub struct BumpScratch {
    buffer: Vec<u8>,
}

#[cfg(feature = "alloc")]
impl BumpScratch {
    #[inline]
    pub fn new() -> Self {
        Self { buffer: Vec::new() }
    }

    #[inline]
    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            buffer: Vec::with_capacity(bytes),
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.buffer.capacity()
    }
}

#[cfg(feature = "alloc")]
impl Scratch for BumpScratch {
    fn alloc_slice<T: Copy + Default>(&mut self, _len: usize) -> Result<ScratchSlice<'_, T>, Error> {
        todo!("BumpScratch::alloc_slice")
    }
}

/// Lock-free 64-block cache-line-aligned scratch pool mirroring `meshopt_setAllocatorCache`.
#[cfg(feature = "experimental")]
#[cfg(feature = "alloc")]
#[repr(align(128))]
pub struct AtomicBlockPool<const MAX_BLOCKS: usize = 64> {
    _free_mask: core::sync::atomic::AtomicU64,
    _block_size: usize,
}

#[cfg(feature = "experimental")]
#[cfg(feature = "alloc")]
impl<const MAX_BLOCKS: usize> AtomicBlockPool<MAX_BLOCKS> {
    pub fn new(_block_count: usize, _block_size: usize) -> Result<Self, Error> {
        todo!("AtomicBlockPool::new")
    }
}
