//! LIFO temporary scratch allocator mirroring `meshopt_Allocator` (max 24 nested blocks).

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
#[cfg(feature = "alloc")]
use core::cell::{Cell, RefCell};
#[cfg(feature = "alloc")]
use core::marker::PhantomData;
#[cfg(feature = "alloc")]
use core::ptr::NonNull;

#[cfg(feature = "alloc")]
use crate::Error;

#[cfg(feature = "alloc")]
pub(crate) trait ScratchRelease {
    fn release(&self, frame_id: usize, prev_offset: usize, from_arena: bool);
}

#[cfg(feature = "alloc")]
#[doc(hidden)]
pub enum ScratchStorage<'a, T> {
    Owned(Vec<T>),
    Arena {
        ptr: NonNull<T>,
        len: usize,
        _marker: PhantomData<&'a mut [T]>,
    },
}

#[cfg(feature = "alloc")]
#[doc(hidden)]
pub struct ReleaseGuard<'a> {
    owner: &'a dyn ScratchRelease,
    frame_id: usize,
    prev_offset: usize,
    from_arena: bool,
}

#[cfg(feature = "alloc")]
impl<'a> Drop for ReleaseGuard<'a> {
    fn drop(&mut self) {
        self.owner
            .release(self.frame_id, self.prev_offset, self.from_arena);
    }
}

/// Scoped slice allocated from a [`Scratch`] arena.
#[cfg(feature = "alloc")]
pub enum ScratchSlice<'a, T> {
    Owned(Vec<T>),
    Borrowed(&'a mut [T]),
    #[doc(hidden)]
    Guarded {
        storage: ScratchStorage<'a, T>,
        _guard: ReleaseGuard<'a>,
    },
}

#[cfg(feature = "alloc")]
impl<'a, T> ScratchSlice<'a, T> {
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        match self {
            Self::Owned(v) => v,
            Self::Borrowed(s) => s,
            Self::Guarded { storage, .. } => match storage {
                ScratchStorage::Owned(v) => v,
                ScratchStorage::Arena { ptr, len, .. } => unsafe {
                    // SAFETY: Arena slice is uniquely borrowed for `'a` and initialized.
                    core::slice::from_raw_parts(ptr.as_ptr(), *len)
                },
            },
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Owned(v) => v,
            Self::Borrowed(s) => s,
            Self::Guarded { storage, .. } => match storage {
                ScratchStorage::Owned(v) => v,
                ScratchStorage::Arena { ptr, len, .. } => unsafe {
                    // SAFETY: Arena slice is uniquely borrowed for `'a` and initialized.
                    core::slice::from_raw_parts_mut(ptr.as_ptr(), *len)
                },
            },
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

#[cfg(feature = "alloc")]
#[inline]
fn checked_byte_size<T>(len: usize) -> Result<usize, Error> {
    len.checked_mul(core::mem::size_of::<T>())
        .ok_or(Error::AllocationOverflow)
}

#[cfg(feature = "alloc")]
#[inline]
fn align_up(offset: usize, align: usize) -> Result<usize, Error> {
    let mask = align - 1;
    offset
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or(Error::AllocationOverflow)
}

/// Simple `Vec`-backed scratch allocator.
#[cfg(feature = "alloc")]
#[derive(Debug, Default)]
pub struct VecScratch {
    frames: RefCell<Vec<usize>>,
    next_id: Cell<usize>,
}

#[cfg(feature = "alloc")]
impl VecScratch {
    pub const MAX_BLOCKS: usize = 24;

    #[inline]
    pub fn new() -> Self {
        Self {
            frames: RefCell::new(Vec::new()),
            next_id: Cell::new(0),
        }
    }

    #[inline]
    pub fn active_blocks(&self) -> usize {
        self.frames.borrow().len()
    }

    /// Allocates a nested LIFO-tracked slice using shared reference (up to 24 active blocks).
    pub fn alloc_nested<T: Copy + Default>(
        &self,
        len: usize,
    ) -> Result<ScratchSlice<'_, T>, Error> {
        let _ = checked_byte_size::<T>(len)?;
        let mut frames = self.frames.borrow_mut();
        if frames.len() >= Self::MAX_BLOCKS {
            return Err(Error::ScratchLimitExceeded);
        }
        let id = self.next_id.get();
        self.next_id.set(id.wrapping_add(1));
        frames.push(id);

        Ok(ScratchSlice::Guarded {
            storage: ScratchStorage::Owned(vec![T::default(); len]),
            _guard: ReleaseGuard {
                owner: self,
                frame_id: id,
                prev_offset: 0,
                from_arena: false,
            },
        })
    }
}

#[cfg(feature = "alloc")]
#[inline]
fn is_unwinding() -> bool {
    #[cfg(feature = "std")]
    {
        std::thread::panicking()
    }
    #[cfg(not(feature = "std"))]
    {
        false
    }
}

#[cfg(feature = "alloc")]
impl ScratchRelease for VecScratch {
    fn release(&self, frame_id: usize, _prev_offset: usize, _from_arena: bool) {
        let popped = self.frames.borrow_mut().pop();
        if !is_unwinding() {
            assert_eq!(
                popped,
                Some(frame_id),
                "VecScratch deallocation must be LIFO"
            );
        }
    }
}

#[cfg(feature = "alloc")]
impl Scratch for VecScratch {
    fn alloc_slice<T: Copy + Default>(&mut self, len: usize) -> Result<ScratchSlice<'_, T>, Error> {
        self.alloc_nested(len)
    }
}

#[cfg(feature = "alloc")]
#[derive(Debug, Default)]
struct BumpInner {
    buffer: Vec<u8>,
    base_ptr: Option<NonNull<u8>>,
    offset: usize,
    frames: Vec<usize>,
    next_id: usize,
}

/// Reusable bump-pointer scratch arena.
#[cfg(feature = "alloc")]
#[derive(Debug, Default)]
pub struct BumpScratch {
    inner: RefCell<BumpInner>,
}

#[cfg(feature = "alloc")]
impl BumpScratch {
    pub const MAX_BLOCKS: usize = 24;

    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn with_capacity(bytes: usize) -> Self {
        let buffer = Vec::with_capacity(bytes);
        let base_ptr = if buffer.capacity() > 0 {
            NonNull::new(buffer.as_ptr() as *mut u8)
        } else {
            None
        };
        Self {
            inner: RefCell::new(BumpInner {
                buffer,
                base_ptr,
                offset: 0,
                frames: Vec::new(),
                next_id: 0,
            }),
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.inner.borrow().buffer.capacity()
    }

    #[inline]
    pub fn active_blocks(&self) -> usize {
        self.inner.borrow().frames.len()
    }

    /// Allocates a nested LIFO-tracked slice from the bump arena (falling back to `Vec` if full).
    pub fn alloc_nested<T: Copy + Default>(
        &self,
        len: usize,
    ) -> Result<ScratchSlice<'_, T>, Error> {
        let byte_size = checked_byte_size::<T>(len)?;
        let mut inner = self.inner.borrow_mut();
        if inner.frames.len() >= Self::MAX_BLOCKS {
            return Err(Error::ScratchLimitExceeded);
        }

        let id = inner.next_id;
        inner.next_id = id.wrapping_add(1);
        let prev_offset = inner.offset;

        let align = core::mem::align_of::<T>().max(1);
        if inner.frames.is_empty() {
            // Safe to grow and refresh `base_ptr` when no arena slices are live.
            let cur_cap = inner.buffer.capacity();
            let probe_addr = inner.base_ptr.map_or(0, |p| p.as_ptr() as usize);
            let aligned_addr = align_up(probe_addr, align)?;
            let needed = (aligned_addr - probe_addr)
                .checked_add(byte_size)
                .ok_or(Error::AllocationOverflow)?;
            if needed > cur_cap {
                let extra = needed - inner.buffer.len();
                inner.buffer.reserve(extra);
                inner.base_ptr = NonNull::new(inner.buffer.as_mut_ptr());
            } else if inner.base_ptr.is_none() && cur_cap > 0 {
                inner.base_ptr = NonNull::new(inner.buffer.as_mut_ptr());
            }
        }

        if let Some(base) = inner.base_ptr {
            let base_addr = base.as_ptr() as usize;
            let current_addr = base_addr.wrapping_add(inner.offset);
            let aligned_addr = align_up(current_addr, align)?;
            let start = inner.offset + (aligned_addr - current_addr);
            let end = start
                .checked_add(byte_size)
                .ok_or(Error::AllocationOverflow)?;

            if end <= inner.buffer.capacity() && len > 0 {
                let new_offset = align_up(end, 16)?;
                let ptr = unsafe {
                    // SAFETY: `base` was derived from `buffer.as_mut_ptr()` when `frames` was empty
                    // and `buffer` has not been reallocated since; `start..end` is within capacity,
                    // aligned for `T`, and disjoint from all prior live frames.
                    let raw = base.as_ptr().add(start) as *mut T;
                    for i in 0..len {
                        raw.add(i).write(T::default());
                    }
                    NonNull::new_unchecked(raw)
                };

                inner.offset = new_offset;
                inner.frames.push(id);

                return Ok(ScratchSlice::Guarded {
                    storage: ScratchStorage::Arena {
                        ptr,
                        len,
                        _marker: PhantomData,
                    },
                    _guard: ReleaseGuard {
                        owner: self,
                        frame_id: id,
                        prev_offset,
                        from_arena: true,
                    },
                });
            }
        }

        inner.frames.push(id);
        Ok(ScratchSlice::Guarded {
            storage: ScratchStorage::Owned(vec![T::default(); len]),
            _guard: ReleaseGuard {
                owner: self,
                frame_id: id,
                prev_offset,
                from_arena: false,
            },
        })
    }
}

#[cfg(feature = "alloc")]
impl ScratchRelease for BumpScratch {
    fn release(&self, frame_id: usize, prev_offset: usize, from_arena: bool) {
        let mut inner = self.inner.borrow_mut();
        let popped = inner.frames.pop();
        if !is_unwinding() {
            assert_eq!(
                popped,
                Some(frame_id),
                "BumpScratch deallocation must be LIFO"
            );
        }
        if from_arena {
            inner.offset = prev_offset;
        }
    }
}

#[cfg(feature = "alloc")]
impl Scratch for BumpScratch {
    fn alloc_slice<T: Copy + Default>(&mut self, len: usize) -> Result<ScratchSlice<'_, T>, Error> {
        self.alloc_nested(len)
    }
}

/// Lock-free 64-block cache-line-aligned scratch pool mirroring `meshopt_setAllocatorCache`.
#[cfg(feature = "experimental")]
#[cfg(feature = "alloc")]
#[repr(align(128))]
pub struct AtomicBlockPool<const MAX_BLOCKS: usize = 64> {
    blocks: core::sync::atomic::AtomicU64,
    _padding: [u8; 120],
    data: core::cell::UnsafeCell<Vec<u128>>,
    block_count: usize,
    block_size: usize,
    all_blocks: u64,
    fallback_allocs: core::sync::atomic::AtomicUsize,
}

// SAFETY: `blocks` (AtomicU64) grants exclusive ownership of each block `i` to at most one
// `PoolScratch` at a time, and `data` is never reallocated after `AtomicBlockPool::new`.
#[cfg(feature = "experimental")]
#[cfg(feature = "alloc")]
unsafe impl<const MAX_BLOCKS: usize> Sync for AtomicBlockPool<MAX_BLOCKS> {}

#[cfg(feature = "experimental")]
#[cfg(feature = "alloc")]
impl<const MAX_BLOCKS: usize> AtomicBlockPool<MAX_BLOCKS> {
    /// Creates a new pool with `block_count <= 64` blocks of `block_size` bytes (16-byte aligned).
    pub fn new(block_count: usize, block_size: usize) -> Result<Self, Error> {
        if block_count > MAX_BLOCKS || block_count > 64 {
            return Err(Error::InvalidInput(
                "block_count exceeds pool capacity (max 64)",
            ));
        }
        if block_count > 0 && block_size < 16 {
            return Err(Error::InvalidInput("block_size must be at least 16 bytes"));
        }

        let aligned_block_size = block_size & !15usize;
        let data = if block_count > 0 && aligned_block_size > 0 {
            let data_size = block_count
                .checked_mul(aligned_block_size)
                .ok_or(Error::AllocationOverflow)?;
            vec![0u128; data_size / 16]
        } else {
            Vec::new()
        };

        let all_blocks = if block_count == 0 || aligned_block_size == 0 {
            0
        } else if block_count >= 64 {
            !0u64
        } else {
            (1u64 << block_count) - 1
        };

        Ok(Self {
            blocks: core::sync::atomic::AtomicU64::new(all_blocks),
            _padding: [0; 120],
            data: core::cell::UnsafeCell::new(data),
            block_count: if aligned_block_size == 0 {
                0
            } else {
                block_count
            },
            block_size: aligned_block_size,
            all_blocks,
            fallback_allocs: core::sync::atomic::AtomicUsize::new(0),
        })
    }

    #[inline]
    pub fn block_count(&self) -> usize {
        self.block_count
    }

    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    #[inline]
    pub fn free_blocks_mask(&self) -> u64 {
        self.blocks.load(core::sync::atomic::Ordering::Acquire)
    }

    #[inline]
    pub fn fallback_count(&self) -> usize {
        self.fallback_allocs
            .load(core::sync::atomic::Ordering::Relaxed)
    }

    /// Creates a thread-local/scoped scratch view backed by this pool with block affinity.
    #[inline]
    pub fn local(&self) -> PoolScratch<'_, MAX_BLOCKS> {
        PoolScratch {
            pool: self,
            local: RefCell::new(LocalCacheState::default()),
        }
    }
}

#[cfg(feature = "experimental")]
#[cfg(feature = "alloc")]
#[derive(Debug, Default)]
struct LocalCacheState {
    block_idx: Option<usize>,
    offset: usize,
    block_mask: u64,
    frames: Vec<usize>,
    next_id: usize,
}

/// Per-caller local bump cache backed by an [`AtomicBlockPool`].
#[cfg(feature = "experimental")]
#[cfg(feature = "alloc")]
pub struct PoolScratch<'pool, const MAX_BLOCKS: usize = 64> {
    pool: &'pool AtomicBlockPool<MAX_BLOCKS>,
    local: RefCell<LocalCacheState>,
}

#[cfg(feature = "experimental")]
#[cfg(feature = "alloc")]
impl<'pool, const MAX_BLOCKS: usize> PoolScratch<'pool, MAX_BLOCKS> {
    pub const MAX_BLOCKS_NESTED: usize = 24;

    /// Allocates a nested LIFO-tracked slice from the pool block, or falls back to `Vec`.
    pub fn alloc_nested<T: Copy + Default>(
        &self,
        len: usize,
    ) -> Result<ScratchSlice<'_, T>, Error> {
        use core::sync::atomic::Ordering;

        let byte_size = checked_byte_size::<T>(len)?;
        let mut local = self.local.borrow_mut();
        if local.frames.len() >= Self::MAX_BLOCKS_NESTED {
            return Err(Error::ScratchLimitExceeded);
        }

        let id = local.next_id;
        local.next_id = id.wrapping_add(1);
        let prev_offset = local.offset;

        // Try to claim a block if we don't hold one.
        if local.block_idx.is_none()
            && byte_size < self.pool.block_size
            && self.pool.blocks.load(Ordering::Relaxed) != 0
        {
            let mut blocks = self.pool.blocks.load(Ordering::Relaxed);
            let mut mask = 0u64;
            while blocks != 0 {
                mask = if (blocks & local.block_mask) != 0 {
                    local.block_mask
                } else {
                    1u64 << blocks.trailing_zeros()
                };
                match self.pool.blocks.compare_exchange_weak(
                    blocks,
                    blocks & !mask,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(actual) => {
                        blocks = actual;
                        mask = 0;
                    }
                }
            }
            if mask != 0 {
                let index = mask.trailing_zeros() as usize;
                local.block_idx = Some(index);
                local.block_mask = mask;
            }
        }

        // Allocate from local block if it fits (strict `<` matching `allocator.cpp:83`).
        if let Some(block_idx) = local.block_idx {
            if core::mem::align_of::<T>() <= 16
                && byte_size < self.pool.block_size
                && local.offset < self.pool.block_size - byte_size
                && len > 0
            {
                let start = block_idx * self.pool.block_size + local.offset;
                let advance = byte_size.max(1);
                let new_offset = (local.offset + advance + 15) & !15usize;

                let ptr = unsafe {
                    // SAFETY: `data` is 16-byte aligned (`Vec<u128>`) inside `UnsafeCell`,
                    // `block_idx` is exclusively owned by this `PoolScratch` until `offset` rewinds
                    // to 0, and `start + byte_size` is within `block_idx * block_size + block_size`.
                    let vec_ptr = &*self.pool.data.get();
                    let base = vec_ptr.as_ptr() as *mut u8;
                    let raw = base.add(start) as *mut T;
                    for i in 0..len {
                        raw.add(i).write(T::default());
                    }
                    NonNull::new_unchecked(raw)
                };

                local.offset = new_offset;
                local.frames.push(id);

                return Ok(ScratchSlice::Guarded {
                    storage: ScratchStorage::Arena {
                        ptr,
                        len,
                        _marker: PhantomData,
                    },
                    _guard: ReleaseGuard {
                        owner: self,
                        frame_id: id,
                        prev_offset,
                        from_arena: true,
                    },
                });
            }
        }

        self.pool.fallback_allocs.fetch_add(1, Ordering::Relaxed);
        local.frames.push(id);
        Ok(ScratchSlice::Guarded {
            storage: ScratchStorage::Owned(vec![T::default(); len]),
            _guard: ReleaseGuard {
                owner: self,
                frame_id: id,
                prev_offset,
                from_arena: false,
            },
        })
    }
}

#[cfg(feature = "experimental")]
#[cfg(feature = "alloc")]
impl<'pool, const MAX_BLOCKS: usize> ScratchRelease for PoolScratch<'pool, MAX_BLOCKS> {
    fn release(&self, frame_id: usize, prev_offset: usize, from_arena: bool) {
        let mut local = self.local.borrow_mut();
        let popped = local.frames.pop();
        if !is_unwinding() {
            assert_eq!(
                popped,
                Some(frame_id),
                "PoolScratch deallocation must be LIFO"
            );
        }
        if from_arena {
            local.offset = prev_offset;
            if local.offset == 0 {
                let mask = local.block_mask;
                if mask != 0 {
                    self.pool
                        .blocks
                        .fetch_or(mask, core::sync::atomic::Ordering::Release);
                }
                local.block_idx = None;
            }
        }
    }
}

#[cfg(feature = "experimental")]
#[cfg(feature = "alloc")]
impl<'pool, const MAX_BLOCKS: usize> Scratch for PoolScratch<'pool, MAX_BLOCKS> {
    fn alloc_slice<T: Copy + Default>(&mut self, len: usize) -> Result<ScratchSlice<'_, T>, Error> {
        self.alloc_nested(len)
    }
}

#[cfg(feature = "experimental")]
#[cfg(feature = "alloc")]
impl<const MAX_BLOCKS: usize> Drop for AtomicBlockPool<MAX_BLOCKS> {
    fn drop(&mut self) {
        debug_assert_eq!(
            self.blocks.load(core::sync::atomic::Ordering::Acquire),
            self.all_blocks,
            "AtomicBlockPool dropped while blocks were still checked out"
        );
    }
}
