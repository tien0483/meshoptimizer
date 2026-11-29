//! Index type abstractions (`u16`/`u32`) mirroring `meshopt_IndexAdapter`.

#[cfg(feature = "alloc")]
use crate::scratch::{Scratch, ScratchSlice};
#[cfg(feature = "alloc")]
use crate::Error;

mod sealed {
    pub trait Sealed {}
    impl Sealed for u16 {}
    impl Sealed for u32 {}
    impl Sealed for [u8; 3] {}
}

/// Supported vertex index widths (`u16` and `u32`), mirroring `meshopt_IndexAdapter<T>`.
pub trait Index: sealed::Sealed + Copy + Default + 'static {
    const IS_U32: bool;
    const MAX_VALUE: usize;

    fn to_u32(self) -> u32;
    fn from_u32(v: u32) -> Self;
    fn as_u32_slice(slice: &[Self]) -> Option<&[u32]>;
    fn as_u32_slice_mut(slice: &mut [Self]) -> Option<&mut [u32]>;
}

impl Index for u16 {
    const IS_U32: bool = false;
    const MAX_VALUE: usize = u16::MAX as usize;

    #[inline]
    fn to_u32(self) -> u32 {
        u32::from(self)
    }

    #[inline]
    fn from_u32(v: u32) -> Self {
        v as u16
    }

    #[inline]
    fn as_u32_slice(_slice: &[Self]) -> Option<&[u32]> {
        None
    }

    #[inline]
    fn as_u32_slice_mut(_slice: &mut [Self]) -> Option<&mut [u32]> {
        None
    }
}

impl Index for u32 {
    const IS_U32: bool = true;
    const MAX_VALUE: usize = u32::MAX as usize;

    #[inline]
    fn to_u32(self) -> u32 {
        self
    }

    #[inline]
    fn from_u32(v: u32) -> Self {
        v
    }

    #[inline]
    fn as_u32_slice(slice: &[Self]) -> Option<&[u32]> {
        Some(slice)
    }

    #[inline]
    fn as_u32_slice_mut(slice: &mut [Self]) -> Option<&mut [u32]> {
        Some(slice)
    }
}

/// Supported meshlet vertex reference types (`u16` and `u32`).
pub trait MeshletVertex: sealed::Sealed + Copy + Default + 'static {
    const BYTE_SIZE: usize;

    #[doc(hidden)]
    fn from_u32(v: u32) -> Self;
}

impl MeshletVertex for u16 {
    const BYTE_SIZE: usize = 2;

    #[inline]
    fn from_u32(v: u32) -> Self {
        v as u16
    }
}

impl MeshletVertex for u32 {
    const BYTE_SIZE: usize = 4;

    #[inline]
    fn from_u32(v: u32) -> Self {
        v
    }
}

/// Supported meshlet triangle index types (`[u8; 3]` and `u32`).
pub trait MeshletTriangle: sealed::Sealed + Copy + Default + 'static {
    const BYTE_SIZE: usize;

    #[doc(hidden)]
    fn from_packed_u32(v: u32) -> Self;
}

impl MeshletTriangle for [u8; 3] {
    const BYTE_SIZE: usize = 3;

    #[inline]
    fn from_packed_u32(v: u32) -> Self {
        [v as u8, (v >> 8) as u8, (v >> 16) as u8]
    }
}

impl MeshletTriangle for u32 {
    const BYTE_SIZE: usize = 4;

    #[inline]
    fn from_packed_u32(v: u32) -> Self {
        v
    }
}

/// Read-only view of an index buffer, zero-copy for `u32` or widened into scratch for `u16`.
pub enum IndexSlice<'a> {
    Borrowed(&'a [u32]),
    #[cfg(feature = "alloc")]
    Owned(ScratchSlice<'a, u32>),
}

impl<'a> IndexSlice<'a> {
    /// Creates an `IndexSlice` from a typed index slice, using `scratch` only when `T = u16`.
    #[cfg(feature = "alloc")]
    pub fn new<T: Index, S: Scratch>(slice: &'a [T], scratch: &'a mut S) -> Result<Self, Error> {
        if let Some(u32_slice) = T::as_u32_slice(slice) {
            return Ok(Self::Borrowed(u32_slice));
        }
        let mut buf = scratch.alloc_slice::<u32>(slice.len())?;
        for (dst, &src) in buf.as_mut_slice().iter_mut().zip(slice.iter()) {
            *dst = src.to_u32();
        }
        Ok(Self::Owned(buf))
    }

    /// Returns the underlying `&[u32]` slice.
    pub fn as_slice(&self) -> &[u32] {
        match self {
            Self::Borrowed(s) => s,
            #[cfg(feature = "alloc")]
            Self::Owned(s) => s.as_slice(),
        }
    }
}

/// Mutable guard for an index buffer, zero-copy for `u32` or narrowing back into `u16` on drop.
pub enum IndexMutGuard<'a, T: Index> {
    Borrowed(&'a mut [u32]),
    #[cfg(feature = "alloc")]
    Owned {
        target: &'a mut [T],
        scratch: ScratchSlice<'a, u32>,
    },
    #[doc(hidden)]
    _Phantom(core::marker::PhantomData<T>),
}

impl<'a, T: Index> IndexMutGuard<'a, T> {
    /// Creates a mutable guard for `target`, pre-populating scratch if `in_place` is true.
    #[cfg(feature = "alloc")]
    pub fn new<S: Scratch>(
        target: &'a mut [T],
        in_place: bool,
        scratch: &'a mut S,
    ) -> Result<Self, Error> {
        if T::IS_U32 {
            // SAFETY: T::IS_U32 is true iff T == u32, so as_u32_slice_mut always returns Some.
            return Ok(Self::Borrowed(
                T::as_u32_slice_mut(target).expect("T::IS_U32 implies u32"),
            ));
        }
        let mut buf = scratch.alloc_slice::<u32>(target.len())?;
        if in_place {
            for (dst, &src) in buf.as_mut_slice().iter_mut().zip(target.iter()) {
                *dst = src.to_u32();
            }
        }
        Ok(Self::Owned {
            target,
            scratch: buf,
        })
    }

    /// Returns a mutable `&mut [u32]` slice.
    pub fn as_mut_slice(&mut self) -> &mut [u32] {
        match self {
            Self::Borrowed(s) => s,
            #[cfg(feature = "alloc")]
            Self::Owned { scratch, .. } => scratch.as_mut_slice(),
            Self::_Phantom(_) => unreachable!(),
        }
    }

    /// Narrows the scratch `u32` buffer back into the target slice and consumes the guard.
    #[inline]
    pub fn finish(self) {
        drop(self);
    }
}

impl<'a, T: Index> Drop for IndexMutGuard<'a, T> {
    fn drop(&mut self) {
        #[cfg(feature = "alloc")]
        if let Self::Owned { target, scratch } = self {
            for (dst, &src) in target.iter_mut().zip(scratch.as_slice().iter()) {
                *dst = T::from_u32(src);
            }
        }
    }
}
