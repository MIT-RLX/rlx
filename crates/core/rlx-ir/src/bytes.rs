// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sound host byte-buffer reinterpretation.
//!
//! The host I/O boundary (`set_param_typed`, `run_typed`, every backend's
//! widen helper) hands typed tensor data around as `&[u8]` and wants to read
//! it back as `&[f32]` / `&[f16]` / `&[i64]`. The obvious spelling
//!
//! ```ignore
//! let s = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const f32, n) };
//! ```
//!
//! is **undefined behaviour** unless `data` happens to be 4-byte aligned, and
//! nothing about `&[u8]` guarantees that: a subslice like `&buf[1..]`, or a
//! tensor at an odd offset inside an mmap, is 1-aligned. A `len % 4 == 0`
//! check does not imply pointer alignment. Miri reports
//! `constructing invalid value of type &[f32]: encountered an unaligned
//! reference`, and a sufficiently clever LLVM is entitled to emit an aligned
//! vector load against the alignment it was promised.
//!
//! [`decode_le`] keeps the zero-copy borrow when the pointer *is* aligned (the
//! common case: a whole `Vec<u8>` straight from the allocator, so the big
//! weight uploads still cost one `memcpy`) and falls back to an elementwise
//! little-endian decode when it is not. Callers that hold the allocation
//! themselves and must hand out a borrowed `&[f32]` can use [`AlignedBytes`],
//! which is over-aligned by construction so the reinterpret is provably sound
//! rather than allocator luck.
//!
//! [`try_cast_slice`] is the non-copying form that reports *why* it failed
//! ([`BytesError`]); [`ByteReader`] / [`split_header`] parse file formats with
//! bounds-checked reads instead of hard-coded offsets.
//!
//! This module is meant to be the only place in the workspace that turns a
//! byte pointer into a wider-aligned one: `clippy::cast_ptr_alignment` is
//! denied everywhere, and Miri (incl. `-Zmiri-symbolic-alignment-check` and a
//! big-endian target) runs over these tests via `just miri-bytes`.
//!
//! Byte order is little-endian, matching the `to_le_bytes` convention the rest
//! of the host I/O surface already writes with. [`decode_le`] and
//! [`ByteReader`] are correct on big-endian hosts too (the borrowed fast path
//! is little-endian only); [`try_cast_slice`], [`as_bytes`] and
//! [`AlignedBytes`] views are native byte order.

use std::borrow::Cow;
use std::marker::PhantomData;
use std::mem::{align_of, size_of};

// ─── capability traits ──────────────────────────────────────────────────────
//
// Reinterpreting memory is sound only when several separate properties hold,
// and each operation needs a different subset of them. They are separate
// traits rather than one "plain old data" claim so that a bound states
// exactly what an operation relies on:
//
// | operation                         | needs                          |
// |-----------------------------------|--------------------------------|
// | `&[u8]` → `&[T]` (read)           | [`AnyBitPattern`]              |
// | `&[T]` → `&[u8]` (view as bytes)  | [`NoPadding`]                  |
// | `&mut [u8]` ↔ `&mut [T]`          | both                           |
// | little-endian decode / fallback   | [`LeBytes`] (safe; both above) |
// | validated parse (`bool`, structs) | [`ReadLe`] (safe)              |

/// Every `size_of::<Self>()`-byte pattern is a valid `Self`, so initialized
/// bytes can be read as `Self`.
///
/// # Safety
///
/// No invalid bit patterns: this rules out `bool`, `char`, references,
/// `NonZero*`, enums, and anything that contains one. No interior mutability
/// (`UnsafeCell`), because a shared byte view must not change underneath a
/// shared `&[Self]`.
pub unsafe trait AnyBitPattern: Copy + 'static {}

/// `Self` has no padding bytes, so a `&[Self]` can be viewed as `&[u8]`
/// without exposing uninitialized memory.
///
/// # Safety
///
/// Every byte of every value is initialized: no padding between fields or
/// after the last one. No interior mutability, for the same reason as
/// [`AnyBitPattern`].
pub unsafe trait NoPadding: Copy + 'static {}

/// A scalar with a fixed-width little-endian encoding.
///
/// Safe to implement: the memory-safety contract lives on the two `unsafe`
/// supertraits, and this module never trusts `SIZE` in `unsafe` code. A
/// `SIZE` that disagrees with `size_of::<Self>()` fails the build the first
/// time a function here is instantiated for that type:
///
/// ```compile_fail,E0080
/// use rlx_ir::bytes::{decode_le, AnyBitPattern, LeBytes, NoPadding};
///
/// #[derive(Clone, Copy)]
/// #[repr(transparent)]
/// struct Wrong(u32);
/// unsafe impl AnyBitPattern for Wrong {}
/// unsafe impl NoPadding for Wrong {}
/// impl LeBytes for Wrong {
///     const SIZE: usize = 2; // size_of::<Wrong>() is 4
///     fn from_le_slice(b: &[u8]) -> Self {
///         Wrong(u16::from_le_bytes([b[0], b[1]]) as u32)
///     }
/// }
/// let _ = decode_le::<Wrong>(&[0u8; 8]);
/// ```
pub trait LeBytes: AnyBitPattern + NoPadding {
    /// Width of one element in bytes. Must equal `size_of::<Self>()`.
    const SIZE: usize;
    /// Decode one element from exactly `SIZE` little-endian bytes.
    ///
    /// # Panics
    /// Panics if `bytes.len() != Self::SIZE`.
    fn from_le_slice(bytes: &[u8]) -> Self;
}

macro_rules! impl_le_bytes {
    ($($t:ty),* $(,)?) => {$(
        // SAFETY: every primitive integer/float here is a single scalar with
        // no padding and no interior mutability, and every bit pattern of
        // `size_of::<$t>()` bytes names a valid value (floats include NaN
        // payloads and signalling NaNs, which are valid `$t` values even
        // though they are not useful numbers).
        unsafe impl AnyBitPattern for $t {}
        // SAFETY: as above, no padding.
        unsafe impl NoPadding for $t {}
        impl LeBytes for $t {
            const SIZE: usize = size_of::<$t>();
            #[inline]
            fn from_le_slice(bytes: &[u8]) -> Self {
                <$t>::from_le_bytes(bytes.try_into().expect("from_le_slice: wrong width"))
            }
        }
    )*};
}

impl_le_bytes!(i8, u8, i16, u16, i32, u32, i64, u64, f32, f64);

// SAFETY: an array is `N` elements laid out back to back with no padding
// between them (an element's size is a multiple of its alignment), so it has
// any-bit-pattern validity and no padding exactly when its element does.
unsafe impl<T: AnyBitPattern, const N: usize> AnyBitPattern for [T; N] {}
// SAFETY: see above.
unsafe impl<T: NoPadding, const N: usize> NoPadding for [T; N] {}

/// Layout facts the `unsafe` code below relies on, checked at compile time
/// (evaluated once per `T` when a function here is instantiated; `cargo
/// build`/`test` report them, `cargo check` may not).
struct Layout<T>(PhantomData<T>);

impl<T> Layout<T> {
    /// A zero-sized `T` would divide by zero computing an element count, and
    /// [`AlignedBytes`] only promises 64-byte alignment.
    const CHECK: () = {
        assert!(size_of::<T>() > 0, "rlx_ir::bytes: zero-sized element type");
        assert!(
            align_of::<T>() <= ALIGNED_BYTES_ALIGN,
            "rlx_ir::bytes: element alignment exceeds ALIGNED_BYTES_ALIGN"
        );
    };
}

impl<T: LeBytes> Layout<T> {
    const CHECK_LE: () = {
        let () = Self::CHECK;
        assert!(
            T::SIZE == size_of::<T>(),
            "LeBytes::SIZE must equal size_of::<Self>()"
        );
    };
}

// ─── errors ─────────────────────────────────────────────────────────────────

/// Why a byte buffer could not be read as the requested type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BytesError {
    /// The buffer starts at `addr`, which is not a multiple of `align`.
    Misaligned { addr: usize, align: usize },
    /// `len` bytes is not a whole number of `elem`-byte elements.
    Size { len: usize, elem: usize },
    /// Reading `need` bytes at `offset` ran past the end (`have` bytes left).
    Truncated {
        offset: usize,
        need: usize,
        have: usize,
    },
    /// The bytes at `offset` are not a valid `what` (e.g. a `bool` byte of 2).
    Invalid { offset: usize, what: &'static str },
}

impl std::fmt::Display for BytesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            BytesError::Misaligned { addr, align } => {
                write!(f, "buffer at {addr:#x} is not {align}-byte aligned")
            }
            BytesError::Size { len, elem } => {
                write!(
                    f,
                    "{len} bytes is not a whole number of {elem}-byte elements"
                )
            }
            BytesError::Truncated { offset, need, have } => write!(
                f,
                "need {need} bytes at offset {offset}, only {have} remain"
            ),
            BytesError::Invalid { offset, what } => {
                write!(f, "invalid {what} at offset {offset}")
            }
        }
    }
}

impl std::error::Error for BytesError {}

// ─── raw pointers ───────────────────────────────────────────────────────────

/// Cast a raw pointer to a more strictly aligned pointee type — the one
/// sanctioned spelling of `p as *mut f32` for a byte/`c_void` pointer.
///
/// Kernels that walk an arena through raw pointers rely on the arena base
/// and the planner's slot offsets being aligned for the element type. That
/// invariant used to live in comments (and once was false: the base was a
/// `Vec<u8>`). `aligned_cast` states it at the cast and checks it in debug
/// builds, so a misaligned slot is a panic at its source instead of UB in
/// whichever kernel dereferences it. Release builds compile to a plain cast.
///
/// `clippy::cast_ptr_alignment` is denied across the workspace; this trait
/// is how code that genuinely needs the cast gets it. For data that may be
/// misaligned, don't use this — read with `read_unaligned` on a byte pointer
/// (`p.add(off).cast::<T>().read_unaligned()`), [`decode_le`] or
/// [`ByteReader`].
pub trait AlignedCast: Copy {
    /// `*const T` or `*mut T`, matching the input pointer's mutability.
    type Out<T>;
    /// Cast to a `T` pointer.
    ///
    /// # Panics
    /// In debug builds, if the pointer is non-null and not aligned for `T`.
    fn aligned_cast<T>(self) -> Self::Out<T>;

    /// Cast to a `T` pointer that will only be accessed through an
    /// unaligned-access API (`_mm256_loadu_si256`, `read_unaligned`, …), so
    /// no alignment is required or checked. Dereferencing the result directly
    /// is UB unless it happens to be aligned — use [`AlignedCast::aligned_cast`]
    /// for that.
    fn unaligned_cast<T>(self) -> Self::Out<T>;
}

#[inline(always)]
#[track_caller]
fn debug_check_aligned<T, U>(p: *const U) {
    debug_assert!(
        p.is_null() || (p as usize).is_multiple_of(align_of::<T>()),
        "aligned_cast: {p:p} is not aligned for {} (align {})",
        std::any::type_name::<T>(),
        align_of::<T>()
    );
}

impl<U> AlignedCast for *const U {
    type Out<T> = *const T;
    #[inline(always)]
    #[track_caller]
    fn aligned_cast<T>(self) -> *const T {
        debug_check_aligned::<T, U>(self);
        self.cast::<T>()
    }
    #[inline(always)]
    fn unaligned_cast<T>(self) -> *const T {
        self.cast::<T>()
    }
}

impl<U> AlignedCast for *mut U {
    type Out<T> = *mut T;
    #[inline(always)]
    #[track_caller]
    fn aligned_cast<T>(self) -> *mut T {
        debug_check_aligned::<T, U>(self);
        self.cast::<T>()
    }
    #[inline(always)]
    fn unaligned_cast<T>(self) -> *mut T {
        self.cast::<T>()
    }
}

// ─── zero-copy views ────────────────────────────────────────────────────────

/// Borrow `data` as `&[T]`, or say why not.
///
/// Requires the pointer to be aligned for `T` and the length to be a whole
/// number of elements; never copies. Use [`decode_le`] when the input may be
/// misaligned and a copy is acceptable.
///
/// Types with invalid bit patterns are rejected at compile time:
///
/// ```compile_fail,E0277
/// let _ = rlx_ir::bytes::try_cast_slice::<bool>(&[1u8]);
/// ```
#[inline]
pub fn try_cast_slice<T: AnyBitPattern>(data: &[u8]) -> Result<&[T], BytesError> {
    let () = Layout::<T>::CHECK;
    let elem = size_of::<T>();
    if !data.len().is_multiple_of(elem) {
        return Err(BytesError::Size {
            len: data.len(),
            elem,
        });
    }
    // `align_offset` rather than `addr % align`: under Miri's symbolic
    // alignment check it reports "not aligned" for an allocation that is not
    // promised to be, instead of trusting the concrete address.
    if data.as_ptr().align_offset(align_of::<T>()) != 0 {
        return Err(BytesError::Misaligned {
            addr: data.as_ptr() as usize,
            align: align_of::<T>(),
        });
    }
    // SAFETY: the pointer is aligned for `T` (checked), `data.len() / elem`
    // elements cover exactly `data.len()` initialized bytes of one live
    // allocation for the borrow's lifetime, and `T: AnyBitPattern` makes
    // every byte pattern a valid `T` with no interior mutability.
    Ok(unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<T>(), data.len() / elem) })
}

/// Mutable [`try_cast_slice`]. `T: NoPadding` too, because values written
/// through the `&mut [T]` are later visible as bytes.
#[inline]
pub fn try_cast_slice_mut<T: AnyBitPattern + NoPadding>(
    data: &mut [u8],
) -> Result<&mut [T], BytesError> {
    let () = Layout::<T>::CHECK;
    let elem = size_of::<T>();
    if !data.len().is_multiple_of(elem) {
        return Err(BytesError::Size {
            len: data.len(),
            elem,
        });
    }
    if data.as_mut_ptr().align_offset(align_of::<T>()) != 0 {
        return Err(BytesError::Misaligned {
            addr: data.as_ptr() as usize,
            align: align_of::<T>(),
        });
    }
    // SAFETY: as `try_cast_slice`; `&mut` makes the borrow exclusive, and
    // `T: NoPadding` means every write leaves all bytes initialized.
    Ok(unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<T>(), data.len() / elem) })
}

/// View a typed slice as its bytes (native byte order). Always succeeds:
/// lowering alignment to 1 cannot misalign.
///
/// ```compile_fail,E0277
/// #[derive(Clone, Copy)]
/// #[repr(C)]
/// struct Padded { a: u8, b: u32 } // 3 padding bytes after `a`
/// let _ = rlx_ir::bytes::as_bytes(&[Padded { a: 1, b: 2 }]);
/// ```
#[inline]
pub fn as_bytes<T: NoPadding>(data: &[T]) -> &[u8] {
    // SAFETY: `T: NoPadding` means all `size_of_val(data)` bytes are
    // initialized and not interior-mutable; `u8` has alignment 1.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), size_of_val(data)) }
}

/// Mutable [`as_bytes`]. `T: AnyBitPattern` too, because any bytes written
/// must still form valid `T`s.
#[inline]
pub fn as_bytes_mut<T: AnyBitPattern + NoPadding>(data: &mut [T]) -> &mut [u8] {
    let len = size_of_val(data);
    // SAFETY: as `as_bytes`; `&mut` makes the borrow exclusive and
    // `T: AnyBitPattern` keeps every written byte pattern valid.
    unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<u8>(), len) }
}

/// Borrow `data[offset..offset + len_bytes]` as `&[T]`, dropping a trailing
/// partial element.
///
/// For buffers whose base alignment is guaranteed (an [`AlignedBytes`], a
/// page-aligned mapping) and whose offsets come from the memory planner, so a
/// misaligned slot is a bug, not an input to recover from.
///
/// # Panics
/// Panics if the range is out of bounds or its start is not aligned for `T`.
#[inline]
#[track_caller]
pub fn slice_at<T: AnyBitPattern>(data: &[u8], offset: usize, len_bytes: usize) -> &[T] {
    let bytes = &data[offset..offset + len_bytes];
    let whole = len_bytes - len_bytes % size_of::<T>();
    match try_cast_slice(&bytes[..whole]) {
        Ok(s) => s,
        Err(e) => panic!("byte range at offset {offset}: {e}"),
    }
}

/// Mutable [`slice_at`].
///
/// # Panics
/// Same conditions as [`slice_at`].
#[inline]
#[track_caller]
pub fn slice_at_mut<T: AnyBitPattern + NoPadding>(
    data: &mut [u8],
    offset: usize,
    len_bytes: usize,
) -> &mut [T] {
    let bytes = &mut data[offset..offset + len_bytes];
    let whole = len_bytes - len_bytes % size_of::<T>();
    match try_cast_slice_mut(&mut bytes[..whole]) {
        Ok(s) => s,
        Err(e) => panic!("byte range at offset {offset}: {e}"),
    }
}

// ─── little-endian decode ───────────────────────────────────────────────────

/// Read `data` as `&[T]` without assuming it is aligned for `T`.
///
/// Returns `Cow::Borrowed` (zero-copy) when `data`'s pointer is already
/// aligned for `T` on a little-endian host, and `Cow::Owned` (elementwise
/// little-endian decode) otherwise — misaligned input, or a big-endian host
/// where a borrowed view would read the bytes in the wrong order. A trailing
/// partial element is dropped, matching the `data.len() / size_of::<T>()`
/// element count the raw reinterpret used.
///
/// `half::f16` / `half::bf16` are `repr(transparent)` over `u16`, so decode
/// those as `u16` and map through `from_bits` — the borrow stays zero-copy and
/// `rlx-ir` keeps its dependency-free root position.
///
/// ```compile_fail,E0277
/// let _ = rlx_ir::bytes::decode_le::<bool>(&[1u8]);
/// ```
#[inline]
pub fn decode_le<T: LeBytes>(data: &[u8]) -> Cow<'_, [T]> {
    let () = Layout::<T>::CHECK_LE;
    let whole = &data[..data.len() - data.len() % size_of::<T>()];
    if cfg!(target_endian = "little")
        && let Ok(s) = try_cast_slice::<T>(whole)
    {
        return Cow::Borrowed(s);
    }
    Cow::Owned(
        whole
            .chunks_exact(size_of::<T>())
            .map(|c| T::from_le_slice(c))
            .collect(),
    )
}

/// [`decode_le`] into an owned `Vec<T>`. Costs one `memcpy` on the aligned
/// path and nothing extra on the unaligned one.
#[inline]
pub fn decode_le_vec<T: LeBytes>(data: &[u8]) -> Vec<T> {
    decode_le::<T>(data).into_owned()
}

// ─── bounds-checked parsing ─────────────────────────────────────────────────

/// A value that can be parsed from a little-endian byte stream, with
/// validation: unlike [`AnyBitPattern`], an implementation may reject bytes
/// (a `bool` that is not 0/1, a struct whose magic does not match).
///
/// Every [`LeBytes`] scalar and `[u8; N]` implement it; file-format headers
/// implement it by reading their fields in order, which keeps the layout in
/// one place instead of spread across hard-coded offsets.
pub trait ReadLe: Sized {
    fn read_le(r: &mut ByteReader<'_>) -> Result<Self, BytesError>;
}

impl<T: LeBytes> ReadLe for T {
    #[inline]
    fn read_le(r: &mut ByteReader<'_>) -> Result<Self, BytesError> {
        let () = Layout::<T>::CHECK_LE;
        r.take(size_of::<T>()).map(T::from_le_slice)
    }
}

impl<const N: usize> ReadLe for [u8; N] {
    #[inline]
    fn read_le(r: &mut ByteReader<'_>) -> Result<Self, BytesError> {
        let b = r.take(N)?;
        Ok(b.try_into().expect("take returned N bytes"))
    }
}

impl ReadLe for bool {
    #[inline]
    fn read_le(r: &mut ByteReader<'_>) -> Result<Self, BytesError> {
        let offset = r.position();
        match r.read::<u8>()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(BytesError::Invalid {
                offset,
                what: "bool",
            }),
        }
    }
}

/// A cursor over a byte slice whose reads are bounds-checked and return
/// [`BytesError::Truncated`] instead of panicking, so a short or corrupt file
/// is an error at the boundary rather than an index panic deep inside a
/// parser.
///
/// Positions in errors are absolute offsets into the slice the reader was
/// created over, so they point at the faulty bytes in the file.
#[derive(Debug, Clone)]
pub struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    /// A reader positioned at the start of `data`.
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// A reader over `data` positioned at `offset`.
    #[inline]
    pub fn at(data: &'a [u8], offset: usize) -> Result<Self, BytesError> {
        let mut r = Self::new(data);
        r.skip(offset)?;
        Ok(r)
    }

    /// Current absolute offset.
    #[inline]
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Bytes left to read.
    #[inline]
    pub fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    /// Whether every byte has been consumed.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.remaining() == 0
    }

    /// The next `n` bytes, borrowed.
    #[inline]
    pub fn take(&mut self, n: usize) -> Result<&'a [u8], BytesError> {
        if n > self.remaining() {
            return Err(BytesError::Truncated {
                offset: self.pos,
                need: n,
                have: self.remaining(),
            });
        }
        let out = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }

    /// Skip `n` bytes (reserved fields, padding).
    #[inline]
    pub fn skip(&mut self, n: usize) -> Result<(), BytesError> {
        self.take(n).map(|_| ())
    }

    /// Parse one `T`.
    #[inline]
    pub fn read<T: ReadLe>(&mut self) -> Result<T, BytesError> {
        T::read_le(self)
    }

    /// `count` consecutive `T`s — zero-copy when aligned, decoded otherwise
    /// (see [`decode_le`]). The byte count is overflow-checked, so a
    /// corrupt element count is a `Truncated` error, not a wrapped length.
    #[inline]
    pub fn slice<T: LeBytes>(&mut self, count: usize) -> Result<Cow<'a, [T]>, BytesError> {
        let Some(n) = count.checked_mul(size_of::<T>()) else {
            return Err(BytesError::Truncated {
                offset: self.pos,
                need: usize::MAX,
                have: self.remaining(),
            });
        };
        self.take(n).map(decode_le::<T>)
    }

    /// Everything not yet read; consumes the reader.
    #[inline]
    pub fn rest(self) -> &'a [u8] {
        &self.data[self.pos..]
    }
}

/// Split a fixed header off the front of `data`, returning it with the
/// trailing payload — the "header followed by a variable-length body" shape
/// of block tables, section indexes and quantized blocks.
#[inline]
pub fn split_header<H: ReadLe>(data: &[u8]) -> Result<(H, &[u8]), BytesError> {
    let mut r = ByteReader::new(data);
    let h = r.read::<H>()?;
    Ok((h, r.rest()))
}

/// Alignment `AlignedBytes` guarantees. 64 bytes covers every scalar RLX
/// reinterprets to and matches the memory planner's slot alignment, so a
/// planner-aligned offset into an `AlignedBytes` is still aligned.
pub const ALIGNED_BYTES_ALIGN: usize = 64;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Chunk([u8; ALIGNED_BYTES_ALIGN]);

/// A byte buffer whose base pointer is 64-byte aligned.
///
/// `Vec<u8>` only promises alignment 1. The system allocator happens to return
/// 16-aligned blocks today, so reinterpreting a `Vec<u8>`'s contents as
/// `&[f32]` *works* — but it is UB by contract, Miri flags it, and the
/// "aligned to 1, but the planner aligns offsets to 64, so this is safe"
/// reasoning that used to guard these casts is wrong: aligning an **offset**
/// does nothing if the **base** is unaligned.
///
/// `AlignedBytes` fixes the base instead. It derefs to `[u8]`, so it drops in
/// wherever a `Vec<u8>` arena/backing-store was, and [`AlignedBytes::as_slice_of`]
/// hands out a borrowed `&[T]` soundly.
pub struct AlignedBytes {
    chunks: Vec<Chunk>,
    len: usize,
}

impl AlignedBytes {
    /// A zero-filled buffer of `len` bytes, 64-byte aligned.
    pub fn zeroed(len: usize) -> Self {
        let n_chunks = len.div_ceil(ALIGNED_BYTES_ALIGN);
        Self {
            chunks: vec![Chunk([0u8; ALIGNED_BYTES_ALIGN]); n_chunks],
            len,
        }
    }

    /// Copy `data` into a fresh 64-byte-aligned buffer.
    pub fn from_slice(data: &[u8]) -> Self {
        let mut out = Self::zeroed(data.len());
        out.as_mut_slice().copy_from_slice(data);
        out
    }

    /// Logical length in bytes (not the rounded-up chunk capacity).
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the buffer holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `chunks` holds at least `len` bytes of initialized storage
        // (chunks are zero-filled on construction), and `u8` has alignment 1,
        // so any pointer is aligned for it.
        unsafe { std::slice::from_raw_parts(self.chunks.as_ptr().cast::<u8>(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as `as_slice`, and `&mut self` makes the borrow exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.chunks.as_mut_ptr().cast::<u8>(), self.len) }
    }

    /// Borrow the whole buffer as `&[T]`, dropping any trailing partial
    /// element. Cannot fail: the base is 64-aligned and every element type's
    /// alignment is at most 64 (checked at compile time).
    pub fn as_slice_of<T: AnyBitPattern>(&self) -> &[T] {
        slice_at(self.as_slice(), 0, self.len)
    }

    /// Borrow the byte range `[offset, offset + len_bytes)` as `&[T]`.
    ///
    /// # Panics
    /// Panics if the range is out of bounds, or if `offset` is not a multiple
    /// of `align_of::<T>()` — an unaligned offset from an aligned base is
    /// still an unaligned address, and that is exactly the bug this type
    /// exists to prevent, so it is a loud failure rather than silent UB.
    #[track_caller]
    pub fn slice_of<T: AnyBitPattern>(&self, offset: usize, len_bytes: usize) -> &[T] {
        assert_eq!(
            offset % align_of::<T>(),
            0,
            "AlignedBytes::slice_of: offset {offset} is not {}-aligned",
            align_of::<T>()
        );
        slice_at(self.as_slice(), offset, len_bytes)
    }

    /// Mutable [`AlignedBytes::slice_of`].
    ///
    /// # Panics
    /// Same conditions as [`AlignedBytes::slice_of`].
    #[track_caller]
    pub fn slice_of_mut<T: AnyBitPattern + NoPadding>(
        &mut self,
        offset: usize,
        len_bytes: usize,
    ) -> &mut [T] {
        assert_eq!(
            offset % align_of::<T>(),
            0,
            "AlignedBytes::slice_of_mut: offset {offset} is not {}-aligned",
            align_of::<T>()
        );
        slice_at_mut(self.as_mut_slice(), offset, len_bytes)
    }
}

impl Clone for AlignedBytes {
    fn clone(&self) -> Self {
        Self {
            chunks: self.chunks.clone(),
            len: self.len,
        }
    }
}

impl std::fmt::Debug for AlignedBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AlignedBytes")
            .field("len", &self.len)
            .finish()
    }
}

impl std::ops::Deref for AlignedBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for AlignedBytes {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl From<&[u8]> for AlignedBytes {
    fn from(v: &[u8]) -> Self {
        Self::from_slice(v)
    }
}

impl From<Vec<u8>> for AlignedBytes {
    fn from(v: Vec<u8>) -> Self {
        Self::from_slice(&v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `&[u8]` that is deliberately not 4-aligned is the case the raw
    /// `from_raw_parts` cast got wrong. Both paths must agree.
    #[test]
    fn decode_le_agrees_on_aligned_and_misaligned_input() {
        let vals: Vec<f32> = (0..64).map(|i| i as f32 * 0.5 - 3.0).collect();
        let n_bytes = vals.len() * 4;

        // Skews 0..4 cover every residue class mod 4 relative to the (in
        // practice 16-aligned) Vec base, so at least three are unaligned —
        // exactly the input the raw `from_raw_parts` cast got wrong.
        for skew in 0..4usize {
            let mut bytes = vec![0u8; skew];
            for v in &vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            let got = decode_le::<f32>(&bytes[skew..skew + n_bytes]);
            assert_eq!(got.as_ref(), vals.as_slice(), "skew {skew}");
        }
    }

    #[test]
    fn decode_le_borrows_when_aligned_and_copies_when_not() {
        // `AlignedBytes`, not `Vec<u8>`: a `Vec<u8>` is only promised
        // align 1 (Miri places it anywhere), so "aligned" would be luck.
        let mut b = AlignedBytes::zeroed(12);
        b[1..5].copy_from_slice(&1.0f32.to_le_bytes());
        b[8..12].copy_from_slice(&2.0f32.to_le_bytes());
        let misaligned = decode_le::<f32>(&b[1..5]);
        assert!(matches!(misaligned, Cow::Owned(_)));
        let aligned = decode_le::<f32>(&b[8..12]);
        assert!(matches!(aligned, Cow::Borrowed(_)) == cfg!(target_endian = "little"));
        assert_eq!((misaligned[0], aligned[0]), (1.0, 2.0));
    }

    #[test]
    fn decode_le_drops_trailing_partial_element() {
        let bytes = [1u8, 0, 0, 0, 7, 7];
        assert_eq!(decode_le::<f32>(&bytes).len(), 1);
        assert_eq!(decode_le::<f32>(&[]).len(), 0);
    }

    #[test]
    fn aligned_bytes_base_is_over_aligned() {
        for len in [0usize, 1, 7, 64, 65, 4096] {
            let b = AlignedBytes::zeroed(len);
            assert_eq!(b.len(), len);
            assert_eq!(
                b.as_slice().as_ptr() as usize % ALIGNED_BYTES_ALIGN,
                0,
                "len {len}"
            );
            assert!(b.as_slice().iter().all(|&x| x == 0));
        }
    }

    #[test]
    fn aligned_bytes_round_trips_typed_slices() {
        let vals: Vec<f64> = vec![1.5, -2.25, 1e300];
        let mut b = AlignedBytes::zeroed(vals.len() * 8);
        b.slice_of_mut::<f64>(0, vals.len() * 8)
            .copy_from_slice(&vals);
        assert_eq!(b.slice_of::<f64>(0, vals.len() * 8), vals.as_slice());
        assert_eq!(b.as_slice_of::<f64>(), vals.as_slice());
        // Offsets stay aligned relative to the 64-aligned base.
        assert_eq!(b.slice_of::<f64>(8, 8), &vals[1..2]);
    }

    #[test]
    #[should_panic(expected = "not 8-aligned")]
    fn aligned_bytes_rejects_unaligned_offset() {
        let b = AlignedBytes::zeroed(64);
        let _ = b.slice_of::<f64>(4, 8);
    }

    #[test]
    fn try_cast_slice_reports_which_check_failed() {
        let b = AlignedBytes::from_slice(&[0u8; 16]);
        assert_eq!(try_cast_slice::<u32>(&b).map(<[u32]>::len), Ok(4));
        assert_eq!(
            try_cast_slice::<u32>(&b[..6]),
            Err(BytesError::Size { len: 6, elem: 4 })
        );
        let addr = b[1..].as_ptr() as usize;
        assert_eq!(
            try_cast_slice::<u32>(&b[1..13]),
            Err(BytesError::Misaligned { addr, align: 4 })
        );
        // Empty and aligned is a valid empty slice.
        assert_eq!(try_cast_slice::<f64>(&b[..0]).map(<[f64]>::len), Ok(0));
    }

    #[test]
    fn as_bytes_round_trips_through_cast_slice_mut() {
        let vals = [1.5f32, -0.0, f32::NAN, 7e-39];
        let mut b = AlignedBytes::zeroed(16);
        b.copy_from_slice(as_bytes(&vals));
        let back = try_cast_slice_mut::<f32>(&mut b).unwrap();
        assert_eq!(as_bytes(back), as_bytes(&vals)); // bitwise, NaN included
        back[0] = 2.0;
        as_bytes_mut(&mut back[1..2]).copy_from_slice(&3.0f32.to_ne_bytes());
        assert_eq!(&b.as_slice_of::<f32>()[..2], &[2.0, 3.0]);
    }

    #[test]
    fn byte_reader_parses_header_then_payload() {
        struct Header {
            magic: [u8; 4],
            flag: bool,
            n: u32,
        }
        impl ReadLe for Header {
            fn read_le(r: &mut ByteReader<'_>) -> Result<Self, BytesError> {
                let magic = r.read()?;
                let flag = r.read()?;
                r.skip(3)?; // reserved
                Ok(Header {
                    magic,
                    flag,
                    n: r.read()?,
                })
            }
        }
        let mut file = b"RLXB\x01\0\0\0".to_vec();
        file.extend_from_slice(&3u32.to_le_bytes());
        for v in [10u16, 20, 30] {
            file.extend_from_slice(&v.to_le_bytes());
        }
        // An odd skew makes the payload misaligned for u16 → decoded path.
        for skew in 0..2 {
            let mut buf = vec![0u8; skew];
            buf.extend_from_slice(&file);
            let (h, body) = split_header::<Header>(&buf[skew..]).unwrap();
            assert_eq!((&h.magic, h.flag, h.n), (b"RLXB", true, 3));
            let mut r = ByteReader::new(body);
            assert_eq!(
                r.slice::<u16>(h.n as usize).unwrap().as_ref(),
                &[10, 20, 30]
            );
            assert!(r.is_empty());
        }
    }

    #[test]
    fn byte_reader_errors_instead_of_panicking() {
        let data = [2u8, 0, 0];
        let mut r = ByteReader::new(&data);
        assert_eq!(
            r.read::<bool>(),
            Err(BytesError::Invalid {
                offset: 0,
                what: "bool"
            })
        );
        assert_eq!(
            r.read::<u32>(),
            Err(BytesError::Truncated {
                offset: 1,
                need: 4,
                have: 2
            })
        );
        // A failed read does not advance.
        assert_eq!(r.position(), 1);
        assert_eq!(r.read::<u16>(), Ok(0));
        // A corrupt count must not wrap into a small length.
        let mut r = ByteReader::new(&data);
        assert!(matches!(
            r.slice::<u64>(usize::MAX / 4),
            Err(BytesError::Truncated { .. })
        ));
        assert!(matches!(
            ByteReader::at(&data, 4),
            Err(BytesError::Truncated {
                offset: 0,
                need: 4,
                have: 3
            })
        ));
    }
}
