//! Split-N top-k (k = 16) scratch and the shape test that selects it.
//!
//! `kernels/topk.cu`'s single-block kernel makes `k` passes over the row, so a
//! k = 16 top-k over a 200 k vocabulary reads 3.2 M floats to produce 16
//! indices. `topk_split_p1` / `topk_split_p2` read the row once instead: 64
//! blocks per row each keep their chunk's top 16, then one block merges the
//! 1024 candidates. Same strict total order (value descending, ties to the
//! smaller index), so the output is identical.
//!
//! The per-chunk candidates live in the buffer below. It is allocated once at
//! compile time (before any stream capture), and the step carries only its
//! device address, so a capture replays against the same pointer.

use cudarc::driver::{CudaContext, CudaSlice, DevicePtr};
use std::sync::{Arc, Mutex, OnceLock};

/// Blocks per row in pass 1 (see `TOPK_SPLIT_BLOCKS` in `kernels/topk.cu`).
pub const TOPK_SPLIT_BLOCKS: u32 = 64;
/// Candidates kept per chunk, and the `k` the split form is built for.
pub const TOPK_SPLIT_K: u32 = 16;
/// Rows the scratch covers; a wider graph keeps the single-block kernel.
pub const TOPK_SPLIT_MAX_ROWS: u32 = 512;
/// Below this the single-block kernel's 16 passes cost less than two launches.
const TOPK_SPLIT_MIN_INNER: u32 = 4096;
/// `outer * 64 * (16 values + 16 indices) * 4 B`.
pub const TOPK_SPLIT_SCRATCH_BYTES: usize = TOPK_SPLIT_MAX_ROWS as usize
    * TOPK_SPLIT_BLOCKS as usize
    * 2
    * TOPK_SPLIT_K as usize
    * std::mem::size_of::<f32>();

struct SharedScratch {
    _buf: CudaSlice<u8>,
    dev_ptr: u64,
}

static SCRATCH: OnceLock<Mutex<SharedScratch>> = OnceLock::new();

/// The device address of the shared candidate buffer. Allocated on first use —
/// which is graph compilation, never inside a capture — and never grown.
pub fn ensure_scratch(ctx: &Arc<CudaContext>) -> u64 {
    let mtx = SCRATCH.get_or_init(|| {
        let stream = ctx.default_stream();
        let buf = stream
            .alloc_zeros::<u8>(TOPK_SPLIT_SCRATCH_BYTES)
            .expect("rlx-cuda: failed to alloc top-k split scratch");
        let (ptr, _guard) = buf.device_ptr(&stream);
        let dev_ptr = ptr;
        drop(_guard);
        Mutex::new(SharedScratch { _buf: buf, dev_ptr })
    });
    mtx.lock().unwrap().dev_ptr
}

/// Whether `Op::TopK { k }` over `[outer, inner]` runs the split-N form.
///
/// Every other `k` keeps the generic kernel. `RLX_TOPK_SPLIT=0` forces the
/// generic kernel back for A/B comparison without rebuilding.
pub fn split_enabled(outer: u32, inner: u32, k: u32) -> bool {
    k == TOPK_SPLIT_K
        && inner >= TOPK_SPLIT_MIN_INNER
        && outer >= 1
        && outer <= TOPK_SPLIT_MAX_ROWS
        && rlx_ir::env::var("RLX_TOPK_SPLIT").as_deref() != Some("0")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_k16_on_a_wide_row_is_split() {
        assert!(split_enabled(8, 200_058, 16));
        assert!(split_enabled(1, 4096, 16));
        assert!(!split_enabled(8, 200_058, 8));
        assert!(!split_enabled(8, 200_058, 32));
        assert!(!split_enabled(8, 4095, 16));
        assert!(!split_enabled(TOPK_SPLIT_MAX_ROWS + 1, 200_058, 16));
        assert!(split_enabled(TOPK_SPLIT_MAX_ROWS, 200_058, 16));
    }

    #[test]
    fn scratch_fits_64_candidates_for_every_covered_row() {
        assert_eq!(TOPK_SPLIT_SCRATCH_BYTES, 4 << 20);
        assert_eq!(
            TOPK_SPLIT_SCRATCH_BYTES,
            TOPK_SPLIT_MAX_ROWS as usize * TOPK_SPLIT_BLOCKS as usize * 32 * 4
        );
    }
}
