//! Optional Linux huge-page advice for a freshly allocated codeword buffer.
//!
//! This never changes the process-wide THP policy or promises that a huge
//! page was allocated. It only asks the kernel to consider fully owned pages
//! within one allocation, before the encoder first-touches its entries.

const MIN_HINT_BYTES: usize = 8 << 20;

#[derive(Debug)]
pub(super) enum HugepageHint {
    Disabled,
    TooSmall,
    Unsupported,
    InvalidRange,
    PageSizeUnavailable,
    Requested { bytes: usize },
    Failed { errno: Option<i32> },
}

impl core::fmt::Display for HugepageHint {
    fn fmt(&self, output: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Disabled => output.write_str("disabled"),
            Self::TooSmall => output.write_str("too_small"),
            Self::Unsupported => output.write_str("unsupported"),
            Self::InvalidRange => output.write_str("invalid_range"),
            Self::PageSizeUnavailable => output.write_str("page_size_unavailable"),
            Self::Requested { bytes } => write!(output, "requested bytes={bytes}"),
            Self::Failed { errno } => write!(output, "failed errno={errno:?}"),
        }
    }
}

/// Returns the complete pages contained in `[address, address + byte_len)`.
/// Rounding inward excludes allocator metadata and neighboring allocations.
fn owned_page_range(address: usize, byte_len: usize, page_size: usize) -> Option<(usize, usize)> {
    if byte_len == 0 || !page_size.is_power_of_two() {
        return None;
    }
    let end = address.checked_add(byte_len)?;
    let mask = page_size.checked_sub(1)?;
    let first = address.checked_add(mask)? & !mask;
    let last = end & !mask;
    let length = last.checked_sub(first)?;
    (length != 0).then_some((first, length))
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    // Linux <unistd.h>: int getpagesize(void).
    fn getpagesize() -> core::ffi::c_int;
    // Linux <sys/mman.h>: int madvise(void *, size_t, int).
    fn madvise(
        address: *mut core::ffi::c_void,
        length: usize,
        advice: core::ffi::c_int,
    ) -> core::ffi::c_int;
}

/// Advises only the fully owned pages of a large, fresh codeword allocation.
///
/// `QA_CODEWORD_HUGEPAGES=0` disables the hint. Non-Linux targets and buffers
/// smaller than 8 MiB are unchanged. A failed hint is non-fatal. A successful
/// request does not establish that the kernel actually backed it with THP.
///
/// # Safety
///
/// `pointer` must address a live allocation exclusively owned by the caller,
/// with at least `byte_len` contiguous writable bytes. The allocation must
/// remain live throughout this call. Its bytes may be uninitialized: this
/// function does not read them, and MADV_HUGEPAGE neither discards nor changes
/// contents. Call this before the encoder's first-touch tasks are started.
pub(super) unsafe fn advise_codeword_hugepages(pointer: *mut u8, byte_len: usize) -> HugepageHint {
    if std::env::var("QA_CODEWORD_HUGEPAGES").as_deref() == Ok("0") {
        return HugepageHint::Disabled;
    }
    if byte_len < MIN_HINT_BYTES {
        return HugepageHint::TooSmall;
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pointer;
        HugepageHint::Unsupported
    }
    #[cfg(target_os = "linux")]
    {
        // Linux <bits/mman-linux.h> and <asm-generic/mman-common.h> define
        // MADV_HUGEPAGE as 14. It is advisory, unlike destructive DONTNEED.
        const MADV_HUGEPAGE: core::ffi::c_int = 14;
        if pointer.is_null() {
            return HugepageHint::InvalidRange;
        }
        // SAFETY: getpagesize has no pointer arguments or caller obligations.
        let raw_page_size = unsafe { getpagesize() };
        let Ok(page_size) = usize::try_from(raw_page_size) else {
            return HugepageHint::PageSizeUnavailable;
        };
        if !page_size.is_power_of_two() {
            return HugepageHint::PageSizeUnavailable;
        }
        let address = pointer as usize;
        let Some((first, length)) = owned_page_range(address, byte_len, page_size) else {
            return HugepageHint::InvalidRange;
        };
        let Some(offset) = first.checked_sub(address) else {
            return HugepageHint::InvalidRange;
        };
        // SAFETY: inward rounding and checked arithmetic keep this full-page
        // interval inside the caller's exclusively owned, live allocation.
        // Preserve the allocation's pointer provenance when forming the view.
        let result = unsafe { madvise(pointer.add(offset).cast(), length, MADV_HUGEPAGE) };
        if result == 0 {
            HugepageHint::Requested { bytes: length }
        } else {
            HugepageHint::Failed {
                errno: std::io::Error::last_os_error().raw_os_error(),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::owned_page_range;

    #[test]
    fn page_advice_range_rounds_inward() {
        assert_eq!(owned_page_range(4096, 8192, 4096), Some((4096, 8192)));
        assert_eq!(
            owned_page_range(4096 + 37, 3 * 4096 + 13, 4096),
            Some((8192, 8192))
        );
        assert_eq!(
            owned_page_range(4096 + 1, 8192 - 1, 4096),
            Some((8192, 4096))
        );
        assert_eq!(
            owned_page_range(65536 + 1, 3 * 65536 - 1, 65536),
            Some((131072, 131072))
        );
    }

    #[test]
    fn page_advice_range_rejects_empty_and_invalid_pages() {
        assert_eq!(owned_page_range(4096, 0, 4096), None);
        assert_eq!(owned_page_range(4096 + 1, 4096 - 1, 4096), None);
        assert_eq!(owned_page_range(4096 + 1, 4096 - 2, 4096), None);
        assert_eq!(owned_page_range(4096, 8192, 0), None);
        assert_eq!(owned_page_range(4096, 8192, 3), None);
    }

    #[test]
    fn page_advice_range_rejects_overflow() {
        assert_eq!(owned_page_range(usize::MAX - 2, 4, 4096), None);
        assert_eq!(owned_page_range(usize::MAX - 2, 1, 4096), None);
        assert_eq!(owned_page_range(4096, usize::MAX, 4096), None);
        let page = 4096;
        let aligned = usize::MAX & !(page - 1);
        assert_eq!(
            owned_page_range(aligned - page, page, page),
            Some((aligned - page, page))
        );
    }

    #[test]
    fn page_advice_ranges_stay_inside_the_allocation() {
        for page in [1usize, 2, 64, 4096, 65536] {
            for address in [page, page + 1, 2 * page - 1, 2 * page, 2 * page + 1] {
                for length in [0, 1, page - 1, page, page + 1, 3 * page + 17] {
                    if let Some((first, length_pages)) = owned_page_range(address, length, page) {
                        assert_eq!(first % page, 0);
                        assert_eq!(length_pages % page, 0);
                        assert!(length_pages > 0);
                        assert!(first >= address);
                        assert!(first + length_pages <= address + length);
                    }
                }
            }
        }
    }
}
