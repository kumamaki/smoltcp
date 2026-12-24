use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::sync::Arc;
use alloc::vec;
use core::fmt;
use core::sync::atomic::{AtomicUsize, Ordering};

/// Shared atomic page budget for [`PagedRecvBuffer`] instances.
///
/// Tracks total allocated pages against a configured maximum across threads,
/// along with the number of incoming payload bytes refused due to budget
/// exhaustion.
#[derive(Clone, Debug)]
pub struct PageBudget {
    inner: Arc<PageBudgetInner>,
}

#[derive(Debug)]
struct PageBudgetInner {
    page_size: usize,
    max_pages: usize,
    used_pages: AtomicUsize,
    refused_bytes: AtomicUsize,
}

impl PageBudget {
    /// Create a shared page budget with the given fixed `page_size` (in bytes)
    /// and soft page limit `max_pages`.
    ///
    /// # Panics
    ///
    /// Panics if `page_size` is zero or if `page_size * max_pages` overflows `usize`.
    pub fn new(page_size: usize, max_pages: usize) -> Self {
        assert!(page_size > 0, "page size must be non-zero");
        assert!(
            max_pages.checked_mul(page_size).is_some(),
            "page budget byte capacity overflow"
        );
        Self {
            inner: Arc::new(PageBudgetInner {
                page_size,
                max_pages,
                used_pages: AtomicUsize::new(0),
                refused_bytes: AtomicUsize::new(0),
            }),
        }
    }

    /// Return the fixed size in bytes of each allocated page.
    #[inline]
    pub fn page_size(&self) -> usize {
        self.inner.page_size
    }

    /// Return the configured maximum page count.
    #[inline]
    pub fn max_pages(&self) -> usize {
        self.inner.max_pages
    }

    /// Return the configured maximum budget in bytes (`max_pages * page_size`).
    #[inline]
    pub fn max_bytes(&self) -> usize {
        self.inner.max_pages * self.inner.page_size
    }

    /// Return the number of pages currently allocated across all buffers sharing this budget.
    #[inline]
    pub fn used_pages(&self) -> usize {
        self.inner.used_pages.load(Ordering::Acquire)
    }

    /// Return the number of bytes currently held in allocated pages.
    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.used_pages().saturating_mul(self.inner.page_size)
    }

    /// Return the number of unallocated pages remaining below `max_pages`.
    #[inline]
    pub fn free_pages(&self) -> usize {
        self.inner.max_pages.saturating_sub(self.used_pages())
    }

    /// Return the number of unallocated bytes remaining below `max_bytes`.
    #[inline]
    pub fn free_bytes(&self) -> usize {
        self.free_pages().saturating_mul(self.inner.page_size)
    }

    /// Return the cumulative number of incoming payload bytes refused because the
    /// budget was exhausted.
    #[inline]
    pub fn refused_bytes(&self) -> usize {
        self.inner.refused_bytes.load(Ordering::Relaxed)
    }

    fn try_acquire(&self, count: usize) -> bool {
        if count == 0 {
            return true;
        }
        let mut current = self.inner.used_pages.load(Ordering::Acquire);
        loop {
            let Some(next) = current
                .checked_add(count)
                .filter(|&n| n <= self.inner.max_pages)
            else {
                return false;
            };
            match self.inner.used_pages.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(observed) => current = observed,
            }
        }
    }

    fn force_acquire(&self, count: usize) {
        if count > 0 {
            self.inner.used_pages.fetch_add(count, Ordering::AcqRel);
        }
    }

    fn release(&self, count: usize) {
        if count > 0 {
            let previous = self.inner.used_pages.fetch_sub(count, Ordering::AcqRel);
            debug_assert!(previous >= count);
        }
    }

    fn record_refused(&self, bytes: usize) {
        if bytes > 0 {
            self.inner.refused_bytes.fetch_add(bytes, Ordering::Relaxed);
        }
    }
}

/// Token representing pages reserved against a [`PageBudget`] prior to committing
/// a received segment.
#[must_use]
#[derive(Debug)]
pub(crate) struct ReservedPages(usize);

/// On-demand paged TCP receive buffer backed by a shared [`PageBudget`].
///
/// The buffer exposes a fixed nominal capacity (used to negotiate TCP window
/// scaling) while allocating fixed-size pages only as data arrives and returning
/// them as soon as they are read, reset, or dropped.
pub struct PagedRecvBuffer {
    budget: PageBudget,
    nominal_capacity: usize,
    pages: VecDeque<Option<Box<[u8]>>>,
    head_offset: usize,
    length: usize,
    allocated_pages: usize,
}

impl fmt::Debug for PagedRecvBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PagedRecvBuffer")
            .field("nominal_capacity", &self.nominal_capacity)
            .field("length", &self.length)
            .field("head_offset", &self.head_offset)
            .field("allocated_pages", &self.allocated_pages)
            .field("budget", &self.budget)
            .finish()
    }
}

impl PagedRecvBuffer {
    /// Create a paged receive buffer sharing `budget` with the given
    /// `nominal_capacity` in bytes.
    ///
    /// # Panics
    ///
    /// Panics if `nominal_capacity` exceeds 1 GiB (RFC 7323 maximum scaled window).
    pub fn new(budget: PageBudget, nominal_capacity: usize) -> Self {
        #[cfg(not(target_pointer_width = "16"))]
        assert!(
            nominal_capacity <= (1 << 30),
            "receiving buffer too large, cannot exceed 1 GiB"
        );

        Self {
            budget,
            nominal_capacity,
            pages: VecDeque::new(),
            head_offset: 0,
            length: 0,
            allocated_pages: 0,
        }
    }

    /// Return the shared [`PageBudget`] backing this buffer.
    #[inline]
    pub fn budget(&self) -> &PageBudget {
        &self.budget
    }

    /// Return the nominal capacity of the receive buffer in bytes.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.nominal_capacity
    }

    /// Return the number of contiguous queued bytes ready to read.
    #[inline]
    pub fn len(&self) -> usize {
        self.length
    }

    /// Return the remaining nominal window (`capacity() - len()`).
    #[inline]
    pub fn window(&self) -> usize {
        self.nominal_capacity - self.length
    }

    /// Query whether no contiguous bytes are queued for reading.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// Return the number of pages currently held by this buffer.
    #[inline]
    pub fn allocated_pages(&self) -> usize {
        self.allocated_pages
    }

    /// Return the number of bytes currently held in allocated pages by this buffer.
    #[inline]
    pub fn allocated_bytes(&self) -> usize {
        self.allocated_pages * self.budget.page_size()
    }

    /// Release all held pages back to the budget and reset buffer offsets.
    pub(crate) fn clear(&mut self) {
        self.pages.clear();
        if self.allocated_pages > 0 {
            self.budget.release(self.allocated_pages);
            self.allocated_pages = 0;
        }
        self.head_offset = 0;
        self.length = 0;
    }

    /// Release any trailing partially-used page when both the queued buffer and
    /// out-of-order assembler are empty.
    pub(crate) fn reclaim_if_empty(&mut self) {
        debug_assert_eq!(self.length, 0);
        if !self.pages.is_empty() || self.allocated_pages > 0 || self.head_offset > 0 {
            self.clear();
        }
    }

    /// Pop any fully consumed front pages left behind by `dequeue_many_with`.
    pub(crate) fn drop_consumed_front_pages(&mut self) {
        let page_size = self.budget.page_size();
        while self.head_offset >= page_size {
            self.head_offset -= page_size;
            if let Some(Some(_page)) = self.pages.pop_front() {
                self.allocated_pages -= 1;
                self.budget.release(1);
            }
        }
    }

    /// Discard any out-of-order pages beyond the contiguous readable range
    /// (`[head_offset .. head_offset + len)`), keeping unread data intact.
    pub(crate) fn discard_unallocated(&mut self) {
        self.drop_consumed_front_pages();
        if self.length == 0 {
            self.clear();
            return;
        }
        let page_size = self.budget.page_size();
        let keep_len = (self.head_offset + self.length - 1) / page_size + 1;
        let mut released = 0usize;
        while self.pages.len() > keep_len {
            if matches!(self.pages.pop_back(), Some(Some(_))) {
                released += 1;
            }
        }
        if released > 0 {
            self.allocated_pages -= released;
            self.budget.release(released);
        }
    }

    /// Reserve the pages required to write `data_len` bytes at `offset` past
    /// the current queued tail, without mutating buffer contents.
    ///
    /// When the shared budget is exhausted, writes landing within the first two
    /// front pages (`last_page < 2`) or starting at `RCV.NXT` on an empty buffer
    /// (`len() == 0 && offset == 0`) are exempt so a connection waiting on a hole
    /// can still make progress while bounding stopped readers to at most two extra
    /// pages per connection (for segments up to one page, `data_len <= page_size`).
    pub(crate) fn reserve_unallocated(
        &mut self,
        offset: usize,
        data_len: usize,
    ) -> Result<ReservedPages, ()> {
        self.drop_consumed_front_pages();
        if data_len == 0 {
            return Ok(ReservedPages(0));
        }
        debug_assert!(
            offset
                .checked_add(data_len)
                .is_some_and(|end| end <= self.window())
        );

        let page_size = self.budget.page_size();
        let start = self.head_offset + self.length + offset;
        let end = start + data_len;
        let first_page = start / page_size;
        let last_page = (end - 1) / page_size;

        let mut missing = 0usize;
        for idx in first_page..=last_page {
            if !self.pages.get(idx).is_some_and(Option::is_some) {
                missing += 1;
            }
        }
        if missing == 0 {
            return Ok(ReservedPages(0));
        }

        if self.budget.try_acquire(missing) {
            return Ok(ReservedPages(missing));
        }

        // Exempt only the first two front pages (or an empty buffer's front write
        // when a segment exceeds two pages), bounding stopped readers to at most
        // two pages per connection whenever `data_len <= page_size`.
        let exempt = last_page < 2 || (self.length == 0 && offset == 0);
        if exempt {
            self.budget.force_acquire(missing);
            return Ok(ReservedPages(missing));
        }

        self.budget.record_refused(data_len);
        Err(())
    }

    /// Return a previously reserved page count to the budget without allocating.
    pub(crate) fn release_reservation(&self, reserved: ReservedPages) {
        self.budget.release(reserved.0);
    }

    /// Commit `data` into the pages reserved by [`Self::reserve_unallocated`].
    pub(crate) fn write_reserved(&mut self, offset: usize, data: &[u8], reserved: ReservedPages) {
        if data.is_empty() {
            debug_assert_eq!(reserved.0, 0);
            return;
        }

        let page_size = self.budget.page_size();
        let start = self.head_offset + self.length + offset;
        let end = start + data.len();
        let first_page = start / page_size;
        let last_page = (end - 1) / page_size;

        if self.pages.len() <= last_page {
            self.pages.resize_with(last_page + 1, || None);
        }

        let mut allocated_now = 0usize;
        let mut page_idx = first_page;
        let mut page_off = start % page_size;
        let mut remaining = data;

        while !remaining.is_empty() {
            let page = self.pages[page_idx].get_or_insert_with(|| {
                allocated_now += 1;
                self.allocated_pages += 1;
                vec![0u8; page_size].into_boxed_slice()
            });
            let chunk = remaining.len().min(page_size - page_off);
            page[page_off..page_off + chunk].copy_from_slice(&remaining[..chunk]);
            remaining = &remaining[chunk..];
            page_idx += 1;
            page_off = 0;
        }

        debug_assert_eq!(allocated_now, reserved.0);
    }

    /// Advance the contiguous queued length after reassembly.
    pub(crate) fn enqueue_unallocated(&mut self, count: usize) {
        assert!(count <= self.window());
        self.length += count;
    }

    /// Call `f` with the largest contiguous slice of queued bytes in the front
    /// page and dequeue the count returned by `f`.
    ///
    /// Because `R` may borrow the slice passed to `f`, any fully consumed front
    /// page is released on the next `&mut self` operation rather than before
    /// returning `R`.
    pub(crate) fn dequeue_many_with<'b, R, F>(&'b mut self, f: F) -> (usize, R)
    where
        F: FnOnce(&'b mut [u8]) -> (usize, R),
    {
        self.drop_consumed_front_pages();
        if self.length == 0 {
            let (size, result) = f(&mut []);
            assert!(size == 0);
            return (0, result);
        }

        let page_size = self.budget.page_size();
        let max_size = self.length.min(page_size - self.head_offset);
        let page = self.pages[0]
            .as_deref_mut()
            .expect("queued bytes must have backing page");
        let (size, result) = f(&mut page[self.head_offset..self.head_offset + max_size]);
        assert!(size <= max_size);
        self.head_offset += size;
        self.length -= size;
        (size, result)
    }

    /// Dequeue up to `dst.len()` queued bytes into `dst`, releasing every
    /// completed page immediately.
    pub(crate) fn dequeue_slice(&mut self, mut dst: &mut [u8]) -> usize {
        self.drop_consumed_front_pages();
        if self.length == 0 || dst.is_empty() {
            return 0;
        }

        let page_size = self.budget.page_size();
        let mut remaining = self.length.min(dst.len());
        let total = remaining;

        while remaining > 0 {
            let page = self.pages[0]
                .as_deref()
                .expect("queued bytes must have backing page");
            let chunk = remaining.min(page_size - self.head_offset);
            dst[..chunk].copy_from_slice(&page[self.head_offset..self.head_offset + chunk]);
            dst = &mut dst[chunk..];
            remaining -= chunk;
            self.length -= chunk;
            self.head_offset += chunk;
            if self.head_offset == page_size {
                self.head_offset = 0;
                if let Some(Some(_page)) = self.pages.pop_front() {
                    self.allocated_pages -= 1;
                    self.budget.release(1);
                }
            }
        }

        total
    }

    /// Return the largest contiguous slice of queued bytes starting at `offset`
    /// within a single page, up to `size` bytes.
    pub(crate) fn get_allocated(&mut self, offset: usize, size: usize) -> &[u8] {
        self.drop_consumed_front_pages();
        if offset >= self.length || size == 0 {
            return &[];
        }
        let page_size = self.budget.page_size();
        let pos = self.head_offset + offset;
        let page_idx = pos / page_size;
        let page_off = pos % page_size;
        let avail = (self.length - offset).min(page_size - page_off).min(size);
        let page = self.pages[page_idx]
            .as_deref()
            .expect("queued bytes must have backing page");
        &page[page_off..page_off + avail]
    }

    /// Copy queued bytes starting at `offset` into `dst` across page boundaries
    /// without removing them.
    pub(crate) fn read_allocated(&mut self, offset: usize, mut dst: &mut [u8]) -> usize {
        self.drop_consumed_front_pages();
        if offset >= self.length || dst.is_empty() {
            return 0;
        }
        let page_size = self.budget.page_size();
        let mut remaining = (self.length - offset).min(dst.len());
        let total = remaining;
        let pos = self.head_offset + offset;
        let mut page_idx = pos / page_size;
        let mut page_off = pos % page_size;

        while remaining > 0 {
            let page = self.pages[page_idx]
                .as_deref()
                .expect("queued bytes must have backing page");
            let chunk = remaining.min(page_size - page_off);
            dst[..chunk].copy_from_slice(&page[page_off..page_off + chunk]);
            dst = &mut dst[chunk..];
            remaining -= chunk;
            page_idx += 1;
            page_off = 0;
        }

        total
    }
}

impl Drop for PagedRecvBuffer {
    fn drop(&mut self) {
        self.clear();
    }
}
