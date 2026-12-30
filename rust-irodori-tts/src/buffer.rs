//! キャッシュラインに揃えたメモリと、スレッドで分けて書くための窓口。

use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use std::ops::{Deref, DerefMut};

/// すべてのビットが 0 でも、どんなビットの並びでも、正しい値になる型。
///
/// # Safety
/// 実装する型には、上の性質と、64 バイト以下の揃えが要る。
pub unsafe trait Plain: Copy + Send + Sync {}
// SAFETY: 数はどれも条件を満たす
unsafe impl Plain for u8 {}
// SAFETY: 同上
unsafe impl Plain for u32 {}
// SAFETY: 同上
unsafe impl Plain for f32 {}

/// 64 バイトに揃えた配列。AMX と AVX-512 は、揃っていないと遅くなる。
pub struct Buffer<T> {
    start: *mut T,
    len: usize,
    /// 確保したバイト数。0 なら確保していない。
    size: usize,
}

// SAFETY: 自分だけが持つメモリなので、Vec と同じ
unsafe impl<T: Plain> Send for Buffer<T> {}
// SAFETY: 同上
unsafe impl<T: Plain> Sync for Buffer<T> {}

impl<T> Default for Buffer<T> {
    fn default() -> Self {
        Buffer { start: std::ptr::without_provenance_mut(64), len: 0, size: 0 }
    }
}

fn layout(size: usize) -> Layout {
    Layout::from_size_align(size, 64).expect("大きすぎる配列")
}

impl<T: Plain> Buffer<T> {
    /// 0 で埋めた配列。
    pub fn new(len: usize) -> Self {
        let mut b = Self::default();
        b.resize(len);
        b
    }

    /// 長さを変える。足りなければ、0 で埋めて確保し直し、前の中身を移す。確保し直さずに伸ばした分は、
    /// 0 とは限らない。
    pub fn resize(&mut self, len: usize) {
        let size = len * size_of::<T>();
        if size > self.size {
            let layout = layout(size.next_multiple_of(64));
            // SAFETY: 大きさは 0 ではない。確保した範囲だけに書く
            unsafe {
                let start = alloc_zeroed(layout);
                if start.is_null() {
                    handle_alloc_error(layout);
                }
                start.copy_from_nonoverlapping(self.start.cast(), self.len * size_of::<T>());
                *self = Buffer { start: start.cast(), len, size: layout.size() };
            }
        }
        self.len = len;
    }
}

impl<T> Drop for Buffer<T> {
    fn drop(&mut self) {
        if self.size > 0 {
            // SAFETY: resize が、同じ大きさと揃えで確保した
            unsafe { dealloc(self.start.cast(), layout(self.size)) };
        }
    }
}

impl<T: Plain> Deref for Buffer<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: len 個ぶん以上を確保して 0 で埋めてあり、T はどんなビットの並びでもよい
        unsafe { std::slice::from_raw_parts(self.start, self.len) }
    }
}

impl<T: Plain> DerefMut for Buffer<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: 上と同じ
        unsafe { std::slice::from_raw_parts_mut(self.start, self.len) }
    }
}

/// 1 つの配列の別々の場所を、複数のスレッドから書くための入れ物。
#[derive(Clone, Copy)]
pub struct Shared<'a, T> {
    start: *mut T,
    len: usize,
    life: std::marker::PhantomData<&'a mut [T]>,
}

// SAFETY: 重ならない場所だけを触ることを、slice の呼び出し側が守る
unsafe impl<T: Send> Send for Shared<'_, T> {}
unsafe impl<T: Send> Sync for Shared<'_, T> {}

impl<'a, T> Shared<'a, T> {
    pub fn new(slice: &'a mut [T]) -> Self {
        Shared { start: slice.as_mut_ptr(), len: slice.len(), life: std::marker::PhantomData }
    }

    /// `at` から `len` 個。
    ///
    /// # Safety
    /// 返した範囲を使い終わるまで、ほかの場所から同じ範囲に触れないこと。
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice(&self, at: usize, len: usize) -> &'a mut [T] {
        assert!(at <= self.len && len <= self.len - at);
        // SAFETY: 範囲は確かめた。重ならないことは呼び出し側が守る
        unsafe { std::slice::from_raw_parts_mut(self.start.add(at), len) }
    }
}
