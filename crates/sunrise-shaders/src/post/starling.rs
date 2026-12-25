//! Starling's part of post.rs, out of Sunrise's file (tools/starling/move_out.py): what Starling
//! adds there lives here, so a sync with Sunrise meets only the `mod` line.
#![allow(clippy::wildcard_imports)]

#[allow(unused_imports)]
use super::*;

/// `gbuffers_damagedblock` and its fallbacks (2.3, the spec's table: it falls back to
/// `gbuffers_terrain`, as in Iris). Without the chain a pack with no program of its own, Starling
/// Visuals among them, drew no breaking cracks at all.
pub(super) const DAMAGED_BLOCK: [&str; 5] = [
    "gbuffers_damagedblock",
    "gbuffers_terrain",
    "gbuffers_textured_lit",
    "gbuffers_textured",
    "gbuffers_basic",
];

/// A program that did not load.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Skipped {
    /// The program (`gbuffers_water`, `composite3`, `composite3_a` for a compute stage).
    pub name: String,
    /// Its errors, as `file:line: message`.
    pub reasons: Vec<String>,
}

/// Records that program `name` did not load, with its `reasons`.
pub(super) fn skip(post: &mut Post, name: &str, reasons: Vec<String>) {
    post.notes.extend(reasons.iter().cloned());
    post.notes.push(format!("{name}: skipped"));
    post.skipped.push(Skipped {
        name: name.to_owned(),
        reasons,
    });
}

/// How long this thread spent loading a pack's programs since the last [`take_load_times`].
#[derive(Clone, Debug, Default)]
pub struct LoadTimes {
    /// Reading the stage files: includes, macros and options (`preprocess`).
    pub read: std::time::Duration,
    /// Stage files read back as an earlier read left them, of this load or of one before.
    pub read_back: u32,
    /// From that GLSL to naga's modules: translated, or read back when it was kept.
    pub translate: std::time::Duration,
    /// Translations made, refused ones and a program loaded for several draws included.
    pub translations: u32,
    /// How many of them were read back instead (`keep_translations`).
    pub kept: u32,
    /// Each stage file translated, with how long it took.
    pub each: Vec<(String, std::time::Duration)>,
}

impl LoadTimes {
    /// The `count` stage files that took longest to translate, longest first.
    pub fn slowest(&self, count: usize) -> Vec<(String, std::time::Duration)> {
        let mut each = self.each.clone();
        each.sort_by_key(|e| std::cmp::Reverse(e.1));
        each.truncate(count);
        each
    }
}

thread_local! {
    static LOAD_TIMES: std::cell::RefCell<LoadTimes> = std::cell::RefCell::default();
}

/// This thread's times since the last call, which starts them over ([`load_post`] loads every
/// program on its caller's thread).
pub fn take_load_times() -> LoadTimes {
    LOAD_TIMES.take()
}

/// Counts a translation that was read back.
pub(crate) fn count_kept() {
    LOAD_TIMES.with_borrow_mut(|times| times.kept += 1);
}

/// Counts a stage file that was read back.
pub(crate) fn count_read_back() {
    LOAD_TIMES.with_borrow_mut(|times| times.read_back += 1);
}

/// `f`, its time counted as reading.
pub(super) fn timed_read<T>(f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let read = f();
    LOAD_TIMES.with_borrow_mut(|times| times.read += started.elapsed());
    read
}

/// `f` with a panic inside it turned into an error, its time counted as translation: a pack is not the game's own code, and a
/// program that makes the translator panic loses that program, not the pack.
pub(super) fn contained<T>(
    file: &str,
    f: impl FnOnce() -> Result<T, Vec<crate::Error>>,
) -> Result<T, Vec<crate::Error>> {
    let started = std::time::Instant::now();
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    let took = started.elapsed();
    LOAD_TIMES.with_borrow_mut(|times| {
        times.translate += took;
        times.translations += 1;
        times.each.push((file.to_owned(), took));
    });
    caught.unwrap_or_else(|payload| {
        let text = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .unwrap_or("unknown");
        Err(vec![crate::Error {
            file: file.to_owned(),
            line: 0,
            column: 0,
            stage: None,
            message: format!("internal error (translator panicked): {text}"),
            unprovided: None,
        }])
    })
}
