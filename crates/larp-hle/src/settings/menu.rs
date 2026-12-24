//! The settings menu over the game (F10): toggled with F10, driven by a
//! pad's d-pad or left stick, A, B, X and the shoulders, by the keyboard's
//! arrows, Enter, Escape, Delete, Tab and the page keys, or by the mouse
//! (`crate::modules::gameinput` gives the buttons held at each of its
//! polls, [`pointer`] the window's mouse). While it is open, and until
//! everything is let go after it closes, the title is given no pad or
//! keyboard input. Drawn by `larp_gpu::overlay` (`larp_overlay::settings`).
//!
//! Keyboard, pad and pointer all operate on the same selected catalog item
//! ([`catalog`]). Pages: Graphics, Display, Controls, Key bindings and
//! Advanced.

mod catalog;
mod change;
mod controls;
mod input;
mod mouse;
pub(crate) mod pointer;
mod view;

#[cfg(test)]
mod tests;

use std::time::{Duration, Instant};

use larp_gpu::overlay;
use larp_overlay::{SettingsView, Vram, settings::{Status, Target}};

use super::{Opt, State, zh};
use catalog::{Item, Tab};
use controls::Id;
pub use input::{input, input_with_keys};

/// The menu's actions, as bits of what is held.
pub const UP: u32 = 1;
pub const DOWN: u32 = 2;
pub const LEFT: u32 = 4;
pub const RIGHT: u32 = 8;
pub const CONFIRM: u32 = 0x10;
pub const BACK: u32 = 0x20;
pub const PREV_PAGE: u32 = 0x40;
pub const NEXT_PAGE: u32 = 0x80;
pub const TOGGLE: u32 = 0x100;
/// F7 switches the `first_person` option even when the menu is closed.
pub const FIRST_PERSON: u32 = 0x200;
/// The selected setting back to its default (Delete, a pad's X).
pub const RESET: u32 = 0x400;

const DIRECTIONS: u32 = UP | DOWN | LEFT | RIGHT;
/// A direction held repeats after this, then this often.
const REPEAT_AFTER: Duration = Duration::from_millis(350);
const REPEAT_EVERY: Duration = Duration::from_millis(90);
/// The most the title waits for everything to be let go after F10 closes.
const SWALLOW_MAX: Duration = Duration::from_secs(2);

#[derive(Debug, Default)]
struct Rebind {
    control_idx: usize,
    /// Wait for the Enter/A press that started rebinding to be released first.
    wait_release: bool,
    /// A key already down when capture starts is not the player's next press.
    ignored: Vec<u8>,
}

#[derive(Clone, Copy, Default)]
struct Position {
    // Row indices change when a dependent setting appears or disappears.
    item: Option<Item>,
    scroll: f32,
}

/// A step shown but not yet saved: saved when the player stops stepping
/// ([`change::flush`]).
struct Pending {
    item: Item,
    // Always the underlying choice, even if its place in the list changes.
    index: usize,
    due: Instant,
}

#[derive(Default)]
pub(super) struct Menu {
    open: bool,
    page: usize,
    positions: [Position; Tab::ALL.len()],
    pending: Option<Pending>,
    rebind: Option<Rebind>,
    /// Reset all controls asks for a second press.
    armed: bool,
    /// Quit was asked for once; asking again quits.
    quitting: bool,
    /// The header's Quit button has the focus: the page buttons go to it
    /// past the last tab (or before the first), so a pad can reach it.
    header: bool,
    /// What was held at the last poll.
    held: u32,
    /// The direction repeating and when it repeats next.
    repeat: Option<(u32, Instant)>,
    /// Closed: the title gets nothing until all is let go, or until then.
    swallow: Option<Instant>,
    status: Option<Status>,
    hover: Option<Target>,
    drag: Option<mouse::Drag>,
    // The same rows as the picture under the pointer. Headings have no item.
    items: Vec<Option<Item>>,
    shown: Option<SettingsView>,
    /// Scroll the selection into view on the next picture.
    reveal: bool,
    limiter_seen: u64,
    sampled: Option<Instant>,
    stats: (Option<f32>, Option<Vram>),
}

impl Menu {
    fn selected(&self) -> Option<Item> {
        self.positions[self.page].item
    }

    fn shown_index(&self, item: Item) -> Option<usize> {
        self.pending.as_ref().filter(|p| p.item == item).map(|p| p.index)
    }

    fn report(&mut self, result: Result<(), String>, success: &str) {
        self.status = Some(match result {
            Ok(()) => Status { text: success.into(), problem: false },
            Err(text) => Status { text, problem: true },
        });
    }

    fn leave(&mut self) {
        self.status = None;
        self.armed = false;
        self.drag = None;
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Action {
    Select(Item),
    Tab(usize),
    Step(i32),
    Press,
    Fraction(f32),
    Reset,
    Scroll(f32),
    Release,
    Close,
    Quit,
    /// Takes the quit question back.
    Cancel,
    /// Focus the header's Quit button.
    Header,
}

/// The header's Quit button is shown (`menu_quit`, `LARP_MENU_QUIT`).
#[cfg(not(test))]
static QUIT_BUTTON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
// Per test thread, so a test that turns it off leaves the others alone.
#[cfg(test)]
thread_local! {
    static QUIT_BUTTON: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

pub(crate) fn set_quit_button(on: bool) {
    #[cfg(not(test))]
    QUIT_BUTTON.store(on, std::sync::atomic::Ordering::Relaxed);
    #[cfg(test)]
    QUIT_BUTTON.with(|q| q.set(on));
}

fn quit_button() -> bool {
    #[cfg(not(test))]
    return QUIT_BUTTON.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(test)]
    QUIT_BUTTON.with(std::cell::Cell::get)
}

#[cfg(test)]
thread_local! {
    /// How many times the menu quit the game.
    static QUITS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

fn act(s: &mut State, action: Action, now: Instant) -> bool {
    // Anything but looking around answers "no" to quitting, and redraws.
    let cancelled = !matches!(action, Action::Quit | Action::Select(_) | Action::Scroll(_) | Action::Release)
        && std::mem::take(&mut s.menu.quitting);
    // Anything but the question itself moves the focus off the header.
    let left = !matches!(action, Action::Quit | Action::Cancel | Action::Header | Action::Scroll(_) | Action::Release)
        && std::mem::take(&mut s.menu.header);
    apply(s, action, now) || cancelled || left
}

fn apply(s: &mut State, action: Action, now: Instant) -> bool {
    match action {
        // `act` took the question back already.
        Action::Cancel => return false,
        Action::Header => s.menu.header = true,
        // Turned off, the button is gone and nothing asks.
        Action::Quit if !quit_button() && !s.menu.quitting => return false,
        Action::Quit => {
            if !std::mem::replace(&mut s.menu.quitting, true) {
                return true;
            }
            change::flush(s);
            input::close(s, now);
            #[cfg(test)]
            QUITS.with(|q| q.set(q.get() + 1));
            #[cfg(not(test))]
            crate::modules::lifecycle::end_title("Quit in the VODKA menu", Box::new(|| {}));
        }
        Action::Close => {
            change::flush(s);
            input::close(s, now);
        }
        Action::Tab(page) => {
            if s.menu.page == page {
                return false;
            }
            s.menu.leave();
            if !change::flush(s) {
                return true;
            }
            s.menu.page = page;
            s.menu.hover = None;
        }
        Action::Select(item) => {
            if s.menu.selected() == Some(item) {
                return false;
            }
            s.menu.leave();
            // A setting that only shows with the new choice must not be
            // edited when that choice was not saved.
            if !change::flush(s) {
                return true;
            }
            s.menu.positions[s.menu.page].item = Some(item);
        }
        Action::Scroll(to) => {
            let Some(view) = &s.menu.shown else { return false };
            let scroll = to.clamp(0.0, view.scroll_most());
            if scroll == view.scroll {
                return false;
            }
            s.menu.positions[s.menu.page].scroll = scroll;
            s.menu.hover = None;
        }
        Action::Release => {
            s.menu.drag = None;
            let waiting = s.menu.pending.is_some();
            change::flush(s);
            return waiting;
        }
        _ => {
            let Some(item) = s.menu.selected() else { return false };
            return change::edit(s, item, action, now);
        }
    }
    true
}

/// The size the title draws at this run, (0, 0) before its first apply.
fn output() -> (u32, u32) {
    super::RUN_OUTPUT.lock().unwrap_or_else(|e| e.into_inner()).size
}

fn option<'a>(s: &'a State, key: &str) -> Option<&'a Opt> {
    s.opts.iter().find(|o| o.def.key == key)
}

/// `en`, or its Chinese with the menu in Chinese ([`zh::ui`]).
fn tr(en: &'static str) -> &'static str {
    if zh::enabled() { zh::ui(en).unwrap_or(en) } else { en }
}
