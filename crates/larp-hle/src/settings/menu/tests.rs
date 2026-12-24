//! The menu's words in both languages.

use super::*;
use crate::modules::gameinput::mnk;
use crate::settings::definitions;

#[test]
fn chinese_covers_every_row_group_and_fixed_word() {
    for def in definitions().filter(|d| catalog::offered(d)) {
        assert!(zh::setting(def.key).is_some(), "missing Chinese translation for setting {}", def.key);
    }
    for meta in mnk::CONTROLS {
        assert!(zh::binding(meta.key).is_some(), "missing Chinese translation for binding {}", meta.key);
    }
    for tab in Tab::ALL {
        for group in catalog::groups(tab) {
            assert!(zh::ui(group.title).is_some(), "group {}", group.title);
            if let Some(note) = group.note {
                assert!(zh::ui(note).is_some(), "note {note}");
            }
        }
    }
    for word in ["Graphics", "Display", "Controls", "Key bindings", "Advanced", "Close", "VRAM in use",
                 "Reset to default", "Press a key", "Apply", "Reset", "Rebind cancelled.", "Bound to",
                 "Binding cleared.", "Reset all controls to defaults.", "Layout preset applied.",
                 "Mouse & Keyboard inactive (check Enabled=1 or bindings.ini syntax).", "Could not save bindings.ini.",
                 "Could not save settings.ini. Check file access and try again.", ", from the next start"]
        .iter().chain(view::WORDS)
    {
        assert!(zh::ui(word).is_some(), "missing Chinese for {word:?}");
    }
}

#[test]
fn settings_view_lists_every_tab() {
    assert_eq!(Tab::ALL.len(), 5);
    let names: Vec<_> = Tab::ALL.iter().map(|t| t.name()).collect();
    if !zh::enabled() {
        assert_eq!(names, ["Graphics", "Display", "Controls", "Key bindings", "Advanced"]);
    }
}

#[test]
fn the_quit_button_asks_before_it_quits() {
    let mut s = State {
        path: std::env::temp_dir().join(format!("larp-quit-{}.ini", std::process::id())),
        file: super::super::file::File::parse(""),
        writable: false,
        opts: Vec::new(),
        menu: Menu::default(),
        manager: None,
        live: false,
        applied: false,
    };
    let now = Instant::now();
    let poll = |s: &mut State, held| input::poll_at(s, held, held != 0, &[], now);
    let ask = |s: &mut State| {
        poll(s, 0);
        assert!(act(s, Action::Quit, now));
        view::refresh(s, now, true);
        assert!(s.menu.open && s.menu.quitting);
    };
    assert!(poll(&mut s, TOGGLE));
    ask(&mut s);
    assert!(s.menu.shown.as_ref().is_some_and(|v| v.dialog.is_some()), "in a dialog");
    // Other keys do not get past the question.
    poll(&mut s, 0);
    poll(&mut s, NEXT_PAGE | DOWN);
    assert!(s.menu.open && s.menu.quitting && s.menu.page == 0);
    // Esc takes the question back and keeps the menu.
    poll(&mut s, 0);
    poll(&mut s, BACK);
    assert!(s.menu.open && !s.menu.quitting);
    assert!(s.menu.shown.as_ref().is_some_and(|v| v.dialog.is_none()));
    // Anything else takes it back too, and redraws even if it changes nothing.
    ask(&mut s);
    poll(&mut s, 0);
    let page = s.menu.page;
    assert!(act(&mut s, Action::Tab(page), now));
    assert!(!s.menu.quitting);
    // F10 closes the menu and the question, and does not quit.
    ask(&mut s);
    poll(&mut s, TOGGLE);
    assert!(!s.menu.open && !s.menu.quitting);
    assert_eq!(super::QUITS.with(|q| q.get()), 0);
    // Asked again, Enter quits (the test build does not end the process).
    poll(&mut s, 0);
    poll(&mut s, TOGGLE);
    ask(&mut s);
    poll(&mut s, 0);
    poll(&mut s, CONFIRM);
    assert!(!s.menu.open && !s.menu.quitting);
    assert_eq!(super::QUITS.with(|q| q.get()), 1);
}
#[test]
fn the_page_buttons_reach_the_quit_button_past_the_last_tab() {
    let mut s = State {
        path: std::env::temp_dir().join(format!("larp-quit-pad-{}.ini", std::process::id())),
        file: super::super::file::File::parse(""),
        writable: false,
        opts: Vec::new(),
        menu: Menu::default(),
        manager: None,
        live: false,
        applied: false,
    };
    let now = Instant::now();
    let poll = |s: &mut State, held| input::poll_at(s, held, held != 0, &[], now);
    let last = Tab::ALL.len() - 1;
    poll(&mut s, TOGGLE);
    poll(&mut s, 0);
    // Left of the first tab is the Quit button, lit like the open tab.
    poll(&mut s, PREV_PAGE);
    poll(&mut s, 0);
    assert!(s.menu.header && s.menu.page == 0);
    assert!(s.menu.shown.as_ref().is_some_and(|v| v.quit_focused));
    // Directions do nothing there; RB goes back to the first tab.
    poll(&mut s, RIGHT);
    poll(&mut s, 0);
    assert!(s.menu.header);
    poll(&mut s, NEXT_PAGE);
    poll(&mut s, 0);
    assert!(!s.menu.header && s.menu.page == 0);
    assert!(s.menu.shown.as_ref().is_some_and(|v| !v.quit_focused));
    // Right of the last tab, A asks; B takes it back and keeps the focus.
    for _ in 0..=last {
        poll(&mut s, NEXT_PAGE);
        poll(&mut s, 0);
    }
    assert!(s.menu.header && s.menu.page == last);
    poll(&mut s, CONFIRM);
    poll(&mut s, 0);
    assert!(s.menu.quitting && s.menu.shown.as_ref().is_some_and(|v| v.dialog.is_some()));
    assert!(s.menu.shown.as_ref().is_some_and(|v| !v.quit_focused), "the question's Quit is not lit");
    poll(&mut s, BACK);
    poll(&mut s, 0);
    assert!(s.menu.open && !s.menu.quitting && s.menu.header);
    // LB from there is the last tab again, already showing.
    poll(&mut s, PREV_PAGE);
    poll(&mut s, 0);
    assert!(!s.menu.header && s.menu.page == last);
    assert!(s.menu.shown.as_ref().is_some_and(|v| !v.quit_focused));
    assert_eq!(super::QUITS.with(|q| q.get()), 0);
}

#[test]
fn turned_off_the_quit_button_is_gone_and_the_tabs_wrap() {
    let mut s = State {
        path: std::env::temp_dir().join(format!("larp-quit-off-{}.ini", std::process::id())),
        file: super::super::file::File::parse(""),
        writable: false,
        opts: Vec::new(),
        menu: Menu::default(),
        manager: None,
        live: false,
        applied: false,
    };
    let now = Instant::now();
    let poll = |s: &mut State, held| input::poll_at(s, held, held != 0, &[], now);
    crate::settings::panels::apply(
        definitions().find(|d| d.key == "menu_quit").unwrap(),
        Some(0.0),
    );
    poll(&mut s, TOGGLE);
    poll(&mut s, 0);
    assert!(s.menu.shown.as_ref().is_some_and(|v| !v.quit_button));
    // LB on the first tab goes to the last, not to a Quit button.
    poll(&mut s, PREV_PAGE);
    poll(&mut s, 0);
    assert!(!s.menu.header && s.menu.page == Tab::ALL.len() - 1);
    // Nothing else asks either.
    assert!(!act(&mut s, Action::Quit, now));
    assert!(!s.menu.quitting);
    super::set_quit_button(true);
}
