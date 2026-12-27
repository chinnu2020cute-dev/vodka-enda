//! The menu's words in both languages.

use super::*;
use crate::modules::gameinput::mnk;
use crate::settings::definitions;

#[test]
fn chinese_covers_every_row_group_and_fixed_word() {
    for def in definitions().filter(|d| catalog::offered(d)) {
        assert!(
            zh::setting(def.key).is_some(),
            "missing Chinese translation for setting {}",
            def.key
        );
    }
    for meta in mnk::CONTROLS {
        assert!(
            zh::binding(meta.key).is_some(),
            "missing Chinese translation for binding {}",
            meta.key
        );
    }
    for tab in Tab::ALL {
        for group in catalog::groups(tab) {
            assert!(zh::ui(group.title).is_some(), "group {}", group.title);
            if let Some(note) = group.note {
                assert!(zh::ui(note).is_some(), "note {note}");
            }
        }
    }
    for word in [
        "Graphics",
        "Display",
        "Controls",
        "DualSense",
        "Key bindings",
        "Advanced",
        "Close",
        "VRAM in use",
        "Reset to default",
        "Press a key",
        "Apply",
        "Reset",
        "Rebind cancelled.",
        "Bound to",
        "Binding cleared.",
        "Reset all controls to defaults.",
        "Layout preset applied.",
        "Mouse & Keyboard inactive (check Enabled=1 or bindings.ini syntax).",
        "Could not save bindings.ini.",
        "Could not save settings.ini. Check file access and try again.",
        ", from the next start",
    ]
    .iter()
    .chain(view::WORDS)
    {
        assert!(zh::ui(word).is_some(), "missing Chinese for {word:?}");
    }
}

#[test]
fn settings_view_lists_every_tab() {
    assert_eq!(Tab::ALL.len(), 6);
    let names: Vec<_> = Tab::ALL.iter().map(|t| t.name()).collect();
    if !zh::enabled() {
        assert_eq!(
            names,
            [
                "Graphics",
                "Display",
                "Controls",
                "DualSense",
                "Key bindings",
                "Advanced"
            ]
        );
    }
}

#[test]
fn dualsense_tab_tracks_hotplug_and_navigation() {
    let mut s = State {
        path: std::path::PathBuf::from("target").join("controller-tab-test.ini"),
        file: super::super::file::File::parse(""),
        writable: false,
        opts: Vec::new(),
        menu: Menu::default(),
        manager: None,
        live: false,
        applied: None,
    };
    let now = Instant::now();
    let poll = |s: &mut State, held, present| {
        input::poll_at_with_presence(s, held, held != 0, &[], now, present)
    };
    poll(&mut s, TOGGLE, false);
    assert!(
        !s.menu
            .shown
            .as_ref()
            .unwrap()
            .tabs
            .iter()
            .any(|name| name == "DualSense")
    );
    for _ in 0..3 {
        poll(&mut s, 0, false);
        poll(&mut s, NEXT_PAGE, false);
    }
    assert_eq!(Tab::ALL[s.menu.page], Tab::KeyBindings);
    poll(&mut s, 0, true);
    assert!(
        s.menu
            .shown
            .as_ref()
            .unwrap()
            .tabs
            .iter()
            .any(|name| name == "DualSense")
    );
    assert_eq!(Tab::ALL[s.menu.page], Tab::KeyBindings);
    poll(&mut s, PREV_PAGE, true);
    assert_eq!(Tab::ALL[s.menu.page], Tab::DualSense);
    poll(&mut s, 0, false);
    assert_eq!(Tab::ALL[s.menu.page], Tab::Controls);
    assert!(
        !s.menu
            .shown
            .as_ref()
            .unwrap()
            .tabs
            .iter()
            .any(|name| name == "DualSense")
    );
}

#[test]
fn hidden_dualsense_tab_wraps_navigation() {
    let mut menu = Menu::default();
    menu.page = 2;
    assert_eq!(input::navigation(&menu, NEXT_PAGE), Some(Action::Tab(4)));
    menu.page = 4;
    assert_eq!(input::navigation(&menu, PREV_PAGE), Some(Action::Tab(2)));
    menu.page = 5;
    assert_eq!(input::navigation(&menu, NEXT_PAGE), Some(Action::Tab(0)));
    menu.page = 0;
    assert_eq!(input::navigation(&menu, PREV_PAGE), Some(Action::Tab(5)));
}

#[test]
fn mouse_tab_clicks_select_visible_page_after_hotplug() {
    let mut s = State {
        path: std::path::PathBuf::from("target").join("controller-mouse-test.ini"),
        file: super::super::file::File::parse(""),
        writable: false,
        opts: Vec::new(),
        menu: Menu::default(),
        manager: None,
        live: false,
        applied: None,
    };
    let now = Instant::now();
    for present in [false, true] {
        input::poll_at_with_presence(&mut s, 0, false, &[], now, present);
        if !s.menu.open {
            input::poll_at_with_presence(&mut s, TOGGLE, true, &[], now, present);
        }
        let visible_index = if present { 4 } else { 3 };
        let view = s.menu.shown.as_ref().unwrap();
        let point = (0..1000)
            .find_map(|x| {
                let point = larp_overlay::Point::new(x as f32, 29.0);
                (view.target(point) == Some(Target::Tab(visible_index))).then_some(point)
            })
            .expect("visible Key bindings tab has a pointer target");
        let pointer = pointer::Pointer {
            pressed: true,
            down: true,
            ..Default::default()
        };
        mouse::handle_at(&mut s, pointer, point, now, None);
        assert_eq!(Tab::ALL[s.menu.page], Tab::KeyBindings);
        view::refresh(&mut s, now, true);
    }
}

#[test]
fn disconnect_flushes_pending_controller_changes_and_reports_errors() {
    let def = definitions()
        .find(|def| def.key == "controller_trigger_strength")
        .unwrap();
    let now = Instant::now();
    for writable in [false, true] {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("target")
            .join(format!(
                "controller-pending-{}-{writable}.ini",
                std::process::id()
            ));
        let mut s = State {
            path: path.clone(),
            file: super::super::file::File::parse(""),
            writable,
            opts: vec![Opt {
                def,
                wanted: None,
                running: None,
                queued: None,
                title: None,
                env: None,
            }],
            menu: Menu::default(),
            manager: None,
            live: false,
            applied: None,
        };
        input::poll_at_with_presence(&mut s, TOGGLE, true, &[], now, true);
        act(&mut s, Action::Tab(3), now);
        s.menu.pending = Some(Pending {
            item: Item::Option(def.key),
            index: 0,
            due: now + Duration::from_secs(60),
        });
        input::poll_at_with_presence(&mut s, 0, false, &[], now, false);
        assert!(s.menu.pending.is_none());
        assert_eq!(Tab::ALL[s.menu.page], Tab::Controls);
        assert_eq!(s.menu.status.as_ref().unwrap().problem, !writable);
        if writable {
            assert!(
                std::fs::read_to_string(&path)
                    .unwrap()
                    .contains("controller_trigger_strength")
            );
            std::fs::remove_file(path).unwrap();
        }
    }
}
