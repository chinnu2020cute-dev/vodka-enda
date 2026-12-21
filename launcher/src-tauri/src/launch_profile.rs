use std::{
    ffi::OsStr,
    fs,
    io::ErrorKind,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail, ensure};

use crate::{config, config::Config, settings};

// v2: `--profile` keeps F10 changes in that profile without selecting it.
pub(crate) const CAPABILITY_ARG: &str = "--profile-capability";
pub(crate) const CAPABILITY_MARKER: &str = "VODKA-PROFILE-CAPABILITY:2;";
pub(crate) const CAPABILITY_REPLY: &str = "vodka-profile-v2";
pub(crate) const CORE_MARKER: &[u8] = b"VODKA-PROFILE-TEMP-SETTINGS:1;";

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Request {
    pub name: String,
    pub temporary: bool,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Args {
    pub play: bool,
    pub profile: Option<Request>,
}

impl Args {
    pub fn parse<S: AsRef<OsStr>>(args: impl IntoIterator<Item = S>) -> Result<Self> {
        let mut parsed = Self::default();
        let mut args = args.into_iter();
        while let Some(arg) = args.next() {
            let arg = arg.as_ref();
            if arg == OsStr::new(crate::quick_play::ARG) {
                parsed.play = true;
                continue;
            }
            let Some(text) = arg.to_str() else {
                continue;
            };
            let (temporary, name) = if text == "--profile" || text == "--profile-temp" {
                let name = args.next().context("A profile name is required.")?;
                let name = name.as_ref().to_str().context("The profile name is not valid Unicode.")?.to_owned();
                (text == "--profile-temp", name)
            } else if let Some(name) = text.strip_prefix("--profile-temp=") {
                (true, name.to_owned())
            } else if let Some(name) = text.strip_prefix("--profile=") {
                (false, name.to_owned())
            } else if text.starts_with("--profile") {
                bail!("Unrecognized profile option: {text}");
            } else {
                continue;
            };
            ensure!(!name.trim().is_empty() && !name.starts_with("--"), "A profile name is required.");
            ensure!(parsed.profile.is_none(), "Specify only one profile option.");
            parsed.profile = Some(Request { name: name.trim().to_owned(), temporary });
        }
        if let Some(request) = &parsed.profile {
            ensure!(
                parsed.play,
                "{} requires --play.",
                if request.temporary { "--profile-temp" } else { "--profile" }
            );
        }
        Ok(parsed)
    }
}

fn resolve<'a>(config: &'a Config, requested: &str) -> Option<&'a str> {
    let names = || {
        std::iter::once("Default")
            .chain(std::iter::once(config.active_profile.as_str()))
            .chain(config.profiles.keys().map(String::as_str))
    };
    names()
        .find(|name| *name == requested)
        .or_else(|| names().find(|name| name.to_lowercase() == requested.to_lowercase()))
}

/// The private settings file of one profile launch. With `keep`, the game's
/// changes to it are merged into the saved profile after the game exits.
pub(crate) struct Session {
    dir: tempfile::TempDir,
    keep: Option<Keep>,
}

struct Keep {
    base: PathBuf,
    name: String,
    before: settings::Values,
}

impl Session {
    #[cfg(test)]
    pub(crate) fn discarding(dir: tempfile::TempDir) -> Self {
        Self { dir, keep: None }
    }

    fn path(&self) -> PathBuf {
        self.dir.path().join("settings.ini")
    }

    /// Takes the baseline after the launcher's own pre-launch writes, so only
    /// what changes while the game runs is kept.
    pub(crate) fn mark_launch_settings(&mut self) -> Result<()> {
        if let Some(keep) = &mut self.keep {
            keep.before = settings::load_file(&self.dir.path().join("settings.ini"))?;
        }
        Ok(())
    }

    /// Writes only what changed during the run, so profile edits made
    /// elsewhere meanwhile survive. Returns the number of changed settings.
    pub(crate) fn keep_changes(&self) -> Result<usize> {
        let Some(keep) = &self.keep else {
            return Ok(0);
        };
        let after = settings::load_file(&self.path())?;
        let mut changed: Vec<_> = after
            .iter()
            .filter(|(key, value)| keep.before.get(*key) != Some(*value))
            .map(|(key, value)| (key.clone(), Some(value.clone())))
            .collect();
        changed.extend(
            keep.before
                .keys()
                .filter(|key| !after.contains_key(*key))
                .map(|key| (key.clone(), None)),
        );
        if changed.is_empty() {
            return Ok(0);
        }
        let mut config = Config::read_saved(&keep.base)?.context("The launcher settings are missing.")?;
        config.migrate_saved()?;
        ensure!(
            config.active_profile != keep.name,
            "\"{}\" was selected in the launcher while the game ran.",
            keep.name
        );
        let profile = config
            .profiles
            .get_mut(&keep.name)
            .with_context(|| format!("Settings profile \"{}\" no longer exists.", keep.name))?;
        for (key, value) in &changed {
            match value {
                Some(value) => profile.settings.insert(key.clone(), value.clone()),
                None => profile.settings.remove(key),
            };
        }
        config.save(&keep.base)?;
        Ok(changed.len())
    }
}

/// Prepares a `--play` launch with a named profile. `temporary` discards the
/// run's settings changes; otherwise they are kept in that profile. Neither
/// changes which profile the launcher has selected.
pub(crate) fn prepare(
    base: &Path,
    mut config: Config,
    request: &Request,
) -> Result<(Config, Option<Session>)> {
    #[cfg(not(windows))]
    {
        let _ = (base, &mut config, request);
        bail!("Profile launches are currently supported only on Windows.");
    }

    #[cfg(windows)]
    {
        config.migrate_saved()?;
        let name = resolve(&config, &request.name)
            .with_context(|| format!("Settings profile \"{}\" was not found.", request.name))?
            .to_owned();
        if !request.temporary {
            if name == config.active_profile {
                // Already selected: a normal launch saves to it.
                config.validate()?;
                return Ok((config, None));
            }
            ensure!(
                name != "Default",
                "The Default profile always uses VODKA defaults and cannot keep changes. Use --profile-temp Default."
            );
        }
        let path = settings::path(&config::data_dir(&config.paths.data_dir)?);
        let original = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(error) if error.kind() == ErrorKind::NotFound => String::new(),
            Err(error) => return Err(error).with_context(|| format!("Reading {}", path.display())),
        };
        let text = if name == config.active_profile {
            original
        } else {
            let profile = if name == "Default" {
                config::SettingsProfile::default()
            } else {
                config.profiles.get(&name).context("Settings profile not found.")?.clone()
            };
            config.launch = profile.launch.with_local_from(&config.launch);
            config.migrate_launch();
            settings::apply_profile(&original, &profile.settings)?
        };
        config.validate()?;
        let keep = (!request.temporary).then(|| Keep {
            base: base.to_owned(),
            name,
            before: settings::parse(&text),
        });
        let session = Session {
            dir: tempfile::Builder::new().prefix("vodka-profile-").tempdir()?,
            keep,
        };
        let path = session.path();
        fs::write(&path, text).with_context(|| format!("Writing {}", path.display()))?;
        config.session_settings = Some(path);
        Ok((config, Some(session)))
    }
}

pub(crate) fn require_core(path: &Path) -> Result<()> {
    use std::io::Read;
    let mut file = fs::File::open(path).with_context(|| format!("Opening VODKA core {}", path.display()))?;
    let mut buffer = vec![0; 65536 + CORE_MARKER.len()];
    let mut prefix = 0;
    loop {
        let count = file.read(&mut buffer[prefix..])?;
        if count == 0 {
            break;
        }
        let end = prefix + count;
        if buffer[..end].windows(CORE_MARKER.len()).any(|part| part == CORE_MARKER) {
            return Ok(());
        }
        prefix = end.min(CORE_MARKER.len() - 1);
        buffer.copy_within(end - prefix..end, 0);
    }
    bail!("The selected VODKA core does not support profile launches. Update the launcher and core together.")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_arguments_are_checked_before_play() {
        assert_eq!(
            Args::parse(["--profile-temp", "Steamdeck", "--play"]).unwrap(),
            Args {
                play: true,
                profile: Some(Request { name: "Steamdeck".into(), temporary: true })
            }
        );
        assert_eq!(
            Args::parse(["--play", "--profile=Galaxy"]).unwrap().profile.unwrap(),
            Request { name: "Galaxy".into(), temporary: false }
        );
        for args in [
            vec!["--profile-temp", "--play"],
            vec!["--profile-temp", "Steamdeck"],
            vec!["--profile", "Galaxy"],
            vec!["--play", "--profile-temp", "Steamdeck", "--profile", "Galaxy"],
            vec!["--profile="],
            vec!["--play", "--profile-tem", "Steamdeck"],
        ] {
            assert!(Args::parse(args).is_err());
        }
    }

    #[test]
    fn core_capability_must_be_present_even_across_read_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("vodka.exe");
        fs::write(&path, b"old core").unwrap();
        assert!(require_core(&path).is_err());
        let mut bytes = vec![b'x'; 65530];
        bytes.extend_from_slice(CORE_MARKER);
        fs::write(&path, bytes).unwrap();
        require_core(&path).unwrap();
    }

    fn request(name: &str, temporary: bool) -> Request {
        Request { name: name.into(), temporary }
    }

    #[cfg(windows)]
    fn fixture() -> (tempfile::TempDir, Config, PathBuf, Vec<u8>) {
        let root = tempfile::tempdir().unwrap();
        let data = root.path().join("data");
        fs::create_dir_all(&data).unwrap();
        let mut config = Config::default();
        config.paths.data_dir = data.clone();
        config.active_profile = "Desktop".into();
        let mut profile = config::SettingsProfile::default();
        profile.launch.vsync = true;
        profile.settings.insert("upscaler".into(), "fsr".into());
        config.profiles.insert("Steamdeck".into(), profile);
        config.save(root.path()).unwrap();
        let original_settings = b"[picture]\nupscaler = dlss\ncustom = keep\n".to_vec();
        settings::atomic_write(&settings::path(&data), &original_settings).unwrap();
        (root, config, settings::path(&data), original_settings)
    }

    #[cfg(windows)]
    #[test]
    fn temporary_profile_never_changes_saved_selection_or_settings() {
        let (root, config, ini, original_settings) = fixture();
        let saved = root.path().join("launcher-config.json");
        let original_config = fs::read(&saved).unwrap();

        let (session, profile) = prepare(root.path(), config.clone(), &request("steamdeck", true)).unwrap();
        let profile = profile.unwrap();
        assert!(session.launch.vsync);
        assert_eq!(session.active_profile, "Desktop");
        let path = session.session_settings.as_ref().unwrap();
        assert_eq!(settings::load_file(path).unwrap()["upscaler"], "fsr");
        settings::save_file(path, &settings::Values::from([("upscaler".into(), "xess".into())])).unwrap();
        assert_eq!(profile.keep_changes().unwrap(), 0);
        assert_eq!(fs::read(&saved).unwrap(), original_config);
        assert_eq!(fs::read(&ini).unwrap(), original_settings);
        assert!(prepare(root.path(), config, &request("missing", true)).is_err());
        drop(profile);
        assert!(!path.exists());
    }

    #[cfg(windows)]
    #[test]
    fn profile_keeps_run_changes_without_selecting_it() {
        let (root, config, ini, original_settings) = fixture();
        let (session, profile) = prepare(root.path(), config.clone(), &request("steamdeck", false)).unwrap();
        let mut profile = profile.unwrap();
        assert_eq!(session.active_profile, "Desktop");
        let path = session.session_settings.as_ref().unwrap();
        // The launcher's own pre-launch write (e.g. the graphics tier) is not a run change.
        settings::save_file(path, &settings::Values::from([("upscaler".into(), "xess".into())])).unwrap();
        profile.mark_launch_settings().unwrap();
        settings::save_file(path, &settings::Values::from([("frame_rate".into(), "30".into())])).unwrap();
        // An edit saved elsewhere during the run must survive the merge.
        let mut edited = Config::read_saved(root.path()).unwrap().unwrap();
        edited.profiles.get_mut("Steamdeck").unwrap().settings.insert("other".into(), "kept".into());
        edited.save(root.path()).unwrap();

        assert_eq!(profile.keep_changes().unwrap(), 1);
        let saved = Config::read_saved(root.path()).unwrap().unwrap();
        assert_eq!(saved.active_profile, "Desktop");
        let steamdeck = &saved.profiles["Steamdeck"].settings;
        assert_eq!(steamdeck["frame_rate"], "30");
        assert_eq!(steamdeck["upscaler"], "fsr");
        assert_eq!(steamdeck["other"], "kept");
        assert_eq!(fs::read(&ini).unwrap(), original_settings);

        // The selected profile is a normal launch; Default cannot keep changes.
        let (desktop, session) = prepare(root.path(), config.clone(), &request("desktop", false)).unwrap();
        assert!(session.is_none() && desktop.session_settings.is_none());
        assert!(prepare(root.path(), config.clone(), &request("Default", false)).is_err());
        assert!(prepare(root.path(), config, &request("missing", false)).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn temporary_profile_migrates_legacy_options_without_saving_them() {
        let root = tempfile::tempdir().unwrap();
        let data = root.path().join("data");
        fs::create_dir_all(&data).unwrap();
        let mut config = Config::default();
        config.paths.data_dir = data;
        config.active_profile = "Desktop".into();
        config.launch.subrender_workers = 4;
        let mut profile = config::SettingsProfile::default();
        profile.launch.subrender_workers = 3;
        config.profiles.insert("Steamdeck".into(), profile);
        let saved = root.path().join("launcher-config.json");
        fs::write(&saved, serde_json::to_vec_pretty(&config).unwrap()).unwrap();
        let before = fs::read(&saved).unwrap();

        for name in ["Desktop", "Steamdeck"] {
            let saved_config = Config::read_saved(root.path()).unwrap().unwrap();
            let (session, _dir) = prepare(root.path(), saved_config, &request(name, true)).unwrap();
            assert_eq!(session.launch.subrender_workers, 5);
        }
        assert_eq!(fs::read(&saved).unwrap(), before);
    }
}
