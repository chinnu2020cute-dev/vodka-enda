use std::{ffi::OsStr, fs, io::ErrorKind, path::Path};

use anyhow::{Context, Result, bail, ensure};

use crate::{config, config::Config, profiles, settings};

pub(crate) const CAPABILITY_ARG: &str = "--profile-temp-capability";
pub(crate) const CAPABILITY_MARKER: &str = "VODKA-PROFILE-TEMP-CAPABILITY:1;";
pub(crate) const CAPABILITY_REPLY: &str = "vodka-profile-temp-v1";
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
        ensure!(
            parsed.play || !parsed.profile.as_ref().is_some_and(|request| request.temporary),
            "--profile-temp requires --play."
        );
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

pub(crate) fn select(base: &Path, config: Config, name: &str) -> Result<()> {
    let name = resolve(&config, name)
        .with_context(|| format!("Settings profile \"{name}\" was not found."))?
        .to_owned();
    if name != config.active_profile {
        profiles::edit(base, config, profiles::Action::Select(name))?;
    }
    Ok(())
}

pub(crate) fn temporary(mut config: Config, name: &str) -> Result<(Config, tempfile::TempDir)> {
    #[cfg(not(windows))]
    bail!("Temporary profiles are currently supported only on Windows.");

    #[cfg(windows)]
    {
        config.migrate_saved()?;
        let name = resolve(&config, name)
            .with_context(|| format!("Settings profile \"{name}\" was not found."))?
            .to_owned();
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
        let dir = tempfile::Builder::new().prefix("vodka-profile-").tempdir()?;
        let path = dir.path().join("settings.ini");
        fs::write(&path, text).with_context(|| format!("Writing {}", path.display()))?;
        config.session_settings = Some(path);
        Ok((config, dir))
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
    bail!("The selected VODKA core does not support temporary profiles. Update the launcher and core together.")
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
            Args::parse(["--profile=Galaxy"]).unwrap().profile.unwrap().name,
            "Galaxy"
        );
        for args in [
            vec!["--profile-temp", "--play"],
            vec!["--profile-temp", "Steamdeck"],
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

    #[cfg(windows)]
    #[test]
    fn temporary_profile_never_changes_saved_selection_or_settings() {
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
        let saved = root.path().join("launcher-config.json");
        let original_config = fs::read(&saved).unwrap();
        let original_settings = b"[picture]\nupscaler = dlss\ncustom = keep\n";
        settings::atomic_write(&settings::path(&data), original_settings).unwrap();

        let (session, dir) = temporary(config.clone(), "steamdeck").unwrap();
        assert!(session.launch.vsync);
        assert_eq!(session.active_profile, "Desktop");
        let path = session.session_settings.as_ref().unwrap();
        assert_eq!(settings::load_file(path).unwrap()["upscaler"], "fsr");
        settings::save_file(path, &settings::Values::from([("upscaler".into(), "xess".into())])).unwrap();
        assert_eq!(fs::read(&saved).unwrap(), original_config);
        assert_eq!(fs::read(settings::path(&data)).unwrap(), original_settings);
        assert!(temporary(config, "missing").is_err());
        drop(dir);
        assert!(!path.exists());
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

        let saved_config = Config::read_saved(root.path()).unwrap().unwrap();
        let (session, _dir) = temporary(saved_config, "Desktop").unwrap();
        assert_eq!(session.launch.subrender_workers, 5);
        let saved_config = Config::read_saved(root.path()).unwrap().unwrap();
        let (session, _dir) = temporary(saved_config, "Steamdeck").unwrap();
        assert_eq!(session.launch.subrender_workers, 5);
        assert_eq!(fs::read(&saved).unwrap(), before);
    }

    #[cfg(windows)]
    #[test]
    fn persistent_profile_selects_existing_profile_and_rejects_missing_names() {
        let root = tempfile::tempdir().unwrap();
        let data = root.path().join("data");
        fs::create_dir_all(&data).unwrap();
        let mut config = Config::default();
        config.paths.data_dir = data;
        config.profiles.insert("Galaxy".into(), config::SettingsProfile::default());
        config.active_profile = "Desktop".into();
        config.save(root.path()).unwrap();
        let saved = root.path().join("launcher-config.json");
        let before = fs::read(&saved).unwrap();
        assert!(select(root.path(), config.clone(), "missing").is_err());
        assert_eq!(fs::read(&saved).unwrap(), before);
        select(root.path(), config, "galaxy").unwrap();
        assert_eq!(Config::read_saved(root.path()).unwrap().unwrap().active_profile, "Galaxy");
    }
}
