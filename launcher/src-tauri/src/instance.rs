//! The plugin forwards through a Windows message or Linux D-Bus. A file lock
//! also enforces ownership when the session bus is absent. No settings migrate
//! until both the owner and the forwarding endpoint are established.
use std::{
    fs::{self, File, TryLockError},
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime},
};

use anyhow::{Context, Result, bail, ensure};
use tauri::{AppHandle, Manager, async_runtime};

use crate::{process, quick_play, settings};

const RESTART: &str = "--after-update=";
const RESERVED: &str = "VODKA is restarting after an update. Try again in a moment.";
const TIMEOUT: Duration = Duration::from_secs(30);

// Linux flock survives a concurrent fork until the child reaches exec, even
// for CLOEXEC files. Release an acquired lock explicitly on normal completion
// so a new operation never mistakes an unrelated fork for a running owner.
// A process crash still relies on the kernel closing the last descriptor.
#[derive(Debug)]
pub(crate) struct Held {
    file: File,
    unlock_on_drop: bool,
}

impl Held {
    fn new(file: File) -> Self {
        Self {
            file,
            unlock_on_drop: true,
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        if self.unlock_on_drop {
            let _ = self.file.unlock();
        }
    }
}

struct Owner {
    _lock: Held,
    _profile: Option<Held>,
    dir: PathBuf,
    #[cfg(windows)]
    _plugin_mutex: Option<std::os::windows::io::OwnedHandle>,
}

mod forward;
mod lease;
mod startup;
pub use lease::{InstallBusy, Installation, lock_install, lock_install_pair};

pub fn lock_runner(app: &AppHandle, root: &Path, launcher: &Path) -> Result<Installation> {
    lock_install_pair(root, launcher)?.for_runner(&app.state::<Owner>().dir)
}

// A background driver check is optional. It must never queue behind a game
// or an update, or run the executable while another user is replacing it.
#[cfg(any(windows, test))]
pub fn probe<T>(root: &Path, check: impl FnOnce() -> T) -> Result<T> {
    let _guard = lock_install(root)?;
    Ok(check())
}

pub fn lock_setup(id: &str, root: &Path, config: &crate::Config) -> Result<Option<Installation>> {
    if !matches!(id, "nvprofile" | "gpupref" | "shaders" | "dxr") {
        return Ok(None);
    }
    // An update can temporarily remove the executable. In that case the
    // ordinary runtime lookup falls back to the settings folder.
    let exe = &config.paths.larp_exe;
    let selected = exe
        .parent()
        .filter(|p| p.is_absolute() && p.join(lease::LOCK).is_file())
        .unwrap_or(root);
    let shaders = &config.paths.shader_replace;
    // An explicit override may point at another installation's bundled pack.
    let target = shaders.parent().filter(|p| {
        id == "shaders"
            && p.is_absolute()
            && p.is_dir()
            && shaders
                .file_name()
                .is_some_and(|s| s.eq_ignore_ascii_case("shader-replace"))
    });
    lease::lock_roots(selected, target.unwrap_or(root)).map(Some)
}

fn lock_file(path: &Path) -> Result<File> {
    Ok(File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?)
}

fn wait_for(lock: &File) -> Result<()> {
    let start = Instant::now();
    loop {
        match lock.try_lock() {
            Ok(()) => return Ok(()),
            Err(TryLockError::WouldBlock) if start.elapsed() < TIMEOUT => {
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(TryLockError::WouldBlock) => {
                bail!("VODKA did not finish starting or restarting. Try again.")
            }
            Err(TryLockError::Error(error)) => return Err(error.into()),
        }
    }
}

fn reservation(dir: &Path) -> Result<Option<String>> {
    let path = dir.join("restart");
    match fs::metadata(&path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
        // Older rollback targets do not know about reservations. Also recover
        // automatically if a replacement crashes before entering setup.
        Ok(meta) if meta.modified()?.elapsed().is_ok_and(|age| age < TIMEOUT) => {
            Ok(Some(fs::read_to_string(path)?))
        }
        Ok(_) => Ok(None),
    }
}

fn register(
    dir: &Path,
    restart: Option<&str>,
    plugin: impl FnOnce(bool) -> Result<()>,
) -> Result<Owner> {
    fs::create_dir_all(dir)?;
    // Serialize registration, including simultaneous first launches. The
    // updater uses the same gate to publish its reservation before spawn.
    if restart.is_none() && reservation(dir)?.is_some() {
        bail!(RESERVED);
    }
    let gate = lock_file(&dir.join("registration.lock"))?;
    wait_for(&gate)?;
    let pending = reservation(dir)?;
    // A clock correction can move the marker into the future. An expired
    // reservation has no priority, but its matching child can still take an
    // otherwise vacant lock. Never forward a stale restart to another owner.
    let delayed = restart.is_some() && pending.is_none();
    if delayed {
        ensure!(
            fs::read_to_string(dir.join("restart")).ok().as_deref() == restart,
            "{RESERVED}"
        );
    } else {
        ensure!(pending.as_deref() == restart, "{RESERVED}");
    }
    let lock = lock_file(&dir.join("owner.lock"))?;
    let owner = if delayed {
        lock.try_lock().context(RESERVED)?;
        true
    } else if restart.is_some() {
        // The old process still owns the plugin until Tauri's exit cleanup.
        // Registering before that would forward the restart back to itself.
        wait_for(&lock)?;
        true
    } else {
        match lock.try_lock() {
            Ok(()) => true,
            Err(TryLockError::WouldBlock) => false,
            Err(TryLockError::Error(error)) => return Err(error.into()),
        }
    };
    // An orphaned child can still own this user's session after the launcher
    // has crashed. Check only on election so a live owner can still receive IPC.
    if owner {
        let start = Instant::now();
        startup::wait_for_session(
            || lease::user_session(dir).map(drop),
            || start.elapsed(),
            std::thread::sleep,
        )?;
    }
    // A secondary exits inside the plugin after forwarding. If transport is
    // unavailable it can return instead, but may never become a second owner.
    plugin(owner)?;
    ensure!(
        owner,
        "VODKA is already running. Open its existing window to continue."
    );
    if restart.is_some() {
        fs::remove_file(dir.join("restart"))?;
    }
    Ok(Owner {
        _lock: Held::new(lock),
        _profile: None,
        dir: dir.to_owned(),
        #[cfg(windows)]
        _plugin_mutex: None,
    })
}

#[cfg(windows)]
fn reserve_plugin_mutex(identifier: &str) -> Result<std::os::windows::io::OwnedHandle> {
    use std::os::windows::io::{FromRawHandle, OwnedHandle};
    use windows::{
        Win32::{
            Foundation::{ERROR_ALREADY_EXISTS, GetLastError},
            System::Threading::CreateMutexW,
        },
        core::HSTRING,
    };

    // Match the single-instance plugin's Windows mutex without forwarding
    // arguments to an older launcher that cannot understand profile options.
    let name = HSTRING::from(format!("{identifier}-sim"));
    let handle = unsafe { CreateMutexW(None, false, &name) }?;
    let status = unsafe { GetLastError() };
    let handle = unsafe { OwnedHandle::from_raw_handle(handle.0) };
    ensure!(
        status != ERROR_ALREADY_EXISTS,
        "VODKA is already running. Close it before launching with a profile option."
    );
    Ok(handle)
}

const PROFILE_OWNER: &str = "profile-owner.lock";
const PROFILE_BUSY: &str =
    "VODKA is running a game from a profile shortcut. Close that game, then try again.";

enum Route {
    /// Register the single-instance plugin, which forwards to any owner.
    Forward,
    /// Own a profile session without the plugin, holding this lock until exit.
    Profile(Held),
}

// A profile owner has no forwarding endpoint, so the plugin in a second
// launcher would exit silently. The owner's lock is released by the OS when
// it exits or crashes, and older owners never take it, so it is never stale.
fn route(dir: &Path, primary: bool, has_profile: bool) -> Result<Route> {
    ensure!(
        primary || !has_profile,
        "VODKA is already running. Close it before launching with a profile option."
    );
    let lock = lock_file(&dir.join(PROFILE_OWNER))?;
    if has_profile {
        wait_for(&lock)?;
        return Ok(Route::Profile(Held::new(lock)));
    }
    if !primary {
        match lock.try_lock() {
            Ok(()) => drop(Held::new(lock)),
            Err(TryLockError::WouldBlock) => bail!(PROFILE_BUSY),
            Err(TryLockError::Error(error)) => return Err(error.into()),
        }
    }
    Ok(Route::Forward)
}

pub fn enter(app: &AppHandle) -> Result<()> {
    // One per-user owner even if two portable launchers point at the same
    // data. Only coordination files live here, never portable settings.
    let dir = app.path().app_local_data_dir()?.join("instance");
    let arg = std::env::args_os().nth(1);
    let args = crate::launch_profile::Args::parse(std::env::args_os().skip(1))?;
    let restart = arg
        .as_deref()
        .and_then(|s| s.to_str())
        .and_then(|s| s.strip_prefix(RESTART));
    let identity = forward::Identity::current(&crate::shortcut::launcher_path(app)?)?;
    #[cfg(windows)]
    let mut plugin_mutex = None;
    let mut profile_lock = None;
    let owner = register(&dir, restart, |primary| {
        // Never register the forwarding plugin for a profile request: an
        // older owner may use the plugin without holding our owner lock.
        if let Route::Profile(lock) = route(&dir, primary, args.profile.is_some())? {
            #[cfg(windows)]
            {
                plugin_mutex = Some(reserve_plugin_mutex(&app.config().identifier)?);
            }
            profile_lock = Some(lock);
            return Ok(());
        }
        // Keep the sender's payload live until the plugin finishes forwarding.
        let _payload = if !primary && args.play {
            Some(identity.publish(&dir)?)
        } else {
            None
        };
        let ipc = dir.clone();
        app.plugin(tauri_plugin_single_instance::init(
            move |app, args, _cwd| {
                let app = app.clone();
                let args = match crate::launch_profile::Args::parse(args.iter().skip(1)) {
                    Ok(args) => args,
                    Err(error) => {
                        quick_play::forward_error(&app, format!("Invalid profile arguments: {error:#}"));
                        return;
                    }

                };
                // Capture the request synchronously, before the sender exits.
                let same = !args.play || identity.accepts(&ipc);
                async_runtime::spawn_blocking(move || quick_play::forward(&app, args.play, same, args.profile));
            },
        ))?;
        Ok(())
    }).map_err(|error| {
        if error.is::<InstallBusy>() {
            // Registration precedes the web interface. Read only, without migrations.
            let base = &app.state::<crate::Launcher>().base;
            let language = crate::Config::read_saved(base).ok().flatten().map(|c| c.language);
            let language = language.filter(|s| s != "auto").or_else(crate::config::system_language);
            anyhow::anyhow!("{}", startup::busy_message(language.as_deref().unwrap_or("en")))
        } else {
            error
        }
    })?;
    let mut owner = owner;
    owner._profile = profile_lock;
    #[cfg(windows)]
    {
        owner._plugin_mutex = plugin_mutex;
    }
    app.manage(owner);
    Ok(())
}

fn reserve(dir: &Path, spawn: impl FnOnce(&str) -> Result<()>) -> Result<()> {
    let gate = lock_file(&dir.join("registration.lock"))?;
    wait_for(&gate)?;
    let ticket = format!(
        "{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)?
            .as_nanos()
    );
    let path = dir.join("restart");
    settings::atomic_write(&path, ticket.as_bytes())?;
    if let Err(error) = spawn(&ticket) {
        fs::remove_file(path).context("Releasing the failed launcher restart")?;
        return Err(error);
    }
    Ok(())
}

pub fn restart(app: &AppHandle, exe: &Path) -> Result<()> {
    reserve(&app.state::<Owner>().dir, |ticket| {
        process::command(exe)
            .arg(format!("{RESTART}{ticket}"))
            .spawn()
            .with_context(|| format!("Relaunching {}", exe.display()))?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    #[test]
    fn profile_requests_are_rejected_before_forwarding_to_an_existing_owner() {
        let dir = tempfile::tempdir().unwrap();
        let _owner = register(dir.path(), None, |primary| {
            assert!(matches!(route(dir.path(), primary, true)?, Route::Profile(_)));
            Ok(())
        }).unwrap();
        let mut forwarded = false;
        let result = register(dir.path(), None, |primary| {
            route(dir.path(), primary, true)?;
            forwarded = true;
            Ok(())
        });
        assert!(result.err().unwrap().to_string().contains("already running"));
        assert!(!forwarded);
    }

    #[test]
    fn ordinary_requests_fail_visibly_only_while_a_profile_owner_runs() {
        let dir = tempfile::tempdir().unwrap();
        let enter = |has_profile: bool, forwarded: &mut bool, held: &mut Option<Held>| {
            register(dir.path(), None, |primary| {
                if let Route::Profile(lock) = route(dir.path(), primary, has_profile)? {
                    *held = Some(lock);
                    return Ok(());
                }
                *forwarded = true;
                Ok(())
            })
        };
        let (mut forwarded, mut held) = (false, None);
        let owner = enter(true, &mut forwarded, &mut held).unwrap();
        let error = enter(false, &mut forwarded, &mut None).err().unwrap().to_string();
        assert!(error.contains("profile shortcut"), "{error}");
        assert!(!forwarded);
        // An owner without the profile lock (an older launcher, or after the
        // profile game ended) gets ordinary forwarding, not a false error.
        drop(held.take());
        let error = enter(false, &mut forwarded, &mut None).err().unwrap().to_string();
        assert!(forwarded && error.contains("Open its existing window"), "{error}");
        drop(owner);
        forwarded = false;
        let owner = enter(false, &mut forwarded, &mut None).unwrap();
        assert!(forwarded);
        drop(owner);
    }

    #[cfg(windows)]
    #[test]
    fn profile_request_reserves_the_legacy_plugin_mutex_until_exit() {
        let id = format!(
            "vodka-profile-test-{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_nanos()
        );
        let legacy = reserve_plugin_mutex(&id).unwrap();
        assert!(reserve_plugin_mutex(&id).unwrap_err().to_string().contains("already running"));
        let dir = tempfile::tempdir().unwrap();
        let result = register(dir.path(), None, |primary| {
            if let Route::Profile(_lock) = route(dir.path(), primary, true)? {
                let _guard = reserve_plugin_mutex(&id)?;
            }
            Ok(())
        });
        assert!(result.err().unwrap().to_string().contains("already running"));
        drop(legacy);
        let profile = reserve_plugin_mutex(&id).unwrap();
        assert!(reserve_plugin_mutex(&id).is_err());
        drop(profile);
        assert!(reserve_plugin_mutex(&id).is_ok());
    }

    #[test]
    fn automatic_probe_skips_busy_install_and_holds_lock_for_the_whole_command() {
        let install = tempfile::tempdir().unwrap();
        let root = install.path();
        let updating = lock_install(root).unwrap();
        assert!(
            probe(root, || panic!("ran probe during replacement"))
                .unwrap_err()
                .is::<InstallBusy>()
        );
        drop(updating);
        assert_eq!(
            probe(root, || {
                assert!(lock_install(root).is_err());
                2
            })
            .unwrap(),
            2
        );
        assert!(lock_install(root).is_ok());
    }

    #[cfg(windows)]
    #[test]
    fn explicit_fixes_refuse_replacement_even_with_a_missing_runner_or_external_pack() {
        let install = tempfile::tempdir().unwrap();
        let other = tempfile::tempdir().unwrap();
        let root = install.path();
        let mut config = crate::Config::default();
        // The updater has already moved the old executable aside. A missing
        // fixture also makes it impossible for this test to invoke elevation.
        config.paths.larp_exe = root.join("vodka.exe");
        let pack = other.path().join("shader-replace");
        fs::create_dir(&pack).unwrap();
        let marker = pack.join(".shader-pack-version");
        fs::write(&marker, b"keep").unwrap();
        config.paths.shader_replace = pack;
        let updating = lock_install(root).unwrap();
        for id in ["nvprofile", "gpupref", "shaders"] {
            let error = crate::pcsetup::apply(id, &config, other.path()).unwrap_err();
            assert!(error.to_string().contains("already in use"), "{error:#}");
        }
        assert_eq!(fs::read(&marker).unwrap(), b"keep");
        drop(updating);
        let other_update = lock_install(other.path()).unwrap();
        let error = crate::pcsetup::apply("shaders", &config, root).unwrap_err();
        assert!(error.to_string().contains("already in use"), "{error:#}");
        assert_eq!(fs::read(&marker).unwrap(), b"keep");
        drop(other_update);
        crate::pcsetup::apply("shaders", &config, root).unwrap();
        assert!(!marker.exists());
    }

    #[test]
    fn orphaned_session_prevents_election_but_a_live_launcher_can_still_be_contacted() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let primary = register(root, None, |owner| {
            assert!(owner);
            Ok(())
        })
        .unwrap();
        let game = lease::user_session(root).unwrap();
        let mut forwarded = false;
        assert!(
            register(root, None, |owner| {
                assert!(!owner);
                forwarded = true;
                Ok(())
            })
            .is_err()
        );
        assert!(forwarded);
        drop(primary);
        let result = register(root, None, |_| panic!("re-elected before child exit"));
        assert!(result.err().unwrap().to_string().contains("already in use"));
        drop(game);
        assert!(
            register(root, None, |owner| {
                assert!(owner);
                Ok(())
            })
            .is_ok()
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn unrelated_fork_cannot_extend_owner_or_installation_locks() {
        let dir = tempfile::tempdir().unwrap();
        let owner = register(dir.path(), None, |_| Ok(())).unwrap();
        let installation = lock_install(dir.path()).unwrap();
        // Duplicate the open file descriptions just as a concurrent fork does.
        let _owner_copy = owner._lock.file.try_clone().unwrap();
        let _install_copy = installation.file.try_clone().unwrap();
        drop((owner, installation));
        let _next = register(dir.path(), None, |_| Ok(())).unwrap();
        let _next_install = lock_install(dir.path()).unwrap();
    }

    #[test]
    fn shared_installation_is_exclusive_across_distinct_user_directories() {
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        let _owner_a = register(a.path(), None, |_| Ok(())).unwrap();
        let _owner_b = register(b.path(), None, |_| Ok(())).unwrap();
        let install = tempfile::tempdir().unwrap();
        let exe = install.path().join("launcher.exe");
        let playing = lock_install_pair(install.path(), &exe).unwrap();
        assert!(lock_install(install.path()).is_err());
        assert!(lock_install_pair(b.path(), &exe).is_err());
        assert!(lock_install(b.path()).is_ok());
        drop(playing);
        assert!(lock_install_pair(install.path(), &exe).is_ok());
        assert!(lock_install(&install.path().join("missing")).is_err());
    }

    #[test]
    fn a_second_process_with_its_own_owner_cannot_enter_a_shared_read_only_install() {
        const SHARED: &str = "VODKA_TEST_SHARED_INSTALL";
        let user = tempfile::tempdir().unwrap();
        let _owner = register(user.path(), None, |_| Ok(())).unwrap();
        if let Some(path) = std::env::var_os(SHARED) {
            let error = lock_install(Path::new(&path)).unwrap_err();
            assert!(error.to_string().contains("already in use"));
            return;
        }
        let install = tempfile::tempdir().unwrap();
        let path = install.path().join(".vodka-install.lock");
        fs::write(&path, []).unwrap();
        let initial = path.metadata().unwrap().permissions();
        let mut permissions = initial.clone();
        permissions.set_readonly(true);
        fs::set_permissions(&path, permissions).unwrap();
        let playing = lock_install(install.path()).unwrap();
        let child = process::command(std::env::current_exe().unwrap())
            .args(["--exact", "instance::tests::a_second_process_with_its_own_owner_cannot_enter_a_shared_read_only_install"])
            .env(SHARED, install.path())
            .output().unwrap();
        drop(playing);
        fs::set_permissions(&path, initial).unwrap();
        assert!(child.status.success(), "{child:?}");
        assert!(lock_install(install.path()).is_ok());
    }

    #[test]
    fn future_and_stale_tickets_never_block_an_ordinary_start_or_steal_a_lock() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path();
        let now = SystemTime::now();
        for stamp in [
            now + Duration::from_secs(3600),
            now - Duration::from_secs(3600),
        ] {
            let marker = path.join("restart");
            fs::write(&marker, "matching").unwrap();
            File::options()
                .write(true)
                .open(&marker)
                .unwrap()
                .set_modified(stamp)
                .unwrap();
            assert_eq!(reservation(path).unwrap(), None);
            let ordinary = register(path, None, |_| Ok(())).unwrap();
            assert!(
                register(path, Some("matching"), |_| panic!(
                    "forwarded stale restart"
                ))
                .is_err()
            );
            drop(ordinary);
            assert!(register(path, Some("wrong"), |_| panic!("invalid ticket")).is_err());
            let _replacement = register(path, Some("matching"), |_| Ok(())).unwrap();
            assert!(!marker.exists());
        }
    }

    #[test]
    fn simultaneous_invocations_elect_one_owner_even_without_a_bus() {
        let dir = tempfile::tempdir().unwrap();
        let barrier = Arc::new(Barrier::new(6));
        let owners = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..6)
                .map(|_| {
                    let barrier = barrier.clone();
                    let path = dir.path();
                    scope.spawn(move || {
                        barrier.wait();
                        register(path, None, |_| Ok(()))
                    })
                })
                .collect();
            workers
                .into_iter()
                .filter_map(|worker| worker.join().unwrap().ok())
                .collect::<Vec<_>>()
        });
        assert_eq!(owners.len(), 1);
        drop(owners);
        assert!(register(dir.path(), None, |_| Ok(())).is_ok());
    }

    #[test]
    fn separate_processes_cannot_claim_the_running_owner() {
        // Exercise actual OS process locks without a webview, D-Bus or the
        // live launcher. The no-op plugin simulates failed IPC delivery.
        const CHILD_DIR: &str = "VODKA_TEST_INSTANCE_DIRECTORY";
        if let Some(path) = std::env::var_os(CHILD_DIR) {
            let mut forwarded = false;
            let result = register(Path::new(&path), None, |_| {
                forwarded = true;
                Ok(())
            });
            assert!(forwarded && result.is_err());
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let _owner = register(dir.path(), None, |_| Ok(())).unwrap();
        let mut workers: Vec<_> = (0..3)
            .map(|_| {
                process::command(std::env::current_exe().unwrap())
                    .args([
                        "--exact",
                        "instance::tests::separate_processes_cannot_claim_the_running_owner",
                    ])
                    .env(CHILD_DIR, dir.path())
                    .stdout(std::process::Stdio::null())
                    .spawn()
                    .unwrap()
            })
            .collect();
        for worker in &mut workers {
            assert!(worker.wait().unwrap().success());
        }
    }

    #[test]
    fn restart_has_priority_across_the_exit_gap_and_failed_spawn_releases_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path();
        let old = register(path, None, |_| Ok(())).unwrap();
        assert!(reserve(path, |_| bail!("spawn failed")).is_err());
        assert_eq!(reservation(path).unwrap(), None);
        let mut ticket = String::new();
        reserve(path, |value| {
            ticket = value.to_owned();
            Ok(())
        })
        .unwrap();
        assert!(register(path, None, |_| panic!("forwarded during restart")).is_err());
        drop(old);
        assert!(register(path, None, |_| panic!("stole restart")).is_err());
        assert!(register(path, Some("wrong"), |_| panic!("wrong ticket")).is_err());
        let _new = register(path, Some(&ticket), |_| Ok(())).unwrap();
        assert_eq!(reservation(path).unwrap(), None);
        let mut forwarded = false;
        assert!(
            register(path, None, |_| {
                forwarded = true;
                Ok(())
            })
            .is_err()
        );
        assert!(forwarded);
    }
}
