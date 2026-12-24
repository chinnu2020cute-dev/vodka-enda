use std::{
    cmp::Ordering,
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::{Component, Path, PathBuf},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tauri::{AppHandle, Emitter};
use tempfile::NamedTempFile;
use zip::ZipArchive;

use crate::{config::Config, process};

// vodka-rdna: updates come from this fork's own releases only, never from
// skuza-oss/vodka, whose builds do not run on AMD cards.
pub const REPO: &str = "VGLALALA/vodka-rdna";

/// Where releases are published: this fork's own repository on this git server
/// (Forgejo, whose release JSON has the fields GitHub's has).
const HOST: &str = "git.gtahub.st";
pub const ASSET_NAME: &str = "vodka-rdna-win64.zip";
pub const CHECKSUMS_NAME: &str = "SHA256SUMS.txt";
pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

const MAX_RELEASE_ZIP: u64 = 256 * 1024 * 1024;
const MAX_RELEASE_MEMBER: u64 = 128 * 1024 * 1024;

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdateInfo {
    pub current_version: String,
    pub latest_version: String,
    pub update_available: bool,
    pub release_name: String,
    pub release_url: String,
    pub notes: String,
    pub asset_url: Option<String>,
    pub asset_size: Option<u64>,
    pub checksums_url: Option<String>,
    /// Which release host this came from ("git.gtahub.st").
    pub source: String,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdateProgress {
    pub stage: String,
    pub message: String,
    pub bytes: u64,
    pub total: Option<u64>,
}

#[derive(Deserialize)]
struct Release {
    tag_name: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    body: String,
    #[serde(default)]
    html_url: String,
    #[serde(default)]
    assets: Vec<Asset>,
}

impl Release {
    fn asset(&self, name: &str) -> Option<&Asset> {
        self.assets.iter().find(|a| a.name.eq_ignore_ascii_case(name))
    }
}

#[derive(Clone, Deserialize)]
struct Asset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    size: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct SemVer {
    major: u64,
    minor: u64,
    patch: u64,
    pre: String,
}

impl Ord for SemVer {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.major, self.minor, self.patch)
            .cmp(&(other.major, other.minor, other.patch))
            .then_with(|| match (self.pre.is_empty(), other.pre.is_empty()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => cmp_pre(&self.pre, &other.pre),
            })
    }
}

/// Pre-release parts compared as SemVer does: piece by piece, numbers as
/// numbers (rdna.10 after rdna.9), a number before a word, fewer pieces first.
fn cmp_pre(a: &str, b: &str) -> Ordering {
    let (mut a, mut b) = (a.split('.'), b.split('.'));
    loop {
        match (a.next(), b.next()) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(x), Some(y)) => {
                let order = match (x.parse::<u64>(), y.parse::<u64>()) {
                    (Ok(m), Ok(n)) => m.cmp(&n),
                    (Ok(_), Err(_)) => Ordering::Less,
                    (Err(_), Ok(_)) => Ordering::Greater,
                    _ => x.cmp(y),
                };
                if order != Ordering::Equal {
                    return order;
                }
            }
        }
    }
}

impl PartialOrd for SemVer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn parse_semver(raw: &str) -> Option<SemVer> {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    let (core, pre) = match stripped.split_once('-') {
        Some((c, p)) => (c, p.to_owned()),
        None => (stripped, String::new()),
    };
    let mut parts = core.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next().unwrap_or("0").parse().ok()?;
    let patch = parts.next().unwrap_or("0").parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some(SemVer {
        major,
        minor,
        patch,
        pre,
    })
}

pub fn is_newer(current: &str, latest: &str) -> bool {
    match (parse_semver(current), parse_semver(latest)) {
        (Some(cur), Some(lat)) => lat > cur,
        _ => false,
    }
}

fn parse_checksum(contents: &str, filename: &str) -> Option<String> {
    for line in contents.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let hash = parts.next()?;
        let name = parts.next().unwrap_or("").trim_start_matches('*');
        if hash.len() == 64
            && hash.bytes().all(|b| b.is_ascii_hexdigit())
            && (name.eq_ignore_ascii_case(filename)
                || Path::new(name)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.eq_ignore_ascii_case(filename)))
        {
            return Some(hash.to_ascii_lowercase());
        }
    }
    None
}

fn allowed_update_url(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("https://") else {
        return false;
    };
    let host = rest.split('/').next().unwrap_or("");
    host == HOST
}

fn http_client(timeout: Duration) -> Result<Client> {
    Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(timeout)
        .user_agent(format!("VODKA-Launcher/{CURRENT_VERSION}"))
        .build()
        .context("Creating HTTP client for updater")
}

/// Remove any `.old` / `.new` launcher artifact left behind by a previous self-update.
pub fn cleanup_old_launcher() {
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    let old = append_suffix(&exe, ".old");
    if old.is_file() {
        let _ = fs::remove_file(&old);
    }
    let staged = append_suffix(&exe, ".new");
    if staged.is_file() {
        let _ = fs::remove_file(&staged);
    }
}

fn append_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

/// The newest vodka-rdna release that can be installed, pre-releases included.
pub fn check() -> Result<UpdateInfo> {
    latest_release().with_context(|| format!("Could not check {HOST} for updates"))
}

/// The highest version in a release list that has both the archive and its
/// checksums. A release is listed before its files are uploaded: until then the
/// one before it is still the newest that can be installed.
fn newest_installable(body: &str) -> Result<Release> {
    serde_json::from_str::<Vec<Release>>(body)
        .context("Parsing the release list")?
        .into_iter()
        .filter(|r| r.asset(ASSET_NAME).is_some() && r.asset(CHECKSUMS_NAME).is_some())
        .filter_map(|r| Some((parse_semver(&r.tag_name)?, r)))
        .max_by(|(a, _), (b, _)| a.cmp(b))
        .map(|(_, r)| r)
        .with_context(|| format!("No release has both {ASSET_NAME} and {CHECKSUMS_NAME}"))
}

fn latest_release() -> Result<UpdateInfo> {
    let response = http_client(Duration::from_secs(20))?
        .get(format!("https://{HOST}/api/v1/repos/{REPO}/releases?limit=20"))
        .header("Accept", "application/json")
        .send()
        .context("Asking for the release list")?;
    ensure!(
        response.status().is_success(),
        "The server returned HTTP {}",
        response.status()
    );
    let release = newest_installable(&response.text().context("Reading the release list")?)?;
    let latest_version = release
        .tag_name
        .trim()
        .trim_start_matches(['v', 'V'])
        .to_owned();
    let asset = release.asset(ASSET_NAME).cloned();
    let checksums = release.asset(CHECKSUMS_NAME).cloned();
    let update_available = is_newer(CURRENT_VERSION, &latest_version) && asset.is_some();

    Ok(UpdateInfo {
        current_version: CURRENT_VERSION.to_owned(),
        latest_version,
        update_available,
        release_name: if release.name.trim().is_empty() {
            release.tag_name
        } else {
            release.name
        },
        release_url: if release.html_url.is_empty() {
            format!("https://{HOST}/{REPO}/releases")
        } else {
            release.html_url
        },
        notes: release.body,
        asset_url: asset.as_ref().map(|a| a.browser_download_url.clone()),
        asset_size: asset.map(|a| a.size),
        checksums_url: checksums.map(|a| a.browser_download_url),
        source: HOST.to_owned(),
    })
}

fn emit_progress(app: &AppHandle, stage: &str, message: impl Into<String>, bytes: u64, total: Option<u64>) {
    let _ = app.emit(
        "update-progress",
        UpdateProgress {
            stage: stage.to_owned(),
            message: message.into(),
            bytes,
            total,
        },
    );
}

fn download_verified_zip(
    app: &AppHandle,
    client: &Client,
    info: &UpdateInfo,
    dir: &Path,
) -> Result<NamedTempFile> {
    let asset_url = info
        .asset_url
        .as_deref()
        .context("Release is missing vodka-rdna-win64.zip")?;
    ensure!(
        allowed_update_url(asset_url),
        "Refusing download from an unknown host"
    );

    let checksums_url = info
        .checksums_url
        .as_deref()
        .context("Release is missing SHA256SUMS.txt — cannot verify update integrity")?;
    ensure!(
        allowed_update_url(checksums_url),
        "Refusing checksums from an unknown host"
    );

    emit_progress(
        app,
        "checking",
        format!("Fetching checksums for v{}…", info.latest_version),
        0,
        info.asset_size,
    );
    let sums_resp = client
        .get(checksums_url)
        .send()
        .context("Downloading SHA256SUMS.txt")?;
    ensure!(
        sums_resp.status().is_success(),
        "SHA256SUMS.txt download returned HTTP {}",
        sums_resp.status()
    );
    let sums_text = sums_resp.text().context("Reading SHA256SUMS.txt")?;
    let expected_hash = parse_checksum(&sums_text, ASSET_NAME)
        .with_context(|| format!("SHA256SUMS.txt did not contain a SHA-256 entry for {ASSET_NAME}"))?;

    emit_progress(
        app,
        "downloading",
        format!("Downloading VODKA v{}…", info.latest_version),
        0,
        info.asset_size,
    );
    let mut response = client
        .get(asset_url)
        .send()
        .context("Downloading vodka-win64.zip")?;
    ensure!(
        response.status().is_success(),
        "Update download returned HTTP {}",
        response.status()
    );
    let total = response.content_length().or(info.asset_size);
    if let Some(len) = total {
        ensure!(len <= MAX_RELEASE_ZIP, "Update archive exceeds size limit");
    }

    let mut temp = NamedTempFile::new_in(dir)
        .or_else(|_| NamedTempFile::new())
        .context("Creating temporary download file")?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    let mut downloaded = 0u64;
    let mut last_emit = Instant::now();
    loop {
        let n = response
            .read(&mut buffer)
            .context("Reading update archive")?;
        if n == 0 {
            break;
        }
        downloaded += n as u64;
        ensure!(
            downloaded <= MAX_RELEASE_ZIP,
            "Update archive exceeded size limit"
        );
        hasher.update(&buffer[..n]);
        temp.write_all(&buffer[..n])
            .context("Writing update archive")?;
        if last_emit.elapsed() >= Duration::from_millis(100) {
            emit_progress(
                app,
                "downloading",
                format!("Downloading VODKA v{}…", info.latest_version),
                downloaded,
                total,
            );
            last_emit = Instant::now();
        }
    }
    temp.flush().context("Flushing update archive")?;
    temp.as_file_mut().seek(SeekFrom::Start(0))?;

    emit_progress(
        app,
        "verifying",
        "Verifying SHA-256 checksum…",
        downloaded,
        total,
    );
    let actual_hash = format!("{:x}", hasher.finalize());
    ensure!(
        actual_hash.eq_ignore_ascii_case(&expected_hash),
        "SHA-256 mismatch for {ASSET_NAME}: expected {expected_hash}, got {actual_hash}"
    );

    Ok(temp)
}

/// Relative path allowed to be extracted from a VODKA release archive.
/// Never touches `data/`, `cache/`, runtime DLL folders, `launcher-config.json`, or game files.
fn allowed_release_entry(raw: &str) -> Option<PathBuf> {
    let normalized = raw.replace('\\', "/");
    let trimmed = normalized.trim_start_matches("./");
    if trimmed.is_empty() || trimmed.ends_with('/') {
        return None;
    }
    let path = Path::new(trimmed);
    let mut clean = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Normal(part) => clean.push(part),
            _ => return None,
        }
    }
    let mut iter = clean.components();
    let first = iter.next()?.as_os_str().to_str()?;
    let second = iter.next();
    match (first, second) {
        (
            "vodka.exe" | "vodka-znver5.exe" | "larp.exe" | "vodka-launcher.exe" | "LICENSE" | "README.md"
            | "README.zh-CN.md" | "CHANGELOG.md" | "play.ps1",
            None,
        ) => Some(clean),
        ("scripts" | "licenses" | "shader-replace", Some(_)) => Some(clean),
        // The list of the game's pipelines: hashes and render state only,
        // never its shaders (`created-shaders.bin` is made locally).
        ("pipelines-list", Some(name))
            if iter.next().is_none()
                && matches!(name.as_os_str().to_str(), Some("created-pipelines.bin" | "quad-pipelines.txt")) =>
        {
            Some(clean)
        }
        _ => None,
    }
}

fn write_atomic_file(dest: &Path, bytes: &[u8]) -> Result<()> {
    let parent = dest
        .parent()
        .context("Missing destination parent directory")?;
    fs::create_dir_all(parent)
        .with_context(|| format!("Creating folder {}", parent.display()))?;
    let mut temp = NamedTempFile::new_in(parent)
        .with_context(|| format!("Creating temp file in {}", parent.display()))?;
    temp.write_all(bytes)
        .with_context(|| format!("Writing {}", dest.display()))?;
    temp.flush()?;
    match temp.persist(dest) {
        Ok(_) => Ok(()),
        Err(err) => {
            // On Windows `persist` fails if destination is read-only or locked; try explicit replace.
            let file = err.file;
            if dest.exists() {
                fs::remove_file(dest).with_context(|| {
                    format!(
                        "Could not replace {} — close VODKA / the game before updating",
                        dest.display()
                    )
                })?;
            }
            file.persist(dest)
                .map(|_| ())
                .map_err(|e| anyhow!("Replacing {}: {}", dest.display(), e.error))
        }
    }
}

fn self_replace_executable(current_exe: &Path, new_bytes: &[u8]) -> Result<()> {
    let parent = current_exe
        .parent()
        .context("Current launcher path has no parent directory")?;
    let staged = append_suffix(current_exe, ".new");
    let backup = append_suffix(current_exe, ".old");

    {
        let mut f = File::create(&staged)
            .with_context(|| format!("Staging {}", staged.display()))?;
        f.write_all(new_bytes)
            .with_context(|| format!("Writing {}", staged.display()))?;
        f.flush()?;
    }

    if backup.exists() {
        let _ = fs::remove_file(&backup);
    }

    // Windows allows renaming a running executable on the same volume.
    fs::rename(current_exe, &backup).with_context(|| {
        format!(
            "Backing up running launcher in {} before replacement",
            parent.display()
        )
    })?;

    if let Err(err) = fs::rename(&staged, current_exe) {
        let _ = fs::rename(&backup, current_exe);
        let _ = fs::remove_file(&staged);
        return Err(err).with_context(|| format!("Installing updated {}", current_exe.display()));
    }

    Ok(())
}

/// Fails, naming the program, when `path` exists, the update `touches` it, and it
/// cannot be opened for writing: on Windows a running program's file cannot be.
fn ensure_replaceable(path: &Path, touches: bool) -> Result<()> {
    if !touches || !path.is_file() {
        return Ok(());
    }
    fs::OpenOptions::new().write(true).open(path).map(drop).with_context(|| {
        format!(
            "{} is in use — close the game before updating (nothing was changed)",
            path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned())
        )
    })
}

/// Extract validated payload entries from `archive_file` into `install_dir`.
/// Returns any new `vodka-launcher.exe` bytes separately so the caller can perform
/// self-replacement only after every non-launcher file (including `vodka.exe`) succeeds.
fn apply_archive(archive_file: File, install_dir: &Path) -> Result<(Option<Vec<u8>>, bool)> {
    let mut archive = ZipArchive::new(archive_file).context("Opening downloaded ZIP archive")?;
    let mut entries: Vec<(PathBuf, Vec<u8>)> = Vec::new();
    let mut launcher_bytes: Option<Vec<u8>> = None;
    let mut installed_vodka_exe = false;

    for i in 0..archive.len() {
        let mut member = archive.by_index(i).context("Reading ZIP entry")?;
        if member.is_dir() {
            continue;
        }
        let Some(rel) = allowed_release_entry(member.name()) else {
            continue;
        };
        ensure!(
            member.size() <= MAX_RELEASE_MEMBER,
            "Archive member {} exceeds size limit",
            rel.display()
        );
        let mut bytes = Vec::with_capacity(member.size().min(MAX_RELEASE_MEMBER) as usize);
        member
            .by_ref()
            .take(MAX_RELEASE_MEMBER + 1)
            .read_to_end(&mut bytes)
            .with_context(|| format!("Extracting {}", rel.display()))?;
        ensure!(
            bytes.len() as u64 <= MAX_RELEASE_MEMBER,
            "Archive member {} exceeded size limit",
            rel.display()
        );
        if rel == Path::new("vodka-launcher.exe") {
            launcher_bytes = Some(bytes);
        } else {
            if rel == Path::new("vodka.exe") {
                installed_vodka_exe = true;
            }
            entries.push((rel, bytes));
        }
    }

    ensure!(
        !entries.is_empty() || launcher_bytes.is_some(),
        "Downloaded release archive contained no VODKA files"
    );

    // Replace the game programs first, after checking that every one this update replaces
    // or removes is free: a running game (either build) stops the update before any file
    // is written, not halfway with a new vodka.exe beside an old launcher.
    entries.sort_by_key(|(rel, _)| {
        if rel == Path::new("vodka.exe") || rel == Path::new(crate::cpu::ZEN5) { 0 } else { 1 }
    });
    let shipped_zen5 = entries.iter().any(|(rel, _)| rel == Path::new(crate::cpu::ZEN5));
    let remove_zen5 = installed_vodka_exe && !shipped_zen5;
    for name in ["vodka.exe", crate::cpu::ZEN5] {
        let touched = entries.iter().any(|(rel, _)| rel == Path::new(name))
            || (remove_zen5 && name == crate::cpu::ZEN5);
        ensure_replaceable(&install_dir.join(name), touched)?;
    }

    // Track shipped shader-replace/ files so retired .dxil/.views files left over from
    // older releases are pruned once the new release is written.
    let mut new_shader_files = std::collections::HashSet::new();
    for (rel, bytes) in entries {
        if let Ok(inner) = rel.strip_prefix("shader-replace") {
            if let Some(name) = inner.file_name() {
                new_shader_files.insert(name.to_ascii_lowercase());
            }
        }
        let dest = install_dir.join(&rel);
        write_atomic_file(&dest, &bytes)?;
    }
    // A release with vodka.exe but no Zen 5 build: the old one must not stay
    // beside the new vodka.exe (the launcher also checks their build IDs match).
    if remove_zen5 {
        let stale = install_dir.join(crate::cpu::ZEN5);
        if stale.is_file() {
            fs::remove_file(&stale).with_context(|| format!("Removing old {}", stale.display()))?;
        }
    }
    if !new_shader_files.is_empty() {
        let shader_dir = install_dir.join("shader-replace");
        if let Ok(read_dir) = fs::read_dir(&shader_dir) {
            for entry in read_dir.flatten() {
                let path = entry.path();
                if path.is_file()
                    && !new_shader_files.contains(&entry.file_name().to_ascii_lowercase())
                {
                    let _ = fs::remove_file(&path);
                }
            }
        }
    }

    Ok((launcher_bytes, installed_vodka_exe))
}

/// Download, SHA-256 verify, extract, self-replace, and relaunch from vodka-rdna's newest release.
pub fn install_and_restart(app: &AppHandle, base: &Path, core_exe: &Path) -> Result<UpdateInfo> {
    let info = check()?;
    if !info.update_available {
        bail!("VODKA v{} is already up to date", info.current_version);
    }

    let current_exe = std::env::current_exe().context("Locating current launcher executable")?;
    let install_dir = if !core_exe.as_os_str().is_empty() {
        core_exe
            .parent()
            .map(Path::to_owned)
            .or_else(|| current_exe.parent().map(Path::to_owned))
            .context("Could not determine VODKA install directory")?
    } else {
        current_exe
            .parent()
            .map(Path::to_owned)
            .context("Could not determine VODKA install directory")?
    };

    let client = http_client(Duration::from_secs(300))?;
    let temp = download_verified_zip(app, &client, &info, &install_dir)?;

    emit_progress(
        app,
        "installing",
        format!("Installing VODKA v{}…", info.latest_version),
        0,
        None,
    );
    let archive_file = temp.reopen().context("Reopening downloaded update archive")?;
    let (launcher_bytes, installed_vodka_exe) = apply_archive(archive_file, &install_dir)?;
    drop(temp);

    // Migrate saved launcher-config.json from legacy larp.exe -> vodka.exe if applicable,
    // and clear cached shaders/pipelines so the updated build recompiles them before Play.
    let cache_dir = match Config::load(base) {
        Ok(mut cfg) => {
            if installed_vodka_exe
                && crate::config::migrate_core_exe(&mut cfg.paths, Some(&install_dir))
            {
                let _ = cfg.save(base);
            }
            if cfg.paths.cache_dir.as_os_str().is_empty() {
                base.join("cache")
            } else {
                cfg.paths.cache_dir
            }
        }
        Err(_) => base.join("cache"),
    };
    if installed_vodka_exe {
        // Best-effort cleanup of stale larp.exe when vodka.exe is now installed alongside it.
        let legacy = install_dir.join("larp.exe");
        if legacy.is_file() && install_dir.join("vodka.exe").is_file() {
            let _ = fs::remove_file(&legacy);
        }
    }
    emit_progress(
        app,
        "installing",
        "Clearing shader and pipeline cache for recompilation…",
        0,
        None,
    );
    process::mark_recompile_after_update(base, &cache_dir, &info.latest_version);

    let mut relaunch_target = current_exe.clone();
    if let Some(new_launcher) = launcher_bytes {
        self_replace_executable(&current_exe, &new_launcher)?;
        let canonical_launcher = install_dir.join("vodka-launcher.exe");
        if canonical_launcher != current_exe {
            let _ = write_atomic_file(&canonical_launcher, &new_launcher);
            relaunch_target = canonical_launcher;
        }
    }

    emit_progress(
        app,
        "restarting",
        format!("Updated to v{} — restarting VODKA…", info.latest_version),
        0,
        None,
    );

    process::command(&relaunch_target)
        .spawn()
        .with_context(|| format!("Relaunching {}", relaunch_target.display()))?;
    app.exit(0);
    Ok(info)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zip::write::SimpleFileOptions;

    #[test]
    fn semver_ordering_handles_v_prefix_and_prereleases() {
        assert!(is_newer("0.1.1", "0.2.0"));
        assert!(is_newer("0.1.1", "v0.2.0"));
        assert!(is_newer("0.2.9", "0.2.10"));
        assert!(is_newer("0.2.0-beta.1", "0.2.0"));
        assert!(!is_newer("0.2.0", "0.2.0"));
        assert!(!is_newer("0.2.0", "0.1.9"));
        assert!(!is_newer("0.2.0", "0.2.0-rc.1"));
        assert!(!is_newer("0.2.0", "not-a-version"));
        assert!(is_newer("0.5.5-rdna.9", "0.5.5-rdna.10"));
        assert!(is_newer("0.5.5-rdna.2", "v0.5.5-rdna.3"));
        assert!(!is_newer("0.5.5-rdna.10", "0.5.5-rdna.9"));
        assert!(!is_newer("0.5.5-rdna.2", "0.5.5-rdna.2"));
        assert!(is_newer("0.5.5", "v1.0.0"));
        assert!(is_newer("0.5.5-rdna.2", "v1.0.0"));
        assert!(!is_newer("1.0.0", "v1.0.0"));
    }

    #[test]
    fn the_pipelines_list_is_taken_but_never_its_shaders() {
        assert!(allowed_release_entry("pipelines-list/created-pipelines.bin").is_some());
        assert!(allowed_release_entry("pipelines-list/quad-pipelines.txt").is_some());
        assert!(allowed_release_entry("pipelines-list/created-shaders.bin").is_none());
        assert!(allowed_release_entry("pipelines-list/x/created-pipelines.bin").is_none());
        assert!(allowed_release_entry("pipelines-list/../vodka.exe").is_none());
    }

    #[test]
    fn parses_sha256sums_lines() {
        let hash = "6d8e088e9e26c112fccf49f4655b974637f537947412da59fe8942ec71a720ae";
        let text = format!("# release sums\n{hash}  vodka-rdna-win64.zip\n");
        assert_eq!(parse_checksum(&text, ASSET_NAME).as_deref(), Some(hash));
        let star = format!("{} *dist/vodka-rdna-win64.zip\n", hash.to_uppercase());
        assert_eq!(parse_checksum(&star, ASSET_NAME).as_deref(), Some(hash));
        assert_eq!(parse_checksum("badhash  vodka-rdna-win64.zip", ASSET_NAME), None);
    }

    #[test]
    fn archive_extraction_updates_release_files_and_preserves_user_data() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        fs::create_dir_all(&data_dir).unwrap();
        let save_file = data_dir.join("settings.ini");
        fs::write(&save_file, b"heat_haze=off\n").unwrap();

        let zip_path = dir.path().join("release.zip");
        {
            let f = File::create(&zip_path).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = SimpleFileOptions::default();
            zw.start_file("vodka.exe", opts).unwrap();
            zw.write_all(b"NEW-VODKA-CORE").unwrap();
            zw.start_file("vodka-launcher.exe", opts).unwrap();
            zw.write_all(b"NEW-LAUNCHER").unwrap();
            zw.start_file("shader-replace/0123456789abcdef.pixel.dxil", opts)
                .unwrap();
            zw.write_all(b"SHADER").unwrap();
            // Disallowed entries (traversal and user data) must be ignored.
            zw.start_file("../escape.txt", opts).unwrap();
            zw.write_all(b"NOPE").unwrap();
            zw.start_file("data/settings.ini", opts).unwrap();
            zw.write_all(b"OVERWRITE").unwrap();
            zw.finish().unwrap();
        }

        let (launcher, installed_vodka) =
            apply_archive(File::open(&zip_path).unwrap(), dir.path()).unwrap();
        assert!(installed_vodka);
        assert_eq!(launcher.as_deref(), Some(b"NEW-LAUNCHER".as_slice()));
        assert_eq!(fs::read(dir.path().join("vodka.exe")).unwrap(), b"NEW-VODKA-CORE");
        assert_eq!(
            fs::read(dir.path().join("shader-replace/0123456789abcdef.pixel.dxil")).unwrap(),
            b"SHADER"
        );
        // User data untouched!
        assert_eq!(fs::read(&save_file).unwrap(), b"heat_haze=off\n");
        assert!(!dir.path().parent().unwrap().join("escape.txt").exists());
    }

    /// A release ZIP at `path` holding `files` (name, bytes).
    fn release_zip(path: &Path, files: &[(&str, &[u8])]) {
        let mut zw = zip::ZipWriter::new(File::create(path).unwrap());
        for (name, bytes) in files {
            zw.start_file(*name, SimpleFileOptions::default()).unwrap();
            zw.write_all(bytes).unwrap();
        }
        zw.finish().unwrap();
    }

    #[test]
    fn the_zen5_build_is_installed_with_vodka_exe_and_removed_without_it() {
        let dir = tempfile::tempdir().unwrap();
        let zen5 = dir.path().join(crate::cpu::ZEN5);
        let zip_path = dir.path().join("release.zip");

        release_zip(&zip_path, &[("vodka.exe", b"NEW-CORE"), (crate::cpu::ZEN5, b"NEW-ZEN5")]);
        apply_archive(File::open(&zip_path).unwrap(), dir.path()).unwrap();
        assert_eq!(fs::read(&zen5).unwrap(), b"NEW-ZEN5");

        // A later release without it: the old Zen 5 build must not outlive it.
        release_zip(&zip_path, &[("vodka.exe", b"NEWER-CORE")]);
        apply_archive(File::open(&zip_path).unwrap(), dir.path()).unwrap();
        assert!(!zen5.exists());
        assert_eq!(fs::read(dir.path().join("vodka.exe")).unwrap(), b"NEWER-CORE");

        // A release without vodka.exe (launcher only) leaves the game programs alone.
        fs::write(&zen5, b"KEPT").unwrap();
        release_zip(&zip_path, &[("vodka-launcher.exe", b"L")]);
        apply_archive(File::open(&zip_path).unwrap(), dir.path()).unwrap();
        assert_eq!(fs::read(&zen5).unwrap(), b"KEPT");
    }

    /// A running game (here: a file held open with no sharing, as Windows holds a
    /// running program's image) stops the update before anything is written.
    #[cfg(windows)]
    #[test]
    fn an_update_stops_before_writing_while_either_game_program_is_in_use() {
        use std::os::windows::fs::OpenOptionsExt;
        let dir = tempfile::tempdir().unwrap();
        let core = dir.path().join("vodka.exe");
        let zen5 = dir.path().join(crate::cpu::ZEN5);
        fs::write(&core, b"OLD-CORE").unwrap();
        fs::write(&zen5, b"OLD-ZEN5").unwrap();
        let zip_path = dir.path().join("release.zip");
        let hold = |path: &Path| fs::OpenOptions::new().read(true).share_mode(0).open(path).unwrap();

        // The Zen 5 build running, a release with both: vodka.exe must stay as it was.
        release_zip(&zip_path, &[("vodka.exe", b"NEW-CORE"), (crate::cpu::ZEN5, b"NEW-ZEN5"), ("README.md", b"NEW")]);
        let running = hold(&zen5);
        let error = apply_archive(File::open(&zip_path).unwrap(), dir.path()).unwrap_err();
        assert!(format!("{error:#}").contains(crate::cpu::ZEN5), "{error:#}");
        drop(running);
        assert_eq!(fs::read(&core).unwrap(), b"OLD-CORE");
        assert!(!dir.path().join("README.md").exists());

        // The Zen 5 build running, a release without it (so it would be removed).
        release_zip(&zip_path, &[("vodka.exe", b"NEW-CORE"), ("README.md", b"NEW")]);
        let running = hold(&zen5);
        assert!(apply_archive(File::open(&zip_path).unwrap(), dir.path()).is_err());
        drop(running);
        assert_eq!(fs::read(&core).unwrap(), b"OLD-CORE");
        assert!(!dir.path().join("README.md").exists());

        // vodka.exe running.
        let running = hold(&core);
        assert!(apply_archive(File::open(&zip_path).unwrap(), dir.path()).is_err());
        drop(running);
        assert!(zen5.exists() && !dir.path().join("README.md").exists());

        // Nothing running: the update goes through.
        apply_archive(File::open(&zip_path).unwrap(), dir.path()).unwrap();
        assert_eq!(fs::read(&core).unwrap(), b"NEW-CORE");
        assert!(!zen5.exists());
    }

    #[test]
    fn updates_are_downloaded_from_the_git_server_only() {
        assert!(allowed_update_url(
            "https://git.gtahub.st/VGLALALA/vodka-rdna/releases/download/v1.5.0-pre.2/vodka-rdna-win64.zip"
        ));
        assert!(!allowed_update_url("http://git.gtahub.st/VGLALALA/vodka-rdna/x.zip"));
        assert!(!allowed_update_url("https://git.gtahub.st.evil.example/x.zip"));
        assert!(!allowed_update_url("https://git.gtahub.st@evil.example/x.zip"));
        assert!(!allowed_update_url(
            "https://github.com/VGLALALA/vodka-rdna/releases/download/v1.5.0-pre.2/vodka-rdna-win64.zip"
        ));
    }

    /// One release as the git server lists it, with these files attached.
    fn listed(tag: &str, files: &[&str]) -> serde_json::Value {
        let assets: Vec<_> = files
            .iter()
            .map(|name| {
                serde_json::json!({
                    "name": name,
                    "size": 1,
                    "browser_download_url": format!("https://git.gtahub.st/{REPO}/releases/download/{tag}/{name}"),
                })
            })
            .collect();
        serde_json::json!({ "tag_name": tag, "assets": assets })
    }

    #[test]
    fn a_release_whose_files_are_not_uploaded_yet_is_passed_over() {
        let both = [ASSET_NAME, CHECKSUMS_NAME];
        let list = serde_json::json!([
            listed("v1.5.0-pre.4", &[]),
            listed("v1.5.0-pre.3", &[ASSET_NAME]),
            listed("v1.5.0-pre.2", &both),
            listed("v1.4.2", &both),
        ]);
        assert_eq!(newest_installable(&list.to_string()).unwrap().tag_name, "v1.5.0-pre.2");
    }

    #[test]
    fn the_highest_version_wins_whatever_the_list_order() {
        let both = [ASSET_NAME, CHECKSUMS_NAME];
        let list = serde_json::json!([listed("v1.4.3", &both), listed("v1.5.0", &both), listed("v1.5.0-pre.2", &both)]);
        assert_eq!(newest_installable(&list.to_string()).unwrap().tag_name, "v1.5.0");
    }

    #[test]
    fn no_installable_release_is_an_error() {
        assert!(newest_installable("[]").is_err());
        assert!(newest_installable(&serde_json::json!([listed("v1.5.0", &[])]).to_string()).is_err());
    }

    /// Network: `cargo test -- --ignored the_git_server_offers`. Follows the
    /// download as an update does, and checks the archive against its checksum.
    #[test]
    #[ignore]
    fn the_git_server_offers_a_verifiable_update() {
        let info = check().expect("the git server answers");
        println!("latest v{} from {}: {:?}", info.latest_version, info.source, info.asset_url);
        assert_eq!(info.source, "git.gtahub.st");
        let (zip, sums) = (info.asset_url.unwrap(), info.checksums_url.unwrap());
        assert!(allowed_update_url(&zip) && allowed_update_url(&sums));
        let client = http_client(Duration::from_secs(300)).unwrap();
        let get = |url: &str| client.get(url).send().unwrap().error_for_status().unwrap();
        let expected = parse_checksum(&get(&sums).text().unwrap(), ASSET_NAME).unwrap();
        let bytes = get(&zip).bytes().unwrap();
        assert_eq!(format!("{:x}", Sha256::digest(&bytes)), expected);
    }
}
