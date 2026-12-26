use super::*;
/// Summary of files inside `shader-replace/` compared against VODKA's own shipped list.
#[derive(Debug, Default)]
pub struct ShaderPackAudit {
    pub vodka_files: usize,
    /// Shader files and pack markers that are not VODKA's.
    pub foreign_files: Vec<PathBuf>,
    pub foreign_dxil: usize,
    /// Another fork's pack marker (`.shader-pack-version`) is in the folder.
    pub has_foreign_marker: bool,
    pub is_source_tree: bool,
    /// Expected files (shader-pack-manifest.json's, else scripts/shader-pack.sha256's) not in the folder.
    pub missing_files: Vec<String>,
    /// How many files that expected list has.
    pub expected_files: usize,
    /// The expected list came from the synced pack's manifest, not the built-in list.
    pub expected_from_manifest: bool,
}

/// Whether `config.paths.shader_replace` explicitly points to a folder other
/// than `<root>/shader-replace`.
pub(crate) fn is_custom_shader_replace(config: &Config, root: &Path) -> bool {
    let configured = &config.paths.shader_replace;
    if configured.as_os_str().is_empty() {
        return false;
    }
    let default = root.join("shader-replace");
    if let (Ok(a), Ok(b)) = (fs::canonicalize(configured), fs::canonicalize(&default)) {
        return a != b;
    }
    #[cfg(windows)]
    {
        !configured
            .to_string_lossy()
            .trim_end_matches(['\\', '/'])
            .eq_ignore_ascii_case(default.to_string_lossy().trim_end_matches(['\\', '/']))
    }
    #[cfg(not(windows))]
    {
        configured != &default
    }
}

/// Checks whether `dir` contains both shadow tile-list marker shaders with
/// mismatched 8-bit vs 9-bit packing.
pub(crate) fn check_dir_tile_abi_mismatch(dir: &Path) -> Option<(bool, bool)> {
    let producer = fs::read(dir.join(crate::runtimes::SHADOW_TILE_PRODUCER_FILE)).ok()?;
    let cascades = fs::read(dir.join(crate::runtimes::SHADOW_TILE_CASCADES_FILE)).ok()?;
    crate::runtimes::shader_pack_tile_abi_mismatch(&producer, &cascades)
}

/// Resolves the active `shader-replace` directory the same way `process.rs` does.
pub fn resolve_shader_replace_dir(config: &Config, root: &Path) -> Option<PathBuf> {
    if !config.paths.shader_replace.as_os_str().is_empty() {
        return config
            .paths
            .shader_replace
            .is_dir()
            .then(|| config.paths.shader_replace.clone());
    }
    crate::platform::shader_dir(root)
}

/// Common filename grammar. Only the updater accepts future sidecar types.
pub(crate) fn shader_extension(name: &str) -> Option<&str> {
    let mut parts = name.split('.');
    let hash = parts.next()?;
    if hash.len() != 16
        || !hash.bytes().all(|b| b.is_ascii_hexdigit())
        || !matches!(parts.next()?, "compute" | "pixel" | "vertex" | "mesh")
    {
        return None;
    }
    let ext = parts.next()?;
    parts.next().is_none().then_some(ext)
}

/// Match the shader filenames packaged by scripts/build-release.ps1.
pub(crate) fn release_shader_name(name: &str) -> bool {
    matches!(
        shader_extension(name),
        Some("dxil" | "views" | "interface" | "cbvs" | "srvs" | "tsrvs" | "tuavs")
    )
}

/// Audits `dir` for foreign shader-pack files (other forks' packs mixed into
/// VODKA's `shader-replace/`) and for files of VODKA's pack that are missing.
pub fn audit_shader_replace(dir: &Path) -> ShaderPackAudit {
    let mut audit = ShaderPackAudit::default();
    let Ok(entries) = fs::read_dir(dir) else {
        return audit;
    };
    let files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    // Dev checkouts pointing directly at `shaders/replace` contain `.hlsl` sources.
    if files.iter().any(|p| {
        p.extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("hlsl"))
    }) {
        audit.is_source_tree = true;
        audit.vodka_files = files.len();
        return audit;
    }
    // When the launcher synced shaders from VODKA's release
    // (`shader-pack-manifest.json` beside `shader-replace/`), that manifest's
    // files are the official set, so a newer pack is never called foreign.
    // Only apply it to the default `shader-replace/` directory so a custom
    // folder placed inside `<root>` (e.g. `<root>/081`) is not audited against
    // the default pack's manifest.
    let manifest_known: Option<std::collections::HashSet<String>> = dir
        .file_name()
        .is_some_and(|n| n.eq_ignore_ascii_case("shader-replace"))
        .then(|| dir.parent().and_then(crate::runtimes::read_shader_manifest))
        .flatten()
        .map(|m| {
            m.files
                .keys()
                .map(|name| name.to_ascii_lowercase())
                .collect()
        });
    let mut present = std::collections::HashSet::new();
    for path in files {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        present.insert(lower.clone());
        let known = match &manifest_known {
            Some(set) => set.contains(&lower),
            None => SHIPPED_SHADERS.binary_search(&lower.as_str()).is_ok(),
        };
        if known {
            audit.vodka_files += 1;
        } else if lower == ".shader-pack-version" || release_shader_name(&lower) {
            if lower == ".shader-pack-version" {
                audit.has_foreign_marker = true;
            }
            if lower.ends_with(".dxil") {
                audit.foreign_dxil += 1;
            }
            audit.foreign_files.push(path);
        }
    }
    audit.foreign_files.sort();
    // An incomplete pack (an interrupted copy or extract, files removed by an
    // antivirus) loads what is there and leaves the rest of the RT passes
    // without their replacements: broken reflections and mirrors (#158, #170).
    audit.missing_files = match &manifest_known {
        Some(set) => set
            .iter()
            .filter(|n| !present.contains(*n))
            .cloned()
            .collect(),
        None => SHIPPED_SHADERS
            .iter()
            .filter(|n| !present.contains(**n))
            .map(|n| (*n).to_owned())
            .collect(),
    };
    audit.missing_files.sort();
    audit.expected_files = manifest_known
        .as_ref()
        .map_or(SHIPPED_SHADERS.len(), |set| set.len());
    audit.expected_from_manifest = manifest_known.is_some();
    audit
}

pub(crate) fn check_shader_replace(config: &Config, root: &Path) -> Check {
    let title = "Shader replacements";
    let Some(dir) = resolve_shader_replace_dir(config, root) else {
        return Check::new(
            "shaders",
            title,
            Status::Bad,
            "VODKA's replacement shaders are not installed. Install them under System → Runtimes (they download from VODKA's own release).",
        );
    };
    if let Some((prod_wide, cons_wide)) = check_dir_tile_abi_mismatch(&dir) {
        return Check::new(
            "shaders",
            title,
            Status::Bad,
            format!(
                "Mixed 8-bit and 9-bit shadow tile-list shaders in {} ({}: wide={prod_wide}, {}: wide={cons_wide}). Reinstall a single matching shader pack to avoid horizontal black stripes.",
                dir.display(),
                crate::runtimes::SHADOW_TILE_PRODUCER_FILE,
                crate::runtimes::SHADOW_TILE_CASCADES_FILE,
            ),
        );
    }
    let custom = is_custom_shader_replace(config, root);
    let audit = audit_shader_replace(&dir);
    if custom {
        let entries: Vec<PathBuf> = match fs::read_dir(&dir)
            .and_then(|entries| entries.map(|entry| entry.map(|e| e.path())).collect())
        {
            Ok(entries) => entries,
            Err(error) => {
                return Check::new("shaders", title, Status::Bad, format!("Could not read {}: {error}", dir.display()));
            }
        };
        if entries.iter().any(|p| {
            p.is_file() && p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case(".shader-pack-version"))
        }) {
            return Check::new(
                "shaders",
                title,
                Status::Bad,
                "Found foreign shader pack marker (.shader-pack-version) in the custom shader replacements folder. Foreign shader packs use a different layout and cause missing pipelines / a black 3D world.",
            );
        }
        let dxil_count = entries
            .iter()
            .filter(|p| {
                p.is_file() && p.extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("dxil"))
            })
            .count();
        if dxil_count == 0 {
            return Check::new(
                "shaders",
                title,
                Status::Bad,
                format!(
                    "The custom shader replacements folder ({}) contains no .dxil files.",
                    dir.display()
                ),
            );
        }
        if !audit.expected_from_manifest {
            return Check::new(
                "shaders",
                title,
                Status::Warn,
                format!(
                    "Custom shader replacements folder ({dxil_count} .dxil files in {}); pack completeness could not be verified.",
                    dir.display()
                ),
            );
        }
    }
    if !audit.foreign_files.is_empty() {
        let n = audit.foreign_files.len();
        let detail = if audit.has_foreign_marker {
            format!(
                "Found {n} foreign file(s) in shader-replace (another fork's shader pack, detected via .shader-pack-version). Foreign shader packs use a different layout and cause missing pipelines / a black 3D world."
            )
        } else if audit.foreign_dxil > 0 {
            format!(
                "Found {n} unrecognized file(s) in shader-replace ({} foreign .dxil). Mixing shader packs from other forks causes missing pipelines and a black 3D world.",
                audit.foreign_dxil
            )
        } else {
            format!(
                "Found {n} unrecognized extra file(s) in shader-replace. Clean them so only VODKA's shipped shaders remain."
            )
        };
        let status = if audit.has_foreign_marker || audit.foreign_dxil > 0 {
            Status::Bad
        } else {
            Status::Warn
        };
        let check = Check::new("shaders", title, status, detail);
        return if custom { check } else { check.fix("Remove foreign shaders", false, false) };
    }
    if audit.vodka_files == 0 && !audit.is_source_tree {
        return Check::new(
            "shaders",
            title,
            Status::Bad,
            "The shader-replace folder has no VODKA shader files. Install VODKA's replacement shaders under System → Runtimes.",
        );
    }
    if !audit.missing_files.is_empty() && !audit.is_source_tree {
        let missing = &audit.missing_files;
        let dxil = missing.iter().filter(|n| n.ends_with(".dxil")).count();
        let shown = missing
            .iter()
            .take(3)
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(", ");
        let more = if missing.len() > 3 { ", …" } else { "" };
        // Without the synced pack's manifest the built-in list may name another
        // pack version's files, so only warn then.
        let status = if audit.expected_from_manifest {
            Status::Bad
        } else {
            Status::Warn
        };
        return Check::new(
            "shaders",
            title,
            status,
            format!(
                "Incomplete: {} of {} VODKA shader files are missing in {} ({dxil} .dxil; {shown}{more}). Ray-traced reflections and mirrors break without them. Reinstall VODKA's replacement shaders under System → Runtimes.",
                missing.len(),
                audit.expected_files,
                dir.display(),
            ),
        );
    }
    Check::new(
        "shaders",
        title,
        Status::Ok,
        format!(
            "Clean ({} VODKA shader files, no foreign shader packs).",
            audit.vodka_files
        ),
    )
}

pub(crate) fn clean_shaders(config: &Config, root: &Path) -> Result<String> {
    let dir = resolve_shader_replace_dir(config, root)
        .context("Could not find the shader-replace folder to clean.")?;
    if is_custom_shader_replace(config, root) {
        anyhow::bail!("Cannot safely remove foreign shaders from custom folder {}; select a compatible pack instead.", dir.display());
    }
    let audit = audit_shader_replace(&dir);
    let mut removed = 0usize;
    for file in &audit.foreign_files {
        fs::remove_file(file)
            .with_context(|| format!("Removing foreign shader file {}", file.display()))?;
        removed += 1;
    }
    if removed == 0 {
        Ok("shader-replace is already clean.".into())
    } else {
        Ok(format!(
            "Removed {removed} foreign file(s) from shader-replace. Run Prepare Shaders once if needed."
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_replace_audit_flags_and_removes_foreign_packs() {
        assert!(
            !SHIPPED_SHADERS.is_empty(),
            "build.rs should populate SHIPPED_SHADERS"
        );
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path().join("shader-replace");
        fs::create_dir_all(&dir).unwrap();
        let shipped = SHIPPED_SHADERS[0];
        for name in SHIPPED_SHADERS {
            fs::write(dir.join(name), b"vodka").unwrap();
        }
        let unrelated = [
            "vodka.exe",
            "readme.txt",
            "custom.dxil",
            "a53a7977fe762268.compute.dxil.bak",
        ];
        for other in unrelated {
            fs::write(dir.join(other), b"keep").unwrap();
        }

        let mut cfg = Config::default();
        cfg.paths.shader_replace = dir.clone();
        let clean = check_shader_replace(&cfg, temp.path());
        assert_eq!(clean.status, Status::Ok);
        assert!(clean.fix.is_none());

        fs::write(dir.join(".shader-pack-version"), b"1").unwrap();
        fs::write(dir.join("a53a7977fe762268.compute.dxil"), b"foreign").unwrap();
        let dirty = check_shader_replace(&cfg, temp.path());
        assert_eq!(dirty.status, Status::Bad);
        assert_eq!(dirty.fix, Some("Remove foreign shaders"));
        assert!(dirty.detail.contains("another fork"), "{}", dirty.detail);

        let msg = clean_shaders(&cfg, temp.path()).unwrap();
        assert!(msg.contains("Removed 2"), "{msg}");
        assert!(
            dir.join(shipped).is_file(),
            "VODKA's shipped file must remain"
        );
        assert!(!dir.join(".shader-pack-version").exists());
        assert!(!dir.join("a53a7977fe762268.compute.dxil").exists());
        for other in unrelated {
            assert!(dir.join(other).is_file(), "{other} must remain");
        }
        assert_eq!(check_shader_replace(&cfg, temp.path()).status, Status::Ok);
    }

    #[test]
    fn shader_replace_audit_flags_an_incomplete_pack() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path().join("shader-replace");
        fs::create_dir_all(&dir).unwrap();
        let gone = SHIPPED_SHADERS
            .iter()
            .copied()
            .find(|n| n.ends_with(".dxil"))
            .unwrap();
        for name in SHIPPED_SHADERS.iter().filter(|n| **n != gone) {
            fs::write(dir.join(name), b"vodka").unwrap();
        }
        let mut cfg = Config::default();
        cfg.paths.shader_replace = dir.clone();

        let audit = audit_shader_replace(&dir);
        assert_eq!(audit.missing_files, vec![gone.to_owned()]);
        assert_eq!(audit.expected_files, SHIPPED_SHADERS.len());
        let incomplete = check_shader_replace(&cfg, temp.path());
        // No manifest beside the folder: the built-in list only warns.
        assert_eq!(incomplete.status, Status::Warn);
        assert!(
            incomplete.detail.contains("Incomplete: 1 of"),
            "{}",
            incomplete.detail
        );
        assert!(incomplete.detail.contains(gone), "{}", incomplete.detail);
        assert!(
            incomplete.detail.contains(&dir.display().to_string()),
            "{}",
            incomplete.detail
        );
        assert!(incomplete.fix.is_none());

        fs::write(dir.join(gone.to_ascii_uppercase()), b"vodka").unwrap();
        assert_eq!(check_shader_replace(&cfg, temp.path()).status, Status::Ok);
    }

    #[test]
    fn shader_replace_audit_uses_the_synced_manifest_for_an_incomplete_pack() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path().join("shader-replace");
        fs::create_dir_all(&dir).unwrap();
        let manifest = crate::runtimes::ShaderManifest {
            tag: "v-test".into(),
            archive_sha256: "00".into(),
            files: ["Alpha.dxil", "beta.dxil", "gamma.dxil"]
                .into_iter()
                .map(|n| (n.to_owned(), "00".to_owned()))
                .collect(),
        };
        fs::write(
            temp.path().join(crate::runtimes::SHADER_MANIFEST_NAME),
            serde_json::to_string(&manifest).unwrap(),
        )
        .unwrap();
        // Case differs from the manifest on purpose; gamma.dxil is missing.
        fs::write(dir.join("ALPHA.DXIL"), b"vodka").unwrap();
        fs::write(dir.join("beta.dxil"), b"vodka").unwrap();
        let mut cfg = Config::default();
        cfg.paths.shader_replace = dir.clone();

        let audit = audit_shader_replace(&dir);
        assert!(audit.expected_from_manifest);
        assert!(audit.foreign_files.is_empty(), "{:?}", audit.foreign_files);
        assert_eq!(audit.missing_files, vec!["gamma.dxil".to_owned()]);
        assert_eq!(audit.expected_files, 3);
        let incomplete = check_shader_replace(&cfg, temp.path());
        // The synced pack's own list is authoritative: an incomplete pack is Bad.
        assert_eq!(incomplete.status, Status::Bad);
        assert!(
            incomplete.detail.contains("Incomplete: 1 of 3"),
            "{}",
            incomplete.detail
        );

        fs::write(dir.join("gamma.dxil"), b"vodka").unwrap();
        assert_eq!(check_shader_replace(&cfg, temp.path()).status, Status::Ok);
    }

    #[test]
    fn custom_shader_folder_beside_default_manifest_is_ok_and_checks_marker_and_abi() {
        let temp = tempfile::tempdir().unwrap();
        let default_dir = temp.path().join("shader-replace");
        let custom_dir = temp.path().join("081");
        fs::create_dir_all(&default_dir).unwrap();
        fs::create_dir_all(&custom_dir).unwrap();
        let manifest = crate::runtimes::ShaderManifest {
            tag: "v0.9.2".into(),
            archive_sha256: "00".into(),
            files: ["d4f7cbbbf181e452.pixel.dxil", "002e93a6cc2aa355.compute.dxil"]
                .into_iter()
                .map(|n| (n.to_owned(), "00".to_owned()))
                .collect(),
        };
        fs::write(
            temp.path().join(crate::runtimes::SHADER_MANIFEST_NAME),
            serde_json::to_string(&manifest).unwrap(),
        )
        .unwrap();
        fs::write(custom_dir.join("002e93a6cc2aa355.compute.dxil"), b"vodka").unwrap();
        // A valid newer shader not present in the legacy v0.6.1 `SHIPPED_SHADERS` list.
        fs::write(custom_dir.join("0aa7934094794dbf.compute.dxil"), b"vodka").unwrap();

        let mut cfg = Config::default();
        cfg.paths.shader_replace = custom_dir.clone();
        assert!(is_custom_shader_replace(&cfg, temp.path()));
        let unchecked = check_shader_replace(&cfg, temp.path());
        assert_eq!(unchecked.status, Status::Warn, "{}", unchecked.detail);
        assert!(unchecked.detail.contains("completeness"), "{}", unchecked.detail);

        // `audit_shader_replace` on `081` must ignore the sibling `shader-pack-manifest.json`.
        assert!(!audit_shader_replace(&custom_dir).expected_from_manifest);

        // A marker is evidence of a foreign pack; cleanup must not erase that evidence.
        fs::write(custom_dir.join(".shader-pack-version"), b"1").unwrap();
        let dirty = check_shader_replace(&cfg, temp.path());
        assert_eq!(dirty.status, Status::Bad);
        assert_eq!(dirty.fix, None);
        assert!(clean_shaders(&cfg, temp.path()).is_err());
        assert!(custom_dir.join(".shader-pack-version").exists());
        assert!(custom_dir.join("002e93a6cc2aa355.compute.dxil").is_file());
        assert!(custom_dir.join("0aa7934094794dbf.compute.dxil").is_file());
        assert_eq!(check_shader_replace(&cfg, temp.path()).status, Status::Bad);
        fs::remove_file(custom_dir.join(".shader-pack-version")).unwrap();

        // Mixed 8-bit producer + 9-bit consumer fails on any folder.
        let make_container = |val: i32| -> Vec<u8> {
            let mut w = (b"BC\xC0\xDE".to_vec(), 0u8, 0u32);
            fn write_bits(w: &mut (Vec<u8>, u8, u32), v: u64, n: u32) {
                for i in 0..n {
                    w.1 |= (((v >> i) & 1) as u8) << w.2;
                    w.2 += 1;
                    if w.2 == 8 {
                        w.0.push(w.1);
                        w.1 = 0;
                        w.2 = 0;
                    }
                }
            }
            fn write_vbr(w: &mut (Vec<u8>, u8, u32), mut v: u64, bw: u32) {
                let cont = 1u64 << (bw - 1);
                let mask = cont - 1;
                loop {
                    let p = v & mask;
                    v >>= bw - 1;
                    if v == 0 {
                        write_bits(w, p, bw);
                        break;
                    }
                    write_bits(w, p | cont, bw);
                }
            }
            fn write_align(w: &mut (Vec<u8>, u8, u32)) {
                if w.2 != 0 {
                    w.0.push(w.1);
                    w.1 = 0;
                    w.2 = 0;
                }
                while !w.0.len().is_multiple_of(4) {
                    w.0.push(0);
                }
            }
            let enter = |w: &mut (Vec<u8>, u8, u32), id: u32| {
                write_bits(w, 1, 2);
                write_vbr(w, u64::from(id), 8);
                write_vbr(w, 2, 4);
                write_align(w);
                let pos = w.0.len();
                w.0.extend_from_slice(&0u32.to_le_bytes());
                pos
            };
            let end = |w: &mut (Vec<u8>, u8, u32), pos: usize| {
                write_bits(w, 0, 2);
                write_align(w);
                let words = ((w.0.len() - (pos + 4)) / 4) as u32;
                w.0[pos..pos + 4].copy_from_slice(&words.to_le_bytes());
            };
            let m = enter(&mut w, 8);
            let c = enter(&mut w, 11);
            write_bits(&mut w, 3, 2);
            write_vbr(&mut w, 4, 6);
            write_vbr(&mut w, 1, 6);
            let enc = if val < 0 {
                ((-i64::from(val) as u64) << 1) | 1
            } else {
                (i64::from(val) as u64) << 1
            };
            write_vbr(&mut w, enc, 6);
            end(&mut w, c);
            end(&mut w, m);
            let bc = w.0;
            let mut dxil = Vec::new();
            dxil.extend_from_slice(&((5u32 << 16) | 0x66).to_le_bytes());
            dxil.extend_from_slice(&(((24 + bc.len()) / 4) as u32).to_le_bytes());
            dxil.extend_from_slice(b"DXIL");
            dxil.extend_from_slice(&0x16u32.to_le_bytes());
            dxil.extend_from_slice(&16u32.to_le_bytes());
            dxil.extend_from_slice(&(bc.len() as u32).to_le_bytes());
            dxil.extend_from_slice(&bc);
            let total = 36 + 8 + dxil.len();
            let mut out = Vec::with_capacity(total);
            out.extend_from_slice(b"DXBC");
            out.extend_from_slice(&[0u8; 16]);
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&(total as u32).to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&36u32.to_le_bytes());
            out.extend_from_slice(b"DXIL");
            out.extend_from_slice(&(dxil.len() as u32).to_le_bytes());
            out.extend_from_slice(&dxil);
            out
        };
        fs::write(
            custom_dir.join(crate::runtimes::SHADOW_TILE_PRODUCER_FILE),
            make_container(-131_072),
        )
        .unwrap();
        fs::write(
            custom_dir.join(crate::runtimes::SHADOW_TILE_CASCADES_FILE),
            make_container(4080),
        )
        .unwrap();
        let mixed = check_shader_replace(&cfg, temp.path());
        assert_eq!(mixed.status, Status::Bad);
        assert!(mixed.detail.contains("Mixed 8-bit and 9-bit"), "{}", mixed.detail);
    }

    #[test]
    fn custom_shader_folder_checks_its_own_manifest_for_missing_files() {
        let temp = tempfile::tempdir().unwrap();
        let parent = temp.path().join("custom");
        let dir = parent.join("shader-replace");
        fs::create_dir_all(&dir).unwrap();
        let manifest = crate::runtimes::ShaderManifest {
            tag: "v0.9.2".into(),
            archive_sha256: "00".into(),
            files: ["002e93a6cc2aa355.compute.dxil", "d4f7cbbbf181e452.pixel.dxil"]
                .into_iter()
                .map(|name| (name.to_owned(), "00".to_owned()))
                .collect(),
        };
        fs::write(
            parent.join(crate::runtimes::SHADER_MANIFEST_NAME),
            serde_json::to_string(&manifest).unwrap(),
        )
        .unwrap();
        fs::write(dir.join("002e93a6cc2aa355.compute.dxil"), b"vodka").unwrap();
        let mut cfg = Config::default();
        cfg.paths.shader_replace = dir;
        let check = check_shader_replace(&cfg, temp.path());
        assert_eq!(check.status, Status::Bad, "{}", check.detail);
        assert!(check.detail.contains("missing"), "{}", check.detail);
    }
}
