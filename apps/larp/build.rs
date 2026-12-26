//! Exports the two data symbols the D3D12 loader reads to pick the Agility
//! SDK's runtime (`src/agility.rs`), and compiles the replacement shaders.
//!
//! The replacement shaders (`shaders/replace/`, its `README.md`) are loaded
//! by the layer from `target/shader-replace/`, compiled. They are compiled
//! here so that no build of the program leaves them out or behind their
//! sources: each `<16 hex>.<stage>.hlsl` into `<16 hex>.<stage>.dxil` when
//! that is missing or older than the source or than any include (`*.hlsli`,
//! `*.h` under `shaders/`); and a `.views` or `.interface` file beside a
//! source is copied beside the output. A file that fails, or is misnamed,
//! fails the build.
//!
//! Those of [`GUARDED`] are built into the program instead (`src/guarded.rs`).
//! They are compiled in `OUT_DIR`, never taken from `target/shader-replace/`:
//! a downloaded pack there has the same names.
//!
//! The compiler is dxc: the one `DXC` names, else on a Windows host the
//! newest of the Windows Kits, else `dxc` on the path. Flags: `-O3` (dxc's
//! default, stated); validation on, which also writes the container's hash
//! (native D3D12 refuses a container without one outside developer mode);
//! `-Qstrip_reflect` drops the reflection part, which no runtime reads.
//!
//! The script runs again when anything under `shaders/` changes, and when
//! the output folder does: a compiled file taken out of it (to see a fault
//! go with a replacement) is put back by the next build. A build that
//! wrote into that folder is therefore followed by one more run of the
//! script, which writes nothing.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKPath,DATA");
    }
    replacements();
    guarded();
    build_id();
}

/// Embeds `VODKA_BUILD_ID` (set by `scripts/build-release.ps1` to the commit
/// and a per-build nonce; `dev` otherwise) as `BUILD_ID` in `main.rs`. The
/// release script looks for that exact text in the executable it packages,
/// so it cannot ship an executable left over from an earlier build.
fn build_id() {
    println!("cargo:rerun-if-env-changed=VODKA_BUILD_ID");
    let id = std::env::var("VODKA_BUILD_ID").ok().filter(|v| !v.is_empty());
    println!("cargo:rustc-env=VODKA_BUILD_ID={}", id.as_deref().unwrap_or("dev"));
}

/// A replacement's stage names and dxc's target profiles.
const STAGES: [(&str, &str); 4] = [("compute", "cs_6_6"), ("pixel", "ps_6_6"), ("vertex", "vs_6_6"), ("mesh", "ms_6_6")];

/// The target profile of a file named `<16 hex>.<stage>` (without its
/// extension); `None` for any other name.
fn profile(name: &str) -> Option<&'static str> {
    let (hash, stage) = name.split_once('.')?;
    if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
        return None;
    }
    STAGES.iter().find(|(s, _)| *s == stage).map(|(_, p)| *p)
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// The newest include under `dir`, by modification time.
fn newest_include(dir: &Path, newest: &mut Option<SystemTime>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            newest_include(&path, newest);
        } else if matches!(path.extension().and_then(|e| e.to_str()), Some("hlsli" | "h")) {
            *newest = (*newest).max(modified(&path));
        }
    }
}

fn dxc() -> PathBuf {
    if let Some(named) = std::env::var_os("DXC").filter(|d| !d.is_empty()) {
        return named.into();
    }
    #[cfg(windows)]
    {
        let kits = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
        let mut found: Vec<PathBuf> = std::fs::read_dir(kits)
            .into_iter()
            .flatten()
            .flatten()
            .map(|version| version.path().join("x64").join("dxc.exe"))
            .filter(|exe| exe.is_file())
            .collect();
        found.sort();
        if let Some(newest) = found.pop() {
            return newest;
        }
    }
    "dxc".into()
}

/// One file compiled; written beside the output and renamed, so a reader
/// never sees half a file, and on failure the old output stays.
fn compile(dxc: &Path, from: &Path, to: &Path, profile: &str, defines: &[&str]) -> Result<(), String> {
    let part = to.with_extension("dxil.part");
    let mut cmd = Command::new(dxc);
    cmd.args(["-nologo", "-T", profile, "-E", "main", "-HV", "2021", "-O3", "-Qstrip_reflect"]);
    for def in defines {
        cmd.arg(format!("-D{def}"));
    }
    let run = cmd
        .arg(from)
        .arg("-Fo")
        .arg(&part)
        .output()
        .map_err(|e| format!("dxc ({}) did not start: {e}; name the compiler in DXC", dxc.display()))?;
    if !run.status.success() {
        return Err(format!("{}:\n{}", from.display(), String::from_utf8_lossy(&run.stderr)));
    }
    std::fs::rename(&part, to).map_err(|e| format!("{}: {e}", to.display()))
}

/// The replacements built into the program (`src/guarded.rs`), by hash; all compute.
const GUARDED: [&str; 13] = [
    "02737aba304c298a",
    "306e8053bb5c7b83",
    "3592426e3e9142d8",
    "36f04a4ed0ad1d9b",
    "3adb6fc86da11a5b",
    "3d121c93c7f9a057",
    "9ac4b1d124bf5473",
    "a1b20bc47e3c9597",
    "a74a0746279f960d",
    "aeb93e0888250bd3",
    "b58eb3ca6ee46427",
    "be59cd593738e557",
    "f22a76fcb967ee59",
];

/// Optimized strand-physics compute shaders built into the program (`src/guarded.rs`).
const STRAND_SIM: [&str; 4] = [
    "4115dd63f99a09d7",
    "1ea7e2dbf731c8dc",
    "4a05640ec16718ad",
    "889d32cc4e668148",
];

/// Native SM 6.6 compute, pixel, and zero-GS rectangle vertex replacements built into the
/// program for AMD Radeon adapters (`src/guarded.rs`).
const RDNA_OPT: [(&str, &str); 11] = [
    ("2dc364df5d3278b8", "compute"),
    ("34fb51b8a0312e82", "compute"),
    ("f0c91b4d2578f5bf", "compute"),
    ("940c2635dc1312f4", "compute"),
    ("456f02b52910aabc", "pixel"),
    ("2d0cace65bc05bb2", "pixel"),
    ("e732a8b4bea4c0dd", "vertex"),
    ("25ebc92075b62822", "vertex"),
    ("1d7b30217b395cd8", "vertex"),
    ("23f70fe3863757dc", "vertex"),
    ("72c739b61097456d", "vertex"),
];

/// Compiles [`GUARDED`], [`STRAND_SIM`], and [`RDNA_OPT`] into `OUT_DIR`, several at a time, and writes the tables that include them.
fn guarded() {
    let manifest = std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR");
    let sources = PathBuf::from(manifest).join("..").join("..").join("shaders").join("replace");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    let dxc = dxc();
    let mut include = None;
    newest_include(&sources, &mut include);
    let all: Vec<(&str, &str)> = GUARDED
        .iter()
        .chain(STRAND_SIM.iter())
        .map(|&hash| (hash, "compute"))
        .chain(RDNA_OPT.iter().copied())
        .collect();
    let jobs = std::env::var("NUM_JOBS").ok().and_then(|n| n.parse().ok()).unwrap_or(1usize).clamp(1, all.len());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let failed = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| {
                while let Some(&(hash, stage)) = all.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                    let from = sources.join(format!("{hash}.{stage}.hlsl"));
                    let to = out.join(format!("{hash}.{stage}.dxil"));
                    if modified(&to).is_some_and(|made| Some(made) >= modified(&from) && Some(made) >= include) {
                        continue;
                    }
                    let target = profile(&format!("{hash}.{stage}")).expect("known built-in shader stage");
                    if let Err(e) = compile(&dxc, &from, &to, target, &[]) {
                        failed.lock().unwrap().push(e);
                    }
                }
            });
        }
    });
    let failed = failed.into_inner().unwrap();
    assert!(failed.is_empty(), "built-in replacement shaders:\n{}", failed.join("\n"));
    let wide_from = sources.join("a1b20bc47e3c9597.compute.hlsl");
    let wide_to = out.join("a1b20bc47e3c9597.wide.compute.dxil");
    if !modified(&wide_to).is_some_and(|made| Some(made) >= modified(&wide_from) && Some(made) >= include) {
        compile(&dxc, &wide_from, &wide_to, "cs_6_6", &["WIDE_SHADOW_TILES=1"])
            .unwrap_or_else(|e| panic!("built-in replacement shaders:\n{e}"));
    }
    let mut table = String::from("const GUARDED: &[(&str, &[u8], &str)] = &[\n");
    for hash in GUARDED {
        let dxil = out.join(format!("{hash}.compute.dxil"));
        let views = sources.join(format!("{hash}.compute.views"));
        table += &format!("    (\"{hash}.compute\", include_bytes!({dxil:?}), include_str!({views:?})),\n");
    }
    let wide_views = sources.join("a1b20bc47e3c9597.compute.views");
    table += &format!(
        "];\nconst A1B20BC4_WIDE: (&str, &[u8], &str) = (\"a1b20bc47e3c9597.compute\", include_bytes!({wide_to:?}), include_str!({wide_views:?}));\nconst STRAND_SIM: &[(&str, &[u8], &str)] = &[\n"
    );
    for hash in STRAND_SIM {
        let dxil = out.join(format!("{hash}.compute.dxil"));
        table += &format!("    (\"{hash}.compute\", include_bytes!({dxil:?}), \"\"),\n");
    }
    table += "];\nconst RDNA_OPT: &[(&str, &[u8], &str)] = &[\n";
    for (hash, stage) in RDNA_OPT {
        let dxil = out.join(format!("{hash}.{stage}.dxil"));
        table += &format!("    (\"{hash}.{stage}\", include_bytes!({dxil:?}), \"\"),\n");
    }
    table += "];\n";
    std::fs::write(out.join("guarded.rs"), table).expect("write guarded.rs");
}

fn replacements() {
    // Read when the script runs, not with env!(): cargo reuses a build script compiled in another worktree that
    // shares the target folder, and env!() would still name that worktree (a release build then looked for
    // third-party sources in a deleted one).
    let manifest = std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR");
    let repo = PathBuf::from(manifest).join("..").join("..");
    let shaders = repo.join("shaders");
    let sources = shaders.join("replace");
    let out = repo.join("target").join("shader-replace");
    println!("cargo:rerun-if-changed={}", shaders.display());
    println!("cargo:rerun-if-changed={}", out.display());
    println!("cargo:rerun-if-env-changed=DXC");
    let Ok(entries) = std::fs::read_dir(&sources) else {
        return;
    };
    let mut files: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    files.sort();
    std::fs::create_dir_all(&out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    // Debug, release and cross-target builds share this output, even with
    // separate Cargo target directories. Serialize the freshness check and
    // publication so another build cannot rename the same DXC staging file.
    let guard = std::fs::File::options().create(true).truncate(false).read(true).write(true)
        .open(repo.join("target").join("shader-replace.lock"))
        .expect("open shader replacement build lock");
    guard.lock().expect("lock shader replacement outputs");
    let mut include = None;
    newest_include(&shaders, &mut include);
    let mut compiler: Option<PathBuf> = None;
    let mut failed: Vec<String> = Vec::new();
    for path in &files {
        let (Some(name), Some(kind)) =
            (path.file_stem().and_then(|s| s.to_str()), path.extension().and_then(|e| e.to_str()))
        else {
            continue;
        };
        if !matches!(kind, "hlsl" | "views" | "interface") {
            continue;
        }
        let Some(profile) = profile(name) else {
            failed.push(format!("{}: not named <16 hex digits>.<compute|pixel|vertex|mesh>.{kind}", path.display()));
            continue;
        };
        if GUARDED.iter().chain(STRAND_SIM.iter()).any(|hash| name.strip_prefix(hash) == Some(".compute"))
            || RDNA_OPT.iter().any(|(hash, stage)| name == format!("{hash}.{stage}"))
        {
            continue;
        }
        let from = modified(path);
        if kind != "hlsl" {
            let to = out.join(format!("{name}.{kind}"));
            if modified(&to) < from
                && let Err(e) = std::fs::copy(path, &to)
            {
                failed.push(format!("{}: {e}", to.display()));
            }
            continue;
        }
        let to = out.join(format!("{name}.dxil"));
        if modified(&to).is_some_and(|made| Some(made) >= from && Some(made) >= include) {
            continue;
        }
        if let Err(e) = compile(compiler.get_or_insert_with(dxc), path, &to, profile, &[]) {
            failed.push(e);
        }
    }
    assert!(failed.is_empty(), "replacement shaders:\n{}", failed.join("\n"));
}
