//! The title's half of raw reflections for Ray Reconstruction (`larp_gpu::rr::raw`:
//! `LARP_RR_RAW`, experimental, off by default), build 1.0.2.1 only: its ray-traced reflections
//! run at the full grid with their history and spatial filters off, so the network is given
//! them as they were traced. `settings::held` keeps their quality at Ultra for it.
//! Ported from larp-more-better v0.8.1 (GPL-3.0; raw reflections by Beer).
//!
//! [`PATCHES`] holds the nine places of the title's image that are changed, and says what each
//! change does. `larp_gpu::rr::raw` counts on all of them, so it is all or none: every place is
//! compared before any is written, and a write that fails has those before it put back.
//!
//! `LARP_TITLE_DENOISERS` changes three of the nine to the same bytes (`larp_game`'s
//! `KnownBuild`), just before this runs. A place that already holds the bytes wanted is done:
//! it is not written, nor put back.

use larp_game::CodePatch;
use larp_loader::DetourError;

/// BLAKE3 of build 1.0.2.1's image, the only build the offsets below describe.
const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// In a level's row of the ray-tracing quality table (+0x6b4d760, 0x100 bytes a row), at +0x20:
/// how many times the grid of each of the three reflection layers is halved.
const HALF_GRID: &[u8] = &[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0];
const FULL_GRID: &[u8] = &[0; 12];

/// The bytes of `N` vectors of `[from, to, from, from]`.
const fn ramps<const N: usize, const BYTES: usize>(ramps: [[f32; 2]; N]) -> [u8; BYTES] {
    assert!(BYTES == N * 16);
    let mut bytes = [0; BYTES];
    let mut at = 0;
    while at < BYTES {
        let lane = at / 4 % 4;
        let value = ramps[at / 16][if lane == 1 { 1 } else { 0 }].to_le_bytes();
        bytes[at] = value[at % 4];
        at += 1;
    }
    bytes
}

/// Ranges with no length, which the title's shaders divide by.
const EMPTY: [f32; 2] = [1.0, 1.0];
/// High's ranges of roughness and of what it is mapped by.
const ROUGHNESS: [f32; 2] = [1.0, 2.0];
const MAPPED: [f32; 2] = [0.0, 0.25];

/// The bytes the title has at each place and those wanted, checked against the image: whole
/// instructions (the grids are data), with no relocation on any of them.
const PATCHES: [CodePatch; 9] = [
    // `seta [+0x6b4df58]` -> `mov byte [+0x6b4df58], 0`: the reflections are not scaled up from
    // a half grid. The operand is relative to the instruction's end, which stays where it was.
    CodePatch {
        name: "upscale_store",
        rva: 0x15e_b674,
        expect: &[0x0f, 0x97, 0x05, 0xdd, 0x28, 0x56, 0x05],
        write: &[0xc6, 0x05, 0xdd, 0x28, 0x56, 0x05, 0x00],
    },
    // `mov ecx, [rbp+138h]` -> `mov ecx, 0 ; nop`: no passes of the spatial filter (the count
    // goes to +0x6b4e030 from here). Not upstream's `xor ecx, ecx`, which changes the flags: the
    // `jne` at +0x1eed744 still needs those of the `cmp` at +0x1eed679, whether the buffer at
    // +0x876e9b0 is there. Without them it is made again at every reset of the reflections, and
    // the one before is lost.
    CodePatch {
        name: "spatial_store",
        rva: 0x1ee_d726,
        expect: &[0x8b, 0x8d, 0x38, 0x01, 0x00, 0x00],
        write: &[0xb9, 0x00, 0x00, 0x00, 0x00, 0x90],
    },
    // `je` -> `nop`, after the test for a camera cut (+0x6b4e038): every frame is taken for one,
    // so none has a history.
    CodePatch {
        name: "cut_each_frame",
        rva: 0x22_af09,
        expect: &[0x0f, 0x84, 0x03, 0x01, 0x00, 0x00],
        write: &[0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00],
    },
    // The full grid at the levels below Ultra, whose row has it already.
    CodePatch {
        name: "grid_low",
        rva: 0x6b4_d780,
        expect: HALF_GRID,
        write: FULL_GRID,
    },
    CodePatch {
        name: "grid_medium",
        rva: 0x6b4_d880,
        expect: HALF_GRID,
        write: FULL_GRID,
    },
    CodePatch {
        name: "grid_high",
        rva: 0x6b4_d980,
        expect: HALF_GRID,
        write: FULL_GRID,
    },
    // Ultra's row, at +0x60: its two ranges of roughness and three of the mapping have no length,
    // and dividing by that makes reflections that are no number. High's in their place.
    CodePatch {
        name: "ultra_ranges",
        rva: 0x6b4_dac0,
        expect: &ramps::<5, 80>([EMPTY; 5]),
        write: &ramps::<5, 80>([ROUGHNESS, ROUGHNESS, MAPPED, MAPPED, MAPPED]),
    },
    // The same ranges of roughness as they are in use, before a row is first taken.
    CodePatch {
        name: "ranges_in_use",
        rva: 0x6b4_df70,
        expect: &ramps::<3, 48>([EMPTY; 3]),
        write: &ramps::<3, 48>([ROUGHNESS; 3]),
    },
    // `setae al` -> `mov al, 0 ; nop`: the variation of the tracing that takes reflections from
    // the screen is never chosen.
    CodePatch {
        name: "no_screen_space",
        rva: 0x359_2879,
        expect: &[0x0f, 0x93, 0xc0],
        write: &[0xb0, 0x00, 0x90],
    },
];

/// The patches still to be written, once every place is compared: each holds the title's bytes
/// or, already, those wanted.
///
/// # Safety
/// `size` bytes are mapped and readable at `base`.
unsafe fn checks(base: usize, size: usize) -> Result<Vec<&'static CodePatch>, String> {
    let mut to_write = Vec::new();
    for p in &PATCHES {
        let inside = p.rva + p.expect.len() <= size;
        // SAFETY: inside the mapped image (checked against its size).
        let found = inside.then(|| unsafe {
            std::slice::from_raw_parts((base + p.rva) as *const u8, p.expect.len())
        });
        if found == Some(p.expect) {
            to_write.push(p);
        } else if found != Some(p.write) {
            tracing::warn!(
                "raw reflections: {} at title+{:#x} is {found:02x?}, expected {:02x?}",
                p.name,
                p.rva,
                p.expect
            );
            return Err(format!(
                "the game's code is not as expected ({} at title+{:#x})",
                p.name, p.rva
            ));
        }
    }
    Ok(to_write)
}

/// Has `write` (a place, the bytes there, those wanted) write `to_write`, all or none.
fn place(
    to_write: &[&CodePatch],
    mut write: impl FnMut(usize, &[u8], &[u8]) -> Result<(), DetourError>,
) -> Result<(), String> {
    for (n, p) in to_write.iter().enumerate() {
        let Err(e) = write(p.rva, p.expect, p.write) else {
            continue;
        };
        let mut why = format!(
            "the game's code could not be changed ({} at title+{:#x}: {e})",
            p.name, p.rva
        );
        for p in to_write[..n].iter().rev() {
            // The title starts all the same, so what stays changed is named.
            if let Err(e) = write(p.rva, p.write, p.expect) {
                why += &format!("; {} at title+{:#x} stays changed: {e}", p.name, p.rva);
            }
        }
        return Err(why);
    }
    Ok(())
}

/// Whether this is the build the patches are for (BLAKE3 `blake3_hex`), or why it gets none.
pub fn known_build(blake3_hex: &str) -> Result<(), String> {
    if blake3_hex.eq_ignore_ascii_case(RETAIL_BUILD) {
        Ok(())
    } else {
        Err("not for this game build (1.0.2.1 only)".to_owned())
    }
}

/// Changes the title's image (BLAKE3 `blake3_hex`, `size` bytes at `base`) for raw reflections,
/// or leaves it as it is and says why.
///
/// # Safety
/// `base` is the mapped title image of `size` bytes; no title thread runs yet.
pub unsafe fn install(blake3_hex: &str, base: usize, size: usize) -> Result<(), String> {
    known_build(blake3_hex)?;
    // SAFETY: the caller's image.
    let to_write = unsafe { checks(base, size) }?;
    // SAFETY: places of the image that `checks` has just compared, each replacement as long as
    // the whole instructions (or the data) it replaces; no title thread runs yet.
    place(&to_write, |at, old, new| unsafe {
        larp_loader::patch(base + at, old, new)
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ,
        PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
    };

    use super::*;

    const PAGE: usize = 0x1000;
    /// Places from here on are data.
    const DATA: usize = 0x6b4_0000;
    /// Up to the end of the last place's page.
    const SIZE: usize = 0x6b4_e000;

    /// As much of an image as the patches reach, with only the pages they are on: the title's
    /// bytes at each place and 0xcc around them, code that cannot be written and data that can.
    struct Image(usize);

    impl Image {
        fn new() -> Image {
            // SAFETY: memory of ours, written before it is protected.
            unsafe {
                let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS);
                assert!(!base.is_null());
                let image = Image(base as usize);
                for page in pages() {
                    let at = (image.0 + page) as *const _;
                    let page = VirtualAlloc(at, PAGE, MEM_COMMIT, PAGE_READWRITE).cast::<u8>();
                    assert!(!page.is_null());
                    page.write_bytes(0xcc, PAGE);
                }
                for p in &PATCHES {
                    let at = (image.0 + p.rva) as *mut u8;
                    at.copy_from_nonoverlapping(p.expect.as_ptr(), p.expect.len());
                }
                for p in PATCHES.iter().filter(|p| p.rva < DATA) {
                    let mut was = 0;
                    let at = (image.0 + p.rva) as *const _;
                    assert_ne!(VirtualProtect(at, 1, PAGE_EXECUTE_READ, &mut was), 0);
                }
                image
            }
        }

        fn at(&self, rva: usize, len: usize) -> &[u8] {
            // SAFETY: on one of the pages made above.
            unsafe { std::slice::from_raw_parts((self.0 + rva) as *const u8, len) }
        }

        fn set(&self, rva: usize, new: &[u8]) {
            let old = self.at(rva, new.len()).to_vec();
            self.write(rva, &old, new).unwrap();
        }

        fn write(&self, rva: usize, old: &[u8], new: &[u8]) -> Result<(), DetourError> {
            // SAFETY: on one of the pages made above, which no thread runs.
            unsafe { larp_loader::patch(self.0 + rva, old, new) }
        }

        /// What is on each page, and how it is protected.
        fn all(&self) -> BTreeMap<usize, (Vec<u8>, u32)> {
            let of = |page: usize| {
                // SAFETY: plain data, filled by the query of a page of ours.
                let protect = unsafe {
                    let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
                    let len = size_of_val(&info);
                    assert_ne!(VirtualQuery((self.0 + page) as *const _, &mut info, len), 0);
                    info.Protect
                };
                (page, (self.at(page, PAGE).to_vec(), protect))
            };
            pages().map(of).collect()
        }

        fn checks(&self) -> Result<Vec<&'static CodePatch>, String> {
            // SAFETY: every place is on a page made above.
            unsafe { checks(self.0, SIZE) }
        }

        fn install(&self) -> Result<(), String> {
            // SAFETY: as above, and no thread runs them.
            unsafe { install(RETAIL_BUILD, self.0, SIZE) }
        }
    }

    impl Drop for Image {
        fn drop(&mut self) {
            // SAFETY: the reservation made above.
            unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
        }
    }

    fn pages() -> impl Iterator<Item = usize> {
        PATCHES.iter().map(|p| p.rva / PAGE * PAGE)
    }

    /// The patches of `LARP_TITLE_DENOISERS=0` that touch a place of ours, each with ours.
    fn shared() -> Vec<(&'static CodePatch, &'static CodePatch)> {
        let build = larp_game::identify(RETAIL_BUILD).unwrap();
        let theirs = build
            .denoiser_filters
            .iter()
            .chain(build.denoiser_histories);
        theirs
            .flat_map(|t| {
                PATCHES
                    .iter()
                    .filter(|p| overlap(t, p))
                    .map(move |p| (t, p))
            })
            .collect()
    }

    fn overlap(a: &CodePatch, b: &CodePatch) -> bool {
        a.rva < b.rva + b.expect.len() && b.rva < a.rva + a.expect.len()
    }

    #[test]
    fn every_place_is_changed_and_nothing_else() {
        let image = Image::new();
        let mut wanted = image.all();
        for p in &PATCHES {
            let page = &mut wanted.get_mut(&(p.rva / PAGE * PAGE)).unwrap().0;
            page[p.rva % PAGE..][..p.write.len()].copy_from_slice(p.write);
        }
        assert_eq!(image.install(), Ok(()));
        assert!(image.all() == wanted);
        // Done already: nothing is left to write.
        assert_eq!(image.checks().map(|left| left.len()), Ok(0));
        assert_eq!(image.install(), Ok(()));
        assert!(image.all() == wanted);
    }

    #[test]
    fn one_byte_that_differs_leaves_every_place_as_it_was() {
        for p in &PATCHES {
            for n in 0..p.expect.len() {
                let image = Image::new();
                image.set(p.rva + n, &[p.expect[n] ^ 0x80]);
                let before = image.all();
                let why = image.install().unwrap_err();
                assert!(why.contains(p.name), "{} byte {n}: {why}", p.name);
                assert!(image.all() == before, "{} byte {n}", p.name);
            }
        }
    }

    #[test]
    fn a_failed_write_puts_back_those_before_it() {
        for n in 0..PATCHES.len() {
            let image = Image::new();
            let before = image.all();
            let mut writes = 0;
            let why = place(&image.checks().unwrap(), |rva, old, new| {
                writes += 1;
                if writes == n + 1 {
                    Err(DetourError::Protect(rva))
                } else {
                    image.write(rva, old, new)
                }
            })
            .unwrap_err();
            assert!(
                why.contains(PATCHES[n].name) && !why.contains("stays changed"),
                "{why}"
            );
            assert_eq!(writes, n + 1 + n);
            assert!(image.all() == before, "write {n} failed");
        }
    }

    #[test]
    fn a_place_that_cannot_be_put_back_is_named() {
        let mut writes = 0;
        let why = place(&PATCHES.each_ref(), |rva, _, _| {
            writes += 1;
            // The third write and, of the two before it, the first one's way back.
            if writes == 3 || writes == 5 {
                Err(DetourError::Protect(rva))
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert_eq!(writes, 5);
        let (failed, stays) = why.split_once("; ").unwrap();
        assert!(failed.contains("cut_each_frame"), "{why}");
        assert!(
            stays.starts_with("upscale_store at title+0x15eb674 stays changed"),
            "{why}"
        );
        assert!(!why.contains("spatial_store"), "{why}");
    }

    #[test]
    fn places_the_denoiser_switch_changed_are_left_alone() {
        let shared = shared();
        // Both tables have the same bytes for them: else one switch would refuse the other.
        for (theirs, ours) in &shared {
            assert_eq!(theirs.rva, ours.rva, "{}", theirs.name);
            assert_eq!(
                (theirs.expect, theirs.write),
                (ours.expect, ours.write),
                "{}",
                ours.name
            );
        }
        let names: Vec<_> = shared.iter().map(|(_, ours)| ours.name).collect();
        assert_eq!(names, ["upscale_store", "spatial_store", "cut_each_frame"]);

        let changed = || {
            let image = Image::new();
            for (theirs, _) in &shared {
                image
                    .write(theirs.rva, theirs.expect, theirs.write)
                    .unwrap();
            }
            image
        };
        let image = changed();
        let left = image.checks().unwrap();
        assert_eq!(left.len(), PATCHES.len() - shared.len());
        assert!(left.iter().all(|p| !names.contains(&p.name)));
        assert_eq!(image.install(), Ok(()));
        assert!(
            PATCHES
                .iter()
                .all(|p| image.at(p.rva, p.write.len()) == p.write)
        );

        // Neither does a failed write put them back...
        let image = changed();
        let before = image.all();
        let last = left.last().unwrap().rva;
        let write = |rva, old: &[u8], new: &[u8]| {
            if rva == last {
                Err(DetourError::Protect(rva))
            } else {
                image.write(rva, old, new)
            }
        };
        assert!(place(&image.checks().unwrap(), write).is_err());
        assert!(image.all() == before);
        // ... nor do they let another place's bytes pass.
        image.set(last, &[0xcc]);
        let before = image.all();
        assert!(image.install().is_err());
        assert!(image.all() == before);
    }

    #[test]
    fn another_build_or_too_short_an_image_is_refused() {
        // No memory at 0: nothing is read.
        // SAFETY: refused by the hash alone.
        let why = unsafe { install(&RETAIL_BUILD.replace('b', "c"), 0, 0) }.unwrap_err();
        assert!(why.contains("1.0.2.1"), "{why}");
        assert_eq!(known_build(&RETAIL_BUILD.to_uppercase()), Ok(()));

        let image = Image::new();
        let before = image.all();
        let last = PATCHES.iter().max_by_key(|p| p.rva).unwrap();
        let high = last.rva + last.expect.len();
        // SAFETY: fewer bytes than the image has.
        let why = unsafe { install(RETAIL_BUILD, image.0, high - 1) }.unwrap_err();
        assert!(why.contains(last.name), "{why}");
        assert!(image.all() == before);
    }

    #[test]
    fn replacements_fit_and_places_are_apart() {
        for (n, p) in PATCHES.iter().enumerate() {
            assert!(!p.expect.is_empty(), "{}", p.name);
            assert_eq!(p.expect.len(), p.write.len(), "{}", p.name);
            for other in &PATCHES[..n] {
                assert!(!overlap(p, other), "{} and {}", p.name, other.name);
            }
        }
    }

    #[test]
    fn ultra_gets_ranges_that_can_be_divided_by() {
        let floats = |bytes: &[u8]| -> Vec<f32> {
            bytes.chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
        };
        for name in ["ultra_ranges", "ranges_in_use"] {
            let p = PATCHES.iter().find(|p| p.name == name).unwrap();
            assert!(floats(p.expect).iter().all(|&v| v == 1.0), "{name}");
            for v in floats(p.write).chunks(4) {
                assert!(v[1] > v[0] && v[2] == v[0] && v[3] == v[0], "{name}: {v:?}");
            }
        }
    }

    #[test]
    fn the_upscale_store_still_reaches_its_byte() {
        let p = &PATCHES[0];
        // `0f 97 05 rel32` and `c6 05 rel32 imm8`, both relative to the end of the instruction.
        for operand in [&p.expect[3..7], &p.write[2..6]] {
            let rel = i32::from_le_bytes(operand.try_into().unwrap());
            assert_eq!(p.rva + p.expect.len() + rel as usize, 0x6b4_df58);
        }
    }
}
