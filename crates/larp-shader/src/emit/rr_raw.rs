//! What [`crate::emit::by_hash::rr_raw`] changes in the title's reflection programs, at the
//! instructions it names. Every site must be met: a program whose sites are not all found is
//! refused rather than run half changed. Ported from larp-more-better v0.8.1 (GPL-3.0).

use super::*;
use crate::emit::by_hash::rr_raw::*;

/// The sites of the program being lowered met so far.
#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct Sites {
    /// The program, or 0 where nothing changes.
    hash: u64,
    seen: u8,
}

#[cfg(test)]
thread_local! {
    /// Sites left as the title has them.
    static RESTORE: std::cell::Cell<&'static [usize]> = const { std::cell::Cell::new(&[]) };
}

impl Sites {
    pub(super) fn current() -> Self {
        let hash = crate::emit::by_hash::current_hash();
        Self { hash: if applies(hash) { hash } else { 0 }, seen: 0 }
    }

    fn at(&self, _inst: &Inst) -> bool {
        #[cfg(test)]
        if RESTORE.get().contains(&_inst.machine.offset) {
            return false;
        }
        self.hash != 0
    }

    pub(super) fn verify(&self) -> Result<(), Stop> {
        #[cfg(test)]
        if !RESTORE.get().is_empty() && self.seen == 0 {
            return Ok(());
        }
        let all = match self.hash {
            MATERIAL => 0xff,
            OPAQUE => 7,
            WATER | WATER_SSR => 3,
            CULL => 1,
            _ => 0,
        };
        if self.seen == all { Ok(()) } else { Err(unsupported(0, "a missing raw reflection instruction")) }
    }
}

impl Lower<'_> {
    fn raw_inst(&self, at: usize) -> Option<&Inst> {
        self.x.p.blocks.iter().flat_map(|b| &b.insts).find(|i| i.machine.offset == at)
    }

    /// What the instruction at `at` reads from `reg`.
    fn raw_read(&mut self, at: usize, reg: Reg) -> Result<V, Why> {
        let value = self.raw_inst(at).and_then(|i| i.read(reg)).ok_or("a raw reflection operand")?;
        self.i32_of(value)
    }

    /// The dword at `byte` of the constants the one-dword load at `at` reads.
    fn raw_constant(&mut self, at: usize, byte: i32) -> Result<V, Why> {
        let (site, mut load) = self
            .x
            .p
            .blocks
            .iter()
            .enumerate()
            .find_map(|(b, block)| {
                let i = block.insts.iter().position(|i| i.machine.offset == at)?;
                Some(((b, i), block.insts[i].clone()))
            })
            .ok_or("raw reflection constants")?;
        let Fields::Smem { offset, .. } = &mut load.fields else {
            return Err("a raw reflection scalar load");
        };
        *offset = byte;
        let before = self.raw_loaded.replace(Vec::new());
        let result = self.smem(&load, site);
        let taken = std::mem::replace(&mut self.raw_loaded, before).unwrap_or_default();
        result?;
        match taken[..] {
            [word] => Ok(word),
            _ => Err("a raw reflection constant's size"),
        }
    }

    /// The opaque pass's place in the noise table, moved every eighth frame: `r` elsewhere.
    pub(super) fn raw_cycle(&mut self, inst: &Inst, r: V) -> Result<V, Why> {
        if !self.raw.at(inst)
            || self.raw.hash != OPAQUE
            || inst.machine.offset != 0x1930
            || inst.name() != "v_and_or_b32"
        {
            return Ok(r);
        }
        let frame = self.raw_read(0x19dc, Reg::S(56))?;
        self.raw.seen |= 4;
        let c = self.cur;
        let m = &mut self.s.m;
        let (three, seven, mask) = (m.i32(3), m.i32(7), m.i32(127));
        let phase = m.bin(c, Bin::LShr, frame, three);
        let phase = m.bin(c, Bin::And, phase, seven);
        let [sx, sy] = [37, 89].map(|step| m.i32(step));
        let ox = m.bin(c, Bin::Mul, phase, sx);
        let oy = m.bin(c, Bin::Mul, phase, sy);
        let x = m.bin(c, Bin::Add, r, ox);
        let x = m.bin(c, Bin::And, x, mask);
        let y = m.bin(c, Bin::LShr, r, seven);
        let y = m.bin(c, Bin::Add, y, oy);
        let y = m.bin(c, Bin::And, y, mask);
        let y = m.bin(c, Bin::Shl, y, seven);
        Ok(m.bin(c, Bin::Or, y, x))
    }

    /// Two numbers of a water ray's own: the ray's word and index, its group and thread.
    fn raw_water_xy(&mut self, inst: &Inst, table: usize) -> Result<(V, V), Why> {
        let load = self
            .raw_inst(table)
            .filter(|i| i.name() == "buffer_load_format_x")
            .ok_or("the water rays' table")?;
        let vector = |i: &Inst| i.reads.iter().find(|r| matches!(r.0, Reg::V(_))).copied();
        let word = vector(inst).filter(|r| load.writes.contains(r)).ok_or("a water ray's word")?.1;
        let index = vector(load).ok_or("a water ray's index")?.1;
        let (word, index) = (self.i32_of(word)?, self.i32_of(index)?);
        let Val::I32(group) = self.compute_id("groupId.i32", 94, 0) else {
            return Err("a water ray's group");
        };
        let entry = self.s.entry;
        let i32t = self.s.t.i32;
        let thread = self.s.op(entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let c = self.cur;
        let m = &mut self.s.m;
        let (golden, eight) = (m.i32(0x9e37_79b9), m.i32(8));
        let x = m.bin(c, Bin::Mul, word, golden);
        let x = m.bin(c, Bin::Add, x, index);
        let y = m.bin(c, Bin::Shl, group, eight);
        let y = m.bin(c, Bin::Add, y, thread);
        Ok((x, y))
    }

    /// A byte of the title's noise table as white noise (PCG3D of the ray, the frame and the
    /// render frame), 0..256 less a half as the title adds the half back; `r` elsewhere.
    pub(super) fn raw_ray(&mut self, inst: &Inst, r: V) -> Result<V, Why> {
        if !self.raw.at(inst) {
            return Ok(r);
        }
        let Some(pass) = prepass(self.raw.hash) else { return Ok(r) };
        let Some(channel) = pass.cvt.iter().position(|&at| at == inst.machine.offset) else {
            return Ok(r);
        };
        if inst.name() != ["v_cvt_f32_ubyte0", "v_cvt_f32_ubyte1"][channel] {
            return Err("a raw reflection byte conversion");
        }
        let (x, y) = if self.raw.hash == OPAQUE {
            let x = self.raw_read(0x328, Reg::V(10))?;
            let y = self.raw_read(0x328, Reg::V(11))?;
            let attempt = self.raw_read(0x1a90, Reg::S(15))?;
            let c = self.cur;
            let sixteen = self.s.m.i32(16);
            let attempt = self.s.m.bin(c, Bin::Shl, attempt, sixteen);
            (self.s.m.bin(c, Bin::Xor, x, attempt), y)
        } else {
            self.raw_water_xy(inst, pass.table)?
        };
        let frame = self.raw_read(pass.frame.0, Reg::S(pass.frame.1))?;
        let render = self.raw_constant(pass.constants, 0x308)?;
        self.raw.seen |= 1 << channel;
        let c = self.cur;
        let f32t = self.s.t.f32;
        let m = &mut self.s.m;
        let sixteen = m.i32(16);
        let frame = m.bin(c, Bin::Shl, frame, sixteen);
        let z = m.bin(c, Bin::Xor, render, frame);
        let (mul, add) = (m.i32(1_664_525), m.i32(1_013_904_223));
        let mut v = [x, y, z].map(|a| {
            let a = m.bin(c, Bin::Mul, a, mul);
            m.bin(c, Bin::Add, a, add)
        });
        for round in 0..2 {
            for (i, j, k) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] {
                let p = m.bin(c, Bin::Mul, v[j], v[k]);
                v[i] = m.bin(c, Bin::Add, v[i], p);
            }
            if round == 0 {
                v = v.map(|a| {
                    let s = m.bin(c, Bin::LShr, a, sixteen);
                    m.bin(c, Bin::Xor, a, s)
                });
            }
        }
        let eight = m.i32(8);
        let bits = m.bin(c, Bin::LShr, v[channel], eight);
        let u = m.cast(c, Cast::UiToFp, bits, f32t);
        let scale = m.f32((256.0f32 / 16_777_216.0).to_bits());
        let half = m.f32((-0.5f32).to_bits());
        let u = m.bin(c, Bin::Mul, u, scale);
        Ok(m.bin(c, Bin::Add, u, half))
    }

    /// The culling keeps every ray of the three surface layers, and the material pass's
    /// dithered thresholds are always passed; `r` elsewhere.
    pub(super) fn raw_compare(&mut self, inst: &Inst, r: V) -> Result<V, Why> {
        if !self.raw.at(inst) {
            return Ok(r);
        }
        if self.raw.hash == CULL && inst.machine.offset == 0xa4c && inst.name() == "v_cmpx_ne_u32" {
            let layer = self.raw_read(0x38, Reg::S(6))?;
            self.raw.seen |= 1;
            let c = self.cur;
            let m = &mut self.s.m;
            let three = m.i32(3);
            let surface = m.cmp(c, pred::IULT, layer, three);
            let yes = m.bool(true);
            return Ok(m.select(c, surface, yes, r));
        }
        if self.raw.hash == MATERIAL
            && inst.name() == "v_cmp_gt_f32"
            && let Some(site) = DITHER.iter().position(|&at| inst.machine.offset == at)
        {
            let term = self.fsrc(inst, 0)?;
            let one = self.s.m.f32(1.0f32.to_bits());
            self.raw.seen |= 1 << site;
            return Ok(self.s.m.cmp(self.cur, pred::OGE, term, one));
        }
        Ok(r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::{HostShader, rules_for, translate};

    #[test]
    fn nothing_changes_while_off() {
        for hash in RR_RAW {
            let _hash = crate::emit::by_hash::enter_hash(hash);
            assert_eq!(Sites::current(), Sites::default(), "{hash:016x}");
            crate::with_translation_setting(&TEST_ON, true, || assert_eq!(Sites::current().hash, hash));
            assert_eq!(Sites::current(), Sites::default(), "{hash:016x}");
        }
        let _hash = crate::emit::by_hash::enter_hash(1);
        crate::with_translation_setting(&TEST_ON, true, || assert_eq!(Sites::current(), Sites::default()));
    }

    #[test]
    fn a_program_whose_sites_are_not_met_is_refused() {
        for hash in RR_RAW {
            assert!(Sites { hash, seen: 0 }.verify().is_err(), "{hash:016x}");
        }
        assert!(Sites::default().verify().is_ok());
    }

    /// With the title's own programs (`LARP_CORPUS_DXBC_DIR`, files named `<hash>.dxbc`):
    /// each translates changed, under another key, and only at the named sites.
    #[test]
    fn the_titles_programs_change_only_at_the_named_sites() {
        let Some(dir) = std::env::var_os("LARP_CORPUS_DXBC_DIR").map(std::path::PathBuf::from) else {
            eprintln!("skipped: LARP_CORPUS_DXBC_DIR is not set");
            return;
        };
        let sites: [(u64, &'static [usize]); 5] = [
            (OPAQUE, &[0x1930, 0x1ab8, 0x1abc]),
            (WATER, &[0x6e8, 0x6ec]),
            (WATER_SSR, &[0x818, 0x81c]),
            (CULL, &[0xa4c]),
            (MATERIAL, &DITHER),
        ];
        for wave32 in [false, true] {
            crate::with_translation_setting(&TEST_HOST_WAVE32, Some(wave32), || {
                for (hash, offsets) in sites {
                    let bytes = std::fs::read(dir.join(format!("{hash:016x}.dxbc"))).unwrap();
                    let stock = translate(&bytes).unwrap();
                    let key = rules_for(&bytes);
                    let changed = |left: &'static [usize]| {
                        crate::with_translation_setting(&TEST_ON, true, || {
                            assert_ne!(rules_for(&bytes), key, "{hash:016x}");
                            crate::with_translation_setting(&RESTORE, left, || translate(&bytes))
                        })
                    };
                    let same = |s: &HostShader| s.dxil == stock.dxil;
                    assert!(!same(&changed(&[]).unwrap()), "no change in {hash:016x}");
                    assert!(same(&changed(offsets).unwrap()), "another change in {hash:016x}");
                    if offsets.len() > 1 {
                        assert!(changed(&offsets[1..]).is_err(), "a missed site passed in {hash:016x}");
                    }
                    assert_eq!(rules_for(&bytes), key, "{hash:016x}");
                }
            });
        }
    }
}
