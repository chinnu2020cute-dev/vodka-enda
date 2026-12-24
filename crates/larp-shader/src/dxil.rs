//! The DXIL program inside a container's `DXIL` (or `STAT`) part.
//!
//! ```text
//! 0x00  program version u32   (kind << 16 | major << 4 | minor)
//! 0x04  size in dwords u32
//! 0x08  "DXIL"                <- bitcode offset is relative to here
//! 0x0C  dxil version u32
//! 0x10  bitcode offset u32    (16 in standard PC DXIL)
//! 0x14  bitcode size u32
//! ```

use crate::ShaderError;
use crate::dxbc::u32_at;

const LLVM_BITCODE_MAGIC: [u8; 4] = [0x42, 0x43, 0xC0, 0xDE];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderKind {
    Pixel,
    Vertex,
    Geometry,
    Hull,
    Domain,
    Compute,
    Library,
    RayGeneration,
    Intersection,
    AnyHit,
    ClosestHit,
    Miss,
    Callable,
    Mesh,
    Amplification,
    Node,
    Unknown(u16),
}

impl ShaderKind {
    fn from_raw(v: u16) -> Self {
        use ShaderKind::*;
        match v {
            0 => Pixel,
            1 => Vertex,
            2 => Geometry,
            3 => Hull,
            4 => Domain,
            5 => Compute,
            6 => Library,
            7 => RayGeneration,
            8 => Intersection,
            9 => AnyHit,
            10 => ClosestHit,
            11 => Miss,
            12 => Callable,
            13 => Mesh,
            14 => Amplification,
            15 => Node,
            other => Unknown(other),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DxilProgram<'a> {
    pub kind: ShaderKind,
    pub shader_model: (u8, u8),
    pub dxil_version: u32,
    /// LLVM bitcode (starts with `BC C0 DE`).
    pub bitcode: &'a [u8],
    /// Bytes between the bitcode header and the bitcode. Empty on PC.
    pub prefix: &'a [u8],
    /// Bytes after the bitcode, up to the program size. Empty on PC.
    pub trailer: &'a [u8],
}

/// Xbox additions recognised around the bitcode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct XboxExtras {
    /// The prefix starts with an `XDAT` table.
    pub xdat: bool,
    /// The trailer contains an `xbop` blob (compiler options).
    pub xbop: bool,
}

impl<'a> DxilProgram<'a> {
    pub fn parse(part: &'a [u8]) -> Result<Self, ShaderError> {
        let version = u32_at(part, 0)?;
        let size = (u32_at(part, 4)? as usize)
            .checked_mul(4)
            .filter(|&s| s <= part.len() && s >= 24)
            .ok_or(ShaderError::Malformed(
                "program size disagrees with part size",
            ))?;
        let part = &part[..size];
        if part.get(8..12) != Some(b"DXIL") {
            return Err(ShaderError::Malformed("missing DXIL magic"));
        }
        let dxil_version = u32_at(part, 12)?;
        let offset = u32_at(part, 16)?;
        let len = u32_at(part, 20)? as usize;
        let start = 8 + offset as usize;
        let bitcode = part
            .get(start..start + len)
            .ok_or(ShaderError::Malformed("bitcode out of bounds"))?;
        if bitcode.get(0..4) != Some(&LLVM_BITCODE_MAGIC) {
            return Err(ShaderError::Malformed("bitcode lacks LLVM magic"));
        }
        let prefix = part
            .get(24..start)
            .ok_or(ShaderError::Malformed("bitcode offset too small"))?;
        Ok(DxilProgram {
            kind: ShaderKind::from_raw((version >> 16) as u16),
            shader_model: (((version >> 4) & 0xF) as u8, (version & 0xF) as u8),
            dxil_version,
            bitcode,
            prefix,
            trailer: &part[start + len..],
        })
    }

    /// True for a program laid out exactly like PC DXIL.
    pub fn is_standard_layout(&self) -> bool {
        self.prefix.is_empty() && self.trailer.is_empty()
    }

    pub fn xbox_extras(&self) -> XboxExtras {
        XboxExtras {
            xdat: self.prefix.starts_with(b"XDAT"),
            xbop: self.trailer.windows(4).any(|w| w == b"xbop"),
        }
    }
}

/// Returns whether an LLVM 3.7 DXIL bitcode blob defines `target` as a
/// `CST_CODE_INTEGER` constant inside any `CONSTANTS_BLOCK`.
///
/// Matching is type-agnostic (it does not track `CST_CODE_SETTYPE`), so any
/// `CST_CODE_INTEGER` record whose sign-rotated value equals `i64::from(target)`
/// matches. Used to detect the 9-bit vs 8-bit shadow tile-list packing in
/// replacement shader containers without spinning up `dxcompiler`. Malformed
/// or truncated bitstreams return `Err`.
pub fn bitcode_has_i32_const(bitcode: &[u8], target: i32) -> Result<bool, ShaderError> {
    if bitcode.get(0..4) != Some(&LLVM_BITCODE_MAGIC) {
        return Err(ShaderError::Malformed("bitcode lacks LLVM magic"));
    }
    let mut reader = BitReader::new(&bitcode[4..])?;
    let mut blockinfo: std::collections::HashMap<u32, Vec<Vec<AbbrevOp>>> =
        std::collections::HashMap::new();
    let target_i64 = i64::from(target);
    scan_block(&mut reader, 2, u32::MAX, &mut blockinfo, target_i64, 0)
}

const BLOCK_BLOCKINFO: u32 = 0;
const BLOCK_MODULE: u32 = 8;
const BLOCK_CONSTANTS: u32 = 11;
const BLOCK_FUNCTION: u32 = 12;
const BLOCKINFO_CODE_SETBID: u64 = 1;
const CST_CODE_INTEGER: u64 = 4;
const MAX_BLOCK_DEPTH: u32 = 8;

#[derive(Clone, Copy)]
enum AbbrevOp {
    Lit(u64),
    Fixed(u32),
    Vbr(u32),
    Array,
    Char6,
    Blob,
}

struct BitReader<'a> {
    data: &'a [u8],
    bitpos: usize,
    limit: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Result<Self, ShaderError> {
        let limit = data
            .len()
            .checked_mul(8)
            .ok_or(ShaderError::Malformed("bitcode size overflow"))?;
        Ok(Self {
            data,
            bitpos: 0,
            limit,
        })
    }

    fn sub_reader(&self, end_pos: usize) -> Self {
        Self {
            data: self.data,
            bitpos: self.bitpos,
            limit: end_pos,
        }
    }

    fn read(&mut self, bits: u32) -> Result<u64, ShaderError> {
        if bits > 64 {
            return Err(ShaderError::Malformed("bitcode field wider than 64 bits"));
        }
        let end = self
            .bitpos
            .checked_add(bits as usize)
            .filter(|&p| p <= self.limit)
            .ok_or(ShaderError::Malformed("bitcode truncated"))?;
        let mut rem = bits;
        let mut val = 0u64;
        let mut shift = 0u32;
        while rem > 0 {
            let byte_idx = self.bitpos >> 3;
            let byte = *self
                .data
                .get(byte_idx)
                .ok_or(ShaderError::Malformed("bitcode truncated"))?;
            let bit_off = (self.bitpos & 7) as u32;
            let take = rem.min(8 - bit_off);
            let mask = (1u32 << take) - 1;
            let chunk = u64::from((u32::from(byte) >> bit_off) & mask);
            val |= chunk << shift;
            self.bitpos += take as usize;
            shift += take;
            rem -= take;
        }
        debug_assert_eq!(self.bitpos, end);
        Ok(val)
    }

    fn vbr(&mut self, width: u32) -> Result<u64, ShaderError> {
        if !(2..=32).contains(&width) {
            return Err(ShaderError::Malformed("invalid bitcode VBR width"));
        }
        let mut val = 0u64;
        let mut shift = 0u32;
        let cont = 1u64 << (width - 1);
        let mask = cont - 1;
        loop {
            let piece = self.read(width)?;
            let data = piece & mask;
            if shift >= 64 || (data != 0 && data.leading_zeros() < shift) {
                return Err(ShaderError::Malformed("bitcode VBR overflow"));
            }
            val |= data << shift;
            if piece & cont == 0 {
                return Ok(val);
            }
            shift = shift.saturating_add(width - 1);
        }
    }

    fn align32(&mut self) -> Result<(), ShaderError> {
        let rem = self.bitpos & 31;
        if rem != 0 {
            self.bitpos = self
                .bitpos
                .checked_add(32 - rem)
                .filter(|&p| p <= self.limit)
                .ok_or(ShaderError::Malformed("bitcode alignment out of bounds"))?;
        }
        Ok(())
    }
}

fn decode_signed_vbr(v: u64) -> i64 {
    if v & 1 != 0 {
        let mag = v >> 1;
        if mag == 0 {
            i64::MIN
        } else {
            (mag as i64).wrapping_neg()
        }
    } else {
        (v >> 1) as i64
    }
}

fn parse_abbrev(r: &mut BitReader<'_>) -> Result<Vec<AbbrevOp>, ShaderError> {
    let count = usize::try_from(r.vbr(5)?)
        .map_err(|_| ShaderError::Malformed("bitcode abbrev count overflow"))?;
    if count == 0 {
        return Err(ShaderError::Malformed("empty bitcode abbrev"));
    }
    let mut ops = Vec::with_capacity(count.min(64));
    for _ in 0..count {
        if r.read(1)? != 0 {
            ops.push(AbbrevOp::Lit(r.vbr(8)?));
        } else {
            match r.read(3)? {
                1 => {
                    let w = u32::try_from(r.vbr(5)?)
                        .map_err(|_| ShaderError::Malformed("invalid bitcode fixed width"))?;
                    if w > 64 {
                        return Err(ShaderError::Malformed("bitcode field wider than 64 bits"));
                    }
                    ops.push(AbbrevOp::Fixed(w));
                }
                2 => {
                    let w = u32::try_from(r.vbr(5)?)
                        .map_err(|_| ShaderError::Malformed("invalid bitcode VBR width"))?;
                    if !(2..=32).contains(&w) {
                        return Err(ShaderError::Malformed("invalid bitcode VBR width"));
                    }
                    ops.push(AbbrevOp::Vbr(w));
                }
                3 => ops.push(AbbrevOp::Array),
                4 => ops.push(AbbrevOp::Char6),
                5 => ops.push(AbbrevOp::Blob),
                _ => return Err(ShaderError::Malformed("unknown bitcode abbrev encoding")),
            }
        }
    }
    for (i, &op) in ops.iter().enumerate() {
        match op {
            AbbrevOp::Array => {
                if i + 2 != ops.len() {
                    return Err(ShaderError::Malformed("invalid bitcode array abbrev position"));
                }
                if !matches!(
                    ops[i + 1],
                    AbbrevOp::Fixed(1..=64) | AbbrevOp::Vbr(2..=32) | AbbrevOp::Char6
                ) {
                    return Err(ShaderError::Malformed("invalid bitcode array element abbrev"));
                }
            }
            AbbrevOp::Blob => {
                if i + 1 != ops.len() {
                    return Err(ShaderError::Malformed("bitcode blob abbrev must be last"));
                }
            }
            _ => {}
        }
    }
    Ok(ops)
}

fn read_abbrev_op(r: &mut BitReader<'_>, op: AbbrevOp) -> Result<u64, ShaderError> {
    match op {
        AbbrevOp::Lit(v) => Ok(v),
        AbbrevOp::Fixed(w) => r.read(w),
        AbbrevOp::Vbr(w) => r.vbr(w),
        AbbrevOp::Char6 => r.read(6),
        AbbrevOp::Array | AbbrevOp::Blob => {
            Err(ShaderError::Malformed("unexpected nested array/blob op"))
        }
    }
}

fn read_abbrev_record(
    r: &mut BitReader<'_>,
    abbrev: &[AbbrevOp],
) -> Result<(u64, Option<u64>), ShaderError> {
    let mut code = 0u64;
    let mut op1 = None;
    let mut idx = 0usize;
    let mut out_idx = 0usize;
    while idx < abbrev.len() {
        match abbrev[idx] {
            AbbrevOp::Array => {
                let elem = *abbrev
                    .get(idx + 1)
                    .ok_or(ShaderError::Malformed("bitcode array abbrev missing element"))?;
                let count = usize::try_from(r.vbr(6)?)
                    .map_err(|_| ShaderError::Malformed("bitcode array count overflow"))?;
                for _ in 0..count {
                    let v = read_abbrev_op(r, elem)?;
                    if out_idx == 0 {
                        code = v;
                    } else if out_idx == 1 {
                        op1 = Some(v);
                    }
                    out_idx += 1;
                }
                idx += 2;
            }
            AbbrevOp::Blob => {
                let count = usize::try_from(r.vbr(6)?)
                    .map_err(|_| ShaderError::Malformed("bitcode blob size overflow"))?;
                r.align32()?;
                let bits = count
                    .checked_mul(8)
                    .ok_or(ShaderError::Malformed("bitcode blob size overflow"))?;
                r.bitpos = r
                    .bitpos
                    .checked_add(bits)
                    .filter(|&p| p <= r.limit)
                    .ok_or(ShaderError::Malformed("bitcode blob out of bounds"))?;
                r.align32()?;
                idx += 1;
            }
            op => {
                let v = read_abbrev_op(r, op)?;
                if out_idx == 0 {
                    code = v;
                } else if out_idx == 1 {
                    op1 = Some(v);
                }
                out_idx += 1;
                idx += 1;
            }
        }
    }
    Ok((code, op1))
}

fn scan_block(
    r: &mut BitReader<'_>,
    abbrev_width: u32,
    block_id: u32,
    blockinfo: &mut std::collections::HashMap<u32, Vec<Vec<AbbrevOp>>>,
    target: i64,
    depth: u32,
) -> Result<bool, ShaderError> {
    if depth > MAX_BLOCK_DEPTH {
        return Err(ShaderError::Malformed("bitcode block nesting too deep"));
    }
    if abbrev_width == 0 || abbrev_width > 32 {
        return Err(ShaderError::Malformed("invalid bitcode abbrev width"));
    }
    let mut abbrevs = blockinfo.get(&block_id).cloned().unwrap_or_default();
    let mut cur_bi_block = u32::MAX;
    while r.bitpos < r.limit {
        let ab_id = r.read(abbrev_width)?;
        match ab_id {
            0 => {
                r.align32()?;
                return Ok(false);
            }
            1 => {
                let sub_id = u32::try_from(r.vbr(8)?)
                    .map_err(|_| ShaderError::Malformed("bitcode subblock id overflow"))?;
                let sub_width = u32::try_from(r.vbr(4)?)
                    .map_err(|_| ShaderError::Malformed("invalid bitcode abbrev width"))?;
                r.align32()?;
                let sub_words = usize::try_from(r.read(32)?)
                    .map_err(|_| ShaderError::Malformed("bitcode subblock overflow"))?;
                let sub_bits = sub_words
                    .checked_mul(32)
                    .ok_or(ShaderError::Malformed("bitcode subblock overflow"))?;
                let end_pos = r
                    .bitpos
                    .checked_add(sub_bits)
                    .filter(|&p| p <= r.limit)
                    .ok_or(ShaderError::Malformed("bitcode subblock out of bounds"))?;
                if matches!(
                    sub_id,
                    BLOCK_BLOCKINFO | BLOCK_MODULE | BLOCK_CONSTANTS | BLOCK_FUNCTION
                ) {
                    let mut sub = r.sub_reader(end_pos);
                    if scan_block(&mut sub, sub_width, sub_id, blockinfo, target, depth + 1)? {
                        return Ok(true);
                    }
                }
                r.bitpos = end_pos;
            }
            2 => {
                let ab = parse_abbrev(r)?;
                if block_id == BLOCK_BLOCKINFO && cur_bi_block != u32::MAX {
                    blockinfo.entry(cur_bi_block).or_default().push(ab);
                } else {
                    abbrevs.push(ab);
                }
            }
            3 => {
                let code = r.vbr(6)?;
                let nops = usize::try_from(r.vbr(6)?)
                    .map_err(|_| ShaderError::Malformed("bitcode record operand count overflow"))?;
                let mut op0 = None;
                for i in 0..nops {
                    let v = r.vbr(6)?;
                    if i == 0 {
                        op0 = Some(v);
                    }
                }
                if block_id == BLOCK_BLOCKINFO && code == BLOCKINFO_CODE_SETBID {
                    if let Some(id) = op0 {
                        cur_bi_block = u32::try_from(id)
                            .map_err(|_| ShaderError::Malformed("bitcode SETBID overflow"))?;
                    }
                } else if block_id == BLOCK_CONSTANTS
                    && code == CST_CODE_INTEGER
                    && let Some(raw) = op0
                    && decode_signed_vbr(raw) == target
                {
                    return Ok(true);
                }
            }
            id => {
                let ab_idx = usize::try_from(id)
                    .ok()
                    .and_then(|v| v.checked_sub(4))
                    .ok_or(ShaderError::Malformed("invalid bitcode abbrev id"))?;
                let ab = abbrevs
                    .get(ab_idx)
                    .ok_or(ShaderError::Malformed("unknown bitcode abbrev id"))?;
                let (code, op1) = read_abbrev_record(r, ab)?;
                if block_id == BLOCK_CONSTANTS
                    && code == CST_CODE_INTEGER
                    && let Some(raw) = op1
                    && decode_signed_vbr(raw) == target
                {
                    return Ok(true);
                }
            }
        }
    }
    if block_id != u32::MAX {
        return Err(ShaderError::Malformed("unterminated bitcode block"));
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::{AbbrevOp, BitReader, bitcode_has_i32_const};

    struct BitWriter {
        bytes: Vec<u8>,
        cur: u8,
        used: u32,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: b"BC\xC0\xDE".to_vec(),
                cur: 0,
                used: 0,
            }
        }

        fn write(&mut self, val: u64, bits: u32) {
            for i in 0..bits {
                self.cur |= (((val >> i) & 1) as u8) << self.used;
                self.used += 1;
                if self.used == 8 {
                    self.bytes.push(self.cur);
                    self.cur = 0;
                    self.used = 0;
                }
            }
        }

        fn vbr(&mut self, mut val: u64, width: u32) {
            let cont = 1u64 << (width - 1);
            let mask = cont - 1;
            loop {
                let piece = val & mask;
                val >>= width - 1;
                if val == 0 {
                    self.write(piece, width);
                    break;
                }
                self.write(piece | cont, width);
            }
        }

        fn align32(&mut self) {
            if self.used != 0 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.used = 0;
            }
            while !self.bytes.len().is_multiple_of(4) {
                self.bytes.push(0);
            }
        }

        fn enter_subblock(&mut self, id: u32, abbrev_w: u32) -> usize {
            self.enter_subblock_in(2, id, abbrev_w)
        }

        fn enter_subblock_in(&mut self, parent_w: u32, id: u32, abbrev_w: u32) -> usize {
            self.write(1, parent_w);
            self.vbr(u64::from(id), 8);
            self.vbr(u64::from(abbrev_w), 4);
            self.align32();
            let pos = self.bytes.len();
            self.bytes.extend_from_slice(&0u32.to_le_bytes());
            pos
        }

        fn end_block(&mut self, abbrev_w: u32, size_pos: usize) {
            self.write(0, abbrev_w);
            self.align32();
            let words = ((self.bytes.len() - (size_pos + 4)) / 4) as u32;
            self.bytes[size_pos..size_pos + 4].copy_from_slice(&words.to_le_bytes());
        }

        fn define_abbrev(&mut self, abbrev_w: u32, ops: &[AbbrevOp]) {
            self.write(2, abbrev_w);
            self.vbr(ops.len() as u64, 5);
            for &op in ops {
                match op {
                    AbbrevOp::Lit(v) => {
                        self.write(1, 1);
                        self.vbr(v, 8);
                    }
                    AbbrevOp::Fixed(w) => {
                        self.write(0, 1);
                        self.write(1, 3);
                        self.vbr(u64::from(w), 5);
                    }
                    AbbrevOp::Vbr(w) => {
                        self.write(0, 1);
                        self.write(2, 3);
                        self.vbr(u64::from(w), 5);
                    }
                    AbbrevOp::Array => {
                        self.write(0, 1);
                        self.write(3, 3);
                    }
                    AbbrevOp::Char6 => {
                        self.write(0, 1);
                        self.write(4, 3);
                    }
                    AbbrevOp::Blob => {
                        self.write(0, 1);
                        self.write(5, 3);
                    }
                }
            }
        }

        fn unabbrev(&mut self, abbrev_w: u32, code: u64, ops: &[u64]) {
            self.write(3, abbrev_w);
            self.vbr(code, 6);
            self.vbr(ops.len() as u64, 6);
            for &op in ops {
                self.vbr(op, 6);
            }
        }
    }

    fn encode_signed(v: i32) -> u64 {
        let v = i64::from(v);
        if v < 0 {
            ((-v as u64) << 1) | 1
        } else {
            (v as u64) << 1
        }
    }

    fn synthetic_bc(consts: &[i32]) -> Vec<u8> {
        let mut w = BitWriter::new();
        let mod_pos = w.enter_subblock(8, 2);
        let cst_pos = w.enter_subblock(11, 2);
        for &c in consts {
            w.unabbrev(2, 4, &[encode_signed(c)]);
        }
        w.end_block(2, cst_pos);
        w.end_block(2, mod_pos);
        w.bytes
    }

    #[test]
    fn scans_signed_constants_in_llvm_bitcode() {
        let bc = synthetic_bc(&[-131_072, 8176, 0, 255]);
        assert_eq!(bitcode_has_i32_const(&bc, -131_072), Ok(true));
        assert_eq!(bitcode_has_i32_const(&bc, 8176), Ok(true));
        assert_eq!(bitcode_has_i32_const(&bc, 511), Ok(false));
        assert_eq!(bitcode_has_i32_const(&bc, -1), Ok(false));
    }

    #[test]
    fn scans_abbreviated_constants_via_blockinfo_and_function_block() {
        let mut w = BitWriter::new();
        let mod_pos = w.enter_subblock(8, 3);

        // BLOCKINFO sets abbrev id 4 for CONSTANTS_BLOCK: [Lit(4), Vbr(6)].
        let bi_pos = w.enter_subblock_in(3, 0, 3);
        w.unabbrev(3, 1, &[11]);
        w.define_abbrev(3, &[AbbrevOp::Lit(4), AbbrevOp::Vbr(6)]);
        w.end_block(3, bi_pos);

        // Non-scanned subblock (type block 17) containing target-like records must be skipped.
        let skip_pos = w.enter_subblock_in(3, 17, 2);
        w.unabbrev(2, 4, &[encode_signed(777)]);
        w.end_block(2, skip_pos);

        // Function-level CONSTANTS_BLOCK exercising BLOCKINFO abbrev id 4 plus local
        // Fixed, Array(Char6), and Blob abbrevs.
        let fn_pos = w.enter_subblock_in(3, 12, 3);
        let cst_pos = w.enter_subblock_in(3, 11, 4);
        // id 4 (from BLOCKINFO): CST_CODE_INTEGER = 8176
        w.write(4, 4);
        w.vbr(encode_signed(8176), 6);
        // id 5: local abbrev [Lit(99), Fixed(8), Array, Char6]
        w.define_abbrev(4, &[AbbrevOp::Lit(99), AbbrevOp::Fixed(8), AbbrevOp::Array, AbbrevOp::Char6]);
        w.write(5, 4);
        w.write(0x55, 8);
        w.vbr(2, 6);
        w.write(1, 6);
        w.write(2, 6);
        // id 6: local abbrev [Lit(98), Blob]
        w.define_abbrev(4, &[AbbrevOp::Lit(98), AbbrevOp::Blob]);
        w.write(6, 4);
        w.vbr(4, 6);
        w.align32();
        w.bytes.extend_from_slice(&[1, 2, 3, 4]);
        w.end_block(4, cst_pos);
        w.end_block(3, fn_pos);

        w.end_block(3, mod_pos);

        assert_eq!(bitcode_has_i32_const(&w.bytes, 8176), Ok(true));
        assert_eq!(bitcode_has_i32_const(&w.bytes, 777), Ok(false));
    }

    #[test]
    fn rejects_zero_bit_array_abbrev_and_non_trailing_array_or_blob() {
        let bad_abbrevs: &[&[AbbrevOp]] = &[
            &[AbbrevOp::Lit(4), AbbrevOp::Array, AbbrevOp::Lit(1)],
            &[AbbrevOp::Lit(4), AbbrevOp::Array, AbbrevOp::Fixed(0)],
            &[AbbrevOp::Array, AbbrevOp::Char6, AbbrevOp::Fixed(8)],
            &[AbbrevOp::Blob, AbbrevOp::Fixed(8)],
            &[AbbrevOp::Array, AbbrevOp::Array],
            &[AbbrevOp::Array, AbbrevOp::Blob],
            &[],
        ];
        for ops in bad_abbrevs {
            let mut w = BitWriter::new();
            let mod_pos = w.enter_subblock(8, 3);
            let cst_pos = w.enter_subblock_in(3, 11, 3);
            w.define_abbrev(3, ops);
            w.end_block(3, cst_pos);
            w.end_block(3, mod_pos);
            assert!(bitcode_has_i32_const(&w.bytes, 8176).is_err(), "accepted invalid abbrev len={}", ops.len());
        }
    }

    #[test]
    fn rejects_deeply_nested_subblocks() {
        let mut w = BitWriter::new();
        let mut positions = Vec::new();
        for _ in 0..16 {
            positions.push(w.enter_subblock(8, 2));
        }
        for pos in positions.into_iter().rev() {
            w.end_block(2, pos);
        }
        assert!(bitcode_has_i32_const(&w.bytes, 0).is_err());
    }

    #[test]
    fn rejects_unterminated_subblock_and_subblock_overrun() {
        // Unterminated CONSTANTS_BLOCK (exact 32-bit record, no END_BLOCK, no zero padding).
        let mut w = BitWriter::new();
        let mod_pos = w.enter_subblock(8, 2);
        let cst_pos = w.enter_subblock(11, 2);
        w.unabbrev(2, 4, &[encode_signed(42), 0, 0]);
        let words = ((w.bytes.len() - (cst_pos + 4)) / 4) as u32;
        assert_eq!(words, 1);
        w.bytes[cst_pos..cst_pos + 4].copy_from_slice(&words.to_le_bytes());
        w.end_block(2, mod_pos);
        assert!(bitcode_has_i32_const(&w.bytes, 99).is_err());

        // Truncated first CONSTANTS_BLOCK whose declared 1-word payload claims more operands
        // than fit before a sibling block holding the target constant.
        let mut w2 = BitWriter::new();
        let mod_pos2 = w2.enter_subblock(8, 2);
        let c1 = w2.enter_subblock(11, 2);
        w2.write(3, 2); // unabbreviated record id
        w2.vbr(4, 6);
        w2.vbr(10, 6); // claims 10 6-bit operands (60 bits), exceeding the 1-word block
        w2.align32();
        w2.bytes[c1..c1 + 4].copy_from_slice(&1u32.to_le_bytes());
        let c2 = w2.enter_subblock(11, 2);
        w2.unabbrev(2, 4, &[encode_signed(8176)]);
        w2.end_block(2, c2);
        w2.end_block(2, mod_pos2);
        assert!(bitcode_has_i32_const(&w2.bytes, 8176).is_err());
    }

    #[test]
    fn rejects_vbr_overflow_above_64_bits() {
        // vbr(6) overflowing bit 64 at shift=60 (12 continuation chunks of 0 + final chunk 0x10).
        let mut w = BitWriter::new();
        for _ in 0..12 {
            w.write(0x20, 6);
        }
        w.write(0x10, 6);
        let mut r = BitReader::new(&w.bytes[4..]).unwrap();
        assert!(r.vbr(6).is_err());

        // 65-chunk vbr(2) (64 continuation bits + 65th chunk whose payload would drop).
        let mut w2 = BitWriter::new();
        for _ in 0..64 {
            w2.write(0x3, 2);
        }
        w2.write(0x0, 2);
        let mut r2 = BitReader::new(&w2.bytes[4..]).unwrap();
        assert!(r2.vbr(2).is_err());
    }

    #[test]
    fn rejects_bad_magic_and_truncated_bitcode() {
        assert!(bitcode_has_i32_const(b"NOPE", 0).is_err());
        let bc = synthetic_bc(&[-131_072]);
        assert!(bitcode_has_i32_const(&bc[..bc.len() - 4], -131_072).is_err());
    }
}
