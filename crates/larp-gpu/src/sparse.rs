//! Buffers whose card memory follows their use: ray tracing's structure memory and positions'
//! pool (`crate::rt`) and the buffers of streamed geometry's pieces (`crate::pieces`), named by
//! addresses that must not change but used in a part of their size.
//!
//! A [`Sparse`] is a D3D12 reserved buffer (`CreateReservedResource`): its address range is its
//! whole size, and card memory is mapped into it chunk by chunk, a chunk a whole number of
//! 64 KiB tiles (`ID3D12CommandQueue::UpdateTileMappings`, whose ranges count "in tiles (not
//! bytes)"; a reserved resource may "have tiles from multiple heaps"). The memory of a chunk is
//! a piece of a heap of `crate::heaps` (kind `Card`, [`crate::heaps::Tiles`]), counted in the
//! memory account (`crate::hostmem`, the pool of the buffer's [`Class`]) while the chunk holds
//! it and back in the heaps when it does not. A buffer's layout is row-major, reserved or not, so its bytes
//! are where a whole buffer's are.
//!
//! Reserved resources need tiled resources tier 1 (`D3D12_FEATURE_D3D12_OPTIONS`); below it
//! they "cannot be used, not even for buffers". There, or where the creation fails,
//! [`Sparse::new`] makes nothing and the caller makes the buffer whole.
//!
//! "Mappings start off all NULL when a resource is initially created", and on tier 1 "GPU
//! reads or writes to NULL mappings are undefined": nothing may touch a chunk that is not
//! mapped. So what uses bytes of a buffer holds a [`Span`] of them ([`Sparse::span`]): each
//! chunk it touches counts one more user, and a chunk with no memory takes its piece then, at
//! the call, so that a want of heap memory is known where the work can still be refused. The
//! span's drop counts the users down. A chunk is unmapped (no memory), taken (its piece, the
//! mapping not yet on a queue) or mapped. A taken chunk whose users go to none gives its piece
//! back at once: nothing on a queue maps it. A mapped chunk with no user for [`IDLE_US`] is
//! unmapped: a structure freed and another built in its place a frame later costs no queue
//! operation.
//!
//! Acceleration structures (the ray-tracing specification, "Acceleration structure memory
//! restrictions"): "if a tile is ever mapped into an ASB and a non-ASB simultaneously ... this
//! is an error", so a piece is in one buffer at a time: it goes back to the heaps only after
//! its mapping to NULL has run ([`send`]), and a buffer that ends maps its chunks to NULL
//! before its pieces go. "Mapping a tile into or out of an acceleration structure invalidates
//! that tile's contents": a chunk is mapped before the first build into it, and unmapped only
//! with no user, so with no structure that lies in it.
//!
//! The queue operations ([`send`], from `Host::submit` beside the layer's other sends, ahead of
//! the submission's lists and under the submission lock): every taken chunk is mapped, on the
//! graphics queue, the send marked so that every compute submission from here on goes behind
//! it; every chunk to be unmapped is mapped to NULL there, behind every compute flight in the
//! air, and its piece goes back once the submission has finished (`crate::host::retire`). All
//! of a buffer's mappings go to the one queue, so they run in the order they were decided. A
//! span taken while a list is recorded has its chunks mapped at the start of the next
//! submission, whichever it is, ahead of that submission's lists; the list is submitted then or
//! later, behind the mapping in the graphics queue's order or by the compute queue's wait for
//! the sends.
//!
//! The pieces' buffers ([`Class::Geometry`]) are written from the copy queue (a piece's bytes
//! going up, `Host::pieces_send`), which nothing above orders against the graphics queue. So
//! every send that maps a chunk of theirs is followed by a signal of a fence of its own on the
//! graphics queue (`Host::geometry_tiles_sent`), and the copy queue waits for it before the
//! copies of that submission or any later one (`Host::copies_behind_tiles`): a copy into a
//! piece runs with the piece's chunks mapped. An unmapping needs no such wait: a chunk is
//! unmapped only when no piece holds it, and one a piece takes after that is mapped anew, behind
//! the unmapping on the same queue. A copy queued for a piece released since
//! may run with its chunk unmapped, and is dropped there: such a buffer is reserved only from
//! tier 2, where "writes to NULL mappings are discarded" and reads of them give zeros (a read
//! rounded up past a piece's end may reach a chunk with no memory).
//!
//! Lock order: [`SPARSE`] is taken under any of `crate::rt`'s locks (a span dropped with a
//! structure's record, a range of the positions' pool, what a top level holds or what a heap
//! slot shows, under the lock of what held it) and under `crate::pieces`' state (a piece's
//! span taken and dropped), never before one; under it only the heaps'
//! lock is taken (a chunk's piece taken or given back), and under that the list of what was
//! made (`crate::made`, a new heap). The submission lock is held around
//! [`send`] and never taken under [`SPARSE`]; nothing is retired under it.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

/// D3D12's tile.
const TILE: u64 = D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES as u64;

/// Unmap grace period when VRAM is under pressure (`pressure_level() > 0`), in microseconds.
const IDLE_PRESSURE_US: u64 = 2_000_000;
/// Unmap grace period when VRAM has headroom (`pressure_level() == 0`), in microseconds.
const IDLE_CALM_US: u64 = 2_000_000;
/// Maximum idle chunks unmapped per submission when VRAM has headroom (`pressure_level() == 0`).
const IDLE_UNMAP_BATCH_DEFAULT: usize = 16;

fn parse_sparse_idle_us(raw: Option<&str>) -> Option<u64> {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .map(|ms| ms.clamp(500, 300_000).saturating_mul(1000))
}

fn idle_grace_for(override_us: Option<u64>, pressure: u32) -> u64 {
    override_us.unwrap_or(if pressure == 0 { IDLE_CALM_US } else { IDLE_PRESSURE_US })
}

fn idle_grace_us() -> u64 {
    static OVERRIDE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| parse_sparse_idle_us(std::env::var("LARP_SPARSE_IDLE_MS").ok().as_deref()));
    idle_grace_for(ov, crate::cardmem::pressure_level())
}

fn parse_sparse_unmap_batch(raw: Option<&str>) -> Option<usize> {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| if n == 0 { usize::MAX } else { n.clamp(1, 4096) })
}

fn idle_unmap_batch_for(override_cap: Option<usize>, pressure: u32) -> usize {
    if pressure > 0 {
        usize::MAX
    } else {
        override_cap.unwrap_or(IDLE_UNMAP_BATCH_DEFAULT)
    }
}

fn idle_unmap_batch() -> usize {
    static OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| parse_sparse_unmap_batch(std::env::var("LARP_SPARSE_UNMAP_BATCH").ok().as_deref()));
    idle_unmap_batch_for(ov, crate::cardmem::pressure_level())
}

/// What a buffer or reserved texture is for, for the counts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub(crate) enum Class {
    /// The positions' pool.
    Positions = 0,
    /// The title's structure memory.
    Structures = 1,
    /// The buffers of streamed geometry's pieces.
    Geometry = 2,
    /// Reserved 2D depth/stencil UAV twins (`resource::twin_pages`).
    DepthTwins = 3,
}

/// How many [`Class`]es there are.
const CLASSES: usize = 4;

impl Class {
    /// The pool of the memory account its chunks' memory is counted in.
    fn pool(self) -> crate::hostmem::Pool {
        match self {
            Class::Positions | Class::Structures => crate::hostmem::Pool::RayTracing,
            Class::Geometry => crate::hostmem::Pool::Geometry,
            Class::DepthTwins => crate::hostmem::Pool::Textures,
        }
    }

    /// The heap kind passed to `crate::heaps::tiles_many`.
    fn heap_kind(self) -> crate::heaps::Kind {
        match self {
            Class::DepthTwins => crate::heaps::Kind::CardTextureTiles,
            _ => crate::heaps::Kind::Card,
        }
    }

    /// The least tiled resources tier a buffer or texture of it is reserved at: where nothing
    /// touches a chunk that is not mapped, the first; where a read or a late write may (module
    /// comment, the pieces' buffers), the second.
    fn tier(self) -> i32 {
        match self {
            Class::Positions | Class::Structures => D3D12_TILED_RESOURCES_TIER_1.0,
            Class::Geometry | Class::DepthTwins => D3D12_TILED_RESOURCES_TIER_2.0,
        }
    }
}

/// A reserved buffer, mapped where it is used. Its memory is let go when the last holder drops
/// it: the owner and every [`Span`] of it.
pub(crate) struct Sparse {
    id: u64,
    resource: ID3D12Resource,
    width: u64,
    /// A chunk's bytes: whole tiles.
    chunk: u64,
    class: Class,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Sparse {}
// SAFETY: as above.
unsafe impl Sync for Sparse {}

/// Chunks `first` to `last` of a [`Sparse`] in use: mapped from the next submission on, and not
/// unmapped while the span is held.
pub(crate) struct Span {
    sparse: Arc<Sparse>,
    first: u32,
    last: u32,
}

/// A chunk with memory: its users, its piece, whether its mapping was sent, and since when it
/// has had no user (the time its last user went, in [`crate::host::now_us`]'s microseconds).
struct Chunk {
    users: u32,
    tiles: crate::heaps::Tiles,
    mapped: bool,
    idle_at: Option<u64>,
}

/// A buffer alive, by its id: its chunks with memory, by index. `dead`: its owner and spans are
/// gone; its mapped chunks are mapped to NULL at the next [`send`], then it goes.
struct Entry {
    resource: ID3D12Resource,
    chunk: u64,
    width: u64,
    class: Class,
    chunks: BTreeMap<u32, Chunk>,
    dead: bool,
    last_unmap_fence: u64,
}

/// The buffers alive and the work for the next [`send`]: chunks taken (to be mapped), chunks
/// whose last user went (by that time, oldest first; one used again since is passed over), and
/// buffers ended with chunks mapped.
struct Registry {
    buffers: BTreeMap<u64, Entry>,
    next: u64,
    to_map: BTreeSet<(u64, u32)>,
    idle: VecDeque<(u64, u64, u32)>,
    idle_twins: VecDeque<(u64, u64, u32)>,
    dead: VecDeque<u64>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Registry {}

static SPARSE: Mutex<Registry> = Mutex::new(Registry {
    buffers: BTreeMap::new(),
    next: 0,
    to_map: BTreeSet::new(),
    idle: VecDeque::new(),
    idle_twins: VecDeque::new(),
    dead: VecDeque::new(),
});

fn registry() -> std::sync::MutexGuard<'static, Registry> {
    SPARSE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether [`send`] has immediate work (`to_map` or `dead` non-empty):
/// set under [`SPARSE`]'s lock, read without it.
static URGENT: AtomicBool = AtomicBool::new(false);

/// Whether [`Registry::idle_twins`] has depth-twin chunks ready for paced unmapping.
static TWINS_IDLE_PENDING: AtomicBool = AtomicBool::new(false);

const TWINS_BACK_DEFAULT: usize = 8;

fn parse_twins_back(raw: Option<&str>) -> Option<usize> {
    let v = raw?.trim().parse::<usize>().ok()?;
    Some(if v == 0 { usize::MAX } else { v.clamp(1, 4096) })
}

fn twins_back_limit_for(ov: Option<usize>, pressure: u32) -> usize {
    if pressure > 0 {
        usize::MAX
    } else {
        ov.unwrap_or(TWINS_BACK_DEFAULT)
    }
}

fn twins_back_limit() -> usize {
    static OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| parse_twins_back(std::env::var("LARP_TWIN_PAGES_BACK").ok().as_deref()));
    twins_back_limit_for(ov, crate::cardmem::pressure_level())
}

/// Raw `crate::host::now_us()` timestamp of the oldest entry in `idle`
/// (`u64::MAX`: `idle` is empty). Avoids locking [`SPARSE`] on every
/// submission during the idle grace period.
static NEXT_IDLE_AT_US: AtomicU64 = AtomicU64::new(u64::MAX);

/// The device's tiled resources tier, asked once (-1: not yet).
static TIER: AtomicI32 = AtomicI32::new(-1);

/// Per [`Class`]: reserved buffers alive, their bytes, bytes of chunks with memory, chunks
/// mapped; buffers made whole in place of reserved ones and spans refused for want of heap
/// memory, since the start; chunks mapped and unmapped since the last report.
static BUFFERS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static RESERVED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static HELD: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static MAPPED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static WHOLE: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static REFUSED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static MAPS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static UNMAPS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];

/// The device's tiled resources tier (0 where it is not known).
fn tier(device: &ID3D12Device) -> i32 {
    let known = TIER.load(Ordering::Relaxed);
    if known >= 0 {
        return known;
    }
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32)
    };
    let mut tier = if asked.is_ok() { options.TiledResourcesTier.0 } else { 0 };
    // `LARP_RT_WHOLE`: the buffers are made whole whatever the device has, for a frame
    // capture: a replay builds the structures again in buffers it maps itself, and one of a
    // capture with reserved buffers stopped the card in a structure build (NVIDIA Nsight
    // Graphics 2026.4 under Proton; whether the mappings are why is not shown).
    if tier >= D3D12_TILED_RESOURCES_TIER_1.0 && std::env::var_os("LARP_RT_WHOLE").is_some() {
        tracing::info!(
            tier,
            "LARP_RT_WHOLE: ray tracing's structure memory and positions' pool are made whole although the host \
             device has tiled resources"
        );
        tier = 0;
        TIER.store(tier, Ordering::Relaxed);
        return tier;
    }
    TIER.store(tier, Ordering::Relaxed);
    if tier < D3D12_TILED_RESOURCES_TIER_1.0 {
        tracing::warn!(
            tier,
            "no tiled resources on the host device: ray tracing's structure memory and positions' pool and the buffers of \
             streamed geometry are made whole"
        );
    } else {
        tracing::info!(
            tier,
            "tiled resources on the host device: ray tracing's structure memory and positions' pool are reserved buffers, \
             mapped where they are used; the buffers of streamed geometry too from tier 2"
        );
    }
    tier
}

/// A buffer of `class` was made whole where a reserved one was asked for (counted).
pub(crate) fn whole(class: Class) {
    WHOLE[class as usize].fetch_add(1, Ordering::Relaxed);
}

/// A non-empty byte width rounded up to whole chunks, or `None` where that
/// passes `u64::MAX` (`next_multiple_of` would wrap in release builds).
fn round_up_to_chunk(size: u64, chunk: u64) -> Option<u64> {
    if chunk == 0 {
        return None;
    }
    let size = size.max(1);
    match size % chunk {
        0 => Some(size),
        rest => size.checked_add(chunk - rest),
    }
}

/// The first and last chunk a byte span touches, clamped to the buffer. A
/// zero-length use still holds the byte at `at`; an end past `u64::MAX`
/// saturates and covers the rest of the buffer instead of wrapping back to
/// an earlier chunk.
fn span_chunks(width: u64, chunk: u64, at: u64, len: u64) -> Option<(u32, u32)> {
    if chunk == 0 || at >= width {
        return None;
    }
    let end = at.saturating_add(len.max(1)).min(width);
    Some(((at / chunk) as u32, ((end - 1) / chunk) as u32))
}

impl Sparse {
    /// A reserved buffer of `size` bytes (on `chunk`, whole tiles) starting in `state`, with
    /// unordered access, nothing mapped. `None` below the tiled resources tier its class needs
    /// ([`Class::tier`]) or where it cannot be made (said once): the caller makes the buffer
    /// whole.
    pub(crate) fn new(size: u64, chunk: u64, state: D3D12_RESOURCE_STATES, class: Class) -> Option<Arc<Sparse>> {
        let host = crate::host::host()?;
        if tier(&host.device) < class.tier() || chunk == 0 || !chunk.is_multiple_of(TILE) {
            return None;
        }
        let width = round_up_to_chunk(size, chunk)?;
        if width / chunk > u64::from(u32::MAX) {
            return None;
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: width,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a buffer.
        let r = unsafe { host.device.CreateReservedResource(&desc, state, None, &mut made) };
        let Some(resource) = r.as_ref().ok().and(made) else {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(error = ?r.err(), size, "a reserved buffer could not be made: made whole instead (said once)");
            });
            return None;
        };
        let id = {
            let mut r = registry();
            let id = r.next;
            r.next += 1;
            r.buffers.insert(
                id,
                Entry {
                    resource: resource.clone(),
                    chunk,
                    width,
                    class,
                    chunks: BTreeMap::new(),
                    dead: false,
                    last_unmap_fence: 0,
                },
            );
            id
        };
        BUFFERS[class as usize].fetch_add(1, Ordering::Relaxed);
        RESERVED[class as usize].fetch_add(width, Ordering::Relaxed);
        Some(Arc::new(Sparse { id, resource, width, chunk, class }))
    }

    /// A reserved 2D texture mapped as one whole tile span (`class` must use
    /// [`crate::heaps::Kind::CardTextureTiles`]). Returns `None` if unsupported,
    /// if the texture has packed mips, or if it exceeds [`crate::heaps::TEXTURE_TILE_HEAP_BYTES`].
    pub(crate) fn texture(
        desc: &D3D12_RESOURCE_DESC,
        state: D3D12_RESOURCE_STATES,
        class: Class,
    ) -> Option<Arc<Sparse>> {
        let host = crate::host::host()?;
        if tier(&host.device) < class.tier() {
            return None;
        }
        let rdesc = D3D12_RESOURCE_DESC {
            Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            Alignment: 0,
            ..*desc
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain reserved texture creation.
        if unsafe { host.device.CreateReservedResource(&rdesc, state, None, &mut made) }.is_err() {
            return None;
        }
        let resource = made?;
        let mut tiles = 0u32;
        let mut packed = D3D12_PACKED_MIP_INFO::default();
        // SAFETY: querying tiling of the live reserved texture just created.
        unsafe {
            host.device.GetResourceTiling(
                &resource,
                Some(&mut tiles),
                Some(&mut packed),
                None,
                None,
                0,
                std::ptr::null_mut(),
            );
        }
        let width = u64::from(tiles) * TILE;
        if tiles == 0 || packed.NumPackedMips != 0 || width > crate::heaps::TEXTURE_TILE_HEAP_BYTES {
            return None;
        }
        let id = {
            let mut r = registry();
            let id = r.next;
            r.next += 1;
            r.buffers.insert(
                id,
                Entry {
                    resource: resource.clone(),
                    chunk: width,
                    width,
                    class,
                    chunks: BTreeMap::new(),
                    dead: false,
                    last_unmap_fence: 0,
                },
            );
            id
        };
        BUFFERS[class as usize].fetch_add(1, Ordering::Relaxed);
        RESERVED[class as usize].fetch_add(width, Ordering::Relaxed);
        Some(Arc::new(Sparse { id, resource, width, chunk: width, class }))
    }

    /// The entire reserved buffer or texture as one span.
    pub(crate) fn whole(self: &Arc<Self>) -> Option<Span> {
        self.span(0, self.width)
    }

    /// Total virtual tile bytes covered by this reserved resource.
    pub(crate) fn size(&self) -> u64 {
        self.width
    }

    /// The buffer (its width the size asked for, on its chunk).
    pub(crate) fn resource(&self) -> &ID3D12Resource {
        &self.resource
    }

    /// A span of the `len` bytes at `at` (from its start): every chunk they touch counts a user
    /// more, and one with no memory takes a piece of a heap now. `None` (counted, said once)
    /// where a piece cannot be had: nothing is taken. `None` too for bytes past its end (not
    /// reached: its users' ranges lie in it).
    pub(crate) fn span(self: &Arc<Self>, at: u64, len: u64) -> Option<Span> {
        let (first, last) = span_chunks(self.width, self.chunk, at, len)?;
        let host = crate::host::host()?;
        let mut spares: Vec<crate::heaps::Tiles> = Vec::new();
        loop {
            let need = {
                let mut r = registry();
                let Registry { buffers, to_map, .. } = &mut *r;
                let Some(entry) = buffers.get_mut(&self.id) else {
                    drop(r);
                    drop(spares);
                    return None;
                };
                let missing = (first..=last).filter(|c| !entry.chunks.contains_key(c)).count();
                if missing <= spares.len() {
                    for c in first..=last {
                        if let Some(k) = entry.chunks.get_mut(&c) {
                            k.users += 1;
                            k.idle_at = None;
                            continue;
                        }
                        let tiles = spares.pop().expect("pre-allocated tile chunk");
                        entry.chunks.insert(c, Chunk { users: 1, tiles, mapped: false, idle_at: None });
                        to_map.insert((self.id, c));
                        HELD[self.class as usize].fetch_add(self.chunk, Ordering::Relaxed);
                    }
                    if !r.to_map.is_empty() {
                        URGENT.store(true, Ordering::Release);
                    }
                    drop(r);
                    drop(spares);
                    return Some(Span { sparse: self.clone(), first, last });
                }
                missing - spares.len()
            };
            match crate::heaps::tiles_many(&host.device, self.class.heap_kind(), self.class.pool(), self.chunk, need) {
                Some(tiles) => spares.extend(tiles),
                None => {
                    drop(spares);
                    REFUSED[self.class as usize].fetch_add(1, Ordering::Relaxed);
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| {
                        tracing::warn!(
                            bytes = self.chunk,
                            "no heap memory for a chunk of a reserved buffer: what would use it is refused (said once, \
                             counted)"
                        );
                    });
                    return None;
                }
            }
        }
    }
}

impl Drop for Sparse {
    /// Its chunks that are not mapped give their pieces back now; those mapped are mapped to
    /// NULL at the next [`send`], and the buffer goes then. (No span of it is left: each holds
    /// it.)
    fn drop(&mut self) {
        let ended = {
            let mut r = registry();
            let Some(entry) = r.buffers.get_mut(&self.id) else { return };
            let before = entry.chunks.len() as u64;
            entry.chunks.retain(|_, k| k.mapped);
            let freed = before - entry.chunks.len() as u64;
            HELD[self.class as usize].fetch_sub(freed * self.chunk, Ordering::Relaxed);
            if entry.chunks.is_empty() {
                RESERVED[self.class as usize].fetch_sub(self.width, Ordering::Relaxed);
                BUFFERS[self.class as usize].fetch_sub(1, Ordering::Relaxed);
                r.buffers.remove(&self.id).map(|e| e.resource)
            } else {
                entry.dead = true;
                r.dead.push_back(self.id);
                URGENT.store(true, Ordering::Release);
                None
            }
        };
        // (a submission running now may have used it)
        if let Some(resource) = ended {
            crate::host::retire(resource);
        }
    }
}

impl Span {
    /// Its chunks: the buffer's id, the first and the last.
    pub(crate) fn chunks(&self) -> (u64, u32, u32) {
        (self.sparse.id, self.first, self.last)
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        release(&mut registry(), self.sparse.id, self.first, self.last);
    }
}

/// Chunks `first` to `last` of buffer `id` count a user less (under [`SPARSE`]'s lock). One
/// left with none gives its piece back if it is not mapped (nothing on a queue maps it), else
/// stands idle from now.
fn release(r: &mut Registry, id: u64, first: u32, last: u32) {
    let Registry { buffers, to_map, idle, idle_twins, .. } = r;
    let Some(entry) = buffers.get_mut(&id) else { return };
    let now = crate::host::now_us();
    for c in first..=last {
        let Some(k) = entry.chunks.get_mut(&c) else { continue };
        k.users = k.users.saturating_sub(1);
        if k.users > 0 {
            continue;
        }
        if k.mapped {
            k.idle_at = Some(now);
            if entry.class == Class::DepthTwins {
                idle_twins.push_back((now, id, c));
                TWINS_IDLE_PENDING.store(true, Ordering::Release);
            } else {
                idle.push_back((now, id, c));
                if let Some(&(front_at, _, _)) = idle.front() {
                    NEXT_IDLE_AT_US.store(front_at, Ordering::Release);
                }
            }
        } else {
            entry.chunks.remove(&c);
            to_map.remove(&(id, c));
            HELD[entry.class as usize].fetch_sub(entry.chunk, Ordering::Relaxed);
        }
    }
}

/// A mapping to send: tiles of `resource` from `tile`, `tiles` of them, to a heap's tiles from
/// the second of `heap`, or to NULL.
struct Op {
    resource: ID3D12Resource,
    tile: u32,
    tiles: u32,
    heap: Option<(ID3D12Heap, u32)>,
}

fn drain_dead_budgeted(
    dead: &mut VecDeque<u64>,
    limit: usize,
    mut drain_entry: impl FnMut(u64, usize) -> (usize, bool),
) -> usize {
    let mut unmapped = 0usize;
    while unmapped < limit
        && let Some(&id) = dead.front()
    {
        let (drained, empty) = drain_entry(id, limit - unmapped);
        unmapped += drained;
        if empty {
            dead.pop_front();
        } else {
            break;
        }
    }
    unmapped
}

fn use_copy_queue_for_class(copy_tiles: bool, class: Class) -> bool {
    copy_tiles && class == Class::Geometry
}

/// The buffers' queue operations, ahead of the lists of the submission being prepared
/// (`Host::submit`, under the submission lock): every taken chunk mapped; every mapped chunk of
/// an ended buffer and every chunk idle for [`idle_grace_us`] (bounded by [`idle_unmap_batch`]
/// when VRAM is calm), mapped to NULL, its piece going back once this submission has finished
/// (and an ended buffer with it once its last chunk unmaps).
pub(crate) fn send(host: &crate::host::Host) {
    let urgent = URGENT.load(Ordering::Acquire);
    let twins_pending = TWINS_IDLE_PENDING.load(Ordering::Acquire);
    let grace = idle_grace_us();
    let unmap_limit = idle_unmap_batch();
    let twin_limit = twins_back_limit();
    let now = if urgent || twins_pending {
        crate::host::now_us()
    } else {
        let front = NEXT_IDLE_AT_US.load(Ordering::Acquire);
        if front == u64::MAX {
            return;
        }
        let now = crate::host::now_us();
        if now < front.saturating_add(grace) {
            return;
        }
        now
    };
    let t0 = crate::host::hitch_detail_on().then(std::time::Instant::now);
    let copy_tiles = crate::host::copy_queue_tiles();
    let (mut gfx_maps, mut copy_maps, mut unmaps) = (Vec::new(), Vec::new(), Vec::new());
    let mut copy_map_ids: Vec<u64> = Vec::new();
    let mut unmapped_alive_ids: Vec<u64> = Vec::new();
    let mut copy_wait_fence = 0u64;
    // Whether a chunk of the pieces' buffers is among those mapped on the graphics queue.
    let mut geometry = false;
    let mut back: Vec<crate::heaps::Tiles> = Vec::new();
    let mut ended: Vec<ID3D12Resource> = Vec::new();
    {
        let mut r = registry();
        let Registry { buffers, to_map, idle, idle_twins, dead, .. } = &mut *r;
        for (id, c) in std::mem::take(to_map) {
            let Some(e) = buffers.get_mut(&id) else { continue };
            let Some(k) = e.chunks.get_mut(&c) else { continue };
            if k.mapped {
                continue;
            }
            k.mapped = true;
            let tiles = (e.chunk / TILE) as u32;
            let op = Op {
                resource: e.resource.clone(),
                tile: c * tiles,
                tiles,
                heap: Some((k.tiles.heap().clone(), (k.tiles.at() / TILE) as u32)),
            };
            if use_copy_queue_for_class(copy_tiles, e.class) {
                copy_wait_fence = copy_wait_fence.max(e.last_unmap_fence);
                if !copy_map_ids.contains(&id) {
                    copy_map_ids.push(id);
                }
                copy_maps.push(op);
            } else {
                geometry |= e.class == Class::Geometry;
                gfx_maps.push(op);
            }
            MAPPED[e.class as usize].fetch_add(1, Ordering::Relaxed);
            MAPS[e.class as usize].fetch_add(1, Ordering::Relaxed);
        }
        let mut unmapped = drain_dead_budgeted(dead, unmap_limit, |id, budget| {
            let Some(e) = buffers.get_mut(&id) else { return (0, true) };
            let (tiles, class) = ((e.chunk / TILE) as u32, e.class as usize);
            let mut drained = 0usize;
            while drained < budget
                && let Some((c, k)) = e.chunks.pop_first()
            {
                unmaps.push(Op { resource: e.resource.clone(), tile: c * tiles, tiles, heap: None });
                back.push(k.tiles);
                drained += 1;
                MAPPED[class].fetch_sub(1, Ordering::Relaxed);
                UNMAPS[class].fetch_add(1, Ordering::Relaxed);
                HELD[class].fetch_sub(e.chunk, Ordering::Relaxed);
            }
            if e.chunks.is_empty() {
                if let Some(e) = buffers.remove(&id) {
                    RESERVED[class].fetch_sub(e.width, Ordering::Relaxed);
                    BUFFERS[class].fetch_sub(1, Ordering::Relaxed);
                    ended.push(e.resource);
                }
                (drained, true)
            } else {
                (drained, false)
            }
        });
        while unmapped < unmap_limit
            && let Some(&(at, id, c)) = idle.front()
        {
            if at.saturating_add(grace) > now {
                break;
            }
            idle.pop_front();
            let Some(e) = buffers.get_mut(&id).filter(|e| !e.dead) else { continue };
            if !e.chunks.get(&c).is_some_and(|k| k.mapped && k.users == 0 && k.idle_at == Some(at)) {
                continue;
            }
            let Some(k) = e.chunks.remove(&c) else { continue };
            let tiles = (e.chunk / TILE) as u32;
            unmaps.push(Op { resource: e.resource.clone(), tile: c * tiles, tiles, heap: None });
            unmapped += 1;
            if use_copy_queue_for_class(copy_tiles, e.class) && !unmapped_alive_ids.contains(&id) {
                unmapped_alive_ids.push(id);
            }
            back.push(k.tiles);
            let class = e.class as usize;
            MAPPED[class].fetch_sub(1, Ordering::Relaxed);
            UNMAPS[class].fetch_add(1, Ordering::Relaxed);
            HELD[class].fetch_sub(e.chunk, Ordering::Relaxed);
        }
        let mut twins_unmapped = 0usize;
        while twins_unmapped < twin_limit
            && let Some(&(at, id, c)) = idle_twins.front()
        {
            idle_twins.pop_front();
            let Some(e) = buffers.get_mut(&id).filter(|e| !e.dead) else { continue };
            if !e.chunks.get(&c).is_some_and(|k| k.mapped && k.users == 0 && k.idle_at == Some(at)) {
                continue;
            }
            let Some(k) = e.chunks.remove(&c) else { continue };
            let tiles = (e.chunk / TILE) as u32;
            unmaps.push(Op { resource: e.resource.clone(), tile: c * tiles, tiles, heap: None });
            twins_unmapped += 1;
            back.push(k.tiles);
            let class = e.class as usize;
            MAPPED[class].fetch_sub(1, Ordering::Relaxed);
            UNMAPS[class].fetch_add(1, Ordering::Relaxed);
            HELD[class].fetch_sub(e.chunk, Ordering::Relaxed);
        }
        TWINS_IDLE_PENDING.store(!idle_twins.is_empty(), Ordering::Release);
        URGENT.store(!to_map.is_empty() || !dead.is_empty(), Ordering::Release);
        NEXT_IDLE_AT_US.store(
            idle.front().map_or(u64::MAX, |&(at, _, _)| at),
            Ordering::Release,
        );
    }
    let tile_ops = (gfx_maps.len() + copy_maps.len() + unmaps.len()) as u64;
    let retired_any = !back.is_empty() || !ended.is_empty();
    if !unmaps.is_empty() {
        host.tiles_send(true, |queue| update(queue, &mut unmaps));
        if copy_tiles && !unmapped_alive_ids.is_empty() {
            let fence_val = host.signal_tiles_fence();
            let mut r = registry();
            for &id in &unmapped_alive_ids {
                if let Some(e) = r.buffers.get_mut(&id) {
                    e.last_unmap_fence = e.last_unmap_fence.max(fence_val);
                }
            }
            if copy_map_ids.iter().any(|id| unmapped_alive_ids.contains(id)) {
                copy_wait_fence = copy_wait_fence.max(fence_val);
            }
        }
    }
    if !gfx_maps.is_empty() {
        host.tiles_send(false, |queue| update(queue, &mut gfx_maps));
        if !copy_tiles && geometry {
            host.geometry_tiles_sent();
        }
    }
    if !copy_maps.is_empty() {
        host.copy_tiles_send(copy_wait_fence, |queue| update(queue, &mut copy_maps));
    }
    // The buffers before their pieces: no buffer left maps a piece given back.
    if retired_any {
        crate::host::retire((ended, back));
    }
    if let Some(t0) = t0
        && (tile_ops > 0 || retired_any)
    {
        crate::host::note_hitch_detail_us(crate::host::HITCH_SPARSE, t0.elapsed().as_micros() as u64);
        crate::host::note_hitch_detail_us(crate::host::HITCH_TILE_OPS, tile_ops);
    }
}

/// A coalesced tile run within one `(resource, heap)` `UpdateTileMappings` batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TileRun {
    tile: u32,
    tiles: u32,
    heap_tile: Option<u32>,
}

/// Coalesces adjacent contiguous tile runs sorted by `tile` within one `(resource, heap)` group.
fn coalesce_runs(sorted: impl IntoIterator<Item = TileRun>) -> Vec<TileRun> {
    let mut out: Vec<TileRun> = Vec::new();
    for run in sorted {
        if let Some(prev) = out.last_mut()
            && prev.tile.checked_add(prev.tiles) == Some(run.tile)
            && let Some(merged_tiles) = prev.tiles.checked_add(run.tiles)
        {
            let heap_contiguous = match (prev.heap_tile, run.heap_tile) {
                (None, None) => true,
                (Some(a), Some(b)) => a.checked_add(prev.tiles) == Some(b),
                _ => false,
            };
            if heap_contiguous {
                prev.tiles = merged_tiles;
                continue;
            }
        }
        out.push(run);
    }
    out
}

/// `ops` on `queue`: one `UpdateTileMappings` a buffer and heap (to NULL: a buffer),
/// with contiguous tile runs coalesced into fewer regions/ranges.
fn update(queue: &ID3D12CommandQueue, ops: &mut [Op]) {
    let group_key = |o: &Op| (o.resource.as_raw() as usize, o.heap.as_ref().map_or(0, |h| h.0.as_raw() as usize));
    ops.sort_by_key(|o| (group_key(o), o.tile));
    for group in ops.chunk_by(|a, b| group_key(a) == group_key(b)) {
        let runs = coalesce_runs(group.iter().map(|o| TileRun {
            tile: o.tile,
            tiles: o.tiles,
            heap_tile: o.heap.as_ref().map(|h| h.1),
        }));
        let coords: Vec<D3D12_TILED_RESOURCE_COORDINATE> =
            runs.iter().map(|r| D3D12_TILED_RESOURCE_COORDINATE { X: r.tile, Y: 0, Z: 0, Subresource: 0 }).collect();
        let sizes: Vec<D3D12_TILE_REGION_SIZE> =
            runs.iter().map(|r| D3D12_TILE_REGION_SIZE { NumTiles: r.tiles, UseBox: false.into(), ..Default::default() }).collect();
        let flag = if group[0].heap.is_some() { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_NULL };
        let flags: Vec<D3D12_TILE_RANGE_FLAGS> = vec![flag; runs.len()];
        let offsets: Vec<u32> = runs.iter().map(|r| r.heap_tile.unwrap_or(0)).collect();
        let counts: Vec<u32> = runs.iter().map(|r| r.tiles).collect();
        let n = runs.len() as u32;
        // SAFETY: our queue, a live reserved buffer and heap; arrays of `n` each; the regions lie
        // in the buffer and the heap ranges in the heap (pieces of it).
        unsafe {
            queue.UpdateTileMappings(
                &group[0].resource,
                n,
                Some(coords.as_ptr()),
                Some(sizes.as_ptr()),
                group[0].heap.as_ref().map(|h| &h.0),
                n,
                Some(flags.as_ptr()),
                Some(offsets.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
    }
}

/// A span a list holds, as [`Span::chunks`] gives it: the buffer's id, its first and last chunk.
pub(crate) type SpanRef = (u64, u32, u32);

/// `LARP_SPARSE_CHECK=1` (or `on`, `true`; off by default): before a submission's lists go to
/// the card, [`check`] looks at every chunk of a reserved buffer they hold a span of. It only
/// logs. Off by default: it walks every chunk under the registry's lock on each submission,
/// which costs frame time (#237).
pub(crate) fn check_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_SPARSE_CHECK")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"));
        if on {
            tracing::info!(
                "sparse check (LARP_SPARSE_CHECK): every reserved chunk a submitted list holds is checked mapped \
                 before the list goes to the card; logs only"
            );
        }
        on
    })
}

/// Lists and spans [`check`] has looked at, and the chunks it found wrong.
static CHECK_LISTS: AtomicU64 = AtomicU64::new(0);
static CHECK_SPANS: AtomicU64 = AtomicU64::new(0);
static CHECK_BAD: AtomicU64 = AtomicU64::new(0);
/// When [`check`] next says its counts ([`crate::host::now_us`]).
static CHECK_REPORT_US: AtomicU64 = AtomicU64::new(0);

/// Why a chunk a list holds is not fit to be read or written by the card.
#[derive(Clone, Copy, Debug)]
enum Unfit {
    /// The buffer is not in the registry any more.
    BufferGone,
    /// The buffer ended: its chunks are being mapped to NULL.
    BufferEnded,
    /// The chunk has no memory: nothing maps it.
    NoMemory,
    /// The chunk has its memory, but its mapping has not been sent to a queue yet: the
    /// submission's lists would reach a NULL mapping (writes dropped, reads undefined or zero).
    NotSent,
    /// The chunk is mapped but counts no user: it may be unmapped while the list runs.
    NoUser,
}

/// Called after [`send`] for a submission, before its lists are executed: each of `lists` (the
/// list's number and the spans it holds) should name only chunks whose mapping has been sent
/// and that count a user. Anything else is logged with what it is (the first 32, then every
/// 1,000th) and counted; nothing is changed.
pub(crate) fn check(submission: u64, lists: &[(u64, Vec<SpanRef>)]) {
    let mut bad: Vec<(u64, u64, u32, Unfit, Option<Class>, u32)> = Vec::new();
    let mut spans = 0u64;
    {
        let r = registry();
        for (list, held) in lists {
            for &(id, first, last) in held {
                spans += 1;
                let Some(e) = r.buffers.get(&id) else {
                    bad.push((*list, id, first, Unfit::BufferGone, None, 0));
                    continue;
                };
                if e.dead {
                    bad.push((*list, id, first, Unfit::BufferEnded, Some(e.class), 0));
                    continue;
                }
                for c in first..=last {
                    let why = match e.chunks.get(&c) {
                        None => Some(Unfit::NoMemory),
                        Some(k) if !k.mapped => Some(Unfit::NotSent),
                        Some(k) if k.users == 0 => Some(Unfit::NoUser),
                        Some(_) => None,
                    };
                    if let Some(why) = why {
                        let users = e.chunks.get(&c).map_or(0, |k| k.users);
                        bad.push((*list, id, c, why, Some(e.class), users));
                    }
                }
            }
        }
    }
    CHECK_LISTS.fetch_add(lists.len() as u64, Ordering::Relaxed);
    CHECK_SPANS.fetch_add(spans, Ordering::Relaxed);
    for (list, id, chunk, why, class, users) in bad {
        let n = CHECK_BAD.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 32 || n.is_multiple_of(1000) {
            tracing::error!(
                submission,
                list,
                buffer = id,
                chunk,
                class = ?class,
                users,
                why = ?why,
                found = n,
                "sparse check: a submitted list holds a reserved chunk that is not fit for the card \
                 (the first 32 are said, then every 1,000th)"
            );
        }
    }
    let now = crate::host::now_us();
    let next = CHECK_REPORT_US.load(Ordering::Relaxed);
    if now >= next
        && CHECK_REPORT_US
            .compare_exchange(next, now + 60_000_000, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        && next != 0
    {
        tracing::info!(
            lists = CHECK_LISTS.load(Ordering::Relaxed),
            spans = CHECK_SPANS.load(Ordering::Relaxed),
            unfit = CHECK_BAD.load(Ordering::Relaxed),
            "sparse check: submitted lists and the reserved spans they hold looked at since the start, and \
             chunks found unfit"
        );
    }
}

/// A class's counts for the ray-tracing report.
#[cfg(feature = "diagnostics")]
pub(crate) struct Counts {
    /// The device's tiled resources tier (0: none, or not asked yet).
    pub(crate) tier: i32,
    /// Reserved buffers alive, their bytes, bytes with memory (chunks taken or mapped), chunks
    /// mapped.
    pub(crate) buffers: u64,
    pub(crate) reserved: u64,
    pub(crate) held: u64,
    pub(crate) mapped: u64,
    /// Since the start: buffers made whole in place of reserved ones, spans refused for want
    /// of heap memory.
    pub(crate) whole: u64,
    pub(crate) refused: u64,
    /// Since the last report: chunks mapped, unmapped.
    pub(crate) maps: u64,
    pub(crate) unmaps: u64,
}

/// [`Counts`] of `class` (the report takes those since the last).
#[cfg(feature = "diagnostics")]
pub(crate) fn counts(class: Class) -> Counts {
    let i = class as usize;
    let get = |a: &[AtomicU64; CLASSES]| a[i].load(Ordering::Relaxed);
    Counts {
        tier: TIER.load(Ordering::Relaxed).max(0),
        buffers: get(&BUFFERS),
        reserved: get(&RESERVED),
        held: get(&HELD),
        mapped: get(&MAPPED),
        whole: get(&WHOLE),
        refused: get(&REFUSED),
        maps: MAPS[i].swap(0, Ordering::Relaxed),
        unmaps: UNMAPS[i].swap(0, Ordering::Relaxed),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        IDLE_CALM_US, IDLE_PRESSURE_US, IDLE_UNMAP_BATCH_DEFAULT, TileRun, coalesce_runs,
        drain_dead_budgeted, idle_grace_for, idle_unmap_batch_for, parse_sparse_idle_us,
        parse_sparse_unmap_batch,
    };
    use std::collections::{BTreeMap, VecDeque};

    #[test]
    fn sparse_idle_grace_respects_pressure_and_override() {
        assert_eq!(parse_sparse_idle_us(None), None);
        assert_eq!(parse_sparse_idle_us(Some("bad")), None);
        assert_eq!(parse_sparse_idle_us(Some("100")), Some(500_000));
        assert_eq!(parse_sparse_idle_us(Some("999999")), Some(300_000_000));
        assert_eq!(parse_sparse_idle_us(Some("15000")), Some(15_000_000));

        assert_eq!(IDLE_CALM_US, 2_000_000);
        assert_eq!(idle_grace_for(None, 0), IDLE_CALM_US);
        assert_eq!(idle_grace_for(None, 1), IDLE_PRESSURE_US);
        assert_eq!(idle_grace_for(None, 4), IDLE_PRESSURE_US);
        assert_eq!(idle_grace_for(Some(7_000_000), 0), 7_000_000);
        assert_eq!(idle_grace_for(Some(7_000_000), 3), 7_000_000);
    }

    #[test]
    fn sparse_unmap_batch_respects_pressure_and_override() {
        assert_eq!(parse_sparse_unmap_batch(None), None);
        assert_eq!(parse_sparse_unmap_batch(Some("bad")), None);
        assert_eq!(parse_sparse_unmap_batch(Some("0")), Some(usize::MAX));
        assert_eq!(parse_sparse_unmap_batch(Some("99999")), Some(4096));
        assert_eq!(parse_sparse_unmap_batch(Some("32")), Some(32));

        assert_eq!(idle_unmap_batch_for(None, 0), IDLE_UNMAP_BATCH_DEFAULT);
        assert_eq!(idle_unmap_batch_for(None, 1), usize::MAX);
        assert_eq!(idle_unmap_batch_for(None, 3), usize::MAX);
        assert_eq!(idle_unmap_batch_for(Some(8), 0), 8);
        assert_eq!(idle_unmap_batch_for(Some(8), 2), usize::MAX);
        assert_eq!(idle_unmap_batch_for(Some(usize::MAX), 0), usize::MAX);
    }

    #[test]
    fn twins_back_limit_paces_under_calm_and_opens_under_pressure() {
        assert_eq!(super::parse_twins_back(None), None);
        assert_eq!(super::parse_twins_back(Some("bad")), None);
        assert_eq!(super::parse_twins_back(Some("0")), Some(usize::MAX));
        assert_eq!(super::parse_twins_back(Some("24")), Some(24));
        assert_eq!(super::parse_twins_back(Some("99999")), Some(4096));

        assert_eq!(super::twins_back_limit_for(None, 0), 8);
        assert_eq!(super::twins_back_limit_for(Some(4), 0), 4);
        assert_eq!(super::twins_back_limit_for(Some(4), 1), usize::MAX);
        assert_eq!(super::twins_back_limit_for(None, 2), usize::MAX);
    }

    #[test]
    fn coalesce_contiguous_mapped_and_null_runs() {
        let null_runs = coalesce_runs([
            TileRun { tile: 0, tiles: 16, heap_tile: None },
            TileRun { tile: 16, tiles: 16, heap_tile: None },
            TileRun { tile: 48, tiles: 16, heap_tile: None },
            TileRun { tile: 64, tiles: 16, heap_tile: None },
        ]);
        assert_eq!(
            null_runs,
            vec![
                TileRun { tile: 0, tiles: 32, heap_tile: None },
                TileRun { tile: 48, tiles: 32, heap_tile: None },
            ]
        );

        let mapped_runs = coalesce_runs([
            TileRun { tile: 0, tiles: 16, heap_tile: Some(100) },
            TileRun { tile: 16, tiles: 16, heap_tile: Some(116) },
            // Resource contiguous, heap NOT contiguous -> must NOT merge
            TileRun { tile: 32, tiles: 16, heap_tile: Some(200) },
            TileRun { tile: 48, tiles: 16, heap_tile: Some(216) },
        ]);
        assert_eq!(
            mapped_runs,
            vec![
                TileRun { tile: 0, tiles: 32, heap_tile: Some(100) },
                TileRun { tile: 32, tiles: 32, heap_tile: Some(200) },
            ]
        );
    }

    #[test]
    fn dead_buffer_dribble_keeps_entry_until_empty_and_drains_all_under_pressure() {
        let mut buffers: BTreeMap<u64, BTreeMap<u32, ()>> = BTreeMap::new();
        buffers.insert(1, (0..20).map(|c| (c, ())).collect());
        buffers.insert(2, (0..10).map(|c| (c, ())).collect());
        let mut dead = VecDeque::from([1u64, 2u64]);
        let mut ended = Vec::new();

        let drain_test = |buffers: &mut BTreeMap<u64, BTreeMap<u32, ()>>,
                          ended: &mut Vec<u64>,
                          id: u64,
                          budget: usize| {
            let Some(chunks) = buffers.get_mut(&id) else { return (0, true) };
            let mut drained = 0usize;
            while drained < budget && chunks.pop_first().is_some() {
                drained += 1;
            }
            if chunks.is_empty() {
                buffers.remove(&id);
                ended.push(id);
                (drained, true)
            } else {
                (drained, false)
            }
        };

        // Calm batch of 16: leaves buffer 1 alive with 4 chunks and buffer 2 untouched.
        let n1 = drain_dead_budgeted(&mut dead, 16, |id, b| drain_test(&mut buffers, &mut ended, id, b));
        assert_eq!(n1, 16);
        assert_eq!(dead, VecDeque::from([1u64, 2u64]));
        assert_eq!(buffers.get(&1).map(BTreeMap::len), Some(4));
        assert_eq!(buffers.get(&2).map(BTreeMap::len), Some(10));
        assert!(ended.is_empty());

        // Next calm batch drains remaining 4 from buffer 1 and all 10 from buffer 2.
        let n2 = drain_dead_budgeted(&mut dead, 16, |id, b| drain_test(&mut buffers, &mut ended, id, b));
        assert_eq!(n2, 14);
        assert!(dead.is_empty());
        assert!(buffers.is_empty());
        assert_eq!(ended, vec![1, 2]);

        // Under pressure (usize::MAX): drains everything in one pass.
        buffers.insert(3, (0..50).map(|c| (c, ())).collect());
        dead.push_back(3);
        let mut ended_p = Vec::new();
        let np = drain_dead_budgeted(&mut dead, usize::MAX, |id, b| drain_test(&mut buffers, &mut ended_p, id, b));
        assert_eq!(np, 50);
        assert!(dead.is_empty());
        assert!(buffers.is_empty());
        assert_eq!(ended_p, vec![3]);
    }

    #[test]
    fn copy_queue_tiles_only_routes_geometry_class() {
        use super::{Class, use_copy_queue_for_class};
        use windows::Win32::Graphics::Direct3D12::D3D12_TILED_RESOURCES_TIER_2;
        assert!(use_copy_queue_for_class(true, Class::Geometry));
        assert!(!use_copy_queue_for_class(true, Class::Structures));
        assert!(!use_copy_queue_for_class(true, Class::Positions));
        assert!(!use_copy_queue_for_class(true, Class::DepthTwins));
        assert!(!use_copy_queue_for_class(false, Class::Geometry));
        assert!(!use_copy_queue_for_class(false, Class::Structures));
        assert!(!use_copy_queue_for_class(false, Class::Positions));
        assert!(!use_copy_queue_for_class(false, Class::DepthTwins));
        assert_eq!(Class::DepthTwins.tier(), D3D12_TILED_RESOURCES_TIER_2.0);
    }

    #[test]
    fn copy_queue_tiles_env_parsing() {
        use crate::host::parse_copy_queue_tiles;
        assert!(parse_copy_queue_tiles(None));
        assert!(parse_copy_queue_tiles(Some("1")));
        assert!(parse_copy_queue_tiles(Some("on")));
        assert!(parse_copy_queue_tiles(Some("true")));
        assert!(!parse_copy_queue_tiles(Some("0")));
        assert!(!parse_copy_queue_tiles(Some("off")));
        assert!(!parse_copy_queue_tiles(Some("FALSE")));
        assert!(!parse_copy_queue_tiles(Some("no")));
        assert!(!parse_copy_queue_tiles(Some("  0 ")));
    }
}

#[cfg(test)]
mod span_tests {
    use super::{round_up_to_chunk, span_chunks};

    #[test]
    fn widths_round_up_to_whole_chunks_without_overflow() {
        assert_eq!(round_up_to_chunk(0, 4), Some(4));
        assert_eq!(round_up_to_chunk(4, 4), Some(4));
        assert_eq!(round_up_to_chunk(5, 4), Some(8));
        assert_eq!(round_up_to_chunk(u64::MAX, 4), None);
        assert_eq!(round_up_to_chunk(1, 0), None);
    }

    #[test]
    fn spans_hold_one_byte_when_empty_and_stop_at_the_buffer_end() {
        assert_eq!(span_chunks(16, 4, 3, 0), Some((0, 0)));
        assert_eq!(span_chunks(16, 4, 3, 2), Some((0, 1)));
        assert_eq!(span_chunks(16, 4, 12, 100), Some((3, 3)));
        assert_eq!(span_chunks(16, 4, 16, 1), None);
        // A zero-length use at the last byte still holds that byte's chunk.
        assert_eq!(span_chunks(16, 4, 15, 0), Some((3, 3)));
        assert_eq!(span_chunks(17, 4, 16, 0), Some((4, 4)));
    }

    #[test]
    fn a_span_whose_end_overflows_covers_the_rest_of_the_buffer() {
        assert_eq!(span_chunks(16, 4, 15, u64::MAX), Some((3, 3)));
        assert_eq!(span_chunks(16, 4, 8, u64::MAX), Some((2, 3)));
    }
}
