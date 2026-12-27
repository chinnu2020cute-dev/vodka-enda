//! The title's alias pool on the host: its resources' host copies share
//! memory where the title has them share physical pages.
//!
//! The title's render targets, the other textures its passes write and its
//! pass-lifetime buffers lie in one reservation, the alias pool, whose
//! address pages show few physical pages: resources whose passes do not
//! overlap are given the same pages.
//! A drive as a Series S had 1,739 MiB of addresses over 360 MiB of pages.
//! A host copy of memory of its own for each resource holds what the
//! addresses come to, not what the pages do: 1,072 MiB for the 530
//! resources used in one run, 1,645 for all 644.
//!
//! Here the pool's resources are placed in one heap, and two of them
//! overlap in it only if the title has them share a physical page. That
//! restriction is what makes the title's own records enough: the title
//! takes a resource into use by a barrier from the undefined layout, with
//! the discard flag or a clear behind it for a texture, and at that barrier
//! puts every resource that shares a page with it back to undefined
//! (`crate::barriers` passes them unchanged), which is what D3D12 asks of
//! resources that share memory. Two resources the title does not have
//! share get no such barriers between them, however far apart their passes
//! are, so they never overlap here. The title's pages cannot be followed
//! page by page: it gives a resource pages that are not next to each
//! other, and a placed resource is one range of its heap. So the layer
//! packs them itself under the restriction, which came to 387 MiB for
//! those 530 resources and 476 for the 644.
//!
//! **Tiled.** A placed resource is one range of its heap, so the packing
//! above held 476-499 MB for 272 MB of the title's pages. Where the host
//! has one heap for any resource and tiled resources of the second tier,
//! the copies are reserved instead and their 64 KiB tiles mapped to the
//! heap's tiles as the title maps its pages ([`tile_layout`], [`map`]):
//! a heap tile for each of the title's pages, each copy's tiles over its
//! pages in address order. The restriction holds tile by tile: a heap tile
//! holds only members that share a page with each other. A copy larger
//! than the title's (a depth and stencil format of 8 bytes for the
//! console's 5) takes tiles past its pages wherever every member there
//! shares with it; what the host refuses to reserve (depth and stencil) is
//! placed whole in the same heap, over the pages of its own. The mappings
//! go to the graphics queue ahead of the next submission's lists
//! ([`send`]). A drive as a Series S: 389 MB for the 644 resources.
//! (larpcity/larp#5693).
//!
//! **The members** are the title's objects at addresses in the pool
//! ([`member`], at `crate::resource` `create_at_address`; [`gone`] at their
//! end). The title places the pool and creates every object of it before
//! any is used, at start-up and again at a frame reset, where it frees the
//! reservation and takes a new one.
//!
//! **The layout** of a reservation is made at the first host copy asked
//! for in it ([`texture`], [`buffer`]): each member's size and alignment
//! from the device, the physical pages under it from `larp_hle`
//! (`crate::regions::pool_pages`), the members packed largest first at the
//! lowest offset where everything they would overlap shares a page with
//! them, and a heap of what that comes to. A host whose heaps hold one kind
//! of resource gets a heap for targets, one for other textures and one for
//! buffers. A member made after the layout, or whose description is not
//! the one laid out, gets memory of its own as before (counted).
//!
//! A placed resource holds its heap (private data), so a layout whose
//! reservation the title freed is dropped here and its heap goes with the
//! last resource in it.
//!
//! Sharing is for a card that has no room for a host copy each
//! (`crate::cardmem::share_pool`); with room, nothing here is used.
//! Even when sharing, the previous scene colour that water samples gets
//! memory of its own by default where the budget permits ([`AliasPolicy`]).
//!
//! Lock order: [`STATE`] is taken under a texture's own lock
//! (`crate::resource` `hosted`); a buffer's copy asks for its place with no
//! lock of `crate::shadow`'s held. Under it only the reservations' lock
//! (`crate::regions`) is taken, and `larp_hle`'s table of pages is
//! asked without waiting for it. A place is fixed per member and nothing
//! is reserved by asking: a copy made and let go unused (another thread's
//! was stored first) leaves nothing behind.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESIDENCY_PRIORITY_HIGH, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_HEAP_TIER_2, D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
    D3D12_TILE_MAPPING_FLAG_NONE, D3D12_TILE_RANGE_FLAG_NONE, D3D12_TILE_RANGE_FLAG_SKIP, D3D12_TILE_RANGE_FLAGS,
    D3D12_TILE_REGION_SIZE, D3D12_TILED_RESOURCE_COORDINATE, D3D12_TILED_RESOURCES_TIER_2, D3D12_TILED_RESOURCES_TIER_3,
    ID3D12Device1, ID3D12Heap, ID3D12Pageable, ID3D12Resource,
};
use windows::core::Interface;

const PAGE: usize = 64 << 10;

/// A title object at an address of the pool.
struct Member {
    /// The object (several may be made at one address; the last is the
    /// member).
    object: usize,
    /// The end of its title memory.
    end: usize,
    /// Its host copy's description (a buffer's: its bytes on 64 KiB), and
    /// the formats a texture's host copy is made castable to
    /// (`crate::formatviews::casts_for`).
    desc: D3D12_RESOURCE_DESC,
    casts: Box<[u32]>,
}

/// Where a member's host copy lies.
struct Place {
    heap: usize,
    offset: u64,
    desc: D3D12_RESOURCE_DESC,
    /// In a layout of tiles: `(heap_idx, local_tile)` for each of its tiles.
    tiles: Option<Arc<[(u16, u32)]>>,
}

/// Where a host copy goes ([`texture`], [`buffer_where`]): placed in a heap at an
/// offset, or reserved with its tiles mapped to the heaps' tiles named
/// ([`map`]) (larpcity/larp#5693).
pub(crate) enum Where {
    Placed(ID3D12Heap, u64),
    Tiled(Arc<[ID3D12Heap]>, Arc<[(u16, u32)]>),
}

/// A reservation's layout.
struct Layout {
    range: (usize, usize),
    /// Which placement of the pool it is of
    /// (`crate::regions::pool_placements`).
    placement: u64,
    heaps: Arc<[ID3D12Heap]>,
    places: HashMap<usize, Place>,
}

#[derive(Default)]
struct State {
    /// By address.
    members: BTreeMap<usize, Member>,
    // An address can be reused before the previous object's final Release.
    // Keep the old membership, without including it in the new layout.
    displaced: crate::host::FastSet<usize>,
    layouts: Vec<Layout>,
    /// Reservations (with their placement) no heap could be made for: not
    /// tried again.
    refused: Vec<(usize, usize, u64)>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

// Since the start.
const LAID_OUT: usize = 0;
const PLACED_TEXTURES: usize = 1;
const PLACED_BUFFERS: usize = 2;
/// A host copy asked for at a pool address that the layout does not have
/// (made after it), and one whose description is not the one laid out.
const LATE: usize = 3;
const UNLIKE: usize = 4;
/// The pages could not be asked without waiting; a heap was refused; a
/// placement was refused (the caller then makes the copy on its own).
const BUSY: usize = 5;
const NO_HEAP: usize = 6;
const REFUSED: usize = 7;
/// A reserved copy with more tiles than laid out (or that could not hold
/// its heap): made on its own.
const MORE_TILES: usize = 8;
const COUNTS: usize = 9;
static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
/// Of the layout made last: members, the bytes of a host copy each, the
/// heaps' bytes.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The title made `object`, of host description `desc`, at `[address,
/// end)` (a buffer's: its bytes on 64 KiB): a member, if the address is in
/// the pool.
/// `casts`: the formats a texture's host copy is made castable to.
pub(crate) fn member(object: usize, address: usize, end: usize, desc: D3D12_RESOURCE_DESC, casts: Box<[u32]>) {
    if crate::regions::pool_range_of(address).is_none() {
        return;
    }
    state().get_or_insert_with(State::default).register(address, Member { object, end, desc, casts });
}

impl State {
    fn register(&mut self, address: usize, member: Member) {
        let object = member.object;
        if let Some(prior) = self.members.insert(address, member)
            && prior.object != object
        {
            self.displaced.insert(prior.object);
        }
    }

    fn remove(&mut self, object: usize, address: usize) -> bool {
        if self.members.get(&address).is_some_and(|m| m.object == object) {
            self.members.remove(&address);
            true
        } else {
            self.displaced.remove(&object)
        }
    }
}

/// Was this a member whose views could still hold a shared heap?
pub(crate) fn gone(object: usize, address: usize) -> bool {
    state().as_mut().is_some_and(|s| s.remove(object, address)) && COUNT[LAID_OUT].load(Relaxed) != 0
}

/// Where the host copy of the texture at `address`, of host description
/// `desc`, goes: placed in a heap or reserved with its tiles mapped
/// (larpcity/larp#5693). `None`: it is made with memory of its own.
pub(crate) fn texture(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<Where> {
    let found = place(address, desc);
    if found.is_some() {
        COUNT[PLACED_TEXTURES].fetch_add(1, Relaxed);
    }
    found
}

/// As [`texture`], for the host copy of the buffer at `address` of `size`
/// bytes (on 64 KiB) (larpcity/larp#5693).
pub(crate) fn buffer_where(address: usize, size: u64) -> Option<Where> {
    let found = place(address, &buffer_desc(size));
    if found.is_some() {
        COUNT[PLACED_BUFFERS].fetch_add(1, Relaxed);
    }
    found
}

/// A placement the host refused: the caller made the copy on its own.
pub(crate) fn refused() {
    COUNT[REFUSED].fetch_add(1, Relaxed);
}

/// `resource`, placed in `heap`, holds it at private-data slot `slot` until
/// the host destroys it. `false` where it cannot be made to (said once).
fn hold_slot(resource: &ID3D12Resource, heap: &ID3D12Heap, slot: u32) -> bool {
    // {8E0B2F64-6C1D-4E57-9A33-51D0C7A4E2B9} + slot
    let key = windows::core::GUID::from_u128(0x8e0b2f64_6c1d_4e57_9a33_51d0c7a4e2b9u128.wrapping_add(u128::from(slot)));
    // SAFETY: a plain call on a live object; the host takes a reference of
    // its own to the heap and releases it when it destroys the resource.
    match unsafe { resource.SetPrivateDataInterface(&key, heap) } {
        Ok(()) => true,
        Err(e) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(error = %e, "alias pool: a resource placed in its heap could not be made to hold the heap: made on its own (said once)"));
            false
        }
    }
}

/// `resource`, placed in `heap`, holds it until the host destroys it.
/// `false` where it cannot be made to (said once): the caller lets the
/// resource go and makes the copy on its own.
pub(crate) fn hold(resource: &ID3D12Resource, heap: &ID3D12Heap) -> bool {
    hold_slot(resource, heap, 0)
}

/// The description of a host buffer of `size` bytes, as
/// `Host::uav_buffer_from` makes it.
pub(crate) fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

fn same(a: &D3D12_RESOURCE_DESC, b: &D3D12_RESOURCE_DESC) -> bool {
    (a.Dimension, a.Width, a.Height, a.DepthOrArraySize, a.MipLevels, a.Format, a.SampleDesc.Count, a.SampleDesc.Quality, a.Flags)
        == (b.Dimension, b.Width, b.Height, b.DepthOrArraySize, b.MipLevels, b.Format, b.SampleDesc.Count, b.SampleDesc.Quality, b.Flags)
}

fn place(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<Where> {
    let range = crate::regions::pool_range_of(address)?;
    if !crate::cardmem::share_pool() {
        return None;
    }
    let placement = crate::regions::pool_placements();
    let mut g = state();
    let s = g.as_mut()?;
    if !s.layouts.iter().any(|l| l.range == range && l.placement == placement) {
        // The layouts of placements before this one go, and of reservations
        // the title freed: their heaps stay with what is still placed in
        // them.
        let live = crate::regions::pool_ranges();
        s.layouts.retain(|l| l.placement == placement && live.contains(&l.range));
        s.refused.retain(|r| r.2 == placement && live.contains(&(r.0, r.1)));
        if s.refused.contains(&(range.0, range.1, placement)) {
            return None;
        }
        match lay_out(&s.members, range, placement) {
            Ok(layout) => s.layouts.push(layout),
            Err(Why::Busy) => {
                COUNT[BUSY].fetch_add(1, Relaxed);
                return None;
            }
            Err(Why::NoHeap) => {
                COUNT[NO_HEAP].fetch_add(1, Relaxed);
                s.refused.push((range.0, range.1, placement));
                return None;
            }
        }
    }
    let layout = s.layouts.iter().find(|l| l.range == range && l.placement == placement)?;
    let Some(place) = layout.places.get(&address) else {
        COUNT[LATE].fetch_add(1, Relaxed);
        return None;
    };
    if !same(&place.desc, desc) {
        COUNT[UNLIKE].fetch_add(1, Relaxed);
        return None;
    }
    Some(match &place.tiles {
        Some(tiles) => Where::Tiled(layout.heaps.clone(), tiles.clone()),
        None => Where::Placed(layout.heaps[place.heap].clone(), place.offset),
    })
}

/// The bytes a reserved texture of `desc` takes in tiles (as the host lays
/// it out in 64 KiB tiles of undefined swizzle).
fn tiled_size(host: &crate::host::Host, desc: &D3D12_RESOURCE_DESC) -> Option<u64> {
    let desc = reserved_desc(desc);
    // SAFETY: a plain query on a live device.
    let info = unsafe { host.device.GetResourceAllocationInfo(0, &[desc]) };
    (info.SizeInBytes != u64::MAX && info.Alignment != 0).then_some(info.SizeInBytes)
}

/// `desc` as a reserved resource is made: a texture in 64 KiB tiles.
pub(crate) fn reserved_desc(desc: &D3D12_RESOURCE_DESC) -> D3D12_RESOURCE_DESC {
    let mut desc = *desc;
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
        desc.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
    }
    desc.Alignment = 0;
    desc
}

/// Mappings to send ahead of the next submission's lists ([`send`]): each
/// resource, its heap, the tile count covered, and coalesced heap ranges
/// (`flags` is `Some` with `D3D12_TILE_RANGE_FLAG_SKIP` entries when a
/// reserved resource spans multiple alias-pool heaps).
struct Mapping {
    resource: ID3D12Resource,
    heap: ID3D12Heap,
    tiles: u32,
    starts: Vec<u32>,
    counts: Vec<u32>,
    flags: Option<Vec<D3D12_TILE_RANGE_FLAGS>>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Mapping {}

static MAPPINGS: Mutex<Vec<Mapping>> = Mutex::new(Vec::new());
static MAPPINGS_DUE: AtomicBool = AtomicBool::new(false);

struct HeapBatch {
    heap_idx: u16,
    has_skips: bool,
    starts: Vec<u32>,
    counts: Vec<u32>,
    flags: Vec<D3D12_TILE_RANGE_FLAGS>,
}

/// The heap tiles `tiles` names, as ranges of tiles next to each other.
fn ranges(tiles: &[u32]) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    for &t in tiles {
        match out.last_mut() {
            Some((first, count)) if *first + *count == t => *count += 1,
            _ => out.push((t, 1)),
        }
    }
    out
}

/// Groups `(heap_idx, local_tile)` entries into one `UpdateTileMappings` batch
/// per distinct heap, using the no-flags contiguous-run fast path when a
/// resource lives in a single heap and `D3D12_TILE_RANGE_FLAG_SKIP` ranges
/// when it spans multiple heaps.
fn heap_mapping_batches(tiles: &[(u16, u32)]) -> Vec<HeapBatch> {
    let mut heap_ids: Vec<u16> = tiles.iter().map(|&(h, _)| h).collect();
    heap_ids.sort_unstable();
    heap_ids.dedup();
    if heap_ids.len() == 1 {
        let local: Vec<u32> = tiles.iter().map(|&(_, t)| t).collect();
        let (starts, counts): (Vec<u32>, Vec<u32>) = ranges(&local).into_iter().unzip();
        return vec![HeapBatch {
            heap_idx: heap_ids[0],
            has_skips: false,
            starts,
            counts,
            flags: Vec::new(),
        }];
    }
    heap_ids
        .into_iter()
        .map(|h| {
            let mut starts: Vec<u32> = Vec::new();
            let mut counts: Vec<u32> = Vec::new();
            let mut flags: Vec<D3D12_TILE_RANGE_FLAGS> = Vec::new();
            for &(th, local) in tiles {
                if th == h {
                    if let (Some(&first), Some(count), Some(&flag)) = (starts.last(), counts.last_mut(), flags.last())
                        && flag == D3D12_TILE_RANGE_FLAG_NONE
                        && first + *count == local
                    {
                        *count += 1;
                    } else {
                        starts.push(local);
                        counts.push(1);
                        flags.push(D3D12_TILE_RANGE_FLAG_NONE);
                    }
                } else if let (Some(count), Some(&flag)) = (counts.last_mut(), flags.last())
                    && flag == D3D12_TILE_RANGE_FLAG_SKIP
                {
                    *count += 1;
                } else {
                    starts.push(0);
                    counts.push(1);
                    flags.push(D3D12_TILE_RANGE_FLAG_SKIP);
                }
            }
            HeapBatch { heap_idx: h, has_skips: true, starts, counts, flags }
        })
        .collect()
}

/// Reserved `resource` ([`Where::Tiled`]) gets its tiles mapped to `heaps` as
/// `(heap_idx, local_tile)` entries name, on the graphics queue ahead of the
/// next submission's lists ([`send`]), and holds every heap it maps
/// ([`hold_slot`]). `false` where it has more tiles than laid out, references
/// an out-of-range heap, or cannot hold a heap: the caller lets it go and
/// makes the copy on its own.
pub(crate) fn map(resource: &ID3D12Resource, heaps: &[ID3D12Heap], tiles: &[(u16, u32)]) -> bool {
    let Some(host) = crate::host::host() else { return false };
    let mut count = 0u32;
    // SAFETY: a plain query on a live reserved resource; only the count is
    // asked for.
    unsafe { host.device.GetResourceTiling(resource, Some(&mut count), None, None, None, 0, std::ptr::null_mut()) };
    if count == 0 || count as usize > tiles.len() {
        COUNT[MORE_TILES].fetch_add(1, Relaxed);
        return false;
    }
    let batches = heap_mapping_batches(&tiles[..count as usize]);
    let mut pending: Vec<Mapping> = Vec::with_capacity(batches.len());
    for (slot, batch) in batches.into_iter().enumerate() {
        let Some(heap) = heaps.get(usize::from(batch.heap_idx)) else {
            COUNT[MORE_TILES].fetch_add(1, Relaxed);
            return false;
        };
        if !hold_slot(resource, heap, slot as u32) {
            COUNT[MORE_TILES].fetch_add(1, Relaxed);
            return false;
        }
        pending.push(Mapping {
            resource: resource.clone(),
            heap: heap.clone(),
            tiles: count,
            starts: batch.starts,
            counts: batch.counts,
            flags: batch.has_skips.then_some(batch.flags),
        });
    }
    MAPPINGS.lock().unwrap_or_else(|e| e.into_inner()).extend(pending);
    MAPPINGS_DUE.store(true, Release);
    true
}

/// The mappings made since the last submission ([`map`]), on the graphics
/// queue ahead of this one's lists (`Host::submit`, as `crate::sparse`'s):
/// new mappings, which nothing sent before reaches.
pub(crate) fn send(host: &crate::host::Host) {
    if !MAPPINGS_DUE.swap(false, Acquire) {
        return;
    }
    let mappings = std::mem::take(&mut *MAPPINGS.lock().unwrap_or_else(|e| e.into_inner()));
    if mappings.is_empty() {
        return;
    }
    let t0 = crate::host::hitch_detail_on().then(std::time::Instant::now);
    let count = mappings.len() as u64;
    host.tiles_send(false, |queue| {
        for m in &mappings {
            let first = [D3D12_TILED_RESOURCE_COORDINATE::default()];
            let size = [D3D12_TILE_REGION_SIZE { NumTiles: m.tiles, UseBox: false.into(), ..Default::default() }];
            // SAFETY: our queue, a live reserved resource and heap; one
            // region of every tile of the resource, from its first, in the
            // resource's tile order; ranges as many as their arrays, inside
            // the heap (laid out so).
            unsafe {
                queue.UpdateTileMappings(
                    &m.resource,
                    1,
                    Some(first.as_ptr()),
                    Some(size.as_ptr()),
                    &m.heap,
                    m.starts.len() as u32,
                    m.flags.as_ref().map(|f| f.as_ptr()),
                    Some(m.starts.as_ptr()),
                    Some(m.counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
        }
    });
    // Signal `tiles_fence` on the graphics queue after all alias-pool tile
    // mappings so the copy queue (`Host::copies_behind_tiles` in `small_send`)
    // waits for both the tile mappings and any earlier graphics flights using
    // those physical tiles before copying into a newly mapped tiled buffer.
    host.geometry_tiles_sent();
    if let Some(t0) = t0 {
        crate::host::note_hitch_detail_us(crate::host::HITCH_POOL_SEND, t0.elapsed().as_micros() as u64);
        crate::host::note_hitch_detail_us(crate::host::HITCH_POOL_TILES, count);
    }
}

enum Why {
    Busy,
    NoHeap,
}

/// Which heap a resource of `desc` goes in on a host whose heaps hold one
/// kind: targets, other textures, buffers.
fn kind(desc: &D3D12_RESOURCE_DESC) -> usize {
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        2
    } else if (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)).0 != 0 {
        0
    } else {
        1
    }
}

/// Which members keep memory of their own even where the title has them
/// share a page. Even a whole-page overlap can destroy the previous frame's
/// R11G11B10_FLOAT scene colour that water samples (blue and cyan
/// artifacts), so that format is kept apart by default, on both packers,
/// without turning sharing off for the rest. The byte and HDR limits below
/// can only restrict sharing further.
///
/// `LARP_ALIAS_OWN`: DXGI format numbers kept apart (default `26`; empty
/// turns just this rule off), `LARP_ALIAS_WHOLE`: formats that share only
/// where they overlap on every page, `LARP_ALIAS_SHARE_MIN`: the least
/// fraction of the smaller member's pages two members must share (default
/// 0).
#[derive(Clone, Debug)]
struct AliasPolicy {
    own: Vec<i32>,
    whole: Vec<i32>,
    min: f64,
    /// The default rule: kept only where the card has room for it.
    automatic: bool,
}

impl AliasPolicy {
    fn new(own: Option<&str>, whole: Option<&str>, min: Option<&str>) -> Self {
        let formats = |text: &str| {
            text.split(|c: char| c == ',' || c.is_whitespace()).filter_map(|v| v.parse::<i32>().ok()).collect()
        };
        Self {
            own: own.map_or_else(|| vec![windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R11G11B10_FLOAT.0], formats),
            whole: whole.map_or_else(Vec::new, formats),
            // Members already get memory of their own on roomy cards; the
            // overlap threshold is not raised on tight budgets.
            min: min.and_then(|v| v.trim().parse::<f64>().ok()).filter(|v| v.is_finite()).unwrap_or(0.0).clamp(0.0, 1.0),
            automatic: own.is_none(),
        }
    }

    fn current() -> &'static Self {
        static POLICY: std::sync::LazyLock<AliasPolicy> = std::sync::LazyLock::new(|| {
            AliasPolicy::new(
                std::env::var("LARP_ALIAS_OWN").ok().as_deref(),
                std::env::var("LARP_ALIAS_WHOLE").ok().as_deref(),
                std::env::var("LARP_ALIAS_SHARE_MIN").ok().as_deref(),
            )
        });
        &POLICY
    }

    /// Which members may share memory: counted in distinct shared title
    /// pages against the smaller member's own page count. The tile packer
    /// also goes by the pages directly, so a member kept apart there loses
    /// its pages too (`pages` cleared) or the matrix alone would not keep it
    /// apart.
    fn sharing<P: Copy + Eq + std::hash::Hash>(
        &self,
        formats: &[i32],
        pages: &mut [Vec<P>],
        by_page: &HashMap<P, Vec<usize>>,
        tiled: bool,
    ) -> Vec<Vec<bool>> {
        let n = pages.len();
        let mut shares = vec![vec![false; n]; n];
        let own: Vec<_> = formats.iter().map(|f| self.own.contains(f)).collect();
        if self.min == 0.0 && self.whole.is_empty() {
            // The usual walk over the pages, with no fractions to count.
            for there in by_page.values() {
                for &i in there {
                    if own[i] {
                        if tiled {
                            pages[i].clear();
                        }
                    } else {
                        for &j in there {
                            shares[i][j] = i != j && !own[j];
                        }
                    }
                }
            }
            return shares;
        }
        let whole: Vec<_> = formats.iter().map(|f| self.whole.contains(f)).collect();
        let mut detach = own.clone();
        let mut counts = vec![0usize; n];
        for i in 0..n {
            if own[i] {
                continue;
            }
            counts.fill(0);
            for page in &pages[i] {
                for &j in &by_page[page] {
                    counts[j] += 1;
                }
            }
            for j in i + 1..n {
                if own[j] || counts[j] == 0 {
                    continue;
                }
                let smaller = if pages[i].len() <= pages[j].len() { i } else { j };
                let fraction = counts[j] as f64 / pages[smaller].len() as f64;
                let min = if whole[i] || whole[j] { 1.0 } else { self.min };
                if fraction >= min {
                    shares[i][j] = true;
                    shares[j][i] = true;
                } else {
                    detach[smaller] = true;
                }
            }
        }
        if tiled {
            for (indices, detach) in pages.iter_mut().zip(detach) {
                if detach {
                    indices.clear();
                }
            }
        }
        shares
    }

    /// The bytes the rule adds: only the members kept apart can add to the
    /// heaps, which a layout without the rule has to make as well. (Charging
    /// the whole pool here refused the rule on most cards under 10 GiB.)
    fn protected_bytes(&self, members: impl Iterator<Item = (i32, u64)>) -> u64 {
        members.filter_map(|(format, size)| self.own.contains(&format).then_some(size)).sum()
    }

    /// Whether the card has room for `bytes` more with the streamed
    /// textures' reserve kept; always for a rule the player set.
    fn fits(&self, memory: Option<crate::cardmem::Figures>, bytes: u64) -> bool {
        !self.automatic
            || memory.is_some_and(|f| bytes <= f.target().saturating_sub(f.used).saturating_sub(f.reserve()))
    }
}

/// The layout of reservation `range`, the pool's `placement`th, for
/// `members` (module comment): with the members of [`AliasPolicy`] kept
/// apart, or, where the default rule finds no room or heap, without.
fn lay_out(members: &BTreeMap<usize, Member>, range: (usize, usize), placement: u64) -> Result<Layout, Why> {
    let policy = AliasPolicy::current();
    match try_layout(members, range, placement, policy) {
        Err(Why::NoHeap)
            if policy.automatic
                && members.range(range.0..range.1).any(|(_, m)| policy.own.contains(&m.desc.Format.0)) =>
        {
            // Retry before any place is published: never every member in
            // memory of its own on a small card for the sake of the rule.
            tracing::warn!("alias pool: retrying without automatic R11G11B10 isolation");
            let fallback = AliasPolicy { own: Vec::new(), automatic: false, ..policy.clone() };
            try_layout(members, range, placement, &fallback)
        }
        result => result,
    }
}

/// Page key for alias-pool sharing and tile packing. In tiled layouts,
/// linear buffers (`Dimension == BUFFER`) and opaque-swizzled textures
/// (`64KB_UNDEFINED_SWIZZLE`) live in separate page namespaces so a buffer
/// and a texture never share 64 KiB host tiles: D3D12 texture tile swizzle
/// order and AMD DCC/compression metadata do not match Xbox physical page
/// layout, so partial buffer/texture overlap corrupts retained GI and
/// reflection data on RDNA 4, while buffer-buffer and texture-texture
/// sharing remain 1:1 with console pages. Placed layouts keep the unified
/// namespace because `LARP_ALIAS_OVERLAP_LIMIT` already bounds partial
/// host overlaps.
fn pool_page_key(tiled: bool, is_buffer: bool, page: [usize; 2]) -> (bool, [usize; 2]) {
    (tiled && is_buffer, page)
}

fn try_layout(
    members: &BTreeMap<usize, Member>,
    range: (usize, usize),
    placement: u64,
    policy: &AliasPolicy,
) -> Result<Layout, Why> {
    let host = crate::host::host().ok_or(Why::NoHeap)?;
    let pages = crate::regions::pool_pages(range.0, range.1).ok_or(Why::Busy)?;
    // (The pages come in address order.)
    let under = |from: usize, to: usize| {
        let first = pages.partition_point(|p| p.0 < from & !(PAGE - 1));
        pages[first..].iter().take_while(move |p| p.0 < to).map(|p| p.1)
    };
    struct One {
        address: usize,
        desc: D3D12_RESOURCE_DESC,
        size: u64,
        alignment: u64,
        heap: usize,
        /// Console byte span and per-page sub-ranges (`larpcity/larp#1816`).
        bytes: u64,
        spans: Vec<([usize; 2], usize, usize)>,
    }
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query into a structure of the size given.
    let one_heap = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            (&raw mut options).cast(),
            size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() as u32,
        )
    }
    .is_ok()
        && options.ResourceHeapTier.0 >= D3D12_RESOURCE_HEAP_TIER_2.0;
    // Tiles (module comment, "Tiled"): one heap of any resource, every tile
    // of a reserved texture mapped (3D textures need the third tier).
    let tier = options.TiledResourcesTier.0;
    // Measured on Windows NVIDIA, RX 6600 (RDNA 2), RX 7800 XT (RDNA 3,
    // Redline v0.2.1), and RX 9070 XT (RDNA 4): native Windows AMD defaults
    // to tiled layout with disjoint buffer/texture tile namespaces
    // (`pool_page_key`); `LARP_ALIAS_TILED_AMD=0` forces placed. Wine always
    // keeps placed layout.
    let tiled = alias_tiled_allowed(
        alias_tiled(),
        host.is_amd() && alias_tiled_amd(),
        one_heap,
        tier,
        host.is_amd(),
        crate::host::on_wine(),
    );
    if host.is_amd() && tiled {
        static LOGGED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        LOGGED.get_or_init(|| {
            tracing::info!(tier, "alias pool: using tiled layout on AMD (LARP_ALIAS_TILED_AMD)");
        });
    }
    let mut ones: Vec<One> = Vec::new();
    let mut by_page: HashMap<(bool, [usize; 2]), Vec<usize>> = HashMap::new();
    // Each member's page keys, in address order, each once.
    let mut pages_of: Vec<Vec<(bool, [usize; 2])>> = Vec::new();
    for (&address, m) in members.range(range.0..range.1) {
        let is_buffer = m.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
        // One the title gave no pages has no memory of the pool's.
        let mut its: Vec<(bool, [usize; 2])> = Vec::new();
        for page in under(address, m.end) {
            let key = pool_page_key(tiled, is_buffer, page);
            if !its.contains(&key) {
                its.push(key);
            }
        }
        if its.is_empty() {
            continue;
        }
        let (size, alignment) = if is_buffer {
            (m.desc.Width.next_multiple_of(PAGE as u64), PAGE as u64)
        } else {
            // SAFETY: a plain query on a live device.
            let info = unsafe { host.device.GetResourceAllocationInfo(0, &[m.desc]) };
            if info.SizeInBytes == u64::MAX || info.Alignment == 0 {
                continue;
            }
            // What it takes made castable, where the host says: no less
            // than that; and laid out in tiles, where tiles are used.
            let castable = castable_info(host, &m.desc, &m.casts);
            let in_tiles = tiled.then(|| tiled_size(host, &m.desc)).flatten();
            (
                info.SizeInBytes.max(castable.map_or(0, |c| c.0)).max(in_tiles.unwrap_or(0)),
                info.Alignment.max(castable.map_or(0, |c| c.1)).max(PAGE as u64),
            )
        };
        for &page in &its {
            by_page.entry(page).or_default().push(ones.len());
        }
        pages_of.push(its);
        let first = pages.partition_point(|p| p.0 < address & !(PAGE - 1));
        let spans = pages[first..]
            .iter()
            .take_while(|p| p.0 < m.end)
            .map(|p| (p.1, address.max(p.0) - p.0, m.end.min(p.0 + PAGE) - p.0))
            .collect();
        ones.push(One {
            address,
            desc: m.desc,
            size,
            alignment,
            heap: if one_heap { 0 } else { kind(&m.desc) },
            bytes: (m.end - address) as u64,
            spans,
        });
    }
    let formats: Vec<_> = ones.iter().map(|o| o.desc.Format.0).collect();
    let mut shares = policy.sharing(&formats, &mut pages_of, &by_page, tiled);
    // Issue #215 / larpcity #1816 (hasmangreg, ivorycrayon): two alias-pool members
    // that share a console physical page usually overlap on only part of their bytes,
    // and the title reads retained bytes from the non-overlapping part even across an
    // UNDEFINED barrier. Allowing arbitrary host overlap overwrote those bytes and
    // produced bright red/blue/purple outlines along water edges and silhouettes over
    // water. Limit host overlap to each pair's common console bytes scaled to host size.
    //
    // PR #443 (rison1337, issues #295 / #322): even with exact guest page overlap,
    // the shoreline RGBA32F UAV and R11G11B10_FLOAT RT+UAV have incompatible opaque
    // native layouts when only partially overlapping — keep them disjoint on both
    // the tiled (#5693) and placed packers.
    let limit_overlap = !tiled && alias_overlap_limit();
    let common_bytes = |a: &One, b: &One| -> u64 {
        let mut total = 0u64;
        for &(pa, a0, a1) in &a.spans {
            for &(pb, b0, b1) in &b.spans {
                if pa == pb && a1.min(b1) > a0.max(b0) {
                    total += (a1.min(b1) - a0.max(b0)) as u64;
                }
            }
        }
        total
    };
    let mut isolate_tiled: Vec<usize> = Vec::new();
    for i in 0..ones.len() {
        for j in (i + 1)..ones.len() {
            if !shares[i][j] {
                continue;
            }
            if is_shoreline_float_pair(&ones[i].desc, &ones[j].desc) {
                let common = common_bytes(&ones[i], &ones[j]);
                if incompatible_float_alias((&ones[i].desc, ones[i].bytes), (&ones[j].desc, ones[j].bytes), common) {
                    shares[i][j] = false;
                    shares[j][i] = false;
                    if tiled {
                        // Detach the smaller member from shared guest page indices so
                        // `tile_layout` allocates tiles using `shares` and never maps
                        // it onto any tile occupied by its incompatible partner.
                        let smaller = if ones[i].size <= ones[j].size { i } else { j };
                        if !isolate_tiled.contains(&smaller) {
                            isolate_tiled.push(smaller);
                        }
                    }
                }
            }
        }
    }
    for i in isolate_tiled {
        pages_of[i].clear();
    }
    let common: Vec<Vec<u64>> = if limit_overlap {
        let mut on_page: HashMap<[usize; 2], Vec<(usize, usize, usize)>> = HashMap::new();
        for (i, one) in ones.iter().enumerate() {
            for &(page, lo, hi) in &one.spans {
                on_page.entry(page).or_default().push((i, lo, hi));
            }
        }
        let mut c = vec![vec![0u64; ones.len()]; ones.len()];
        for there in on_page.values() {
            for &(i, a0, a1) in there {
                for &(j, b0, b1) in there {
                    if i != j && a1.min(b1) > a0.max(b0) {
                        c[i][j] += (a1.min(b1) - a0.max(b0)) as u64;
                    }
                }
            }
        }
        c
    } else {
        Vec::new()
    };
    let heaps_n = if one_heap { 1 } else { 3 };
    let mut tile_maps: Vec<Option<Arc<[(u16, u32)]>>> = vec![None; ones.len()];
    let (offsets, heap_of, placed, heap_kinds) = if tiled {
        // Tiles (module comment, "Tiled"): what cannot be reserved (depth
        // and stencil, which the host refuses in tiles; a 3D texture under
        // the third tier) is placed whole in the same heap family, and the
        // flat tile range is split into `<= LARP_ALIAS_HEAP_MAX_MB` heaps
        // without straddling any whole placed member so WDDM never spills a
        // monolithic multi-GiB heap under VRAM fragmentation.
        let whole: Vec<bool> = ones
            .iter()
            .map(|o| {
                (o.desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL).0 != 0
                    || (o.desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D && tier < D3D12_TILED_RESOURCES_TIER_3.0)
            })
            .collect();
        let sizes: Vec<(u64, u64)> = ones.iter().map(|o| (o.size, o.alignment)).collect();
        let (mut offsets, maps, top) = tile_layout(&sizes, &whole, &pages_of, &shares);
        let max_heap_bytes = alias_heap_max_bytes();
        let whole_ranges: Vec<(u64, u64)> = (0..ones.len())
            .filter(|&i| whole[i])
            .map(|i| (offsets[i] / PAGE as u64, (offsets[i] + ones[i].size).div_ceil(PAGE as u64)))
            .collect();
        let align_tiles = (0..ones.len())
            .filter(|&i| whole[i])
            .map(|i| ones[i].alignment / PAGE as u64)
            .max()
            .unwrap_or(1)
            .max(1);
        let chunks = split_tile_heaps(top, &whole_ranges, align_tiles, max_heap_bytes);
        if chunks.len() > u16::MAX as usize {
            return Err(Why::NoHeap);
        }
        let mut heap_of = vec![0usize; ones.len()];
        let mut placed_heaps: Vec<Vec<(u64, u64, usize)>> = chunks
            .iter()
            .map(|&(s, e)| vec![(0, (e - s) * PAGE as u64, usize::MAX)])
            .collect();
        for i in (0..ones.len()).filter(|&i| whole[i]) {
            let h = chunks.partition_point(|&(_, end)| end <= offsets[i] / PAGE as u64);
            let local_off = offsets[i] - chunks[h].0 * PAGE as u64;
            heap_of[i] = h;
            offsets[i] = local_off;
            placed_heaps[h].push((local_off, local_off + ones[i].size, i));
        }
        for (i, map) in maps.into_iter().enumerate() {
            tile_maps[i] = map.map(|m| {
                let translated: Vec<(u16, u32)> = m
                    .into_iter()
                    .map(|t| {
                        let tg = u64::from(t);
                        let h = chunks.partition_point(|&(_, end)| end <= tg);
                        (h as u16, (tg - chunks[h].0) as u32)
                    })
                    .collect();
                translated.into()
            });
        }
        let heap_kinds = vec![0; chunks.len()];
        (offsets, heap_of, placed_heaps, heap_kinds)
    } else {
        let items: Vec<PlacedItem> = ones
            .iter()
            .map(|o| PlacedItem { size: o.size, alignment: o.alignment, kind: o.heap, address: o.address })
            .collect();
        let max_heap_bytes = alias_heap_max_bytes();
        if limit_overlap {
            // Largest first, each at the lowest offset where everything placed
            // that it would overlap shares a page with it, by no more than the
            // common-byte limit above.
            let allow = |i: usize, j: usize| -> u64 {
                let (a, b) = (&ones[i], &ones[j]);
                let common = common[i][j];
                if incompatible_float_alias((&a.desc, a.bytes), (&b.desc, b.bytes), common) {
                    return 0;
                }
                allowed_overlap(common, a.bytes, a.size, b.bytes, b.size)
            };
            pack_placed(&items, heaps_n, max_heap_bytes, |i, j, ov| shares[i][j] && ov <= allow(i, j))
        } else {
            pack_placed(&items, heaps_n, max_heap_bytes, |i, j, _| shares[i][j])
        }
    };
    let heap_flag = |k: usize| -> D3D12_HEAP_FLAGS {
        if one_heap {
            D3D12_HEAP_FLAG_NONE
        } else {
            match k {
                0 => D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
                1 => D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
                _ => D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            }
        }
    };
    let protected_bytes = policy.protected_bytes(ones.iter().map(|o| (o.desc.Format.0, o.size)));
    if protected_bytes != 0 && policy.automatic {
        let memory = crate::cardmem::figures();
        if !policy.fits(memory, protected_bytes) {
            tracing::info!(protected_bytes, ?memory, "alias pool: isolated layout cannot confirm streaming headroom");
            return Err(Why::NoHeap);
        }
    }
    let mut heaps: Vec<ID3D12Heap> = Vec::new();
    let mut held = 0u64;
    for (n, there) in placed.iter().enumerate() {
        let top = there.iter().map(|p| p.1).max().unwrap_or(0).max(PAGE as u64).next_multiple_of(PAGE as u64);
        let alignment =
            there.iter().map(|p| ones.get(p.2).map_or(PAGE as u64, |o| o.alignment)).max().unwrap_or(PAGE as u64);
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: top.next_multiple_of(alignment),
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: alignment,
            Flags: heap_flag(heap_kinds[n]),
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
        let Some(heap) = made.as_ref().ok().and(heap) else {
            tracing::warn!(
                error = ?made.err(),
                bytes = desc.SizeInBytes,
                "alias pool: no heap for its host copies: each gets memory of its own"
            );
            return Err(Why::NoHeap);
        };
        crate::hostmem::heap(crate::hostmem::Pool::AliasPool, &heap);
        crate::host::name(&heap, || format!("the alias pool {:#x}+{:#x}, heap {n}", range.0, range.1 - range.0));
        // larpcity #3789 / #4650: the pool's members are the title's render targets and
        // depth buffers. Left at WDDM's default priority on cards under 10 GiB, this heap
        // (about 0.5 GiB) is the first thing the system moves to PC memory when a new heap
        // needs room, and the wait for the card then stays at ~100 ms a frame (#4650:
        // 25.9 -> 7.7 fps without it, 26.5 -> 18-20 fps with it). Keep it at HIGH, as
        // LarpCity does since v1.3.1-rc.2 (`LARP_RESIDENCY_ALIAS_POOL`, default on, `0`
        // turns it off).
        if alias_pool_high()
            && let Ok(dev1) = host.device.cast::<ID3D12Device1>()
            && let Ok(pageable) = heap.cast::<ID3D12Pageable>()
        {
            let objects = [Some(pageable)];
            let priorities = [D3D12_RESIDENCY_PRIORITY_HIGH];
            // SAFETY: single valid heap pageable and matching priority pointer.
            let _ = unsafe { dev1.SetResidencyPriority(1, objects.as_ptr(), priorities.as_ptr()) };
        }
        held += desc.SizeInBytes;
        heaps.push(heap);
    }
    let own: u64 = ones.iter().map(|o| o.size).sum();
    COUNT[LAID_OUT].fetch_add(1, Relaxed);
    LAST[0].store(ones.len() as u64, Relaxed);
    LAST[1].store(own, Relaxed);
    LAST[2].store(held, Relaxed);
    let distinct_title_pages = by_page
        .keys()
        .map(|&(_, page)| page)
        .collect::<std::collections::HashSet<_>>()
        .len();
    // Once a layout (a few a run): at info, as the card memory summary.
    tracing::info!(
        own_formats = ?policy.own, whole_formats = ?policy.whole, minimum = policy.min, protected_bytes,
        split_mb = (by_page.len().saturating_sub(distinct_title_pages) * PAGE) >> 20,
        "alias pool: {:#x}+{:#x} laid out on the host: {} members of {} with pages under them, {} MB with memory of its \
         own each, {} MB in {} heap(s) of {} (the title's pages: {} MB), members overlapping only where the title has \
         them share a page",
        range.0,
        range.1 - range.0,
        ones.len(),
        members.range(range.0..range.1).count(),
        own >> 20,
        held >> 20,
        heaps.len(),
        if tiled { "tiles" } else { "placed resources" },
        (distinct_title_pages * PAGE) >> 20,
    );
    let places = ones
        .iter()
        .zip(tile_maps)
        .enumerate()
        .map(|(i, (o, tiles))| (o.address, Place { heap: heap_of[i], offset: offsets[i], desc: o.desc, tiles }))
        .collect();
    Ok(Layout { range, placement, heaps: heaps.into(), places })
}

/// Splits a tiled alias pool's flat tile range `[0, top)` into contiguous
/// heap chunks capped at `max_heap_bytes` (`LARP_ALIAS_HEAP_MAX_MB`; `0`
/// keeps one heap), never splitting any `whole` placed member
/// `[start_tile, end_tile)` and aligning chunk starts to `align_tiles` so
/// local byte offsets keep their D3D12 placement alignment.
fn split_tile_heaps(top: u64, wholes: &[(u64, u64)], align_tiles: u64, max_heap_bytes: u64) -> Vec<(u64, u64)> {
    if top == 0 {
        return vec![(0, 1)];
    }
    if max_heap_bytes == 0 {
        return vec![(0, top)];
    }
    let align = align_tiles.max(1);
    let max_tiles = (max_heap_bytes / PAGE as u64).max(align);
    if top <= max_tiles {
        return vec![(0, top)];
    }
    let mut out = Vec::new();
    let mut cur = 0u64;
    while cur < top {
        let mut end = (cur + max_tiles).min(top);
        if end < top {
            end = (end / align) * align;
            if end <= cur {
                end = (cur + align).min(top);
            }
        }
        while let Some(&(ws, we)) = wholes.iter().find(|&&(ws, we)| ws < end && end < we) {
            let pulled = (ws / align) * align;
            if pulled <= cur {
                end = we.next_multiple_of(align).min(top);
                while let Some(&(_, we2)) = wholes.iter().find(|&&(ws2, we2)| ws2 < end && end < we2) {
                    let next = we2.next_multiple_of(align).min(top);
                    if next <= end {
                        break;
                    }
                    end = next;
                }
                break;
            }
            end = pulled;
        }
        out.push((cur, end));
        cur = end;
    }
    out
}

/// The layout of a heap of tiles for members of `sizes` (bytes, alignment),
/// the title's pages under each (`pages_of`, in address order, each once)
/// and which share a page (`shares`): each member's offset (of one placed
/// `whole`, else 0), each other one's heap tile for each of its tiles, and
/// the heap's tiles.
///
/// Every heap tile has the members on it, and a member goes on a tile only
/// if it shares a page with every member there: so two members overlap
/// only where the title has them share a page, as placed members do
/// ([`pack`]), tile by tile. A heap tile stands for each of the title's
/// pages, ordered first by the pages of the whole members, in address
/// order, so that one finds its own pages next to each other; a member in
/// tiles maps its tiles to its pages in address order. Then the whole
/// members, largest first, each at the lowest offset on its alignment
/// where every tile takes it; then the tiles a member has past its pages
/// (the host's copy larger than the title's), each at the first tile that
/// takes it, new tiles past the end where none does.
fn tile_layout<P: Copy + Eq + Ord + std::hash::Hash>(
    sizes: &[(u64, u64)],
    whole: &[bool],
    pages_of: &[Vec<P>],
    shares: &[Vec<bool>],
) -> (Vec<u64>, Vec<Option<Vec<u32>>>, u64) {
    let tile = PAGE as u64;
    let n = sizes.len();
    let tiles_of = |i: usize| sizes[i].0.div_ceil(tile) as usize;
    // The members in tiles over each page (a member's pages past its tiles
    // are not its).
    let mut over: HashMap<P, Vec<usize>> = HashMap::new();
    for i in (0..n).filter(|&i| !whole[i]) {
        for &page in pages_of[i].iter().take(tiles_of(i)) {
            over.entry(page).or_default().push(i);
        }
    }
    let mut index: HashMap<P, u32> = HashMap::new();
    let mut on: Vec<Vec<usize>> = Vec::new();
    let fits = |there: &[usize], i: usize| there.iter().all(|&j| j == i || shares[i][j]);
    // The whole members first, largest first, each at the lowest offset on
    // its alignment where every tile takes it; a page of its not given a
    // tile yet goes on the tile it lies on there (with the members over
    // it), so the members over its pages share its tiles.
    let mut offsets = vec![0u64; n];
    let mut wholes: Vec<usize> = (0..n).filter(|&i| whole[i]).collect();
    wholes.sort_by_key(|&i| (std::cmp::Reverse(sizes[i].0), i));
    let empty = Vec::new();
    for i in wholes {
        let (count, step) = (tiles_of(i), (sizes[i].1 / tile).max(1) as usize);
        let pages = &pages_of[i];
        let takes = |at: usize| {
            (0..count).all(|k| {
                let there = on.get(at + k).unwrap_or(&empty);
                let fresh = pages.get(k).filter(|p| !index.contains_key(*p));
                fits(there, i)
                    && fresh.is_none_or(|p| {
                        over.get(p).unwrap_or(&empty).iter().all(|&m| !there.contains(&m) && fits(there, m))
                    })
            })
        };
        let mut at = 0;
        while !takes(at) {
            at += step;
        }
        if on.len() < at + count {
            on.resize(at + count, Vec::new());
        }
        for k in 0..count {
            on[at + k].push(i);
            if let Some(&page) = pages.get(k)
                && !index.contains_key(&page)
            {
                index.insert(page, (at + k) as u32);
                on[at + k].extend(over.get(&page).unwrap_or(&empty));
            }
        }
        offsets[i] = at as u64 * tile;
    }
    // Every other page, in the order of their names, on the first tile
    // whose members all share a page with every member over it (a whole
    // one's past its own pages, mostly), else on a new tile.
    let mut rest: Vec<P> = over.keys().filter(|p| !index.contains_key(*p)).copied().collect();
    rest.sort_unstable();
    let whole_tiles = on.len();
    for page in rest {
        let members = &over[&page];
        // (Never a tile a member over it is on already: two of its own
        // tiles would be one.)
        let at = (0..whole_tiles).find(|&t| members.iter().all(|&m| !on[t].contains(&m) && fits(&on[t], m)));
        let at = at.unwrap_or_else(|| {
            on.push(Vec::new());
            on.len() - 1
        });
        index.insert(page, at as u32);
        on[at].extend(members);
    }
    // The tiles of members in tiles over their pages.
    let mut maps: Vec<Option<Vec<u32>>> = vec![None; n];
    for i in (0..n).filter(|&i| !whole[i]) {
        maps[i] = Some(pages_of[i].iter().take(tiles_of(i)).map(|p| index[p]).collect());
    }
    let takes = |on: &[Vec<usize>], t: usize, i: usize| on.get(t).is_none_or(|there| fits(there, i));
    for i in 0..n {
        let Some(map) = maps[i].as_mut() else { continue };
        let mut t = 0;
        while map.len() < tiles_of(i) {
            if t == on.len() {
                on.push(Vec::new());
            }
            if !on[t].contains(&i) && takes(&on, t, i) {
                on[t].push(i);
                map.push(t as u32);
            }
            t += 1;
        }
    }
    (offsets, maps, on.len() as u64)
}

/// Default upper bound for each placed alias-pool heap (512 MiB). Prevents
/// monolithic multi-GiB `CreateHeap` calls from silently spilling into system
/// RAM under WDDM physical VRAM fragmentation.
const DEFAULT_PLACED_HEAP_MAX_BYTES: u64 = 512 << 20;

fn parse_heap_max_bytes(raw: Option<&str>) -> u64 {
    match raw {
        None => DEFAULT_PLACED_HEAP_MAX_BYTES,
        Some(s) => {
            let s = s.trim();
            if s == "0" {
                0
            } else if let Ok(mb) = s.parse::<u64>()
                && mb > 0
            {
                mb.saturating_mul(1 << 20).max(PAGE as u64)
            } else {
                DEFAULT_PLACED_HEAP_MAX_BYTES
            }
        }
    }
}

/// Upper bound on each alias-pool heap's aligned size (both placed and tiled;
/// `LARP_ALIAS_HEAP_MAX_MB`: default `512`; `0` disables splitting).
fn alias_heap_max_bytes() -> u64 {
    static MAX: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        let bytes = parse_heap_max_bytes(std::env::var("LARP_ALIAS_HEAP_MAX_MB").ok().as_deref());
        tracing::info!(
            max_mb = bytes >> 20,
            "alias pool: max heap size (LARP_ALIAS_HEAP_MAX_MB; 0 disables splitting)"
        );
        bytes
    })
}

/// A member as [`pack_placed`] lays it out.
struct PlacedItem {
    size: u64,
    alignment: u64,
    kind: usize,
    address: usize,
}

/// Packs placed members into one or more heaps per kind, capping each heap's
/// aligned size to `max_heap_bytes` when non-zero (unless a single member itself
/// exceeds `max_heap_bytes`, in which case it gets a heap of its own that still
/// accepts zero-growth aliasing partners).
/// Returns `(offsets, heap_of, placed, heap_kinds)`.
fn pack_placed<F>(
    items: &[PlacedItem],
    kinds_n: usize,
    max_heap_bytes: u64,
    can_overlap: F,
) -> (Vec<u64>, Vec<usize>, Vec<Vec<(u64, u64, usize)>>, Vec<usize>)
where
    F: Fn(usize, usize, u64) -> bool,
{
    let mut order: Vec<usize> = (0..items.len()).filter(|&i| items[i].size > 0).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(items[i].size), items[i].address));
    let mut offsets = vec![0u64; items.len()];
    let mut heap_of = vec![0usize; items.len()];

    if max_heap_bytes == 0 {
        let mut placed: Vec<Vec<(u64, u64, usize)>> = vec![Vec::new(); kinds_n];
        let mut ends: Vec<Vec<u64>> = vec![vec![0]; kinds_n];
        let heap_kinds: Vec<usize> = (0..kinds_n).collect();
        for (i, item) in items.iter().enumerate() {
            heap_of[i] = item.kind;
        }
        for &i in &order {
            let item = &items[i];
            let align = item.alignment.max(1);
            let h = item.kind;
            let there = &mut placed[h];
            let at = ends[h]
                .iter()
                .map(|&end| end.next_multiple_of(align))
                .find(|&at| {
                    let end_at = at + item.size;
                    there.iter().all(|&(from, to, j)| {
                        to <= at || from >= end_at || can_overlap(i, j, to.min(end_at) - from.max(at))
                    })
                })
                .unwrap_or(0);
            offsets[i] = at;
            heap_of[i] = h;
            let end_at = at + item.size;
            there.push((at, end_at, i));
            let ends = &mut ends[h];
            if let Err(spot) = ends.binary_search(&end_at) {
                ends.insert(spot, end_at);
            }
        }
        return (offsets, heap_of, placed, heap_kinds);
    }

    let mut placed: Vec<Vec<(u64, u64, usize)>> = Vec::new();
    let mut ends: Vec<Vec<u64>> = Vec::new();
    let mut heap_kinds: Vec<usize> = Vec::new();
    let mut heap_tops: Vec<u64> = Vec::new();
    let mut heap_aligns: Vec<u64> = Vec::new();

    for &i in &order {
        let item = &items[i];
        let align = item.alignment.max(1);
        let mut best: Option<(u64, usize, u64)> = None;
        for h in 0..placed.len() {
            if heap_kinds[h] != item.kind {
                continue;
            }
            for &end in &ends[h] {
                let at = end.next_multiple_of(align);
                let end_at = at + item.size;
                let new_top = heap_tops[h].max(end_at);
                let new_align = heap_aligns[h].max(align);
                let within_cap = new_top.next_multiple_of(new_align) <= max_heap_bytes
                    || (end_at <= heap_tops[h] && new_align <= heap_aligns[h]);
                if !within_cap {
                    // `ends[h]` is ascending and `new_align` is constant for `(h, item)`,
                    // so no later offset in this heap can satisfy the cap.
                    break;
                }
                let ok = placed[h].iter().all(|&(from, to, j)| {
                    to <= at || from >= end_at || can_overlap(i, j, to.min(end_at) - from.max(at))
                });
                if ok {
                    let growth = new_top.saturating_sub(heap_tops[h]);
                    if best.is_none_or(|(bg, _, _)| growth < bg) {
                        best = Some((growth, h, at));
                    }
                    // Lowest valid offset in heap `h`; later offsets cannot yield less growth.
                    break;
                }
            }
            if matches!(best, Some((0, _, _))) {
                break;
            }
        }
        let (h, at) = if let Some((_, h, at)) = best {
            (h, at)
        } else {
            let h = placed.len();
            placed.push(Vec::new());
            ends.push(vec![0]);
            heap_kinds.push(item.kind);
            heap_tops.push(0);
            heap_aligns.push(PAGE as u64);
            (h, 0)
        };
        offsets[i] = at;
        heap_of[i] = h;
        let end_at = at + item.size;
        placed[h].push((at, end_at, i));
        heap_tops[h] = heap_tops[h].max(end_at);
        heap_aligns[h] = heap_aligns[h].max(align);
        let ends = &mut ends[h];
        if let Err(spot) = ends.binary_search(&end_at) {
            ends.insert(spot, end_at);
        }
    }
    (offsets, heap_of, placed, heap_kinds)
}

/// A member (or its tiles of its own) as [`pack`] lays it out.
#[cfg(test)]
struct Packed {
    size: u64,
    alignment: u64,
    heap: usize,
    address: usize,
}

/// The offsets of `ones` in `heaps_n` heaps, and each heap's members (from,
/// to, member): largest first, each at the lowest offset (0, or the end of
/// one placed) where everything placed that it would overlap shares a page
/// with it (`shares`). Those of no bytes are left at 0, in no heap.
#[cfg(test)]
fn pack(ones: &[Packed], shares: &[Vec<bool>], heaps_n: usize) -> (Vec<u64>, Vec<Vec<(u64, u64, usize)>>) {
    let items: Vec<PlacedItem> = ones
        .iter()
        .map(|o| PlacedItem { size: o.size, alignment: o.alignment, kind: o.heap, address: o.address })
        .collect();
    let (offsets, _, placed, _) = pack_placed(&items, heaps_n, 0, |i, j, _| shares[i][j]);
    (offsets, placed)
}

/// The size and alignment of a texture of `desc` made castable to `casts`,
/// where there are any and the host has the call that says.
fn castable_info(host: &crate::host::Host, desc: &D3D12_RESOURCE_DESC, casts: &[u32]) -> Option<(u64, u64)> {
    use windows::Win32::Graphics::Direct3D12::{D3D12_MIP_REGION, D3D12_RESOURCE_DESC1, ID3D12Device12};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    use windows::core::Interface;
    if casts.is_empty() {
        return None;
    }
    let device: ID3D12Device12 = host.device.cast().ok()?;
    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: desc.Dimension,
        Alignment: desc.Alignment,
        Width: desc.Width,
        Height: desc.Height,
        DepthOrArraySize: desc.DepthOrArraySize,
        MipLevels: desc.MipLevels,
        Format: desc.Format,
        SampleDesc: desc.SampleDesc,
        Layout: desc.Layout,
        Flags: desc.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    };
    let formats: Vec<DXGI_FORMAT> = casts.iter().map(|&f| DXGI_FORMAT(f as i32)).collect();
    let (count, list) = (formats.len() as u32, formats.as_ptr());
    // SAFETY: one description, its one list of `count` formats.
    let info = unsafe { device.GetResourceAllocationInfo3(0, 1, &desc1, Some(&count), Some(&list), None) };
    (info.SizeInBytes != u64::MAX && info.Alignment != 0).then_some((info.SizeInBytes, info.Alignment))
}

/// The diagnostics report's line.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].load(Relaxed));
    let members = state().as_ref().map_or(0, |s| s.members.len());
    tracing::debug!(
        "memory of the alias pool, shared on the host (on: {}): {members} title objects in it now; layouts made {}, the last \
         of {} members, {} MB with memory of its own each, {} MB in its heaps; host copies placed in a heap since the start: \
         {} textures, {} buffers; made with memory of their own: {} not in the layout (made after it), {} of another \
         description than laid out, {} whose placement the host refused, {} with more tiles than laid out (each \
         expected 0); layouts put off because the pages' table was busy {}, heaps refused {}",
        u8::from(crate::cardmem::share_pool()),
        c[LAID_OUT],
        LAST[0].load(Relaxed),
        LAST[1].load(Relaxed) >> 20,
        LAST[2].load(Relaxed) >> 20,
        c[PLACED_TEXTURES],
        c[PLACED_BUFFERS],
        c[LATE],
        c[UNLIKE],
        c[REFUSED],
        c[MORE_TILES],
        c[BUSY],
        c[NO_HEAP],
    );
}

/// Whether the alias pool uses 64 KiB reserved/tiled resources (`#5693`) on
/// supported GPUs (`LARP_ALIAS_TILED`: default on; `0` falls back to placed).
fn alias_tiled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("LARP_ALIAS_TILED")
            .is_none_or(|v| v.to_str().map(str::trim) != Some("0"));
        if !on {
            tracing::info!("alias pool: tiled layout disabled (LARP_ALIAS_TILED=0); using placed heaps");
        }
        on
    })
}

// Ported from `xSavunBeyHD/redline` commits 73fa0a39, 925d2631, and 1a3624bf (GPL-3.0-or-later).
fn parse_alias_tiled_amd(value: Option<&str>) -> Option<bool> {
    match value?.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

fn alias_tiled_amd_for(asked: Option<bool>, rayregen_asked: bool, tight_budget: bool) -> bool {
    asked.unwrap_or(!rayregen_asked || tight_budget)
}

fn alias_tiled_allowed(
    tiled_env: bool,
    amd_enabled: bool,
    one_heap: bool,
    tier: i32,
    is_amd: bool,
    on_wine: bool,
) -> bool {
    tiled_env && one_heap && tier >= D3D12_TILED_RESOURCES_TIER_2.0 && (!is_amd || amd_enabled) && !on_wine
}

/// Whether 64 KiB reserved/tiled alias-pool layout is allowed on native Windows
/// AMD GPUs (`LARP_ALIAS_TILED_AMD`: default ON on RDNA 2/3/4 with disjoint
/// buffer/texture tile namespaces, except when FSR Ray Regeneration is requested
/// on > 10 GiB cards; `0` forces placed; `1` forces tiled).
fn alias_tiled_amd() -> bool {
    static ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    static LOGGED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    let asked = *ENV.get_or_init(|| {
        parse_alias_tiled_amd(std::env::var("LARP_ALIAS_TILED_AMD").ok().as_deref())
    });
    let rayregen_asked = crate::rayregen::asked();
    let tight_budget = crate::cardmem::tight_budget()
        || crate::host::host().is_some_and(|h| {
            let mem = h.adapter_memory();
            mem != 0 && mem <= (10 << 30)
        });
    let on = alias_tiled_amd_for(asked, rayregen_asked, tight_budget);
    LOGGED.get_or_init(|| {
        tracing::info!(
            on,
            auto = asked.is_none(),
            rayregen_asked,
            tight_budget,
            "alias pool: AMD tiled layout setting (LARP_ALIAS_TILED_AMD)"
        );
    });
    on
}

/// Whether the alias pool's heaps are kept at `D3D12_RESIDENCY_PRIORITY_HIGH`
/// (`LARP_RESIDENCY_ALIAS_POOL`: unset or anything but `0` is on), on every card.
fn alias_pool_high() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("LARP_RESIDENCY_ALIAS_POOL")
            .is_none_or(|v| v.to_str().map(str::trim) != Some("0"));
        tracing::info!(on, "alias pool: heaps at HIGH residency priority (LARP_RESIDENCY_ALIAS_POOL)");
        on
    })
}

/// Whether alias-pool host overlaps are bounded to each pair's common console bytes
/// (`LARP_ALIAS_OVERLAP_LIMIT`: unset or anything but `0` is on; issue #215 / larpcity #1816).
fn alias_overlap_limit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("LARP_ALIAS_OVERLAP_LIMIT")
            .is_none_or(|v| v.to_str().map(str::trim) != Some("0"));
        tracing::info!(on, "alias pool: common-byte overlap limit (LARP_ALIAS_OVERLAP_LIMIT)");
        on
    })
}

/// Quick format/dimension/flag check for the shoreline RGBA32F UAV and
/// R11G11B10_FLOAT RT+UAV pair (PR #443, rison1337; issues #295 / #322).
fn is_shoreline_float_pair(a: &D3D12_RESOURCE_DESC, b: &D3D12_RESOURCE_DESC) -> bool {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT,
    };
    let (storage, target) = match (a.Format, b.Format) {
        (DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R11G11B10_FLOAT) => (a, b),
        (DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT) => (b, a),
        _ => return false,
    };
    storage.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && target.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && storage.Flags == D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        && target.Flags == (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
}

/// The shoreline pass writes an RGBA32F UAV (691c456b95e4519f) and later
/// samples it (ee153b918d4ef2c9). A packed-float render target aliases
/// part of it on the console. On D3D12 those textures have opaque native
/// layouts: even matching the guest page offsets left a blue fringe (#322).
fn incompatible_float_alias(
    (a, bytes_a): (&D3D12_RESOURCE_DESC, u64),
    (b, bytes_b): (&D3D12_RESOURCE_DESC, u64),
    common: u64,
) -> bool {
    if common >= bytes_a && common >= bytes_b {
        return false;
    }
    is_shoreline_float_pair(a, b)
}

/// Maximum host byte overlap allowed between two alias-pool members that share `common`
/// console bytes, scaled to the smaller of each member's host size fraction.
fn allowed_overlap(common: u64, bytes_a: u64, size_a: u64, bytes_b: u64, size_b: u64) -> u64 {
    let scaled = |bytes: u64, size: u64| {
        (common.min(bytes) as u128 * size as u128 / bytes.max(1) as u128) as u64
    };
    scaled(bytes_a, size_a).min(scaled(bytes_b, size_b))
}

#[cfg(test)]
mod alias_policy_tests {
    use super::*;
    use crate::cardmem::Figures;

    #[test]
    fn reused_address_retires_both_alias_objects_in_either_release_order() {
        for (first, second) in [(1, 2), (2, 1)] {
            let mut state = State::default();
            for object in [1, 2] {
                state.register(0x10000, Member { object, end: 0x20000, desc: buffer_desc(65536), casts: Box::default() });
            }
            assert!(!state.remove(3, 0x10000));
            assert!(state.remove(first, 0x10000));
            assert_eq!(state.members.get(&0x10000).map(|m| m.object), (first == 1).then_some(2));
            assert!(!state.remove(first, 0x10000));
            assert!(state.remove(second, 0x10000));
            assert!(state.displaced.is_empty() && state.members.is_empty());
        }
    }

    fn fixture(policy: AliasPolicy, tiled: bool) -> (Vec<Vec<[usize; 2]>>, Vec<Vec<bool>>) {
        // The first two share all their pages. The third shares only
        // one, and the last is disjoint from all the others.
        let mut pages = vec![vec![[0, 1], [0, 2]], vec![[0, 1], [0, 2]], vec![[0, 2], [0, 3]], vec![[1, 2]]];
        let mut by_page = HashMap::new();
        for (i, here) in pages.iter().enumerate() {
            for &page in here {
                by_page.entry(page).or_insert_with(Vec::new).push(i);
            }
        }
        let shares = policy.sharing(&[26, 10, 28, 28], &mut pages, &by_page, tiled);
        (pages, shares)
    }

    #[test]
    fn water_copy_is_disjoint_in_placed_and_tiled_layouts() {
        let policy = AliasPolicy::new(None, None, None);
        assert_eq!(policy.own, [26]);
        assert!(policy.automatic);
        let p = PAGE as u64;
        let (_, placed) = fixture(policy.clone(), false);
        assert!(placed[0].iter().all(|&v| !v));
        assert!(placed.iter().all(|row| !row[0]));
        assert!(placed[1][2] && placed[2][1]);
        let sizes = [(2 * p, p), (2 * p, p), (2 * p, p), (p, p)];
        let packed: Vec<_> = sizes
            .iter()
            .enumerate()
            .map(|(address, &(size, alignment))| Packed { size, alignment, heap: 0, address })
            .collect();
        let (offsets, _) = pack(&packed, &placed, 1);
        assert_eq!(offsets, [0, 2 * p, 2 * p, 4 * p]);
        let (pages, tiled) = fixture(policy, true);
        assert_eq!(tiled, placed);
        for whole in [[false; 4], [false, true, false, false], [true, false, false, false]] {
            let (offsets, maps, _) = tile_layout(&sizes, &whole, &pages, &tiled);
            let tiles = |i: usize| {
                maps[i].clone().unwrap_or_else(|| {
                    let from = (offsets[i] / p) as u32;
                    (from..from + (sizes[i].0 / p) as u32).collect()
                })
            };
            let water = tiles(0);
            for i in 1..4 {
                assert!(tiles(i).iter().all(|t| !water.contains(t)));
            }
        }
    }

    #[test]
    fn empty_own_restores_sharing_and_explicit_lists_override_the_default() {
        let (pages, baseline) = fixture(AliasPolicy::new(Some(""), None, None), true);
        assert!(pages.iter().all(|p| !p.is_empty()));
        assert!(baseline[0][1] && baseline[0][2] && baseline[1][2]);
        assert!(baseline[3].iter().all(|&v| !v));
        let policy = AliasPolicy::new(Some("10, 28  invalid"), Some("26"), None);
        assert_eq!(policy.own, [10, 28]);
        let (_, shares) = fixture(policy, true);
        assert!(shares.iter().flatten().all(|&v| !v));
        let (_, forced) = fixture(AliasPolicy::new(Some("26"), Some("26"), Some("0")), true);
        assert!(!forced[0][1] && forced[1][2]);
    }

    #[test]
    fn whole_and_fraction_thresholds_use_the_original_guest_page_counts() {
        let (pages, shares) = fixture(AliasPolicy::new(Some(""), Some("26"), None), true);
        assert!(shares[0][1] && !shares[0][2] && shares[1][2]);
        assert!(pages[0].is_empty() || pages[2].is_empty());
        for (setting, partial) in [("0.5", true), ("0.51", false), ("2", false), ("-1", true), ("NaN", true)] {
            let (_, shares) = fixture(AliasPolicy::new(Some(""), None, Some(setting)), true);
            assert!(shares[0][1]);
            assert_eq!(shares[0][2], partial);
            assert_eq!(shares[1][2], partial);
            assert!(shares[3].iter().all(|&v| !v));
        }
    }

    #[test]
    fn automatic_isolation_keeps_streaming_reserve_on_an_eight_gib_card() {
        let auto = AliasPolicy::new(None, None, None);
        let memory = Figures { system: 8 << 30, budget: 7 << 30, used: 5 << 30 };
        let room = memory.target() - memory.used - memory.reserve();
        // Only the isolated members are charged, never the whole pool.
        let members = [(28, 2 << 30), (26, 32 << 20), (10, 1 << 30), (26, 16 << 20)];
        let protected = auto.protected_bytes(members.into_iter());
        assert_eq!(protected, 48 << 20);
        assert!(auto.fits(Some(memory), protected));
        assert!(!auto.fits(Some(memory), members.iter().map(|m| m.1).sum()));
        assert!(!auto.fits(Some(Figures { used: memory.used + room - protected + 1, ..memory }), protected));
        assert!(auto.fits(Some(memory), room));
        assert!(!auto.fits(Some(memory), room + 1));
        assert!(!auto.fits(Some(Figures { used: 8 << 30, ..memory }), 1));
        assert!(!auto.fits(None, 1));
        let forced = AliasPolicy::new(Some("26"), None, None);
        assert!(forced.fits(None, 1));
    }
}

#[cfg(test)]
mod overlap_tests {
    use super::{allowed_overlap, incompatible_float_alias, tile_layout, PAGE};

    #[test]
    fn shoreline_float_views_cannot_share_a_partial_allocation() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        let storage = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let target = D3D12_RESOURCE_DESC {
            Format: DXGI_FORMAT_R11G11B10_FLOAT,
            Flags: storage.Flags | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..storage
        };
        let full = 4 << 20;
        let part = 960 << 10;
        assert!(incompatible_float_alias((&storage, full), (&target, part), part));
        assert!(incompatible_float_alias((&target, part), (&storage, full), part));
        assert!(!incompatible_float_alias((&storage, full), (&target, full), full));
        let mask = D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R8_UNORM, ..target };
        assert!(!incompatible_float_alias((&storage, full), (&mask, part), part));
        let sampled = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..target };
        assert!(!incompatible_float_alias((&storage, full), (&sampled, part), part));
    }

    #[test]
    fn detached_tiled_partner_gets_disjoint_tiles_when_shares_cleared() {
        let p = PAGE as u64;
        let sizes = [(4 * p, p), (2 * p, p)];
        let whole = [false, false];
        // Member 1 detached from shared guest page indices and `shares` cleared.
        let pages_of = vec![vec![[0, 0], [0, 1], [0, 2], [0, 3]], Vec::new()];
        let shares = vec![vec![false; 2]; 2];
        let (_offsets, maps, top) = tile_layout(&sizes, &whole, &pages_of, &shares);
        let a = maps[0].as_ref().unwrap();
        let b = maps[1].as_ref().unwrap();
        assert_eq!(a.len(), 4);
        assert_eq!(b.len(), 2);
        assert!(b.iter().all(|t| !a.contains(t)), "incompatible pair must not share tiles: {a:?} vs {b:?}");
        assert_eq!(top, 6);
    }

    #[test]
    fn allowed_overlap_scales_common_console_bytes_to_host_size() {
        // 1 MiB shared out of a 4 MiB (host 4 MiB) and 2 MiB (host 3 MiB) member -> min(1 MiB, 1.5 MiB) = 1 MiB.
        assert_eq!(allowed_overlap(1 << 20, 4 << 20, 4 << 20, 2 << 20, 3 << 20), 1 << 20);
        // Zero common bytes allows zero host overlap even if pages touch.
        assert_eq!(allowed_overlap(0, 4 << 20, 4 << 20, 2 << 20, 2 << 20), 0);
        // Full overlap caps at the smaller member's host size.
        assert_eq!(allowed_overlap(2 << 20, 4 << 20, 4 << 20, 2 << 20, 2 << 20), 2 << 20);
    }
}

#[cfg(test)]
mod tiled_layout_tests {
    // Ported from larpcity/larp#5693.
    use super::*;

    #[test]
    fn a_resources_tiles_go_to_the_heap_in_runs() {
        assert_eq!(ranges(&[4, 5, 6, 0, 1, 9]), vec![(4, 3), (0, 2), (9, 1)]);
        assert_eq!(ranges(&[]), vec![]);
        assert_eq!(ranges(&[7, 7]), vec![(7, 1), (7, 1)]);
    }

    #[test]
    fn members_overlap_only_where_they_share_a_page() {
        let one = |size: u64, address: usize| Packed { size, alignment: 1, heap: 0, address };
        // A (8) shares with C (4); B (6) with none; D has no bytes.
        let ones = [one(8, 0), one(6, 1), one(4, 2), one(0, 3)];
        let mut shares = vec![vec![false; 4]; 4];
        shares[0][2] = true;
        shares[2][0] = true;
        let (offsets, placed) = pack(&ones, &shares, 1);
        assert_eq!(offsets[..3], [0, 8, 0]);
        assert_eq!(placed[0].iter().map(|p| p.1).max(), Some(14));
        assert_eq!(placed[0].len(), 3);
    }

    #[test]
    fn a_heap_tile_holds_only_members_that_share_a_page() {
        const T: u64 = PAGE as u64;
        let page = |n: usize| [1, n];
        // 0: placed whole (depth), two tiles over pages 1 and 2. 1: three
        // tiles over page 1 alone; shares with 0. 2: one tile over page 3.
        let sizes = [(2 * T, T), (3 * T, T), (T, T)];
        let whole = [true, false, false];
        let pages_of = vec![vec![page(1), page(2)], vec![page(1)], vec![page(3)]];
        let mut shares = vec![vec![false; 3]; 3];
        shares[0][1] = true;
        shares[1][0] = true;
        let (offsets, maps, top) = tile_layout(&sizes, &whole, &pages_of, &shares);
        // The whole one on its own pages; 1 over its page, then on 0's
        // second tile (they share), then a new tile (not 2's).
        assert_eq!(offsets[0], 0);
        assert!(maps[0].is_none());
        assert_eq!(maps[1].as_deref(), Some(&[0, 1, 3][..]));
        assert_eq!(maps[2].as_deref(), Some(&[2][..]));
        assert_eq!(top, 4);
        // Sound: no tile holds two members that do not share.
        let mut on = vec![Vec::new(); top as usize];
        for t in 0..2 {
            on[t].push(0);
        }
        for (i, map) in maps.iter().enumerate() {
            for &t in map.iter().flatten() {
                on[t as usize].push(i);
            }
        }
        assert!(on.iter().all(|there| there.iter().all(|&i| there.iter().all(|&j| i == j || shares[i][j]))));
    }

    #[test]
    fn random_pools_never_put_members_that_share_nothing_on_one_tile() {
        const T: u64 = PAGE as u64;
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for _ in 0..200 {
            let n = 2 + rnd(30) as usize;
            let pool = 4 + rnd(60) as usize;
            let mut sizes = Vec::new();
            let mut whole = Vec::new();
            let mut pages_of: Vec<Vec<[usize; 2]>> = Vec::new();
            for _ in 0..n {
                let count = 1 + rnd(8) as usize;
                let mut its: Vec<[usize; 2]> = Vec::new();
                for _ in 0..count {
                    let page = [0, rnd(pool as u64) as usize];
                    if !its.contains(&page) {
                        its.push(page);
                    }
                }
                // Host copies larger or smaller than the title's pages.
                let tiles = (its.len() as u64 + rnd(4)).saturating_sub(1).max(1);
                sizes.push((tiles * T, T << rnd(2)));
                whole.push(rnd(4) == 0);
                pages_of.push(its);
            }
            let mut shares = vec![vec![false; n]; n];
            for i in 0..n {
                for j in 0..n {
                    shares[i][j] = i != j && pages_of[i].iter().any(|p| pages_of[j].contains(p));
                }
            }
            let (offsets, maps, top) = tile_layout(&sizes, &whole, &pages_of, &shares);
            let mut on: Vec<Vec<usize>> = vec![Vec::new(); top as usize];
            for i in 0..n {
                if whole[i] {
                    assert!(maps[i].is_none());
                    assert_eq!(offsets[i] % sizes[i].1, 0, "a whole one keeps its alignment");
                    for t in offsets[i] / T..(offsets[i] + sizes[i].0).div_ceil(T) {
                        on[t as usize].push(i);
                    }
                } else {
                    let map = maps[i].as_ref().unwrap();
                    assert_eq!(map.len() as u64, sizes[i].0 / T, "every tile mapped");
                    let mut seen = map.clone();
                    seen.sort_unstable();
                    seen.dedup();
                    assert_eq!(seen.len(), map.len(), "no two of a member's tiles on one heap tile");
                    for &t in map {
                        on[t as usize].push(i);
                    }
                }
            }
            for there in &on {
                for &i in there {
                    for &j in there {
                        assert!(i == j || shares[i][j], "members {i} and {j} share no page but a tile");
                    }
                }
            }
        }
    }

    #[test]
    fn a_reserved_texture_is_made_in_tiles_and_a_buffer_as_it_is() {
        let texture = D3D12_RESOURCE_DESC {
            Dimension: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 65536,
            ..Default::default()
        };
        assert_eq!(reserved_desc(&texture).Layout, D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE);
        assert_eq!(reserved_desc(&texture).Alignment, 0);
        let buffer = buffer_desc(1 << 16);
        assert_eq!(reserved_desc(&buffer).Layout, buffer.Layout);
    }

    #[test]
    fn tiled_buffers_never_share_tiles_with_textures_even_on_same_console_page() {
        const T: u64 = PAGE as u64;
        let p = |n: usize| [0, n];
        // Members: 0=buf0 (2 pages, 3 tiles w/ overflow), 1=buf1 (2 pages),
        // 2=tex0 (2 pages, 3 tiles w/ overflow), 3=tex1 (whole, 2T-aligned, 2 pages).
        let is_buf = [true, true, false, false];
        let raw_pages = [vec![p(1), p(2)], vec![p(2), p(3)], vec![p(1), p(2)], vec![p(1), p(2)]];
        let mut pages_of: Vec<Vec<(bool, [usize; 2])>> = is_buf
            .iter()
            .zip(raw_pages.iter())
            .map(|(&b, ps)| ps.iter().map(|&pg| pool_page_key(true, b, pg)).collect())
            .collect();
        let mut by_page: HashMap<(bool, [usize; 2]), Vec<usize>> = HashMap::new();
        for (i, its) in pages_of.iter().enumerate() {
            for &key in its {
                by_page.entry(key).or_default().push(i);
            }
        }
        let policy = AliasPolicy::new(Some(""), None, None);
        let shares = policy.sharing(&[0, 0, 28, 53], &mut pages_of, &by_page, true);
        assert!(shares[0][1] && shares[1][0], "buffers still share with buffers");
        assert!(shares[2][3] && shares[3][2], "textures still share with textures");
        for b in [0usize, 1] {
            for tx in [2usize, 3] {
                assert!(!shares[b][tx] && !shares[tx][b], "buffer {b} must not share with texture {tx}");
            }
        }
        let sizes = [(3 * T, T), (2 * T, T), (3 * T, T), (2 * T, 2 * T)];
        let whole = [false, false, false, true];
        let (offsets, maps, top) = tile_layout(&sizes, &whole, &pages_of, &shares);
        assert_eq!(top, 6);
        let tiles = |i: usize| -> Vec<u32> {
            maps[i].clone().unwrap_or_else(|| {
                let from = (offsets[i] / T) as u32;
                (from..from + (sizes[i].0 / T) as u32).collect()
            })
        };
        assert!(tiles(0).iter().any(|t| tiles(1).contains(t)), "buffers must reuse shared tiles");
        assert!(tiles(2).iter().any(|t| tiles(3).contains(t)), "textures must reuse shared tiles");
        for b in [0usize, 1] {
            let bt = tiles(b);
            for tx in [2usize, 3] {
                let tt = tiles(tx);
                assert!(bt.iter().all(|t| !tt.contains(t)), "buffer {b} tiles {bt:?} collided with texture {tx} tiles {tt:?}");
            }
        }
    }

    #[test]
    fn tiled_buffer_texture_namespace_isolates_slow_path_policy_detachment() {
        let p = |n: usize| [0, n];
        // 0=buf0, 1=buf1 share [p(1), p(2)]; 2=tex0 (fmt 28) and 3=tex1 (fmt 28) share [p(1), p(3)];
        // 4=tex2 (fmt 10) partially overlaps tex0/tex1 on p(3).
        let is_buf = [true, true, false, false, false];
        let raw_pages = [
            vec![p(1), p(2)],
            vec![p(1), p(2)],
            vec![p(1), p(3)],
            vec![p(1), p(3)],
            vec![p(3), p(4)],
        ];
        let mut pages_of: Vec<Vec<(bool, [usize; 2])>> = is_buf
            .iter()
            .zip(raw_pages.iter())
            .map(|(&b, ps)| ps.iter().map(|&pg| pool_page_key(true, b, pg)).collect())
            .collect();
        let mut by_page: HashMap<(bool, [usize; 2]), Vec<usize>> = HashMap::new();
        for (i, its) in pages_of.iter().enumerate() {
            for &key in its {
                by_page.entry(key).or_default().push(i);
            }
        }
        let policy = AliasPolicy::new(Some(""), Some("28"), Some("0.5"));
        let shares = policy.sharing(&[0, 0, 28, 28, 10], &mut pages_of, &by_page, true);
        assert!(shares[0][1] && shares[1][0], "buffers still share with buffers");
        assert!(
            !pages_of[0].is_empty() && !pages_of[1].is_empty(),
            "partial console-page overlap with a texture must not detach buffers"
        );
        assert!(shares[2][3] && shares[3][2], "same-format textures still share");
        assert!(
            !shares[2][4] && !shares[4][2],
            "whole=[28] must reject partial same-kind texture overlap"
        );
        assert!(
            pages_of[2].is_empty() || pages_of[4].is_empty(),
            "rejected same-kind partial overlap must still detach a member in tiled mode"
        );
        for b in [0usize, 1] {
            for tx in [2usize, 3, 4] {
                assert!(!shares[b][tx] && !shares[tx][b], "buffer {b} must not share with texture {tx}");
            }
        }
    }

    #[test]
    fn placed_mode_keeps_buffer_texture_page_namespace_unified() {
        let p = [7, 42];
        assert_eq!(pool_page_key(false, true, p), pool_page_key(false, false, p));
        assert_eq!(pool_page_key(false, true, p), (false, p));
        assert_ne!(pool_page_key(true, true, p), pool_page_key(true, false, p));
    }
}

#[cfg(test)]
mod split_heap_tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    #[test]
    fn parse_heap_max_bytes_handles_defaults_zero_valid_and_invalid() {
        assert_eq!(parse_heap_max_bytes(None), 512 * MIB);
        assert_eq!(parse_heap_max_bytes(Some("0")), 0);
        assert_eq!(parse_heap_max_bytes(Some(" 0 ")), 0);
        assert_eq!(parse_heap_max_bytes(Some("256")), 256 * MIB);
        assert_eq!(parse_heap_max_bytes(Some(" 1024 ")), 1024 * MIB);
        assert_eq!(parse_heap_max_bytes(Some("")), 512 * MIB);
        assert_eq!(parse_heap_max_bytes(Some("abc")), 512 * MIB);
        assert_eq!(parse_heap_max_bytes(Some("-12")), 512 * MIB);
    }

    #[test]
    fn disjoint_members_split_across_capped_heaps() {
        let cap = 512 * MIB;
        let items: Vec<PlacedItem> = (0..5)
            .map(|i| PlacedItem { size: 200 * MIB, alignment: PAGE as u64, kind: 0, address: i })
            .collect();
        let (_offsets, heap_of, placed, heap_kinds) = pack_placed(&items, 1, cap, |_, _, _| false);
        assert_eq!(placed.len(), 3);
        assert_eq!(heap_kinds, vec![0, 0, 0]);
        for (h, there) in placed.iter().enumerate() {
            let top = there.iter().map(|p| p.1).max().unwrap_or(0).next_multiple_of(PAGE as u64);
            assert!(top <= cap, "heap {h} exceeded cap: {top} > {cap}");
        }
        assert_eq!(heap_of.iter().copied().collect::<std::collections::HashSet<_>>().len(), 3);
    }

    #[test]
    fn sharing_partners_colocate_with_zero_growth() {
        let cap = 512 * MIB;
        let items = vec![
            PlacedItem { size: 300 * MIB, alignment: PAGE as u64, kind: 0, address: 0 },
            PlacedItem { size: 300 * MIB, alignment: PAGE as u64, kind: 0, address: 1 },
            PlacedItem { size: 250 * MIB, alignment: PAGE as u64, kind: 0, address: 2 },
        ];
        // 0 shares with 2; 1 is disjoint from both.
        let (_offsets, heap_of, placed, _) =
            pack_placed(&items, 1, cap, |i, j, _| (i == 0 && j == 2) || (i == 2 && j == 0));
        assert_eq!(placed.len(), 2);
        assert_eq!(heap_of[0], heap_of[2], "sharing partner must reuse existing heap with zero growth");
        assert_ne!(heap_of[0], heap_of[1]);
    }

    #[test]
    fn oversized_member_gets_own_heap_and_accepts_zero_growth_partner() {
        let cap = 512 * MIB;
        let items = vec![
            PlacedItem { size: 700 * MIB, alignment: PAGE as u64, kind: 0, address: 0 },
            PlacedItem { size: 200 * MIB, alignment: PAGE as u64, kind: 0, address: 1 },
            PlacedItem { size: 200 * MIB, alignment: PAGE as u64, kind: 0, address: 2 },
        ];
        // Member 0 exceeds cap; 1 shares with 0 (zero growth); 2 shares with none.
        let (offsets, heap_of, placed, _) =
            pack_placed(&items, 1, cap, |i, j, _| (i == 0 && j == 1) || (i == 1 && j == 0));
        assert_eq!(placed.len(), 2);
        assert_eq!(heap_of[0], heap_of[1]);
        assert_eq!(offsets[1], 0);
        assert_ne!(heap_of[2], heap_of[0]);
    }

    #[test]
    fn tier1_kinds_never_mix_across_split_heaps() {
        let cap = 512 * MIB;
        let items = vec![
            PlacedItem { size: 300 * MIB, alignment: PAGE as u64, kind: 0, address: 0 },
            PlacedItem { size: 300 * MIB, alignment: PAGE as u64, kind: 0, address: 1 },
            PlacedItem { size: 200 * MIB, alignment: PAGE as u64, kind: 1, address: 2 },
            PlacedItem { size: 200 * MIB, alignment: PAGE as u64, kind: 2, address: 3 },
        ];
        let (_offsets, heap_of, placed, heap_kinds) = pack_placed(&items, 3, cap, |_, _, _| false);
        assert_eq!(placed.len(), 4);
        for (i, item) in items.iter().enumerate() {
            assert_eq!(heap_kinds[heap_of[i]], item.kind);
        }
        for (h, there) in placed.iter().enumerate() {
            for &(_, _, j) in there {
                assert_eq!(items[j].kind, heap_kinds[h]);
            }
        }
    }

    #[test]
    fn overlap_byte_limit_is_enforced_inside_each_sub_heap() {
        let cap = 512 * MIB;
        let items = vec![
            PlacedItem { size: 300 * MIB, alignment: PAGE as u64, kind: 0, address: 0 },
            PlacedItem { size: 300 * MIB, alignment: PAGE as u64, kind: 0, address: 1 },
        ];
        // Candidate `at = 0` overlaps 300 MiB (> 100 MiB limit), and `at = 300 MiB`
        // would reach 600 MiB (> 512 MiB cap), so item 1 must spill to a second heap.
        let (offsets, heap_of, placed, _) = pack_placed(&items, 1, cap, |_, _, ov| ov <= 100 * MIB);
        assert_eq!(placed.len(), 2);
        assert_eq!(heap_of, vec![0, 1]);
        assert_eq!(offsets, vec![0, 0]);

        // Sort order places item 0 (300 MiB), then item 1 (200 MiB, shares wholly with 0 -> ends=[0, 200, 300]),
        // then item 2 (190 MiB, may overlap 0 by <= 100 MiB and is disjoint from 1).
        // `at = 0` is rejected; `at = 200 MiB` overlaps 0 by 100 MiB and fits inside 512 MiB.
        let items3 = vec![
            PlacedItem { size: 300 * MIB, alignment: PAGE as u64, kind: 0, address: 0 },
            PlacedItem { size: 200 * MIB, alignment: PAGE as u64, kind: 0, address: 1 },
            PlacedItem { size: 190 * MIB, alignment: PAGE as u64, kind: 0, address: 2 },
        ];
        let (offsets3, heap_of3, placed3, _) = pack_placed(&items3, 1, cap, |i, j, ov| {
            // Item 1 (200 MiB) shares wholly with item 0; item 2 (190 MiB) may overlap
            // item 0 by at most 100 MiB and does not share with item 1.
            let pair = (i.min(j), i.max(j));
            match pair {
                (0, 1) => true,
                (0, 2) => ov <= 100 * MIB,
                _ => false,
            }
        });
        assert_eq!(placed3.len(), 1);
        assert_eq!(heap_of3, vec![0, 0, 0]);
        assert_eq!(offsets3, vec![0, 0, 200 * MIB]);
    }

    #[test]
    fn random_split_pools_respect_bounds_alignment_and_disjointness() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let p = PAGE as u64;
        for _ in 0..100 {
            let n = 1 + rnd(40) as usize;
            let cap = (4 + rnd(20)) * p;
            let kinds_n = if rnd(2) == 0 { 1 } else { 3 };
            let mut items = Vec::with_capacity(n);
            for i in 0..n {
                let sz = rnd(8) * p;
                let align = p << rnd(3); // 64 KiB, 128 KiB, 256 KiB
                let kind = rnd(kinds_n as u64) as usize;
                items.push(PlacedItem { size: sz, alignment: align, kind, address: i });
            }
            let mut shares = vec![vec![false; n]; n];
            for i in 0..n {
                for j in i + 1..n {
                    if rnd(5) == 0 {
                        shares[i][j] = true;
                        shares[j][i] = true;
                    }
                }
            }
            let (offsets, heap_of, placed, heap_kinds) =
                pack_placed(&items, kinds_n, cap, |i, j, _| shares[i][j]);
            for i in 0..n {
                if items[i].size == 0 {
                    continue;
                }
                let h = heap_of[i];
                assert!(h < placed.len());
                assert_eq!(heap_kinds[h], items[i].kind);
                assert_eq!(offsets[i] % items[i].alignment, 0);
            }
            for there in &placed {
                let mut has_oversized = false;
                let mut top = 0u64;
                let mut max_align = p;
                for a in 0..there.len() {
                    let (fa, ta, ia) = there[a];
                    top = top.max(ta);
                    max_align = max_align.max(items[ia].alignment);
                    if items[ia].size.next_multiple_of(items[ia].alignment.max(p)) > cap {
                        has_oversized = true;
                    }
                    for b in a + 1..there.len() {
                        let (fb, tb, ib) = there[b];
                        if fb < ta && fa < tb {
                            assert!(shares[ia][ib], "disjoint members {ia} and {ib} overlapped in sub-heap");
                        }
                    }
                }
                if !has_oversized {
                    assert!(
                        top.next_multiple_of(max_align) <= cap,
                        "sub-heap without oversized member exceeded cap: {} > {}",
                        top.next_multiple_of(max_align),
                        cap
                    );
                }
            }
        }
    }

    #[test]
    fn alias_tiled_amd_defaults_on_for_amd_windows_with_env_override() {
        let t1 = windows::Win32::Graphics::Direct3D12::D3D12_TILED_RESOURCES_TIER_1.0;
        let t2 = windows::Win32::Graphics::Direct3D12::D3D12_TILED_RESOURCES_TIER_2.0;
        let t4 = windows::Win32::Graphics::Direct3D12::D3D12_TILED_RESOURCES_TIER_4.0;

        for unset in [None, Some(""), Some("auto")] {
            assert_eq!(parse_alias_tiled_amd(unset), None, "{unset:?}");
        }
        for on in [Some("1"), Some("on"), Some("TRUE"), Some(" yes ")] {
            assert_eq!(parse_alias_tiled_amd(on), Some(true), "{on:?}");
        }
        for off in [Some("0"), Some("off"), Some("False"), Some("no")] {
            assert_eq!(parse_alias_tiled_amd(off), Some(false), "{off:?}");
        }

        // Default: ON for native Windows AMD GPUs without Ray Regeneration (or on tight <= 10 GiB cards);
        // disabled by default when Ray Regeneration is requested on >= 10 GiB cards; explicit overrides win.
        assert!(alias_tiled_amd_for(None, false, false));
        assert!(alias_tiled_amd_for(None, false, true));
        assert!(!alias_tiled_amd_for(None, true, false));
        assert!(alias_tiled_amd_for(None, true, true));
        assert!(!alias_tiled_amd_for(Some(false), false, true));
        assert!(alias_tiled_amd_for(Some(true), true, false));

        // Native Windows AMD defaults to tiled when Tier 2+ and one_heap; =0 reverts.
        assert!(alias_tiled_allowed(true, alias_tiled_amd_for(None, false, false), true, t2, true, false));
        assert!(alias_tiled_allowed(true, alias_tiled_amd_for(None, false, false), true, t4, true, false));
        assert!(!alias_tiled_allowed(true, alias_tiled_amd_for(None, true, false), true, t4, true, false));
        assert!(!alias_tiled_allowed(true, alias_tiled_amd_for(Some(false), false, false), true, t4, true, false));
        assert!(alias_tiled_allowed(true, alias_tiled_amd_for(Some(true), true, false), true, t4, true, false));
        // Existing guards still apply.
        assert!(!alias_tiled_allowed(false, alias_tiled_amd_for(None, false, false), true, t4, true, false));
        assert!(!alias_tiled_allowed(true, alias_tiled_amd_for(None, false, false), false, t4, true, false));
        assert!(!alias_tiled_allowed(true, alias_tiled_amd_for(None, false, false), true, t1, true, false));
        assert!(!alias_tiled_allowed(true, alias_tiled_amd_for(None, false, false), true, t4, true, true));
        // Non-AMD unchanged.
        assert!(alias_tiled_allowed(true, false, true, t2, false, false));
        assert!(!alias_tiled_allowed(true, false, true, t2, false, true));
    }

    #[test]
    fn split_tile_heaps_caps_chunks_and_never_splits_whole_members() {
        let mib = 1u64 << 20;
        let max_bytes = 512 * mib;
        let top_1780 = 1780 * 16; // 1780 MiB in 64 KiB tiles

        // max=0 keeps a single heap.
        assert_eq!(split_tile_heaps(top_1780, &[], 1, 0), vec![(0, top_1780)]);
        assert_eq!(split_tile_heaps(0, &[], 1, max_bytes), vec![(0, 1)]);

        // 1780 MiB splits cleanly into 4 heaps <= 512 MiB.
        let chunks = split_tile_heaps(top_1780, &[], 1, max_bytes);
        assert_eq!(chunks.len(), 4);
        assert_eq!(chunks.first().unwrap().0, 0);
        assert_eq!(chunks.last().unwrap().1, top_1780);
        for w in chunks.windows(2) {
            assert_eq!(w[0].1, w[1].0);
        }
        for &(s, e) in &chunks {
            assert!((e - s) * PAGE as u64 <= max_bytes);
        }

        // Straddling whole member pulls the boundary back and keeps 4 MiB (64-tile) alignment.
        let align_4mb = 64u64;
        let wholes = vec![(8100, 8300), (16000, 17000)];
        let aligned = split_tile_heaps(top_1780, &wholes, align_4mb, max_bytes);
        assert_eq!(aligned.first().unwrap().0, 0);
        assert_eq!(aligned.last().unwrap().1, top_1780);
        for &(s, e) in &aligned {
            assert_eq!(s % align_4mb, 0, "chunk start {s} not aligned to {align_4mb}");
            assert!(e == top_1780 || e % align_4mb == 0, "chunk end {e} not aligned to {align_4mb}");
            for &(ws, we) in &wholes {
                assert!(!(ws < e && e < we), "boundary {e} splits whole member [{ws}, {we})");
            }
        }

        // Oversized single whole member starting at 0 extends past cap instead of looping.
        let big = split_tile_heaps(20_000, &[(0, 10_000)], align_4mb, max_bytes);
        assert_eq!(big[0], (0, 10_048));
        assert_eq!(big[1], (10_048, 18_240));
        assert_eq!(big[2], (18_240, 20_000));

        // Overlapping whole members straddling a split boundary stay whole inside one heap.
        let overlap_wholes = vec![(8000, 8250), (8150, 8400)];
        let overlap = split_tile_heaps(top_1780, &overlap_wholes, align_4mb, max_bytes);
        assert_eq!(overlap.first().unwrap().0, 0);
        assert_eq!(overlap.last().unwrap().1, top_1780);
        for &(s, e) in &overlap {
            assert_eq!(s % align_4mb, 0);
            assert!(e == top_1780 || e % align_4mb == 0);
            for &(ws, we) in &overlap_wholes {
                assert!(!(ws < e && e < we), "boundary {e} splits overlapping whole [{ws}, {we})");
            }
        }

        // max_heap_bytes not divisible by align_tiles * PAGE still produces aligned chunks within cap.
        let non_mult = split_tile_heaps(top_1780, &[], align_4mb, 513 * mib);
        assert_eq!(non_mult.first().unwrap().0, 0);
        assert_eq!(non_mult.last().unwrap().1, top_1780);
        for &(s, e) in &non_mult {
            assert_eq!(s % align_4mb, 0);
            assert!(e == top_1780 || e % align_4mb == 0);
            assert!((e - s) * PAGE as u64 <= 513 * mib);
        }
    }

    #[test]
    fn heap_mapping_batches_uses_fast_path_for_single_heap_and_skip_ranges_for_multi_heap() {
        // Single-heap fast path: no SKIP flags, contiguous runs coalesced.
        let single = heap_mapping_batches(&[(2, 10), (2, 11), (2, 12), (2, 20), (2, 21)]);
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].heap_idx, 2);
        assert!(!single[0].has_skips);
        assert!(single[0].flags.is_empty());
        assert_eq!(single[0].starts, vec![10, 20]);
        assert_eq!(single[0].counts, vec![3, 2]);

        // Multi-heap path: per-heap SKIP ranges summing to total tile count.
        let tiles = vec![(0, 5), (0, 6), (1, 0), (1, 1), (0, 7)];
        let multi = heap_mapping_batches(&tiles);
        assert_eq!(multi.len(), 2);

        let b0 = &multi[0];
        assert_eq!(b0.heap_idx, 0);
        assert!(b0.has_skips);
        assert_eq!(b0.starts, vec![5, 0, 7]);
        assert_eq!(b0.counts, vec![2, 2, 1]);
        assert_eq!(b0.flags, vec![D3D12_TILE_RANGE_FLAG_NONE, D3D12_TILE_RANGE_FLAG_SKIP, D3D12_TILE_RANGE_FLAG_NONE]);
        assert_eq!(b0.counts.iter().sum::<u32>() as usize, tiles.len());

        let b1 = &multi[1];
        assert_eq!(b1.heap_idx, 1);
        assert!(b1.has_skips);
        assert_eq!(b1.starts, vec![0, 0, 0]);
        assert_eq!(b1.counts, vec![2, 2, 1]);
        assert_eq!(b1.flags, vec![D3D12_TILE_RANGE_FLAG_SKIP, D3D12_TILE_RANGE_FLAG_NONE, D3D12_TILE_RANGE_FLAG_SKIP]);
        assert_eq!(b1.counts.iter().sum::<u32>() as usize, tiles.len());
    }
}
