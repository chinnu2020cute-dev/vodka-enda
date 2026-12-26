//! Raw reflections for Ray Reconstruction (`LARP_RR_RAW`, experimental, off by default):
//! the network is given the ray-traced reflections as they were traced, in place of what the
//! title's own denoiser made of them. Ported from larp-more-better v0.8.1 (GPL-3.0; raw
//! reflections by Beer), in the form that is settled once at start.
//!
//! Three things make it up. The title's code is changed so its reflections run at the full
//! grid with their history and spatial filters off (`larp_hle::rr_raw`), five of its programs
//! are translated differently ([`larp_shader::emit::RR_RAW`]), and the passes here write the
//! traced samples, in the title's own packing and scale, over what its three resolves wrote:
//! - after the opaque resolve ([`RESOLVE`]): each sample weighted as the title's filter
//!   weighs it, without the filter ([`ENERGY`]);
//! - after the water and glass resolves ([`WATER_RESOLVE`], [`ALPHA_RESOLVE`]): the samples
//!   scaled by the rays they stand for ([`LAYERS`]).
//!
//! The culling pass rewrites the ray words in place and later passes write over them, so
//! they are copied to a texture of ours after the prepass and again after the culling
//! ([`RAYS_COPY`]), with the number of their frame: the opaque pass writes nothing where that
//! is not its own frame's. A pass that cannot be recorded leaves the title's result, and says
//! why once.
//!
//! Every texture is taken as the dispatch just recorded had it in its views: up to date, and
//! in the layout for that use. The layout is not asked for: a list's first use of a texture
//! is stated in a list submitted ahead of it, which is not known while this one records.
//!
//! Not ported: guides for the water and glass layers, so the network is given those of the
//! opaque surface behind them. Unlike upstream, a budget that places textures over each other
//! does not turn this off: the words are copied before others use their memory.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::convert::{slot_offset, views_slot};
use crate::barriers;
use crate::descriptor::View;
use crate::host::HostList;
use crate::object::This;
use crate::resource::HostTexture;

/// The title's programs the passes follow, by hash.
const PREPASS: &str = "fd8393c7f4e0e3da";
const CULL: &str = "03e3e26783a5799b";
const RESOLVE: &str = "4031c6c05fa7ec48";
const WATER_RESOLVE: &str = "441c0b3940ddfa2d";
const ALPHA_RESOLVE: &str = "1069ceb574bc92ca";

/// A view in a descriptor table: the table's root slot and the view's dword in it.
pub(crate) type Slot = (u8, u32);
const FRAME: Slot = (0, 1032);
const FRAME_BYTES: u64 = 0x194;
const SCALES: Slot = (0, 176);
const SCALES_BYTES: u64 = 8;
const EXPOSURE: Slot = (0, 688);
/// The ray words: as the prepass writes them, and as the culling pass rewrites them.
const RAYS: Slot = (1, 136);
const CULLED: Slot = (1, 72);
const SAMPLES: Slot = (1, 48);
const MATERIAL: Slot = (1, 96);
const OUTPUTS: [Slot; 2] = [(1, 120), (1, 136)];
const LAYER_SAMPLES: Slot = (1, 72);
const LAYER_OWNERS: Slot = (1, 40);
const LAYER_OUTPUTS: [Slot; 2] = [(1, 80), (1, 88)];

/// The rays kept of each four, in the opaque, water and glass layers: all of them, as the
/// changed programs trace them.
const KEPT: u32 = 4;
/// The weight filter's radius, and the most its samples' roughness may differ.
const RADIUS: u32 = 4;
const ROUGHNESS: f32 = 0.1;
/// Bits of a pass's flags: the scales and the frame's values come from their buffers.
const FROM_BUFFERS: u32 = 1 | 2;
/// The energy pass's second output is another texture; the layer pass's.
const SECOND: u32 = 1 << 5;
const LAYER_SECOND: u32 = 1 << 2;
const LAYER_WATER: u32 = 1;
/// The title's dispatch was indirect with a count: nothing is written where it is zero.
const GATED: u32 = 1 << 7;

const ENERGY: &str = include_str!("raw_energy.hlsl");
const LAYERS: &str = include_str!("raw_layers.hlsl");
const RAYS_COPY: &str = include_str!("raw_rays.hlsl");

/// Set from `settings.rs`: 0 = not set (the environment's), 1 = off, 2 = on.
static ASKED: AtomicU8 = AtomicU8::new(0);
static ARMED: AtomicBool = AtomicBool::new(false);
static REFUSED: OnceLock<String> = OnceLock::new();
static RECORDED: AtomicU64 = AtomicU64::new(0);

/// What the settings ask: `None` leaves it to `LARP_RR_RAW`.
pub fn ask(on: Option<bool>) {
    ASKED.store(on.map_or(0, |on| 1 + u8::from(on)), Relaxed);
}

fn env_asked() -> Option<bool> {
    static ENV: OnceLock<Option<bool>> = OnceLock::new();
    *ENV.get_or_init(|| super::env_flag("LARP_RR_RAW"))
}

pub fn asked() -> bool {
    match ASKED.load(Relaxed) {
        0 => env_asked().unwrap_or(false),
        asked => asked == 2,
    }
}

fn explicitly_off_for(asked: u8, env: Option<bool>) -> bool {
    match asked {
        1 => true,
        2 => false,
        _ => env == Some(false),
    }
}

/// Whether `LARP_RR_RAW` or settings explicitly turned raw reflections off.
pub fn explicitly_off() -> bool {
    explicitly_off_for(ASKED.load(Relaxed), env_asked())
}

fn unavailable_for(
    dlss_rr: bool,
    dlss_at_start: bool,
    rr_asked: bool,
    rayregen_ready: bool,
) -> Option<&'static str> {
    if rayregen_ready {
        None
    } else if !dlss_rr {
        Some("needs an NVIDIA RTX card with DLSS Ray Reconstruction")
    } else if !dlss_at_start {
        Some("needs DLSS as the upscaler when the game starts")
    } else if !rr_asked {
        Some("needs Ray Reconstruction on when the game starts")
    } else {
        None
    }
}

/// Why Ray Reconstruction / Ray Regeneration would not take raw reflections if the title started now.
pub fn unavailable() -> Option<&'static str> {
    unavailable_for(
        crate::dlss::rr_available(),
        crate::dlss::rr_at_start(),
        super::asked(),
        crate::rayregen::ready(),
    )
}

/// On for the run: the title's code is changed. Before its first shader is translated.
pub fn arm() {
    larp_shader::emit::set_rr_raw();
    ARMED.store(true, Relaxed);
    // Compiled off the title's threads; one that needs a pass earlier waits for it.
    let _ = std::thread::Builder::new().name("rr raw passes".to_owned()).spawn(|| {
        let _ = (code(Kind::Rays), code(Kind::Energy), code(Kind::Layers));
    });
}

/// Off for the run, and why.
pub fn refuse(why: String) {
    let _ = REFUSED.set(why);
}

/// Whether raw reflections are on for this run.
pub fn armed() -> bool {
    ARMED.load(Relaxed)
}

pub fn status() -> String {
    if armed() {
        let state = match RECORDED.load(Relaxed) {
            _ if crate::rayregen::armed() => {
                format!("On with FSR Ray Regeneration ({})", crate::rayregen::status().trim_end_matches('.'))
            }
            _ if !super::ready() => "On, but Ray Reconstruction is not running: reflections are noisy".to_owned(),
            0 => "On (waiting for ray-traced reflections)".to_owned(),
            n => format!("Active ({n} passes; Reflections held at Ultra)"),
        };
        return if asked() || crate::rayregen::armed() { format!("{state}.") } else { format!("{state}. Turns off when the game restarts.") };
    }
    match (asked(), REFUSED.get()) {
        (true, Some(why)) => format!("Off: {why}."),
        (true, None) => match unavailable() {
            Some(why) => format!("Off: {why}."),
            None => "Turns on when the game restarts.".to_owned(),
        },
        // (The reason before it is turned on, too: on a card that cannot, nobody need try.)
        (false, _) => unavailable().map_or("Off.".to_owned(), |why| format!("Off: {why}.")),
    }
}

/// What a dispatch of the title's is to raw reflections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    Prepass,
    Cull,
    Resolve,
    Water,
    Alpha,
}

pub(crate) fn role(hash: &str) -> Option<Role> {
    Some(match hash {
        PREPASS => Role::Prepass,
        CULL => Role::Cull,
        RESOLVE => Role::Resolve,
        WATER_RESOLVE => Role::Water,
        ALPHA_RESOLVE => Role::Alpha,
        _ => return None,
    })
}

/// What a pass asks of the title's dispatch just recorded.
pub(crate) trait Bound {
    /// The view the dispatch had at `slot`, one placed in memory as its texture's.
    fn view(&self, slot: Slot) -> Option<View>;
    /// The host address of the first `bytes` of the buffer view at `slot`, brought up to
    /// date for the list.
    fn buffer(&mut self, slot: Slot, bytes: u64) -> Option<u64>;
}

/// After the title's dispatch of a program with a [`Role`]. `gate`: the host address of an
/// indirect dispatch's count. Whether something was recorded that left the list's pipeline,
/// roots and heaps ours.
pub(crate) fn dispatched(list: &HostList, role: Role, gate: Option<u64>, bound: &mut dyn Bound) -> bool {
    let recorded = match role {
        // (The barriers here are a graphics list's.)
        _ if list.compute => Err("it runs on a compute queue"),
        Role::Prepass => copy_rays(list, bound, RAYS),
        Role::Cull => copy_rays(list, bound, CULLED),
        Role::Resolve => energy(list, gate, bound),
        Role::Water | Role::Alpha => layer(list, role, gate, bound),
    };
    match recorded {
        Ok(()) => {
            if !matches!(role, Role::Prepass | Role::Cull) {
                RECORDED.fetch_add(1, Relaxed);
            }
            true
        }
        Err(why) => {
            // A failed raw resolve never reaches the denoiser's own skip path.
            if matches!(role, Role::Resolve) && crate::rayregen::active() {
                crate::rayregen::note_reset();
            }
            left(role, why);
            false
        }
    }
}

/// Says once for each program why the title's result is left.
fn left(role: Role, why: &str) {
    static SAID: AtomicU8 = AtomicU8::new(0);
    let bit = 1 << role as u8;
    if SAID.fetch_or(bit, Relaxed) & bit == 0 {
        tracing::warn!(?role, "raw reflections: the title's result is left: {why} (said once)");
    }
}

/// Our copy of the ray words (a row taller than they are), and their size.
struct Rays(Option<(ID3D12Resource, [u32; 2])>);
// SAFETY: a D3D12 resource is free-threaded; reached under the lock.
unsafe impl Send for Rays {}
static COPY: Mutex<Rays> = Mutex::new(Rays(None));

/// Copies the ray words the dispatch wrote at `slot`, and the number of its frame, to our
/// texture.
fn copy_rays(list: &HostList, bound: &mut dyn Bound, slot: Slot) -> Result<(), &'static str> {
    let words = write(bound, slot, [1, 1]).ok_or("the ray words are in no texture of 32-bit words")?;
    let frame = bound.buffer(FRAME, FRAME_BYTES).ok_or("the frame's constants are not there")?;
    // SAFETY: a live texture.
    let desc = unsafe { words.texture.GetDesc() };
    let size = [desc.Width as u32, desc.Height];
    let host = crate::host::host().ok_or("no host device")?;
    let target = {
        let mut held = COPY.lock().unwrap_or_else(|e| e.into_inner());
        match &held.0 {
            Some((texture, was)) if *was == size => texture.clone(),
            _ => {
                let made = super::convert::create_texture(&host.device, [size[0], size[1] + 1], DXGI_FORMAT_R32_UINT)
                    .map_err(|_| "the ray words' copy could not be made")?;
                held.0 = Some((made.clone(), size));
                made
            }
        }
    };
    list.hold(Box::new(words.clone()));
    list.keep(&target);
    let around = barriers::srv_to_uav_around(&target);
    record(list, Kind::Rays, &size, &[frame], &[], [&words.texture, &target], size, Some(around))
}

/// Drops the copy, as the guides' textures go.
pub(super) fn release() {
    let copy = COPY.lock().unwrap_or_else(|e| e.into_inner()).0.take();
    drop(copy);
}

fn plain(desc: &D3D12_RESOURCE_DESC) -> bool {
    desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.SampleDesc.Count == 1 && desc.DepthOrArraySize == 1
}

/// The host texture of a texture view, and the format the view has it in.
fn texture(view: &View) -> Option<(Arc<HostTexture>, u32)> {
    let (resource, view) = match view {
        View::Shader(resource, view) | View::Unordered(resource, _, view) => (*resource as This, view),
        _ => return None,
    };
    let copy = crate::resource::host_copy(resource)?;
    let asked = view.as_ref().map(|v| crate::resource::pc_format(v[0])).filter(|&f| f != 0);
    // SAFETY: a live texture.
    let asked = asked.unwrap_or_else(|| unsafe { copy.texture.GetDesc() }.Format.0 as u32);
    Some((copy, asked))
}

/// Whether a texture of `format`, castable to `casts`, can be viewed as `view`.
fn fits(format: u32, view: u32, casts: &[u32]) -> bool {
    format == view || casts.contains(&view) || super::typeless(format) && crate::resource::family(view) == format
}

/// A texture a pass reads, the format it is viewed in and the view's component mapping.
type Seen<'a> = (&'a ID3D12Resource, DXGI_FORMAT, u32);

struct Read {
    copy: Arc<HostTexture>,
    format: DXGI_FORMAT,
    mapping: u32,
}

impl Read {
    fn seen(&self) -> Seen<'_> {
        (&self.copy.texture, self.format, self.mapping)
    }
}

/// The texture at `slot` for a pass to read, at least `size`.
fn read(bound: &dyn Bound, slot: Slot, size: [u32; 2], what: &'static str) -> Result<Read, &'static str> {
    let view = bound.view(slot).ok_or(what)?;
    let View::Shader(_, words) = &view else { return Err(what) };
    let mapping = match words {
        Some(words) => first_mip_mapping(words).ok_or(what)?,
        None => D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
    };
    let (copy, format) = texture(&view).ok_or(what)?;
    // SAFETY: a live texture.
    let desc = unsafe { copy.texture.GetDesc() };
    if !plain(&desc)
        || desc.Width < u64::from(size[0])
        || desc.Height < size[1]
        || !fits(desc.Format.0 as u32, format, copy.casts())
    {
        return Err(what);
    }
    Ok(Read { copy, format: DXGI_FORMAT(format as i32), mapping })
}

/// The component mapping of a shader view of a plain 2D texture's first mip, the default
/// where the view names none; `None` for a view of anything else.
fn first_mip_mapping(words: &[u32; 10]) -> Option<u32> {
    const { assert!(size_of::<D3D12_SHADER_RESOURCE_VIEW_DESC>() <= size_of::<[u32; 10]>()) };
    /// Set in every mapping D3D12 makes.
    const NAMED: u32 = 1 << 12;
    // SAFETY: the words hold the description; its 2D member is read for a 2D view alone.
    unsafe {
        let desc = std::ptr::from_ref(words).cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>().read_unaligned();
        let first = desc.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D
            && desc.Anonymous.Texture2D.MostDetailedMip == 0
            && desc.Anonymous.Texture2D.PlaneSlice == 0;
        let named = desc.Shader4ComponentMapping & NAMED != 0;
        first.then_some(if named { desc.Shader4ComponentMapping } else { D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING })
    }
}

/// The texture of 32-bit words at `slot` for a pass to write.
fn write(bound: &dyn Bound, slot: Slot, size: [u32; 2]) -> Option<Arc<HostTexture>> {
    let view = bound.view(slot)?;
    let View::Unordered(_, 0, words) = &view else { return None };
    if words.as_ref().is_some_and(|w| !first_mip(w)) {
        return None;
    }
    let (copy, format) = texture(&view)?;
    // SAFETY: a live texture.
    let desc = unsafe { copy.texture.GetDesc() };
    (plain(&desc)
        && format == DXGI_FORMAT_R32_UINT.0 as u32
        && fits(desc.Format.0 as u32, format, copy.casts())
        && desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
        && desc.Width >= u64::from(size[0])
        && desc.Height >= size[1])
    .then_some(copy)
}

/// Whether an unordered access view is of a plain 2D texture's first mip.
fn first_mip(words: &[u32; 10]) -> bool {
    const { assert!(size_of::<D3D12_UNORDERED_ACCESS_VIEW_DESC>() <= size_of::<[u32; 10]>()) };
    // SAFETY: the words hold the description; its 2D member is read for a 2D view alone.
    unsafe {
        let desc = std::ptr::from_ref(words).cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>().read_unaligned();
        desc.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2D
            && desc.Anonymous.Texture2D.MipSlice == 0
            && desc.Anonymous.Texture2D.PlaneSlice == 0
    }
}

/// The outputs at `slots`: both, or the one that is there alone.
#[allow(clippy::type_complexity)]
fn outputs(
    bound: &dyn Bound,
    slots: [Slot; 2],
    size: [u32; 2],
) -> Result<(Arc<HostTexture>, Option<Arc<HostTexture>>), &'static str> {
    let [first, second] = slots.map(|slot| write(bound, slot, size));
    match (first, second) {
        (Some(first), Some(second)) if !Arc::ptr_eq(&first, &second) => Ok((first, Some(second))),
        (Some(only), _) | (None, Some(only)) => Ok((only, None)),
        (None, None) => Err("its output is no texture of packed colour"),
    }
}

fn energy(list: &HostList, gate: Option<u64>, bound: &mut dyn Bound) -> Result<(), &'static str> {
    let size = crate::dlss::last_render()
        .or_else(|| super::gbuffer::latest_largest(crate::queue::presented() + 1).map(|b| b.size))
        .ok_or("the upscaler and G-buffer have not run yet")?;
    let samples = read(bound, SAMPLES, size, "its samples are not there")?;
    let material = read(bound, MATERIAL, size, "its material is not there")?;
    let exposure = read(bound, EXPOSURE, [1, 1], "its exposure is not there")?;
    // Both opaque outputs, as the resolve writes them: with one refused the title's stay whole.
    let first = write(bound, OUTPUTS[0], size).ok_or("its first output is no texture of packed colour")?;
    let second = write(bound, OUTPUTS[1], size).ok_or("its second output is no texture of packed colour")?;
    let rays = {
        let held = COPY.lock().unwrap_or_else(|e| e.into_inner());
        let (texture, was) = held.0.as_ref().ok_or("its ray words were not seen")?;
        if was[0] < size[0] || was[1] < size[1] {
            return Err("its ray words are not at the full grid");
        }
        texture.clone()
    };
    let scales = bound.buffer(SCALES, SCALES_BYTES).ok_or("its scales are not there")?;
    let frame = bound.buffer(FRAME, FRAME_BYTES).ok_or("the frame's constants are not there")?;
    let constants = energy_constants(size, !Arc::ptr_eq(&first, &second), gate.is_some());
    let reads = [
        samples.seen(),
        (&rays, DXGI_FORMAT_R32_UINT, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING),
        material.seen(),
        exposure.seen(),
    ];
    for copy in [&samples.copy, &material.copy, &exposure.copy, &first, &second] {
        list.hold(Box::new(copy.clone()));
    }
    list.keep(&rays);
    // (A gate that is not used is not read, but a root view has to be of something.)
    let buffers = [scales, frame, gate.unwrap_or(frame)];
    record(list, Kind::Energy, &constants, &buffers, &reads, [&first.texture, &second.texture], size, None)?;
    if crate::rayregen::active() {
        let second_tex = (!Arc::ptr_eq(&first, &second)).then_some(&second.texture);
        let _ = crate::rayregen::denoise_opaque_specular(list, size, gate, &rays, frame, &first.texture, second_tex);
    }
    Ok(())
}

fn layer(list: &HostList, role: Role, gate: Option<u64>, bound: &mut dyn Bound) -> Result<(), &'static str> {
    let size = crate::dlss::last_render()
        .or_else(|| super::gbuffer::latest_largest(crate::queue::presented() + 1).map(|b| b.size))
        .ok_or("the upscaler and G-buffer have not run yet")?;
    let samples = read(bound, LAYER_SAMPLES, size, "its samples are not there")?;
    let owners = read(bound, LAYER_OWNERS, size, "its ray words are not there")?;
    if !matches!(samples.format, DXGI_FORMAT_R11G11B10_FLOAT | DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R32G32B32A32_FLOAT) {
        return Err("its samples are in no format of colour");
    }
    if owners.format != DXGI_FORMAT_R32_UINT {
        return Err("its ray words are in no format of words");
    }
    let (first, second) = outputs(bound, LAYER_OUTPUTS, size)?;
    let gate_at = gate.or_else(crate::shadow::zeros).ok_or("no buffer of zeros")?;
    let constants = layer_constants(size, role == Role::Water, second.is_some(), gate.is_some());
    let reads = [samples.seen(), owners.seen()];
    let second = second.as_ref().unwrap_or(&first);
    for copy in [&samples.copy, &owners.copy, &first, second] {
        list.hold(Box::new(copy.clone()));
    }
    record(list, Kind::Layers, &constants, &[gate_at], &reads, [&first.texture, &second.texture], size, None)
}

fn energy_constants(size: [u32; 2], second: bool, gated: bool) -> [u32; 12] {
    let flags = FROM_BUFFERS | if second { SECOND } else { 0 } | if gated { GATED } else { 0 };
    // (The scales and the frame's three values are read from their buffers; the inverse of
    // the rays kept is 1; the ray words are at the full grid.)
    [flags, 0, 0, 0, 0, 0, RADIUS, ROUGHNESS.to_bits(), 1f32.to_bits(), size[0], size[1], 0]
}

fn layer_constants(size: [u32; 2], water: bool, second: bool, gated: bool) -> [u32; 4] {
    let flags = if water { LAYER_WATER } else { 0 }
        | if second { LAYER_SECOND } else { 0 }
        | if gated { GATED } else { 0 };
    [size[0], size[1], KEPT, flags]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Rays,
    Energy,
    Layers,
}

impl Kind {
    fn source(self) -> &'static str {
        match self {
            Kind::Rays => RAYS_COPY,
            Kind::Energy => ENERGY,
            Kind::Layers => LAYERS,
        }
    }

    /// The pixels of a thread group's side.
    fn group(self) -> u32 {
        match self {
            Kind::Energy => 16,
            Kind::Rays | Kind::Layers => 8,
        }
    }

    fn zone(self) -> &'static str {
        match self {
            Kind::Rays => "layer: rr raw rays copy",
            Kind::Energy => "layer: rr raw energy",
            Kind::Layers => "layer: rr raw layers",
        }
    }
}

fn code(kind: Kind) -> &'static Result<Vec<u8>, String> {
    static CODE: [OnceLock<Result<Vec<u8>, String>>; 3] = [const { OnceLock::new() }; 3];
    CODE[kind as usize].get_or_init(|| {
        crate::host::compile(kind.source(), windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .map_err(|e| e.to_string())
    })
}

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
unsafe impl Sync for Pass {}

impl Pass {
    fn new(device: &ID3D12Device, kind: Kind) -> Result<Pass, String> {
        let code = code(kind).as_ref().map_err(Clone::clone)?;
        // SAFETY: a compiled shader that carries its root signature.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, code).map_err(|e| e.to_string())?;
            let pso = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
                .map_err(|e| e.to_string())?;
            Ok(Pass { root, pso })
        }
    }

    fn of(device: &ID3D12Device, kind: Kind) -> Result<&'static Pass, &'static str> {
        static MADE: [OnceLock<Result<Pass, String>>; 3] = [const { OnceLock::new() }; 3];
        let made = MADE[kind as usize].get_or_init(|| {
            Pass::new(device, kind).inspect_err(|e| tracing::warn!(?kind, "raw reflections: a pass could not be made: {e}"))
        });
        made.as_ref().map_err(|_| "our pass could not be made")
    }

    /// Sets the pass and dispatches it over `size`: its constants, its root buffers (host
    /// addresses) and its table of views.
    fn run(
        &self,
        list: &ID3D12GraphicsCommandList,
        kind: Kind,
        constants: &[u32],
        buffers: &[u64],
        (heap, table): (&ID3D12DescriptorHeap, D3D12_GPU_DESCRIPTOR_HANDLE),
        size: [u32; 2],
    ) {
        // SAFETY: an open list, live objects, and the parameters the root signature names.
        unsafe {
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            list.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
            for (i, &at) in buffers.iter().enumerate() {
                list.SetComputeRootShaderResourceView(1 + i as u32, at);
            }
            list.SetComputeRootDescriptorTable(1 + buffers.len() as u32, table);
            list.Dispatch(size[0].div_ceil(kind.group()), size[1].div_ceil(kind.group()), 1);
        }
    }
}

/// Writes the views of `reads` then `writes` from descriptor `first` of `heap` on; the
/// first's place for the root table.
fn make_views(
    device: &ID3D12Device,
    heap: &ID3D12DescriptorHeap,
    first: usize,
    reads: &[Seen<'_>],
    writes: [&ID3D12Resource; 2],
) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    // SAFETY: views of live textures into descriptors no list on the card names.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let start = heap.GetCPUDescriptorHandleForHeapStart().ptr + first * step;
        let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + i * step };
        for (i, (texture, format, mapping)) in reads.iter().enumerate() {
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: *format,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: *mapping,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            };
            device.CreateShaderResourceView(*texture, Some(&desc), at(i));
        }
        for (i, texture) in writes.iter().enumerate() {
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_UINT,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
            };
            device.CreateUnorderedAccessView(*texture, None, Some(&desc), at(reads.len() + i));
        }
        D3D12_GPU_DESCRIPTOR_HANDLE { ptr: heap.GetGPUDescriptorHandleForHeapStart().ptr + (first * step) as u64 }
    }
}

/// Records a pass. `ours`: the barriers around it for a texture of ours that it writes; the
/// title's are in the layout its dispatch wrote them in.
#[allow(clippy::too_many_arguments)]
fn record(
    list: &HostList,
    kind: Kind,
    constants: &[u32],
    buffers: &[u64],
    reads: &[Seen<'_>],
    writes: [&ID3D12Resource; 2],
    size: [u32; 2],
    ours: Option<[barriers::Texture; 2]>,
) -> Result<(), &'static str> {
    if reads.iter().any(|(read, ..)| writes.iter().any(|write| read.as_raw() == write.as_raw())) {
        return Err("an output of its is also read");
    }
    let host = crate::host::host().ok_or("no host device")?;
    let pass = Pass::of(&host.device, kind)?;
    let (heap, slot) = views_slot(list, &host.device).map_err(|_| "no heap for our views")?;
    let table = make_views(&host.device, &heap, slot_offset(slot, 1), reads, writes);
    list.keep(&heap);
    list.note_gpu_work();
    crate::cardzones::own(list, kind.zone());
    // The title's dispatch wrote what ours reads or writes, and may have read a count.
    barriers::sync_wait(list);
    let (there, back) = ours.map(|[there, back]| (there, back)).unzip();
    barriers::record_textures(&list.list, there.as_slice());
    pass.run(&list.list, kind, constants, buffers, (&heap, table), size);
    barriers::record_textures(&list.list, back.as_slice());
    // The title does not know of ours: it may have no barrier before its next use.
    barriers::sync_wait(list);
    Ok(())
}

#[cfg(test)]
mod tests;
