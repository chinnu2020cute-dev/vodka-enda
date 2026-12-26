//! The passes run on WARP, the software device every Windows has.

use std::sync::MutexGuard;

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

use super::*;

const SIZE: [u32; 2] = [24, 20];
const ROW: usize = 256;

struct Rig {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    kept: Vec<ID3D12Resource>,
    /// Held to the end, one rig at a time: WARP's compiler (d3d10warp 10.0.26100) crashes in
    /// `~ShaderJIT` when several threads have it compile compute shaders like these at once.
    _alone: MutexGuard<'static, ()>,
}

fn transition(texture: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    crate::host::transition(texture, from, to)
}

impl Rig {
    fn new() -> Option<Rig> {
        static ALONE: Mutex<()> = Mutex::new(());
        let alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: plain DXGI and D3D12 calls.
        unsafe {
            let adapter: IDXGIAdapter = CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter()).ok()?;
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).ok()?;
            let device = device?;
            let queue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).ok()?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
            let list = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
            Some(Rig { device, queue, allocator, list, kept: Vec::new(), _alone: alone })
        }
    }

    fn buffer(&mut self, heap: D3D12_HEAP_TYPE, bytes: usize, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: a plain committed buffer.
        unsafe {
            self.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: bytes as u64,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut made,
                )
                .unwrap();
        }
        let made = made.unwrap();
        self.kept.push(made.clone());
        made
    }

    fn upload(&mut self, bytes: &[u8]) -> ID3D12Resource {
        let buffer = self.buffer(D3D12_HEAP_TYPE_UPLOAD, bytes.len(), D3D12_RESOURCE_STATE_GENERIC_READ);
        // SAFETY: mapped for the copy.
        unsafe {
            let mut at = std::ptr::null_mut();
            buffer.Map(0, None, Some(&mut at)).unwrap();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), at.cast(), bytes.len());
            buffer.Unmap(0, None);
        }
        buffer
    }

    fn footprint(buffer: &ID3D12Resource, format: DXGI_FORMAT, size: [u32; 2]) -> D3D12_TEXTURE_COPY_LOCATION {
        D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed for the call; the rig keeps it.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: size[0], Height: size[1], Depth: 1, RowPitch: ROW as u32 },
                },
            },
        }
    }

    fn whole(texture: &ID3D12Resource) -> D3D12_TEXTURE_COPY_LOCATION {
        D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        }
    }

    /// A texture of 32-bit texels holding `texel`, left in `state`.
    fn texture(&mut self, format: DXGI_FORMAT, size: [u32; 2], state: D3D12_RESOURCE_STATES, texel: impl Fn(u32, u32) -> u32) -> ID3D12Resource {
        let mut bytes = vec![0u8; ROW * size[1] as usize];
        for y in 0..size[1] {
            for x in 0..size[0] {
                bytes[y as usize * ROW + x as usize * 4..][..4].copy_from_slice(&texel(x, y).to_le_bytes());
            }
        }
        let from = self.upload(&bytes);
        let mut made: Option<ID3D12Resource> = None;
        let flags = if state == D3D12_RESOURCE_STATE_UNORDERED_ACCESS { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE };
        // SAFETY: a plain committed texture, filled through the open list.
        unsafe {
            self.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: u64::from(size[0]),
                        Height: size[1],
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: format,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Flags: flags,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut made,
                )
                .unwrap();
            let made = made.unwrap();
            self.list.CopyTextureRegion(&Self::whole(&made), 0, 0, 0, &Self::footprint(&from, format, size), None);
            self.list.ResourceBarrier(&[transition(&made, D3D12_RESOURCE_STATE_COPY_DEST, state)]);
            self.kept.push(made.clone());
            made
        }
    }

    /// Runs `kind` and gives back the texels of its two outputs, which held `0xdead`.
    fn run(&mut self, kind: Kind, constants: &[u32], buffers: &[&[u8]], reads: &[Seen<'_>]) -> [Vec<u32>; 2] {
        self.run_over([|_, _| 0xdead; 2], kind, constants, buffers, reads)
    }

    /// As [`Rig::run`], over outputs that held `texels`.
    fn run_over(
        &mut self,
        texels: [fn(u32, u32) -> u32; 2],
        kind: Kind,
        constants: &[u32],
        buffers: &[&[u8]],
        reads: &[Seen<'_>],
    ) -> [Vec<u32>; 2] {
        let buffers: Vec<u64> = buffers
            .iter()
            // SAFETY: a live buffer.
            .map(|bytes| unsafe { self.upload(bytes).GetGPUVirtualAddress() })
            .collect();
        let out = texels.map(|texel| self.texture(DXGI_FORMAT_R32_UINT, SIZE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, texel));
        let back = [0, 1].map(|_| self.buffer(D3D12_HEAP_TYPE_READBACK, ROW * SIZE[1] as usize, D3D12_RESOURCE_STATE_COPY_DEST));
        let pass = Pass::new(&self.device, kind).expect("the pass is made");
        // SAFETY: one submission of a list of ours, waited for before its results are read.
        unsafe {
            let heap: ID3D12DescriptorHeap = self
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 16,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    ..Default::default()
                })
                .unwrap();
            let table = make_views(&self.device, &heap, 3, reads, [&out[0], &out[1]]);
            pass.run(&self.list, kind, constants, &buffers, (&heap, table), SIZE);
            for (out, back) in out.iter().zip(&back) {
                self.list.ResourceBarrier(&[transition(out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                self.list.CopyTextureRegion(&Self::footprint(back, DXGI_FORMAT_R32_UINT, SIZE), 0, 0, 0, &Self::whole(out), None);
            }
            self.list.Close().unwrap();
            self.queue.ExecuteCommandLists(&[Some(self.list.cast().unwrap())]);
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            fence.SetEventOnCompletion(1, event).unwrap();
            self.queue.Signal(&fence, 1).unwrap();
            WaitForSingleObject(event, INFINITE);
            let _ = windows::Win32::Foundation::CloseHandle(event);
            self.device.GetDeviceRemovedReason().expect("the device is still there");
            self.allocator.Reset().unwrap();
            self.list.Reset(&self.allocator, None).unwrap();
        }
        back.map(|back| {
            // SAFETY: the card is done with it.
            unsafe {
                let mut at = std::ptr::null_mut();
                back.Map(0, None, Some(&mut at)).unwrap();
                let texels = (0..SIZE[1] as usize)
                    .flat_map(|y| (0..SIZE[0] as usize).map(move |x| (y, x)))
                    .map(|(y, x)| at.cast::<u8>().add(y * ROW + x * 4).cast::<u32>().read())
                    .collect();
                back.Unmap(0, None);
                texels
            }
        })
    }
}

const READS: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

/// The number of the frame a pass is run in.
const NOW: u32 = 7;

fn frame_constants() -> Vec<u8> {
    let mut frame = vec![0u8; FRAME_BYTES as usize];
    for (at, value) in [(0x190, 0.5f32), (0x90, 0.5), (0x74, 8.0)] {
        frame[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    frame[0x180..0x184].copy_from_slice(&NOW.to_le_bytes());
    frame
}

fn seen(texture: &ID3D12Resource, format: DXGI_FORMAT) -> Seen<'_> {
    (texture, format, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING)
}

/// The colour of a texel of the title's packing.
fn unpacked(word: u32) -> [f32; 3] {
    let scale = 2f32.powi((word >> 27) as i32 - 24);
    [word & 511, word >> 9 & 511, word >> 18 & 511].map(|m| m as f32 * scale)
}

fn near(word: u32, want: [f32; 3]) -> bool {
    let got = unpacked(word);
    let peak = want.iter().fold(0.01f32, |a, &b| a.max(b));
    got.iter().zip(want).all(|(g, w)| (g - w).abs() <= peak / 128.0)
}

/// R11G11B10_FLOAT of powers of two.
fn colour(exponents: [i32; 3]) -> u32 {
    let e = exponents.map(|e| (e + 15) as u32);
    e[0] << 6 | e[1] << 17 | e[2] << 27
}

fn energy_run(rig: &mut Rig, ray: impl Fn(u32, u32) -> u32, exposure: f32, gate: Option<u32>) -> [Vec<u32>; 2] {
    energy_run_of(rig, NOW, ray, exposure, gate)
}

/// With ray words copied in frame `of`.
fn energy_run_of(rig: &mut Rig, of: u32, ray: impl Fn(u32, u32) -> u32, exposure: f32, gate: Option<u32>) -> [Vec<u32>; 2] {
    let samples = rig.texture(DXGI_FORMAT_R11G11B10_FLOAT, SIZE, READS, |_, _| colour([0, 1, -1]));
    let kept = |x, y| if y < SIZE[1] { ray(x, y) } else { of };
    let rays = rig.texture(DXGI_FORMAT_R32_UINT, [SIZE[0], SIZE[1] + 1], READS, kept);
    // The normal straight up (an even octahedral 0x800, 0x800), roughness one half.
    let material = rig.texture(DXGI_FORMAT_R8G8B8A8_UNORM, SIZE, READS, |_, _| 0x8080_0800);
    let exposure = rig.texture(DXGI_FORMAT_R32_FLOAT, [1, 1], READS, |_, _| exposure.to_bits());
    let scales: Vec<u8> = [2f32, 0.25].iter().flat_map(|v| v.to_le_bytes()).collect();
    let frame = frame_constants();
    let constants = energy_constants(SIZE, true, gate.is_some());
    rig.run(
        Kind::Energy,
        &constants,
        &[&scales, &frame, &gate.unwrap_or(0).to_le_bytes()],
        &[
            seen(&samples, DXGI_FORMAT_R11G11B10_FLOAT),
            seen(&rays, DXGI_FORMAT_R32_UINT),
            seen(&material, DXGI_FORMAT_R8G8B8A8_UNORM),
            seen(&exposure, DXGI_FORMAT_R32_FLOAT),
        ],
    )
}

#[test]
fn even_reflections_keep_their_colour_under_the_titles_scales() {
    let Some(mut rig) = Rig::new() else { return eprintln!("no WARP device: skipped") };
    let [first, second] = energy_run(&mut rig, |_, _| 0, 1.0, None);
    // Every sample weighs the same: the colour times the two scales (2 * 0.25).
    assert!(first.iter().all(|&w| near(w, [0.5, 1.0, 0.25])), "{:?}", first.iter().map(|&w| unpacked(w)).collect::<Vec<_>>());
    assert_eq!(first, second, "both outputs");
}

#[test]
fn a_filled_ray_is_black_and_an_untraced_pixel_keeps_its_sample() {
    let Some(mut rig) = Rig::new() else { return eprintln!("no WARP device: skipped") };
    let word = |x, y| match (x, y) {
        (3, 5) => 1 << 29,
        (9, 7) => u32::MAX,
        _ => 0,
    };
    let [first, _] = energy_run(&mut rig, word, 1.0, None);
    let at = |x: usize, y: usize| first[y * SIZE[0] as usize + x];
    assert!(near(at(3, 5), [0.0; 3]), "{:?}", unpacked(at(3, 5)));
    assert!(near(at(9, 7), [1.0, 2.0, 0.5]), "{:?}", unpacked(at(9, 7)));
    assert!(near(at(20, 18), [0.5, 1.0, 0.25]));
}

#[test]
fn an_unusable_exposure_leaves_the_samples_unscaled() {
    let Some(mut rig) = Rig::new() else { return eprintln!("no WARP device: skipped") };
    let [first, _] = energy_run(&mut rig, |_, _| 0, f32::NAN, None);
    assert!(first.iter().all(|&w| near(w, [1.0, 2.0, 0.5])));
}

#[test]
fn a_count_of_zero_writes_nothing() {
    let Some(mut rig) = Rig::new() else { return eprintln!("no WARP device: skipped") };
    let [first, second] = energy_run(&mut rig, |_, _| 0, 1.0, Some(0));
    assert!(first.iter().chain(&second).all(|&w| w == 0xdead));
    let [first, _] = energy_run(&mut rig, |_, _| 0, 1.0, Some(1));
    assert!(first.iter().all(|&w| near(w, [0.5, 1.0, 0.25])));
}

#[test]
fn ray_words_of_another_frame_write_nothing() {
    let Some(mut rig) = Rig::new() else { return eprintln!("no WARP device: skipped") };
    let [first, second] = energy_run_of(&mut rig, NOW - 1, |_, _| 0, 1.0, None);
    assert!(first.iter().chain(&second).all(|&w| w == 0xdead));
}

#[test]
fn the_ray_words_are_copied_with_the_number_of_their_frame() {
    let Some(mut rig) = Rig::new() else { return eprintln!("no WARP device: skipped") };
    // The rig's outputs are of one size: the words' last row is not theirs, but the number's.
    let size = [SIZE[0], SIZE[1] - 1];
    let texels: [fn(u32, u32) -> u32; 2] = [|x, y| 1 + x + 100 * y, |_, _| 0xdead];
    let [words, kept] = rig.run_over(texels, Kind::Rays, &size, &[&frame_constants()], &[]);
    let copied = (size[0] * size[1]) as usize;
    assert_eq!(words, (0..SIZE[1]).flat_map(|y| (0..SIZE[0]).map(move |x| 1 + x + 100 * y)).collect::<Vec<_>>());
    assert_eq!(kept[..copied], words[..copied]);
    assert_eq!(kept[copied], NOW);
    assert!(kept[copied + 1..].iter().all(|&w| w == 0xdead));
}

#[test]
fn a_view_is_read_with_its_mapping_and_only_of_a_first_mip() {
    let words = |dimension: u32, mapping: u32, mip: u32, plane: u32| [42, dimension, mapping, 0, mip, 1, plane, 0, 0, 0];
    let default = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    let two_d = D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32;
    assert_eq!(first_mip_mapping(&words(two_d, default, 0, 0)), Some(default));
    assert_eq!(first_mip_mapping(&words(two_d, 0, 0, 0)), Some(default));
    assert_eq!(first_mip_mapping(&words(two_d, 0x1000, 0, 0)), Some(0x1000));
    assert_eq!(first_mip_mapping(&words(two_d, default, 1, 0)), None);
    assert_eq!(first_mip_mapping(&words(two_d, default, 0, 1)), None);
    assert_eq!(first_mip_mapping(&words(D3D12_SRV_DIMENSION_TEXTURE3D.0 as u32, default, 0, 0)), None);
}

#[test]
fn a_layer_packs_its_samples_and_leaves_pixels_that_are_not_its_own() {
    let Some(mut rig) = Rig::new() else { return eprintln!("no WARP device: skipped") };
    let samples = rig.texture(DXGI_FORMAT_R11G11B10_FLOAT, SIZE, READS, |x, _| {
        // Past 48 is no reflection.
        if x == 2 { colour([6, 0, 0]) } else { colour([0, 1, -1]) }
    });
    let owners = rig.texture(DXGI_FORMAT_R32_UINT, SIZE, READS, |x, _| if x == 1 { u32::MAX } else { 1 << 31 });
    let constants = layer_constants(SIZE, true, true, false);
    let reads = [seen(&samples, DXGI_FORMAT_R11G11B10_FLOAT), seen(&owners, DXGI_FORMAT_R32_UINT)];
    let [first, second] = rig.run(Kind::Layers, &constants, &[&[0; 4]], &reads);
    for (i, &word) in first.iter().enumerate() {
        match i as u32 % SIZE[0] {
            1 => assert_eq!(word, 0xdead),
            2 => assert!(near(word, [0.0; 3])),
            _ => assert!(near(word, [1.0, 2.0, 0.5]), "{:?}", unpacked(word)),
        }
    }
    assert_eq!(first, second);
}

#[test]
fn the_programs_followed_have_the_roles_of_their_passes() {
    assert_eq!(role(PREPASS), Some(Role::Prepass));
    assert_eq!(role(CULL), Some(Role::Cull));
    assert_eq!(role("63381c3250b287fa"), None);
    // The prepass and the culling are programs whose code is changed.
    for hash in [PREPASS, CULL] {
        assert!(larp_shader::emit::RR_RAW.contains(&u64::from_str_radix(hash, 16).unwrap()));
    }
}

#[test]
fn a_view_fits_its_own_format_its_family_and_the_casts() {
    let (words, typeless, shared) = (42, 39, 67);
    assert!(fits(words, words, &[]));
    assert!(fits(typeless, words, &[]));
    assert!(fits(shared, words, &[words]));
    assert!(!fits(shared, words, &[]));
}

#[test]
fn off_until_asked_and_the_reason_is_told() {
    assert!(!armed());
    // No NGX in a test: the card cannot.
    assert_eq!(unavailable(), Some("needs an NVIDIA RTX card with DLSS Ray Reconstruction"));
    assert_eq!(unavailable_for(false, false, false, true), None);
}

#[test]
fn explicitly_off_respects_settings_override_over_env() {
    assert!(explicitly_off_for(0, Some(false)));
    assert!(!explicitly_off_for(0, Some(true)));
    assert!(!explicitly_off_for(0, None));
    assert!(explicitly_off_for(1, Some(true)));
    assert!(explicitly_off_for(1, None));
    assert!(!explicitly_off_for(2, Some(false)));
    assert!(!explicitly_off_for(2, None));
}
