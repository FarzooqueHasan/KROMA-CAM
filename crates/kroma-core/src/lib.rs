use std::sync::{
    atomic::{AtomicU8, Ordering},
    Arc,
};

use bytemuck::{Pod, Zeroable};

pub const FRAME_W: u32 = 960;
pub const FRAME_H: u32 = 540;
pub const FRAME_BYTES: usize = (FRAME_W * FRAME_H * 4) as usize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum FilterKind {
    Clean = 0,
    ThermalIr = 1,
    NightVision = 2,
    RetroVhs = 3,
    EightBit = 4,
    Minecraft = 5,
    StringArt = 6,
    ComicInk = 7,
    CyberGlitch = 8,
    Sketch = 9,
    Kaleidoscope = 10,
    NeonEdge = 11,
    PopArt = 12,
    Halftone = 13,
    OilPaint = 14,
    Duotone = 15,
    CrtMonitor = 16,
    Blueprint = 17,
    MatrixRain = 18,
    AsciiArt = 19,
}

impl FilterKind {
    pub const ALL: &'static [FilterKind] = &[
        FilterKind::ThermalIr,
        FilterKind::NightVision,
        FilterKind::RetroVhs,
        FilterKind::EightBit,
        FilterKind::Minecraft,
        FilterKind::StringArt,
        FilterKind::ComicInk,
        FilterKind::CyberGlitch,
        FilterKind::Sketch,
        FilterKind::Kaleidoscope,
        FilterKind::NeonEdge,
        FilterKind::PopArt,
        FilterKind::Halftone,
        FilterKind::OilPaint,
        FilterKind::Duotone,
        FilterKind::CrtMonitor,
        FilterKind::Blueprint,
        FilterKind::MatrixRain,
        FilterKind::AsciiArt,
        FilterKind::Clean,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::ThermalIr => "Thermal IR",
            Self::NightVision => "Night Vision",
            Self::RetroVhs => "Retro VHS",
            Self::EightBit => "8-Bit Pixel",
            Self::Minecraft => "Minecraft",
            Self::StringArt => "String Art",
            Self::ComicInk => "Comic Ink",
            Self::CyberGlitch => "Cyber Glitch",
            Self::Sketch => "Sketch",
            Self::Kaleidoscope => "Kaleidoscope",
            Self::NeonEdge => "Neon Edge",
            Self::PopArt => "Pop-Art 4x",
            Self::Halftone => "Halftone",
            Self::OilPaint => "Oil Paint",
            Self::Duotone => "Duotone",
            Self::CrtMonitor => "CRT Monitor",
            Self::Blueprint => "Blueprint",
            Self::MatrixRain => "Matrix Rain",
            Self::AsciiArt => "ASCII Code",
            Self::Clean => "No Filter",
        }
    }

    pub fn next(self) -> Self {
        let idx = Self::ALL.iter().position(|&f| f == self).unwrap_or(0);
        Self::ALL[(idx + 1) % Self::ALL.len()]
    }

    pub fn default_params(self) -> (f32, f32, u32) {
        match self {
            Self::ThermalIr => (1.35, 0.80, 0),
            Self::NightVision => (1.55, 0.0, 0),
            Self::RetroVhs => (0.0045, 0.06, 0),
            Self::EightBit => (8.0, 0.0, 0),
            Self::Minecraft => (18.0, 0.0, 0),
            Self::StringArt => (0.35, 1.15, 0),
            Self::ComicInk => (0.20, 0.0, 0),
            Self::CyberGlitch => (0.09, 0.0, 0),
            Self::Sketch => (3.4, 0.0, 0),
            Self::Kaleidoscope => (4.0, 0.0, 0),
            Self::NeonEdge => (4.2, 0.0, 0),
            Self::PopArt => (1.4, 0.0, 0),
            Self::Halftone => (9.0, 0.0, 0),
            Self::OilPaint => (6.0, 0.0, 0),
            Self::Duotone => (1.0, 0.0, 0),
            Self::CrtMonitor => (0.30, 0.0, 0),
            Self::Blueprint => (1.0, 0.0, 0),
            Self::MatrixRain => (10.0, 0.0, 0),
            Self::AsciiArt => (10.0, 0.0, 0),
            Self::Clean => (1.0, 0.0, 0),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum BgMode {
    Normal = 0,
    HideBg = 1,
    Cloak = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum BgStyle {
    Blur = 0,
    Dark = 1,
    Green = 2,
    Alpha = 3,
    Studio = 4,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FilterUniforms {
    pub resolution: [f32; 2],
    pub time: f32,
    pub filter_id: u32,
    pub portal_center: [f32; 2],
    pub portal_radius: f32,
    pub region_mode: u32,
    pub fx_enabled: u32,
    pub mirror: u32,
    pub bg_mode: u32,
    pub has_clean_plate: u32,
    pub palette_id: u32,
    pub bg_style: u32,
    pub param1: f32,
    pub param2: f32,
    pub bg_threshold: f32,
    pub _pad0: f32,
    pub _pad1: f32,
    pub _pad2: f32,
}

impl Default for FilterUniforms {
    fn default() -> Self {
        let (p1, p2, pal) = FilterKind::ThermalIr.default_params();
        Self {
            resolution: [FRAME_W as f32, FRAME_H as f32],
            time: 0.0,
            filter_id: FilterKind::ThermalIr as u32,
            portal_center: [0.5, 0.5],
            portal_radius: 0.38,
            region_mode: 0,
            fx_enabled: 1,
            mirror: 1,
            bg_mode: BgMode::Normal as u32,
            has_clean_plate: 0,
            palette_id: pal,
            bg_style: BgStyle::Blur as u32,
            param1: p1,
            param2: p2,
            bg_threshold: 0.22,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        }
    }
}

pub const FILTER_WGSL: &str = include_str!("filters.wgsl");

const SLOT_IDLE: u8 = 0;
const SLOT_MAPPING: u8 = 1;
const SLOT_READY: u8 = 2;
const SLOT_FAILED: u8 = 3;

struct ReadbackSlot {
    buffer: wgpu::Buffer,
    state: Arc<AtomicU8>,
}

/// Zero-copy GPU pipeline sharing `eframe`'s own `wgpu::Device` & `wgpu::Queue`.
/// Preview renders directly from `dst_view` (ZERO GPU->CPU->GPU `ColorImage` round-trip).
/// Virtual camera readback uses a 2-slot non-blocking `Maintain::Poll` staging ring (ZERO UI stalls).
pub struct GpuFilterPipeline {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    src_tex: wgpu::Texture,
    src_w: u32,
    src_h: u32,
    bg_tex: wgpu::Texture,
    bg_w: u32,
    bg_h: u32,
    dst_tex: wgpu::Texture,
    dst_view: wgpu::TextureView,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    slots: Vec<ReadbackSlot>,
    write_slot: usize,
    padded_bytes_per_row: u32,
}

impl GpuFilterPipeline {
    pub fn from_shared(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kroma_filters"),
            source: wgpu::ShaderSource::Wgsl(FILTER_WGSL.into()),
        });

        let src_tex = create_input_tex(&device, "kroma_src_tex", FRAME_W, FRAME_H);
        let bg_tex = create_input_tex(&device, "kroma_bg_tex", FRAME_W, FRAME_H);

        let dst_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("kroma_dst_tex"),
            size: wgpu::Extent3d { width: FRAME_W, height: FRAME_H, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let dst_view = dst_tex.create_view(&Default::default());

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kroma_uniforms"),
            size: std::mem::size_of::<FilterUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("kroma_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let bind_group = build_bind_group(&device, &bgl, &src_tex, &bg_tex, &sampler, &uniform_buf);

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("kroma_pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("kroma_rp"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_main",
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let unpadded = FRAME_W * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded.div_ceil(align) * align;
        let buf_size = (padded_bytes_per_row as u64) * (FRAME_H as u64);

        let slots = (0..2)
            .map(|i| ReadbackSlot {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("kroma_readback_{i}")),
                    size: buf_size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                state: Arc::new(AtomicU8::new(SLOT_IDLE)),
            })
            .collect();

        Self {
            device,
            queue,
            bgl,
            pipeline,
            sampler,
            src_tex,
            src_w: FRAME_W,
            src_h: FRAME_H,
            bg_tex,
            bg_w: FRAME_W,
            bg_h: FRAME_H,
            dst_tex,
            dst_view,
            uniform_buf,
            bind_group,
            slots,
            write_slot: 0,
            padded_bytes_per_row,
        }
    }

    pub fn output_view(&self) -> &wgpu::TextureView {
        &self.dst_view
    }

    pub fn upload_clean_plate(&mut self, plate_rgba: &[u8], w: u32, h: u32) {
        if plate_rgba.len() != (w * h * 4) as usize || w == 0 || h == 0 {
            return;
        }
        if w != self.bg_w || h != self.bg_h {
            self.bg_tex = create_input_tex(&self.device, "kroma_bg_tex", w, h);
            self.bg_w = w;
            self.bg_h = h;
            self.bind_group = build_bind_group(
                &self.device,
                &self.bgl,
                &self.src_tex,
                &self.bg_tex,
                &self.sampler,
                &self.uniform_buf,
            );
        }
        self.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &self.bg_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            plate_rgba,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
    }

    /// Render the live camera frame directly into the zero-copy `dst_tex` displayed by `egui`.
    /// If `need_readback` is true, encodes a non-blocking async copy into a free staging slot
    /// and drains any completed slot into `out_vcam` via `Maintain::Poll` (never stalls UI).
    pub fn render_and_poll(
        &mut self,
        new_src: Option<(&[u8], u32, u32)>,
        uniforms: &FilterUniforms,
        need_readback: bool,
        mut out_vcam: Option<&mut [u8]>,
    ) -> bool {
        if let Some((rgba, w, h)) = new_src {
            if w > 0 && h > 0 && rgba.len() == (w * h * 4) as usize {
                if w != self.src_w || h != self.src_h {
                    self.src_tex = create_input_tex(&self.device, "kroma_src_tex", w, h);
                    self.src_w = w;
                    self.src_h = h;
                    self.bind_group = build_bind_group(
                        &self.device,
                        &self.bgl,
                        &self.src_tex,
                        &self.bg_tex,
                        &self.sampler,
                        &self.uniform_buf,
                    );
                }
                self.queue.write_texture(
                    wgpu::ImageCopyTexture {
                        texture: &self.src_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    rgba,
                    wgpu::ImageDataLayout {
                        offset: 0,
                        bytes_per_row: Some(w * 4),
                        rows_per_image: Some(h),
                    },
                    wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                );
            }
        }

        self.queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(uniforms));

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("kroma_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.dst_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        let mut mapped_slot: Option<usize> = None;
        if need_readback {
            let idx = self.write_slot;
            if self.slots[idx].state.load(Ordering::Acquire) == SLOT_IDLE {
                enc.copy_texture_to_buffer(
                    wgpu::ImageCopyTexture {
                        texture: &self.dst_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::ImageCopyBuffer {
                        buffer: &self.slots[idx].buffer,
                        layout: wgpu::ImageDataLayout {
                            offset: 0,
                            bytes_per_row: Some(self.padded_bytes_per_row),
                            rows_per_image: Some(FRAME_H),
                        },
                    },
                    wgpu::Extent3d { width: FRAME_W, height: FRAME_H, depth_or_array_layers: 1 },
                );
                self.write_slot = (idx + 1) % self.slots.len();
                mapped_slot = Some(idx);
            }
        }

        self.queue.submit(Some(enc.finish()));

        if let Some(idx) = mapped_slot {
            let slot = &self.slots[idx];
            slot.state.store(SLOT_MAPPING, Ordering::Release);
            let st = Arc::clone(&slot.state);
            slot.buffer.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                st.store(if res.is_ok() { SLOT_READY } else { SLOT_FAILED }, Ordering::Release);
            });
        }

        // Non-blocking poll: drives ready map_async callbacks and returns immediately
        self.device.poll(wgpu::Maintain::Poll);

        let mut drained = false;
        let row_bytes = (FRAME_W * 4) as usize;
        let stride = self.padded_bytes_per_row as usize;

        for slot in &self.slots {
            match slot.state.load(Ordering::Acquire) {
                SLOT_READY => {
                    if let Some(dst) = out_vcam.as_deref_mut() {
                        if dst.len() == FRAME_BYTES {
                            let mapped = slot.buffer.slice(..).get_mapped_range();
                            if stride == row_bytes {
                                dst.copy_from_slice(&mapped[..FRAME_BYTES]);
                            } else {
                                for y in 0..(FRAME_H as usize) {
                                    let s = &mapped[y * stride..y * stride + row_bytes];
                                    dst[y * row_bytes..(y + 1) * row_bytes].copy_from_slice(s);
                                }
                            }
                            drained = true;
                        }
                    }
                    slot.buffer.unmap();
                    slot.state.store(SLOT_IDLE, Ordering::Release);
                }
                SLOT_FAILED => {
                    slot.state.store(SLOT_IDLE, Ordering::Release);
                }
                _ => {}
            }
        }
        drained
    }
}

fn create_input_tex(device: &wgpu::Device, label: &str, w: u32, h: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn build_bind_group(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    src_tex: &wgpu::Texture,
    bg_tex: &wgpu::Texture,
    sampler: &wgpu::Sampler,
    uniform_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let src_view = src_tex.create_view(&Default::default());
    let bg_view = bg_tex.create_view(&Default::default());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("kroma_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&src_view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&bg_view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(sampler) },
            wgpu::BindGroupEntry { binding: 3, resource: uniform_buf.as_entire_binding() },
        ],
    })
}
