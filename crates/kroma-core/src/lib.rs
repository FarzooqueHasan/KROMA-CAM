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
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ThermalPalette {
    Ironbow = 0,
    WhiteHot = 1,
    Arctic = 2,
    Lava = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum BgMode {
    Normal = 0,
    HideBg = 1,
    Cloak = 2,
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
    pub thermal_palette: u32,
    pub thermal_gain: f32,
    pub thermal_skin: f32,
    pub bg_threshold: f32,
}

impl Default for FilterUniforms {
    fn default() -> Self {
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
            thermal_palette: ThermalPalette::Ironbow as u32,
            thermal_gain: 1.35,
            thermal_skin: 0.80,
            bg_threshold: 0.22,
        }
    }
}

pub const FILTER_WGSL: &str = include_str!("filters.wgsl");

pub struct GpuFilterPipeline {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    src_tex: wgpu::Texture,
    bg_tex: wgpu::Texture,
    dst_tex: wgpu::Texture,
    dst_view: wgpu::TextureView,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    readback_buf: wgpu::Buffer,
    padded_bytes_per_row: u32,
}

impl GpuFilterPipeline {
    pub fn new() -> Result<Self, String> {
        pollster::block_on(Self::new_async())
    }

    async fn new_async() -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| "No GPU adapter found".to_string())?;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default(), None)
            .await
            .map_err(|e| format!("GPU device init failed: {e}"))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kroma_filters"),
            source: wgpu::ShaderSource::Wgsl(FILTER_WGSL.into()),
        });

        let tex_desc = wgpu::TextureDescriptor {
            label: Some("kroma_src_tex"),
            size: wgpu::Extent3d { width: FRAME_W, height: FRAME_H, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        };
        let src_tex = device.create_texture(&tex_desc);
        let src_view = src_tex.create_view(&Default::default());

        let bg_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("kroma_bg_tex"),
            ..tex_desc
        });
        let bg_view = bg_tex.create_view(&Default::default());

        let dst_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("kroma_dst_tex"),
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            ..tex_desc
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

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("kroma_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&src_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&bg_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: uniform_buf.as_entire_binding() },
            ],
        });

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
        let padded_bytes_per_row = ((unpadded + align - 1) / align) * align;
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kroma_readback"),
            size: (padded_bytes_per_row * FRAME_H) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        Ok(Self {
            device,
            queue,
            pipeline,
            src_tex,
            bg_tex,
            dst_tex,
            dst_view,
            uniform_buf,
            bind_group,
            readback_buf,
            padded_bytes_per_row,
        })
    }

    pub fn upload_clean_plate(&self, plate_rgba: &[u8]) {
        if plate_rgba.len() != FRAME_BYTES { return; }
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
                bytes_per_row: Some(FRAME_W * 4),
                rows_per_image: Some(FRAME_H),
            },
            wgpu::Extent3d { width: FRAME_W, height: FRAME_H, depth_or_array_layers: 1 },
        );
    }

    pub fn process_rgba(&self, input_rgba: &[u8], uniforms: &FilterUniforms, out_rgba: &mut [u8]) {
        debug_assert_eq!(input_rgba.len(), FRAME_BYTES);
        debug_assert_eq!(out_rgba.len(), FRAME_BYTES);

        self.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &self.src_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            input_rgba,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(FRAME_W * 4),
                rows_per_image: Some(FRAME_H),
            },
            wgpu::Extent3d { width: FRAME_W, height: FRAME_H, depth_or_array_layers: 1 },
        );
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

        enc.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: &self.dst_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &self.readback_buf,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_bytes_per_row),
                    rows_per_image: Some(FRAME_H),
                },
            },
            wgpu::Extent3d { width: FRAME_W, height: FRAME_H, depth_or_array_layers: 1 },
        );

        self.queue.submit(Some(enc.finish()));
        let slice = self.readback_buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::Maintain::Wait);

        let mapped = slice.get_mapped_range();
        let row_bytes = (FRAME_W * 4) as usize;
        let stride = self.padded_bytes_per_row as usize;
        for y in 0..(FRAME_H as usize) {
            let src_row = &mapped[y * stride..y * stride + row_bytes];
            let dst_row = &mut out_rgba[y * row_bytes..(y + 1) * row_bytes];
            dst_row.copy_from_slice(src_row);
        }
        drop(mapped);
        self.readback_buf.unmap();
    }
}
