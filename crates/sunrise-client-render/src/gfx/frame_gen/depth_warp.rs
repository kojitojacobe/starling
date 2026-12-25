//! Starling: frame generation by depth, for phones: the made frame is this frame's world moved half
//! the camera's way back, each pixel by its depth, in one full-screen pass (`depth_warp.wgsl`).
//! FSR 3.1's optical flow and interpolation cost a phone more than the frame they save.
//!
//! Only the camera's movement is made smoother: mobs and other things that move on their own stay
//! where this frame has them, so they still move at the real frame rate, without ghosts.

use glam::Mat4;

/// Further than this between two frames, in blocks, the camera was moved, it didn't move: no frame
/// is made between the two.
pub(super) const JUMP: f64 = 8.0;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    reproject: [[f32; 4]; 4],
    jitter: [f32; 2],
    depth_size: [f32; 2],
}

pub(super) struct DepthWarp {
    pub size: [u32; 2],
    pub format: wgpu::TextureFormat,
    /// The world of this frame and of the last one, by turns, and what copies each
    /// (`Post::finish_with`).
    worlds: [(wgpu::TextureView, wgpu::BindGroup); 2],
    /// Which of `worlds` is this frame's.
    current: usize,
    /// The other one holds the frame before this one.
    has_last: bool,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    params: wgpu::Buffer,
}

impl DepthWarp {
    pub fn new(
        device: &wgpu::Device,
        size: [u32; 2],
        format: wgpu::TextureFormat,
        copies: impl Fn(&wgpu::TextureView) -> wgpu::BindGroup,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Frame generation by depth"),
            source: wgpu::ShaderSource::Wgsl(include_str!("depth_warp.wgsl").into()),
        });
        let texture = |binding, filterable| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Frame generation by depth"),
            entries: &[
                texture(0, true),
                texture(1, true),
                texture(2, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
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
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Frame generation by depth"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Frame generation by depth"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_warp"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_warp"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        let worlds = [(); 2].map(|()| {
            let view = device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("Frame generation world"),
                    size: wgpu::Extent3d {
                        width: size[0],
                        height: size[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default());
            let group = copies(&view);
            (view, group)
        });
        Self {
            size,
            format,
            worlds,
            current: 0,
            has_last: false,
            layout,
            pipeline,
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("Frame generation by depth"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Frame generation by depth"),
                size: size_of::<Params>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        }
    }

    /// Forgets the last frame.
    pub fn reset(&mut self) {
        self.has_last = false;
    }

    /// This frame's world, to be drawn on.
    pub fn world(&self) -> &wgpu::TextureView {
        &self.worlds[self.current].0
    }

    /// What copies this frame's world.
    pub fn copies_world(&self) -> &wgpu::BindGroup {
        &self.worlds[self.current].1
    }

    /// Draws the made frame's world onto `onto`, and turns to the next frame. Returns false, with
    /// nothing drawn, when there is no frame before this one (`reproject`: from this one's clip
    /// space to that one's).
    pub fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        onto: &wgpu::TextureView,
        camera: &super::Camera,
        timing: Option<&mut crate::gfx::pack_timing::PassTiming>,
    ) -> bool {
        let reproject = camera.reproject.filter(|_| self.has_last);
        self.has_last = true;
        let Some(reproject) = reproject else {
            return false;
        };
        self.warp(device, queue, encoder, onto, camera, reproject, timing);
        true
    }

    /// The next frame's world goes over the one before this one's.
    pub fn next(&mut self) {
        self.current ^= 1;
    }

    #[allow(clippy::too_many_arguments)]
    fn warp(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        onto: &wgpu::TextureView,
        camera: &super::Camera,
        reproject: Mat4,
        timing: Option<&mut crate::gfx::pack_timing::PassTiming>,
    ) {
        let params = Params {
            reproject: reproject.to_cols_array_2d(),
            jitter: camera.jitter,
            depth_size: camera.render_size.map(|n| n as f32),
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        let view = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Frame generation by depth"),
            layout: &self.layout,
            entries: &[
                view(0, &self.worlds[self.current].0),
                view(1, &self.worlds[self.current ^ 1].0),
                view(2, &camera.depth),
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.params.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Frame generation by depth"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: onto,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    // Every pixel is drawn; a clear spares a tiled GPU loading what was there.
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            timestamp_writes: timing.and_then(|t| t.writes("frame_generation")),
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
}
