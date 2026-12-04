//! The 3D scene's bloom: Bevy 0.15.3's bloom (bevy_core_pipeline, MIT OR
//! Apache-2.0), with the same shader, pipelines, uniforms, passes and blend
//! factors, so the same picture, but without its per-frame GPU objects.
//!
//! Bevy's bloom makes a new texture view for each of its mip levels and a
//! new bind group for each pass every frame (about 16 passes at 720p). On
//! the phone each new view means a new Vulkan image view and framebuffer
//! for its pass, and wgpu tracks and frees them all at submit. On the
//! S10e, Bevy's bloom node cost 4.4-5.5 ms of the render thread per frame
//! and the submit after it 4.5-5.4 ms (desktop: 0.3 ms). Here the views
//! and bind groups are made once per bloom texture (and again only if the
//! texture, the uniform buffer or the scene's texture changes).
//!
//! A camera asks for it with `DadBloom` (Bevy's `Bloom` settings inside),
//! not `Bloom`, so Bevy's own bloom systems find nothing to do.

use std::collections::HashMap;
use std::sync::Mutex;

use bevy::asset::load_internal_asset;
use bevy::core_pipeline::bloom::{Bloom, BloomCompositeMode};
use bevy::core_pipeline::core_3d::graph::{Core3d, Node3d};
use bevy::core_pipeline::fullscreen_vertex_shader::fullscreen_shader_vertex_state;
use bevy::ecs::query::QueryItem;
use bevy::math::{AspectRatio, URect, UVec4, ops};
use bevy::prelude::*;
use bevy::render::camera::ExtractedCamera;
use bevy::render::diagnostic::RecordDiagnostics;
use bevy::render::extract_component::{
    ComponentUniforms, DynamicUniformIndex, ExtractComponent, ExtractComponentPlugin,
    UniformComponentPlugin,
};
use bevy::render::render_graph::{
    NodeRunError, RenderGraphApp, RenderGraphContext, RenderLabel, ViewNode, ViewNodeRunner,
};
use bevy::render::render_resource::binding_types::{sampler, texture_2d, uniform_buffer};
use bevy::render::render_resource::*;
use bevy::render::renderer::{RenderContext, RenderDevice};
use bevy::render::texture::{CachedTexture, TextureCache};
use bevy::render::view::ViewTarget;
use bevy::render::{Render, RenderApp, RenderSet};

const BLOOM_SHADER: Handle<Shader> =
    Handle::weak_from_u128(0x2c71_9e04_b5d3_4a86_8f12_6e0b_d47a_c391);
const BLOOM_TEXTURE_FORMAT: TextureFormat = TextureFormat::Rg11b10Ufloat;

/// Bloom on a 3D camera (Bevy's settings).
#[derive(Component, Clone)]
pub struct DadBloom(pub Bloom);

#[derive(Component, ShaderType, Clone)]
pub struct DadBloomUniforms {
    threshold_precomputations: Vec4,
    viewport: Vec4,
    aspect: f32,
    uv_offset: f32,
}

impl ExtractComponent for DadBloom {
    type QueryData = (&'static Self, &'static Camera);
    type QueryFilter = ();
    type Out = (Self, DadBloomUniforms);

    fn extract_component((bloom, camera): QueryItem<'_, Self::QueryData>) -> Option<Self::Out> {
        match (
            camera.physical_viewport_rect(),
            camera.physical_viewport_size(),
            camera.physical_target_size(),
            camera.is_active,
            camera.hdr,
        ) {
            (Some(URect { min: origin, .. }), Some(size), Some(target_size), true, true)
                if size.x != 0 && size.y != 0 =>
            {
                let threshold = bloom.0.prefilter.threshold;
                let knee = threshold * bloom.0.prefilter.threshold_softness.clamp(0.0, 1.0);
                let uniform = DadBloomUniforms {
                    threshold_precomputations: Vec4::new(
                        threshold,
                        threshold - knee,
                        2.0 * knee,
                        0.25 / (knee + 0.00001),
                    ),
                    viewport: UVec4::new(origin.x, origin.y, size.x, size.y).as_vec4()
                        / UVec4::new(target_size.x, target_size.y, target_size.x, target_size.y)
                            .as_vec4(),
                    aspect: AspectRatio::try_from_pixels(size.x, size.y).map_or(1.0, |a| a.ratio()),
                    uv_offset: bloom.0.uv_offset,
                };
                Some((bloom.clone(), uniform))
            }
            _ => None,
        }
    }
}

#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
struct DadBloomPass;

pub struct DadBloomPlugin;

impl Plugin for DadBloomPlugin {
    fn build(&self, app: &mut App) {
        load_internal_asset!(app, BLOOM_SHADER, "bloom.wgsl", Shader::from_wgsl);
        app.add_plugins((
            ExtractComponentPlugin::<DadBloom>::default(),
            UniformComponentPlugin::<DadBloomUniforms>::default(),
        ));
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_resource::<SpecializedRenderPipelines<DownsamplingPipeline>>()
            .init_resource::<SpecializedRenderPipelines<UpsamplingPipeline>>()
            .add_systems(
                Render,
                (
                    prepare_pipelines.in_set(RenderSet::Prepare),
                    prepare_textures.in_set(RenderSet::PrepareResources),
                ),
            )
            .add_render_graph_node::<ViewNodeRunner<DadBloomNode>>(Core3d, DadBloomPass)
            .add_render_graph_edges(
                Core3d,
                (Node3d::EndMainPass, DadBloomPass, Node3d::Tonemapping),
            );
    }

    fn finish(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_resource::<DownsamplingPipeline>()
            .init_resource::<UpsamplingPipeline>();
    }
}

// ---- pipelines (as Bevy's) ----------------------------------------------

#[derive(Component)]
struct PipelineIds {
    down_first: CachedRenderPipelineId,
    down: CachedRenderPipelineId,
    up: CachedRenderPipelineId,
    up_final: CachedRenderPipelineId,
    up_final4: CachedRenderPipelineId,
}

#[derive(Resource)]
struct DownsamplingPipeline {
    layout: BindGroupLayout,
    sampler: Sampler,
}

#[derive(PartialEq, Eq, Hash, Clone)]
struct DownKey {
    prefilter: bool,
    first: bool,
}

impl FromWorld for DownsamplingPipeline {
    fn from_world(world: &mut World) -> Self {
        let device = world.resource::<RenderDevice>();
        let layout = device.create_bind_group_layout(
            "bloom_downsampling_bind_group_layout_with_settings",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::FRAGMENT,
                (
                    texture_2d(TextureSampleType::Float { filterable: true }),
                    sampler(SamplerBindingType::Filtering),
                    uniform_buffer::<DadBloomUniforms>(true),
                ),
            ),
        );
        let sampler = device.create_sampler(&SamplerDescriptor {
            min_filter: FilterMode::Linear,
            mag_filter: FilterMode::Linear,
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            ..Default::default()
        });
        DownsamplingPipeline { layout, sampler }
    }
}

impl SpecializedRenderPipeline for DownsamplingPipeline {
    type Key = DownKey;

    fn specialize(&self, key: DownKey) -> RenderPipelineDescriptor {
        let mut shader_defs = vec![];
        if key.first {
            shader_defs.push("FIRST_DOWNSAMPLE".into());
        }
        if key.prefilter {
            shader_defs.push("USE_THRESHOLD".into());
        }
        RenderPipelineDescriptor {
            label: Some(
                if key.first {
                    "bloom_downsampling_pipeline_first"
                } else {
                    "bloom_downsampling_pipeline"
                }
                .into(),
            ),
            layout: vec![self.layout.clone()],
            vertex: fullscreen_shader_vertex_state(),
            fragment: Some(FragmentState {
                shader: BLOOM_SHADER,
                shader_defs,
                entry_point: if key.first {
                    "downsample_first"
                } else {
                    "downsample"
                }
                .into(),
                targets: vec![Some(ColorTargetState {
                    format: BLOOM_TEXTURE_FORMAT,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            push_constant_ranges: Vec::new(),
            zero_initialize_workgroup_memory: false,
        }
    }
}

#[derive(Resource)]
struct UpsamplingPipeline {
    layout: BindGroupLayout,
}

#[derive(PartialEq, Eq, Hash, Clone)]
struct UpKey {
    composite_mode: BloomCompositeMode,
    last: bool,
    /// The four-tap tent (bloom.wgsl `upsample_4tap`; lean form 2).
    four: bool,
}

impl FromWorld for UpsamplingPipeline {
    fn from_world(world: &mut World) -> Self {
        let layout = world.resource::<RenderDevice>().create_bind_group_layout(
            "bloom_upsampling_bind_group_layout",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::FRAGMENT,
                (
                    texture_2d(TextureSampleType::Float { filterable: true }),
                    sampler(SamplerBindingType::Filtering),
                    uniform_buffer::<DadBloomUniforms>(true),
                ),
            ),
        );
        UpsamplingPipeline { layout }
    }
}

impl SpecializedRenderPipeline for UpsamplingPipeline {
    type Key = UpKey;

    fn specialize(&self, key: UpKey) -> RenderPipelineDescriptor {
        let color = match key.composite_mode {
            BloomCompositeMode::EnergyConserving => BlendComponent {
                src_factor: BlendFactor::Constant,
                dst_factor: BlendFactor::OneMinusConstant,
                operation: BlendOperation::Add,
            },
            BloomCompositeMode::Additive => BlendComponent {
                src_factor: BlendFactor::Constant,
                dst_factor: BlendFactor::One,
                operation: BlendOperation::Add,
            },
        };
        RenderPipelineDescriptor {
            label: Some("bloom_upsampling_pipeline".into()),
            layout: vec![self.layout.clone()],
            vertex: fullscreen_shader_vertex_state(),
            fragment: Some(FragmentState {
                shader: BLOOM_SHADER,
                shader_defs: vec![],
                entry_point: if key.four {
                    "upsample_4tap"
                } else {
                    "upsample"
                }
                .into(),
                targets: vec![Some(ColorTargetState {
                    format: if key.last {
                        ViewTarget::TEXTURE_FORMAT_HDR
                    } else {
                        BLOOM_TEXTURE_FORMAT
                    },
                    blend: Some(BlendState {
                        color,
                        alpha: BlendComponent {
                            src_factor: BlendFactor::Zero,
                            dst_factor: BlendFactor::One,
                            operation: BlendOperation::Add,
                        },
                    }),
                    write_mask: ColorWrites::ALL,
                })],
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            push_constant_ranges: Vec::new(),
            zero_initialize_workgroup_memory: false,
        }
    }
}

fn prepare_pipelines(
    mut commands: Commands,
    cache: Res<PipelineCache>,
    (mut downs, mut ups): (
        ResMut<SpecializedRenderPipelines<DownsamplingPipeline>>,
        ResMut<SpecializedRenderPipelines<UpsamplingPipeline>>,
    ),
    (down, up): (Res<DownsamplingPipeline>, Res<UpsamplingPipeline>),
    views: Query<(Entity, &DadBloom)>,
) {
    for (entity, bloom) in &views {
        let prefilter = bloom.0.prefilter.threshold > 0.0;
        let mode = bloom.0.composite_mode;
        commands.entity(entity).insert(PipelineIds {
            down_first: downs.specialize(
                &cache,
                &down,
                DownKey {
                    prefilter,
                    first: true,
                },
            ),
            down: downs.specialize(
                &cache,
                &down,
                DownKey {
                    prefilter,
                    first: false,
                },
            ),
            up: ups.specialize(
                &cache,
                &up,
                UpKey {
                    composite_mode: mode,
                    last: false,
                    four: false,
                },
            ),
            up_final: ups.specialize(
                &cache,
                &up,
                UpKey {
                    composite_mode: mode,
                    last: true,
                    four: false,
                },
            ),
            up_final4: ups.specialize(
                &cache,
                &up,
                UpKey {
                    composite_mode: mode,
                    last: true,
                    four: true,
                },
            ),
        });
    }
}

// ---- the texture (as Bevy's; the texture cache hands back the same one) --

#[derive(Component)]
struct BloomTexture {
    texture: CachedTexture,
    mip_count: u32,
    /// Bevy's levels left out at the top (the lean chain: 0 or 1).
    skip: u32,
}

/// The lean chain's last composite (desktop `DAD_BLOOM_LEAN_FORM`, for
/// comparison shots): 0, the left-out finest level taken as the scene
/// itself; 1, left out (its share goes to the next level); 2, as 0 with
/// the composite's tent in four taps instead of nine.
static LEAN_FORM: std::sync::OnceLock<u32> = std::sync::OnceLock::new();

fn lean_form() -> u32 {
    // Form 2 by default: as close as form 0 (Lost Temple, Low: 47.7 vs
    // 48.0 dB against Bevy's chain) and cheaper.
    *LEAN_FORM.get_or_init(|| {
        std::env::var("DAD_BLOOM_LEAN_FORM")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(2)
    })
}

/// The lean chain (render_exp BLOOM_LEAN): Bevy keeps the bloom's first
/// level at `max_mip_dimension` (512) lines whatever the scene's size, so
/// at the phones' 540-670-line scenes it is a 0.8-0.95x copy of the scene,
/// filtered with 13 taps down and 9 up: the chain's two costliest passes
/// (texture-bound on a 427 MHz Adreno 640). Call of Duty's design (Jimenez
/// 2014, which Bevy's bloom follows) starts at half resolution. Here a
/// first level taller than half the scene is left out: the levels below it
/// keep their sizes and blend weights, and that level's share is taken
/// from the scene itself. Energy-conserving composite only.
fn lean_skip(bloom: &Bloom, height: u32) -> u32 {
    let on = crate::render_exp::RENDER_EXP.load(std::sync::atomic::Ordering::Relaxed)
        & crate::render_exp::BLOOM_LEAN
        != 0;
    u32::from(
        on && bloom.composite_mode == BloomCompositeMode::EnergyConserving
            && bloom.max_mip_dimension * 2 > height
            && bloom.max_mip_dimension >= 16,
    )
}

fn prepare_textures(
    mut commands: Commands,
    mut cache: ResMut<TextureCache>,
    device: Res<RenderDevice>,
    views: Query<(Entity, &ExtractedCamera, &DadBloom)>,
) {
    for (entity, camera, bloom) in &views {
        let Some(UVec2 {
            x: width,
            y: height,
        }) = camera.physical_viewport_size
        else {
            continue;
        };
        let skip = lean_skip(&bloom.0, height);
        let mip_count = bloom.0.max_mip_dimension.ilog2().max(2) - 1 - skip;
        let ratio = if height != 0 {
            (bloom.0.max_mip_dimension >> skip) as f32 / height as f32
        } else {
            0.0
        };
        let texture = cache.get(
            &device,
            TextureDescriptor {
                label: Some("bloom_texture"),
                size: Extent3d {
                    width: ((width as f32 * ratio).round() as u32).max(1),
                    height: ((height as f32 * ratio).round() as u32).max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: mip_count,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: BLOOM_TEXTURE_FORMAT,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        );
        commands.entity(entity).insert(BloomTexture {
            texture,
            mip_count,
            skip,
        });
    }
}

// ---- the node ----------------------------------------------------------------

/// A bloom texture's mip views and bind groups, kept between frames.
struct Chain {
    /// What they were made for: the bloom texture and the uniform buffer.
    key: (TextureId, BufferId),
    views: Vec<TextureView>,
    down: Vec<BindGroup>,
    up: Vec<BindGroup>,
    /// The first downsample's (it reads the scene): for that texture view.
    first: Option<(TextureViewId, BindGroup)>,
    used: u64,
}

#[derive(Default)]
struct DadBloomNode {
    chains: Mutex<(u64, HashMap<Entity, Chain>)>,
}

fn attachment(view: &TextureView, load: bool) -> RenderPassColorAttachment<'_> {
    RenderPassColorAttachment {
        view,
        resolve_target: None,
        ops: if load {
            Operations {
                load: LoadOp::Load,
                store: StoreOp::Store,
            }
        } else {
            Operations::default()
        },
    }
}

fn blend_factor(bloom: &Bloom, mip: f32, max_mip: f32) -> f32 {
    let mut lf_boost =
        (1.0 - ops::powf(
            1.0 - (mip / max_mip),
            1.0 / (1.0 - bloom.low_frequency_boost_curvature),
        )) * bloom.low_frequency_boost;
    let high_pass_lq = 1.0
        - (((mip / max_mip) - bloom.high_pass_frequency) / bloom.high_pass_frequency)
            .clamp(0.0, 1.0);
    lf_boost *= match bloom.composite_mode {
        BloomCompositeMode::EnergyConserving => 1.0 - bloom.intensity,
        BloomCompositeMode::Additive => 1.0,
    };
    (bloom.intensity + lf_boost) * high_pass_lq
}

impl ViewNode for DadBloomNode {
    type ViewQuery = (
        Entity,
        &'static ExtractedCamera,
        &'static ViewTarget,
        &'static BloomTexture,
        &'static DynamicUniformIndex<DadBloomUniforms>,
        &'static DadBloom,
        &'static PipelineIds,
    );

    fn run(
        &self,
        _graph: &mut RenderGraphContext,
        render_context: &mut RenderContext,
        (entity, camera, view_target, bloom_texture, uniform_index, bloom, ids): QueryItem<
            Self::ViewQuery,
        >,
        world: &World,
    ) -> Result<(), NodeRunError> {
        let bloom = &bloom.0;
        if bloom.intensity == 0.0 {
            return Ok(());
        }
        let down_res = world.resource::<DownsamplingPipeline>();
        let up_res = world.resource::<UpsamplingPipeline>();
        let pipeline_cache = world.resource::<PipelineCache>();
        let uniforms = world.resource::<ComponentUniforms<DadBloomUniforms>>();
        let (Some(binding), Some(buffer), Some(down_first), Some(down), Some(up), Some(up_final)) = (
            uniforms.binding(),
            uniforms.uniforms().buffer(),
            pipeline_cache.get_render_pipeline(ids.down_first),
            pipeline_cache.get_render_pipeline(ids.down),
            pipeline_cache.get_render_pipeline(ids.up),
            pipeline_cache.get_render_pipeline(ids.up_final),
        ) else {
            return Ok(());
        };
        // Lean form 2: the last composite with four taps (bloom.wgsl).
        let up_final = match (bloom_texture.skip, lean_form()) {
            (1, 2) => pipeline_cache
                .get_render_pipeline(ids.up_final4)
                .unwrap_or(up_final),
            _ => up_final,
        };
        let mips = bloom_texture.mip_count;
        let device = render_context.render_device().clone();
        let Ok(mut guard) = self.chains.lock() else {
            return Ok(());
        };
        let (frame, chains) = &mut *guard;
        *frame += 1;
        let key = (bloom_texture.texture.texture.id(), buffer.id());
        let chain = chains.entry(entity).or_insert_with(|| Chain {
            key,
            views: Vec::new(),
            down: Vec::new(),
            up: Vec::new(),
            first: None,
            used: 0,
        });
        if chain.key != key || chain.views.len() != mips as usize {
            let views: Vec<TextureView> = (0..mips)
                .map(|mip| {
                    bloom_texture
                        .texture
                        .texture
                        .create_view(&TextureViewDescriptor {
                            base_mip_level: mip,
                            mip_level_count: Some(1),
                            ..Default::default()
                        })
                })
                .collect();
            let down = (1..mips)
                .map(|mip| {
                    device.create_bind_group(
                        "bloom_downsampling_bind_group",
                        &down_res.layout,
                        &BindGroupEntries::sequential((
                            &views[mip as usize - 1],
                            &down_res.sampler,
                            binding.clone(),
                        )),
                    )
                })
                .collect();
            let up = (0..mips)
                .rev()
                .map(|mip| {
                    device.create_bind_group(
                        "bloom_upsampling_bind_group",
                        &up_res.layout,
                        &BindGroupEntries::sequential((
                            &views[mip as usize],
                            &down_res.sampler,
                            binding.clone(),
                        )),
                    )
                })
                .collect();
            *chain = Chain {
                key,
                views,
                down,
                up,
                first: None,
                used: 0,
            };
        }
        chain.used = *frame;
        let main_view = view_target.main_texture_view();
        if chain
            .first
            .as_ref()
            .is_none_or(|(id, _)| *id != main_view.id())
        {
            let bg = device.create_bind_group(
                "bloom_downsampling_first_bind_group",
                &down_res.layout,
                &BindGroupEntries::sequential((main_view, &down_res.sampler, binding.clone())),
            );
            chain.first = Some((main_view.id(), bg));
        }
        let offset = [uniform_index.index()];
        // Blend weights by Bevy's level numbers (the lean chain starts
        // `skip` levels down).
        let skip = bloom_texture.skip;
        let max_mip = (mips + skip - 1) as f32;
        render_context.command_encoder().push_debug_group("bloom");
        let diagnostics = render_context.diagnostic_recorder();
        // GPU time per stage (gpu_timing.rs): the first downsample (reads
        // the scene), the rest of the way down, the way up, the composite.
        let span = diagnostics.time_span(render_context.command_encoder(), "dad_bloom_first");
        // First downsample: from the scene.
        if let Some((_, first)) = &chain.first {
            let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
                label: Some("bloom_downsampling_first_pass"),
                color_attachments: &[Some(attachment(&chain.views[0], false))],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_render_pipeline(down_first);
            pass.set_bind_group(0, first, &offset);
            pass.draw(0..3, 0..1);
        }
        span.end(render_context.command_encoder());
        let span = diagnostics.time_span(render_context.command_encoder(), "dad_bloom_down");
        for mip in 1..mips {
            let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
                label: Some("bloom_downsampling_pass"),
                color_attachments: &[Some(attachment(&chain.views[mip as usize], false))],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_render_pipeline(down);
            pass.set_bind_group(0, &chain.down[mip as usize - 1], &offset);
            pass.draw(0..3, 0..1);
        }
        span.end(render_context.command_encoder());
        let span = diagnostics.time_span(render_context.command_encoder(), "dad_bloom_up");
        for mip in (1..mips).rev() {
            let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
                label: Some("bloom_upsampling_pass"),
                color_attachments: &[Some(attachment(&chain.views[mip as usize - 1], true))],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_render_pipeline(up);
            pass.set_bind_group(0, &chain.up[(mips - mip - 1) as usize], &offset);
            pass.set_blend_constant(LinearRgba::gray(blend_factor(
                bloom,
                (mip + skip) as f32,
                max_mip,
            )));
            pass.draw(0..3, 0..1);
        }
        span.end(render_context.command_encoder());
        let span = diagnostics.time_span(render_context.command_encoder(), "dad_bloom_final");
        // Final upsample: onto the scene. Bevy's: scene x (1 - c0) + c0 x
        // level 0, where level 0 = its own downsample x (1 - c1) + c1 x
        // level 1. The lean chain has no level 0: its downsample (a
        // softened copy of the scene) is taken as the scene, giving
        // scene x (1 - c0 c1) + c0 c1 x level 1 (form 0; form 2 the same
        // with the four-tap tent), or left out (form 1: weight c0).
        let c0 = blend_factor(bloom, 0.0, max_mip);
        let constant = match (skip, lean_form()) {
            (0, _) => c0,
            (_, 1) => c0,
            _ => c0 * blend_factor(bloom, 1.0, max_mip),
        };
        {
            let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
                label: Some("bloom_upsampling_final_pass"),
                color_attachments: &[Some(view_target.get_unsampled_color_attachment())],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_render_pipeline(up_final);
            pass.set_bind_group(0, &chain.up[(mips - 1) as usize], &offset);
            if let Some(viewport) = camera.viewport.as_ref() {
                pass.set_camera_viewport(viewport);
            }
            pass.set_blend_constant(LinearRgba::gray(constant));
            pass.draw(0..3, 0..1);
        }
        span.end(render_context.command_encoder());
        render_context.command_encoder().pop_debug_group();
        // Views gone for a while (a camera removed): their chains go too.
        let now = *frame;
        chains.retain(|_, c| now - c.used < 120);
        Ok(())
    }
}
