//! The 3D views' final blit (Bevy 0.15.3's upscaling node, MIT OR
//! Apache-2.0) with a bind group kept per view.
//!
//! Every camera ends its graph by copying its main texture to its output
//! (the 3D tier's targets, the views' textures). Bevy's node keeps one
//! bind group for the last texture it saw, and every camera's Core3d graph
//! runs the same node: with several 3D views (Skybound draws four) each
//! one evicted the previous one's, and every view made a new bind group
//! every frame. This node does the same pass with the same pipeline (Bevy's
//! blit pipeline, specialized with the same key), keeping each view's bind
//! group until its texture changes. The picture is identical.

use std::collections::HashMap;
use std::sync::Mutex;

use bevy::core_pipeline::blit::{BlitPipeline, BlitPipelineKey};
use bevy::core_pipeline::core_3d::graph::{Core3d, Node3d};
use bevy::ecs::query::QueryItem;
use bevy::prelude::*;
use bevy::render::camera::{CameraOutputMode, ClearColorConfig, ExtractedCamera};
use bevy::render::render_graph::{
    NodeRunError, RenderGraph, RenderGraphContext, RenderLabel, ViewNode, ViewNodeRunner,
};
use bevy::render::render_resource::{
    BindGroup, BindGroupEntries, BlendState, CachedRenderPipelineId, PipelineCache,
    RenderPassDescriptor, SpecializedRenderPipelines, TextureViewId,
};
use bevy::render::renderer::RenderContext;
use bevy::render::view::ViewTarget;
use bevy::render::{Render, RenderApp, RenderSet};
use bevy::utils::HashSet;

#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
struct Blit3d;

#[derive(Component)]
struct BlitPipelineId(CachedRenderPipelineId);

pub struct Blit3dPlugin;

impl Plugin for Blit3dPlugin {
    fn build(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app.add_systems(
            Render,
            prepare_pipelines
                .in_set(RenderSet::Prepare)
                .ambiguous_with_all(),
        );
    }

    // In finish: every plugin has added its nodes and edges by then.
    fn finish(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        let world = render_app.world_mut();
        let node = ViewNodeRunner::<Blit3dNode>::from_world(world);
        let mut graph = world.resource_mut::<RenderGraph>();
        let Some(core_3d) = graph.get_sub_graph_mut(Core3d) else {
            return;
        };
        let Ok(state) = core_3d.get_node_state(Node3d::Upscaling) else {
            warn!("3D render graph not as expected: keeping Bevy's upscaling node");
            return;
        };
        let before: Vec<_> = state
            .edges
            .input_edges()
            .iter()
            .map(|e| e.get_output_node())
            .collect();
        let after: Vec<_> = state
            .edges
            .output_edges()
            .iter()
            .map(|e| e.get_input_node())
            .collect();
        if core_3d.remove_node(Node3d::Upscaling).is_err() {
            return;
        }
        core_3d.add_node(Blit3d, node);
        for b in before {
            core_3d.add_node_edge(b, Blit3d);
        }
        for a in after {
            core_3d.add_node_edge(Blit3d, a);
        }
    }
}

/// As Bevy's prepare_view_upscaling_pipelines: the same key per view, so
/// the same pipeline from the same specialization cache.
fn prepare_pipelines(
    mut commands: Commands,
    mut pipeline_cache: ResMut<PipelineCache>,
    mut pipelines: ResMut<SpecializedRenderPipelines<BlitPipeline>>,
    blit_pipeline: Res<BlitPipeline>,
    view_targets: Query<(Entity, &ViewTarget, Option<&ExtractedCamera>)>,
) {
    let mut output_textures = HashSet::new();
    for (entity, view_target, camera) in view_targets.iter() {
        let out_texture_id = view_target.out_texture().id();
        let blend_state = if let Some(camera) = camera {
            match camera.output_mode {
                CameraOutputMode::Skip => None,
                CameraOutputMode::Write { blend_state, .. } => {
                    let already_seen = !output_textures.insert(out_texture_id);
                    match blend_state {
                        None if already_seen => Some(BlendState::ALPHA_BLENDING),
                        other => other,
                    }
                }
            }
        } else {
            output_textures.insert(out_texture_id);
            None
        };
        let key = BlitPipelineKey {
            texture_format: view_target.out_texture_format(),
            blend_state,
            samples: 1,
        };
        let pipeline = pipelines.specialize(&pipeline_cache, &blit_pipeline, key);
        pipeline_cache.block_on_render_pipeline(pipeline);
        commands.entity(entity).insert(BlitPipelineId(pipeline));
    }
}

#[derive(Default)]
struct Blit3dNode {
    /// Per view: the texture its bind group reads, the bind group, and the
    /// frame it was last used (views gone for a while are dropped).
    cached: Mutex<(u64, HashMap<Entity, (TextureViewId, BindGroup, u64)>)>,
}

impl ViewNode for Blit3dNode {
    type ViewQuery = (
        Entity,
        &'static ViewTarget,
        &'static BlitPipelineId,
        Option<&'static ExtractedCamera>,
    );

    fn run(
        &self,
        _graph: &mut RenderGraphContext,
        render_context: &mut RenderContext,
        (entity, target, pipeline_id, camera): QueryItem<Self::ViewQuery>,
        world: &World,
    ) -> Result<(), NodeRunError> {
        let pipeline_cache = world.resource::<PipelineCache>();
        let blit_pipeline = world.resource::<BlitPipeline>();
        let clear_color_global = world.resource::<ClearColor>();
        let clear_color = match camera.map(|c| &c.output_mode) {
            Some(CameraOutputMode::Write { clear_color, .. }) => *clear_color,
            Some(CameraOutputMode::Skip) => return Ok(()),
            None => ClearColorConfig::Default,
        };
        let clear_color = match clear_color {
            ClearColorConfig::Default => Some(clear_color_global.0),
            ClearColorConfig::Custom(color) => Some(color),
            ClearColorConfig::None => None,
        };
        let upscaled_texture = target.main_texture_view();
        let Some(pipeline) = pipeline_cache.get_render_pipeline(pipeline_id.0) else {
            return Ok(());
        };
        let Ok(mut guard) = self.cached.lock() else {
            return Ok(());
        };
        let (frame, cached) = &mut *guard;
        *frame += 1;
        let now = *frame;
        let entry = cached.entry(entity).or_insert_with(|| {
            (
                upscaled_texture.id(),
                render_context.render_device().create_bind_group(
                    None,
                    &blit_pipeline.texture_bind_group,
                    &BindGroupEntries::sequential((upscaled_texture, &blit_pipeline.sampler)),
                ),
                now,
            )
        });
        if entry.0 != upscaled_texture.id() {
            *entry = (
                upscaled_texture.id(),
                render_context.render_device().create_bind_group(
                    None,
                    &blit_pipeline.texture_bind_group,
                    &BindGroupEntries::sequential((upscaled_texture, &blit_pipeline.sampler)),
                ),
                now,
            );
        }
        entry.2 = now;
        let bind_group = entry.1.clone();
        // Several runs a frame (one per view): a few seconds' worth.
        cached.retain(|_, e| now - e.2 < 600);
        drop(guard);
        let pass_descriptor = RenderPassDescriptor {
            label: Some("upscaling_pass"),
            color_attachments: &[Some(
                target.out_texture_color_attachment(clear_color.map(Into::into)),
            )],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        };
        let mut render_pass = render_context
            .command_encoder()
            .begin_render_pass(&pass_descriptor);
        if let Some(viewport) = camera.and_then(|c| c.viewport.as_ref()) {
            let (size, position) = (viewport.physical_size, viewport.physical_position);
            render_pass.set_scissor_rect(position.x, position.y, size.x, size.y);
        }
        render_pass.set_pipeline(pipeline);
        render_pass.set_bind_group(0, &bind_group, &[]);
        render_pass.draw(0..3, 0..1);
        Ok(())
    }
}
