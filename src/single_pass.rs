//! Draws the 2D scene in one GPU render pass instead of Bevy's two.
//!
//! Bevy 0.15 renders the opaque phase and the transparent phase in separate
//! render passes, each ending with "store": the 4x multisampled colour and
//! depth buffers (~32 MB each at 1920x1040) are written out to memory after
//! the first pass, read back for the second and written out again, although
//! nothing reads them afterwards; only their resolved (1x) image is used. On
//! the phone's tiled GPU that traffic was most of the cost of anti-aliasing
//! (switching MSAA off cut GPU work by ~30%).
//!
//! This node replaces both passes: opaque, alpha-mask and transparent draws
//! in one pass, in the same order as Bevy, with the multisampled buffers
//! discarded at the end (the GPU resolves them to the 1x image while they
//! are still on chip). The picture is identical.

use std::sync::atomic::Ordering;

use bevy::core_pipeline::core_2d::graph::{Core2d, Node2d};
use bevy::core_pipeline::core_2d::{AlphaMask2d, Opaque2d, Transparent2d};
use bevy::ecs::query::QueryItem;
use bevy::prelude::*;
use bevy::render::RenderApp;
use bevy::render::camera::ExtractedCamera;
use bevy::render::diagnostic::RecordDiagnostics;
use bevy::render::render_graph::{
    NodeRunError, RenderGraph, RenderGraphContext, RenderLabel, ViewNode, ViewNodeRunner,
};
use bevy::render::render_phase::{ViewBinnedRenderPhases, ViewSortedRenderPhases};
use bevy::render::render_resource::{RenderPassDescriptor, StoreOp};
use bevy::render::renderer::RenderContext;
use bevy::render::view::{ViewDepthTexture, ViewTarget};

use crate::render_exp::{RENDER_EXP, TWO_PASSES};

#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
struct MainPass2d;

pub struct SinglePassPlugin;

impl Plugin for SinglePassPlugin {
    fn build(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        let world = render_app.world_mut();
        let node = ViewNodeRunner::<MainPass2dNode>::from_world(world);
        let mut graph = world.resource_mut::<RenderGraph>();
        let Some(core_2d) = graph.get_sub_graph_mut(Core2d) else {
            return;
        };
        if core_2d.remove_node(Node2d::MainOpaquePass).is_err()
            || core_2d.remove_node(Node2d::MainTransparentPass).is_err()
        {
            warn!("2D render graph not as expected: keeping Bevy's passes");
            return;
        }
        core_2d.add_node(MainPass2d, node);
        core_2d.add_node_edges((Node2d::StartMainPass, MainPass2d, Node2d::EndMainPass));
    }
}

#[derive(Default)]
struct MainPass2dNode;

impl ViewNode for MainPass2dNode {
    type ViewQuery = (
        &'static ExtractedCamera,
        &'static ViewTarget,
        &'static ViewDepthTexture,
    );

    fn run<'w>(
        &self,
        graph: &mut RenderGraphContext,
        render_context: &mut RenderContext<'w>,
        (camera, target, depth): QueryItem<'w, Self::ViewQuery>,
        world: &'w World,
    ) -> Result<(), NodeRunError> {
        let (Some(opaque_phases), Some(alpha_mask_phases), Some(transparent_phases)) = (
            world.get_resource::<ViewBinnedRenderPhases<Opaque2d>>(),
            world.get_resource::<ViewBinnedRenderPhases<AlphaMask2d>>(),
            world.get_resource::<ViewSortedRenderPhases<Transparent2d>>(),
        ) else {
            return Ok(());
        };
        let view = graph.view_entity();
        let (Some(opaque), Some(alpha_mask), Some(transparent)) = (
            opaque_phases.get(&view),
            alpha_mask_phases.get(&view),
            transparent_phases.get(&view),
        ) else {
            return Ok(());
        };
        // Benchmark control: Bevy's own two passes, each storing everything.
        let two_passes = RENDER_EXP.load(Ordering::Relaxed) & TWO_PASSES != 0;
        let passes: &[&[Phase]] = if two_passes {
            &[&[Phase::Opaque, Phase::AlphaMask], &[Phase::Transparent]]
        } else {
            &[&[Phase::Opaque, Phase::AlphaMask, Phase::Transparent]]
        };
        for (i, phases) in passes.iter().enumerate() {
            let last = i == passes.len() - 1;
            let mut color = target.get_color_attachment();
            // Multisampled: only the resolved image is needed after the last
            // pass. (Without MSAA the attachment is the image itself: keep it.)
            let discard = last && !two_passes && color.resolve_target.is_some();
            if discard {
                color.ops.store = StoreOp::Discard;
            }
            let depth_attachment = depth.get_attachment(if discard {
                StoreOp::Discard
            } else {
                StoreOp::Store
            });
            let diagnostics = render_context.diagnostic_recorder();
            let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
                label: Some("main_pass_2d"),
                color_attachments: &[Some(color)],
                depth_stencil_attachment: Some(depth_attachment),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let span = diagnostics.pass_span(&mut pass, "main_pass_2d");
            if let Some(viewport) = camera.viewport.as_ref() {
                pass.set_camera_viewport(viewport);
            }
            for phase in *phases {
                let result = match phase {
                    Phase::Opaque if !opaque.is_empty() => opaque.render(&mut pass, world, view),
                    Phase::AlphaMask if !alpha_mask.is_empty() => {
                        alpha_mask.render(&mut pass, world, view)
                    }
                    Phase::Transparent if !transparent.items.is_empty() => {
                        transparent.render(&mut pass, world, view)
                    }
                    _ => Ok(()),
                };
                if let Err(err) = result {
                    error!("Error rendering the 2d {phase:?} phase: {err:?}");
                }
            }
            span.end(&mut pass);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
enum Phase {
    Opaque,
    AlphaMask,
    Transparent,
}
