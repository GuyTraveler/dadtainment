//! Draws each 3D view's main pass in one GPU render pass instead of Bevy's
//! three (the 3D counterpart of single_pass.rs).
//!
//! Bevy 0.15 draws a 3D view's opaque and alpha-mask phases in one render
//! pass, its transmissive phase in a second and its transparent phase in a
//! third, each storing the colour and depth buffers (multisampled and HDR
//! with MSAA) to memory for the next to load again. On a tiled GPU that is
//! a full write-out and read-back of those buffers per pass, and on the
//! CPU a render pass set up per phase per view (Skybound draws four 3D
//! views a frame).
//!
//! This node draws the same phases in the same order (opaque, alpha mask,
//! transmissive, transparent) into one pass (the 3D tier has no skybox:
//! its skies are meshes). Multisampled colour
//! and depth are discarded at its end: after it only the resolved image is
//! read (bloom, tone mapping, the upscale), and the depth a material can
//! sample is the prepass's copy, made before. The picture is identical.
//!
//! The transmissive phase is drawn without Bevy's copy of the scene behind
//! it (no material in the 3D tier uses transmission: game materials can't
//! ask for it).

use std::sync::atomic::Ordering;

use bevy::core_pipeline::core_3d::graph::{Core3d, Node3d};
use bevy::core_pipeline::core_3d::{AlphaMask3d, Opaque3d, Transmissive3d, Transparent3d};
use bevy::ecs::query::QueryItem;
use bevy::prelude::*;
use bevy::render::RenderApp;
use bevy::render::camera::ExtractedCamera;
use bevy::render::diagnostic::RecordDiagnostics;
use bevy::render::render_graph::{
    InternedRenderLabel, NodeRunError, RenderGraph, RenderGraphContext, RenderLabel, ViewNode,
    ViewNodeRunner,
};
use bevy::render::render_phase::{ViewBinnedRenderPhases, ViewSortedRenderPhases};
use bevy::render::render_resource::{RenderPassDescriptor, StoreOp};
use bevy::render::renderer::RenderContext;
use bevy::render::view::{ViewDepthTexture, ViewTarget};

use crate::render_exp::{RENDER_EXP, TWO_PASSES};

#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
struct MainPass3d;

pub struct SinglePass3dPlugin;

impl Plugin for SinglePass3dPlugin {
    fn build(&self, _app: &mut App) {}

    // In finish: every plugin has added its nodes and edges by then.
    fn finish(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        let world = render_app.world_mut();
        let node = ViewNodeRunner::<MainPass3dNode>::from_world(world);
        let mut graph = world.resource_mut::<RenderGraph>();
        let Some(core_3d) = graph.get_sub_graph_mut(Core3d) else {
            return;
        };
        let ours: [InternedRenderLabel; 3] = [
            Node3d::MainOpaquePass.intern(),
            Node3d::MainTransmissivePass.intern(),
            Node3d::MainTransparentPass.intern(),
        ];
        // The neighbours the three passes had (other plugins' nodes too).
        let mut before = Vec::new();
        let mut after = Vec::new();
        for label in ours {
            let Ok(state) = core_3d.get_node_state(label) else {
                warn!("3D render graph not as expected: keeping Bevy's passes");
                return;
            };
            before.extend(
                state
                    .edges
                    .input_edges()
                    .iter()
                    .map(|e| e.get_output_node())
                    .filter(|l| !ours.contains(l)),
            );
            after.extend(
                state
                    .edges
                    .output_edges()
                    .iter()
                    .map(|e| e.get_input_node())
                    .filter(|l| !ours.contains(l)),
            );
        }
        for label in ours {
            if core_3d.remove_node(label).is_err() {
                warn!("3D render graph: could not remove {label:?}");
                return;
            }
        }
        core_3d.add_node(MainPass3d, node);
        for b in before {
            core_3d.add_node_edge(b, MainPass3d);
        }
        for a in after {
            core_3d.add_node_edge(MainPass3d, a);
        }
    }
}

#[derive(Default)]
struct MainPass3dNode;

impl ViewNode for MainPass3dNode {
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
        let view = graph.view_entity();
        let (Some(opaque), Some(alpha_mask), Some(transmissive), Some(transparent)) = (
            world
                .get_resource::<ViewBinnedRenderPhases<Opaque3d>>()
                .and_then(|p| p.get(&view)),
            world
                .get_resource::<ViewBinnedRenderPhases<AlphaMask3d>>()
                .and_then(|p| p.get(&view)),
            world
                .get_resource::<ViewSortedRenderPhases<Transmissive3d>>()
                .and_then(|p| p.get(&view)),
            world
                .get_resource::<ViewSortedRenderPhases<Transparent3d>>()
                .and_then(|p| p.get(&view)),
        ) else {
            return Ok(());
        };
        // Benchmark and comparison control: Bevy's own passes (opaque and
        // alpha mask; transmissive; transparent, the last two only when
        // they have items), each storing everything.
        let bevy_passes = RENDER_EXP.load(Ordering::Relaxed) & TWO_PASSES != 0;
        let passes: &[&[Phase]] = if bevy_passes {
            &[
                &[Phase::Opaque, Phase::AlphaMask],
                &[Phase::Transmissive],
                &[Phase::Transparent],
            ]
        } else {
            &[&[
                Phase::Opaque,
                Phase::AlphaMask,
                Phase::Transmissive,
                Phase::Transparent,
            ]]
        };
        for (i, phases) in passes.iter().enumerate() {
            let empty = |p: &Phase| match p {
                Phase::Transmissive => transmissive.items.is_empty(),
                Phase::Transparent => transparent.items.is_empty(),
                _ => false,
            };
            if i > 0 && phases.iter().all(empty) {
                continue;
            }
            let mut color = target.get_color_attachment();
            // Multisampled: only the resolved image is read afterwards.
            // (Without MSAA the attachment is the image itself: kept.)
            let discard = !bevy_passes && color.resolve_target.is_some();
            if discard {
                color.ops.store = StoreOp::Discard;
            }
            let depth_attachment = depth.get_attachment(if discard {
                StoreOp::Discard
            } else {
                StoreOp::Store
            });
            // GPU time per pass where render diagnostics run (profile builds).
            let diagnostics = render_context.diagnostic_recorder();
            let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
                label: Some("main_pass_3d"),
                color_attachments: &[Some(color)],
                depth_stencil_attachment: Some(depth_attachment),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let span = diagnostics.pass_span(&mut pass, "main_pass_3d");
            if let Some(viewport) = camera.viewport.as_ref() {
                pass.set_camera_viewport(viewport);
            }
            for phase in *phases {
                let result = match phase {
                    Phase::Opaque if !opaque.is_empty() => opaque.render(&mut pass, world, view),
                    Phase::AlphaMask if !alpha_mask.is_empty() => {
                        alpha_mask.render(&mut pass, world, view)
                    }
                    Phase::Transmissive if !transmissive.items.is_empty() => {
                        transmissive.render(&mut pass, world, view)
                    }
                    Phase::Transparent if !transparent.items.is_empty() => {
                        transparent.render(&mut pass, world, view)
                    }
                    _ => Ok(()),
                };
                if let Err(err) = result {
                    error!("Error rendering the 3d {phase:?} phase: {err:?}");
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
    Transmissive,
    Transparent,
}
