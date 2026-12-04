//! Sun shadow casters that can't shadow anything on screen aren't drawn
//! into the shadow map (it saves phone GPU time and heat).
//!
//! Bevy fits each sun cascade to a sphere round the camera's frustum slice
//! (stable, no shimmer) and draws every caster inside that sphere's box:
//! Lost Temple's 48 m cascade spans ~128 m, so the shadow pass drew the
//! scenery behind the camera and far off to the sides as well, about as
//! many triangles again as the view itself. On the S10e that pass was the
//! single biggest GPU cost of the game (render_exp NO_SHADOWS_3D: render
//! thread 34 -> 20 ms, 23 -> 29 fps; a 1024 map instead of 2048 changed
//! nothing, so it is the casters, not the map's size).
//!
//! A caster can only darken what lies down-light of it. So a caster is kept
//! only where its box, seen along the sun's direction (light space x, y),
//! overlaps the camera's frustum slice for that cascade, and some of it is
//! nearer the sun than the slice's farthest point from it. Everything the
//! camera sees within the shadow distance is inside that slice, so the
//! dropped casters never shadowed a visible pixel: the picture is the same
//! (a margin covers the shadow filter's reach and the biases). Casters
//! without bounds, or with NoFrustumCulling (skinned avatars, game
//! shaders that move vertices), are always kept, as Bevy keeps them.
//!
//! render_exp bit ALL_CASTERS (65536) turns this off for A/B shots.

use bevy::math::{Vec2, Vec3A};
use bevy::pbr::{CascadeShadowConfig, CascadesVisibleEntities};
use bevy::prelude::*;
use bevy::render::camera::CameraProjection;
use bevy::render::primitives::Aabb;
use bevy::render::view::NoFrustumCulling;

/// World metres around the slice's footprint that still count: the shadow
/// filter reaches a few texels (~7 cm each at 48 m), the normal and depth
/// biases a few more; 1 m is generous.
pub const MARGIN: f32 = 1.0;

pub struct ShadowCullPlugin;

impl Plugin for ShadowCullPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            PostUpdate,
            cull.after(bevy::pbr::check_dir_light_mesh_visibility),
        );
    }
}

/// The convex hull (counter-clockwise) of points in the plane.
pub fn hull(mut p: Vec<Vec2>) -> Vec<Vec2> {
    p.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    p.dedup_by(|a, b| (*a - *b).length_squared() < 1e-12);
    if p.len() < 3 {
        return p;
    }
    let cross = |o: Vec2, a: Vec2, b: Vec2| (a - o).perp_dot(b - o);
    let mut h: Vec<Vec2> = Vec::with_capacity(p.len() * 2);
    // Lower hull on the way out.
    for &q in &p {
        while h.len() >= 2 && cross(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 {
            h.pop();
        }
        h.push(q);
    }
    // Upper hull on the way back, never eating into the lower one.
    let lower = h.len() + 1;
    for &q in p.iter().rev().skip(1) {
        while h.len() >= lower && cross(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 {
            h.pop();
        }
        h.push(q);
    }
    h.pop();
    h
}

/// Whether the rectangle `min..max` overlaps the convex polygon `poly`
/// (separating axes: the rectangle's two, then the polygon's edges).
pub fn rect_meets_hull(min: Vec2, max: Vec2, poly: &[Vec2]) -> bool {
    if poly.is_empty() {
        return false;
    }
    let (mut lo, mut hi) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
    for &q in poly {
        lo = lo.min(q);
        hi = hi.max(q);
    }
    if hi.x < min.x || lo.x > max.x || hi.y < min.y || lo.y > max.y {
        return false;
    }
    let corners = [min, Vec2::new(max.x, min.y), max, Vec2::new(min.x, max.y)];
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
        // Outward normal of a counter-clockwise edge.
        let n = Vec2::new(b.y - a.y, a.x - b.x);
        let edge = n.dot(a);
        if corners.iter().all(|c| n.dot(*c) > edge) {
            return false;
        }
    }
    true
}

/// The camera's frustum slice in light space: its footprint across the
/// sun (hull of x, y) and its lowest light-space z (farthest down-light).
pub struct Receivers {
    pub footprint: Vec<Vec2>,
    pub min_z: f32,
}

impl Receivers {
    pub fn new(corners_light: &[Vec3A; 8]) -> Receivers {
        Receivers {
            footprint: hull(corners_light.iter().map(|c| Vec2::new(c.x, c.y)).collect()),
            min_z: corners_light.iter().map(|c| c.z).fold(f32::MAX, f32::min),
        }
    }

    /// A caster's world box (8 corners in light space): can it shadow any
    /// of the slice?
    pub fn may_shadow(&self, corners_light: &[Vec3A; 8], margin: f32) -> bool {
        let (mut lo, mut hi) = (Vec3A::splat(f32::MAX), Vec3A::splat(f32::MIN));
        for c in corners_light {
            lo = lo.min(*c);
            hi = hi.max(*c);
        }
        // Light space looks down -z: nearer the sun is higher z.
        if hi.z < self.min_z - margin {
            return false;
        }
        rect_meets_hull(
            Vec2::new(lo.x, lo.y) - margin,
            Vec2::new(hi.x, hi.y) + margin,
            &self.footprint,
        )
    }
}

fn box_corners(aabb: &Aabb, m: &Mat4) -> [Vec3A; 8] {
    let (c, e) = (aabb.center, aabb.half_extents);
    let mut out = [Vec3A::ZERO; 8];
    for (i, o) in out.iter_mut().enumerate() {
        let s = Vec3A::new(
            if i & 1 == 0 { -1.0 } else { 1.0 },
            if i & 2 == 0 { -1.0 } else { 1.0 },
            if i & 4 == 0 { -1.0 } else { 1.0 },
        );
        *o = m.transform_point3a(c + e * s);
    }
    out
}

#[allow(clippy::type_complexity)]
fn cull(
    mut lights: Query<(
        &GlobalTransform,
        &DirectionalLight,
        &CascadeShadowConfig,
        &mut CascadesVisibleEntities,
    )>,
    views: Query<(&GlobalTransform, &Projection, &Camera)>,
    casters: Query<(&Aabb, &GlobalTransform), Without<NoFrustumCulling>>,
    mesh_of: Query<&Mesh3d>,
    meshes: Res<Assets<Mesh>>,
    mut stats: Local<Stats>,
    time: Res<Time<Real>>,
) {
    let all = crate::render_exp::RENDER_EXP.load(std::sync::atomic::Ordering::Relaxed)
        & crate::render_exp::ALL_CASTERS
        != 0;
    let tris = |e: &Entity| -> u64 {
        mesh_of
            .get(*e)
            .ok()
            .and_then(|m| meshes.get(&m.0))
            .map_or(0, |m| {
                (m.indices().map_or(m.count_vertices(), |i| i.len()) / 3) as u64
            })
    };
    for (light_tf, light, config, mut visible) in &mut lights {
        if !light.shadows_enabled {
            continue;
        }
        // Rotation only, as Bevy builds the cascades.
        let light_from_world = Mat4::from_quat(light_tf.compute_transform().rotation).inverse();
        for (view, cascades) in visible.entities.iter_mut() {
            let Ok((view_tf, projection, camera)) = views.get(*view) else {
                continue;
            };
            if !camera.is_active {
                continue;
            }
            let light_from_view = light_from_world * view_tf.compute_matrix();
            for (i, cascade) in cascades.iter_mut().enumerate() {
                let Some(&far) = config.bounds.get(i) else {
                    continue;
                };
                // The slice as Bevy builds it (z is negative forward), but
                // from the camera (the earlier cascades' casters count too).
                let mut corners =
                    projection.get_frustum_corners(-config.minimum_distance.min(0.1), -far);
                for c in &mut corners {
                    *c = light_from_view.transform_point3a(*c);
                }
                let receivers = Receivers::new(&corners);
                stats.found += cascade.entities.len() as u64;
                stats.found_tris += cascade.entities.iter().map(tris).sum::<u64>();
                if !all {
                    cascade.entities.retain(|e| match casters.get(*e) {
                        Ok((aabb, tf)) => receivers.may_shadow(
                            &box_corners(aabb, &(light_from_world * tf.compute_matrix())),
                            MARGIN,
                        ),
                        Err(_) => true,
                    });
                }
                stats.drawn += cascade.entities.len() as u64;
                stats.drawn_tris += cascade.entities.iter().map(tris).sum::<u64>();
            }
        }
    }
    // Every 10 s, the casters drawn per frame (for the phone's log).
    stats.frames += 1;
    stats.secs += time.delta_secs();
    if stats.secs >= 10.0 && stats.found > 0 {
        let f = stats.frames.max(1) as f64;
        info!(
            "shadow casters per frame: {:.0} of {:.0} drawn, {:.0}k of {:.0}k triangles{}",
            stats.drawn as f64 / f,
            stats.found as f64 / f,
            stats.drawn_tris as f64 / f / 1000.0,
            stats.found_tris as f64 / f / 1000.0,
            if all { " (culling off)" } else { "" }
        );
        *stats = Stats::default();
    }
}

#[derive(Default)]
struct Stats {
    found: u64,
    drawn: u64,
    found_tris: u64,
    drawn_tris: u64,
    frames: u64,
    secs: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hull_and_overlap() {
        let h = hull(vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(2.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 2.0),
            Vec2::new(2.0, 2.0),
        ]);
        assert_eq!(h.len(), 4, "{h:?}");
        assert!(rect_meets_hull(
            Vec2::new(1.5, 1.5),
            Vec2::new(3.0, 3.0),
            &h
        ));
        assert!(!rect_meets_hull(
            Vec2::new(2.5, 0.0),
            Vec2::new(3.0, 3.0),
            &h
        ));
        // A triangle: a box past its slanted edge, inside its bounding box.
        let t = hull(vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(4.0, 0.0),
            Vec2::new(0.0, 4.0),
        ]);
        assert!(!rect_meets_hull(
            Vec2::new(3.0, 3.0),
            Vec2::new(3.5, 3.5),
            &t
        ));
        assert!(rect_meets_hull(
            Vec2::new(1.0, 1.0),
            Vec2::new(3.5, 3.5),
            &t
        ));
    }

    /// A camera at the origin looking down -z (60 deg, 16:9), a sun from
    /// straight above: a caster behind the camera or far to the side is
    /// dropped; one over the view, or just off its edge but within the
    /// margin, is kept; a tall one beside the view whose shadow falls in
    /// it under a low sun is kept.
    #[test]
    fn keeps_what_can_shadow_the_view_and_drops_the_rest() {
        let proj = PerspectiveProjection {
            fov: 60f32.to_radians(),
            aspect_ratio: 16.0 / 9.0,
            near: 0.1,
            far: 500.0,
        };
        let view_tf = Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0));
        let sun_rot = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2); // looking down -y
        let light_from_world = Mat4::from_quat(sun_rot).inverse();
        let mut corners = proj.get_frustum_corners(-0.1, -48.0);
        for c in &mut corners {
            *c = (light_from_world * view_tf).transform_point3a(*c);
        }
        let r = Receivers::new(&corners);
        let at = |p: Vec3, half: Vec3, m: Mat4| {
            box_corners(
                &Aabb {
                    center: Vec3A::from(p),
                    half_extents: Vec3A::from(half),
                },
                &m,
            )
        };
        let unit = Vec3::splat(0.5);
        assert!(
            r.may_shadow(
                &at(Vec3::new(0.0, 1.0, -10.0), unit, light_from_world),
                MARGIN
            ),
            "in view"
        );
        assert!(
            !r.may_shadow(
                &at(Vec3::new(0.0, 1.0, 10.0), unit, light_from_world),
                MARGIN
            ),
            "behind the camera"
        );
        assert!(
            !r.may_shadow(
                &at(Vec3::new(80.0, 1.0, -10.0), unit, light_from_world),
                MARGIN
            ),
            "far to the side"
        );
        assert!(
            !r.may_shadow(
                &at(Vec3::new(0.0, 1.0, -60.0), unit, light_from_world),
                MARGIN
            ),
            "beyond the shadow distance"
        );
        // The view's right edge at 10 m is ~10.3 m out: 11 m with a 0.5 m
        // box is within the margin.
        assert!(
            r.may_shadow(
                &at(Vec3::new(11.0, 1.0, -10.0), unit, light_from_world),
                MARGIN
            ),
            "edge, within the margin"
        );
        // A low sun from the right (rays toward -x, slightly down): a tall
        // pillar 20 m right of the view still shadows into it.
        let low = Quat::from_rotation_arc(Vec3::NEG_Z, Vec3::new(-1.0, -0.25, 0.0).normalize());
        let lfw = Mat4::from_quat(low).inverse();
        let mut c2 = proj.get_frustum_corners(-0.1, -48.0);
        for c in &mut c2 {
            *c = (lfw * view_tf).transform_point3a(*c);
        }
        let r2 = Receivers::new(&c2);
        assert!(
            r2.may_shadow(
                &at(Vec3::new(30.0, 5.0, -10.0), Vec3::new(0.5, 5.0, 0.5), lfw),
                MARGIN
            ),
            "a tall pillar up-sun"
        );
        assert!(
            !r2.may_shadow(&at(Vec3::new(-80.0, 1.0, -10.0), unit, lfw), MARGIN),
            "down-sun, beyond the view"
        );
    }
}
