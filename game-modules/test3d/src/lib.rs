//! The 3D tier's engine test (docs/SDK3D.md): every op from 32 to 60, in
//! a few scenes picked with the start option `scene=`:
//!
//! - `world` (default): sun with two shadow cascades, point and spot
//!   lights, fog, bloom, grade and vignette; PBR, unlit, emissive and
//!   textured standard materials; game WGSL materials (wind grass from a
//!   package asset, a planar-reflection pool, a painted wall, stateless
//!   burst particles); instancing; a replaced ribbon mesh; a paint target
//!   with splats, drips and coverage; the 3D avatars (one style per
//!   player) with glowing orbs attached to their hands.
//! - `styles`: the avatar styles side by side, seen from the front
//!   (`view=behind`, `finish=<0..5>`, `moods=joy,calm,...` per slot or
//!   with `cycle=<secs>` every slot through them: op AVATAR3D_MOOD).
//! - `cards`: the players' relit camera cut-outs (desktop: DAD_CUTOUTS).
//! - `clouds`: a low-resolution view with a depth prepass (cloud
//!   raymarch stopping at island depth), composited by a camera-parented
//!   full-screen quad.
//! - `fallback`: a broken WGSL material next to a good one.

use dadtainment_sdk::protocol::op;
use dadtainment_sdk::scene3d::*;
use dadtainment_sdk::{Color, Ctx, Game, MeshId, Node, Tf, Vec2, landmark};

const RED: Color = Color([1.0, 0.105, 0.141, 1.0]);

fn player_color(slot: usize) -> Color {
    [
        Color::srgb(1.0, 0.33, 0.38),
        Color::srgb(0.22, 0.62, 1.0),
        Color::srgb(0.26, 0.86, 0.47),
        Color::srgb(0.72, 0.47, 1.0),
    ][slot % 4]
}

struct Rng(u32);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 % 100_000) as f32 / 100_000.0
    }
}

const POOL: &str = r#"
fn dad_fragment(f: DadFragment) -> vec4<f32> {
    let t = dad_time();
    let ripple = vec2<f32>(sin(f.world_position.x * 7.0 + t * 2.0), cos(f.world_position.z * 6.0 + t * 1.6)) * 0.004;
    let refl = dad_tex0(vec2<f32>(f.screen_uv.x, 1.0 - f.screen_uv.y) + ripple).rgb;
    let fres = 0.25 + 0.75 * pow(1.0 - max(dot(f.world_normal, f.view_dir), 0.0), 4.0);
    var s = dad_surface(f);
    s.base_color = vec4<f32>(0.02, 0.05, 0.07, 1.0);
    s.roughness = 0.12;
    let lit = dad_lit(s, f);
    return vec4<f32>(lit.rgb + refl * fres * dad_param(0u).x, 1.0);
}
"#;

const WALL: &str = r#"
fn dad_fragment(f: DadFragment) -> vec4<f32> {
    let paint = dad_tex0(f.uv);
    let brick = dad_tex1(f.uv * vec2<f32>(8.0, 4.0)).rgb;
    let wet = smoothstep(0.02, 0.3, distance(paint.rgb, vec3<f32>(0.85, 0.85, 0.82)));
    var s = dad_surface(f);
    s.base_color = vec4<f32>(mix(brick * vec3<f32>(0.9, 0.88, 0.85), paint.rgb, wet), 1.0);
    s.roughness = mix(0.9, 0.3, wet);
    return dad_lit(s, f);
}
"#;

const BURST: &str = r#"
fn dad_vertex(v: DadVertex) -> DadVertexOut {
    var o = dad_vertex_default(v);
    let b = dad_param(0u);
    let t = max(dad_time() - b.x, 0.0);
    let s = v.uv1;
    let dir = normalize(vec3<f32>(s.x * 2.0 - 1.0, 0.5 + s.y, fract(s.x * 7.31) * 2.0 - 1.0));
    let speed = 2.0 + 3.0 * fract(s.y * 13.1);
    let c = b.yzw + dir * speed * t + vec3<f32>(0.0, -4.9 * t * t, 0.0);
    let to_cam = normalize(dad_camera_position() - c);
    let right = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), to_cam));
    let up = cross(to_cam, right);
    let life = max(1.0 - t / 1.4, 0.0);
    let size = 0.07 * life;
    o.world_position = c + (right * (v.uv.x - 0.5) + up * (v.uv.y - 0.5)) * size * 2.0;
    o.color = vec4<f32>(v.color.rgb, life);
    return o;
}
fn dad_fragment(f: DadFragment) -> vec4<f32> {
    let d = length(f.uv - vec2<f32>(0.5)) * 2.0;
    let a = clamp(1.0 - d, 0.0, 1.0) * f.color.a;
    return vec4<f32>(f.color.rgb * 8.0 * a, a);
}
"#;

const CLOUDS: &str = r#"
fn density(p: vec3<f32>) -> f32 {
    if (p.y < 3.0 || p.y > 10.0) { return 0.0; }
    let h = (p.y - 3.0) / 7.0;
    let q = p * 0.12 + vec3<f32>(dad_time() * 0.03, 0.0, 0.0);
    let n = dad_noise3(q) * 0.65 + dad_noise3(q * 2.7) * 0.35;
    return max(n - 0.42, 0.0) * smoothstep(0.0, 0.25, h) * smoothstep(1.0, 0.55, h) * 2.5;
}
fn dad_fragment(f: DadFragment) -> vec4<f32> {
    let ro = dad_camera_position();
    let rd = -f.view_dir;
    let fwd = dad_param(0u).xyz;
    let d = dad_scene_depth(f.frag_coord);
    var tmax = 90.0;
    if (d > 0.0) {
        tmax = min(tmax, dad_view_distance(d) / max(dot(rd, fwd), 0.05));
    }
    // The slab 3..10 m.
    var t0 = 0.0;
    var t1 = tmax;
    if (abs(rd.y) > 1e-4) {
        let a = (3.0 - ro.y) / rd.y;
        let b = (10.0 - ro.y) / rd.y;
        t0 = max(min(a, b), 0.0);
        t1 = min(max(a, b), tmax);
    }
    var trans = 1.0;
    var col = vec3<f32>(0.0);
    let sun = dad_sun_direction();
    let steps = 32;
    let dt = max(t1 - t0, 0.0) / f32(steps);
    let jitter = dad_hash13(vec3<f32>(f.frag_coord.xy, dad_time()));
    for (var i = 0; i < steps; i++) {
        let p = ro + rd * (t0 + (f32(i) + jitter) * dt);
        let den = density(p);
        if (den > 0.0) {
            let shade = exp(-density(p + sun * 0.8) * 2.0);
            let light = vec3<f32>(1.0, 0.92, 0.85) * (0.35 + 1.4 * shade) + vec3<f32>(0.25, 0.35, 0.55) * 0.5;
            let a = 1.0 - exp(-den * dt);
            col += trans * a * light;
            trans *= 1.0 - a;
            if (trans < 0.02) { break; }
        }
    }
    return vec4<f32>(col, 1.0 - trans);
}
"#;

const COMPOSITE: &str = r#"
fn dad_fragment(f: DadFragment) -> vec4<f32> {
    return dad_tex0(f.screen_uv);
}
"#;

const BROKEN: &str =
    "fn dad_fragment(f: DadFragment) -> vec4<f32> { return f.uv * undefined_thing; }";
const GOOD: &str = "fn dad_fragment(f: DadFragment) -> vec4<f32> { var s = dad_surface(f); s.base_color = vec4<f32>(0.2, 0.8, 0.4, 1.0); return dad_lit(s, f); }";

struct Test {
    scene: String,
    hud: Node,
    orbit: f32,
    cam: Camera3,
    wall: Option<TexId>,
    burst: Option<MaterialId>,
    bob: Option<(Node, Vec<Tf3>)>,
    ribbon: Option<(MeshId, Node)>,
    swap: Option<(Node, MeshId, MeshId)>,
    clouds: Option<MaterialId>,
    rng: Rng,
    next_splat: f32,
    next_burst: f32,
    errors: Vec<u32>,
    lamp: Option<Node>,
    late: Option<(Node, Node)>,
    /// The faces' moods (scene=styles `moods=` / `cycle=`): per slot, or
    /// a list every slot steps through; the last sent.
    moods: Vec<Mood>,
    cycle: f32,
    mood_sent: Option<Vec<Mood>>,
    /// The camera's sway (metres).
    sway: f32,
}

fn blade() -> Mesh3 {
    let mut m = Mesh3::new();
    let (w, h) = (0.035, 0.45);
    for (i, y) in [0.0f32, 0.5, 0.8, 1.0].iter().enumerate() {
        let half = w * (1.0 - y);
        let c = Color::linear_rgba(0.18, 0.42, 0.08, *y);
        m.vertex(
            Vec3::new(-half, y * h, y * y * 0.05),
            Vec3::Z,
            Some(Vec2::new(0.0, *y)),
            Some(c),
        );
        m.vertex(
            Vec3::new(half, y * h, y * y * 0.05),
            Vec3::Z,
            Some(Vec2::new(1.0, *y)),
            Some(c),
        );
        if i > 0 {
            let b = (i as u32) * 2;
            m.idx.extend([b - 2, b - 1, b + 1, b - 2, b + 1, b]);
        }
    }
    m
}

fn burst_mesh(n: u32) -> Mesh3 {
    let mut m = Mesh3::new();
    let mut r = Rng(99);
    for _ in 0..n {
        let seed = [r.f(), r.f()];
        let c = [
            Color::srgb(1.0, 0.75, 0.3),
            Color::srgb(0.4, 0.8, 1.0),
            Color::srgb(1.0, 0.4, 0.8),
        ][(r.f() * 3.0) as usize % 3];
        let b = m.pos.len() as u32;
        for (u, v) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            m.vertex(Vec3::ZERO, Vec3::Y, Some(Vec2::new(u, v)), Some(c));
            m.uv1.push(seed);
        }
        m.idx.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
    }
    m
}

impl Test {
    fn common(ctx: &mut Ctx, clear: Color) {
        ctx.seats(op::SEATS_OPEN);
        ctx.scene3d(&Scene3d {
            msaa: 1,
            render_scale: 0.0,
            sharpen: 0.4,
            clear,
        });
        ctx.post3d(&Post {
            bloom: 0.18,
            ..Post::default()
        });
    }

    fn world(&mut self, ctx: &mut Ctx) {
        Self::common(ctx, Color::srgb(0.55, 0.68, 0.85));
        ctx.ambient3d(Color::srgb(0.55, 0.65, 0.85), 350.0);
        ctx.fog3d(
            &Fog::Linear {
                color: Color::srgb(0.62, 0.70, 0.82),
                start: 14.0,
                end: 60.0,
            },
            Some((Color::srgba(1.0, 0.85, 0.6, 0.6), 10.0)),
        );
        ctx.grade3d(&Grade {
            contrast: 1.08,
            saturation: 1.12,
            vignette: 0.35,
            lift: Vec3::new(0.0, 0.0, 0.02),
            ..Grade::default()
        });
        ctx.light3d(
            &Light::sun(Color::srgb(1.0, 0.9, 0.78), 9_000.0, 2),
            None,
            Tf3::looking_dir(Vec3::new(-0.45, -0.75, -0.5)),
        );
        // Ground (textured from a package PNG), a stone ring.
        let checker = ctx.texture_asset("checker.png", op::TEXF_SRGB | op::TEXF_REPEAT);
        let mut ground = Mesh3::plane(60.0, 60.0);
        for uv in ground.uv.iter_mut() {
            *uv = [uv[0] * 20.0, uv[1] * 20.0];
        }
        let ground = ctx.mesh3d(&ground);
        let grass_mat = ctx.material3d(&Pbr {
            base: Color::srgb(0.35, 0.55, 0.25),
            roughness: 0.95,
            base_tex: checker,
            ..Pbr::default()
        });
        ctx.spawn3d(Some(ground), Some(grass_mat), None, Tf3::IDENTITY);
        // Pillars with glowing caps, point lights on them; a spot light.
        let pillar = ctx.mesh3d(&Mesh3::cylinder(0.25, 3.0, 24));
        let stone = ctx.material3d(&Pbr {
            base: Color::srgb(0.62, 0.58, 0.52),
            roughness: 0.8,
            ..Pbr::default()
        });
        let cap = ctx.mesh3d(&Mesh3::sphere(0.22, 24, 12));
        for (i, x) in [-5.0f32, 5.0].iter().enumerate() {
            let c = [Color::srgb(1.0, 0.55, 0.2), Color::srgb(0.3, 0.6, 1.0)][i];
            ctx.spawn3d(Some(pillar), Some(stone), None, Tf3::at(*x, 0.0, -5.0));
            let glow = ctx.material3d(&Pbr::glow(c, 12.0));
            let n = ctx.spawn3d(Some(cap), Some(glow), None, Tf3::at(*x, 3.25, -5.0));
            ctx.light3d(&Light::point(c, 60_000.0, 9.0), Some(n), Tf3::IDENTITY);
        }
        ctx.light3d(
            &Light::spot(Color::srgb(1.0, 0.95, 0.8), 300_000.0, 20.0, 15.0, 30.0),
            None,
            Tf3::at(0.0, 6.0, -3.0).looking_at(Vec3::new(0.0, 0.0, -8.0)),
        );
        // Metal and plastic spheres, instanced and bobbing.
        let ball = ctx.mesh3d(&Mesh3::sphere(0.3, 32, 16));
        let chrome = ctx.material3d(&Pbr {
            base: Color::srgb(0.95, 0.93, 0.88),
            metallic: 1.0,
            roughness: 0.18,
            ..Pbr::default()
        });
        let items: Vec<Tf3> = (0..9)
            .map(|i| Tf3::at(-4.0 + i as f32, 0.3, -11.0))
            .collect();
        let group = ctx.instances3d(ball, chrome, None, &items, op::NODEF_DEFAULT, 1);
        self.bob = Some((group, items));
        // Wind grass: 400 blades, one instanced draw, the shader from the package.
        let blade = ctx.mesh3d(&blade());
        let wind = ctx.shader_material(&ShaderMat {
            vertex: true,
            double_sided: true,
            params: &[[0.06, 2.2, 1.0, 0.0]],
            ..ShaderMat::new(ShaderSrc::Asset("shaders/grass.wgsl"))
        });
        let mut tufts = Vec::new();
        for _ in 0..400 {
            let (x, z) = (self.rng.f() * 16.0 - 8.0, -3.0 - self.rng.f() * 9.0);
            if (x.abs() < 3.2 && z > -7.2) || z < -11.5 {
                continue;
            }
            tufts.push(Tf3 {
                pos: Vec3::new(x, 0.0, z),
                rot: Quat::from_rotation_y(self.rng.f() * std::f32::consts::TAU),
                scale: Vec3::splat(0.7 + self.rng.f() * 0.6),
            });
        }
        ctx.instances3d(
            blade,
            wind,
            None,
            &tufts,
            op::NODEF_VISIBLE | op::NODEF_RECEIVE_SHADOW,
            1,
        );
        // A pool with a planar reflection (a mirrored view, half size).
        let refl = ctx.view3d(&View {
            mode: op::VIEW_MIRROR,
            plane_y: 0.02,
            scale: 0.5,
            layers: 1,
            hdr: true,
            clear: Color::srgb(0.55, 0.68, 0.85),
            ..View::default()
        });
        let pool_mat = ctx.shader_material(&ShaderMat {
            params: &[[0.9, 0.0, 0.0, 0.0]],
            textures: [refl, TexId::NONE, TexId::NONE, TexId::NONE],
            ..ShaderMat::new(ShaderSrc::Inline(POOL))
        });
        let pool = ctx.mesh3d(&Mesh3::plane(6.0, 3.5));
        ctx.spawn3d_with(
            Some(pool),
            Some(pool_mat),
            None,
            Tf3::at(0.0, 0.02, -5.2),
            op::NODEF_VISIBLE | op::NODEF_RECEIVE_SHADOW,
            1 << 3,
        );
        // The painted wall: a paint target (never cleared), brick from RGBA8.
        let wall_tex = ctx.paint_target(512, 256, Color::srgb(0.85, 0.85, 0.82));
        ctx.paint_region(wall_tex, 0, Vec2::new(0.0, 0.0), Vec2::new(0.5, 1.0));
        ctx.paint_region(wall_tex, 1, Vec2::new(0.5, 0.0), Vec2::new(1.0, 1.0));
        let mut px = vec![0u8; 32 * 32 * 4];
        for y in 0..32 {
            for x in 0..32 {
                let mortar = y % 16 < 2 || (x + if y / 16 == 0 { 0 } else { 16 }) % 32 < 2;
                let v = if mortar { 150 } else { 205 };
                px[(y * 32 + x) * 4..(y * 32 + x) * 4 + 4].copy_from_slice(&[
                    v,
                    (v as f32 * 0.82) as u8,
                    (v as f32 * 0.7) as u8,
                    255,
                ]);
            }
        }
        let brick = ctx.texture_rgba(32, 32, &px, op::TEXF_SRGB | op::TEXF_REPEAT);
        let wall_mat = ctx.shader_material(&ShaderMat {
            textures: [wall_tex, TexId::NONE, TexId::NONE, TexId::NONE],
            ..ShaderMat::new(ShaderSrc::Inline(WALL))
        });
        ctx.set_material_texture(wall_mat, 1, brick);
        let wall = ctx.mesh3d(&Mesh3::quad(10.0, 5.0));
        ctx.spawn3d(Some(wall), Some(wall_mat), None, Tf3::at(0.0, 2.5, -14.0));
        self.wall = Some(wall_tex);
        // Stateless burst particles (one static mesh, the vertex shader moves it).
        let burst = ctx.mesh3d(&burst_mesh(600));
        let bm = ctx.shader_material(&ShaderMat {
            vertex: true,
            alpha: Alpha::Add,
            depth_write: false,
            fog: false,
            params: &[[-10.0, 0.0, 2.0, -9.0]],
            ..ShaderMat::new(ShaderSrc::Inline(BURST))
        });
        ctx.spawn3d_with(
            Some(burst),
            Some(bm),
            None,
            Tf3::IDENTITY,
            op::NODEF_VISIBLE | op::NODEF_NO_CULL,
            1,
        );
        self.burst = Some(bm);
        // A ribbon (its mesh replaced every frame) and a node that swaps meshes.
        let rib = ctx.mesh3d(&Mesh3::quad(0.1, 0.1));
        let rib_mat = ctx.material3d(&Pbr {
            emissive: Vec3::new(4.0, 1.5, 6.0),
            unlit: true,
            double_sided: true,
            alpha: Alpha::Add,
            ..Pbr::glow(Color::srgb(0.8, 0.4, 1.0), 3.0)
        });
        let rn = ctx.spawn3d_with(
            Some(rib),
            Some(rib_mat),
            None,
            Tf3::IDENTITY,
            op::NODEF_VISIBLE | op::NODEF_NO_CULL,
            1,
        );
        self.ribbon = Some((rib, rn));
        let cube = ctx.mesh3d(&Mesh3::cuboid(Vec3::splat(0.6)));
        let red = ctx.material3d(&Pbr {
            base: RED,
            roughness: 0.4,
            ..Pbr::default()
        });
        let sw = ctx.spawn3d(Some(cube), Some(red), None, Tf3::at(3.6, 0.35, -2.4));
        self.swap = Some((sw, cube, ball));
        // The players: a 3D avatar each, from behind, a glowing orb on each hand.
        let orb = ctx.mesh3d(&Mesh3::sphere(0.06, 16, 8));
        for slot in 0..4 {
            ctx.avatar3d(
                Some(slot),
                &Avatar3d {
                    style: [
                        op::AV3_EXPLORER,
                        op::AV3_BOXER,
                        op::AV3_PAINTER,
                        op::AV3_FLYER,
                    ][slot],
                    view: op::AV3_BEHIND,
                    alpha: 0.7,
                    outline: 0.012,
                    ..Avatar3d::default()
                },
            );
            ctx.avatar3d_place(
                slot,
                Vec3::new((slot as f32 - 1.5) * 1.3, 0.0, -0.5),
                Quat::IDENTITY,
                1.0,
                0.0,
            );
            let glow = ctx.material3d(&Pbr::glow(player_color(slot), 10.0));
            for joint in [op::JOINT_LEFT_WRIST, op::JOINT_RIGHT_WRIST] {
                let n = ctx.spawn3d_with(
                    Some(orb),
                    Some(glow),
                    None,
                    Tf3::IDENTITY,
                    op::NODEF_VISIBLE,
                    1,
                );
                ctx.attach3d(n, slot, joint, Vec3::new(0.0, 0.08, 0.0), true);
            }
        }
        self.cam = Camera3::looking_at(Vec3::new(0.0, 2.3, 4.6), Vec3::new(0.0, 1.0, -5.0));
        self.cam.fov_y_deg = 55.0;
        self.cam.layers = 1 | 1 << 3;
    }

    fn styles(&mut self, ctx: &mut Ctx) {
        Self::common(ctx, Color::srgb(0.08, 0.07, 0.12));
        ctx.ambient3d(Color::srgb(0.5, 0.5, 0.7), 250.0);
        ctx.post3d(&Post {
            bloom: 0.25,
            tonemap: op::TONEMAP_AGX,
            ..Post::default()
        });
        ctx.grade3d(&Grade {
            vignette: 0.5,
            contrast: 1.1,
            ..Grade::default()
        });
        ctx.light3d(
            &Light::sun(Color::srgb(1.0, 0.85, 0.7), 7_000.0, 1),
            None,
            Tf3::looking_dir(Vec3::new(0.5, -0.6, -0.6)),
        );
        let back = ctx.light3d(
            &Light::spot(Color::srgb(0.5, 0.6, 1.0), 400_000.0, 15.0, 20.0, 40.0),
            None,
            Tf3::at(0.0, 4.0, -4.0).looking_at(Vec3::new(0.0, 1.0, 0.0)),
        );
        self.lamp = Some(back);
        let floor = ctx.mesh3d(&Mesh3::plane(30.0, 30.0));
        let fm = ctx.material3d(&Pbr {
            base: Color::srgb(0.2, 0.2, 0.25),
            roughness: 0.35,
            metallic: 0.2,
            ..Pbr::default()
        });
        ctx.spawn3d(Some(floor), Some(fm), None, Tf3::IDENTITY);
        let style = ctx.arg("style").and_then(|s| s.parse::<u8>().ok());
        // view=behind: their backs; finish=<0..5>: the avatar's finish
        // (protocol AV3F_*), for comparison sheets; moods=<mood,...> the
        // faces' moods per slot (or with cycle=<secs>, all of them in turn).
        let view = if ctx.arg("view").as_deref() == Some("behind") {
            op::AV3_BEHIND
        } else {
            op::AV3_FRONT
        };
        let finish = ctx
            .arg("finish")
            .and_then(|s| s.parse::<u8>().ok())
            .unwrap_or(0)
            .min(5)
            << 4;
        // cam=close: a close camera on the faces, the four side by side
        // (spacing=<metres> apart, 0.55 by default there; 1.2 otherwise).
        let close = ctx.arg("cam").as_deref() == Some("close");
        let spacing = ctx
            .arg("spacing")
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(if close { 0.55 } else { 1.2 });
        for slot in 0..4 {
            let s = style.unwrap_or(
                [
                    op::AV3_PLAIN,
                    op::AV3_EXPLORER,
                    op::AV3_BOXER,
                    op::AV3_FLYER,
                ][slot],
            );
            ctx.avatar3d(
                Some(slot),
                &Avatar3d {
                    style: s,
                    view,
                    alpha: 1.0,
                    rim: 1.2,
                    outline: 0.015,
                    variant: slot as u8,
                    flags: finish,
                    ..Avatar3d::default()
                },
            );
            ctx.avatar3d_place(
                slot,
                Vec3::new((slot as f32 - 1.5) * spacing, 0.0, 0.0),
                Quat::IDENTITY,
                1.0,
                0.0,
            );
        }
        self.cam = Camera3::looking_at(Vec3::new(0.0, 1.35, 5.4), Vec3::new(0.0, 0.95, 0.0));
        self.cam.fov_y_deg = 40.0;
        if close {
            // cam=close: the four faces side by side, held still.
            self.cam = Camera3::looking_at(Vec3::new(0.0, 1.47, 1.3), Vec3::new(0.0, 1.37, 0.0));
            self.sway = 0.0;
        }
    }

    fn cards(&mut self, ctx: &mut Ctx) {
        Self::common(ctx, Color::srgb(0.95, 0.62, 0.45));
        ctx.ambient3d(Color::srgb(0.42, 0.52, 0.85), 420.0);
        ctx.fog3d(
            &Fog::Linear {
                color: Color::srgb(0.62, 0.48, 0.48),
                start: 12.0,
                end: 75.0,
            },
            Some((Color::srgba(1.0, 0.7, 0.45, 0.5), 12.0)),
        );
        ctx.grade3d(&Grade {
            saturation: 1.05,
            vignette: 0.3,
            ..Grade::default()
        });
        ctx.light3d(
            &Light::sun(Color::srgb(1.0, 0.68, 0.42), 11_000.0, 2),
            None,
            Tf3::looking_dir(Vec3::new(9.0, -5.0, 2.5)),
        );
        let ground = ctx.mesh3d(&Mesh3::plane(160.0, 160.0));
        let gm = ctx.material3d(&Pbr {
            base: Color::srgb(0.16, 0.26, 0.10),
            roughness: 0.95,
            ..Pbr::default()
        });
        ctx.spawn3d(Some(ground), Some(gm), None, Tf3::IDENTITY);
        let plaza = ctx.mesh3d(&Mesh3::cylinder(3.6, 0.05, 48));
        let sm = ctx.material3d(&Pbr {
            base: Color::srgb(0.55, 0.5, 0.44),
            roughness: 0.8,
            ..Pbr::default()
        });
        // Its top just under the cards' shadows (y 0.012).
        ctx.spawn3d(Some(plaza), Some(sm), None, Tf3::at(0.0, -0.045, 0.0));
        let card_paint = ctx.paint_target(256, 512, Color::NONE);
        ctx.player_card(
            None,
            &Card {
                paint: card_paint,
                ..Card::default()
            },
        );
        ctx.player_card_light(&CardLight::default());
        ctx.paint_stamps(
            card_paint,
            &[Stamp {
                uv: Vec2::new(0.4, 0.45),
                size: Vec2::new(0.35, 0.18),
                angle: 0.4,
                color: Color::srgba(0.2, 0.5, 1.0, 0.9),
                brush: op::BRUSH_SPLAT,
                seed: 3,
                channel: 1,
            }],
        );
        let orb = ctx.mesh3d(&Mesh3::sphere(0.07, 16, 8));
        for slot in 0..4 {
            ctx.avatar3d_place(
                slot,
                Vec3::new((slot as f32 - 1.5) * 1.35, 0.0, 0.0),
                Quat::IDENTITY,
                0.85,
                0.0,
            );
            let glow = ctx.material3d(&Pbr::glow(player_color(slot), 14.0));
            let n = ctx.spawn3d_with(
                Some(orb),
                Some(glow),
                None,
                Tf3::IDENTITY,
                op::NODEF_VISIBLE,
                1,
            );
            ctx.attach3d(
                n,
                slot,
                op::JOINT_RIGHT_WRIST,
                Vec3::new(0.0, 0.0, 0.1),
                false,
            );
        }
        self.cam = Camera3::looking_at(Vec3::new(0.0, 1.05, 5.0), Vec3::new(0.0, 0.8, 0.0));
        self.cam.fov_y_deg = 45.0;
    }

    fn clouds(&mut self, ctx: &mut Ctx) {
        Self::common(ctx, Color::srgb(0.35, 0.55, 0.9));
        ctx.ambient3d(Color::srgb(0.5, 0.6, 0.9), 500.0);
        ctx.post3d(&Post {
            bloom: 0.12,
            ..Post::default()
        });
        ctx.fog3d(
            &Fog::Exp {
                color: Color::srgb(0.6, 0.72, 0.9),
                density: 0.008,
            },
            None,
        );
        ctx.light3d(
            &Light::sun(Color::srgb(1.0, 0.92, 0.8), 15_000.0, 1),
            None,
            Tf3::looking_dir(Vec3::new(-0.3, -0.5, -0.8)),
        );
        // Islands: drawn by the main camera (layer 0) and as occluders in the cloud view (layer 5).
        let rock = ctx.material3d(&Pbr {
            base: Color::srgb(0.5, 0.45, 0.4),
            roughness: 0.9,
            ..Pbr::default()
        });
        let turf = ctx.material3d(&Pbr {
            base: Color::srgb(0.3, 0.55, 0.2),
            roughness: 0.9,
            ..Pbr::default()
        });
        let cone = ctx.mesh3d(&Mesh3::sphere(1.0, 24, 12));
        let top = ctx.mesh3d(&Mesh3::cylinder(1.0, 0.3, 24));
        for (x, y, z, s) in [
            (-6.0f32, 5.0, -18.0, 3.0),
            (5.0, 7.0, -28.0, 4.0),
            (0.0, 3.5, -10.0, 1.6),
            (12.0, 6.0, -40.0, 5.0),
        ] {
            ctx.spawn3d_with(
                Some(cone),
                Some(rock),
                None,
                Tf3::at(x, y - s * 0.6, z).scaled_xyz(Vec3::new(s, s * 1.3, s)),
                op::NODEF_DEFAULT,
                1 | 1 << 5,
            );
            ctx.spawn3d_with(
                Some(top),
                Some(turf),
                None,
                Tf3::at(x, y, z).scaled_xyz(Vec3::new(s * 1.02, 1.0, s * 1.02)),
                op::NODEF_DEFAULT,
                1 | 1 << 5,
            );
        }
        // The cloud pass: 3/8 resolution, HDR, its own depth prepass.
        let view = ctx.view3d(&View {
            mode: op::VIEW_FOLLOW,
            scale: 0.375,
            hdr: true,
            depth: true,
            clear: Color::NONE,
            layers: 1 << 4 | 1 << 5,
            ..View::default()
        });
        let cm = ctx.shader_material(&ShaderMat {
            alpha: Alpha::Premultiplied,
            double_sided: true,
            depth_write: false,
            fog: false,
            params: &[[0.0, 0.0, -1.0, 0.0]],
            ..ShaderMat::new(ShaderSrc::Inline(CLOUDS))
        });
        let dome = ctx.mesh3d(&Mesh3::sphere(80.0, 32, 16));
        let dn = ctx.spawn3d_with(
            Some(dome),
            Some(cm),
            Some(CAMERA),
            Tf3::IDENTITY,
            op::NODEF_VISIBLE | op::NODEF_NO_CULL,
            1 << 4,
        );
        let _ = dn;
        self.clouds = Some(cm);
        // Composite: a full-screen quad on the camera.
        let comp = ctx.shader_material(&ShaderMat {
            alpha: Alpha::Premultiplied,
            depth_test: false,
            depth_write: false,
            fog: false,
            textures: [view, TexId::NONE, TexId::NONE, TexId::NONE],
            ..ShaderMat::new(ShaderSrc::Inline(COMPOSITE))
        });
        let quad = ctx.mesh3d(&Mesh3::quad(4.0, 4.0));
        ctx.spawn3d_with(
            Some(quad),
            Some(comp),
            Some(CAMERA),
            Tf3::at(0.0, 0.0, -0.5),
            op::NODEF_VISIBLE | op::NODEF_NO_CULL,
            1,
        );
        for slot in 0..4 {
            ctx.avatar3d(
                Some(slot),
                &Avatar3d {
                    style: op::AV3_FLYER,
                    view: op::AV3_BEHIND,
                    alpha: 0.75,
                    outline: 0.01,
                    ..Avatar3d::default()
                },
            );
            // Prone flight: the body pitched forward.
            ctx.avatar3d_place(
                slot,
                Vec3::new(
                    (slot as f32 - 1.5) * 1.6,
                    2.0 + (slot % 2) as f32 * 0.4,
                    -2.0 - (slot % 2) as f32,
                ),
                Quat::from_rotation_x(-1.2),
                1.0,
                0.0,
            );
        }
        self.cam = Camera3::looking_at(Vec3::new(0.0, 3.2, 3.5), Vec3::new(0.0, 4.0, -20.0));
        self.cam.fov_y_deg = 60.0;
    }

    fn fallback(&mut self, ctx: &mut Ctx) {
        Self::common(ctx, Color::srgb(0.2, 0.2, 0.25));
        ctx.ambient3d(Color::WHITE, 400.0);
        ctx.light3d(
            &Light::sun(Color::WHITE, 8_000.0, 1),
            None,
            Tf3::looking_dir(Vec3::new(-0.3, -0.8, -0.5)),
        );
        let ball = ctx.mesh3d(&Mesh3::sphere(0.8, 32, 16));
        let bad = ctx.shader_material(&ShaderMat::new(ShaderSrc::Inline(BROKEN)));
        let good = ctx.shader_material(&ShaderMat::new(ShaderSrc::Inline(GOOD)));
        let missing =
            ctx.shader_material(&ShaderMat::new(ShaderSrc::Asset("shaders/missing.wgsl")));
        ctx.spawn3d(Some(ball), Some(bad), None, Tf3::at(-2.0, 1.0, 0.0));
        ctx.spawn3d(Some(ball), Some(good), None, Tf3::at(0.0, 1.0, 0.0));
        ctx.spawn3d(Some(ball), Some(missing), None, Tf3::at(2.0, 1.0, 0.0));
        let floor = ctx.mesh3d(&Mesh3::plane(20.0, 20.0));
        let fm = ctx.material3d(&Pbr::default());
        ctx.spawn3d(Some(floor), Some(fm), None, Tf3::IDENTITY);
        self.cam = Camera3::looking_at(Vec3::new(0.0, 2.0, 6.0), Vec3::new(0.0, 1.0, 0.0));
    }
}

impl Game for Test {
    fn new(ctx: &mut Ctx) -> Self {
        let scene = ctx.arg("scene").unwrap_or("world").to_string();
        let hud = ctx.spawn_text(
            "",
            34.0,
            Color::WHITE,
            3.0,
            None,
            Tf::at(0.0, ctx.field().y * 0.5 - 50.0, 60.0),
        );
        let mut t = Test {
            scene: scene.clone(),
            hud,
            orbit: 0.0,
            cam: Camera3::default(),
            wall: None,
            burst: None,
            bob: None,
            ribbon: None,
            swap: None,
            clouds: None,
            rng: Rng(12345),
            next_splat: 0.5,
            next_burst: 0.5,
            errors: Vec::new(),
            lamp: None,
            late: None,
            moods: ctx
                .arg("moods")
                .map(|s| s.split(',').filter_map(|m| Mood::named(m.trim())).collect())
                .unwrap_or_default(),
            cycle: ctx
                .arg("cycle")
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.0),
            mood_sent: None,
            sway: 0.35,
        };
        if !ctx.has_3d() {
            ctx.set_text(hud, "THIS CORE HAS NO 3D TIER");
            return t;
        }
        match scene.as_str() {
            "styles" => t.styles(ctx),
            "cards" => t.cards(ctx),
            "clouds" => t.clouds(ctx),
            "fallback" => t.fallback(ctx),
            _ => t.world(ctx),
        }
        ctx.camera3d(&t.cam);
        t
    }

    fn update(&mut self, ctx: &mut Ctx) {
        if !ctx.has_3d() {
            return;
        }
        let time = ctx.time();
        let dt = ctx.dt();
        self.errors.extend(ctx.material_errors().map(|m| m.0));
        // A slow camera sway (CAMERA3D every frame).
        self.orbit += dt;
        let mut cam = self.cam;
        let sway = (self.orbit * 0.25).sin() * self.sway;
        cam.pos += Vec3::new(sway, 0.0, 0.0);
        ctx.camera3d(&cam);
        if let Some(cm) = self.clouds {
            let fwd = cam.rot * -Vec3::Z;
            ctx.set_params(cm, 0, &[[fwd.x, fwd.y, fwd.z, 0.0]]);
        }
        if let Some((group, items)) = &self.bob {
            let moved: Vec<Tf3> = items
                .iter()
                .enumerate()
                .map(|(i, t)| Tf3 {
                    pos: t.pos + Vec3::Y * (0.25 * (time * 2.0 + i as f32).sin()).abs(),
                    ..*t
                })
                .collect();
            ctx.set_instances3d(*group, 0, &moved);
        }
        if let Some((mesh, _)) = self.ribbon {
            // A ribbon behind an orbiting point (MESH3D replaced in place).
            let mut m = Mesh3::new();
            for i in 0..40 {
                let a = time * 1.5 - i as f32 * 0.05;
                let c = Vec3::new(
                    a.cos() * 2.2,
                    1.6 + (a * 2.0).sin() * 0.3,
                    -6.5 + a.sin() * 1.2,
                );
                let w = 0.12 * (1.0 - i as f32 / 40.0);
                m.vertex(
                    c + Vec3::Y * w,
                    Vec3::Z,
                    Some(Vec2::new(i as f32 / 40.0, 0.0)),
                    None,
                );
                m.vertex(
                    c - Vec3::Y * w,
                    Vec3::Z,
                    Some(Vec2::new(i as f32 / 40.0, 1.0)),
                    None,
                );
                if i > 0 {
                    let b = i * 2;
                    m.idx.extend([b - 2, b - 1, b + 1, b - 2, b + 1, b]);
                }
            }
            ctx.replace_mesh3d(mesh, &m);
        }
        if let Some((node, a, b)) = self.swap {
            // SET_MESH3D every two seconds, VISIBLE off for one in four.
            let phase = (time / 2.0) as u32;
            ctx.set_mesh3d(node, Some(if phase % 2 == 0 { a } else { b }), None);
            ctx.set_visible(node, phase % 4 != 3);
            ctx.set_transform3d(
                node,
                Tf3::at(3.6, 0.35, -2.4).rotated(Quat::from_rotation_y(time)),
            );
        }
        if let (Some(bm), true) = (self.burst, time > self.next_burst) {
            self.next_burst = time + 2.2;
            let x = self.rng.f() * 6.0 - 3.0;
            ctx.set_params(bm, 0, &[[time, x, 1.8, -8.0]]);
        }
        if let (Some(wall), true) = (self.wall, time > self.next_splat) {
            // Splats and drips land on the wall, each player's colour on a channel.
            self.next_splat = time + 0.25;
            let slot = (self.rng.f() * 4.0) as usize % 4;
            let uv = Vec2::new(self.rng.f(), 0.15 + self.rng.f() * 0.6);
            let seed = (self.rng.f() * 1e5) as u32;
            let size = 0.06 + self.rng.f() * 0.08;
            ctx.paint_stamps(
                wall,
                &[
                    Stamp {
                        uv,
                        size: Vec2::new(size, size * 2.0),
                        angle: self.rng.f() * std::f32::consts::TAU,
                        color: player_color(slot),
                        brush: op::BRUSH_SPLAT,
                        seed,
                        channel: slot as u8,
                    },
                    Stamp {
                        uv: uv + Vec2::new(0.0, size * 0.9),
                        size: Vec2::new(size * 0.25, size * 1.6),
                        angle: 0.0,
                        color: player_color(slot),
                        brush: op::BRUSH_DRIP,
                        seed,
                        channel: slot as u8,
                    },
                ],
            );
        }
        // Late uploads: a mesh sent after the first frame (same layout as
        // the first frame's spheres) and one with a new layout (colours).
        if self.scene == "fallback" && time > 3.0 && self.late.is_none() {
            let m = ctx.mesh3d(&Mesh3::sphere(0.5, 24, 12));
            let c =
                ctx.mesh3d(&Mesh3::cuboid(Vec3::splat(0.8)).colored(Color::srgb(1.0, 0.5, 0.1)));
            let mat = ctx.material3d(&Pbr::default());
            let a = ctx.spawn3d(Some(m), Some(mat), None, Tf3::at(-1.0, 2.6, 0.0));
            let b = ctx.spawn3d(Some(c), Some(mat), None, Tf3::at(1.0, 2.6, 0.0));
            self.late = Some((a, b));
        }
        // Moods: per slot (moods=joy,calm,...), or every slot through the
        // list, `cycle` seconds each (blended over a third of a second).
        if !self.moods.is_empty() {
            let want: Vec<Mood> = if self.cycle > 0.0 {
                let m = self.moods[(time / self.cycle) as usize % self.moods.len()];
                vec![m; 4]
            } else {
                (0..4).map(|s| self.moods[s % self.moods.len()]).collect()
            };
            if self.mood_sent.as_ref() != Some(&want) && ctx.avatar_mood_available() {
                for (slot, m) in want.iter().enumerate() {
                    ctx.avatar_mood(slot, *m, if self.mood_sent.is_some() { 0.35 } else { 0.0 });
                }
                self.mood_sent = Some(want);
            }
        }
        if let Some(lamp) = self.lamp {
            ctx.set_transform3d(
                lamp,
                Tf3::at((time * 0.6).sin() * 3.0, 4.0, -4.0).looking_at(Vec3::new(0.0, 1.0, 0.0)),
            );
        }
        // HUD (2D text at the TV's resolution over the 3D scene).
        let mut text = format!(
            "3D TEST: {}  PLAYERS {}",
            self.scene.to_uppercase(),
            ctx.player_count()
        );
        if let Some(wall) = self.wall {
            if let (Some(a), Some(b)) = (ctx.paint_coverage(wall, 0), ctx.paint_coverage(wall, 1)) {
                let pct = |c: [f32; 8]| {
                    c[..4]
                        .iter()
                        .map(|v| format!("{:.0}", v * 100.0))
                        .collect::<Vec<_>>()
                        .join("/")
                };
                text += &format!("  PAINT L {}  R {}", pct(a), pct(b));
            }
        }
        if !self.errors.is_empty() {
            text += &format!("  FALLBACK MATERIALS {:?}", self.errors);
        }
        if let Some(j) = ctx.avatar_joint(0, op::JOINT_HEAD) {
            text += &format!("  HEAD {:.1},{:.1},{:.1}", j.x, j.y, j.z);
        }
        let _ = landmark::NOSE;
        ctx.set_text(self.hud, &text);
    }
}

dadtainment_sdk::export_game!(Test);
