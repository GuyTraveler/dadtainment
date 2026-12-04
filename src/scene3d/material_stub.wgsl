// A stand-in for the engine's API with the same signatures, without
// Bevy's imports: naga checks game WGSL against it (material.rs::check)
// before anything reaches the GPU. Generated from material_prelude.wgsl's
// shape; keep the `fn dad_` / `struct Dad` lines identical.

struct DADStubView {
    clip_from_world: mat4x4<f32>,
    world_position: vec3<f32>,
    viewport: vec4<f32>,
    exposure: f32,
    time: f32,
    sun_dir: vec3<f32>,
    sun_col: vec3<f32>,
    ambient: vec3<f32>,
};
@group(0) @binding(0) var<uniform> dadi_view: DADStubView;
@group(0) @binding(1) var dadi_depth: texture_depth_2d;

struct DADMaterialUniform {
    params: array<vec4<f32>, 16>,
    misc: vec4<f32>,
};

@group(2) @binding(0) var<uniform> dadi_material: DADMaterialUniform;
@group(2) @binding(1) var dadi_t0: texture_2d<f32>;
@group(2) @binding(2) var dadi_s0: sampler;
@group(2) @binding(3) var dadi_t1: texture_2d<f32>;
@group(2) @binding(4) var dadi_s1: sampler;
@group(2) @binding(5) var dadi_t2: texture_2d<f32>;
@group(2) @binding(6) var dadi_s2: sampler;
@group(2) @binding(7) var dadi_t3: texture_2d<f32>;
@group(2) @binding(8) var dadi_s3: sampler;

var<private> dadi_world_from_local: mat4x4<f32>;
var<private> dadi_instance: u32;
var<private> dadi_mesh_flags: u32;

struct DadVertex {
    position: vec3<f32>,
    normal: vec3<f32>,
    uv: vec2<f32>,
    uv1: vec2<f32>,
    color: vec4<f32>,
    instance_origin: vec3<f32>,
    vertex_index: u32,
};

struct DadVertexOut {
    world_position: vec3<f32>,
    world_normal: vec3<f32>,
    uv: vec2<f32>,
    uv1: vec2<f32>,
    color: vec4<f32>,
};

struct DadFragment {
    world_position: vec3<f32>,
    world_normal: vec3<f32>,
    uv: vec2<f32>,
    uv1: vec2<f32>,
    color: vec4<f32>,
    frag_coord: vec4<f32>,
    screen_uv: vec2<f32>,
    view_dir: vec3<f32>,
    front_facing: bool,
};

struct DadSurface {
    base_color: vec4<f32>,
    emissive: vec3<f32>,
    roughness: f32,
    metallic: f32,
    reflectance: f32,
    normal: vec3<f32>,
    occlusion: f32,
};

fn dad_param(i: u32) -> vec4<f32> {
    return dadi_material.params[min(i, 15u)];
}

fn dad_time() -> f32 {
    return dadi_view.time - dadi_material.misc.x;
}

fn dad_tex0(uv: vec2<f32>) -> vec4<f32> {
    return textureSample(dadi_t0, dadi_s0, uv);
}

fn dad_tex1(uv: vec2<f32>) -> vec4<f32> {
    return textureSample(dadi_t1, dadi_s1, uv);
}

fn dad_tex2(uv: vec2<f32>) -> vec4<f32> {
    return textureSample(dadi_t2, dadi_s2, uv);
}

fn dad_tex3(uv: vec2<f32>) -> vec4<f32> {
    return textureSample(dadi_t3, dadi_s3, uv);
}

fn dad_tex0_lod(uv: vec2<f32>, lod: f32) -> vec4<f32> {
    return textureSampleLevel(dadi_t0, dadi_s0, uv, lod);
}

fn dad_tex1_lod(uv: vec2<f32>, lod: f32) -> vec4<f32> {
    return textureSampleLevel(dadi_t1, dadi_s1, uv, lod);
}

fn dad_tex2_lod(uv: vec2<f32>, lod: f32) -> vec4<f32> {
    return textureSampleLevel(dadi_t2, dadi_s2, uv, lod);
}

fn dad_tex3_lod(uv: vec2<f32>, lod: f32) -> vec4<f32> {
    return textureSampleLevel(dadi_t3, dadi_s3, uv, lod);
}

fn dad_tex0_size() -> vec2<f32> {
    return vec2<f32>(textureDimensions(dadi_t0));
}

fn dad_tex1_size() -> vec2<f32> {
    return vec2<f32>(textureDimensions(dadi_t1));
}

fn dad_tex2_size() -> vec2<f32> {
    return vec2<f32>(textureDimensions(dadi_t2));
}

fn dad_tex3_size() -> vec2<f32> {
    return vec2<f32>(textureDimensions(dadi_t3));
}

fn dad_vertex_default(v: DadVertex) -> DadVertexOut {
    var o: DadVertexOut;
    o.world_position = (dadi_world_from_local * vec4<f32>(v.position, 1.0)).xyz;
    o.world_normal = normalize((dadi_world_from_local * vec4<f32>(v.normal, 0.0)).xyz + vec3<f32>(f32(dadi_instance) * 0.0));
    o.uv = v.uv;
    o.uv1 = v.uv1;
    o.color = v.color;
    return o;
}

fn dad_surface(f: DadFragment) -> DadSurface {
    var s: DadSurface;
    s.base_color = vec4<f32>(1.0);
    s.emissive = vec3<f32>(0.0);
    s.roughness = 0.6;
    s.metallic = 0.0;
    s.reflectance = 0.5;
    s.normal = f.world_normal;
    s.occlusion = 1.0;
    return s;
}

fn dad_lit(s: DadSurface, f: DadFragment) -> vec4<f32> {
    return vec4<f32>(s.base_color.rgb * max(dot(normalize(s.normal), dadi_view.sun_dir), 0.0) + s.emissive + f.view_dir * 0.0 + f.frag_coord.xyz * 0.0 + vec3<f32>(f32(dadi_mesh_flags) * 0.0), s.base_color.a);
}

fn dad_fog(c: vec4<f32>, world_position: vec3<f32>) -> vec4<f32> {
    return c + vec4<f32>(world_position * 0.0, 0.0);
}

fn dad_camera_position() -> vec3<f32> {
    return dadi_view.world_position;
}

fn dad_view_size() -> vec2<f32> {
    return dadi_view.viewport.zw;
}

fn dad_clip_from_world() -> mat4x4<f32> {
    return dadi_view.clip_from_world;
}

fn dad_world_to_screen_uv(p: vec3<f32>) -> vec2<f32> {
    let c = dadi_view.clip_from_world * vec4<f32>(p, 1.0);
    let ndc = c.xy / max(abs(c.w), 1e-6) * sign(c.w);
    return ndc * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
}

fn dad_scene_depth(frag_coord: vec4<f32>) -> f32 {
    return textureLoad(dadi_depth, vec2<i32>(frag_coord.xy), 0);
}

fn dad_view_distance(ndc_depth: f32) -> f32 {
    return 1.0 / max(ndc_depth, 1e-6);
}

fn dad_sun_direction() -> vec3<f32> {
    return dadi_view.sun_dir;
}

fn dad_sun_color() -> vec3<f32> {
    return dadi_view.sun_col;
}

fn dad_ambient() -> vec3<f32> {
    return dadi_view.ambient;
}

fn dad_hash13(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q += dot(q, q.zyx + 31.32);
    return fract((q.x + q.y) * q.z);
}

fn dad_noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = mix(dad_hash13(i), dad_hash13(i + vec3<f32>(1.0, 0.0, 0.0)), u.x);
    let b = mix(dad_hash13(i + vec3<f32>(0.0, 1.0, 0.0)), dad_hash13(i + vec3<f32>(1.0, 1.0, 0.0)), u.x);
    let c = mix(dad_hash13(i + vec3<f32>(0.0, 0.0, 1.0)), dad_hash13(i + vec3<f32>(1.0, 0.0, 1.0)), u.x);
    let d = mix(dad_hash13(i + vec3<f32>(0.0, 1.0, 1.0)), dad_hash13(i + vec3<f32>(1.0, 1.0, 1.0)), u.x);
    return mix(mix(a, b, u.y), mix(c, d, u.y), u.z);
}
