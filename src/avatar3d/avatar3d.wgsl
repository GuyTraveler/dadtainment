// The 3D avatar types, drawn by the 2D renderer.
//
// The vertex shader skins the character with its joint matrices (world
// pixels from model space, rig.rs) and squashes its depth into the
// player's avatar layer, so the avatar sorts with the 2D scene like any
// avatar while its parts still hide each other. The fragment shader lights
// it (orthographic view along +z) in its type's style (mode):
// 3 neon light-suit, 4 comic ink, 5 liquid chrome, 6 crystal, 7 particle
// swarm, 8 shadow dancer. params.w is the detail level (5 full .. 1 flat).
//
// Vertex colour r = body group / 8 (0 head/neck, 1 trunk, 2 arm, 3 leg,
// 4 hair/brows, 5 hand, 6 foot, 7 piece, 8 eyes); g = 1 on a particle
// bead (its uv: the corner; b: its size).

#import bevy_sprite::{
    mesh2d_functions as mesh_functions,
    mesh2d_view_bindings::view,
}

#ifdef TONEMAP_IN_SHADER
#import bevy_core_pipeline::tonemapping
#endif

const JOINTS: u32 = 68u;

struct Avatar {
    shirt: vec4<f32>,
    trousers: vec4<f32>,
    skin: vec4<f32>,
    hair: vec4<f32>,
    shoes: vec4<f32>,
    accent: vec4<f32>,
    // x mode, y depth squash, z fade (0..1), w detail level (1..5).
    params: vec4<f32>,
    // x sleeve end (|x| in the rest pose), y shorts (1/0), z waist height.
    body: vec4<f32>,
    // x 1: an ink hull (grown along the normals, drawn inside out),
    // y hull width (model units), z hide the eyes, w grey (not playing yet).
    extra: vec4<f32>,
    // x: the body pieces' theme (1 water, 2 leaf, 3 city, 4 fire, 5 flower),
    // y: the shirt's pattern (pattern()).
    theme: vec4<f32>,
}

// The player's pose this frame (a storage buffer written in place).
struct Frame {
    joints: array<mat4x4<f32>, JOINTS>,
    // Hand trails: TRAIL recent positions per hand (w: 1 when seen).
    trail: array<vec4<f32>, 24>,
    // x time (s), y scale (pixels per model unit).
    info: vec4<f32>,
}

// The pieces' own colour per theme (half the player's shirt), and the
// light they add: windows on city armour, burning flames, a sheen.
fn piece_colour(theme: u32) -> vec3<f32> {
    var c = vec3<f32>(0.8);
    switch theme {
        case 1u: { c = vec3<f32>(0.2, 0.6, 1.0); }
        case 2u: { c = vec3<f32>(0.2, 0.7, 0.3); }
        case 3u: { c = vec3<f32>(0.12, 0.13, 0.18); }
        case 4u: { c = vec3<f32>(1.0, 0.45, 0.1); }
        case 5u: { c = vec3<f32>(1.0, 0.35, 0.55); }
        default: {}
    }
    return mix(avatar.shirt.rgb, c, 0.6);
}

fn piece_light(theme: u32, bind: vec3<f32>, fres: f32) -> vec3<f32> {
    if theme == 3u {
        let p = bind * vec3<f32>(36.0, 48.0, 36.0);
        let lit = fract(sin(dot(floor(p), vec3<f32>(12.9, 78.2, 37.7))) * 43758.5);
        let window = step(0.55, fract(p.y)) * step(0.45, fract(p.x + p.z)) * step(0.35, lit);
        return vec3<f32>(1.0, 0.85, 0.4) * window;
    } else if theme == 4u {
        return vec3<f32>(1.0, 0.55, 0.15) * (0.5 + 0.6 * fres);
    }
    return vec3<f32>(0.6, 0.85, 1.0) * fres * 0.4;
}

const TRAIL: u32 = 12u;

@group(2) @binding(0) var<uniform> avatar: Avatar;
@group(2) @binding(1) var body_texture: texture_2d<f32>;
@group(2) @binding(2) var body_sampler: sampler;
@group(2) @binding(3) var hair_texture: texture_2d<f32>;
@group(2) @binding(4) var hair_sampler: sampler;
@group(2) @binding(5) var<storage, read> frame: Frame;

struct Vertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(4) color: vec4<f32>,
    @location(6) joint_indices: vec4<u32>,
    @location(7) joint_weights: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    // Rest-pose (model space) position: the outfit regions and patterns.
    @location(2) bind: vec3<f32>,
    @location(3) @interpolate(flat) group: u32,
    @location(4) world: vec3<f32>,
};

fn skin_matrix(j: vec4<u32>, w: vec4<f32>) -> mat4x4<f32> {
    return frame.joints[j.x] * w.x + frame.joints[j.y] * w.y + frame.joints[j.z] * w.z + frame.joints[j.w] * w.w;
}

@vertex
fn vertex(v: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let group = u32(round(v.color.r * 8.0));
    if group == 10u {
        // A hand trail: row `position.x` of hand `position.z`, from its
        // recent positions, as wide as a hand, narrowing to nothing.
        let hand = u32(v.position.z);
        let row = u32(v.position.x);
        let at = frame.trail[hand * TRAIL + row];
        let next = frame.trail[hand * TRAIL + min(row + 1u, TRAIL - 1u)];
        let prev = frame.trail[hand * TRAIL + max(row, 1u) - 1u];
        var along = next.xy - prev.xy;
        if length(along) < 0.01 {
            along = vec2<f32>(0.0, 1.0);
        }
        let across = normalize(vec2<f32>(-along.y, along.x));
        let t = v.uv.x;
        let width = 0.05 * frame.info.y * (1.0 - t);
        let seen = at.w * next.w;
        let p = at.xy + across * v.position.y * width;
        let layer = mesh_functions::get_world_from_local(v.instance_index)[3].z;
        out.position = mesh_functions::mesh2d_position_world_to_clip(vec4<f32>(p, layer, 1.0));
        if seen < 0.5 {
            out.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        }
        out.uv = v.uv;
        out.group = 10u;
        out.normal = vec3<f32>(0.0, 0.0, 1.0);
        return out;
    }
    let m = skin_matrix(v.joint_indices, v.joint_weights);
    var local = v.position;
    if avatar.extra.x > 0.5 {
        // The ink hull: thinner on the head and hands (their hollows would
        // fill with ink).
        var k = 1.0;
        if group == 0u || group == 5u || group == 8u {
            k = 0.15;
        }
        local += v.normal * avatar.extra.y * k;
    }
    var world = (m * vec4<f32>(local, 1.0)).xyz;
    if v.color.g > 0.5 {
        // A particle bead: a little square facing the camera.
        world += vec3<f32>(v.uv * v.color.b * frame.info.y, 0.0);
    }
    out.world = world;
    let layer = mesh_functions::get_world_from_local(v.instance_index)[3].z;
    let squashed = vec4<f32>(world.xy, layer + world.z * avatar.params.y, 1.0);
    out.position = mesh_functions::mesh2d_position_world_to_clip(squashed);
    // Eyes hidden behind a visor (types with visors), or the visor hidden
    // (types that show the eyes): off screen.
    if (group == 8u && avatar.extra.z > 0.5) || (group == 9u && avatar.extra.z < 0.5) {
        out.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    }
    out.normal = normalize((m * vec4<f32>(v.normal, 0.0)).xyz);
    out.uv = v.uv;
    out.bind = v.position;
    out.group = select(group, 99u, v.color.g > 0.5);
    return out;
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// The shirt's pattern (theme.y: 0 plain, 1 stripes, 2 dots, 3 checks,
// 4 zigzag, 5 stars, 6 two-tone), in rest-pose space: 0..1 how much of
// the pattern's ink shows.
fn pattern(kind: u32, bind: vec3<f32>) -> f32 {
    let p = vec2<f32>(bind.x + bind.z * 0.6, bind.y);
    switch kind {
        case 1u: { return step(0.5, fract(p.y * 11.0)); }
        case 2u: {
            let q = fract(p * 14.0 + vec2<f32>(0.5 * floor(p.y * 14.0), 0.0)) - 0.5;
            return 1.0 - smoothstep(0.2, 0.26, length(q));
        }
        case 3u: {
            let q = floor(p * 9.0);
            return abs(q.x + q.y) % 2.0;
        }
        case 4u: {
            let y = p.y * 10.0 + abs(fract(p.x * 6.0) - 0.5) * 1.6;
            return step(0.62, fract(y));
        }
        case 5u: {
            let cell = p * 7.0;
            let q = fract(cell + vec2<f32>(0.5 * floor(cell.y), 0.0)) - 0.5;
            let a = atan2(q.y, q.x);
            let star = 0.17 + 0.09 * cos(a * 5.0);
            return 1.0 - smoothstep(star, star + 0.04, length(q));
        }
        case 6u: { return step(avatar.body.z + 0.33, bind.y); }
        default: { return 0.0; }
    }
}

// Region: 0 skin, 1 shirt, 2 trousers, 3 shoes, 4 hair, 5 hand, 6 piece,
// 7 accessory, 8 lens, 9 gold, 10 accessory's soft second colour.
fn region(group: u32, bind: vec3<f32>) -> u32 {
    let waist = avatar.body.z;
    switch group {
        case 0u: { return 0u; }
        case 1u: { return select(2u, 1u, bind.y > waist); }
        case 2u: { return select(0u, 1u, abs(bind.x) < avatar.body.x); }
        case 3u: {
            if bind.y > waist {
                return 1u;
            }
            return select(2u, 0u, avatar.body.y > 0.5 && bind.y < waist * 0.55);
        }
        case 4u: { return 4u; }
        case 5u: { return 5u; }
        case 6u: { return 3u; }
        case 7u: { return 6u; }
        case 11u: { return 7u; }
        case 12u: { return 8u; }
        case 13u: { return 9u; }
        case 14u: { return 10u; }
        default: { return 0u; }
    }
}

// The stage as a mirror sees it: dark, a bright band, coloured lamps.
fn stage_env(r: vec3<f32>) -> vec3<f32> {
    let horizon = smoothstep(-0.15, 0.25, r.y);
    var env = mix(vec3<f32>(0.03, 0.02, 0.05), vec3<f32>(0.08, 0.06, 0.16), horizon);
    env += vec3<f32>(1.2, 1.1, 1.3) * smoothstep(0.03, 0.0, abs(r.y - 0.32));
    let az = atan2(r.x, r.z);
    env += vec3<f32>(1.6, 0.25, 1.0) * pow(max(sin(az * 3.0 + 1.0), 0.0), 18.0) * horizon;
    env += vec3<f32>(0.25, 1.0, 1.6) * pow(max(sin(az * 3.0 - 0.6), 0.0), 18.0) * horizon;
    env += vec3<f32>(2.0) * pow(max(r.y, 0.0), 12.0);
    return env;
}

// Circuit lines on the body (rest-pose space): rings and runs, broken up.
fn circuit(bind: vec3<f32>, scale: f32) -> f32 {
    let p = bind * scale;
    let h = fract(sin(dot(floor(p * vec3<f32>(0.5, 1.0, 0.5)), vec3<f32>(127.1, 311.7, 74.7))) * 43758.5453);
    let h2 = fract(sin(dot(floor(p.yzx * 0.8), vec3<f32>(127.1, 311.7, 74.7))) * 43758.5453);
    let ring = 1.0 - smoothstep(0.0, 0.12, abs(fract(p.y) - 0.5));
    let run = 1.0 - smoothstep(0.0, 0.09, abs(fract(p.x * 0.7 + p.z * 0.7) - 0.5));
    return max(ring * step(0.5, h), run * step(0.65, h2));
}

const KEY: vec3<f32> = vec3<f32>(-0.45, 0.6, 0.66);
const VIEW: vec3<f32> = vec3<f32>(0.0, 0.0, 1.0);

// Soft lighting: a warm key, a cool fill, sky/floor ambient.
fn diffuse(n: vec3<f32>) -> vec3<f32> {
    let key = max((dot(n, normalize(KEY)) + 0.25) / 1.25, 0.0);
    let fill = max(dot(n, normalize(vec3<f32>(0.7, -0.1, 0.7))), 0.0);
    let sky = mix(vec3<f32>(0.2, 0.17, 0.24), vec3<f32>(0.5, 0.55, 0.68), n.y * 0.5 + 0.5);
    return sky * 0.55 + key * vec3<f32>(1.0, 0.95, 0.88) * 0.9 + fill * vec3<f32>(0.45, 0.55, 0.8) * 0.3;
}

fn highlight(n: vec3<f32>, power: f32) -> f32 {
    return pow(max(dot(n, normalize(normalize(KEY) + VIEW)), 0.0), power);
}

// Someone not playing yet (not joined, or not ready): drawn grey and
// see-through by a fine screen-door pattern (as avatar_grey.wgsl): still
// drawn opaque, so the body never shows through itself.
const GREY_KEEP: u32 = 11u;

fn bayer4(p: vec2<f32>) -> u32 {
    let x = u32(p.x) & 3u;
    let y = u32(p.y) & 3u;
    let xy = x ^ y;
    return ((xy & 1u) << 3u) | ((y & 1u) << 2u) | (xy & 2u) | ((y >> 1u) & 1u);
}

fn greyed(c: vec3<f32>) -> vec3<f32> {
    let g = 0.2 + 0.5 * clamp(luma(c), 0.0, 1.0);
    return vec3<f32>(g * 0.96, g * 0.98, g * 1.04);
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    // Textures first (sampling must happen in uniform control flow).
    let tex = textureSample(body_texture, body_sampler, in.uv).rgb;
    let hair_tex = textureSample(hair_texture, hair_sampler, in.uv).rgb;
    let mode = u32(avatar.params.x + 0.5);
    let level = u32(avatar.params.w + 0.5);
    var n = normalize(in.normal);
    if avatar.extra.x > 0.5 {
        // The ink hull.
        return vec4<f32>(0.01, 0.01, 0.02, 1.0);
    }
    let waiting = avatar.extra.w > 0.5;
    if waiting && bayer4(in.position.xy) >= GREY_KEEP {
        discard;
    }
    let ndv = clamp(n.z, 0.0, 1.0);
    let fres = pow(1.0 - ndv, 3.0);
    let t = frame.info.x;

    if in.group == 99u {
        // Particle bead: round, glowing, pulsing up the body with the beat.
        let d = length(in.uv);
        if d > 1.0 {
            discard;
        }
        var c = select(avatar.shirt.rgb, avatar.trousers.rgb, in.bind.y < avatar.body.z);
        let pulse = pow(0.5 + 0.5 * sin(in.bind.y * 9.0 - t * 6.0), 3.0);
        c = normalize(c + vec3<f32>(0.04)) * (0.9 + 0.9 * pulse);
        if waiting {
            return vec4<f32>(greyed(c), 1.0);
        }
        return vec4<f32>(mix(c, vec3<f32>(1.0), (1.0 - d) * 0.5), 1.0);
    }

    if in.group == 10u {
        // A hand trail: the player's colour, a bright core, fading out.
        let fade_out = pow(1.0 - in.uv.x, 1.6);
        let core = 1.0 - abs(in.uv.y);
        let col = mix(normalize(avatar.shirt.rgb + vec3<f32>(0.05)), vec3<f32>(1.0), core * 0.6);
        return vec4<f32>(col, fade_out * (0.25 + 0.6 * core));
    }
    if in.group == 9u {
        // The visor: glowing (neon), a mirror (chrome), glass (crystal),
        // dark gloss otherwise.
        var v = vec3<f32>(0.03, 0.03, 0.05) + vec3<f32>(1.0) * highlight(n, 80.0);
        if mode == 3u {
            v = mix(normalize(avatar.shirt.rgb + vec3<f32>(0.05)), vec3<f32>(1.0), 0.35) * (0.8 + 0.4 * fres);
        } else if mode == 5u || mode == 6u {
            v = stage_env(reflect(-VIEW, n)) * 0.9 + vec3<f32>(1.2) * highlight(n, 90.0);
        }
        if waiting {
            return vec4<f32>(greyed(v), 1.0);
        }
        return vec4<f32>(min(v, vec3<f32>(1.0)), 1.0);
    }
    let r = region(in.group, in.bind);
    var base = avatar.shirt.rgb;
    var cloth = true;
    switch r {
        case 0u, 5u: {
            base = avatar.skin.rgb * clamp(luma(tex) / 0.42, 0.5, 1.5);
            cloth = false;
        }
        case 2u: { base = avatar.trousers.rgb; }
        case 3u: { base = avatar.shoes.rgb; }
        case 4u: {
            base = avatar.hair.rgb * clamp(luma(hair_tex) / 0.35, 0.4, 1.6);
            cloth = false;
        }
        case 6u: { base = piece_colour(u32(avatar.theme.x + 0.5)); }
        case 7u: { base = avatar.accent.rgb; }
        case 8u: {
            base = vec3<f32>(0.05, 0.06, 0.1);
            cloth = false;
        }
        case 9u: {
            base = vec3<f32>(1.0, 0.76, 0.22);
            cloth = false;
        }
        case 10u: { base = mix(avatar.accent.rgb, vec3<f32>(1.0), 0.6); }
        default: {}
    }
    if r == 1u {
        // The shirt's pattern: a lighter ink on dark shirts, darker on light.
        let k = pattern(u32(avatar.theme.y + 0.5), in.bind);
        let ink = select(base * 0.45, mix(base, vec3<f32>(1.0), 0.65), luma(base) < 0.35);
        base = mix(base, ink, k);
    }
    if waiting {
        // The outfit's light and dark kept, in grey, softly lit (whatever
        // the avatar type).
        return vec4<f32>(greyed(base * (0.6 + 0.4 * ndv)) + vec3<f32>(0.12) * fres, 1.0);
    }

    var c: vec3<f32>;
    var alpha = 1.0;
    if level <= 1u {
        // The simplest level: flat colour, a rim (still reads on any stage).
        c = base * (0.55 + 0.45 * ndv) + avatar.accent.rgb * fres * 0.6;
    } else if mode == 3u {
        // Neon light-suit: a dark gloss suit, bright lines in the player's
        // colours, a rim of the same light.
        let face = r == 0u || r == 4u;
        if face {
            c = base * diffuse(n);
        } else {
            c = vec3<f32>(0.012, 0.014, 0.02) + stage_env(reflect(-VIEW, n)) * 0.12 + vec3<f32>(0.9) * highlight(n, 60.0);
            let glow_col = normalize(select(avatar.trousers.rgb, avatar.shirt.rgb, in.bind.y > avatar.body.z) + vec3<f32>(0.03));
            var line = circuit(in.bind, 14.0);
            if level >= 4u {
                line = max(line, circuit(in.bind + vec3<f32>(0.37, 0.0, 0.21), 31.0) * 0.6);
            }
            c += glow_col * (line * 1.6 + fres * 1.1);
        }
    } else if mode == 4u {
        // Comic ink: flat three tones, halftone dots in the shadows,
        // cyan/magenta misregistration at the edges (the outline is a hull).
        let l = luma(diffuse(n));
        var tone = 0.34;
        if l > 0.62 {
            tone = 1.0;
        } else if l > 0.32 {
            tone = 0.64;
        }
        c = base * tone * 1.1;
        if cloth && tone < 0.9 && level >= 3u {
            let q = mat2x2<f32>(0.7071, -0.7071, 0.7071, 0.7071) * in.position.xy / 9.0;
            if length(fract(q) - 0.5) < (1.0 - tone) * 0.62 + 0.08 {
                c *= 0.25;
            }
        }
        if ndv < 0.45 && level >= 3u {
            c = mix(c, select(vec3<f32>(0.0, 0.85, 1.0), vec3<f32>(1.0, 0.1, 0.55), n.x > 0.0), 0.55);
        }
        if ndv < 0.2 {
            c = vec3<f32>(0.02, 0.02, 0.04);
        }
    } else if mode == 5u {
        // Liquid chrome: a mirror of the stage, tinted by the outfit, a
        // thin-film rainbow at grazing angles.
        let tint = mix(vec3<f32>(0.95), base * 1.3 + 0.15, 0.55);
        c = stage_env(reflect(-VIEW, n)) * tint;
        if level >= 3u {
            let film = 0.5 + 0.5 * cos(6.2831 * (vec3<f32>(0.0, 0.33, 0.67) + ndv * 1.5));
            c *= mix(vec3<f32>(1.0), film * 1.4, fres);
        }
        c += vec3<f32>(1.2) * highlight(n, 90.0);
    } else if mode == 6u {
        // Crystal: big flat facets, glassy reflections, a glow inside in the
        // player's colour, a sparkle per facet; see-through at full detail.
        let v = n;
        let snapped = round(v * 1.7);
        n = normalize(snapped + v * 0.15);
        let nv = clamp(n.z, 0.0, 1.0);
        let facet = fract(sin(dot(snapped, vec3<f32>(12.99, 78.23, 37.71))) * 43758.55);
        let ice = vec3<f32>(0.55, 0.85, 1.0);
        let glass = mix(ice, normalize(base + vec3<f32>(0.06)) * 1.4, 0.7);
        c = glass * (0.04 + 0.85 * facet * facet * facet) + glass * 0.5 * pow(nv, 4.0);
        c += stage_env(reflect(-VIEW, n)) * glass * (0.2 + 0.8 * pow(1.0 - nv, 3.0));
        c += vec3<f32>(1.5) * highlight(n, 60.0) * (0.3 + facet);
        c += ice * 1.2 * pow(1.0 - nv, 5.0);
        alpha = 0.5 + 0.5 * pow(1.0 - nv, 1.5);
    } else if mode == 8u {
        // Shadow dancer: a black silhouette, a bright coloured rim.
        let rim_col = normalize(avatar.shirt.rgb + vec3<f32>(0.03));
        let other = normalize(avatar.trousers.rgb + avatar.shirt.rgb + vec3<f32>(0.05));
        let col = mix(other, rim_col, clamp(n.x * 0.5 + 0.5, 0.0, 1.0));
        c = vec3<f32>(0.004, 0.004, 0.01) + col * pow(1.0 - ndv, 2.4) * 2.2;
    } else if mode == 9u {
        // Toy: soft vinyl, the outfit's own colours, a gentle sheen and a
        // warm rim light (the creator's plain look).
        let gloss = select(0.22, 0.45, r == 8u || r == 9u);
        c = base * (diffuse(n) * 1.08 + vec3<f32>(0.04)) + vec3<f32>(gloss) * highlight(n, 30.0);
        c += mix(base, vec3<f32>(1.0, 0.92, 0.85), 0.6) * fres * 0.35;
    } else {
        c = base * diffuse(n) + vec3<f32>(0.3) * highlight(n, 24.0);
    }

    if r == 6u {
        c += piece_light(u32(avatar.theme.x + 0.5), in.bind, fres);
    }
    // Faded (results screens): a dim, cool silhouette.
    let fade = avatar.params.z;
    let grey = luma(c);
    c = mix(c, vec3<f32>(grey * 0.35, grey * 0.38, grey * 0.5), fade);
    var color = vec4<f32>(min(c, vec3<f32>(1.0)), alpha);
#ifdef TONEMAP_IN_SHADER
    color = tonemapping::tone_mapping(color, view.color_grading);
#endif
    return color;
}
