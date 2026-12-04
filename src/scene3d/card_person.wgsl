// A player's camera cut-out relit to the 3D scene (from an earlier proof
// of concept). Inputs: the cut-out (sRGB colour, alpha = segmentation matte)
// and a "bulge" height map (smoothed distance transform of the matte): its
// gradient gives a body normal, flat on the torso and turning at the
// silhouette, for wrap diffuse from the key light, a sky/ground fill, a
// rim where the key is behind the player, and light wrap at the edges.
// Added for the engine: a player-colour outline around the matte (it also
// hides matte noise), a paint layer inside the matte, a silhouette mode.

#import bevy_pbr::forward_io::VertexOutput
#import bevy_pbr::mesh_view_bindings::view

struct Params {
    key_dir: vec4<f32>,
    key_col: vec4<f32>,
    sky_col: vec4<f32>,
    ground_col: vec4<f32>,
    rim_col: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    out_dir: vec4<f32>,
    gain: vec4<f32>,
    texel: vec4<f32>,    // xy 1/size, z mode (1 cut-out, 2 silhouette), w normal strength
    wrap_col: vec4<f32>,
    outline: vec4<f32>,  // rgb player colour, w width (px)
};

@group(2) @binding(0) var<uniform> P: Params;
@group(2) @binding(1) var cut_tex: texture_2d<f32>;
@group(2) @binding(2) var cut_smp: sampler;
@group(2) @binding(3) var h_tex: texture_2d<f32>;
@group(2) @binding(4) var h_smp: sampler;
@group(2) @binding(5) var paint_tex: texture_2d<f32>;
@group(2) @binding(6) var paint_smp: sampler;

fn h(uv: vec2<f32>) -> f32 {
    return textureSample(h_tex, h_smp, uv).r;
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let c = textureSample(cut_tex, cut_smp, uv);
    let paint = textureSample(paint_tex, paint_smp, uv);
    let d = P.texel.xy * 3.0;
    let hx = h(uv + vec2<f32>(d.x, 0.0)) - h(uv - vec2<f32>(d.x, 0.0));
    let hy = h(uv + vec2<f32>(0.0, d.y)) - h(uv - vec2<f32>(0.0, d.y));
    let hc = h(uv);
    // The outline: the matte grown by the width, around the body.
    var grown = c.a;
    let o = P.texel.xy * P.outline.w;
    for (var i = 0; i < 8; i++) {
        let a = f32(i) * 0.785398;
        grown = max(grown, textureSampleLevel(cut_tex, cut_smp, uv + vec2<f32>(cos(a), sin(a)) * o, 0.0).a);
    }
    let body = smoothstep(0.2, 0.65, c.a);
    let ring = smoothstep(0.2, 0.6, grown) * (1.0 - body) * step(0.01, P.outline.w);
    if (body < 0.01 && ring < 0.01) {
        discard;
    }

    let k = P.texel.w;
    let nl = normalize(vec3<f32>(-hx * k, hy * k, 1.0));
    let n = normalize(P.right.xyz * nl.x + P.up.xyz * nl.y + P.out_dir.xyz * nl.z);
    let L = P.key_dir.xyz;
    let side = n - P.out_dir.xyz * dot(n, P.out_dir.xyz);
    let lside = L - P.out_dir.xyz * dot(L, P.out_dir.xyz);
    var rim_dir = 0.0;
    if (length(side) > 1e-3 && length(lside) > 1e-3) {
        rim_dir = max(dot(normalize(side), normalize(lside)), 0.0);
    }
    let behind = clamp(-dot(L, P.out_dir.xyz) + 0.35, 0.0, 1.0);
    let edge = pow(1.0 - clamp(nl.z, 0.0, 1.0), 3.0);

    var col: vec3<f32>;
    if (P.texel.z > 1.5) {
        // Silhouette: dark, with the rim.
        col = vec3<f32>(0.02, 0.02, 0.03) + P.rim_col.rgb * P.rim_col.w * edge * 1.5;
    } else {
        // De-light (the room's cast and exposure), paint over the clothes.
        var albedo = c.rgb * P.gain.rgb;
        albedo = mix(vec3<f32>(luma(albedo)), albedo, P.gain.w);
        albedo = mix(albedo, paint.rgb, paint.a);
        // Physical light (the scene's sun and ambient) times the view's
        // exposure, as Bevy's PBR does; a game's own colours as they are.
        let ex = select(1.0, view.exposure, P.key_col.w > 0.5);
        let wrap = 0.35;
        let key = max((dot(n, L) + wrap) / (1.0 + wrap), 0.0);
        let hemi = mix(P.ground_col.rgb, P.sky_col.rgb, n.y * 0.5 + 0.5) * ex;
        let contact = mix(0.55, 1.0, smoothstep(0.0, 0.45, in.world_position.y));
        col = albedo * (hemi * contact + P.key_col.rgb * ex * key);
        col += P.rim_col.rgb * P.rim_col.w * edge * (0.25 + 0.75 * rim_dir) * behind;
        let thin = (1.0 - smoothstep(0.02, 0.12, hc)) * (1.0 - smoothstep(0.6, 1.0, c.a) * 0.5);
        col = mix(col, col * 0.6 + P.wrap_col.rgb * ex, thin * P.wrap_col.w);
    }
    col = mix(col, P.outline.rgb * 1.6, ring);
    return vec4<f32>(col, max(body, ring));
}
