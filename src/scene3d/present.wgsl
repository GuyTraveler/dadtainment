// The 3D tier's present pass: the reduced-resolution 3D scene to the TV
// in one fragment pass (no compute; GLES-safe). From the tech-upscale
// proof: Catmull-Rom (16 loads) with min/max deringing over the nearest
// 2x2 texels and luma-adaptive sharpening that backs off on strong edges.
// The game's colour grade and vignette are folded in (no extra pass).

#import bevy_sprite::mesh2d_vertex_output::VertexOutput

struct Present {
    src: vec4<f32>,    // w, h, 1/w, 1/h
    misc: vec4<f32>,   // x mode, y sharpness, z vignette, w softness
    lift: vec4<f32>,
    gamma: vec4<f32>,
    gain: vec4<f32>,   // w contrast
    tint: vec4<f32>,   // w saturation
};

@group(2) @binding(0) var<uniform> P: Present;
@group(2) @binding(1) var src_tex: texture_2d<f32>;
@group(2) @binding(2) var src_smp: sampler;

fn ld(p: vec2<i32>) -> vec3<f32> {
    let q = clamp(p, vec2<i32>(0), vec2<i32>(P.src.xy) - vec2<i32>(1));
    return textureLoad(src_tex, q, 0).rgb;
}

fn cr(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4<f32>(-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2);
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Snapdragon Game Super Resolution 1 (mode 2): Qualcomm's sgsr1_mobile.h
// (github.com/quic/snapdragon-gsr, Copyright (c) 2023-2025 Qualcomm
// Innovation Center, Inc., BSD-3-Clause), operation mode RGBA (green as
// luma), edge threshold 8/255, edge sharpness 2.0. It works in display
// space: the gathered greens and the bilinear colour are gamma-encoded
// here (the target is sRGB, sampled linear).
fn sgsr_lanczos2(x: f32) -> f32 {
    var wa = x - 4.0;
    let wb = x * wa - wa;
    wa = wa * wa;
    return wb * wa;
}

fn sgsr_weight(dx: f32, dy: f32, c: f32, spread: f32) -> vec2<f32> {
    let x = (dx * dx + dy * dy) * 0.55 + clamp(abs(c) * spread, 0.0, 1.0);
    let w = sgsr_lanczos2(x);
    return vec2<f32>(w, w * c);
}

fn sgsr_gather(uv: vec2<f32>) -> vec4<f32> {
    return pow(textureGather(1, src_tex, src_smp, uv), vec4<f32>(1.0 / 2.2));
}

// The upscaled colour, in display space.
fn sgsr(uv: vec2<f32>, bil: vec3<f32>) -> vec3<f32> {
    var color = pow(clamp(bil, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
    let texel = P.src.zw;
    let img = uv * P.src.xy + vec2<f32>(-0.5, 0.5);
    let pix = floor(img);
    var coord = pix * texel;
    let pl = img - pix;
    var left = sgsr_gather(coord);
    let edge_vote = abs(left.z - left.y) + abs(color.g - left.y) + abs(color.g - left.z);
    if (edge_vote > 8.0 / 255.0) {
        coord.x += texel.x;
        var right = sgsr_gather(coord + vec2<f32>(texel.x, 0.0));
        var ud = vec4<f32>(sgsr_gather(coord + vec2<f32>(0.0, -texel.y)).wz, sgsr_gather(coord + vec2<f32>(0.0, texel.y)).yx);
        let mean = (left.y + left.z + right.x + right.w) * 0.25;
        left = left - vec4<f32>(mean);
        right = right - vec4<f32>(mean);
        ud = ud - vec4<f32>(mean);
        let cw = color.g - mean;
        let sum = abs(left.x) + abs(left.y) + abs(left.z) + abs(left.w) + abs(right.x) + abs(right.y) + abs(right.z) + abs(right.w) + abs(ud.x) + abs(ud.y) + abs(ud.z) + abs(ud.w);
        let spread = 2.181818 / max(sum, 1e-6);
        var a = sgsr_weight(pl.x, pl.y + 1.0, ud.x, spread);
        a += sgsr_weight(pl.x - 1.0, pl.y + 1.0, ud.y, spread);
        a += sgsr_weight(pl.x - 1.0, pl.y - 2.0, ud.z, spread);
        a += sgsr_weight(pl.x, pl.y - 2.0, ud.w, spread);
        a += sgsr_weight(pl.x + 1.0, pl.y - 1.0, left.x, spread);
        a += sgsr_weight(pl.x, pl.y - 1.0, left.y, spread);
        a += sgsr_weight(pl.x, pl.y, left.z, spread);
        a += sgsr_weight(pl.x + 1.0, pl.y, left.w, spread);
        a += sgsr_weight(pl.x - 1.0, pl.y - 1.0, right.x, spread);
        a += sgsr_weight(pl.x - 2.0, pl.y - 1.0, right.y, spread);
        a += sgsr_weight(pl.x - 2.0, pl.y, right.z, spread);
        a += sgsr_weight(pl.x - 1.0, pl.y, right.w, spread);
        var y = a.y / a.x;
        let max_y = max(max(left.y, left.z), max(right.x, right.w));
        let min_y = min(min(left.y, left.z), min(right.x, right.w));
        y = clamp(2.0 * y, min_y, max_y);
        let delta = clamp(y - cw, -23.0 / 255.0, 23.0 / 255.0);
        color = clamp(color + vec3<f32>(delta), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return color;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let bil = textureSampleLevel(src_tex, src_smp, uv, 0.0).rgb;
    var col = bil;
    if (P.misc.x > 1.5) {
        // SGSR's result is display space; the grade below starts there.
        col = pow(sgsr(uv, bil), vec3<f32>(2.2));
    } else if (P.misc.x > 0.5) {
        let p = uv * P.src.xy - 0.5;
        let ip = vec2<i32>(floor(p));
        let f = p - floor(p);
        let wx = cr(f.x);
        let wy = cr(f.y);
        var acc = vec3<f32>(0.0);
        for (var j = 0; j < 4; j++) {
            var row = vec3<f32>(0.0);
            for (var i = 0; i < 4; i++) {
                row += ld(ip + vec2<i32>(i - 1, j - 1)) * wx[i];
            }
            acc += row * wy[j];
        }
        let a = ld(ip);
        let b = ld(ip + vec2<i32>(1, 0));
        let c = ld(ip + vec2<i32>(0, 1));
        let d = ld(ip + vec2<i32>(1, 1));
        let mn = min(min(a, b), min(c, d));
        let mx = max(max(a, b), max(c, d));
        acc = clamp(acc, mn, mx);
        let k = P.misc.y * (1.0 - smoothstep(0.05, 0.45, luma(mx) - luma(mn)));
        acc = acc + (acc - bil) * k;
        col = max(clamp(acc, mn * 0.9, mx * 1.1), vec3<f32>(0.0));
    }

    // Grade, in display space (the scene is already tone mapped).
    var g = pow(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
    g = g + P.lift.rgb * (1.0 - g);
    g = pow(max(g, vec3<f32>(0.0)), 1.0 / P.gamma.rgb);
    g = g * P.gain.rgb;
    g = (g - 0.5) * P.gain.w + 0.5;
    g = mix(vec3<f32>(luma(g)), g, P.tint.w);
    g = g * P.tint.rgb;
    // Vignette.
    let d = length((uv - 0.5) * vec2<f32>(1.0, 0.75)) * 1.4142;
    let v = 1.0 - P.misc.z * smoothstep(1.0 - P.misc.w, 1.0 + P.misc.w * 0.25, d);
    g = clamp(g * v, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(pow(g, vec3<f32>(2.2)), 1.0);
}
