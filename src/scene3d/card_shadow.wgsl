// Shadow of a player cut-out on the ground. The quad is the billboard projected onto
// the ground along the key light (an affine map, so its UVs are exact). The matte is
// blurred more the further the shadow lies from the feet (contact-hardening), and a
// dark contact pool is added right under the feet.

#import bevy_pbr::forward_io::VertexOutput

struct ShadowParams {
    col: vec4<f32>,    // rgb shadow tint, w opacity
    texel: vec4<f32>,  // xy 1/size, z max blur (texels), w contact strength
};

@group(2) @binding(0) var<uniform> S: ShadowParams;
@group(2) @binding(1) var cut_tex: texture_2d<f32>;
@group(2) @binding(2) var cut_smp: sampler;

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let uv = in.uv;
    // uv.y = 1 at the feet, 0 at the projected head.
    let far = 1.0 - uv.y;
    let r = S.texel.xy * mix(1.5, S.texel.z, far);
    var a = 0.0;
    var wsum = 0.0;
    for (var j = -2; j <= 2; j++) {
        for (var i = -2; i <= 2; i++) {
            let w = exp(-f32(i * i + j * j) * 0.35);
            a += textureSampleLevel(cut_tex, cut_smp, uv + vec2<f32>(f32(i), f32(j)) * r, 0.0).a * w;
            wsum += w;
        }
    }
    a = a / wsum;
    let fade = mix(1.0, 0.55, smoothstep(0.0, 1.0, far));
    // Contact pool: strongest in the last few percent of the quad, near the feet.
    let contact = smoothstep(0.86, 1.0, uv.y) * S.texel.w;
    let o = clamp(a * S.col.w * fade + contact * a * 0.6, 0.0, 0.95);
    return vec4<f32>(S.col.rgb, o);
}
