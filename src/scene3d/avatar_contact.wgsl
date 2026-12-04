// A soft contact shadow under a player's feet.
#import bevy_pbr::forward_io::VertexOutput

@group(2) @binding(0) var<uniform> color: vec4<f32>;

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let d = length((in.uv - 0.5) * 2.0);
    let a = pow(clamp(1.0 - d, 0.0, 1.0), 1.6);
    return vec4<f32>(color.rgb, color.a * a);
}
