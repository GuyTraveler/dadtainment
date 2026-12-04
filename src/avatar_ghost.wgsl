// A 2D avatar seen from behind (a game's behind-the-player view): its own
// colours, see-through by a fine screen-door pattern, so the game in front
// of the player shows through them. Drawn opaque, like avatar_grey.wgsl:
// every piece drops the same pixels, so overlapping pieces never stack up
// darker. Lighter than the grey "not ready" look (more shows through), and
// in colour, so the two never read alike. The same, sparser, draws a
// player faint (waiting for their turn, AvatarDim).

#import bevy_sprite::mesh2d_vertex_output::VertexOutput

// x: pixels kept of every 16 (the rest show the scene behind): 7 from
// behind, 3 faint.
@group(2) @binding(0) var<uniform> params: vec4<f32>;

// The 4x4 ordered-dither rank of a pixel (0..15).
fn bayer4(p: vec2<f32>) -> u32 {
    let x = u32(p.x) & 3u;
    let y = u32(p.y) & 3u;
    let xy = x ^ y;
    return ((xy & 1u) << 3u) | ((y & 1u) << 2u) | (xy & 2u) | ((y >> 1u) & 1u);
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    if bayer4(in.position.xy) >= u32(params.x + 0.5) {
        discard;
    }
#ifdef VERTEX_COLORS
    let c = in.color;
#else
    let c = vec4<f32>(1.0);
#endif
    if c.a < 0.3 {
        discard;
    }
    return vec4<f32>(c.rgb, 1.0);
}
