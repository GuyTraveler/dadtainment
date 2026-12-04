// A 2D avatar of someone not playing yet (not joined, or not ready): its
// own shading in grey, see-through by a fine screen-door pattern. Drawn
// opaque, so every piece drops the same pixels: overlapping pieces never
// stack up darker, and the background shows through evenly.

#import bevy_sprite::mesh2d_vertex_output::VertexOutput

// Pixels kept of every 16 (the rest show the scene behind).
const KEEP: u32 = 11u;

// The 4x4 ordered-dither rank of a pixel (0..15).
fn bayer4(p: vec2<f32>) -> u32 {
    let x = u32(p.x) & 3u;
    let y = u32(p.y) & 3u;
    let xy = x ^ y;
    return ((xy & 1u) << 3u) | ((y & 1u) << 2u) | (xy & 2u) | ((y >> 1u) & 1u);
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    if bayer4(in.position.xy) >= KEEP {
        discard;
    }
#ifdef VERTEX_COLORS
    let c = in.color;
#else
    let c = vec4<f32>(1.0);
#endif
    // Faint parts (glows, halos) are left out.
    if c.a < 0.3 {
        discard;
    }
    // (Linear colour: a mid to light grey on screen.)
    let g = 0.2 + 0.5 * clamp(dot(c.rgb, vec3<f32>(0.299, 0.587, 0.114)), 0.0, 1.0);
    return vec4<f32>(g * 0.96, g * 0.98, g * 1.04, 1.0);
}
