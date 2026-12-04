// Foliage wind (the 3D tier's test): blades sway by a wind weight baked in
// vertex alpha (0 at the root, 1 at the tip), phased per instance.
// dad_param(0): x amplitude (m), y speed, z gust.
fn dad_vertex(v: DadVertex) -> DadVertexOut {
    var o = dad_vertex_default(v);
    let p = dad_param(0u);
    let ph = dot(v.instance_origin.xz, vec2<f32>(0.37, 0.71));
    let t = dad_time() * p.y + ph;
    let gust = 0.6 + 0.4 * sin(dad_time() * 0.7 + v.instance_origin.x * 0.2) * p.z;
    let w = v.color.a * v.color.a;
    o.world_position += vec3<f32>(sin(t), 0.0, cos(t * 0.8)) * p.x * w * gust;
    return o;
}

fn dad_fragment(f: DadFragment) -> vec4<f32> {
    var s = dad_surface(f);
    let tip = f.color.a;
    s.base_color = vec4<f32>(mix(f.color.rgb * 0.45, f.color.rgb * 1.15, tip), 1.0);
    s.roughness = 0.7;
    s.occlusion = mix(0.5, 1.0, tip);
    return dad_lit(s, f);
}
