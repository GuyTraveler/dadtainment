// The engine's entry points for a game material (after the game's code).

struct DADVertexIn {
    @builtin(instance_index) instance_index: u32,
    @builtin(vertex_index) vertex_index: u32,
    @location(0) position: vec3<f32>,
#ifdef VERTEX_NORMALS
    @location(1) normal: vec3<f32>,
#endif
#ifdef VERTEX_UVS_A
    @location(2) uv: vec2<f32>,
#endif
#ifdef VERTEX_UVS_B
    @location(3) uv_b: vec2<f32>,
#endif
#ifdef VERTEX_COLORS
    @location(5) color: vec4<f32>,
#endif
};

struct DADVaryings {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) uv1: vec2<f32>,
    @location(4) color: vec4<f32>,
    @location(5) @interpolate(flat) instance_index: u32,
};

@vertex
fn vertex(vin: DADVertexIn) -> DADVaryings {
    dadi_instance = vin.instance_index;
    dadi_world_from_local = mesh_functions::get_world_from_local(vin.instance_index);
    var v: DadVertex;
    v.position = vin.position;
#ifdef VERTEX_NORMALS
    v.normal = vin.normal;
#else
    v.normal = vec3<f32>(0.0, 1.0, 0.0);
#endif
#ifdef VERTEX_UVS_A
    v.uv = vin.uv;
#endif
#ifdef VERTEX_UVS_B
    v.uv1 = vin.uv_b;
#endif
#ifdef VERTEX_COLORS
    v.color = vin.color;
#else
    v.color = vec4<f32>(1.0);
#endif
    v.instance_origin = dadi_world_from_local[3].xyz;
    v.vertex_index = vin.vertex_index;
    let o = dad_vertex(v);
    var out: DADVaryings;
    out.position = view_transformations::position_world_to_clip(o.world_position);
    out.world_position = o.world_position;
    out.world_normal = o.world_normal;
    out.uv = o.uv;
    out.uv1 = o.uv1;
    out.color = o.color;
    out.instance_index = vin.instance_index;
    return out;
}

@fragment
fn fragment(in: DADVaryings, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    dadi_instance = in.instance_index;
    dadi_mesh_flags = mesh_bindings::mesh[in.instance_index].flags;
    var f: DadFragment;
    f.world_position = in.world_position;
    var n = normalize(in.world_normal);
    if (!is_front) {
        n = -n;
    }
    f.world_normal = n;
    f.uv = in.uv;
    f.uv1 = in.uv1;
    f.color = in.color;
    f.frag_coord = in.position;
    let vp = mesh_view_bindings::view.viewport;
    f.screen_uv = (in.position.xy - vp.xy) / vp.zw;
    f.view_dir = normalize(mesh_view_bindings::view.world_position - in.world_position);
    f.front_facing = is_front;
    var c = dad_fragment(f);
    // ALPHA_MASK: cut out below the cutoff.
    if (dadi_material.misc.z > 0.5 && c.a < dadi_material.misc.y) {
        discard;
    }
#ifdef DAD_FOG
    c = dad_fog(c, in.world_position);
#endif
    return c;
}
