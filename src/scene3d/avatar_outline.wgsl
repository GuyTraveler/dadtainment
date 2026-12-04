// The 3D avatar's outline: the skinned body pushed out along its normals,
// front faces culled, in the player's colour (an inverted hull). With a
// width of 0 it draws nothing but still casts the body's shadow (the
// translucent body itself casts none).
#import bevy_pbr::{
    mesh_functions,
    skinning,
    forward_io::Vertex,
    view_transformations::position_world_to_clip,
}

struct Outline {
    color: vec4<f32>,
    misc: vec4<f32>,
};

@group(2) @binding(0) var<uniform> U: Outline;

struct Out {
    @builtin(position) position: vec4<f32>,
};

@vertex
fn vertex(v: Vertex) -> Out {
#ifdef SKINNED
    let m = skinning::skin_model(v.joint_indices, v.joint_weights);
    let n = skinning::skin_normals(m, v.normal);
#else
    let m = mesh_functions::get_world_from_local(v.instance_index);
    let n = mesh_functions::mesh_normal_local_to_world(v.normal, v.instance_index);
#endif
    // The avatars (avatar2/) carry each vertex's outline scale in uv.x (0
    // on the face's details); a mesh without UVs gets the full width.
    var k = 1.0;
#ifdef VERTEX_UVS_A
    k = v.uv.x;
#endif
    let wp = (m * vec4<f32>(v.position, 1.0)).xyz + normalize(n) * U.misc.x * k;
    var o: Out;
    o.position = position_world_to_clip(wp);
    return o;
}

@fragment
fn fragment() -> @location(0) vec4<f32> {
    if (U.misc.x <= 0.0) {
        discard;
    }
    return U.color;
}
