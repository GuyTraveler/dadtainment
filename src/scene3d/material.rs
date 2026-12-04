//! Game WGSL materials (op MATERIAL_SHADER, docs/SDK3D.md "WGSL material
//! contract").
//!
//! The game writes functions (`dad_fragment`, optionally `dad_vertex`);
//! the engine wraps them with the provided API, its own bindings and its
//! own entry points, so a game shader can't disagree with the pipeline
//! layout. Before a shader reaches the GPU, the game's text is checked by
//! naga against a stub of the exact same API: a shader that fails is
//! logged and reported, and its nodes draw with a plain default material.
//! Nothing a game writes can take the app down.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};

use bevy::ecs::system::SystemParamItem;
use bevy::ecs::system::lifetimeless::SRes;
use bevy::pbr::{MaterialPipeline, MaterialPipelineKey};
use bevy::prelude::*;
use bevy::render::mesh::MeshVertexBufferLayoutRef;
use bevy::render::render_resource::encase::UniformBuffer;
use bevy::render::render_resource::{
    AsBindGroup, AsBindGroupError, BindGroup, BindGroupLayout, BindGroupLayoutEntry, Buffer,
    CompareFunction, Face, OwnedBindingResource, PreparedBindGroup, RenderPipelineDescriptor,
    ShaderType, SpecializedMeshPipelineError, TextureViewId, UnpreparedBindGroup,
};
use bevy::render::renderer::{RenderDevice, RenderQueue};

/// Game shaders by index (append-only: an index names one shader text for
/// the life of the app, so cached pipelines can't pick up another's).
static SHADERS: RwLock<Vec<(u64, Handle<Shader>)>> = RwLock::new(Vec::new());

pub const MAX_PARAMS: usize = 16;

#[derive(ShaderType, Clone, Copy, Debug, Default)]
pub struct GameUniform {
    pub params: [Vec4; MAX_PARAMS],
    /// x: offset from Bevy's clock to the game's (dad_time), y: alpha
    /// cutoff (ALPHA_MASK).
    pub misc: Vec4,
}

/// A game material. Its GPU bind group is the derived `GameBinding`'s, but
/// prepared here (`AsBindGroup` below): when only the uniform changed (a
/// game's MATERIAL_PARAMS every frame), the material's uniform buffer is
/// written in place and its bind group kept, instead of a new buffer and
/// bind group per change (each a Vulkan allocation the frame's submit
/// then tracks and frees on the phone).
#[derive(Asset, TypePath, Clone, Debug)]
pub struct GameMaterial {
    pub u: GameUniform,
    pub t0: Option<Handle<Image>>,
    pub t1: Option<Handle<Image>>,
    pub t2: Option<Handle<Image>>,
    pub t3: Option<Handle<Image>>,
    pub shader: u32,
    /// op::MATF_* bits.
    pub flags: u8,
    pub alpha: AlphaMode,
    /// This material's own number (`next_serial`): its GPU objects' key.
    pub serial: u64,
}

/// The layout and bindings (derived; a material's first preparation and
/// any texture change go through it).
#[derive(AsBindGroup, Clone, Debug)]
#[bind_group_data(GameMatKey)]
pub struct GameBinding {
    #[uniform(0)]
    u: GameUniform,
    #[texture(1)]
    #[sampler(2)]
    t0: Option<Handle<Image>>,
    #[texture(3)]
    #[sampler(4)]
    t1: Option<Handle<Image>>,
    #[texture(5)]
    #[sampler(6)]
    t2: Option<Handle<Image>>,
    #[texture(7)]
    #[sampler(8)]
    t3: Option<Handle<Image>>,
    shader: u32,
    flags: u8,
}

impl GameMaterial {
    pub fn textures_mut(&mut self) -> [&mut Option<Handle<Image>>; 4] {
        [&mut self.t0, &mut self.t1, &mut self.t2, &mut self.t3]
    }

    fn binding(&self) -> GameBinding {
        GameBinding {
            u: self.u,
            t0: self.t0.clone(),
            t1: self.t1.clone(),
            t2: self.t2.clone(),
            t3: self.t3.clone(),
            shader: self.shader,
            flags: self.flags,
        }
    }
}

static SERIAL: AtomicU64 = AtomicU64::new(1);

/// A new material's number.
pub fn next_serial() -> u64 {
    SERIAL.fetch_add(1, Ordering::Relaxed)
}

/// Bumped when a game starts: the cache drops the last game's materials.
static GENERATION: AtomicU64 = AtomicU64::new(0);

pub fn new_generation() {
    GENERATION.fetch_add(1, Ordering::Relaxed);
}

/// A prepared material's GPU objects, by serial.
struct Prepared {
    /// The texture views its bind group holds.
    views: [Option<TextureViewId>; 4],
    buffer: Buffer,
    bindings: Vec<(u32, OwnedBindingResource)>,
    bind_group: BindGroup,
}

#[derive(Resource, Default)]
pub struct GameMatCache(Mutex<(u64, HashMap<u64, Prepared>)>);

fn copy(b: &OwnedBindingResource) -> OwnedBindingResource {
    match b {
        OwnedBindingResource::Buffer(x) => OwnedBindingResource::Buffer(x.clone()),
        OwnedBindingResource::TextureView(x) => OwnedBindingResource::TextureView(x.clone()),
        OwnedBindingResource::Sampler(x) => OwnedBindingResource::Sampler(x.clone()),
    }
}

fn with_key(m: &GameMaterial, p: PreparedBindGroup<GameMatKey>) -> PreparedBindGroup<GameMatKey> {
    PreparedBindGroup {
        bindings: p.bindings,
        bind_group: p.bind_group,
        data: GameMatKey::from(m),
    }
}

impl AsBindGroup for GameMaterial {
    type Data = GameMatKey;
    type Param = (
        <GameBinding as AsBindGroup>::Param,
        SRes<RenderQueue>,
        SRes<GameMatCache>,
    );

    fn as_bind_group(
        &self,
        layout: &BindGroupLayout,
        render_device: &RenderDevice,
        param: &mut SystemParamItem<'_, '_, Self::Param>,
    ) -> Result<PreparedBindGroup<Self::Data>, AsBindGroupError> {
        let (inner, queue, cache) = param;
        // The texture views the bind group would hold now (None: not on
        // the GPU yet; the derived path then asks to retry).
        let view = |t: &Option<Handle<Image>>| match t {
            Some(h) => inner.0.get(h).map(|g| g.texture_view.id()),
            None => Some(inner.1.d2.texture_view.id()),
        };
        let views = [
            view(&self.t0),
            view(&self.t1),
            view(&self.t2),
            view(&self.t3),
        ];
        let rebuild = crate::render_exp::RENDER_EXP.load(Ordering::Relaxed)
            & crate::render_exp::MATERIAL_REBUILD
            != 0;
        let ready = views.iter().all(Option::is_some) && !rebuild;
        let Ok(mut guard) = cache.0.lock() else {
            return self
                .binding()
                .as_bind_group(layout, render_device, inner)
                .map(|p| with_key(self, p));
        };
        let (generation, map) = &mut *guard;
        let now = GENERATION.load(Ordering::Relaxed);
        if *generation != now {
            *generation = now;
            map.clear();
        }
        if ready {
            if let Some(p) = map.get(&self.serial).filter(|p| p.views == views) {
                // Same textures: only the uniform changed. Written in place.
                let mut bytes = UniformBuffer::new(Vec::<u8>::new());
                if bytes.write(&self.u).is_ok() {
                    queue.write_buffer(&p.buffer, 0, bytes.as_ref());
                    let bindings = p.bindings.iter().map(|(i, b)| (*i, copy(b))).collect();
                    return Ok(PreparedBindGroup {
                        bindings,
                        bind_group: p.bind_group.clone(),
                        data: GameMatKey::from(self),
                    });
                }
            }
        }
        let prepared = self.binding().as_bind_group(layout, render_device, inner)?;
        let buffer = prepared.bindings.iter().find_map(|(i, b)| match b {
            OwnedBindingResource::Buffer(x) if *i == 0 => Some(x.clone()),
            _ => None,
        });
        match buffer {
            Some(buffer) if ready => {
                let bindings = prepared
                    .bindings
                    .iter()
                    .map(|(i, b)| (*i, copy(b)))
                    .collect();
                map.insert(
                    self.serial,
                    Prepared {
                        views,
                        buffer,
                        bindings,
                        bind_group: prepared.bind_group.clone(),
                    },
                );
            }
            _ => {
                map.remove(&self.serial);
            }
        }
        Ok(with_key(self, prepared))
    }

    fn unprepared_bind_group(
        &self,
        layout: &BindGroupLayout,
        render_device: &RenderDevice,
        param: &mut SystemParamItem<'_, '_, Self::Param>,
    ) -> Result<UnpreparedBindGroup<Self::Data>, AsBindGroupError> {
        let u = self
            .binding()
            .unprepared_bind_group(layout, render_device, &mut param.0)?;
        Ok(UnpreparedBindGroup {
            bindings: u.bindings,
            data: GameMatKey::from(self),
        })
    }

    fn bind_group_layout_entries(render_device: &RenderDevice) -> Vec<BindGroupLayoutEntry> {
        GameBinding::bind_group_layout_entries(render_device)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct GameMatKey {
    shader: u32,
    flags: u8,
}

impl From<&GameMaterial> for GameMatKey {
    fn from(m: &GameMaterial) -> Self {
        GameMatKey {
            shader: m.shader,
            flags: m.flags,
        }
    }
}

impl From<&GameBinding> for GameMatKey {
    fn from(m: &GameBinding) -> Self {
        GameMatKey {
            shader: m.shader,
            flags: m.flags,
        }
    }
}

use dadtainment_sdk::protocol::op;

impl Material for GameMaterial {
    fn alpha_mode(&self) -> AlphaMode {
        self.alpha
    }

    fn specialize(
        _: &MaterialPipeline<Self>,
        d: &mut RenderPipelineDescriptor,
        _: &MeshVertexBufferLayoutRef,
        key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        let k = key.bind_group_data;
        // Prepass and shadow pipelines keep Bevy's own shaders (the mesh
        // undisplaced); only the main pass runs the game's.
        let prepass = d.label.as_ref().is_some_and(|l| l.contains("prepass"));
        if !prepass {
            let shader = SHADERS
                .read()
                .ok()
                .and_then(|s| s.get(k.shader as usize).map(|s| s.1.clone()));
            if let Some(shader) = shader {
                d.vertex.shader = shader.clone();
                d.vertex.entry_point = "vertex".into();
                if let Some(f) = d.fragment.as_mut() {
                    f.shader = shader;
                    f.entry_point = "fragment".into();
                }
            }
            if let Some(ds) = d.depth_stencil.as_mut() {
                if k.flags & op::MATF_NO_DEPTH_WRITE != 0 {
                    ds.depth_write_enabled = false;
                }
                if k.flags & op::MATF_NO_DEPTH_TEST != 0 {
                    ds.depth_compare = CompareFunction::Always;
                    ds.depth_write_enabled = false;
                }
            }
            if k.flags & op::MATF_NO_FOG == 0 {
                for defs in [&mut d.vertex.shader_defs]
                    .into_iter()
                    .chain(d.fragment.as_mut().map(|f| &mut f.shader_defs))
                {
                    defs.push("DAD_FOG".into());
                }
            }
        }
        d.primitive.cull_mode = if k.flags & op::MATF_DOUBLE_SIDED != 0 {
            None
        } else {
            Some(Face::Back)
        };
        Ok(())
    }
}

/// Registers a checked game shader; returns its index, or the error text.
pub fn register(
    shaders: &mut Assets<Shader>,
    game_code: &str,
    vertex: bool,
) -> Result<u32, String> {
    check(game_code, vertex)?;
    let text = wrap(game_code, vertex);
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    text.hash(&mut h);
    let hash = h.finish();
    let mut reg = SHADERS
        .write()
        .map_err(|_| "shader registry poisoned".to_string())?;
    if let Some(i) = reg.iter().position(|s| s.0 == hash) {
        return Ok(i as u32);
    }
    let index = reg.len();
    let handle = shaders.add(Shader::from_wgsl(
        text,
        format!("dad_game_material_{index}.wgsl"),
    ));
    reg.push((hash, handle));
    Ok(index as u32)
}

/// The API game shaders get, as a stub with the real signatures (the
/// check below) — keep in step with PRELUDE (the test compares them).
const STUB: &str = include_str!("material_stub.wgsl");
/// The real API (Bevy PBR, fog, the view's depth).
const PRELUDE: &str = include_str!("material_prelude.wgsl");
const ENTRY: &str = include_str!("material_entry.wgsl");

/// naga parses and validates the game's code against the stub API, with
/// entry points that call what the contract says it defines.
pub fn check(game_code: &str, vertex: bool) -> Result<(), String> {
    if game_code.contains("#import")
        || game_code.contains("@group(")
        || game_code.contains("@binding(")
    {
        return Err(
            "game WGSL may not declare imports or bindings (the engine provides them)".into(),
        );
    }
    let mut src = String::with_capacity(STUB.len() + game_code.len() + 512);
    src.push_str(STUB);
    let offset = src.lines().count();
    src.push_str(game_code);
    src.push_str("\n@fragment fn dad_check_fragment() -> @location(0) vec4<f32> { var f: DadFragment; return dad_fragment(f); }\n");
    if vertex {
        src.push_str("@vertex fn dad_check_vertex() -> @builtin(position) vec4<f32> { var v: DadVertex; let o: DadVertexOut = dad_vertex(v); return vec4<f32>(o.world_position, 1.0); }\n");
    }
    let module = naga::front::wgsl::parse_str(&src).map_err(|e| {
        format!(
            "(game code starts at line {}) {}",
            offset + 1,
            e.emit_to_string(&src)
        )
    })?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .map_err(|e| {
        format!(
            "(game code starts at line {}) {}",
            offset + 1,
            e.emit_to_string(&src)
        )
    })?;
    Ok(())
}

fn wrap(game_code: &str, vertex: bool) -> String {
    let mut s = String::with_capacity(PRELUDE.len() + game_code.len() + ENTRY.len() + 64);
    s.push_str(PRELUDE);
    s.push_str("\n// ---- game code ----\n");
    s.push_str(game_code);
    s.push_str("\n// ---- engine entry points ----\n");
    if !vertex {
        s.push_str(
            "fn dad_vertex(v: DadVertex) -> DadVertexOut { return dad_vertex_default(v); }\n",
        );
    }
    s.push_str(ENTRY);
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn api(src: &str) -> Vec<String> {
        let mut v: Vec<String> = src
            .lines()
            .map(str::trim)
            .filter(|l| {
                (l.starts_with("fn dad_") || l.starts_with("struct Dad"))
                    && !l.starts_with("fn dad_check")
            })
            .map(|l| l.split('{').next().unwrap_or(l).trim().to_string())
            .collect();
        v.sort();
        v
    }

    #[test]
    fn stub_and_prelude_declare_the_same_api() {
        assert_eq!(api(STUB), api(PRELUDE));
    }

    #[test]
    fn good_shaders_pass_and_bad_ones_are_caught() {
        let good = "fn dad_fragment(f: DadFragment) -> vec4<f32> { var s = dad_surface(f); s.base_color = dad_tex0(f.uv) * dad_param(0u); return dad_lit(s, f); }";
        assert!(check(good, false).is_ok(), "{:?}", check(good, false));
        let wind = "fn dad_vertex(v: DadVertex) -> DadVertexOut { var o = dad_vertex_default(v); o.world_position.x += sin(dad_time()) * v.color.a; return o; }\n\
                    fn dad_fragment(f: DadFragment) -> vec4<f32> { return vec4<f32>(f.color.rgb * dad_noise3(f.world_position), 1.0); }";
        assert!(check(wind, true).is_ok(), "{:?}", check(wind, true));
        // Syntax error, wrong type, missing entry function, own bindings.
        assert!(
            check(
                "fn dad_fragment(f: DadFragment) -> vec4<f32> { return 1.0 }",
                false
            )
            .is_err()
        );
        assert!(
            check(
                "fn dad_fragment(f: DadFragment) -> vec4<f32> { return f.uv; }",
                false
            )
            .is_err()
        );
        assert!(check("fn other() {}", false).is_err());
        assert!(check(good, true).is_err());
        assert!(check("@group(2) @binding(0) var<uniform> x: vec4<f32>;\nfn dad_fragment(f: DadFragment) -> vec4<f32> { return x; }", false).is_err());
    }
}
