//! Packs the CC0 Quaternius characters into the game's compact avatar files.
//!
//! Input: the "Universal Base Characters [Standard]" glTF files (CC0 1.0,
//! quaternius.com; LICENSE-Quaternius-CC0.txt), as copied into
//! tools/avatar-gallery/assets/models. Output (bundled/avatar/):
//!
//!   male.dxav, female.dxav   skeleton + skinned body, brows and eyes
//!   hair_<style>.dxav        hairstyles, rigid on the head joint
//!   body_male.png, body_female.png, hair_1.png, hair_2.png   base colours, 512/256 px
//!
//! Only what the game uses is kept (positions, normals, one UV set, four
//! joint weights, a body group per vertex); colour sets, extra UV sets,
//! normal and roughness maps are dropped.
//!
//! .dxav (little endian):
//!   b"DXAV" u32 version=1
//!   u32 joints; per joint: u8 name_len, name, i16 parent, f32x3 translation,
//!       f32x4 rotation (xyzw), f32x3 scale, f32x16 inverse bind (column major)
//!   u32 vertices; per vertex: f32x3 position, f32x3 normal, f32x2 uv,
//!       u8x4 joints, u8x4 weights (sum 255), u8 group, u8 pad x3
//!   u32 indices; u16 each
//!
//! Groups (the body region a vertex belongs to, from its strongest joint):
//! 0 head/neck, 1 trunk, 2 arm, 3 leg, 4 hair/brows, 5 hand, 6 foot, 7 piece,
//! 8 eyes, 9 visor.
//!
//! usage: avatar-pack <models dir> <out dir>

mod resample;
mod tailor;

use serde_json::Value;
use std::path::Path;

const HAIR: [&str; 4] = ["Hair_Long", "Hair_Buns", "Hair_SimpleParted", "Hair_Buzzed"];

type Res<T> = Result<T, String>;

/// A glTF file and its (single) binary buffer.
struct Gltf {
    json: Value,
    blob: Vec<u8>,
}

impl Gltf {
    fn load(path: &Path) -> Res<Gltf> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let json: Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let uri = json["buffers"][0]["uri"].as_str().ok_or("no buffer uri")?;
        let bin = path.parent().unwrap_or(Path::new(".")).join(uri);
        let blob = std::fs::read(&bin).map_err(|e| format!("{}: {e}", bin.display()))?;
        Ok(Gltf { json, blob })
    }

    /// An accessor's items as f64 (exact for every component type), with
    /// its component count.
    fn acc(&self, i: &Value) -> Res<(Vec<f64>, usize)> {
        let a = &self.json["accessors"][i.as_u64().ok_or("bad accessor index")? as usize];
        let v =
            &self.json["bufferViews"][a["bufferView"].as_u64().ok_or("sparse accessor")? as usize];
        let comps = match a["type"].as_str() {
            Some("SCALAR") => 1,
            Some("VEC2") => 2,
            Some("VEC3") => 3,
            Some("VEC4") => 4,
            Some("MAT4") => 16,
            t => return Err(format!("accessor type {t:?}")),
        };
        let ctype = a["componentType"].as_u64().unwrap_or(0);
        let width = match ctype {
            5126 | 5125 => 4,
            5123 => 2,
            5121 => 1,
            t => return Err(format!("component type {t}")),
        };
        let start = (v["byteOffset"].as_u64().unwrap_or(0) + a["byteOffset"].as_u64().unwrap_or(0))
            as usize;
        let n = a["count"].as_u64().ok_or("no count")? as usize;
        let item = width * comps;
        let stride = match v["byteStride"].as_u64().unwrap_or(0) as usize {
            0 => item,
            s => s,
        };
        let mut out = Vec::with_capacity(n * comps);
        for row in 0..n {
            for c in 0..comps {
                let at = start + row * stride + c * width;
                let b = self
                    .blob
                    .get(at..at + width)
                    .ok_or("accessor out of the buffer")?;
                out.push(match ctype {
                    5126 => f32::from_le_bytes(b.try_into().unwrap()) as f64,
                    5125 => u32::from_le_bytes(b.try_into().unwrap()) as f64,
                    5123 => u16::from_le_bytes(b.try_into().unwrap()) as f64,
                    _ => b[0] as f64,
                });
            }
        }
        Ok((out, comps))
    }

    fn mesh_nodes(&self) -> impl Iterator<Item = &Value> {
        self.json["nodes"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|n| n.get("mesh").is_some())
    }

    fn primitives(&self, node: &Value) -> impl Iterator<Item = &Value> {
        let mesh = &self.json["meshes"][node["mesh"].as_u64().unwrap_or(0) as usize];
        mesh["primitives"].as_array().into_iter().flatten()
    }
}

fn f32s<const N: usize>(v: &[f64]) -> Vec<[f32; N]> {
    v.chunks(N)
        .map(|c| std::array::from_fn(|i| c[i] as f32))
        .collect()
}

#[derive(Default)]
pub struct Verts {
    pub pos: Vec<[f32; 3]>,
    pub nrm: Vec<[f32; 3]>,
    pub uv: Vec<[f32; 2]>,
    pub ji: Vec<[u8; 4]>,
    pub jw: Vec<[u8; 4]>,
    pub grp: Vec<u8>,
}

impl Verts {
    fn extend(&mut self, o: Verts) {
        self.pos.extend(o.pos);
        self.nrm.extend(o.nrm);
        self.uv.extend(o.uv);
        self.ji.extend(o.ji);
        self.jw.extend(o.jw);
        self.grp.extend(o.grp);
    }
}

struct Joint {
    name: String,
    parent: i16,
    t: Vec<f64>,
    r: Vec<f64>,
    s: Vec<f64>,
    inv: Vec<f64>,
}

fn group_of(name: &str) -> u8 {
    let starts = |ps: &[&str]| ps.iter().any(|p| name.starts_with(p));
    if starts(&["Head", "neck"]) {
        0
    } else if starts(&["spine", "pelvis", "clavicle"]) || name == "root" {
        1
    } else if starts(&["upperarm", "lowerarm"]) {
        2
    } else if starts(&["thigh", "calf"]) {
        3
    } else if starts(&["hand", "index", "middle", "ring", "pinky", "thumb"]) {
        5
    } else if starts(&["foot", "ball"]) {
        6
    } else {
        1
    }
}

/// The first index of the largest value.
fn argmax<T: PartialOrd + Copy>(v: &[T]) -> usize {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

/// Four weights to bytes summing to 255 (the strongest takes the rest).
fn quantise_weights(w: [f32; 4]) -> [u8; 4] {
    let w = w.map(|x| x.max(0.0));
    let sum = ((w[0] + w[1]) + w[2]) + w[3];
    let d = sum.max(1e-6);
    let mut q = w.map(|x| ((x / d) * 255.0).round_ties_even() as i32);
    let top = argmax(&q);
    q[top] += 255 - q.iter().sum::<i32>();
    q.map(|x| x as u8)
}

fn floats(v: Option<&Value>, default: &[f64]) -> Vec<f64> {
    match v.and_then(Value::as_array) {
        Some(a) => a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect(),
        None => default.to_vec(),
    }
}

fn write(path: &Path, joints: &[Joint], v: &Verts, indices: &[u32]) -> Res<usize> {
    let mut out = b"DXAV".to_vec();
    let f = |out: &mut Vec<u8>, xs: &[f64]| {
        xs.iter()
            .for_each(|x| out.extend((*x as f32).to_le_bytes()))
    };
    out.extend(1u32.to_le_bytes());
    out.extend((joints.len() as u32).to_le_bytes());
    for j in joints {
        out.push(j.name.len() as u8);
        out.extend(j.name.as_bytes());
        out.extend(j.parent.to_le_bytes());
        f(&mut out, &j.t);
        f(&mut out, &j.r);
        f(&mut out, &j.s);
        f(&mut out, &j.inv);
    }
    out.extend((v.pos.len() as u32).to_le_bytes());
    for i in 0..v.pos.len() {
        for x in v.pos[i].iter().chain(&v.nrm[i]).chain(&v.uv[i]) {
            out.extend(x.to_le_bytes());
        }
        out.extend(v.ji[i]);
        out.extend(v.jw[i]);
        out.extend([v.grp[i], 0, 0, 0]);
    }
    out.extend((indices.len() as u32).to_le_bytes());
    for &i in indices {
        let i =
            u16::try_from(i).map_err(|_| format!("{}: index {i} over 65535", path.display()))?;
        out.extend(i.to_le_bytes());
    }
    std::fs::write(path, &out).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(out.len())
}

fn character(src: &Path, out: &Path) -> Res<(usize, usize, Vec<String>)> {
    let g = Gltf::load(src)?;
    let skin = &g.json["skins"][0];
    let jnodes: Vec<u64> = skin["joints"]
        .as_array()
        .ok_or("no skin joints")?
        .iter()
        .filter_map(Value::as_u64)
        .collect();
    let (inv, _) = g.acc(&skin["inverseBindMatrices"])?;
    let nodes = g.json["nodes"].as_array().ok_or("no nodes")?;
    let mut parent_of = std::collections::HashMap::new();
    for (i, n) in nodes.iter().enumerate() {
        for c in n["children"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_u64)
        {
            parent_of.insert(c, i as u64);
        }
    }
    let mut joints = Vec::new();
    for (k, &node_i) in jnodes.iter().enumerate() {
        let n = &nodes[node_i as usize];
        let parent = parent_of
            .get(&node_i)
            .and_then(|p| jnodes.iter().position(|j| j == p))
            .map_or(-1, |p| p as i16);
        joints.push(Joint {
            name: n["name"].as_str().unwrap_or("").to_string(),
            parent,
            t: floats(n.get("translation"), &[0.0, 0.0, 0.0]),
            r: floats(n.get("rotation"), &[0.0, 0.0, 0.0, 1.0]),
            s: floats(n.get("scale"), &[1.0, 1.0, 1.0]),
            inv: inv[k * 16..k * 16 + 16].to_vec(),
        });
    }
    let names: Vec<String> = joints.iter().map(|j| j.name.clone()).collect();
    let groups_by_joint: Vec<u8> = names.iter().map(|n| group_of(n)).collect();

    let mut v = Verts::default();
    let mut idx: Vec<u32> = Vec::new();
    for node in g.mesh_nodes() {
        let kind = node["name"].as_str().unwrap_or("");
        for prim in g.primitives(node) {
            let a = &prim["attributes"];
            let pos = f32s::<3>(&g.acc(&a["POSITION"])?.0);
            let base = v.pos.len() as u32;
            let ji: Vec<[u8; 4]> = g
                .acc(&a["JOINTS_0"])?
                .0
                .chunks(4)
                .map(|c| c.map_or_u8())
                .collect();
            let jw = f32s::<4>(&g.acc(&a["WEIGHTS_0"])?.0);
            let grp: Vec<u8> = match kind {
                "Eyes" => vec![8; pos.len()],
                "Eyebrows" => vec![4; pos.len()],
                _ => (0..pos.len())
                    .map(|i| groups_by_joint[ji[i][argmax(&jw[i])] as usize])
                    .collect(),
            };
            idx.extend(
                g.acc(&prim["indices"])?
                    .0
                    .iter()
                    .map(|&i| (i as u32 + base) & 0xffff),
            );
            v.extend(Verts {
                nrm: f32s::<3>(&g.acc(&a["NORMAL"])?.0),
                uv: f32s::<2>(&g.acc(&a["TEXCOORD_0"])?.0),
                jw: jw.iter().map(|w| quantise_weights(*w)).collect(),
                ji,
                grp,
                pos,
            });
        }
    }
    // Clothes (the body only: not the brows or eyes). The waist and the
    // short-sleeve line as the game's shader draws them (avatar3d).
    let head = names
        .iter()
        .position(|n| n == "Head")
        .ok_or("no Head joint")?;
    let top = v.pos.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
    let waist = 0.97f32 * (top / 1.81f32);
    let mut arm: Vec<f32> = (0..v.pos.len())
        .filter(|&i| v.grp[i] == 2)
        .map(|i| v.pos[i][0].abs())
        .collect();
    let sleeve = if arm.is_empty() {
        0.35
    } else {
        tailor::percentile(&mut arm, 30.0)
    };
    tailor::tailor_all(&mut v, &idx, waist, sleeve);
    let (lo, hi) = (0..v.pos.len()).filter(|&i| v.grp[i] == 8).fold(
        ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]),
        |(lo, hi), i| {
            (
                std::array::from_fn(|c| lo[c].min(v.pos[i][c])),
                std::array::from_fn(|c| hi[c].max(v.pos[i][c])),
            )
        },
    );
    let (visor, vi) = tailor::visor(lo, hi, head as u8, v.pos.len() as u32);
    v.extend(visor);
    idx.extend(vi);
    let size = write(out, &joints, &v, &idx)?;
    Ok((size, v.pos.len(), names))
}

trait ToU8x4 {
    fn map_or_u8(&self) -> [u8; 4];
}

impl ToU8x4 for [f64] {
    /// Joint indices as bytes (wrapping, like a cast).
    fn map_or_u8(&self) -> [u8; 4] {
        std::array::from_fn(|i| self[i] as u32 as u8)
    }
}

fn hair(src: &Path, head: u8, out: &Path) -> Res<(usize, usize)> {
    let g = Gltf::load(src)?;
    let mut v = Verts::default();
    let mut idx = Vec::new();
    for node in g.mesh_nodes() {
        for prim in g.primitives(node) {
            let a = &prim["attributes"];
            let pos = f32s::<3>(&g.acc(&a["POSITION"])?.0);
            let n = pos.len();
            let base = v.pos.len() as u32;
            idx.extend(
                g.acc(&prim["indices"])?
                    .0
                    .iter()
                    .map(|&i| (i as u32 + base) & 0xffff),
            );
            v.extend(Verts {
                pos,
                nrm: f32s::<3>(&g.acc(&a["NORMAL"])?.0),
                uv: f32s::<2>(&g.acc(&a["TEXCOORD_0"])?.0),
                ji: vec![[head, 0, 0, 0]; n],
                jw: vec![[255, 0, 0, 0]; n],
                grp: vec![4; n],
            });
        }
    }
    Ok((write(out, &[], &v, &idx)?, v.pos.len()))
}

fn texture(src: &Path, out: &Path, size: usize) -> Res<usize> {
    let file = std::fs::File::open(src).map_err(|e| format!("{}: {e}", src.display()))?;
    let mut dec = png::Decoder::new(std::io::BufReader::new(file));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = dec
        .read_info()
        .map_err(|e| format!("{}: {e}", src.display()))?;
    let mut buf = vec![0; reader.output_buffer_size().ok_or("image too large")?];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| format!("{}: {e}", src.display()))?;
    let (w, h) = (info.width as usize, info.height as usize);
    let channels = info.color_type.samples();
    let rgb: Vec<u8> = buf[..w * h * channels]
        .chunks(channels)
        .flat_map(|p| {
            if channels < 3 {
                [p[0]; 3]
            } else {
                [p[0], p[1], p[2]]
            }
        })
        .collect();
    let small = resample::resize(&rgb, w, h, size, size);
    let mut bytes = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut bytes, size as u32, size as u32);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_compression(png::Compression::High);
        let mut wr = enc.write_header().map_err(|e| e.to_string())?;
        wr.write_image_data(&small).map_err(|e| e.to_string())?;
    }
    std::fs::write(out, &bytes).map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(bytes.len())
}

fn run(models: &Path, out: &Path) -> Res<()> {
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let kb = |b: usize| b as f64 / 1024.0;
    let mut total = 0;
    let mut heads = Vec::new();
    for (who, f) in [
        ("male", "Superhero_Male_FullBody.gltf"),
        ("female", "Superhero_Female_FullBody.gltf"),
    ] {
        let (size, n, names) = character(&models.join(f), &out.join(format!("{who}.dxav")))?;
        heads.push(names.iter().position(|n| n == "Head").unwrap());
        println!(
            "{who}.dxav: {n} vertices, {} joints, {:.0} KB",
            names.len(),
            kb(size)
        );
        total += size;
    }
    if heads[0] != heads[1] {
        return Err("hairstyles assume the same head joint".into());
    }
    for h in HAIR {
        let name = format!("hair_{}.dxav", h[5..].to_lowercase());
        let (size, n) = hair(
            &models.join(format!("{h}.gltf")),
            heads[0] as u8,
            &out.join(&name),
        )?;
        println!("{name}: {n} vertices, {:.0} KB", kb(size));
        total += size;
    }
    for (name, src, size) in [
        ("body_male.png", "T_Superhero_Male_Dark.png", 512),
        (
            "body_female.png",
            "T_Superhero_Female_Dark_BaseColor.png",
            512,
        ),
        ("hair_1.png", "T_Hair_1_BaseColor.png", 256),
        ("hair_2.png", "T_Hair_2_BaseColor.png", 256),
    ] {
        let b = texture(&models.join(src), &out.join(name), size)?;
        println!("{name}: {:.0} KB", kb(b));
        total += b;
    }
    println!("total {:.0} KB", kb(total));
    Ok(())
}

fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.as_slice() {
        [models, out] => run(Path::new(models), Path::new(out)),
        _ => Err("usage: avatar-pack <models dir> <out dir>".into()),
    };
    match result {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("avatar-pack: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_sum_to_255() {
        for w in [
            [0.5, 0.25, 0.25, 0.0],
            [0.333, 0.333, 0.334, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.1, 0.1, 0.1, 0.1],
        ] {
            let q = quantise_weights(w);
            assert_eq!(q.iter().map(|&x| x as u32).sum::<u32>(), 255, "{w:?}");
        }
        assert_eq!(quantise_weights([0.0; 4]), [255, 0, 0, 0]);
    }

    #[test]
    fn joint_names_map_to_body_groups() {
        assert_eq!(group_of("Head"), 0);
        assert_eq!(group_of("upperarm_l"), 2);
        assert_eq!(group_of("calf_r"), 3);
        assert_eq!(group_of("thumb_01_l"), 5);
        assert_eq!(group_of("ball_r"), 6);
        assert_eq!(group_of("Armature"), 1);
    }
}
