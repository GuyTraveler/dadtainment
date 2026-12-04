//! The avatar files (bundled/avatar, made by tools/avatar-pack from
//! the CC0 Quaternius characters): a skeleton, and skinned meshes with a
//! body group per vertex.

use bevy::asset::RenderAssetUsages;
use bevy::prelude::*;
use bevy::render::mesh::{Indices, PrimitiveTopology};

pub struct Joint {
    pub name: String,
    pub parent: Option<usize>,
    /// Rest transform relative to the parent.
    pub rest: Transform,
    /// Model space to the joint's space at rest.
    pub inverse_bind: Mat4,
}

pub struct Skeleton {
    pub joints: Vec<Joint>,
    /// Model-space rest transforms (forward kinematics of `rest`).
    pub rest_global: Vec<Mat4>,
}

impl Skeleton {
    pub fn find(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|j| j.name == name)
    }

    /// A joint's rest position in model space.
    pub fn rest_pos(&self, i: usize) -> Vec3 {
        self.rest_global[i].w_axis.truncate()
    }
}

pub struct Vertices {
    pub pos: Vec<[f32; 3]>,
    pub nrm: Vec<[f32; 3]>,
    pub uv: Vec<[f32; 2]>,
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
    pub group: Vec<u8>,
    pub indices: Vec<u16>,
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let s = &self.b[self.at..self.at + n];
        self.at += n;
        s
    }
    fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }
    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.take(2).try_into().unwrap())
    }
    fn i16(&mut self) -> i16 {
        i16::from_le_bytes(self.take(2).try_into().unwrap())
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn f32(&mut self) -> f32 {
        f32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn f32s<const N: usize>(&mut self) -> [f32; N] {
        std::array::from_fn(|_| self.f32())
    }
}

/// Reads a .dxav file: its skeleton (may be empty) and vertices.
pub fn read(bytes: &[u8]) -> (Skeleton, Vertices) {
    let mut r = Reader { b: bytes, at: 0 };
    assert_eq!(r.take(4), b"DXAV", "not an avatar file");
    let _version = r.u32();
    let n = r.u32() as usize;
    let mut joints = Vec::with_capacity(n);
    for _ in 0..n {
        let len = r.u8() as usize;
        let name = String::from_utf8_lossy(r.take(len)).into_owned();
        let parent = r.i16();
        let t = Vec3::from(r.f32s::<3>());
        let q = Quat::from_array(r.f32s::<4>());
        let s = Vec3::from(r.f32s::<3>());
        let inverse_bind = Mat4::from_cols_array(&r.f32s::<16>());
        joints.push(Joint {
            name,
            parent: (parent >= 0).then_some(parent as usize),
            rest: Transform {
                translation: t,
                rotation: q,
                scale: s,
            },
            inverse_bind,
        });
    }
    let mut rest_global = vec![Mat4::IDENTITY; n];
    let mut done = vec![false; n];
    fn fk(i: usize, joints: &[Joint], out: &mut [Mat4], done: &mut [bool]) -> Mat4 {
        if done[i] {
            return out[i];
        }
        let local = joints[i].rest.compute_matrix();
        let m = match joints[i].parent {
            Some(p) => fk(p, joints, out, done) * local,
            None => local,
        };
        out[i] = m;
        done[i] = true;
        m
    }
    for i in 0..n {
        fk(i, &joints, &mut rest_global, &mut done);
    }
    let v = r.u32() as usize;
    let mut verts = Vertices {
        pos: Vec::with_capacity(v),
        nrm: Vec::with_capacity(v),
        uv: Vec::with_capacity(v),
        joints: Vec::with_capacity(v),
        weights: Vec::with_capacity(v),
        group: Vec::with_capacity(v),
        indices: Vec::new(),
    };
    for _ in 0..v {
        verts.pos.push(r.f32s::<3>());
        verts.nrm.push(r.f32s::<3>());
        verts.uv.push(r.f32s::<2>());
        let j = r.take(4);
        verts
            .joints
            .push([j[0] as u16, j[1] as u16, j[2] as u16, j[3] as u16]);
        let w = r.take(4);
        verts
            .weights
            .push([w[0], w[1], w[2], w[3]].map(|x| x as f32 / 255.0));
        verts.group.push(r.u8());
        r.take(3);
    }
    let ni = r.u32() as usize;
    verts.indices = (0..ni).map(|_| r.u16()).collect();
    (
        Skeleton {
            joints,
            rest_global,
        },
        verts,
    )
}

impl Vertices {
    /// A mesh for the avatar material: the group rides in the colour's red
    /// channel (group / 8).
    pub fn mesh(&self) -> Mesh {
        let colours: Vec<[f32; 4]> = self
            .group
            .iter()
            .map(|&g| [g as f32 / 8.0, 0.0, 0.0, 1.0])
            .collect();
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::RENDER_WORLD,
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.pos.clone())
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.nrm.clone())
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, self.uv.clone())
        .with_inserted_attribute(
            Mesh::ATTRIBUTE_JOINT_INDEX,
            bevy::render::mesh::VertexAttributeValues::Uint16x4(self.joints.clone()),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT, self.weights.clone())
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colours)
        .with_inserted_indices(Indices::U16(self.indices.clone()))
    }

    /// Mean position of the vertices in a group (e.g. the eyes).
    pub fn centre_of(&self, group: u8) -> Option<Vec3> {
        let (sum, n) = self
            .pos
            .iter()
            .zip(&self.group)
            .filter(|(_, g)| **g == group)
            .fold((Vec3::ZERO, 0), |(s, n), (p, _)| {
                (s + Vec3::from(*p), n + 1)
            });
        (n > 0).then(|| sum / n as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_bundled_characters() {
        for bytes in [
            &include_bytes!("../../bundled/avatar/male.dxav")[..],
            &include_bytes!("../../bundled/avatar/female.dxav")[..],
        ] {
            let (skel, v) = read(bytes);
            assert_eq!(skel.joints.len(), 65);
            for name in [
                "pelvis",
                "spine_03",
                "Head",
                "upperarm_l",
                "lowerarm_r",
                "hand_l",
                "thigh_r",
                "calf_l",
                "foot_r",
            ] {
                assert!(skel.find(name).is_some(), "{name}");
            }
            assert!(v.pos.len() > 8000 && v.indices.len() % 3 == 0);
            // Standing: the head above the pelvis above the feet, ~1.7-1.85 m.
            let y = |n: &str| skel.rest_pos(skel.find(n).unwrap()).y;
            assert!(y("Head") > y("pelvis") && y("pelvis") > y("foot_l"));
            assert!(v.centre_of(8).is_some());
            // Every vertex's joint exists and its weights sum to ~1.
            for (j, w) in v.joints.iter().zip(&v.weights) {
                assert!(j.iter().all(|&j| (j as usize) < skel.joints.len()));
                assert!((w.iter().sum::<f32>() - 1.0).abs() < 0.02);
            }
            // Inverse binds undo the rest pose.
            for (i, joint) in skel.joints.iter().enumerate() {
                let m = skel.rest_global[i] * joint.inverse_bind;
                assert!(m.abs_diff_eq(Mat4::IDENTITY, 1e-3), "{}", joint.name);
            }
        }
    }
}
