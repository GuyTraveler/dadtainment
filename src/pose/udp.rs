//! Desktop pose input over UDP: an external tracker can stream landmarks
//! here (the engine normally tracks the webcam itself, in pose/desktop).
//!
//! Packet: b"POSE", u8 version (1), u8 pose_count, then
//! `pose_count * 33 * [x, y, visibility]` little-endian f32 in normalized,
//! un-mirrored image coordinates.

use std::net::UdpSocket;

use bevy::log::{info, warn};

use super::{
    FLOATS_PER_LANDMARK, LANDMARK_COUNT, MAX_PLAYERS, PoseFrame, PoseSourceKind, submit_frame,
};

pub const PORT: u16 = 7878;
const HEADER: usize = 6;

/// `DAD_POSE_PORT` overrides the port (e.g. to play while renders run).
pub fn start_listener() {
    let port = std::env::var("DAD_POSE_PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(PORT);
    let socket = match UdpSocket::bind(("127.0.0.1", port)) {
        Ok(socket) => socket,
        Err(err) => {
            warn!("Webcam pose listener disabled: cannot bind UDP {port}: {err}");
            return;
        }
    };
    info!("Listening for webcam poses on UDP 127.0.0.1:{port}");
    std::thread::spawn(move || {
        let mut packet = vec![0u8; HEADER + MAX_PLAYERS * LANDMARK_COUNT * FLOATS_PER_LANDMARK * 4];
        loop {
            let Ok(len) = socket.recv(&mut packet) else {
                continue;
            };
            if let Some(frame) = parse(&packet[..len]) {
                submit_frame(frame);
            }
        }
    });
}

fn parse(packet: &[u8]) -> Option<PoseFrame> {
    if packet.len() < HEADER || &packet[..4] != b"POSE" || packet[4] != 1 {
        return None;
    }
    let pose_count = packet[5] as usize;
    let floats: Vec<f32> = packet[HEADER..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Some(PoseFrame::from_flat(
        &floats,
        pose_count,
        true,
        PoseSourceKind::Camera,
    ))
}
