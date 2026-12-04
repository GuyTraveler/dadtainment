//! The players' own music, decoded by the phone (the Rust port of
//! MusicImport.decode): the first audio track of any file the phone plays
//! (MP3, AAC, FLAC, Ogg, ...) through the NDK media codecs, mixed to mono
//! 16-bit and written as a WAV (at most `max_seconds`). The system file
//! picker and the title stay in Java (MusicImport.java), which hands over
//! an open file descriptor.
//!
//! The mixdown repeats Java's float arithmetic and rounding exactly, so a
//! file gives the same WAV either way (and the chart engine the same
//! charts).

/// One output buffer's frames mixed to mono 16-bit little-endian, as
/// MusicImport.java does it: the channels' mean (16-bit samples scaled by
/// 1/32768), clamped to [-1, 1], times 32767, rounded half up.
pub fn mix_to_mono(samples: Samples, channels: usize, frames: usize, out: &mut Vec<u8>) {
    out.clear();
    out.reserve(frames * 2);
    for i in 0..frames {
        let mut sum = 0f32;
        for c in 0..channels {
            let k = i * channels + c;
            sum += match samples {
                Samples::I16(s) => s[k] as f32 / 32768f32,
                Samples::F32(s) => s[k],
            };
        }
        // Java's Math.round(float): floor(x + 0.5).
        let s = ((sum / channels as f32).clamp(-1.0, 1.0) * 32767f32 + 0.5).floor() as i32;
        out.extend_from_slice(&(s as i16).to_le_bytes());
    }
}

#[derive(Clone, Copy)]
pub enum Samples<'a> {
    I16(&'a [i16]),
    F32(&'a [f32]),
}

/// A mono 16-bit WAV header for `frames` samples at `rate`.
pub fn wav_header(frames: u64, rate: u32) -> [u8; 44] {
    let data = (frames * 2) as u32;
    let mut h = [0u8; 44];
    h[0..4].copy_from_slice(b"RIFF");
    h[4..8].copy_from_slice(&(36 + data).to_le_bytes());
    h[8..16].copy_from_slice(b"WAVEfmt ");
    h[16..20].copy_from_slice(&16u32.to_le_bytes());
    h[20..22].copy_from_slice(&1u16.to_le_bytes());
    h[22..24].copy_from_slice(&1u16.to_le_bytes());
    h[24..28].copy_from_slice(&rate.to_le_bytes());
    h[28..32].copy_from_slice(&(rate * 2).to_le_bytes());
    h[32..34].copy_from_slice(&2u16.to_le_bytes());
    h[34..36].copy_from_slice(&16u16.to_le_bytes());
    h[36..40].copy_from_slice(b"data");
    h[40..44].copy_from_slice(&data.to_le_bytes());
    h
}

#[cfg(target_os = "android")]
pub use ndk::decode_to_wav;

#[cfg(target_os = "android")]
mod ndk {
    use std::ffi::CStr;
    use std::io::{Seek, SeekFrom, Write};
    use std::ptr::null_mut;

    use ndk_sys::*;

    use super::{Samples, mix_to_mono, wav_header};

    const TIMEOUT_US: i64 = 10_000;
    /// AudioFormat.ENCODING_PCM_FLOAT.
    const ENCODING_PCM_FLOAT: i32 = 4;

    /// Frees the NDK objects however decoding ends.
    struct Guard {
        extractor: *mut AMediaExtractor,
        codec: *mut AMediaCodec,
        formats: Vec<*mut AMediaFormat>,
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            // SAFETY: each pointer came from the NDK and is freed once.
            unsafe {
                if !self.codec.is_null() {
                    AMediaCodec_stop(self.codec);
                    AMediaCodec_delete(self.codec);
                }
                for &f in &self.formats {
                    AMediaFormat_delete(f);
                }
                if !self.extractor.is_null() {
                    AMediaExtractor_delete(self.extractor);
                }
            }
        }
    }

    fn get_i32(format: *mut AMediaFormat, key: *const std::ffi::c_char) -> Option<i32> {
        let mut v = 0;
        // SAFETY: a live format and an NDK key.
        unsafe { AMediaFormat_getInt32(format, key, &mut v) }.then_some(v)
    }

    /// Decodes `fd` (a file of `len` bytes) into a mono 16-bit WAV at
    /// `out`; returns its length in seconds.
    pub fn decode_to_wav(
        fd: i32,
        len: i64,
        out: &std::path::Path,
        max_seconds: u32,
    ) -> Result<u32, String> {
        let mut wav = std::fs::File::create(out).map_err(|e| e.to_string())?;
        wav.write_all(&[0u8; 44]).map_err(|e| e.to_string())?;
        // SAFETY: NDK media calls on objects owned by `g`, freed on return.
        unsafe {
            let mut g = Guard {
                extractor: AMediaExtractor_new(),
                codec: null_mut(),
                formats: Vec::new(),
            };
            if g.extractor.is_null()
                || AMediaExtractor_setDataSourceFd(g.extractor, fd, 0, len)
                    != media_status_t::AMEDIA_OK
            {
                return Err("the phone cannot read it".into());
            }
            // The first audio track.
            let mut track = None;
            for i in 0..AMediaExtractor_getTrackCount(g.extractor) {
                let f = AMediaExtractor_getTrackFormat(g.extractor, i);
                g.formats.push(f);
                let mut mime: *const std::ffi::c_char = std::ptr::null();
                if AMediaFormat_getString(f, AMEDIAFORMAT_KEY_MIME, &mut mime)
                    && CStr::from_ptr(mime).to_bytes().starts_with(b"audio/")
                {
                    track = Some((i, f, mime));
                    break;
                }
            }
            let (track, format, mime) = track.ok_or("no audio track")?;
            AMediaExtractor_selectTrack(g.extractor, track);
            g.codec = AMediaCodec_createDecoderByType(mime);
            if g.codec.is_null()
                || AMediaCodec_configure(g.codec, format, null_mut(), null_mut(), 0)
                    != media_status_t::AMEDIA_OK
                || AMediaCodec_start(g.codec) != media_status_t::AMEDIA_OK
            {
                return Err("the phone cannot play it".into());
            }
            let mut rate =
                get_i32(format, AMEDIAFORMAT_KEY_SAMPLE_RATE).ok_or("no sample rate")? as u32;
            let mut channels = get_i32(format, AMEDIAFORMAT_KEY_CHANNEL_COUNT)
                .ok_or("no channel count")?
                .max(1) as usize;
            let mut is_float = false;
            let mut max_frames = max_seconds as u64 * rate as u64;
            let mut frames = 0u64;
            let mut mono = Vec::new();
            let mut info = AMediaCodecBufferInfo {
                offset: 0,
                size: 0,
                presentationTimeUs: 0,
                flags: 0,
            };
            let (mut input_done, mut output_done) = (false, false);
            while !output_done && frames < max_frames {
                if !input_done {
                    let i = AMediaCodec_dequeueInputBuffer(g.codec, TIMEOUT_US);
                    if i >= 0 {
                        let mut cap = 0usize;
                        let buf = AMediaCodec_getInputBuffer(g.codec, i as usize, &mut cap);
                        let size = AMediaExtractor_readSampleData(g.extractor, buf, cap);
                        if size < 0 {
                            AMediaCodec_queueInputBuffer(
                                g.codec,
                                i as usize,
                                0,
                                0,
                                0,
                                AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM as u32,
                            );
                            input_done = true;
                        } else {
                            let time = AMediaExtractor_getSampleTime(g.extractor).max(0) as u64;
                            AMediaCodec_queueInputBuffer(
                                g.codec,
                                i as usize,
                                0,
                                size as usize,
                                time,
                                0,
                            );
                            AMediaExtractor_advance(g.extractor);
                        }
                    }
                }
                let o = AMediaCodec_dequeueOutputBuffer(g.codec, &mut info, TIMEOUT_US);
                if o == AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED as isize {
                    let f = AMediaCodec_getOutputFormat(g.codec);
                    g.formats.push(f);
                    rate = get_i32(f, AMEDIAFORMAT_KEY_SAMPLE_RATE).unwrap_or(rate as i32) as u32;
                    channels = get_i32(f, AMEDIAFORMAT_KEY_CHANNEL_COUNT)
                        .unwrap_or(channels as i32)
                        .max(1) as usize;
                    is_float =
                        get_i32(f, AMEDIAFORMAT_KEY_PCM_ENCODING) == Some(ENCODING_PCM_FLOAT);
                    max_frames = max_seconds as u64 * rate as u64;
                } else if o >= 0 {
                    let mut cap = 0usize;
                    let buf = AMediaCodec_getOutputBuffer(g.codec, o as usize, &mut cap);
                    let bytes = std::slice::from_raw_parts(
                        buf.add(info.offset.max(0) as usize),
                        info.size.max(0) as usize,
                    );
                    let width = if is_float { 4 } else { 2 };
                    let n = (bytes.len() / (width * channels)).min((max_frames - frames) as usize);
                    // The codec's buffers are aligned for their sample type.
                    let samples = if is_float {
                        Samples::F32(std::slice::from_raw_parts(
                            bytes.as_ptr() as *const f32,
                            n * channels,
                        ))
                    } else {
                        Samples::I16(std::slice::from_raw_parts(
                            bytes.as_ptr() as *const i16,
                            n * channels,
                        ))
                    };
                    mix_to_mono(samples, channels, n, &mut mono);
                    wav.write_all(&mono).map_err(|e| e.to_string())?;
                    frames += n as u64;
                    AMediaCodec_releaseOutputBuffer(g.codec, o as usize, false);
                    output_done = info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM as u32 != 0;
                }
            }
            if frames == 0 {
                return Err("no audio decoded".into());
            }
            wav.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
            wav.write_all(&wav_header(frames, rate))
                .map_err(|e| e.to_string())?;
            Ok((frames / rate as u64) as u32)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixes_like_the_java_decoder() {
        // Stereo 16-bit: mean of the channels, scaled, rounded half up
        // (Java's Math.round), clamped.
        let s: [i16; 8] = [1000, -1000, 32767, 32767, -32768, -32768, 3, 2];
        let mut out = Vec::new();
        mix_to_mono(Samples::I16(&s), 2, 4, &mut out);
        let got: Vec<i16> = out
            .chunks(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        // 0; 32767/32768*32767 = 32766.0 -> 32766; -1 * 32767 = -32767; 2.5/32768*32767 -> 2.4999 -> 2.
        assert_eq!(got, vec![0, 32766, -32767, 2]);
        // Float input past full scale is clamped.
        mix_to_mono(Samples::F32(&[1.5, 0.5, -2.0, -2.0]), 2, 2, &mut out);
        let got: Vec<i16> = out
            .chunks(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        assert_eq!(got, vec![32767, -32767]);
    }

    #[test]
    fn header_is_a_mono_16_bit_wav() {
        let h = wav_header(44100, 44100);
        assert_eq!(&h[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes([h[40], h[41], h[42], h[43]]), 88200);
        assert_eq!(u32::from_le_bytes([h[24], h[25], h[26], h[27]]), 44100);
    }
}
