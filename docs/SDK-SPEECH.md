# Spoken lines: SDK op 70 (`ctx.say`)

Games can speak: questions read aloud for children who can't read yet, praise, hints, a pet's or a creature's words. Sprout Quest (the adaptive learning game, package `number-garden`) was the first to use it.

```rust
use dadtainment_sdk::Voice;

ctx.say("Which is more?", Voice::Guide);         // now (stops the line before)
ctx.say_next("Hooray! Pip made a friend!", Voice::Bright); // after the line before
ctx.say_stop();
if !ctx.has_speech() { /* an older core: the words on screen are all there is */ }
```

## How a line is spoken

The core (`src/tts.rs`) speaks a line from, in order:

1. **The package's pre-rendered clip** for it: `say/<voice>-<FNV-1a 64 of the normalised text, hex>.ogg` (`dadtainment_sdk::speech::clip_name`). Lines are matched after `normalise` (trimmed, lower case, single spaces, no final full stop). Clips play like any package sound: nothing runs on the phone but the audio mixer, so there's no load and no heat.
2. **On the phone, without a clip: the phone's own text-to-speech** (`android.speech.tts.TextToSpeech`, the system engine, so nothing is bundled). It is a little slower and higher than default for the guide (rate 0.88, pitch 1.08), brighter for `Voice::Bright` (pitch 1.25). This is meant for dynamic text, such as a child's name. It runs on its own thread; `speak()` is retried until the engine has bound. The manifest declares the `TTS_SERVICE` `<queries>` entry that Android 11+ needs.
3. **On the desktop, without a clip:** the line is logged (`say: ...`).

One line plays at a time: `say` stops the last line, and `say_next` waits for it to finish. Empty text stops speaking. Leaving the game stops it too.

The core brakes chatter: a line is skipped within 45 s of the same words, and an unqueued line within 8 s of the last. A learning game's reads (a question, its answers, a hint, read to a child who can't read yet) use `say_read` instead. It queues like `say_next`, but the no-repeat rule doesn't skip it, because the same question can come round again. The game must space these reads itself (Sprout Quest keeps at least 4 s between lines), and praise and chatter stay on `say` and `say_next`.

## The engine's own prompts

The core speaks its own fixed lines too (`tts::prompt`, `tts::lines`), for children who can't read yet:

| Line | When |
|---|---|
| "Stand on a spot and raise a hand to play!" | the seat hint (the same words) appears (seats.rs; at most once in 45 s) |
| "Hi, Red!" / "Hi, Blue!" / "Hi, Green!" / "Hi, Purple!" | a player takes that colour's seat |
| "Everyone raise a hand to start!" | the ready check's line appears |
| "What next? Keep playing, or go back?" | the end-of-game choice opens (leave.rs) |
| "Paused. Keep playing, or back to games?" / "Paused. Keep playing, or go back?" | the pause panel opens (the second when BACK goes to the game's own menu) |
| "Tip the phone down a little, so we can see you better." | the home screen's camera tip appears (at most once a minute) |
| "Stand back, so the camera can see you from head to toe." | the home screen, the first time someone is in view; once a session |
| "The phone is warm, so we're having a little rest. Back in a minute!" | the thermal pause (thermal.rs) |

- **Never chatty:** each prompt is spoken when its words appear, and not again within 20 s (or the longer time above).
- **Never over a game:** a prompt waits for any line being spoken (a game's, or a game title's on the home screen) and is dropped after 6 s of waiting. A game's new line cuts a prompt short. The home screen's game title waits for a prompt (`tts::AFTER_PROMPT`). Only the thermal pause speaks at once.
- **Gentle:** clips play at 0.75 of a game line's volume (the phone's speech gets `KEY_PARAM_VOLUME` 0.75).
- **Clips:** embedded with the engine at the top of `assets/` as `say-0-<hash>.ogg` (the guide's voice, about 15–40 KB each), with the phone's own speech if one is missing. The lines are in `tools/tts/engine-lines.txt`; render them with `cargo run --release --manifest-path tools/tts/Cargo.toml -- tools/tts/engine-lines.txt assets --flat`. The test `tts::tests::every_engine_line_has_a_clip` checks that the list matches the code and that each line has its clip.
- **Off switch:** `DAD_SPEECH=off` on the desktop, or the launch option `speech=off` on the phone (`adb shell am start ... --es speech off`), switches off all speech: the engine's prompts and the games' lines.

## Pre-rendering (build time)

    cargo run --release --manifest-path tools/tts/Cargo.toml -- <game>/say-lines.txt <game>/assets

- `tools/tts` is a small Rust tool (its own Cargo workspace, so the engine's builds never compile it). It replaced the earlier Python tool on 2026-12-02 and renders the same audio: re-rendering 81 committed clips (the engine's 12, Pet Pals, Holiday Cheer, Lost Temple) gave the same phonemes, the same length (77 to the sample, the rest within 6 ms) and a waveform correlation of 0.984–0.998 (mean 0.995; both sides went through lossy Vorbis).
- `say-lines.txt` has one line per row: `text` for the guide's voice, or `bright|text` for the brighter one. Mark a line `bright|` when the game says it with `Voice::Bright`: the voice is part of the clip's name.
- The tool renders each missing clip and removes clips that are no longer listed. `--check` lists the lines with no clip and renders nothing; `--compare` re-renders the lines that have a clip and compares them with it.
- Voices: Kokoro-82M, `af_heart` at 0.9× speed (the guide) and `af_bella` (bright). Each clip is trimmed, faded and peak-normalised, then saved as mono 24 kHz OGG Vorbis, quality 0.4 (about 12 KB per line).
- The model runs on ONNX Runtime through the engine's own `ort` binding and `onnxruntime.dll` (`tools/fetch_onnxruntime.ps1`; `--ort <dir>` for another).
- G2P is misaki's English pipeline as ported to Rust by `misaki-rs` (MIT; misaki's lexicons, Apache-2.0, and spaCy's `en_core_web_sm` tagger, MIT, built in) with **no espeak fallback**, so no GPL code runs even on the build machine. An unknown word stops the run; respell it.
- The model (`kokoro-v1.0.int8.onnx`, 92 MB, and `voices-v1.0.bin`, 28 MB, from kokoro-onnx's `model-files-v1.0` release; `config.json` from hexgrad/Kokoro-82M) stays on the build machine in `tools/tts/model/` (ignored by git). The top of `tools/tts/src/main.rs` has the setup.

## The wire

| # | Op | Payload | Semantics |
|---|---|---|---|
| 70 | `SAY` | voice u8 (0 guide, 1 bright), flags u8 (`SAYF_QUEUE` = 1, `SAYF_READ` = 2: a learning read, not skipped as a repeat), text str | Speak a line as above. Empty text stops speaking. |

`FLAG_SPEECH` (1 << 20) in the input's flags: the core speaks. An older core stops reading a frame's commands at an op it doesn't know, so `ctx.say` sends nothing without it. The protocol stays at version 1.

## Why these choices (research, November 2026)

The criteria were a permissive licence (no GPL linked into the app, no non-commercial or unclear model licences), speed on a Snapdragon 855 (S10e) and 888 (S21 FE), APK size, a warm child-friendly voice, and offline use.

| Candidate | Licence (code / weights / phonemiser) | Size | Speed evidence | Child-friendly | Verdict |
|---|---|---|---|---|---|
| **Kokoro-82M** | Apache-2.0 / Apache-2.0 / misaki Apache-2.0 (espeak fallback optional) | 82M params; ONNX fp32 326 MB, int8 about 88–92 MB | Galaxy S10 (Exynos 9820, the S10e's generation) int8: **RTF 2.42**, slower than real time. Raspberry Pi 4: RTF 2.8–6.6 | Top small model on public leaderboards (Artificial Analysis Elo about 1055). `af_heart` is graded A, `af_bella` A- | **Chosen for build-time pre-rendering.** Too slow and too big for the phones |
| Zonos v0.1 (Zyphra) | Apache-2.0 / Apache-2.0 / **espeak-ng (GPL)** | About 1.6–2B params | About 2× real time on an RTX 4090; needs 6 GB+ VRAM | Voice cloning | Not for phones; GPU-only |
| ZONOS3-Mini (Zyphra, Nov 2026) | Weights Apache-2.0; code licence not stated | 800M MoE (about 100M active) | "Real time on phones" is the vendor's claim, unverified; runtimes are WebGPU, ggml, CUDA and MLX, with no Android or ONNX | 27 voices | Too new and unverified; revisit later |
| Piper | MIT archived Oct 2025; the successor piper1-gpl is **GPL-3.0** with espeak-ng embedded | About 63 MB per voice | S10: RTF 0.077 (fast) | Varies; some voices are non-commercial (lessac) | Ruled out: GPL phonemiser, mixed voice licences |
| Kitten TTS | Apache-2.0 (nano 0.8); **v2 uses a custom "Stellon Labs" licence** | 15M params, 25–56 MB | S10 nano: RTF 0.39 | 8 voices, not graded | Ruled out: espeak-ng at runtime, and the newer licence isn't permissive |
| MeloTTS | MIT / MIT | 208 MB checkpoint | "CPU real-time" claim only | Not assessed | Heavy Python stack; no advantage |
| Matcha-TTS | MIT; LJSpeech is public domain | 71 MB + 51 MB vocoder | S10: RTF 0.135 | One adult voice | Needs espeak for G2P; a possible later on-device fallback via sherpa-onnx ≥ 2.0 (now GPL-free) |
| sherpa-onnx (runtime) | Apache-2.0 | n/a | Pi 4 tables only | n/a | v2.0.0 (Oct 2026) dropped espeak-ng; the prebuilt engine APKs are still 1.12 (with espeak) |
| **Android TextToSpeech** | Platform API; nothing bundled | 0 MB | S10: RTF 0.058 (the fastest measured) | Depends on the engine; pitch and rate can be set | **Chosen for dynamic text** at runtime |

So: pre-render every fixed line with Kokoro at build time (no runtime cost or heat), and use the phone's system TTS only for text that can't be known in advance (names). "ZonoS3-MINI" does exist (ZONOS3-Mini, released this month), but its phone claim is unverified and it has no Android runtime yet.

Sources:
- Kokoro: https://huggingface.co/hexgrad/Kokoro-82M (Apache-2.0, 82M) · voices and grades: https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md · G2P: https://github.com/hexgrad/misaki · ONNX: https://github.com/thewh1teagle/kokoro-onnx, https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX
- Phone measurements (Galaxy S10, Kokoro, Piper, Matcha, Kitten, system TTS): https://voiceping-landingpage-prod.pages.dev/en/blog/research-offline-tts-eval/
- Raspberry Pi 4 RTFs: https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/rtf.html · Kokoro in sherpa: https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/kokoro.html
- Leaderboard: https://artificialanalysis.ai/text-to-speech/leaderboard
- Zonos: https://github.com/Zyphra/Zonos, https://huggingface.co/Zyphra/Zonos-v0.1-transformer · ZONOS3-Mini: https://huggingface.co/Zyphra/ZONOS3-Mini
- Piper: https://github.com/rhasspy/piper (archived), https://github.com/OHF-Voice/piper1-gpl (GPL-3.0) · voice licences: https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/LICENSING.md
- Kitten: https://github.com/KittenML/KittenTTS, https://huggingface.co/KittenML/kitten-tts-nano-0.8
- MeloTTS: https://github.com/myshell-ai/MeloTTS · Matcha: https://github.com/shivammehta25/Matcha-TTS
- sherpa-onnx: https://github.com/k2-fsa/sherpa-onnx (v2.0.0 removed espeak-ng: issue #3731)
- Android: https://developer.android.com/reference/android/speech/tts/TextToSpeech

No SD855 or SD888 measurement of any model was found. The Exynos 9820 Galaxy S10 is the closest published proxy.

## Status

| Part | State |
|---|---|
| SDK (`speech.rs`, op, flag) | Implemented, with tests: hashing matches the tool, and nothing is sent to an older core. |
| Core (`src/tts.rs`) | Implemented: clips, the queue, the desktop log, Android TextToSpeech through JNI. It builds for the desktop. |
| Phone | Untested on a phone. It needs a check that clips play, that system TTS binds and speaks (a voice must be installed; Samsung phones may default to Samsung's engine), and how loud speech is against the music. |
