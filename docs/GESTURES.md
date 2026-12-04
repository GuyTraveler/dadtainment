# Gestures: a shared library for reading motions from the pose

Kids play DadTainment with their bodies, in front of a phone camera, from the sofa. Every game used to read motions in its own way (Lost Temple's stepping, Kitchen's chops, Francci's strokes, Pet Pals' care moves). Some readers were tuned on real phone traces, and some were never tested beyond a few synthetic tests.

`dadtainment_sdk::gestures` gives every game one catalogue of 21 gestures. Each gesture has:
- a **continuous strength**;
- a **moment it fires**;
- for rhythms, a **rate** and **beats**.

The library is tested by a battery across player sizes, distances, places in the picture, jitter, light, speed and lens distortion.

- Code: `crates/dadtainment-sdk/src/gestures/` (`mod.rs` catalogue and reader, `frame.rs` body frame and calibration, `track.rs` motion shapes, `detect.rs` detectors, `synth.rs` corpus generator, `corpus.rs` real recordings).
- Battery: `crates/dadtainment-sdk/tests/gesture_battery.rs`. Run it with `cargo test -p dadtainment-sdk --release --test gesture_battery -- --nocapture`. Its floors are held only in `--release`, which runs the whole grid of conditions. A debug build runs every sixth condition to stay quick: it prints its numbers but doesn't hold them to the floors, because a sixth of the grid isn't comparable.

## The problem, in numbers

These are from the S21 FE playtests (LOST-TEMPLE.md, "Reading the steps"; lily-pond, mech-city):

- The picture is 640×360, from the ultra-wide. A torso is **about 60 px** at sofa distance; small children far away go down to about 40 px, and a grown-up near the camera up to 120 px.
- A pixel of keypoint jitter is **about 2% of a torso**. The readers measured 0.01 to 0.07 torso lengths (TL) of jitter a frame. The core smooths every joint with a One-Euro filter (hands at a 3 Hz minimum cutoff, the body at 1.5 Hz).
- The camera runs at 25–30 Hz in good light. In low light it runs slower with a longer exposure, which blurs fast hands, and wrists drop out for a few frames.
- Small children stand at the bottom of the picture with their legs and hips cut off. Grown-ups near the camera lose their heads at the top, and so lose any hand raised above the head.
- From the camera to the game takes about 70 ms.

## What robust readers do (research)

**Normalise by body scale.** Skeleton-based action recognition normalises every joint by a body length before any threshold, usually the neck-to-hip distance (the torso) or the shoulder width, and centres on the neck or the hips. The torso is the steadiest length a front camera sees:
- a turn on the spot doesn't change it, but a turn narrows the shoulders;
- arm and leg lengths vary with pose and foreshortening.

Kinect-era games did the same. The Kinect SDK also had a **seated mode**: 10 upper-body joints for players whose legs aren't seen, which is the same situation as a child at the bottom of our picture.

**Filter, then threshold with hysteresis and dwell.**
- The 1€ filter (Casiez, Roussel and Vogel, CHI 2012) is the standard speed-adaptive smoother for noisy pointing input. The core already applies it, so the readers must not add much lag on top.
- A **Schmitt trigger** (start above one threshold, stop below a lower one) stops a reading from flickering at its edge.
- A short **dwell** (a fraction of a second held) separates a deliberate pose from passing through it. Kinect's hover-to-select used about 1–2 s for menus; gestures need far less.

**Read rhythms as rhythms.**
- Pedometers and step counters band-pass the signal to the walking band (about 0.5–3 Hz) and count or measure power in it, rather than thresholding raw positions.
- Lost Temple does exactly this on the phone. Its stepping thresholds came from a real trace (standing scored 0.02–0.09, an easy jog 0.65–1.3) and are kept here unchanged.
- For hand rhythms, the useful features are the motion's **size**, its **main axis**, how **straight or round** it is, how many times it **turns back**, and its **rate**.

**Round motions.** The Leap Motion SDK's CircleGesture reported progress in **turns** and needed a minimum radius; its Swipe needed a minimum length and speed. Two robust ways to count turns from noisy points:
- the signed area swept, measured against the ellipse the motion spans;
- the share of steps that turn the same way.

Jitter sweeps no net area, and a line or a figure of eight spans no area.

**Templates: DTW and the $-family.**
- Dynamic time warping (Sakoe and Chiba, 1978) and its weighted versions are used for Kinect skeleton gestures. They match a recorded template against the live sequence, tolerating speed changes.
- The $1 recogniser (Wobbrock, Wilson and Li, UIST 2007) and $P (Vatavu, Anthony and Wobbrock, ICMI 2012) resample, rotate and scale a single stroke, or a point cloud, and match it to templates by distance.

Both work well for **segmented, shape-defined** gestures (a drawn letter, a symbol). They fit continuous rhythms poorly:
- a pat or a scrub has no start or end to segment;
- rotation invariance throws away the axis that tells a pat from a stroke;
- the cost grows with templates × window.

Francci already does the $-style part where it fits: it cuts each hand's track into strokes and judges whole strokes. The library uses explicit features for the rhythms, and keeps templates as a later option for shape gestures (drawing a heart, a star).

**Discrete and continuous together.** Kinect v2's Visual Gesture Builder trained two kinds of detector for each gesture:
- a discrete one (AdaBoost: is it happening?);
- a continuous one (random-forest regression: how far along?).

Games need both. The moment it starts drives a sound or a fetch, and the strength drives an animation. Every gesture here gives both.

**Calibrate per player, quietly.** Wii Fit and Kinect calibrated with a pose. A family console can't ask a three-year-old to hold a T-pose, so everything is learnt as they play:
- **Size**: the torso, or the shoulder width times their own learnt ratio.
- **Standing height**: for jumps and squats.
- **Reach**: the arm's longest look, for telling an arm held out towards the camera.
- **Square-on shoulder width**: for turns.
- **Their own jitter**: learnt by **minimum statistics** (Martin, 2001, the noise-floor estimator of speech enhancement). The spread of the stillest recent moment is the jitter, and nobody holds a hand perfectly still for long, so the estimate drops at once to a quieter moment and creeps up slowly otherwise. It is taken off every motion's size, and every motion must stand 3–4.5 sigma clear of it.

**Confidence and visibility.**
- BlazePose (Bazarevsky et al., 2020) gives each landmark a visibility, and places landmarks beyond the picture's edge with low visibility.
- The library uses joints at the SDK's visibility (0.5) for everything precise.
- Faint joints (visibility ≥ 0.1, or beyond the edge) only serve coarse cues, such as both arms having gone up out of the top of the picture.
- Short dropouts (a wrist gone for a few frames in low light) are bridged rather than reset; a gap over 0.4 s starts the track afresh.
- The wrist is averaged with the hand's own points (pinky, index and thumb knuckles). Four looks at one hand jitter about half as much as one, and the hand survives a wrist dropout.

**Partly out of frame.**
- Nothing in the catalogue needs the feet or the head.
- The scale falls back from the torso to the shoulder width when the hips are cut off.
- Marching reads the shoulders' bob and the arms when there are no knees.
- Arms up reads elbows, or faint wrists beyond the top edge, when the hands have left the picture.

## The catalogue

All positions are in TL from the middle of the shoulders, y up, mirrored like a mirror. Each gesture is told apart from its neighbours by at least one physical feature, and the rhythmic hand motions compete: one wins at a time.

| Gesture | Kind | What it is | Told apart by |
|---|---|---|---|
| **Wave** | rhythm | A hand up by the head swinging side to side | Above the shoulders; horizontal; swings ≥ 0.3 TL; under 3 Hz |
| **Pat** | rhythm | A hand bobbing down and up, chest to tummy | Vertical; short (0.1–0.35 TL); under 3 Hz; straight |
| **Stroke** | rhythm | A hand sweeping along a line and back | Long (≥ 0.4 TL); straight; comes back along the same line (a reach never does) |
| **Scrub** | rhythm | Small quick circles | Round (signed area ≥ 0.6 turns; minor axis ≥ 0.3 of the major); diameter under 0.35 TL |
| **Stir** | rhythm | Big slow circles | Round; diameter ≥ 0.45 TL |
| **Wiggle** | rhythm | A raised hand shaking fast | Over the chest; ≥ 3 Hz; small; not round |
| **Tickle** | rhythm | Hands fluttering fast, low | Under the chest; ≥ 3 Hz; small; not round |
| **Towel** | rhythm | Both hands rubbing side to side together | The hands' middle swings and their difference doesn't; horizontal; hands apart |
| **Rock** | rhythm | Arms cradled, swaying | Hands close together low; forearms level (elbows at wrist height); slow common sway |
| **Clap** | moment | Hands meet fast from apart, then part | Apart (≥ 0.45 TL) to touching (< 0.2) in ≤ 0.25 s, parting the same way round (crossing is a hug; clasping is slow and stays) |
| **Throw** | moment | Overhand, from beside the head, flung down | A fall of ≥ 0.68 TL in 0.25 s from above the shoulder and out to the side (a hand lowered from the face falls slower and isn't out to the side); the other hand not falling |
| **Scoop** | moment | Both hands low together, lifted up | Both low and together (≤ 0.5 TL apart), then their middle rises ≥ 0.45 TL to the chest, side by side (arms raised at the sides start apart) |
| **Offer** | hold | A hand held out towards the screen, still | Foreshortened (hand-to-shoulder < 0.6 of the reach) with the elbow raised too (a bent arm's hangs); chest height; own side; still |
| **Hug** | hold | Arms opened wide, then closed round the chest | Both wrists across the midline at chest height, having been ≥ 1.15 TL apart just before (folded arms never were) |
| **Point** | hold | One arm straight out to the side | One wrist ≥ 0.9 TL out at shoulder height, the other not |
| **Arms up** | hold | Both arms up high (a V) | Both wrists over the head, or elbows well up with the hands beyond the top edge; never one arm (no salute-like pose) |
| **Arms wide** | hold | Both arms out at shoulder height | Both wrists ≥ 0.9 TL out, level |
| **Jump** | moment | A jump | Shoulders ≥ 0.14 TL over the standing height, hips too when seen |
| **Squat** | hold | Crouching down | Shoulders ≥ 0.3 TL below standing, hips too when seen |
| **March** | rhythm | Marching or jogging on the spot | Lost Temple's band-passed bob, knees, arms and sway (each with its jitter floor taken off); not jumping, squatting or walking in |
| **Turn** | hold | The body turned to a side | The SDK's `Turning`, confirmed by the shoulders narrowing (a turn of the head alone doesn't narrow them) |

Rules that keep the confusion low:
- **One rhythm wins.** The rhythmic hand motions (wave to rock) are scored together and only the top one keeps its evidence.
- **One-handed rhythms want the other hand quiet**, or doing the same (both hands scrubbing is scrubbing).
- **Two hands moving together**, or against each other, are read on their middle and their difference. Clapping and arm-pumping silence the one-hand rhythms; both hands lifting together is never a stroke.
- **The whole body moving silences the hands.** A jump, a squat, a throw or a scoop silences the hand rhythms for a moment, because the arms swing along.
- **No hand rhythm before the player's jitter is known.** That takes the first second; a game's countdown covers it.

### Using it

```rust
use dadtainment_sdk::gestures::{Gesture, Recognizer};

// One per seat, in the game's state.
readers: [Recognizer; 4],

// Each frame (None when the player isn't seen):
let r = self.readers[slot].update(ctx.player(slot).as_ref(), ctx.dt());
if r.fired(Gesture::Clap) { /* a clap: once */ }
let pat = r.get(Gesture::Pat);
if pat.active { wag_speed = pat.vigor; if pat.beat { dip_head(); } }

// Prompted play: listen only for what the game asks for. The rhythms then
// compete only among those, so a child's slightly-off pat still reads as a
// pat.
self.readers[slot].listen(&[Gesture::Pat, Gesture::Stroke]);
```

`Signal` has:
- `strength` (0..1, smoothed);
- `active`, `fired` and `held_for`;
- `vigor` (1 typical) and `rate` (Hz);
- `beat` (one swing or half-turn);
- `at` (where it acts, in TL) and `hand`.

`Reading` also has the smoothed `hands`, the shoulders' `origin` and the `scale` (world units per TL), for drawing hands at the game's objects.

## The corpus and the battery

`gestures::synth` makes players do every gesture and 13 everyday distractors:
- standing still;
- swaying;
- fidgeting;
- clasped hands;
- folding arms;
- hands on hips;
- talking with the hands;
- stepping aside;
- leaning;
- looking around;
- touching the face;
- walking in;
- tugging clothes.

Each player is:
- a small 3D skeleton in TL, with proportions by size (a small child about 1 m tall, a child, an adult: bigger heads and shorter limbs for the small);
- posed by a script with each take's own variations (size, place, rate, which hand, swing-to-swing irregularity);
- turned, then projected with perspective and a mild barrel distortion (the ultra-wide's);
- cut by the picture's edges (joints beyond them placed faintly, as BlazePose does);
- given jitter and visibility;
- smoothed by the core's own One-Euro filter;
- delivered at the camera's rate with 70 ms of latency and a dropped frame now and then.

The conditions (the full grid is 288):

| Dimension | Values |
|---|---|
| Size × distance | Small child 40 px (far) / 70 px (near); child 50 / 90; adult 60 / 120 (torso height) |
| Place | Left, centre, right; **edge**: a child at the bottom with the hips and legs cut off, or a grown-up near the camera with the head cut off |
| Jitter | 1, 2, 3 px (one sigma; hands ×1.2) |
| Light | Bright (30 Hz); dim (18 Hz, motion blur over 40 ms, +40% jitter, visibility lower, wrists dropping out 8% of frames plus 3–7-frame bursts) |
| Tempo | Slow child ×0.8, fast child ×1.3 |
| Lens | Barrel distortion k = −0.07, always |

The battery plays every gesture and every distractor in every condition, each through a fresh `Recognizer` (as a game would at a round's start, after a 1.5–2.5 s countdown). The bars it measures against, per gesture and per value of every dimension:
- detection (fired within **1 s** of the motion starting) ≥ 95%;
- false positives on the distractors ≤ 2% of their takes;
- no other gesture firing in more than 5% of a gesture's takes.

Two tests run it:
- **`the_bars_are_met`** asserts all of those bars. It is `#[ignore]`d because **the bars are not met yet**: see below.
- **`the_gesture_battery`** prints the tables and holds every gesture at or above its measured floor (`FLOORS`), so changes can only improve it. Raise the floors as the numbers improve.

### Results (full grid, 288 conditions; release build, 22 s)

Detection is the share of takes fired within 1 s of the motion starting, counted over all conditions. The worst value is the lowest detection for any single value of any dimension. The latencies are counted from the motion's start, for the takes that fired. FP is the share of distractor takes in which the gesture fired. The worst confusion is the other gesture that fired most often during this gesture's takes, anywhere in the take, approach and return included.

| Gesture | Detected ≤1 s | Worst value | Latency p50 / p90 | FP | Worst confusion |
|---|---|---|---|---|---|
| wave | 74.7% | 66% (adult) | 0.62 / 1.31 s | 0.0% | pat 6.9% |
| pat | 75.0% | 65% (3 px) | 0.68 / 1.57 s | 15.1% | stroke 39.6% |
| stroke | 56.6% | 48% (3 px) | 0.92 / 1.74 s | 3.4% | pat 12.8% |
| scrub | 71.5% | 58% (dim) | 0.75 / 1.22 s | 3.2% | pat 26.7% |
| stir | 61.8% | 56% (left) | 0.85 / 1.95 s | 0.2% | stroke 31.9% |
| wiggle | 56.2% | 35% (dim) | 0.81 / 1.73 s | 0.1% | offer 36.5% |
| tickle | 55.6% | 36% (dim) | 0.83 / 1.55 s | 4.4% | scrub 47.6% |
| towel | 63.5% | 46% (dim) | 0.84 / 1.69 s | 0.0% | stroke 59.0% |
| rock | 64.6% | 43% (dim) | 0.93 / 1.47 s | 0.0% | stroke 41.7% |
| clap | 83.3% | 71% (dim) | 0.46 / 1.16 s | 2.5% | offer 18.1% |
| throw | 51.4% | 28% (dim) | 0.74 / 1.02 s | 2.3% | stroke 32.3% |
| scoop | 89.9% | 80% (dim) | 0.74 / 0.85 s | 0.2% | offer 26.4% |
| offer | 59.4% | 40% (slow) | 0.98 / 1.41 s | 7.5% | pat 14.6% |
| hug | **98.6%** | **97%** | 0.79 / 0.88 s | **0.0%** | offer 44.4% |
| point | 88.9% | 79% (dim) | 0.88 / 1.02 s | **0.0%** | pat 10.4% |
| arms up | **99.3%** | **98%** | 0.55 / 0.65 s | **0.0%** | pat 8.7% |
| arms wide | 83.7% | 74% (dim) | 0.73 / 1.09 s | **0.0%** | pat 9.0% |
| jump | 81.6% | 69% (small) | 0.38 / 1.14 s | **0.4%** | pat 21.9% |
| squat | **100%** | **100%** | 0.48 / 0.59 s | **0.0%** | pat 4.9% |
| march | 44.4% | 29% (edge) | 0.92 / 2.14 s | **1.5%** | pat 39.6% |
| turn | 79.9% | 60% (dim) | 0.65 / 2.55 s | 6.0% | pat 20.8% |

Detection (%) by condition:

| Gesture | small | child | adult | near | far | left | centre | right | edge | 1 px | 2 px | 3 px | bright | dim | slow | fast |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wave | 77 | 81 | 66 | 74 | 75 | 76 | 75 | 79 | 68 | 87 | 72 | 66 | 78 | 72 | 72 | 78 |
| pat | 70 | 76 | 79 | 81 | 69 | 74 | 78 | 76 | 72 | 90 | 71 | 65 | 79 | 71 | 77 | 73 |
| stroke | 56 | 58 | 55 | 65 | 49 | 53 | 57 | 56 | 61 | 59 | 63 | 48 | 56 | 58 | 51 | 63 |
| scrub | 63 | 75 | 77 | 79 | 64 | 76 | 71 | 71 | 68 | 85 | 70 | 59 | 85 | 58 | 68 | 75 |
| stir | 56 | 66 | 64 | 63 | 61 | 56 | 58 | 56 | 78 | 62 | 58 | 66 | 65 | 59 | 65 | 59 |
| wiggle | 52 | 57 | 59 | 69 | 44 | 65 | 60 | 54 | 46 | 59 | 54 | 55 | 78 | 35 | 69 | 44 |
| tickle | 51 | 53 | 63 | 63 | 48 | 57 | 53 | 58 | 54 | 60 | 59 | 47 | 75 | 36 | 64 | 47 |
| towel | 53 | 65 | 73 | 69 | 58 | 64 | 68 | 65 | 57 | 76 | 65 | 50 | 81 | 46 | 51 | 76 |
| rock | 52 | 68 | 74 | 76 | 53 | 67 | 60 | 65 | 67 | 72 | 68 | 54 | 86 | 43 | 56 | 74 |
| clap | 80 | 90 | 80 | 84 | 83 | 81 | 79 | 86 | 88 | 84 | 81 | 84 | 96 | 71 | 79 | 88 |
| throw | 54 | 55 | 45 | 56 | 47 | 58 | 60 | 49 | 39 | 50 | 53 | 51 | 74 | 29 | 42 | 61 |
| scoop | 94 | 88 | 89 | 88 | 92 | 89 | 89 | 92 | 90 | 90 | 89 | 92 | 100 | 80 | 92 | 88 |
| offer | 58 | 65 | 55 | 60 | 59 | 57 | 58 | 61 | 61 | 58 | 62 | 58 | 73 | 46 | 40 | 79 |
| hug | 98 | 98 | 100 | 99 | 99 | 97 | 100 | 97 | 100 | 98 | 99 | 99 | 99 | 98 | 97 | 100 |
| point | 90 | 88 | 90 | 92 | 85 | 92 | 90 | 85 | 89 | 91 | 88 | 89 | 99 | 79 | 85 | 93 |
| arms up | 100 | 98 | 100 | 99 | 99 | 100 | 99 | 99 | 100 | 99 | 99 | 100 | 100 | 99 | 99 | 100 |
| arms wide | 85 | 80 | 85 | 85 | 83 | 76 | 82 | 89 | 88 | 83 | 80 | 88 | 93 | 74 | 83 | 85 |
| jump | 69 | 87 | 90 | 83 | 80 | 82 | 78 | 85 | 82 | 81 | 83 | 80 | 90 | 74 | 79 | 85 |
| squat | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| march | 37 | 37 | 60 | 42 | 47 | 49 | 50 | 50 | 29 | 44 | 44 | 46 | 57 | 32 | 52 | 37 |
| turn | 90 | 80 | 70 | 81 | 79 | 83 | 82 | 69 | 85 | 80 | 75 | 84 | 100 | 60 | 82 | 78 |

What the numbers say:
- **The poses and big moves are solid**: hug, arms up, squat, scoop, point and clap, with no or almost no false positives.
- **The rhythmic hand motions are not yet good enough by these bars.** They read in 55–75% of takes within 1 s. Many of the rest fire between 1 and 1.7 s (see p90), and fewer in low light at 40–60 px.
  - Their false positives come from pats being found in idle hands (15%), and from offers whenever a talking hand pauses at the chest (94% of "talking with hands" takes).
  - Their confusion comes mostly from the approach and return motions (a reach into place looks like a stroke) and from the neighbouring rhythm classes.
  - Prompted play (`listen`) removes the cross-confusion within a game. Pet Pals listens only to the step's own motion.
- **The 40 px child in low light at 3 px of jitter is beyond these rhythms.** The hand noise there is about 0.09 TL per frame, after averaging four hand points. A pat of 0.15 TL is barely above it. Raising the bars there needs real recordings, to confirm or replace the jitter model, more than more tuning.
- **March** reads 44% (57% in good light). Its thresholds are Lost Temple's, tuned on the real trace. The synthetic jitter at small sizes is harsher than that trace, and its floors take it off.

Pet Pals listens to one or two gestures at a time. Its own test (`gesture::tests` in pet-pals) checks every care motion fires within 1.6 s for a small child and an adult, near and far, at 2 px; standing still at 3 px fires none of them.

## Real recordings

Synthetic takes are only as good as the model behind them. Real phone recordings must confirm the numbers:
- `cargo test -p dadtainment-sdk replay_recording -- --ignored --nocapture` replays a local recording through the library.
- Point it at a core recording with `DAD_GESTURE_POSES=<recording>/poses.csv` (src/pose/replay.rs: `--ei record <seconds>`), or at a Lost Temple logcat with `DAD_GESTURE_TRACE=<file>`.
- It prints what fired, and when.
- Recordings are private: they show real people at home. They stay where they were made, are read in place, and are never copied or committed.

What still needs a real-phone recording:
- the jitter model at 40 px and in low light;
- the One-Euro filter's effect on fast flutters (wiggle, tickle) at 18 Hz;
- how children actually pat, scrub and tickle (sizes and rates);
- whether offering reads from the elbow cue on real BlazePose output;
- turns with a cut-off head;
- arms up beyond the top edge.

## Migrating the games

Each game keeps its own feel. The library replaces the readers, not the tuning a game earned on a playtest. Migrate one game at a time, keep its tests, and add one that plays the corpus through it.

**Pet Pals** (done):
- `gesture.rs` is now a thin map from each kind of care to the gesture that is that care.
- Each step listens only for its own motion.
- The animals answer strength, vigour and beats continuously (care.rs, react.rs).

**Lost Temple**:
- Keep its stepping reader for now (it's the source of `March`'s numbers).
- Switch arms up, arms wide and crouch (the carved poses) to `ArmsUp`, `ArmsWide` and `Squat`. These gain the faint-wrist and elbow cues for grown-ups near the camera.
- Jump and duck can use `Jump` and `Squat`.
- Its paddling is `Towel`-like (both hands sweeping): compare it on its trace before switching.
- Replay `LT_TRACE` through both readers first.

**Mech City**:
- Walking copies Lost Temple's stepping: move both together.
- Its slam (both arms up, then down) can be `ArmsUp` followed by a fall.
- Punches stay game-specific, since the catalogue has no punch.
- Turning already uses the SDK's `Turning`.

**Lily Pond**:
- Hop and big leap map to `Jump` and `Squat` followed by `Jump`. Keep its crouch-charge window, which is a game rule.
- Its croak is `Clap`. The library's clap needs the hands to part again, which also rejects clasping.

**Kitchen**:
- The chop is close to `Throw` but not the same (a chop is a short vertical flick in front, not from beside the head): keep it.
- Stirring is `Stir`, and its flick stays game-specific.
- Picking up by holding a hand over a thing is the kitchen's own rule (grab.rs). `Offer` can confirm a hand held out to put something down.

**Francci**:
- Keep its stroke judging: notes are judged on whole directional strokes, which the catalogue doesn't cover.
- Its flailing detector could use the shared `track` shapes (many reversals, low linearity).

**Splat Squad / Skybound**:
- Throwing is `Throw` (overhand). Use `fired` for the moment and `vigor` for the power.
- Skybound's body turn is `Turn` (or `Turning` directly), and its arms-wide glide is `ArmsWide`.

**Neon Knockout, Number Garden, Sky Show, Zombie Party, Game Room, Play Place**:
- Use `Clap`, `Jump`, `ArmsUp`, `Wave` and `Point` wherever they now hand-roll the same checks.
- Keep any game-specific direction judging (punch, swipe directions) in the game.

For every migration:
- **Listen narrowly.** `Recognizer::listen` with only what the game asks for at that moment.
- **Keep the old tests.** Then add a test that plays `synth::Performer` takes of the game's gestures at a near and a far size, and checks them.
- **Bots.** Desktop bots can play `synth::wrists(g, t, at, hand)` with `bot_reach`.

## References

- Bazarevsky, V. et al. *BlazePose: On-device Real-time Body Pose tracking.* CVPR Workshop on Computer Vision for AR/VR, 2020.
- Casiez, G., Roussel, N., Vogel, D. *1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems.* CHI 2012.
- Martin, R. *Noise power spectral density estimation based on optimal smoothing and minimum statistics.* IEEE Trans. Speech and Audio Processing, 2001.
- Sakoe, H., Chiba, S. *Dynamic programming algorithm optimization for spoken word recognition.* IEEE Trans. ASSP, 1978.
- Wobbrock, J. O., Wilson, A. D., Li, Y. *Gestures without Libraries, Toolkits or Training: A $1 Recognizer for User Interface Prototypes.* UIST 2007.
- Vatavu, R.-D., Anthony, L., Wobbrock, J. O. *Gestures as Point Clouds: A $P Recognizer for User Interface Prototypes.* ICMI 2012.
- Microsoft. Kinect for Windows SDK 1.x (skeletal tracking, seated mode); Kinect v2 Visual Gesture Builder (discrete AdaBoost and continuous RFR progress detectors).
- Leap Motion SDK v2: Circle, Swipe, Key Tap and Screen Tap gestures (progress in turns, minimum radius and length).
