# DadTainment branding

**DadTainment: Dad's Entertainment Xperience.** The system's name, on the launcher
icon, the start-up screen and the home screen.

## The logo

A built, chiseled, nerdy dad: a square jaw and broad shoulders, neatly
styled hair, thick black glasses, a shirt and tie, and pens in his pocket.
He is drawn in flat, faceted greys inside an amber hexagon, with an amber
rim light on his shadow side. He is an original character in the "office
nerd" archetype, not a copy of an existing one.

- Master: `tools/branding/dadtainment_logo.svg` (400 x 400).
- Colours: amber `#E8A317`, charcoal `#1A1A1D` (the hexagon `#26262B`);
  `theme::BRAND_AMBER` and `theme::BRAND_CHARCOAL` in code.
- Type: Archivo Black (SIL Open Font License,
  `assets/ArchivoBlack-OFL.txt`), `theme::BrandFont`. The games keep
  their own faces.

## Launcher icon

`tools/branding/make_icons.sh` renders the SVG with headless Chrome (or
Edge) and scales it with `tools/branding/icon-pack` (a small Rust tool, its
own Cargo workspace; Lanczos-3 via the `image` crate), into
`assets/android-res`:

- an adaptive icon (`mipmap-anydpi-v26/ic_launcher.xml`): the logo as the
  108 dp foreground, the hexagon inside the launcher's safe zone, over a
  charcoal background; launchers crop it to their own shape (a circle on
  the Pixel);
- the legacy square icon at every density (also the macOS bundle's icon);
- the Windows icon, `tools/dadtainment.ico` (16-256 px), for the laptop
  shortcuts that `tools/make_shortcuts.ps1` makes.

Run it again after changing the SVG. icon-pack replaced the earlier
Pillow step on 2026-12-04: from the same Chrome renders, every icon matches
the Pillow-made ones to within 1-4 levels per channel where the logo is
visible (alpha matches to within 1), with the same sizes and the same
all-PNG entries in the .ico.

## Start-up screen (`src/intro.rs`)

It plays over the home screen while the camera and the pose engine start:

1. The dad's facets fly in from all sides and assemble under a
   giant "DadTainment" across the top (near-white, the T in amber).
2. The hexagon draws itself on, then his highlights and the amber rim.
3. His glasses pop on and catch a glint. A soft sheen sweeps across.
4. The tagline fades in centred under the name (always one line), and the
   bar slides in bottom right.

The bar follows the camera, and the screen fades into the home screen as
soon as camera frames arrive and the animation has played (3.4 s), or
after 9 s at most. Any key, click or touch skips it. It wakes ~60 times a
second only while it shows, then hands the frame pacing back. Launches
that ask for a game or autoplay (tests, benchmarks) skip it, and so does a
phone already at thermal status 2. The dad is drawn from the same polygons
as the icon, so editing one means editing both.

On the desktop, `DAD_INTRO_STILL=<seconds>` holds a moment for screenshots.

## Home screen carousel (`src/home.rs`)

The games sit on a carousel, which suits hand controls better than a grid:

- Only the host chooses (one raised hand takes control; see
  `docs/PLAYERS.md`).
- One big card sits in the middle. The host holds their cursor on it
  (1.5 s) to play it.
- Its neighbours sit smaller and dimmed at the sides. Holding the cursor on
  one (0.8 s) brings it round.
- The screen is in DadTainment's own look: charcoal, amber, a hexagon lattice and
  the logo. Each game's card keeps its own art.
- It wraps round, the dots underneath show where you are, and it
  remembers its place between visits.
- Left and Right browse, and Enter plays. A click on a card works like a
  hold (in Samsung DeX).

The home screen has its own theme music (`assets/home.wav`, made by
`tools/sfx`, `sfx home`: calm synthwave in A minor at 76 bpm). It
plays on the home screen, and stops when a game
starts. Popcorn's loop is Popcorn's alone.

## Leaving a game (`src/leave.rs`)

Every game shows the core's **GAMES** chip in the
top-right corner (the games no longer draw their own). To use it, hold a
hand on it for 1.5 s, click it, or press Escape (or Back). The game pauses
under a **Leave the game?** panel with two choices: **KEEP PLAYING** and
**BACK TO GAMES**. Hold a hand on either, or press Escape to keep playing
or Enter to leave.

The pause is the core's: the game module isn't run, so its clock, its
music and the popper's hum stop, and only the panel's buttons take hands.
On the desktop, `DAD_PAUSE_AT=<seconds>` opens the panel then.
