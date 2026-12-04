# Who plays, and who chooses

With three to five people in front of the camera, menus used to trigger by
accident: any hand anywhere pressed things, everyone in view was drawn,
and anyone could change a round. Two core services fix that. They work the
same in every game, and the games only say when to use them.

## Seats: who plays (`src/seats.rs`)

- A game has as many **seats** as its manifest's `max_players`: Popcorn
  Party and the Game Room 4, Francci, Play Place and Kitchen Crew 2. They show as
  coloured spots along the bottom of the screen, one per stretch of floor.
- **Colours, not numbers** (a number adds nothing a colour doesn't
  already say): nothing on screen says P1-P4. The spots are plain rings in
  the seat's colour, and where a game needs a word for a player it uses
  the colour's name, `dadtainment_sdk::ui::player_name(slot)`: Red, Blue,
  Green, Purple ("Green's turn!", "Point to Blue!"). Scoreboards show a
  little person on the player's colour. (These docs and the logs still
  say P1-P4 for seats 1-4.)
- **Taking a seat:** stand in front of a free spot and hold a hand up (to
  about head height), still, for 1.6 seconds (2 seconds while a round
  plays). The spot fills while you hold, and from a quarter of a second a
  ring in the seat's colour fills over your head with **"Join?"** over it.
  Joining is deliberate (people who only came to watch must never be
  pulled into the game by accident): only someone
  **standing to play** can join, or hold up the start by standing on a
  spot:
  - on their feet and upright: hips well above the knees (half a torso),
    the shins under them; someone on the sofa (knees just under the hips)
    or kneeling never qualifies. Someone so near that their legs are out of
    the picture still counts; legs hidden higher up (behind a table)
    doesn't;
  - not sitting, by the seated detector below (and not with their legs
    hidden);
  - at playing distance: a torso at least 90 units long (of the screen's
    1080), and at least 40% of the seated players' (their median), so
    people standing far back are too small (2026-11-08: was 120 and 60%,
    which shut small children out). Someone smaller still joins with their
    feet down on the playing floor (ankles in the picture's lowest 30%;
    someone further back stands higher in it), their torso at least 55
    and a quarter of the seated players' (2026-11-11: grown-ups at the
    spots measure 160-200 on the phone, so a 3-5 year old beside them is
    70-100, around the old 90, so the smallest players struggled to join
    with a hand clearly raised);
  - mid-round, clearly playing: the active gauge (below) at 0.5 or more
    when the hand goes up (holding it up still then lowers the gauge,
    which no longer stops the hold);
  - a hand raised (`seats::hand_up`, either hand, in their own torso
    lengths): the wrist a full torso over the shoulders; or 0.4 over them
    with the upper arm out about level (the elbow at most 0.1 under its
    shoulder; or the wrist 0.55 up and clear of the head), the forearm
    rising, and not leaning in over the head unless the hand is 0.35 to
    the side of it: a small child's bent arm by their big head counts, a
    hand scratching or resting on the head, or at the ear, doesn't
    (2026-11-11; was the wrist 0.55 over the shoulders, whatever the arm);
  - the hand held still: moving it more than 0.45 of a torso from where it
    has been resting (which follows it over about a second, so a hand
    settling higher or sagging as the arm tires holds on) starts the hold
    again, so waving, pointing about and stretching don't join;
  - through flicker: a small child's joints score 0.3-0.5 and come and go,
    so all of this reads joints the camera has at all (score 0.3 and up,
    not only those drawn). The hold carries on with its time counting
    through the hand, the spot or standing to play lost for up to 0.35 s,
    or the hand seen elsewhere for up to 0.12 s; lost longer, it **drains**
    as fast as it filled rather than starting again, so half a second's
    loss costs half a second, not the whole hold (a ring that resets just
    before it completes is the most frustrating way to fail a join); the hand seen down (both wrists under the shoulders)
    drains it four times as fast, so a hand going up and down never adds
    up to a join. It completes only on a frame with it all there, and
    never across sitting down. A visible ring that resets is logged with
    why (`seats: join hold ... reset`).
- **Only seated people are players.** The tracker still follows everyone
  in view, but it gives the game and the avatars a view
  (`pose::Players`) of the seated players only, by seat. Seat 1 is
  player 1, in player 1's colour. Anyone else isn't drawn and can't catch,
  press or start anything.
- **Keeping a seat:** a seated player keeps it wherever they move. The
  seat keeps its player's **look** (colours and build, `looks.rs`'s
  fingerprint, apart from the tracker's slots and learned only while it
  fits) and checks it all the time (someone else must never take over
  the real player's seat and stop them playing):
  - if the person the tracker follows in the seat stops looking like its
    player (2.5 typical spreads) while someone else looks like them (under
    1.5, and under half as far) for half a second, the seat moves to them
    (the tracker handed a spectator who crossed in front the player's
    slot). Two seated players mixed up trade seats the same way;
  - if the person in the seat clearly looks like someone else (4 spreads:
    another outfit, not the light changing) for 1.5 s and nobody in view
    looks like its player (hidden behind the one in their slot), the seat
    waits for its player as if they'd left the camera, and the other
    person isn't drawn as them;
  - whoever was in the seat's slot is a spectator from then on.
- **Finding them again:** if the camera loses them (behind someone, out of
  frame), the seat is held for 5 seconds. It finds them again by their
  look (their identity, or the best match, clearly), or as someone who
  newly appears where they were standing whose look fits (or, before the
  camera has sampled the newcomer's look, only when nobody else not seated
  is in view: then at once, as before). Someone who was already in view
  never inherits a seat, and someone new whose look doesn't fit never
  does; meanwhile a newcomer who may be the lost player can't take another
  seat. After 5 seconds the seat reopens, mid-round too, for anyone
  standing to play who stands on its spot and holds a hand up.
- **Spectators:** someone in view without a seat for 3 seconds is a
  spectator. They're drawn as before (not at all, or grey on a free spot
  while standing to play), are never given a seat by where they stand,
  and join only the deliberate way above (autoplay never seats them).
- **Sitting never plays in** (2026-11-08: people in the background must
  never take control from an active player, least of all a small one;
  `pose/posture.rs`). Each person in view is
  sitting, standing, or neither (legs hidden), from their keypoints, in
  their own torso lengths so a small child and a grown-up are judged
  alike:
  - the thighs near horizontal: the knees barely under the hips, against
    the shin when the ankles show (standing, the knees are about a shin
    under the hips whatever the build: a toddler's legs are short for
    their torso), else against the torso;
  - the leg bent at the knee (hip-knee-ankle under 150 degrees);
  - the hips low: under half the shoulders' height above the feet;
  - ankles hidden: a thigh short for the torso (pointing at the camera);
  - legs hidden altogether and the hips well up in the picture (behind the
    sofa's arm, a table, a child in front): neither sitting nor standing.
  The score (thighs three quarters, the rest a quarter) is smoothed over
  about a third of a second, sitting from 0.55, standing again under 0.4,
  so a squat to catch something doesn't flip it. The legs count when the
  camera has them at all (score 0.3 and up: a small child's knees and
  ankles often score under 0.5, and read as hidden they were never
  standing), and standing survives them going unseen for 0.35 s
  (2026-11-11). Someone sitting (or
  neither) never joins a free seat, is never given a seat by place,
  never takes a seat by look from someone in it, never holds the start,
  and never takes control (a raised hand or both arms up). **A player who
  sits down during play keeps their seat** (Play Place's ball pit): the
  detector blocks new joins and take-overs only. (Their look's build
  isn't measured while they sit, so their seat doesn't take them for
  someone else.)
- **The active gauge** (0..1, every person in view; `Posture::gauge`, the
  bar over their head with `DAD_SHOW_TRACKED`): six tenths their limbs'
  motion (the faster half of wrists, elbows, knees and ankles, in torso
  lengths a second against their own body, so a small child counts as
  much as a grown-up; from 0.35 up to 1.55 torso lengths a second, rising
  in a third of a second and fading over 6 s), two tenths facing the
  camera (shoulders wide for the torso, the nose between them), two tenths
  time on the playing floor (standing on a seat's stretch, filling and
  emptying over 2 s). Clearly playing: 0.5 and up. Not playing: under
  0.3 (still, and not both facing the camera on the floor: sitting at the
  side, say). A slot whose body jumps a torso and more or changes size
  by a third in a frame starts its gauge again (the tracker handed it to
  someone else); the body's centre for this is the shoulders and hips the
  camera has at all (with none clearly seen it was the nose, and a small
  child's gauge started again every few frames).
- **Handing a seat on:** nobody takes a seat from a player who's playing.
  A seat changes hands only when its player has been gone 5 s (it
  reopens) or has been in view but not playing for 10 s
  (`HANDOVER_IDLE`): then someone standing on its spot, clearly playing,
  who holds a hand up (as joining) takes it, and the player before them is
  a spectator. Mid-round, joining a free seat also needs the gauge at 0.5.
- **A small player keeps their track:** two people overlapping in the
  picture (a small child in front of a grown-up on the sofa) were dropped
  as one person reported twice when their centres were within 120 units;
  now only a body whose every shoulder and hip is within a third of a
  torso of the other's is the same person. Matching bodies to tracked
  slots adds 300 units per 100% of size difference to the distance, so a
  slot keeps the body of its own size. A seat whose tracked person
  suddenly changes size by 40% (when their look can't say) or sits down
  looking poorly like its player (2.5 spreads) waits for its player
  (1.5 s), and never takes that person back for them until they look like
  them; someone new where a lost player was, without a look, inherits the
  seat only if their size fits too (a child stepping onto a grown-up's
  spot isn't them). A new body is followed after three frames in a row
  with three of its shoulders and hips scored 0.5 or more, or all four
  0.3 or more averaging 0.35 (2026-11-11: a small child's torso scoring
  0.3-0.5 was followed late or never; a phantom rarely has a whole
  faint torso three frames running).
- **The ready check:** before a round, the game asks for it. Each seated
  player raises a hand once (0.6 s, through a moment's loss as every hold:
  `gesture::HoldTimer`; sitting down counts) and stays ready:
  their spot says READY!. Until then their own avatar is drawn **grey and
  see-through** (a fine screen-door pattern, about 70% covered; any avatar
  type, 2D or 3D, no outline or hand trails) with a raised hand bobbing
  over their head as a reminder. Someone standing on a free spot who
  hasn't joined is drawn the same way in that seat's place (but plays no
  part in the game), and the start **waits for them**. Once
  everyone is ready, a **count-in** ("Starting in 3", 1 s when every seat
  is taken) leaves room for one more to join; then the game starts.
  The Play Card (docs/SETUP.md) adds two modes: on a card with choices
  left (`READY_CHOOSING`) the host's raise that takes or drives the cursor
  isn't a ready, nor is taking a seat by itself, and nobody's count-in runs
  while the host holds a choice; on a per-player step (`READY_MARKED`)
  only the player's hold on their own card makes them ready. The
  count-in shows the game's start line (`COUNT_IN_LINE`) over "Starting
  in N".
- **A patient start** (2026-11-09: a game must not rush to start; it
  watches for players who look interested and waits while they get ready,
  because the youngest players are often slower to join). The start waits for anyone likely
  to join: standing to play (not sitting, not seated, big enough) and on a
  free spot, holding a hand up on one, coming up to one (closing in at a
  quarter of a torso a second or more, from within 4 torso lengths), or
  within 2.5 torso lengths of one raising an arm over the shoulders or
  warming up (the active gauge at 0.45 and rising). The line over the
  spots says **"Waiting for Blue..."** (the seat they'd take), and the
  count-in starts again from 3 whenever someone looks like joining. It
  waits 15 s at most; a seated player who keeps a hand up 2 s past being
  ready starts without them. Someone on the sofa never holds it up.
- **Joins reach the game at once:** a seat taken (or given up) is in the
  game's input that frame, with `ctx.players_changed()`; how games use it
  is in PLATFORM.md ("Players joining and leaving").
  Popcorn uses it in its lobby and to play again; Francci on a Ready step
  before every song; Play Place on its title and to play again.
- **Seen from behind** (`avatar_view(true)`: the Game Room's bowling and
  table tennis, Kitchen Crew's stations, where the cooks stand at their
  counter reaching in): the 2D avatars face away (no face) and are drawn
  **see-through in the player's own colour** (the same screen-door idea,
  about 44% covered, `src/avatar_ghost.wgsl`), so the game in front of
  them shows through. Grey "not ready" still wins over it, and it's
  lighter and in colour, so the two never read alike. 3D avatar types
  already turn round for this view.
- **Zones** (manifest `"zones": true`; Francci, Play Place and Kitchen
  Crew, where each cook has a station of their own): for games of big
  swings. The two spots spread wide (30% in from each side), and a
  dotted line up the middle marks where one player's floor ends. It glows
  as someone comes near. During a round, a player who reaches the line
  (or crosses it) **holds the game**: everything pauses, "Back to your
  side!" shows with an arrow over them pointing home, and play resumes on
  its own half a second after they step back. Nobody loses anything.
  Someone playing alone has the whole floor.
- **Shared zones** (manifest `"zones": N`, fewer zones than seats; the
  Game Room: 4 seats, 2 zones). Seat i is in zone i % N: the floor is
  split into N equal stretches, and a zone's seats stand side by side in
  it, its first seat outermost (left to right: P1 P3 | P4 P2). There is
  one line per pair of neighbouring zones, never between partners in the
  same zone, so "Back to your side!" only holds the game for someone
  crossing into the other half. Taking a free seat: the nearest free spot
  in the half you're standing in. Partners alone in one zone (only P1
  and P3 seated) have the whole floor. `"zones": true` is still one zone
  per seat, exactly as before.
- **Seat limit** (`op::SEAT_LIMIT`, `ctx.seat_limit(n)`): a game can put
  only its first n seats in play for a while. The Game Room's table
  tennis is for two: while it plays (count-in, match, rematch screen)
  only P1 and P2 are players. **Nobody seated is shut out while there's
  room:** someone on P3 or P4 moves into a free seat in play, their own
  half's first (P3 to P1, P4 to P2, else whichever is free), keeping
  their look, in the new seat's colour, and stays there afterwards. So
  someone alone on P4 plays table tennis as P2. Only when P1 and P2 are
  both taken do P3 and P4 wait: they **keep their seats**, but aren't
  in the game's input, aren't drawn, have no spot, can't be host, and
  their seats are never freed while out of play (the 5 seconds start
  again when the limit is lifted). Someone out of view when the limit
  comes in moves when they're back. The zones and line are the limited
  layout's (table tennis's two halves). Back on the Game Room menu (or
  in bowling) the limit is lifted (`seat_limit(0)`) and anyone still
  waiting is there again. Leaving the game resets it.
- **One player in a game for two** gets the whole screen, with no
  divided halves or second copy of the play (each game's own layout:
  table tennis, bowling's single lane, Bounce House's one trampoline).
  Table tennis alone shows your end's view across the full screen with
  the computer at the far end, and switches to the split as a second
  player sits (between points, never mid-rally). During a round played
  in one zone the zone line isn't drawn (the floor is all yours).
- **Alone, you stand in the middle** (every game): with one seat taken,
  its spot moves to the middle of the floor, on any seat, so a lone
  player's play area (bowling's lane, Francci's runway, the table) is
  centred. The free spots stay where they are, and which seat a newcomer
  takes still goes by the layout. Once a second player sits, the first
  spot goes back to its place (a lone player belongs in the middle).
- **Dim a player** (`op::PLAYER_DIM`, `ctx.player_dim(slot, on)`): the
  core draws that player faint. 2D types: their own colours, a sparse
  screen-door (3 pixels of 16 kept; from behind is 7 of 16). 3D types:
  the results fade's cool silhouette, a little lighter (0.65 instead of
  0.85). Grey "not ready" wins over it. Bowling dims the partner waiting
  on a shared lane, so it's clear whose turn it is. Reset on leaving.
- Games set the seats' mode: **open** between rounds (every spot shows),
  **round** while playing (only free seats' spots show, faintly), or
  **hidden**. Protocol: `op::SEATS`, `op::READY_CHECK`,
  `FLAG_ALL_READY`, `op::SEAT_LIMIT`, `op::PLAYER_DIM` and
  `op::PAUSE_GESTURE` (`crates/dadtainment-sdk`).
- **Autoplay** (`DAD_AUTOPLAY=N`) where zones are shared: bots take the
  first N seats by where they stand, left to right, and walk to their
  seat's spot, so 2 bots are P1 and P2 (a lane each) and 4 stand P1 P3 |
  P4 P2 without crossing. In any zoned game the bots walk to their seat's
  spot (zones per seat too, since Kitchen Crew's stations: the second bot
  used to stay at the simulator's default place, in the first one's half). Under a seat limit (table tennis) the bots
  walk to their seats' spots too, so P2's bot plays from the right half.
  `DAD_LEAVE=<slot>@<secs>` and
  `DAD_RETURN=<slot>@<secs>` walk a simulated player out of view and
  back. `DAD_SEAT=<1..4>` sits the first simulated player straight down
  in that seat (with or without autoplay), e.g. `DAD_SEAT=4` alone for
  the table tennis case above.
- **Spectators in the simulator** (`DAD_SPECTATORS=<1..3>`): that many
  more simulated people, the last bodies (after `DAD_AUTOPLAY`'s bots),
  who only watch: one sits on the sofa behind the players' left half
  (smaller, further back) and raises a hand now and then; another stands
  at the back on the right, waves now and then, and every 20 s walks
  across the floor in front of everyone and back (in front: where they
  overlap a player, the tracker sees only them, as a camera would). A
  third sits on the right. `DAD_PEOPLE=<1..4>` puts that many people in
  view without autoplay; `DAD_RAISE=<slot>@<secs>` has one hold a hand up
  for 2.5 s (joining, taking control), `DAD_ARMS_UP=<slot>@<secs>` both
  arms up in a V for 3 s (taking over); `DAD_SMALL=<slot>` makes that
  player a small child (half size); the sofa spectator also stretches
  both arms up for 3 s every 11 s. `DAD_SHOW_TRACKED` draws everyone
  tracked as a thin skeleton (white standing, orange sitting, blue legs
  hidden; faint: spectators) with their active gauge as a bar over the
  head (the tick: clearly playing) and in words. `RUST_LOG=
  dadtainment::seats=debug,dadtainment::pose::sim=debug` traces, twice a
  second, who is where, sitting or standing, their gauge, and how unlike
  each seat's player everyone looks.
  Checked (2026-11-08): a small child (`DAD_AUTOPLAY=1 DAD_SMALL=0
  DAD_SPECTATORS=2`) played Popcorn a minute with a grown-up on the sofa
  behind waving and stretching: the child kept their seat, the sofa was
  "sitting" throughout and took nothing. MediaPipe poses of a recorded
  clip (desktop replay over UDP) of an adult sitting on a low ledge beside
  a standing toddler put the adult mostly over 0.5 and the
  standing toddler under 0.25 (the shin cue; against the torso, the
  toddler's short legs read 0.3-0.46); MediaPipe there often drops a
  person or reports a squat, so the score is smoothed.
  Checked (2026-11-02): 2 bots and 2 spectators for 2 minutes in Popcorn
  Party and a minute in the Game Room: no spectator ever took a seat or a
  player's place; every crossing that mixed up the tracker's slots
  (the bots' and the walker's) was put right within about a second; with
  3 spectators and no autoplay, a player joining by hand (`DAD_RAISE`)
  still joined in 1.6 s, and only they did.
- On the home screen there are no seats: everyone in view is shown, and
  the games carousel is all there is. (The avatar section, the AVATARS
  chip with its likeness scan, personalities and avatar creator, was
  removed on 2026-11-16.) Each player is drawn from
  how the camera sees them (looks.rs), their look locked a few seconds
  after joining.
- **A family profile follows its person**, not a seat or a colour: a
  game can make one (a name and a colour) and the console recognises the
  person next time (skin, hair and build, on this device only:
  docs/SDK-PROFILES.md); the seat's colour still says which player they
  are.

## The host: who chooses (`src/control.rs`)

- **Taking control:** the one person with a hand raised (about head
  height), held for a second, becomes the host. The second counts through
  the camera losing the hand a moment, and drains rather than starting
  again (`gesture::HoldTimer`: up to 0.35 s counts on, longer drains as
  fast as it filled, the hand seen down or a second hand up drains it four
  times as fast; it completes only on a frame with the hand seen). While two or more hands are
  up, nobody gets control and the screen says "One hand at a time", with a
  pulsing ring on each raised hand, until only one is left.
- **The host is marked:** an amber glow behind them and a hexagon badge
  with a star over their head ("IN CONTROL").
- **The cursor:** only the host's hand drives it. It moves relative to the
  host's own shoulder, like a small touchpad in front of them, so a
  comfortable reach covers the whole screen wherever they stand. Holding it
  still on a choice fills the dots around it and chooses it. Every button
  in the system takes only the host's cursor: the carousel, game menus,
  the leave panel, the music picker.
- **Handing over:** once the host's hands have been down for 3 seconds,
  control is free: the badge goes, and the next lone raised hand takes it.
  "Down" means below the chest, so an arm hanging loosely away from the
  body, or a hand resting on the tummy, counts (it used to keep control
  until the host left the camera). Leaving the camera frees it too. The
  last host takes control back at once by raising a hand (no wait).
- **A host who chooses nothing** (a child can hold control without ever
  choosing, locking everyone else out): children keep waving, so their hands are never down
  for 3 seconds. A host who hasn't held their cursor on any choice (a
  quarter of its hold; passing over one while waving doesn't count) for 8
  seconds keeps control only until someone else's lone hand goes up: that
  hand then takes it after its usual second, as if control were free.
  Nothing changes while nobody else asks (no badge flickering on a
  results screen).
- **Taking over** (a grown-up must be able to override the host and take
  control): **both arms up in a V** over the head, held
  still for 2 seconds, makes that person host at once, whoever has it.
  Only someone **standing** (pose/posture.rs): from the sofa, or with the
  legs hidden, a stretch with both arms up takes nothing, and no ring
  shows (2026-11-08); a grown-up on the sofa uses the mouse or stands up.
  A ring with the host's star fills over them (from 0.3 s), with
  "Taking control" over it. The pose: both wrists well above the head
  (nearly half a torso over the nose; the crown is about a third), both
  elbows well above the shoulders (arms up, not out), the hands wider apart
  than the shoulders, one each side of the head; never one arm alone
  (asking for control the usual way), never both hands together over the
  head (holding something up), nothing salute-like. Moving a wrist more
  than 0.35 of a torso from where the hands have been resting (following
  them over a second) restarts the hold (cheering, jumping); the camera
  losing a wrist or the nose a moment doesn't (`gesture::HoldTimer`), and
  faintly seen joints count, as for the other gestures. It works for
  anyone in view, **seated or not**: a parent watching from the side takes
  control of a game the children are seated in, without a seat; they
  drive the cursor like any host, and let go the same ways (hands down,
  leaving the camera). Not while a round plays (nobody hosts then; the
  pause pose is for players, and Escape or a click pauses).
- **No "grown-up" profile.** Marking an avatar as a grown-up's whose
  override always wins was considered and left out: telling who someone
  is rests on the look fingerprint (clothes' colours, which change day to
  day and under different light, and the build, which tells a grown-up
  from a small child but not reliably from a teenager), not dependable
  enough to give one person a power over everyone. The take-over pose
  works for anyone, every time, so players can trust it.
- **The mouse and keyboard (DeX) always work**, host or not: a click
  presses any button, the arrow keys and Enter drive the carousel, Escape
  opens the leave panel (and pauses a round); on the home screen it asks
  whether to close DadTainment.
- **Touch and the mouse press at once** (2026-11-18), as an extra beside
  motion: a tap on the phone's screen, a click on the desktop, or DeX's
  mouse (Android reports it as touches) presses the top button under it
  straight away (gesture.rs `Pointer`). Every game's `ctx.button` takes
  taps with no work in the game; a tap no button took reaches the game as
  `ctx.tap()` (protocol `Input::tap`, with `Input::pointer`). For a
  second after a tap the host's hand presses nothing, and on the desktop
  a click on a button leaves the simulated player standing still until
  the mouse moves away, so a click never also presses where the hand was.
- **Carried over:** the host is a person, not a place on one screen. From
  the home screen into a game's title, into their seat, through a round
  and back to the menus, they stay host without choosing again.
- **Back inside a game** (`op::BACK_TO`, `FLAG_BACK`): a game with its own
  menu (Play Place's modes) sets a back label; the panel then offers
  "BACK TO PLAY PLACE" and the chip reads BACK, and on that menu back
  goes to the games again.
- **The back chip within a child's reach** (2026-11-15: the back button
  in the top right was out of young children's reach). The cursor
  maps the host's hand against their own shoulder, so the screen's top
  corner meant the arm stretched fully up and out, and the old chip
  stopped 20 units short of the edge, so a full stretch (the cursor held
  at the corner) missed it. Now, between rounds, the chip is bigger
  (310x112) and its hit area runs on past the right and top edges: a hand
  thrown up and out at about the top of the head (0.6 torso out, 0.7 up
  from the shoulder), or any over-reach into the corner, holds it (1.5 s,
  a fill growing across it). It stays in the corner, where every game
  leaves room for it (lower down the right edge it sat on Lily Hop's
  carousel arrow). In a round it is the small corner pill (no cursor
  then). The reachable ways back are the hands-on-head
  pose and the end-of-game choice, both below.
- **Closing DadTainment from the home screen** (2026-11-22: there was no way to
  exit the app on the PC or on Android). On the home screen
  the same chip reads EXIT, in the same reachable corner (left of the
  FULL SCREEN chip while that shows). Holding it, Escape, or the phone's
  Back opens the same panel: "Close DadTainment?", KEEP PLAYING or
  CLOSE. Two deliberate holds, so a hand resting in the corner never
  closes it. CLOSE finishes the Android activity (the host then ends the
  process) or closes the PC window. Escape again keeps playing; Enter
  closes. The carousel's keys wait while the panel is up.
- **Hands on head anywhere in a game.** The pause pose opens the panel on
  a game's title, results and lobby too, not only in a round, and the
  player who made it is host on the panel at once (no hand to raise
  first). The panel's two buttons are bigger (460x180).
- **The end-of-game choice** (`ctx.game_over()`, op::END_CHOICE): when a
  game ends, a band low on the screen with two big buttons side by side,
  KEEP PLAYING and GO BACK (home), at about the shoulders in the cursor's
  body space, over the game's celebration (which keeps running). The
  game's own buttons are hidden meanwhile and a ready check waits; KEEP
  PLAYING passes it. "Raise a hand to choose" until someone is host.
  Enter keeps playing, Escape goes back; autoplay keeps playing after 4 s.
- **No host while a round plays.** Everyone's hands are busy playing, so
  there's no cursor and no badge. To pause, any player puts **both hands
  on their head** for 2 seconds, still: a ring with a pause sign fills over
  them, then the leave panel opens (the corner chip reads PAUSE, "hands
  on head", during a round). Under the panel, the host works again: KEEP
  PLAYING or BACK. Escape or Back, or a mouse click on the chip,
  still pause too.
- **The pause pose** (`leave::hands_on_head`; 2026-11-02: Popcorn Party
  paused when someone held their bucket high; then 2026-11-09: the pause
  was too hard to trigger in other games, as the strict version wanted things real phone poses at living-room distance, a torso
  of about 185 units on a jittery 640x360 camera, rarely gave). Now, in
  the player's own torso lengths:
  - each elbow (faintly seen is enough) raised over its shoulder by 0.05,
    no higher than 0.4 over the nose, and 0.2 or more out from the head's
    middle (between the ears; else just over the nose);
  - each wrist the camera has (faintly is enough) at the head: within 0.6
    of its centre, from 0.15 under the nose to 0.45 over it, within 0.32
    of its middle across and no further out than its elbow (+0.1);
  - one wrist may be lost (by the hair) if its elbow is clearly up and out
    (0.2 over the shoulder, 0.28 from the head's middle); both lost never;
  - the elbows one each side of the head;
  - the nose, the shoulders and the ears faintly seen are enough, and with
    the nose hidden behind a forearm the head is found from the ears
    (2026-11-22: the pause had become harder to trigger).
  No bend test (with the elbows forward the arm looks straight in the
  picture). Held **still for 2 seconds**: a hand moving more than a
  quarter of a torso from where it has been resting (a two-second average)
  starts again; the pose lost for up to 0.35 s (a wrist in the hair) counts
  on, and lost longer drains as fast as it filled rather than starting
  again; the hands seen away from the head drain it four times as fast, so
  passing through the pose while catching never adds up. From 0.3 s a ring fills over the head
  with **"Keep holding..."**, so the player knows it's working. Never: a
  bucket overhead (wrists above 0.45 over the nose), at the chin, a hand
  beside the head with the arm straight, dancing with the hands about the
  head, or cheering with the arms up (unit tests with the phone's jitter:
  0.04 torso a frame on the wrists, a wrist lost one frame in six). A
  bucket held still at the forehead with the elbows out does look like it
  in 2D: a game may turn the pose off for a while (`op::PAUSE_GESTURE`,
  `ctx.pause_gesture(false)`; on again at the start of every game, on
  leaving it, and when a module stops), and should only while its play
  keeps hands at the head, turning it back on as soon as that ends.
- **Who can be host:** anyone on the home screen; inside a game, a seated
  player, or anyone who took over (both arms up). In a game where nobody
  has sat down yet, anyone in view standing to play may take control by
  hand, so the room can still choose or leave (someone on the sofa
  pointing at something doesn't contend).
- Keyboard and mouse (DeX) still work alongside, whoever is host (above).
- In the simulator, hold H for both arms up (the take-over pose).

## Removed

- The "claim your colour" chips: they popped up whenever two players
  crossed. The tracker's own swap correction remains.
- The home screen's P1–P4 chips: the line under the carousel says who's
  choosing instead.
- Hand-swiping the carousel: only the host's cursor turns it now.
