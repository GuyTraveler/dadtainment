# Setup: the Play Card

Every game's setup is the same shared screen, the **Play Card**
(`dadtainment_sdk::ui::PlayCard`). A game says what its choices are, and the
card handles the rest the same way in every game:

- it draws the choices;
- it keeps the answers for the session;
- it runs the core's ready check and its single count-in, with the game's
  start line;
- it runs the core's end band.

The design comes from an audit of every game's setup screen, which found
each game asking the same questions in its own way.

## The rules

- **On rails.** Setup is a fixed list of **steps**, each asking one
  question, always in the same order. There's no cap on the number of
  steps, but keep it small: three covers every game today.
- **Steps skip themselves** when they have a single option, or when their
  condition is false.
- **Every step starts answered.** The first visit opens on the game's
  default, which should be the gentlest, most typical option. After that, it
  opens on the last answer.
- **Group steps** are chosen with the host's cursor.
  - Two options sit side by side; 3 to 8 options go in a carousel.
  - On an **earlier** step, holding the middle card (or either of two) for
    1.2 s chooses it and moves on to the next step.
  - The **last** step is never held. The middle card simply is the choice,
    and a raised hand (the ready check) starts the round.
- **Per-player steps** (a machine, an instrument, a level) are chosen by
  each player with their own body. Each player's cards sit in a row at
  chest height in their own half of the screen (alone: the whole screen),
  placed and sized once when the step opens or the players change; they
  don't follow the body. Cards are as big as the player's space allows
  (up to 330 wide), and 4 to 6 options go in two rows of three. The goal
  line hides during the step, and each player shows as a soft ghost in
  their colour with bright hands, so they see where their hands are. A
  game that already shows the players' own figures calls
  `PlayCard::ghosts(false)`: the ghost body goes, but the hand rings stay.
  Each row has one line under it, "Hold your card to choose" (it goes
  with the row when that player leaves), and the core adds none. The
  hands are open rings. On one of the player's own cards, a hand's ring
  drops into the card's lower third, under its words. A row stays 30 px
  clear of the title and the grown-ups' chip, and its outer cards stay
  90 inside the screen's edges (a TV's overscan). When one player is
  left alone, their row stays still for 5 s, then glides once to the
  middle.
  - Holding your own card for 1.2 s chooses it.
  - On the last step, that hold is also your ready.
  - The host's cursor can't touch these cards.
- **Express.** A game that was already played this session opens on a
  summary: every answer shown as a card in the band. A game with a single
  step opens instead on its live carousel, on the remembered answer.
  - One raised hand plays exactly the same setup again.
  - Holding a card for 1.2 s reopens that step, and the rail runs forward
    from there.
- **One count-in: the core's.** It shows "Starting in 3" (1 s when every
  seat is filled), with the game's start line in large text above it.
  Games run **no** 3-2-1 of their own.
- **One end: the core's band.**
  - **KEEP PLAYING** runs the same setup again, after the count-in.
  - **GO BACK** goes home.
  - If nobody chooses for 45 s, the band closes and the game goes home.
    Nothing counts down on screen.
  - When KEEP PLAYING is chosen the card sends `CardEvent::Replaying`, so
    the game can put away its results during the count-in.
  - Games draw no end buttons of their own.
- **Hold times come in three tiers** (`ui::hold`):

  | Tier | Constant | Time |
  |---|---|---|
  | Turn (a carousel's side card) | `TURN` | 0.8 s |
  | Turn (a carousel's arrow) | `ARROW` | 0.6 s |
  | Choose or press | `CHOOSE` | 1.2 s |
  | Back or leave | `BACK` | 1.5 s |
  | The grown-ups' chip | (card) | 2 s |

  The core keeps its own holds as they are: joining takes 1.6 s, and the
  ready check's raised hand takes 0.6 s.
- **Words.** The card shows only these:
  - the title (top left);
  - one goal line;
  - the question, when the rail has more than one step;
  - one line of "how" under the band.

  The core owns the join and ready lines. Players are named by colour only.
  **No speech from the game on the card.** The core speaks at most one
  line per visit, never back to back.
- **Grown-ups' settings** (lights, a look) go behind a small **GROWN-UPS**
  chip under the title (held for 2 s), never on a child's path. Its panel
  shows each setting's options side by side, the current one lit, and
  closes after 20 s untouched.
- **Memory is kept in memory only, until the app closes.** Nothing is
  written to the phone, and a fresh start opens on the defaults.
  Per-player answers are kept per seat colour.

## The API in brief

```rust
use dadtainment_sdk::ui::{CardEvent, Opt, PlayCard, Setting, Step};

let mut card = PlayCard::new("Hop home to the frog family!")        // the goal line
    .title(&[("LILY", pink), ("HOP", green)])                        // top left; also "BACK TO LILY HOP"
    .start_line("Hop home, little frog!", "Hop home together, little frogs!")
    .step(Step::group("pond", "Which pond?")
        .option(Opt::new("sunny", "Sunny Pond").blurb("...").image("cards/sunny.jpg").how("Jump to hop!"))
        .option(Opt::new("creek", "Sunset Creek").image("cards/creek.jpg"))
        .option(Opt::new("night", "Firefly Night").image("cards/night.jpg"))
        .default_id("sunny"));

// In new():
card.open(ctx);

// Every frame, in every state:
match card.update(ctx) {
    Some(CardEvent::Start) => { /* play: read card.answer("pond") */ }
    Some(CardEvent::Changed(key)) => { /* show the new answer live behind the card */ }
    Some(CardEvent::ToCard) => { /* back on the card: reset the round */ }
    Some(CardEvent::Custom(key)) => { /* your custom step is up: draw it */ }
    Some(CardEvent::Setting(key)) => { /* a grown-ups' setting changed */ }
    None => {}
}

// Once the round's celebration has had its moment:
card.round_over(ctx);
```

### Kinds of step

| Kind | Builder | Notes |
|---|---|---|
| Group | `Step::group(key, question)` | Chosen with the host's cursor. `.ordered()` stops the carousel wrapping round (for levels). |
| Per-player | `Step::per_player(key, question)` | Read each answer with `card.seat_answer(key, seat)`, which returns the default if that player hasn't chosen. |
| Conditional | `.when(\|a\| a.is("game", "bowling"))` | Two steps may share a key, each with its own options: "the length" is frames for bowling and rallies for table tennis. |
| On the seat count | `.when_seated(\|n\| n >= 2)` | Asked only while that many players are seated (Versus or Team up: only with two). It's checked again as players join or leave during the card. If the step being asked goes, the rail moves on to the next. If it comes back once the rail is past it, it shows with the earlier answers on its remembered (or default) answer, and holding it reopens it, and its chip grows in. The rail never jumps back. A hidden step keeps its answer. A seat counts until it has been empty for 5 s (the core's leave grace), so a moment out of view doesn't flick the step. |
| Custom (the hook) | `Step::custom(key, question)` | The card keeps the shell (question, chips, memory, ready check) and the game draws the step's content. When it's answered, call `card.custom_answer(ctx, id, chip_label)`. |
| Who's playing (shared) | `Step::who()` | Asks "Hi Maya?" with **That's me!** or **Someone else** (plays as a guest). It asks only players the core recognised who haven't confirmed, is skipped without profiles, and is never remembered. |
| Grown-ups' setting | `.setting(Setting::new("lights", "LIGHTS").option(...))` | Read it with `card.setting_value(key)`. |
| An option's own start line | `Opt::new(..).start_line("Let's bowl!", "Let's bowl together!")` | While that option is the answer, the core's count-in shows its line instead of the card's. The latest step's answer wins. |
| A suggested next answer | `card.suggest(key, id)` | Moves a group step's answer to option `id` after `open()`, for example the next level not yet played once a round ends (Peak Pursuit). The card redraws if it's up. Unknown ids are ignored. |

The rail is pure logic (`playcard::Rail`) and is unit-tested natively. Use
`Ctx::with_input` and `Ctx::next_frame` to drive a whole card in a test.

### Core pieces (protocol, behind `FLAG_CARD`)

All of these are additive: protocol 1 is unchanged, and games that don't
use the card keep working as before. The SDK sends the new ops only when
`ctx.has_card()` is true. On an older core it falls back to the plain
ready check, and KEEP PLAYING starts the round at once.

| Piece | What it does |
|---|---|
| `READY_CHECK` modes | `READY_HANDS` (1): every raised hand counts, as before. `READY_CHOOSING` (2): used on a card with choices left; the host's raise to take or drive the cursor is not a ready (see below). `READY_MARKED` (3): only the game's marks count. An older core reads 2 and 3 as "on". |
| `READY_MARK` (op 76) | Marks one player ready, for a per-player hold. |
| `COUNT_IN_LINE` (op 77) | The game's start line, shown with "Starting in N". |
| `MEMO_SET` (op 78) and `Input::memo` | The session memory, one store per game. It returns on the game's first frame each time it opens. |
| `END_CHOICE` 2 | The end band with the quiet 45 s time-out, which sets `FLAG_END_TIMEOUT` once. |
| `KEEP_CLEAR` (op 79), `Ctx::keep_clear` | An area the core's marks over heads keep off: the host's IN CONTROL badge, the join ring with "Join?", and the raised-hand reminder (engine `marks.rs`). Buttons are kept clear already. The card marks the carousel's cards, its "how" line and the grown-ups' panel. A mark goes over the head, else beside it, else just under the cards, else it shrinks away until there's room, always gliding. A panel over the whole screen hides the marks and the seats' line. |

In `READY_CHOOSING`, the host's raised hand counts only once their cursor
rests off every choice. While the host is holding a choice, nobody's
count-in runs. Taking a seat doesn't count as ready by itself: a second
raise does.

### Testing

- `cargo test -p dadtainment-sdk playcard` covers the rail logic (skipped,
  conditional, per-player, custom and who's-playing steps, express mode,
  memory, no step cap) and the card's flow (start, KEEP PLAYING, the
  time-out, an older core).
- In the engine, `cargo test seats::tests` covers the timing
  (`a_lone_player_plays_a_game_with_no_steps_within_six_seconds`: with one
  player and no steps, play starts within 6 s of walking up), the
  cursor-raise rule (`a_raise_that_drives_the_hosts_cursor_is_not_ready`),
  and readiness on per-player steps
  (`on_a_per_player_step_only_the_games_marks_are_ready`).
- On the desktop:
  - `DAD_AUTOPLAY=1 DAD_GAME=<id>` walks the rail. On a first visit it turns
    each carousel once, so memory has something to show.
  - Add `DAD_HOME_AT=<secs> DAD_NEXT_GAME=<id>` to see the express summary
    on a second visit.
