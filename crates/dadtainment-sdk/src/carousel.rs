//! A carousel of cards for choosing among options: the home screen's
//! games carousel (src/home.rs) for game modules, so every left-right
//! choice works the same way. Only for three or more options: a two-way
//! choice stays two cards or buttons side by side, where both are seen at
//! once.
//!
//! The middle card is big and lit; its neighbours sit smaller, dimmed and
//! a little lower at the sides, tilted along a gentle arc; cards further
//! out are out of sight. It turns with an eased slide and wraps round
//! (unless `wrap` is off: ordered choices like levels). Like every
//! button, only the host's cursor (docs/PLAYERS.md) works it: holding a
//! side card or an arrow turns it (they keep stepping while held), and holding the middle
//! card chooses it. A menu whose start is the core's ready check sets no
//! choosing hold instead: the card in the middle simply is the choice
//! ([`CarouselEvent::Settled`]). Left/Right keys turn it on the desktop;
//! Enter chooses.
//!
//! The caller draws each card's content as children of [`Carousel::card`]
//! (centred, within `style.card`, at z 0.1..0.6); the carousel draws the
//! frame under it and the veil and hold bar over it.

use crate::ui::ink;
use crate::{Color, Ctx, Node, Shape, Tf, Vec2, mix, shade};

/// Holding a side card turns the carousel; the arrows step a little faster
/// (ui::hold's tiers).
const SIDE_HOLD: f32 = crate::ui::hold::TURN;
const ARROW_HOLD: f32 = crate::ui::hold::ARROW;
const ARROW_R: f32 = 56.0;
/// Past this far from the middle (in cards), a card is out of sight.
const SHOWN: f32 = 1.3;

/// Where a carousel sits and how it looks. Start from [`CarouselStyle::new`]
/// and change what differs.
#[derive(Clone, Copy, Debug)]
pub struct CarouselStyle {
    /// The middle card's centre.
    pub center: Vec2,
    /// A card's size at scale 1 (the caller's content fits this).
    pub card: Vec2,
    pub middle_scale: f32,
    pub side_scale: f32,
    /// How far from the middle the side cards sit, and how much lower.
    pub side_x: f32,
    pub arc_drop: f32,
    /// The side cards' tilt (radians) along the arc.
    pub tilt: f32,
    /// Where the arrows sit from the middle card's centre: out past the
    /// side cards by default (`arrow_x` 0: no arrows).
    pub arrow_x: f32,
    pub arrow_y: f32,
    pub z: f32,
    /// Holding the middle card this long chooses it; `None`: the middle
    /// card is the choice as it arrives (the start is the ready check).
    pub choose_hold: Option<f32>,
    /// Wraps round from the last card to the first (with three or more).
    pub wrap: bool,
    /// Dots under the middle card for where you are.
    pub dots: bool,
    /// The frame's rim (left to right), its panel (top to bottom), and the
    /// accent: the middle card's ring, hold bar and the arrows.
    pub rim: (Color, Color),
    pub panel: (Color, Color),
    pub accent: Color,
    pub radius: f32,
}

impl CarouselStyle {
    /// Cards of `card` size around `center`, in the shared gold look.
    pub fn new(center: Vec2, card: Vec2) -> Self {
        let (middle_scale, side_scale) = (1.0, 0.62);
        let side_x = card.x * (middle_scale + side_scale) * 0.5 + 50.0;
        CarouselStyle {
            center,
            card,
            middle_scale,
            side_scale,
            side_x,
            arc_drop: card.y * 0.16,
            tilt: 0.06,
            arrow_x: side_x + card.x * side_scale * 0.5 + ARROW_R + 24.0,
            arrow_y: -card.y * 0.16,
            z: crate::ui::z::HUD,
            choose_hold: Some(crate::ui::hold::CHOOSE),
            wrap: true,
            dots: true,
            rim: (Color::srgb(1.0, 0.9, 0.45), Color::srgb(1.0, 0.72, 0.2)),
            panel: (Color::srgb(0.14, 0.13, 0.18), Color::srgb(0.06, 0.05, 0.08)),
            accent: crate::ui::gold(),
            radius: 30.0,
        }
    }

    /// Moves the side cards (and the arrows with them).
    pub fn with_side_x(mut self, side_x: f32) -> Self {
        self.arrow_x += side_x - self.side_x;
        self.side_x = side_x;
        self
    }
}

/// What happened this frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CarouselEvent {
    /// The carousel came to rest with a new card in the middle.
    Settled(usize),
    /// The middle card was held (or Enter pressed): chosen.
    Chosen(usize),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Role {
    Middle,
    Side,
    Hidden,
}

struct Slot {
    node: Node,
    ring: Node,
    veil: Node,
    bar: Node,
    role: Option<Role>,
    lift: f32,
    progress: f32,
    /// The keep-clear area last sent (op::KEEP_CLEAR).
    clear: Vec2,
}

struct Arrow {
    node: Node,
    fill: Node,
    shown: bool,
    progress: f32,
}

pub struct Carousel {
    /// Everything hangs off this (hide or move it whole).
    pub root: Node,
    style: CarouselStyle,
    slots: Vec<Slot>,
    /// Left, right.
    arrows: Vec<Arrow>,
    lit_dot: Option<Node>,
    /// The step wanted in the middle (wrapping: modulo the count) and
    /// where the carousel is on its way there, in cards.
    target: i32,
    pos: f32,
    settled: usize,
}

impl Carousel {
    /// `count` cards with card `start` in the middle.
    pub fn spawn(ctx: &mut Ctx, style: CarouselStyle, count: usize, start: usize) -> Carousel {
        let count = count.max(1);
        let start = start.min(count - 1);
        let root = ctx.spawn_empty(None, Tf::at(0.0, 0.0, style.z));
        let size = style.card;
        let r = style.radius;
        // One frame, ring, veil and bar mesh, shared by every card.
        let mut frame = Shape::new();
        frame.glow(
            Vec2::new(0.0, -size.y * 0.08),
            size * 0.66,
            Color::srgba(0.0, 0.0, 0.0, 0.5),
            Color::srgba(0.0, 0.0, 0.0, 0.0),
        );
        frame.rounded_rect(Vec2::ZERO, size + Vec2::splat(18.0), r + 9.0, ink(), ink());
        let half = size.x * 0.5 + 6.0;
        let (rl, rr) = style.rim;
        frame.poly_with(
            &Shape::rounded_rect_points(Vec2::ZERO, size + Vec2::splat(12.0), r + 6.0),
            |p| mix(rl, rr, (p.x / half * 0.5 + 0.5).clamp(0.0, 1.0)),
        );
        frame.poly_vgrad(
            &Shape::rounded_rect_points(Vec2::ZERO, size, r),
            style.panel.0,
            style.panel.1,
        );
        let mut ring = Shape::new();
        ring.glow(
            Vec2::ZERO,
            size * 0.8,
            style.accent.with_alpha(0.3),
            style.accent.with_alpha(0.0),
        );
        let outer = Shape::rounded_rect_points(Vec2::ZERO, size + Vec2::splat(34.0), r + 17.0);
        let inner = Shape::rounded_rect_points(Vec2::ZERO, size + Vec2::splat(20.0), r + 10.0);
        let lit = mix(style.accent, Color::WHITE, 0.3);
        for i in 0..outer.len() {
            let j = (i + 1) % outer.len();
            ring.quad(
                [outer[i], outer[j], inner[j], inner[i]],
                [lit, lit, style.accent, style.accent],
            );
        }
        let mut veil = Shape::new();
        veil.poly(
            &Shape::rounded_rect_points(Vec2::ZERO, size + Vec2::splat(12.0), r + 6.0),
            Color::srgba(0.03, 0.03, 0.05, 0.55),
        );
        let mut bar = Shape::new();
        bar.rounded_rect(
            Vec2::new(0.5, 0.0),
            Vec2::new(1.0, 10.0),
            0.0,
            mix(style.accent, Color::WHITE, 0.4),
            style.accent,
        );
        let (frame, ring, veil, bar) = (
            ctx.mesh(&frame, false),
            ctx.mesh(&ring, false),
            ctx.mesh(&veil, false),
            ctx.mesh(&bar, false),
        );
        let slots = (0..count)
            .map(|_| {
                let node = ctx.spawn_empty(Some(root), Tf::at_v(style.center, 0.0));
                let ring = ctx.spawn_mesh(ring, Some(node), Tf::at(0.0, 0.0, -0.3));
                ctx.spawn_mesh(frame, Some(node), Tf::at(0.0, 0.0, 0.0));
                let veil = ctx.spawn_mesh(veil, Some(node), Tf::at(0.0, 0.0, 0.8));
                let bar = ctx.spawn_mesh(
                    bar,
                    Some(node),
                    Tf::at(-(size.x - 60.0) * 0.5, -size.y * 0.5 + 14.0, 0.9)
                        .scaled_xy(Vec2::new(0.0, 1.0)),
                );
                Slot {
                    node,
                    ring,
                    veil,
                    bar,
                    role: None,
                    lift: 0.0,
                    progress: 0.0,
                    clear: Vec2::ZERO,
                }
            })
            .collect();
        // Round arrows past the side cards.
        let mut arrows = Vec::new();
        if count >= 2 && style.arrow_x > 0.0 {
            for side in [-1.0f32, 1.0] {
                let mut s = Shape::new();
                s.glow(
                    Vec2::new(0.0, -8.0),
                    Vec2::splat(ARROW_R * 1.5),
                    Color::srgba(0.0, 0.0, 0.0, 0.45),
                    Color::srgba(0.0, 0.0, 0.0, 0.0),
                );
                s.circle(Vec2::ZERO, ARROW_R + 8.0, ink());
                s.circle(Vec2::ZERO, ARROW_R + 4.0, style.accent);
                s.circle(Vec2::ZERO, ARROW_R - 2.0, shade(style.panel.0, 1.2));
                let mut fill = Shape::new();
                fill.circle(Vec2::ZERO, ARROW_R - 2.0, style.accent.with_alpha(0.85));
                let mut chevron = Shape::new();
                let tip = Vec2::new(side * 16.0, 0.0);
                for dy in [-24.0, 24.0] {
                    chevron.capsule(tip, Vec2::new(-side * 14.0, dy), 13.0, Color::WHITE);
                }
                let (s, fill, chevron) = (
                    ctx.mesh(&s, false),
                    ctx.mesh(&fill, false),
                    ctx.mesh(&chevron, false),
                );
                let at = style.center + Vec2::new(side * style.arrow_x, style.arrow_y);
                let node = ctx.spawn_mesh(s, Some(root), Tf::at_v(at, 1.0));
                let fill = ctx.spawn_mesh(fill, Some(node), Tf::at(0.0, 0.0, 0.1).scaled(0.0));
                ctx.spawn_mesh(chevron, Some(node), Tf::at(0.0, 0.0, 0.2));
                ctx.button(node, Vec2::splat(ARROW_R * 2.4), ARROW_HOLD);
                arrows.push(Arrow {
                    node,
                    fill,
                    shown: true,
                    progress: 0.0,
                });
            }
        }
        // Dots under the middle card.
        let mut lit_dot = None;
        if count >= 2 && style.dots {
            let y = style.center.y - size.y * style.middle_scale * 0.5 - 40.0;
            let mut dots = Shape::new();
            for i in 0..count {
                dots.circle(
                    Vec2::new(Self::dot_x(count, i), 0.0),
                    8.0,
                    Color::srgba(1.0, 1.0, 1.0, 0.35),
                );
            }
            let mut lit = Shape::new();
            lit.glow(
                Vec2::ZERO,
                Vec2::splat(20.0),
                style.accent.with_alpha(0.5),
                style.accent.with_alpha(0.0),
            );
            lit.circle(Vec2::ZERO, 9.0, Color::WHITE);
            let (dots, lit) = (ctx.mesh(&dots, false), ctx.mesh(&lit, false));
            ctx.spawn_mesh(dots, Some(root), Tf::at(style.center.x, y, 0.5));
            lit_dot = Some(ctx.spawn_mesh(
                lit,
                Some(root),
                Tf::at(style.center.x + Self::dot_x(count, start), y, 0.6),
            ));
        }
        let mut c = Carousel {
            root,
            style,
            slots,
            arrows,
            lit_dot,
            target: start as i32,
            pos: start as f32,
            settled: start,
        };
        c.layout(ctx);
        c
    }

    fn dot_x(count: usize, i: usize) -> f32 {
        (i as f32 - (count as f32 - 1.0) * 0.5) * 34.0
    }

    /// The node to hang card `index`'s content on.
    pub fn card(&self, index: usize) -> Node {
        self.slots[index].node
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    fn wraps(&self) -> bool {
        self.style.wrap && self.slots.len() >= 3
    }

    /// The card in the middle (or on its way there).
    pub fn centre(&self) -> usize {
        self.target.rem_euclid(self.slots.len() as i32) as usize
    }

    /// Turns by `by` cards (a tick for each step).
    pub fn turn(&mut self, ctx: &mut Ctx, by: i32) {
        let target = if self.wraps() {
            self.target + by
        } else {
            (self.target + by).clamp(0, self.slots.len() as i32 - 1)
        };
        if target != self.target {
            self.target = target;
            ctx.sound("core:tick", 0.35);
        }
    }

    /// Puts card `index` in the middle at once (start options, autoplay).
    pub fn set_centre(&mut self, ctx: &mut Ctx, index: usize) {
        let index = index.min(self.slots.len() - 1);
        self.target = index as i32;
        self.pos = index as f32;
        self.settled = index;
        self.layout(ctx);
    }

    /// Where card `index` sits: 0 in the middle, -1 / +1 beside it
    /// (wrapping: the nearest way round).
    fn offset(&self, index: usize) -> f32 {
        offset(self.slots.len(), self.wraps(), self.pos, index)
    }

    /// Call every frame: turns with the host's holds and the keys, eases
    /// round, and says when a card settles in the middle or is chosen.
    pub fn update(&mut self, ctx: &mut Ctx) -> Option<CarouselEvent> {
        let mut event = None;
        for (k, by) in [(0, -1), (1, 1)] {
            if self
                .arrows
                .get(k)
                .is_some_and(|a| a.shown && ctx.pressed(a.node))
            {
                self.turn(ctx, by);
            }
        }
        if ctx.key_left() {
            self.turn(ctx, -1);
        }
        if ctx.key_right() {
            self.turn(ctx, 1);
        }
        let choosable = self.style.choose_hold.is_some();
        for i in 0..self.slots.len() {
            if !ctx.pressed(self.slots[i].node) {
                continue;
            }
            match self.slots[i].role {
                Some(Role::Middle) if choosable => event = Some(CarouselEvent::Chosen(i)),
                Some(Role::Side) => {
                    let d = self.offset(i);
                    self.turn(ctx, d.signum() as i32);
                }
                _ => {}
            }
        }
        if choosable && ctx.key_enter() {
            event = Some(CarouselEvent::Chosen(self.centre()));
        }
        // Ease towards the wanted card (quick, with no overshoot).
        let target = self.target as f32;
        self.pos += (target - self.pos) * (1.0 - (-ctx.dt() * 9.0).exp());
        if (target - self.pos).abs() < 1e-3 {
            self.pos = target;
        }
        self.layout(ctx);
        if event.is_none() && (target - self.pos).abs() < 0.05 && self.centre() != self.settled {
            self.settled = self.centre();
            event = Some(CarouselEvent::Settled(self.settled));
        }
        event
    }

    fn layout(&mut self, ctx: &mut Ctx) {
        let st = self.style;
        let (t, dt) = (ctx.time(), ctx.dt());
        for i in 0..self.slots.len() {
            let d = self.offset(i);
            let a = d.abs();
            let near = a.min(1.0);
            let role = if a < 0.5 {
                Role::Middle
            } else if a < SHOWN {
                Role::Side
            } else {
                Role::Hidden
            };
            let slot = &mut self.slots[i];
            if slot.role != Some(role) {
                slot.role = Some(role);
                ctx.set_visible(slot.node, role != Role::Hidden);
                ctx.set_visible(slot.ring, role == Role::Middle);
                ctx.set_visible(slot.veil, role == Role::Side);
                // The hand's hot area: the card's size (none while hidden,
                // nor on a middle card that isn't chosen by a hold). A side
                // card tucked behind the middle one takes only as wide a
                // band as it shows, so the two never overlap.
                let side = st.card * st.side_scale;
                let shows = 2.0 * (st.side_x - st.card.x * st.middle_scale * 0.5);
                let (size, hold) = match (role, st.choose_hold) {
                    (Role::Middle, Some(h)) => (st.card * st.middle_scale, h),
                    (Role::Side, _) => (Vec2::new(side.x.min(shows).max(0.0), side.y), SIDE_HOLD),
                    _ => (Vec2::ZERO, 1.0),
                };
                ctx.button(slot.node, size, hold);
            }
            // The core's head marks keep off the cards as seen: a middle
            // card that is the choice but no button, and a side card's
            // whole face (its hot band is narrower). (Sent once the core
            // says it has the card's pieces: not before the first input.)
            let clear = match role {
                Role::Middle if st.choose_hold.is_none() => st.card * st.middle_scale,
                Role::Side => st.card * st.side_scale,
                _ => Vec2::ZERO,
            };
            if clear != slot.clear && ctx.has_card() {
                slot.clear = clear;
                ctx.keep_clear(slot.node, clear);
            }
            if role == Role::Hidden {
                continue;
            }
            let (progress, hovered) = ctx.button_state(slot.node);
            let want = if hovered && role == Role::Middle && st.choose_hold.is_some() {
                1.0
            } else {
                0.0
            };
            slot.lift += (want - slot.lift) * (1.0 - (-dt * 10.0).exp());
            // Middle: big, floating gently, lifting under the cursor. Sides:
            // smaller, lower and tilted along the arc.
            let past = (a - 1.0).max(0.0);
            let scale = st.middle_scale + (st.side_scale - st.middle_scale) * near - 0.15 * past;
            let x = d.signum() * (st.side_x * near + st.side_x * 0.5 * past);
            let float = (t * 1.3 + i as f32 * 1.7).sin() * 5.0 * (1.0 - near);
            let y = -st.arc_drop * near + float + slot.lift * 14.0;
            let tf = Tf::at_v(st.center + Vec2::new(x, y), -2.0 * a)
                .rotated(-d.clamp(-SHOWN, SHOWN) * st.tilt)
                .scaled(scale * (1.0 + slot.lift * 0.04));
            ctx.set_transform(slot.node, tf);
            if (progress - slot.progress).abs() > 1e-3 {
                slot.progress = progress;
                let w = st.card.x - 60.0;
                ctx.set_transform(
                    slot.bar,
                    Tf::at(-w * 0.5, -st.card.y * 0.5 + 14.0, 0.9)
                        .scaled_xy(Vec2::new(w * progress, 1.0)),
                );
            }
        }
        // Without wrapping, no arrow past the ends.
        let n = self.slots.len() as i32;
        let wraps = self.wraps();
        for (k, a) in self.arrows.iter_mut().enumerate() {
            let shown = wraps
                || if k == 0 {
                    self.target > 0
                } else {
                    self.target < n - 1
                };
            if shown != a.shown {
                a.shown = shown;
                ctx.set_visible(a.node, shown);
                ctx.button(
                    a.node,
                    if shown {
                        Vec2::splat(ARROW_R * 2.4)
                    } else {
                        Vec2::ZERO
                    },
                    ARROW_HOLD,
                );
            }
            let (progress, _) = ctx.button_state(a.node);
            if (progress - a.progress).abs() > 1e-3 {
                a.progress = progress;
                ctx.set_transform(a.fill, Tf::at(0.0, 0.0, 0.1).scaled(progress));
            }
        }
        if let Some(dot) = self.lit_dot {
            let y = st.center.y - st.card.y * st.middle_scale * 0.5 - 40.0;
            let n = self.slots.len();
            ctx.set_transform(
                dot,
                Tf::at(st.center.x + Self::dot_x(n, self.centre()), y, 0.6),
            );
        }
    }

    pub fn set_visible(&self, ctx: &mut Ctx, on: bool) {
        ctx.set_visible(self.root, on);
    }

    /// Removes the carousel and the content hung on its cards.
    pub fn despawn(self, ctx: &mut Ctx) {
        ctx.despawn(self.root);
    }
}

/// Where card `index` of `count` sits with the carousel at `pos`.
fn offset(count: usize, wraps: bool, pos: f32, index: usize) -> f32 {
    if !wraps {
        return index as f32 - pos;
    }
    let n = count as f32;
    let d = (index as f32 - pos).rem_euclid(n);
    if d > n * 0.5 { d - n } else { d }
}

#[cfg(test)]
mod tests {
    use super::offset;

    #[test]
    fn it_wraps_round() {
        // In place: the middle card, one each side; a step on (from either
        // side of zero), and halfway there.
        assert_eq!([0, 1, 2].map(|i| offset(3, true, 0.0, i)), [0.0, 1.0, -1.0]);
        assert_eq!([0, 1, 2].map(|i| offset(3, true, 1.0, i)), [-1.0, 0.0, 1.0]);
        assert_eq!(
            [0, 1, 2].map(|i| offset(3, true, -1.0, i)),
            [1.0, -1.0, 0.0]
        );
        assert_eq!(offset(3, true, 0.5, 0), -0.5);
        assert_eq!(offset(3, true, 0.5, 1), 0.5);
        // Five: two each side.
        assert_eq!(
            [0, 1, 2, 3, 4].map(|i| offset(5, true, 0.0, i)),
            [0.0, 1.0, 2.0, -2.0, -1.0]
        );
    }

    #[test]
    fn without_wrapping_it_stops_at_the_ends() {
        // The first card has nothing on its left; the last none on its right.
        assert_eq!([0, 1, 2].map(|i| offset(3, false, 0.0, i)), [0.0, 1.0, 2.0]);
        assert_eq!(
            [0, 1, 2].map(|i| offset(3, false, 0.5, i)),
            [-0.5, 0.5, 1.5]
        );
        assert_eq!(
            [0, 1, 2].map(|i| offset(3, false, 2.0, i)),
            [-2.0, -1.0, 0.0]
        );
    }
}
