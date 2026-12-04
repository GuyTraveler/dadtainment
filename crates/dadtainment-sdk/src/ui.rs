//! Shared look and feel for game modules: the palette, draw layers,
//! ticket-shaped hold-to-press buttons, the carousel for choosing among
//! options, bobbing titles and big announcements (the same ones the
//! core's own screens use).

use crate::{Color, Ctx, Node, Shape, Tf, Vec2, mix, shade};

pub use crate::carousel::{Carousel, CarouselEvent, CarouselStyle};
pub use crate::playcard::{Answers, CardEvent, Opt, PlayCard, Setting, Step};

/// How long a hand holds still on something to work it, in three tiers,
/// the same in every game (docs/SETUP.md). The core's own holds stay as
/// they are: taking a seat 1.6 s, the ready check's raised hand 0.6 s.
pub mod hold {
    /// Turning: a carousel's side card, a step along.
    pub const TURN: f32 = 0.8;
    /// A carousel's round arrow (a little quicker than its side card).
    pub const ARROW: f32 = 0.6;
    /// Choosing or pressing: a card, a chip, a button.
    pub const CHOOSE: f32 = 1.2;
    /// Going back or leaving (and the grown-ups' chip: not for little hands).
    pub const BACK: f32 = 1.5;
}

/// One colour per player slot (avatars, labels, chips): the core's
/// srgb(1.0, 0.33, 0.38), (0.22, 0.62, 1.0), (0.26, 0.86, 0.47),
/// (0.72, 0.47, 1.0), in linear RGB.
pub const PLAYER_COLORS: [Color; 4] = [
    Color([1.0, 0.088_982, 0.119_28, 1.0]),
    Color([0.039_682, 0.342_392, 1.0, 1.0]),
    Color([0.054_972, 0.710_566, 0.187_317, 1.0]),
    Color([0.477, 0.187_317, 1.0, 1.0]),
];

pub fn cream() -> Color {
    Color::srgb(1.0, 0.95, 0.82)
}
pub fn gold() -> Color {
    Color::srgb(1.0, 0.78, 0.18)
}
/// Soft, quiet text for small details under a celebration (a score, a
/// count, a personal best): readable but never the headline.
pub fn muted() -> Color {
    Color::srgba(0.86, 0.84, 0.8, 0.78)
}
pub fn ink() -> Color {
    Color::srgb(0.16, 0.06, 0.1)
}
pub fn popcorn_red() -> Color {
    Color::srgb(0.88, 0.12, 0.16)
}

/// Draw order (z) of the core's layers: a game's art goes between them.
pub mod z {
    pub const STAGE: f32 = 0.0;
    pub const STAGE_FRONT: f32 = 2.0;
    /// The core draws the players' avatars here.
    pub const AVATAR: f32 = 10.0;
    pub const BEHIND_HUD: f32 = 20.0;
    pub const EFFECT: f32 = 50.0;
    pub const HUD: f32 = 60.0;
    pub const OVERLAY: f32 = 70.0;
}

/// A ticket-shaped hold-to-press button: red with a gold border, filling
/// with gold while a hand holds it.
pub struct Ticket {
    pub node: Node,
    fill: Node,
    width: f32,
}

impl Ticket {
    pub fn spawn(
        ctx: &mut Ctx,
        label: &str,
        pos: Vec2,
        size: Vec2,
        hold_secs: f32,
        z: f32,
    ) -> Ticket {
        let mut back = Shape::new();
        back.glow(
            Vec2::new(0.0, -14.0),
            Vec2::new(size.x * 0.6, size.y * 0.7),
            Color::srgba(0.0, 0.0, 0.0, 0.4),
            Color::srgba(0.0, 0.0, 0.0, 0.0),
        );
        back.rounded_rect(Vec2::ZERO, size + Vec2::splat(14.0), 30.0, ink(), ink());
        back.rounded_rect(
            Vec2::ZERO,
            size + Vec2::splat(8.0),
            27.0,
            Color::srgb(1.0, 0.9, 0.45),
            shade(gold(), 0.8),
        );
        back.rounded_rect(
            Vec2::ZERO,
            size - Vec2::splat(4.0),
            22.0,
            Color::srgb(0.95, 0.25, 0.25),
            shade(popcorn_red(), 0.7),
        );
        // Ticket stub perforation.
        for k in 0..6 {
            back.circle(
                Vec2::new(
                    size.x * 0.5 - 70.0,
                    -size.y * 0.4 + k as f32 * size.y * 0.16,
                ),
                4.0,
                Color::srgba(1.0, 0.9, 0.7, 0.6),
            );
        }
        let mut fill = Shape::new();
        fill.rounded_rect(
            Vec2::new(0.5, 0.0),
            Vec2::new(1.0, size.y - 12.0),
            0.0,
            Color::srgba(1.0, 0.92, 0.45, 0.85),
            Color::srgba(1.0, 0.75, 0.2, 0.85),
        );
        let back = ctx.mesh(&back, false);
        let fill_mesh = ctx.mesh(&fill, false);
        let node = ctx.spawn_mesh(back, None, Tf::at_v(pos, z));
        let width = size.x - 12.0;
        let fill = ctx.spawn_mesh(
            fill_mesh,
            Some(node),
            Tf::at(-width * 0.5, 0.0, 0.1).scaled_xy(Vec2::new(0.0, 1.0)),
        );
        // Fits the ticket: the display font averages ~0.5 em per character.
        let text_size = (size.y * 0.5)
            .min(66.0)
            .min((size.x - 40.0) / (0.5 * label.chars().count().max(1) as f32));
        ctx.spawn_text(
            label,
            text_size,
            Color::WHITE,
            4.0,
            Some(node),
            Tf::at(0.0, 0.0, 0.5),
        );
        ctx.button(node, size, hold_secs);
        Ticket { node, fill, width }
    }

    /// Fills with the hold progress (call every frame).
    pub fn update(&self, ctx: &mut Ctx) {
        let (progress, hovered) = ctx.button_state(self.node);
        let pulse = if hovered {
            1.0 + 0.02 * (ctx.time() * 12.0).sin()
        } else {
            1.0
        };
        ctx.set_transform(
            self.fill,
            Tf::at(-self.width * 0.5, 0.0, 0.1).scaled_xy(Vec2::new(self.width * progress, pulse)),
        );
    }

    pub fn pressed(&self, ctx: &Ctx) -> bool {
        ctx.pressed(self.node)
    }
}

/// Bobs a node gently (titles).
pub struct Bob {
    pub node: Node,
    pub base: Vec2,
    pub z: f32,
    pub phase: f32,
}

impl Bob {
    pub fn update(&self, ctx: &mut Ctx) {
        let t = ctx.time();
        let tf = Tf::at_v(
            self.base + Vec2::new(0.0, (t * 1.6 + self.phase).sin() * 10.0),
            self.z,
        )
        .rotated((t * 1.1 + self.phase).sin() * 0.03);
        ctx.set_transform(self.node, tf);
    }
}

/// Big centred messages that scale in, hold and shrink away. One message
/// to a place: a new one replaces any still showing where it would overlap
/// (never two lines drawn over each other).
#[derive(Default)]
pub struct Announcer {
    /// Node, place, age, life, half height.
    items: Vec<(Node, Vec2, f32, f32, f32)>,
}

impl Announcer {
    pub fn say(&mut self, ctx: &mut Ctx, text: &str, color: Color, size: f32, y: f32, life: f32) {
        let pos = Vec2::new(0.0, y);
        let half = size * 0.45 * text.lines().count().max(1) as f32;
        self.items.retain(|(n, p, _, _, h)| {
            let overlaps = (p.y - y).abs() < h + half;
            if overlaps {
                ctx.despawn(*n);
            }
            !overlaps
        });
        let n = ctx.spawn_text(
            text,
            size,
            color,
            7.0,
            None,
            Tf::at_v(pos, z::OVERLAY).scaled(1.6),
        );
        self.items.push((n, pos, 0.0, life, half));
    }

    pub fn update(&mut self, ctx: &mut Ctx) {
        let dt = ctx.dt();
        self.items.retain_mut(|(n, pos, age, life, _)| {
            *age += dt;
            if *age > *life {
                ctx.despawn(*n);
                return false;
            }
            let s = if *age < 0.25 {
                let k = *age / 0.25;
                1.0 + (1.0 - k) * 0.6 - (k * core::f32::consts::PI).sin() * 0.15
            } else if *age > *life - 0.25 {
                ((*life - *age) / 0.25).max(0.01)
            } else {
                1.0
            };
            ctx.set_transform(*n, Tf::at_v(*pos, z::OVERLAY).scaled(s));
            true
        });
    }

    /// Removes every message (changing screens).
    pub fn clear(&mut self, ctx: &mut Ctx) {
        for (n, ..) in self.items.drain(..) {
            ctx.despawn(n);
        }
    }
}

/// A light tint of a player's colour (labels on dark backgrounds).
pub fn player_light(slot: usize) -> Color {
    mix(PLAYER_COLORS[slot % 4], Color::WHITE, 0.35)
}

/// The on-screen name of a player slot: its colour ("Red", "Blue",
/// "Green", "Purple"). Players are told apart by colour, never by a
/// number, so captions say "Red's turn!" rather than "P1's turn!".
pub fn player_name(slot: usize) -> &'static str {
    ["Red", "Blue", "Green", "Purple"][slot % 4]
}
