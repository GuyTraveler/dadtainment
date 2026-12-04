//! Keeping the core's marks over heads off what a game shows.
//!
//! The marks are the host's IN CONTROL badge (control.rs), the join ring
//! with "Join?" and the raised-hand reminder (seats.rs). What they avoid:
//! - every button the hands can hold;
//! - every area a game marks with op::KEEP_CLEAR: a carousel's cards (the
//!   middle one is the choice but no button), or a panel over the whole
//!   screen.
//!
//! A mark sits over the head. If that covers something, it moves beside the
//! head, on whichever side is clear and on screen (the outer side first,
//! away from a partner in the middle). With no clear side (a head up among
//! a carousel's cards), it shrinks away and grows back once there's room.
//! It glides between spots and never jumps. It comes back over the head
//! only once that is well clear, so it doesn't flicker at an edge.
//!
//! A panel over the whole screen (the grown-ups' panel) is "modal": every
//! mark and the seats' line along the bottom stay hidden while it's open.

use bevy::prelude::*;

use crate::gesture::HoverButton;
use crate::pose::PlayField;

/// An area (centred on the entity) the core's marks keep off, like a
/// button: a game's choice that isn't one, or its panel (op::KEEP_CLEAR).
#[derive(Component)]
pub struct KeepClear(pub Vec2);

/// This frame's areas to keep off (buttons and KeepClear, as the hands see
/// them: unscaled, gesture.rs), and whether one covers the whole screen.
#[derive(Resource, Default, Debug)]
pub struct KeepOut {
    pub rects: Vec<Rect>,
    pub modal: bool,
}

/// Gathers KeepOut before the marks are placed.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct KeepOutSystems;

/// Marks stay at least this far inside the screen's edges.
pub const EDGE: f32 = 40.0;
/// Coming back over the head needs this much room (no flicker).
const RETURN_MARGIN: f32 = 40.0;
/// Gliding and growing: the rate (1/s) of the eased approach.
const GLIDE: f32 = 8.0;

pub fn gather(
    field: Res<PlayField>,
    q: Query<
        (
            Option<&HoverButton>,
            Option<&KeepClear>,
            &GlobalTransform,
            &InheritedVisibility,
        ),
        Or<(With<HoverButton>, With<KeepClear>)>,
    >,
    mut out: ResMut<KeepOut>,
) {
    out.rects.clear();
    let screen = field.size.x * field.size.y;
    let mut modal = false;
    for (b, k, g, v) in &q {
        if !v.get() {
            continue;
        }
        let at = g.translation().truncate();
        // (A middle card can be both: a button of no size, kept clear.)
        for size in [b.map(|b| b.size), k.map(|k| k.0)].into_iter().flatten() {
            if size.x > 0.0 && size.y > 0.0 {
                out.rects.push(Rect::from_center_size(at, size));
            }
        }
        modal |= k.is_some_and(|k| k.0.x * k.0.y >= screen * 0.9);
    }
    out.modal = modal;
}

/// A mark's extent around its anchor (e.g. the badge's hexagon and its tag
/// under it).
#[derive(Clone, Copy, Debug)]
pub struct Foot {
    pub min: Vec2,
    pub max: Vec2,
}

impl Foot {
    pub fn rect(self, at: Vec2, margin: f32) -> Rect {
        Rect::from_corners(
            at + self.min - Vec2::splat(margin),
            at + self.max + Vec2::splat(margin),
        )
    }

    /// The anchor moved just enough for the whole mark to be on screen,
    /// EDGE inside its edges.
    pub fn on_screen(self, at: Vec2, half: Vec2) -> Vec2 {
        let lo = -half + Vec2::splat(EDGE) - self.min;
        let hi = half - Vec2::splat(EDGE) - self.max;
        Vec2::new(
            at.x.clamp(lo.x, hi.x.max(lo.x)),
            at.y.clamp(lo.y, hi.y.max(lo.y)),
        )
    }
}

/// Where a mark goes: `over` the head if that's clear, or beside the head
/// (`reach` to the side, at head height), or nowhere (None: tuck away).
/// `aside`: it was off the head last frame. Returns the spot and whether it
/// is off the head.
pub fn spot(
    over: Vec2,
    head: Vec2,
    reach: f32,
    half: Vec2,
    foot: Foot,
    rects: &[Rect],
    aside: bool,
) -> (Option<Vec2>, bool) {
    let covers = |at: Vec2, margin: f32| {
        rects
            .iter()
            .any(|r| !r.intersect(foot.rect(at, margin)).is_empty())
    };
    let over = foot.on_screen(over, half);
    if !covers(over, if aside { RETURN_MARGIN } else { 0.0 }) {
        return (Some(over), false);
    }
    let outer = if head.x < 0.0 { -1.0 } else { 1.0 };
    let y = head.y.min(over.y);
    let fits = |at: Vec2| foot.on_screen(at, half) == at;
    let beside = [outer, -outer]
        .map(|s| Vec2::new(head.x + s * reach, y))
        .into_iter()
        .find(|&at| fits(at) && !covers(at, 0.0));
    (
        beside.or_else(|| under(over, reach * 1.2, half, foot, rects)),
        true,
    )
}

/// Straight down from `over`, just under whatever it covers (a row of
/// cards, then the line under them), no more than `drop` below.
fn under(over: Vec2, drop: f32, half: Vec2, foot: Foot, rects: &[Rect]) -> Option<Vec2> {
    let mut at = over;
    for _ in 0..4 {
        let Some(r) = rects
            .iter()
            .find(|r| !r.intersect(foot.rect(at, 0.0)).is_empty())
        else {
            return (foot.on_screen(at, half) == at).then_some(at);
        };
        at.y = r.min.y - foot.max.y - 10.0;
        if over.y - at.y > drop {
            return None;
        }
    }
    None
}

/// A mark's place over time: its offset from over the head (eased), whether
/// it is off the head, and its size (eased; 0 when tucked away).
#[derive(Clone, Copy, Debug, Default)]
pub struct Place {
    off: Vec2,
    aside: bool,
    shown: bool,
    scale: f32,
}

impl Place {
    /// One frame: where the mark's anchor is and its size. Straight there
    /// the first frame it shows.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        over: Vec2,
        head: Vec2,
        reach: f32,
        half: Vec2,
        foot: Foot,
        keep: &KeepOut,
        dt: f32,
    ) -> (Vec2, f32) {
        let (at, aside) = if keep.modal {
            (None, true)
        } else {
            spot(over, head, reach, half, foot, &keep.rects, self.aside)
        };
        let k = if self.shown {
            1.0 - (-GLIDE * dt).exp()
        } else {
            1.0
        };
        if let Some(at) = at {
            self.off += (at - over - self.off) * k;
        }
        self.scale += (if at.is_some() { 1.0 } else { 0.0 } - self.scale) * k;
        self.aside = aside;
        self.shown = true;
        (over + self.off, self.scale)
    }

    /// The mark isn't up: the next time it shows, it starts in place.
    pub fn hide(&mut self) {
        self.shown = false;
    }

    /// Big enough to draw.
    pub fn visible(scale: f32) -> bool {
        scale > 0.02
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HALF: Vec2 = Vec2::new(960.0, 540.0);
    /// The badge: a hexagon (radius 34) and its tag under it.
    const BADGE: Foot = Foot {
        min: Vec2::new(-75.0, -75.0),
        max: Vec2::new(75.0, 34.0),
    };

    #[test]
    fn a_mark_moves_beside_the_head_off_a_card_and_tucks_away_with_no_room() {
        let head = Vec2::new(-150.0, 250.0);
        let over = Vec2::new(head.x, 350.0);
        let reach = 245.0;
        // Nothing under it: over the head.
        assert_eq!(
            spot(over, head, reach, HALF, BADGE, &[], false),
            (Some(over), false)
        );
        // The carousel's middle card under it: beside the head, the outer
        // (left) side, clear of it.
        let card = Rect::from_center_size(Vec2::new(0.0, 290.0), Vec2::new(300.0, 180.0));
        let (at, aside) = spot(over, head, reach, HALF, BADGE, &[card], false);
        let at = at.unwrap();
        assert!(aside && at.x < head.x - 150.0, "{at}");
        assert!(card.intersect(BADGE.rect(at, 0.0)).is_empty());
        // At the left edge, the inner side instead (on screen).
        let edge = Vec2::new(-880.0, 250.0);
        let left_card = Rect::from_center_size(Vec2::new(-860.0, 290.0), Vec2::new(300.0, 180.0));
        let at = spot(
            Vec2::new(edge.x, 350.0),
            edge,
            reach,
            HALF,
            BADGE,
            &[left_card],
            false,
        )
        .0
        .unwrap();
        assert!(
            at.x > edge.x && at.x + BADGE.min.x >= -HALF.x + EDGE,
            "{at}"
        );
        // A head up among the cards (side cards both sides too): just under
        // the row, clear of it...
        let row = [
            card,
            Rect::from_center_size(Vec2::new(-420.0, 280.0), Vec2::new(260.0, 140.0)),
            Rect::from_center_size(Vec2::new(120.0, 280.0), Vec2::new(260.0, 140.0)),
        ];
        let (at, aside) = spot(over, head, reach, HALF, BADGE, &row, false);
        let at = at.unwrap();
        assert!(
            aside && at.x == over.x && BADGE.rect(at, 0.0).max.y < 200.0,
            "{at}"
        );
        // ... unless the line under it is in the way too, and further down
        // is too far from the head: no spot (it tucks away).
        let mut crowded = row.to_vec();
        crowded.push(Rect::from_center_size(
            Vec2::new(0.0, 150.0),
            Vec2::new(900.0, 60.0),
        ));
        crowded.push(Rect::from_center_size(
            Vec2::new(0.0, 40.0),
            Vec2::new(900.0, 120.0),
        ));
        assert_eq!(
            spot(over, head, reach, HALF, BADGE, &crowded, false),
            (None, true)
        );
        // Once aside, it comes back only when well clear (no flicker).
        let near = Rect::from_center_size(
            Vec2::new(over.x + 75.0 + 20.0 + 50.0, over.y),
            Vec2::new(100.0, 100.0),
        );
        assert!(spot(over, head, reach, HALF, BADGE, &[near], true).1);
        assert!(!spot(over, head, reach, HALF, BADGE, &[near], false).1);
        let far = Rect::from_center_size(
            Vec2::new(over.x + 75.0 + 60.0 + 50.0, over.y),
            Vec2::new(100.0, 100.0),
        );
        assert!(!spot(over, head, reach, HALF, BADGE, &[far], true).1);
    }

    #[test]
    fn a_mark_is_never_cut_by_the_screen_edge() {
        // A tall player's head right at the top corner.
        let head = Vec2::new(-940.0, 600.0);
        let (at, _) = spot(head, head, 245.0, HALF, BADGE, &[], false);
        let r = BADGE.rect(at.unwrap(), 0.0);
        assert!(
            r.min.x >= -HALF.x + EDGE - 0.01 && r.max.y <= HALF.y - EDGE + 0.01,
            "{r:?}"
        );
    }

    #[test]
    fn a_mark_glides_and_a_whole_screen_panel_tucks_it_away() {
        let head = Vec2::new(-150.0, 250.0);
        let over = Vec2::new(head.x, 350.0);
        let mut p = Place::default();
        let open = KeepOut::default();
        // First frame: straight there, full size.
        assert_eq!(
            p.step(over, head, 245.0, HALF, BADGE, &open, 1.0 / 30.0),
            (over, 1.0)
        );
        // A card appears under it: it glides (no jump) towards the side.
        let card = KeepOut {
            rects: vec![Rect::from_center_size(
                Vec2::new(0.0, 290.0),
                Vec2::new(300.0, 180.0),
            )],
            modal: false,
        };
        let (a, _) = p.step(over, head, 245.0, HALF, BADGE, &card, 1.0 / 30.0);
        assert!(a.x < over.x && a.x > over.x - 100.0, "{a}");
        // The panel: it shrinks away smoothly, then is gone.
        let panel = KeepOut {
            rects: vec![Rect::from_center_size(Vec2::ZERO, HALF * 2.0)],
            modal: true,
        };
        let (_, s1) = p.step(over, head, 245.0, HALF, BADGE, &panel, 1.0 / 30.0);
        assert!(s1 < 1.0 && s1 > 0.5);
        let mut s = s1;
        for _ in 0..30 {
            s = p.step(over, head, 245.0, HALF, BADGE, &panel, 1.0 / 30.0).1;
        }
        assert!(!Place::visible(s));
    }
}
