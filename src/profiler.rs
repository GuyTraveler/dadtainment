//! Opt-in span profiler (`cargo build --features profile`) for platforms
//! where no sampling profiler is available (e.g. Samsung phones, whose
//! kernels block perf events). With Bevy's `trace` feature every system,
//! schedule and render stage is a tracing span; this layer sums the time
//! spent inside each and logs the top spans every few seconds.
//!
//! Times are inclusive (a schedule's time includes its systems).

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use bevy::log::BoxedLayer;
use bevy::log::tracing_subscriber::Layer;
use bevy::log::tracing_subscriber::layer::Context;
use bevy::log::tracing_subscriber::registry::LookupSpan;
use bevy::prelude::*;
use bevy::utils::tracing::field::{Field, Visit};
use bevy::utils::tracing::{Subscriber, span};

const REPORT_EVERY_SECS: f32 = 5.0;
const TOP: usize = 250;

type Totals = Arc<Mutex<HashMap<String, (u64, u64)>>>;

fn totals() -> &'static Totals {
    static TOTALS: OnceLock<Totals> = OnceLock::new();
    TOTALS.get_or_init(Default::default)
}

/// For `LogPlugin::custom_layer`.
pub fn layer(app: &mut App) -> Option<BoxedLayer> {
    app.add_systems(Last, report);
    Some(Box::new(SpanTimer))
}

struct SpanName(String);
struct Entered(Instant);

struct NameVisitor(String);

impl Visit for NameVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        let _ = write!(
            self.0,
            "{}{}={:?}",
            if self.0.is_empty() { "" } else { " " },
            field.name(),
            value
        );
    }
}

struct SpanTimer;

impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for SpanTimer {
    fn on_new_span(&self, attrs: &span::Attributes<'_>, id: &span::Id, ctx: Context<'_, S>) {
        let mut fields = NameVisitor(String::new());
        attrs.record(&mut fields);
        let name = if fields.0.is_empty() {
            attrs.metadata().name().to_string()
        } else {
            format!("{} {}", attrs.metadata().name(), fields.0)
        };
        if let Some(span) = ctx.span(id) {
            span.extensions_mut().insert(SpanName(name));
        }
    }

    fn on_enter(&self, id: &span::Id, ctx: Context<'_, S>) {
        if let Some(span) = ctx.span(id) {
            let mut ext = span.extensions_mut();
            ext.remove::<Entered>();
            ext.insert(Entered(Instant::now()));
        }
    }

    fn on_exit(&self, id: &span::Id, ctx: Context<'_, S>) {
        let Some(span) = ctx.span(id) else {
            return;
        };
        let Some(Entered(start)) = span.extensions_mut().remove::<Entered>() else {
            return;
        };
        let ext = span.extensions();
        let Some(SpanName(name)) = ext.get::<SpanName>() else {
            return;
        };
        let ns = start.elapsed().as_nanos() as u64;
        if let Ok(mut map) = totals().lock() {
            let entry = map.entry(name.clone()).or_insert((0, 0));
            entry.0 += ns;
            entry.1 += 1;
        }
    }
}

fn report(time: Res<Time<Real>>, mut since: Local<f32>) {
    *since += time.delta_secs();
    if *since < REPORT_EVERY_SECS {
        return;
    }
    let secs = *since;
    *since = 0.0;
    let Ok(mut map) = totals().lock() else {
        return;
    };
    let mut rows: Vec<_> = map.drain().collect();
    rows.sort_by_key(|row| std::cmp::Reverse(row.1.0));
    // Logged in chunks: Android truncates a log entry at ~4 KB.
    let mut out = format!("PROFILE {secs:.1}s (ms of CPU per second, calls per second):");
    for (i, (name, (ns, n))) in rows.into_iter().take(TOP).enumerate() {
        if i > 0 && i % 25 == 0 {
            info!("{out}");
            out = String::from("PROFILE (continued)");
        }
        let _ = write!(
            out,
            "\n  {:7.2} ms/s {:6.1}/s  {}",
            ns as f64 / 1e6 / secs as f64,
            n as f32 / secs,
            name
        );
    }
    info!("{out}");
}
