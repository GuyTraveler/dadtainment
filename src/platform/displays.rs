//! Which screen DadTainment opens on, playing on a PC (`DAD_FULLSCREEN`): the TV.
//!
//! A laptop with a TV on its HDMI port has two screens, and full screen used
//! to take whichever the window happened to open on (the laptop's own,
//! usually). Each screen is ranked by how it's connected (Windows' display
//! configuration says: HDMI, DisplayPort, the built-in panel), then by its
//! size in pixels:
//!
//! 1. HDMI (a TV);
//! 2. any other outside connection (DisplayPort, USB-C, DVI, VGA, wireless);
//! 3. unknown (not Windows, or the configuration can't say);
//! 4. the built-in panel.
//!
//! `DAD_MONITOR=<n|name>` overrides it: the n-th screen (from 0, as listed
//! in the log), or the first whose name contains `name` (the TV's own name,
//! e.g. "SAMSUNG", or Windows' `DISPLAY2`), case aside.

use bevy::prelude::*;
use bevy::window::{Monitor, MonitorSelection, PrimaryMonitor, WindowMode};

/// How a screen is connected, best first for playing on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Link {
    Hdmi,
    Outside,
    Unknown,
    BuiltIn,
}

/// A screen as the system reports it.
#[derive(Clone, Debug)]
pub struct Screen {
    /// The window system's name (on Windows the device, `\\.\DISPLAY2`).
    pub name: String,
    /// The screen's own name (from its EDID: "SAMSUNG", "LG TV"), if known.
    pub friendly: Option<String>,
    pub link: Link,
    pub pixels: UVec2,
    pub primary: bool,
}

/// The screen to play on (index into `screens`): `DAD_MONITOR`'s, else the
/// best connected, then the most pixels, then the primary.
pub fn choose(screens: &[Screen], wanted: Option<&str>) -> Option<usize> {
    if let Some(w) = wanted.map(str::trim).filter(|w| !w.is_empty()) {
        if let Ok(i) = w.parse::<usize>() {
            if i < screens.len() {
                return Some(i);
            }
        }
        let w = w.to_lowercase();
        if let Some(i) = screens.iter().position(|s| {
            s.name.to_lowercase().contains(&w)
                || s.friendly
                    .as_ref()
                    .is_some_and(|f| f.to_lowercase().contains(&w))
        }) {
            return Some(i);
        }
        warn!("displays: DAD_MONITOR={w} matches no screen; choosing as usual");
    }
    (0..screens.len()).min_by_key(|&i| {
        let s = &screens[i];
        (
            s.link,
            std::cmp::Reverse(s.pixels.x as u64 * s.pixels.y as u64),
            !s.primary,
        )
    })
}

/// Per Windows display device (`\\.\DISPLAY2`): how it's connected and the
/// screen's own name. Empty elsewhere, or if Windows can't say.
#[cfg(windows)]
fn links() -> Vec<(String, Link, Option<String>)> {
    use windows::Win32::Devices::Display::*;
    use windows::Win32::Foundation::ERROR_SUCCESS;
    let wide = |w: &[u16]| {
        String::from_utf16_lossy(&w[..w.iter().position(|&c| c == 0).unwrap_or(w.len())])
    };
    let mut out = Vec::new();
    // SAFETY: the buffers are sized as GetDisplayConfigBufferSizes asks, and
    // each device-info packet is a properly sized, initialised struct whose
    // header says so.
    unsafe {
        let (mut np, mut nm) = (0u32, 0u32);
        if GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut np, &mut nm) != ERROR_SUCCESS {
            return out;
        }
        let mut paths = vec![DISPLAYCONFIG_PATH_INFO::default(); np as usize];
        let mut modes = vec![DISPLAYCONFIG_MODE_INFO::default(); nm as usize];
        if QueryDisplayConfig(
            QDC_ONLY_ACTIVE_PATHS,
            &mut np,
            paths.as_mut_ptr(),
            &mut nm,
            modes.as_mut_ptr(),
            None,
        ) != ERROR_SUCCESS
        {
            return out;
        }
        for path in &paths[..np as usize] {
            let mut source = DISPLAYCONFIG_SOURCE_DEVICE_NAME::default();
            source.header.r#type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
            source.header.size = std::mem::size_of::<DISPLAYCONFIG_SOURCE_DEVICE_NAME>() as u32;
            source.header.adapterId = path.sourceInfo.adapterId;
            source.header.id = path.sourceInfo.id;
            if DisplayConfigGetDeviceInfo(&mut source.header) != 0 {
                continue;
            }
            let mut target = DISPLAYCONFIG_TARGET_DEVICE_NAME::default();
            target.header.r#type = DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_NAME;
            target.header.size = std::mem::size_of::<DISPLAYCONFIG_TARGET_DEVICE_NAME>() as u32;
            target.header.adapterId = path.targetInfo.adapterId;
            target.header.id = path.targetInfo.id;
            let friendly = (DisplayConfigGetDeviceInfo(&mut target.header) == 0)
                .then(|| wide(&target.monitorFriendlyDeviceName))
                .filter(|n| !n.is_empty());
            let tech = path.targetInfo.outputTechnology;
            let link = if tech == DISPLAYCONFIG_OUTPUT_TECHNOLOGY_HDMI {
                Link::Hdmi
            } else if tech == DISPLAYCONFIG_OUTPUT_TECHNOLOGY_INTERNAL
                || tech == DISPLAYCONFIG_OUTPUT_TECHNOLOGY_DISPLAYPORT_EMBEDDED
                || tech == DISPLAYCONFIG_OUTPUT_TECHNOLOGY_UDI_EMBEDDED
            {
                Link::BuiltIn
            } else if tech.0 < 0 {
                Link::Unknown
            } else {
                Link::Outside
            };
            out.push((wide(&source.viewGdiDeviceName), link, friendly));
        }
    }
    out
}

#[cfg(not(windows))]
fn links() -> Vec<(String, Link, Option<String>)> {
    Vec::new()
}

/// With `DAD_FULLSCREEN`: once the window system has listed the screens,
/// borderless full screen on the chosen one (once).
pub fn fullscreen_on_best(
    mut done: Local<bool>,
    monitors: Query<(Entity, &Monitor, Has<PrimaryMonitor>)>,
    mut windows: Query<&mut Window, With<bevy::window::PrimaryWindow>>,
) {
    if *done || monitors.is_empty() {
        return;
    }
    *done = true;
    let links = links();
    let list: Vec<(Entity, Screen)> = monitors
        .iter()
        .map(|(e, m, primary)| {
            let name = m.name.clone().unwrap_or_default();
            let found = links.iter().find(|l| l.0.eq_ignore_ascii_case(&name));
            let screen = Screen {
                friendly: found.and_then(|l| l.2.clone()),
                link: found.map_or(Link::Unknown, |l| l.1),
                pixels: UVec2::new(m.physical_width, m.physical_height),
                primary,
                name,
            };
            (e, screen)
        })
        .collect();
    let screens: Vec<Screen> = list.iter().map(|l| l.1.clone()).collect();
    for (i, s) in screens.iter().enumerate() {
        info!(
            "displays: screen {i}: {} {:?} {:?} {}x{}{}",
            s.name,
            s.friendly.as_deref().unwrap_or("?"),
            s.link,
            s.pixels.x,
            s.pixels.y,
            if s.primary { " (primary)" } else { "" }
        );
    }
    let wanted = std::env::var("DAD_MONITOR").ok();
    let selection = match choose(&screens, wanted.as_deref()) {
        Some(i) => {
            info!(
                "displays: full screen on screen {i} ({}, {:?})",
                screens[i].name, screens[i].link
            );
            MonitorSelection::Entity(list[i].0)
        }
        None => MonitorSelection::Current,
    };
    for mut window in &mut windows {
        window.mode = WindowMode::BorderlessFullscreen(selection);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn screen(name: &str, link: Link, w: u32, h: u32, primary: bool) -> Screen {
        Screen {
            name: name.into(),
            friendly: None,
            link,
            pixels: UVec2::new(w, h),
            primary,
        }
    }

    #[test]
    fn the_tv_on_hdmi_wins_over_a_sharper_laptop_panel() {
        let s = [
            screen(r"\\.\DISPLAY1", Link::BuiltIn, 2560, 1600, true),
            screen(r"\\.\DISPLAY2", Link::Hdmi, 1920, 1080, false),
        ];
        assert_eq!(choose(&s, None), Some(1));
    }

    #[test]
    fn otherwise_an_outside_screen_then_the_most_pixels() {
        let s = [
            screen("a", Link::BuiltIn, 1920, 1080, true),
            screen("b", Link::Outside, 1920, 1080, false),
            screen("c", Link::Outside, 3840, 2160, false),
        ];
        assert_eq!(choose(&s, None), Some(2));
        // Nothing known about the links (not Windows): the most pixels, then the primary.
        let s = [
            screen("a", Link::Unknown, 1920, 1080, false),
            screen("b", Link::Unknown, 1920, 1080, true),
        ];
        assert_eq!(choose(&s, None), Some(1));
        let s = [
            screen("a", Link::Unknown, 1920, 1080, true),
            screen("b", Link::Unknown, 3840, 2160, false),
        ];
        assert_eq!(choose(&s, None), Some(1));
        // The built-in panel alone.
        assert_eq!(
            choose(&[screen("a", Link::BuiltIn, 1920, 1080, true)], None),
            Some(0)
        );
        assert_eq!(choose(&[], None), None);
    }

    #[test]
    fn dad_monitor_overrides_by_number_or_name() {
        let mut s = vec![
            screen(r"\\.\DISPLAY1", Link::BuiltIn, 2560, 1600, true),
            screen(r"\\.\DISPLAY2", Link::Hdmi, 1920, 1080, false),
        ];
        s[1].friendly = Some("SAMSUNG".into());
        assert_eq!(choose(&s, Some("0")), Some(0));
        assert_eq!(choose(&s, Some("display1")), Some(0));
        assert_eq!(choose(&s, Some("samsung")), Some(1));
        // A name that matches nothing: as usual.
        assert_eq!(choose(&s, Some("projector")), Some(1));
    }
}

/// Hand-run on a PC: what Windows reports for its screens.
/// `cargo test --lib displays::live -- --ignored --nocapture`
#[cfg(all(test, windows))]
mod live {
    #[test]
    #[ignore]
    fn live() {
        for l in super::links() {
            eprintln!("{l:?}");
        }
    }
}
