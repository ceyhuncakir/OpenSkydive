//! Pure-VLM reactive grounding loop: capture -> VLM ground -> click -> wait for screen change.

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use base64::prelude::{BASE64_STANDARD, Engine};

use crate::capture::{FrameSource, frames_meaningfully_differ};
use crate::desktop::{Button, Desktop};
use crate::model::{GroundReply, GroundResult, Model};
use crate::overlay::{Overlay, Permission};

pub struct ReactOptions {
    pub duration: Duration,
    pub change_wait: Duration,
    pub aim_pause: Duration,
}

fn is_same_spot(a: (f64, f64), b: (f64, f64)) -> bool {
    (a.0 - b.0).abs() <= 20.0 && (a.1 - b.1).abs() <= 20.0
}

pub fn run(
    target: &str,
    desktop: &Desktop,
    frames: &FrameSource,
    grounder: &Model,
    fallback: Option<&Model>,
    overlay: &Overlay,
    options: &ReactOptions,
) -> Result<(usize, Duration)> {
    desktop.prime()?;
    let mut frame = frames.settled_fast(Duration::ZERO, Duration::ZERO, Duration::from_secs(5))?;
    let started = Instant::now();
    let mut cycles_ms: Vec<u128> = Vec::new();
    let mut grounds_ms: Vec<u128> = Vec::new();
    let mut fallback_count = 0usize;
    let mut stuck_on_same_frame = false;
    let mut last_click: Option<(f64, f64)> = None;

    while started.elapsed() < options.duration && !desktop.is_closed() && !overlay.is_stopped() {
        let cycle_start = Instant::now();
        let e0 = Instant::now();
        let png = frame.to_png()?;
        let uri = format!("data:image/png;base64,{}", BASE64_STANDARD.encode(&png));
        let enc_ms = e0.elapsed().as_millis();

        let (mut reply, mut used_fallback) = match ground_once(
            target,
            &uri,
            grounder,
            fallback,
            stuck_on_same_frame,
            || desktop.is_closed() || overlay.is_stopped(),
        )? {
            Some(pair) => pair,
            None => break,
        };
        if !used_fallback {
            if let (Some(fb), Some(prev)) = (fallback, last_click) {
                if is_same_spot(prev, (reply.x, reply.y)) {
                    match fb.ground(&uri, target, || desktop.is_closed() || overlay.is_stopped()) {
                        Ok(GroundResult::Point(p)) => {
                            reply = p;
                            used_fallback = true;
                        }
                        Ok(GroundResult::Cancelled) => break,
                        Err(err) => eprintln!("  repeat-spot fallback error ({err:#})"),
                    }
                }
            }
        }
        if used_fallback {
            fallback_count += 1;
        }

        overlay.aim_for(reply.x / 1000.0, reply.y / 1000.0, options.aim_pause);
        match overlay.permission() {
            Permission::Go => {}
            Permission::Stop => break,
            Permission::GoAfterPause => {
                overlay.acted();
                frame = frames.settled_fast(Duration::ZERO, Duration::ZERO, Duration::from_secs(2))?;
                stuck_on_same_frame = false;
                last_click = None;
                continue;
            }
        }

        let x_px = reply.x / 1000.0 * desktop.width as f64;
        let y_px = reply.y / 1000.0 * desktop.height as f64;
        let pre_click_frame = frames.latest().unwrap_or_else(|| Arc::clone(&frame));
        let click_started = Instant::now();
        desktop.click(x_px, y_px, Button::Left, 1)?;
        let exec_ms = click_started.elapsed().as_millis();
        overlay.acted();
        last_click = Some((reply.x, reply.y));

        let w0 = Instant::now();
        let next_frame = frames.wait_for_change(&pre_click_frame, click_started, options.change_wait)?;
        let wait_ms = w0.elapsed().as_millis();
        stuck_on_same_frame = !frames_meaningfully_differ(&pre_click_frame, &next_frame);
        frame = next_frame;

        let cycle_ms = cycle_start.elapsed().as_millis();
        let ground_ms = reply.elapsed.as_millis();
        cycles_ms.push(cycle_ms);
        grounds_ms.push(ground_ms);

        let ttft_str = reply.ttft.map_or_else(|| "-".into(), |d| format!("{}", d.as_millis()));
        let fb_tag = if used_fallback { " [fallback]" } else { "" };
        eprintln!(
            "click #{}: ({:.0}, {:.0}){fb_tag}  [cycle {cycle_ms} ms = enc {enc_ms} + ground {ground_ms} (ttft {ttft_str}) + exec {exec_ms} + wait {wait_ms}]",
            cycles_ms.len(),
            reply.x,
            reply.y,
        );
    }

    let elapsed = started.elapsed();
    print_summary(&cycles_ms, &grounds_ms, elapsed, fallback_count);
    Ok((cycles_ms.len(), elapsed))
}

fn ground_once(
    target: &str,
    uri: &str,
    grounder: &Model,
    fallback: Option<&Model>,
    use_fallback: bool,
    is_cancelled: impl Fn() -> bool + Copy,
) -> Result<Option<(GroundReply, bool)>> {
    let chosen_fallback = use_fallback && fallback.is_some();
    let active = if chosen_fallback {
        fallback.unwrap()
    } else {
        grounder
    };
    match active.ground(uri, target, is_cancelled) {
        Ok(GroundResult::Point(p)) => Ok(Some((p, chosen_fallback))),
        Ok(GroundResult::Cancelled) => Ok(None),
        Err(err) => {
            if !chosen_fallback {
                if let Some(fb) = fallback {
                    eprintln!("  grounder error ({err:#}); retrying on fallback ({})", fb.name());
                    return match fb.ground(uri, target, is_cancelled)? {
                        GroundResult::Point(p) => Ok(Some((p, true))),
                        GroundResult::Cancelled => Ok(None),
                    };
                }
            }
            Err(err)
        }
    }
}

fn percentile(sorted: &[u128], q_num: usize, q_den: usize) -> u128 {
    if sorted.is_empty() {
        return 0;
    }
    sorted[(sorted.len() - 1) * q_num / q_den]
}

fn print_summary(cycles_ms: &[u128], grounds_ms: &[u128], elapsed: Duration, fallback_count: usize) {
    let count = cycles_ms.len();
    let secs = elapsed.as_secs_f64().max(0.001);
    let cpm = count as f64 / secs * 60.0;
    let mut c_sorted = cycles_ms.to_vec();
    c_sorted.sort_unstable();
    let mut g_sorted = grounds_ms.to_vec();
    g_sorted.sort_unstable();
    eprintln!(
        "react summary: {count} clicks in {secs:.2} s ({cpm:.1} clicks/min), cycle p50 {} ms (p90 {} ms), ground p50 {} ms, fallbacks {fallback_count}",
        percentile(&c_sorted, 1, 2),
        percentile(&c_sorted, 9, 10),
        percentile(&g_sorted, 1, 2),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_same_spot_within_tolerance() {
        assert!(is_same_spot((400.0, 500.0), (412.0, 488.0)));
        assert!(is_same_spot((400.0, 500.0), (420.0, 480.0)));
        assert!(!is_same_spot((400.0, 500.0), (425.0, 500.0)));
        assert!(!is_same_spot((400.0, 500.0), (400.0, 525.0)));
    }
}
