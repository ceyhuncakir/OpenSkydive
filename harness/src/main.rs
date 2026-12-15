//! OpenSkydive harness: lets a model look at a GNOME desktop and work on it.

mod actions;
mod agent;
mod capture;
mod desktop;
mod keys;
mod model;
mod overlay;

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};

use capture::FrameSource;
use desktop::{Button, Desktop, Direction, Target};

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    /// Work on the desktop you are sitting at, not the hidden test desktop.
    #[arg(long, global = true)]
    live: bool,

    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Give the model a task and let it work on the desktop.
    Run {
        /// What to do, in plain words.
        task: String,
        /// Base URL of an OpenAI-compatible server that serves a Holo model.
        #[arg(long, default_value = "http://127.0.0.1:8021/v1")]
        endpoint: String,
        /// Served model name. Default: the first one the server lists.
        #[arg(long)]
        model: Option<String>,
        /// Stop after this many model calls.
        #[arg(long, default_value_t = 15)]
        max_steps: u32,
        /// Turn the model's reasoning off. Faster, but small models then make more mistakes.
        #[arg(long)]
        no_think: bool,
        /// "required" forces a tool call every step; "auto" lets the model answer in plain text.
        #[arg(long, default_value = "required", value_parser = ["required", "auto"])]
        tool_choice: String,
        /// How many screenshots to keep in the model's history.
        #[arg(long, default_value_t = 3)]
        keep_images: usize,
        /// Width of the screenshots sent to the model. Default: the monitor's width, at most 1920.
        #[arg(long)]
        send_width: Option<u32>,
        /// Save each screenshot and an action log in this directory.
        #[arg(long)]
        trace: Option<PathBuf>,
        /// Ask before every action. Always on with --live unless --yes is given.
        #[arg(long)]
        confirm: bool,
        /// With --live: do not ask before every action.
        #[arg(long)]
        yes: bool,
    },
    /// Save one screenshot as a PNG file.
    Shot { file: PathBuf },
    /// Open a window that shows the desktop live, to watch the hidden test desktop. View only.
    Watch {
        /// GStreamer video sink that shows the picture.
        #[arg(long, default_value = "autovideosink")]
        sink: String,
    },
    /// Do one action by hand. Positions are in screen pixels.
    Act {
        #[command(subcommand)]
        action: Manual,
    },
}

#[derive(Subcommand)]
enum Manual {
    /// Click at a position.
    Click {
        x: f64,
        y: f64,
        #[arg(long)]
        right: bool,
        #[arg(long)]
        double: bool,
    },
    /// Type text at the keyboard focus.
    Type { text: String },
    /// Press a key or shortcut, such as Enter or ctrl+s.
    Key { combo: String },
    /// Scroll at a position: up, down, left or right.
    Scroll {
        x: f64,
        y: f64,
        direction: String,
        #[arg(long, default_value_t = 3)]
        steps: u32,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let target = if cli.live { Target::Live } else { Target::Test };
    let desktop = Desktop::open(target)?;

    match cli.command {
        Cmd::Shot { file } => {
            let frames = FrameSource::start(desktop.node_id, desktop.width, desktop.height, 15)?;
            let frame = frames.settled(Duration::from_millis(200), Duration::from_secs(5))?;
            fs::write(&file, frame.to_png()?)?;
            println!("{} ({}x{})", file.display(), frame.width, frame.height);
        }
        Cmd::Watch { sink } => {
            let pipeline = format!("pipewiresrc path={} ! videoconvert ! {sink} sync=false", desktop.node_id);
            eprintln!("showing the desktop; close the window or press Ctrl+C to end");
            // The viewer ends with an error status when its window is closed; that is the normal way out.
            Command::new("gst-launch-1.0")
                .arg("-q")
                .args(pipeline.split_whitespace())
                .status()
                .context("cannot start gst-launch-1.0; install GStreamer and its PipeWire plugin")?;
        }
        Cmd::Act { action } => {
            match action {
                Manual::Click { x, y, right, double } => {
                    let button = if right { Button::Right } else { Button::Left };
                    desktop.click(x, y, button, if double { 2 } else { 1 })?;
                }
                Manual::Type { text } => desktop.type_text(&text)?,
                Manual::Key { combo } => desktop.press_key(&combo)?,
                Manual::Scroll { x, y, direction, steps } => {
                    let direction = match direction.to_ascii_lowercase().as_str() {
                        "up" => Direction::Up,
                        "down" => Direction::Down,
                        "left" => Direction::Left,
                        "right" => Direction::Right,
                        other => bail!("unknown direction {other:?}; use up, down, left or right"),
                    };
                    desktop.scroll(x, y, direction, steps)?;
                }
            }
            // Give Mutter a moment to deliver the input before the session closes.
            std::thread::sleep(Duration::from_millis(150));
        }
        Cmd::Run {
            task,
            endpoint,
            model,
            max_steps,
            no_think,
            tool_choice,
            keep_images,
            send_width,
            trace,
            confirm,
            yes,
        } => {
            // Scale the frames down for the model if asked; clicks still land in monitor pixels.
            let width = send_width.unwrap_or(desktop.width.min(1920)).min(desktop.width);
            let height = (desktop.height as u64 * width as u64 / desktop.width as u64) as u32;
            let frames = FrameSource::start(desktop.node_id, width, height, 15)?;
            let model = model::Model::connect(&endpoint, model, !no_think, tool_choice)?;
            eprintln!(
                "desktop {}x{} ({}), frames {width}x{height}, model {}",
                desktop.width,
                desktop.height,
                if cli.live { "live" } else { "test" },
                model.name()
            );
            let options = agent::Options {
                max_steps,
                keep_images,
                confirm: confirm || (cli.live && !yes),
                wait_after_confirm: Duration::from_secs(if cli.live { 3 } else { 0 }),
                trace,
            };
            // The on-screen layer, if the GNOME Shell extension is installed on this desktop.
            let overlay = overlay::Overlay::begin(desktop.connection(), &task);
            if overlay.is_present() {
                eprintln!("on-screen layer: connected");
            } else if cli.live {
                // Typed keys go to whichever window has the focus, and right now that is this terminal.
                eprintln!(
                    "no on-screen layer on this desktop. Click the window it should work in: \
                     starting in 5 seconds (Ctrl+C cancels)"
                );
                std::thread::sleep(Duration::from_secs(5));
            }
            let outcome = agent::run(&task, &desktop, &frames, &model, &overlay, &options);
            match outcome {
                Ok(agent::Outcome::Answered(text)) => {
                    overlay.end(true, &text);
                    println!("{text}");
                }
                Ok(agent::Outcome::StepLimit) => {
                    let text = format!("stopped after {max_steps} steps without an answer");
                    overlay.end(false, &text);
                    bail!(text);
                }
                Ok(agent::Outcome::Stopped(why)) => {
                    overlay.end(false, &format!("stopped: {why}"));
                    bail!("stopped: {why}");
                }
                Err(e) => {
                    overlay.end(false, &format!("{e:#}"));
                    return Err(e);
                }
            }
        }
    }
    Ok(())
}
