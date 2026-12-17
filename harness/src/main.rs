//! OpenSkydive harness: lets a model look at a desktop and work on it. GNOME and macOS.

mod actions;
mod agent;
mod capture;
mod daemon;
mod desktop;
#[cfg(target_os = "linux")]
mod keys;
mod memory;
mod model;
mod overlay;
mod plan_loop;
mod prompts;
mod react;
mod shell;
mod voice;

use std::fs;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Result, bail};
use clap::{Args, Parser, Subcommand};

use agent::ThinkMode;
use capture::FrameSource;
use desktop::{Button, Desktop, Direction, Target};
use model::{Model, ModelConfig};

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    /// Work on the desktop you are sitting at, not the hidden test desktop.
    #[arg(long, global = true)]
    live: bool,

    /// Monitor connector to capture and control (e.g. DP-3, HDMI-2). Default: primary monitor.
    #[arg(long, global = true)]
    monitor: Option<String>,

    #[command(subcommand)]
    command: Cmd,
}

#[derive(Args)]
struct RunConfig {
    /// Base URL of an OpenAI-compatible server that serves a Holo model.
    #[arg(long, default_value = "http://127.0.0.1:8021/v1")]
    endpoint: String,
    /// Served model name. Default: the first one the server lists.
    #[arg(long)]
    model: Option<String>,
    /// Bearer API key for hosted endpoints (falls back to OPENSKYDIVE_API_KEY).
    #[arg(long)]
    api_key: Option<String>,
    /// Stop after this many model calls. Web tasks with cookie walls need 20 or more.
    #[arg(long, default_value_t = 30)]
    max_steps: u32,
    /// Reasoning mode: auto (fast by default, thinking on retries/stalls), on, or off.
    #[arg(long, default_value = "auto", value_parser = ["auto", "on", "off"])]
    think: String,
    /// Turn the model's reasoning off (equivalent to --think off).
    #[arg(long)]
    no_think: bool,
    /// "required" forces a tool call every step; "auto" lets the model answer in plain text.
    #[arg(long, default_value = "required", value_parser = ["required", "auto"])]
    tool_choice: String,
    /// Maximum output tokens per model call.
    #[arg(long)]
    max_tokens: Option<u32>,
    /// Omit chat_template_kwargs from requests (auto-disabled on HTTP 400 anyway).
    #[arg(long)]
    no_chat_template_kwargs: bool,
    /// Omit element descriptions from pointer tool schemas to reduce output tokens.
    #[arg(long)]
    compact_tools: bool,
    /// Target number of screenshots kept after a batch eviction.
    #[arg(long, default_value_t = 2)]
    keep_images: usize,
    /// Evict oldest screenshots once more than this many accumulate in history.
    #[arg(long, default_value_t = 5)]
    max_images: usize,
    /// Width of the screenshots sent to the model. Default: the monitor's width, at most 1280.
    #[arg(long)]
    send_width: Option<u32>,
    /// Optional fast visual grounder endpoint (enables plan-and-ground loop).
    #[arg(long)]
    grounder_endpoint: Option<String>,
    /// Served model name for the grounder endpoint.
    #[arg(long)]
    grounder_model: Option<String>,
    /// Bearer API key for the grounder (falls back to OPENSKYDIVE_GROUNDER_API_KEY or --api-key).
    #[arg(long)]
    grounder_api_key: Option<String>,
    /// Milliseconds to show the overlay aim ring before clicking (default: 40 with grounder, 150 otherwise).
    #[arg(long)]
    aim_ms: Option<u64>,
    /// Optional slow-loop planner endpoint called when the actor stalls (single-model loop).
    #[arg(long)]
    planner_endpoint: Option<String>,
    /// Served model name for the planner endpoint.
    #[arg(long)]
    planner_model: Option<String>,
    /// Bearer API key for the planner (falls back to OPENSKYDIVE_PLANNER_API_KEY or --api-key).
    #[arg(long)]
    planner_api_key: Option<String>,
    /// Allow `run_shell` tool (isolated to $HOME on test desktop) for fast file/data tasks.
    #[arg(long)]
    allow_shell: bool,
    /// Periodic working-memory reflection interval in steps (0 disables interval checkpoints).
    #[arg(long, default_value_t = 5)]
    reflect_every: u32,
    /// Ask before every action. Always on with --live unless --yes is given.
    #[arg(long)]
    confirm: bool,
    /// With --live: do not ask before every action.
    #[arg(long)]
    yes: bool,
}

#[derive(Subcommand)]
enum Cmd {
    /// Give the model a task and let it work on the desktop.
    Run {
        /// What to do, in plain words.
        task: String,
        #[command(flatten)]
        cfg: RunConfig,
        /// Save each screenshot and an action log in this directory.
        #[arg(long)]
        trace: Option<PathBuf>,
    },
    /// Keep the desktop session, PipeWire capture, and model connections warm across tasks.
    Daemon {
        #[command(flatten)]
        cfg: RunConfig,
        /// Unix socket path (default: in the runtime directory).
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Send a task to a running `openskydive daemon`.
    Send {
        /// What to do, in plain words.
        task: String,
        /// Unix socket path (default: in the runtime directory).
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Override max steps for this task.
        #[arg(long)]
        max_steps: Option<u32>,
        /// Save screenshots and action log for this task here.
        #[arg(long)]
        trace: Option<PathBuf>,
        /// If a task is already running on the daemon, steer it instead of waiting in queue.
        #[arg(long)]
        steer_if_busy: bool,
    },
    /// Send live mid-task guidance to a running `openskydive daemon`.
    Steer {
        /// Guidance or correction for the currently running task.
        guidance: String,
        /// Unix socket path (default: in the runtime directory).
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Start a new task with this text if no task is currently running.
        #[arg(long)]
        start_if_idle: bool,
    },
    /// Capture microphone audio (or transcribe a WAV file) and optionally send it to `openskydive daemon`.
    Voice {
        /// Base URL of an OpenAI-compatible /v1/audio/transcriptions server.
        #[arg(long, default_value = "http://127.0.0.1:8024/v1")]
        stt_endpoint: String,
        /// Model name sent in the multipart request.
        #[arg(long, default_value = "parakeet-tdt-0.6b-v3")]
        stt_model: String,
        /// Bearer API key for the STT server (falls back to OPENSKYDIVE_STT_API_KEY or OPENSKYDIVE_API_KEY).
        #[arg(long)]
        stt_api_key: Option<String>,
        /// Transcribe an existing audio file instead of recording the microphone.
        #[arg(long)]
        file: Option<PathBuf>,
        /// Automatically stop recording after silence following speech.
        #[arg(long)]
        vad: bool,
        /// Silence duration in milliseconds before VAD stops recording.
        #[arg(long, default_value_t = 900)]
        silence_ms: u64,
        /// Maximum recording duration in seconds.
        #[arg(long, default_value_t = 20.0)]
        max_seconds: f64,
        /// Send the resulting transcript directly to `openskydive daemon`.
        #[arg(long)]
        send: bool,
        /// With --send: steer an already running task instead of queuing.
        #[arg(long)]
        steer_if_busy: bool,
        /// With --send and live mic: send an early partial transcript before the utterance ends.
        #[arg(long)]
        early_start: bool,
        /// Emit streaming `PARTIAL\t...` and `FINAL\t...` lines to stdout instead of only the final text.
        #[arg(long)]
        stream_events: bool,
        /// Unix socket path for --send (default: in the runtime directory).
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Pure-VLM reactive grounding loop: locate and click a target as fast as possible.
    React {
        /// Target description sent to the visual grounder (e.g. "the bright blue square in the grid").
        target: String,
        /// Base URL of the visual grounder server.
        #[arg(long, default_value = "http://127.0.0.1:8023/v1")]
        endpoint: String,
        /// Served model name for the grounder.
        #[arg(long)]
        model: Option<String>,
        /// Bearer API key (falls back to OPENSKYDIVE_API_KEY).
        #[arg(long)]
        api_key: Option<String>,
        /// Optional fallback grounder endpoint when a click leaves the screen unchanged.
        #[arg(long)]
        fallback_endpoint: Option<String>,
        /// Served model name for the fallback endpoint.
        #[arg(long)]
        fallback_model: Option<String>,
        /// Bearer API key for the fallback endpoint.
        #[arg(long)]
        fallback_api_key: Option<String>,
        /// How long to run the reactive loop, in seconds.
        #[arg(long, default_value_t = 15.0)]
        duration: f64,
        /// Width of the screenshots sent to the grounder. Default: monitor width, at most 1280.
        #[arg(long)]
        send_width: Option<u32>,
        /// Maximum PipeWire capture frame rate.
        #[arg(long, default_value_t = 60)]
        max_fps: u32,
        /// Maximum milliseconds to wait for the screen to reflect a click.
        #[arg(long, default_value_t = 50)]
        change_wait_ms: u64,
        /// Milliseconds to pause while showing the overlay aim ring (0 by default).
        #[arg(long, default_value_t = 0)]
        aim_ms: u64,
        /// Omit chat_template_kwargs from requests.
        #[arg(long)]
        no_chat_template_kwargs: bool,
    },
    /// List connected monitors and their connector names.
    Monitors,
    /// Save one screenshot as a PNG file.
    Shot {
        file: PathBuf,
        /// Scale the picture to this width, the way frames sent to a model are scaled.
        #[arg(long)]
        width: Option<u32>,
    },
    /// Print every prompt and tool list the harness sends to a model, as JSON.
    /// The training data builder reads this, so training and running use the same words.
    Prompts {
        /// Which system's wording to print. Default: the one this build runs on.
        #[arg(long, value_parser = ["linux", "macos"])]
        platform: Option<String>,
    },
    /// Open a window that shows the desktop live, to watch the hidden test desktop. View only. GNOME only.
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

struct ConnectedModels {
    model: Model,
    grounder: Option<Model>,
    planner: Option<Model>,
    think_mode: ThinkMode,
    aim_pause: Duration,
}

fn connect_models(cfg: &RunConfig) -> Result<ConnectedModels> {
    let api_key = cfg
        .api_key
        .clone()
        .or_else(|| std::env::var("OPENSKYDIVE_API_KEY").ok());
    let model = Model::connect(ModelConfig {
        base_url: cfg.endpoint.clone(),
        name: cfg.model.clone(),
        api_key: api_key.clone(),
        tool_choice: cfg.tool_choice.clone(),
        max_tokens: cfg.max_tokens,
        send_chat_template_kwargs: !cfg.no_chat_template_kwargs,
    })?;
    let grounder = match &cfg.grounder_endpoint {
        Some(ep) => {
            let key = cfg
                .grounder_api_key
                .clone()
                .or_else(|| std::env::var("OPENSKYDIVE_GROUNDER_API_KEY").ok())
                .or_else(|| api_key.clone());
            Some(Model::connect(ModelConfig {
                base_url: ep.clone(),
                name: cfg.grounder_model.clone(),
                api_key: key,
                tool_choice: cfg.tool_choice.clone(),
                max_tokens: Some(32),
                send_chat_template_kwargs: !cfg.no_chat_template_kwargs,
            })?)
        }
        None => None,
    };
    let planner = match &cfg.planner_endpoint {
        Some(ep) => {
            let key = cfg
                .planner_api_key
                .clone()
                .or_else(|| std::env::var("OPENSKYDIVE_PLANNER_API_KEY").ok())
                .or(api_key);
            Some(Model::connect(ModelConfig {
                base_url: ep.clone(),
                name: cfg.planner_model.clone(),
                api_key: key,
                tool_choice: cfg.tool_choice.clone(),
                max_tokens: cfg.max_tokens,
                send_chat_template_kwargs: !cfg.no_chat_template_kwargs,
            })?)
        }
        None => None,
    };
    let think_mode = if cfg.no_think {
        ThinkMode::Off
    } else {
        match cfg.think.as_str() {
            "on" => ThinkMode::On,
            "off" => ThinkMode::Off,
            _ => ThinkMode::Auto,
        }
    };
    let aim_pause = Duration::from_millis(
        cfg.aim_ms
            .unwrap_or(if grounder.is_some() { 40 } else { 150 }),
    );
    Ok(ConnectedModels { model, grounder, planner, think_mode, aim_pause })
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    // On macOS the harness draws the on-screen layer itself, and AppKit insists on the main
    // thread for that. So a command that works on the desktop runs on a second thread there.
    #[cfg(target_os = "macos")]
    if matches!(cli.command, Cmd::Run { .. } | Cmd::Daemon { .. } | Cmd::React { .. }) {
        return overlay::run_app(move || run(cli));
    }
    run(cli)
}

fn run(cli: Cli) -> Result<()> {
    if let Cmd::Prompts { platform } = &cli.command {
        let mac = platform.as_deref().map_or(desktop::ON_MAC, |p| p == "macos");
        print!("{}", prompts::export_text(mac));
        return Ok(());
    }
    if let Cmd::Send { task, socket, max_steps, trace, steer_if_busy } = cli.command {
        let sock = match socket {
            Some(p) => p,
            None => daemon::default_socket_path(cli.live)?,
        };
        return daemon::send(&sock, &task, max_steps, trace, steer_if_busy);
    }
    if let Cmd::Steer { guidance, socket, start_if_idle } = cli.command {
        let sock = match socket {
            Some(p) => p,
            None => daemon::default_socket_path(cli.live)?,
        };
        return daemon::steer(&sock, &guidance, start_if_idle);
    }
    if let Cmd::Voice {
        stt_endpoint,
        stt_model,
        stt_api_key,
        file,
        vad,
        silence_ms,
        max_seconds,
        send,
        steer_if_busy,
        early_start,
        stream_events,
        socket,
    } = cli.command
    {
        let api_key = stt_api_key
            .or_else(|| std::env::var("OPENSKYDIVE_STT_API_KEY").ok())
            .or_else(|| std::env::var("OPENSKYDIVE_API_KEY").ok());
        return voice::run(&voice::VoiceConfig {
            stt_endpoint,
            stt_model,
            stt_api_key: api_key,
            file,
            vad,
            silence_ms,
            max_seconds,
            send,
            steer_if_busy,
            early_start,
            stream_events,
            live: cli.live,
            socket,
        });
    }

    let target = if cli.live { Target::Live } else { Target::Test };
    #[cfg(target_os = "macos")]
    if !cli.live {
        bail!("macOS has no hidden test desktop: add --live to work on the desktop you are sitting at");
    }
    if matches!(cli.command, Cmd::Monitors) {
        for m in desktop::list_monitors(target)? {
            println!("{}", m.format_row());
        }
        return Ok(());
    }

    let desktop = Desktop::open(target, cli.monitor.as_deref())?;

    match cli.command {
        Cmd::Send { .. } | Cmd::Steer { .. } | Cmd::Voice { .. } | Cmd::Monitors | Cmd::Prompts { .. } => unreachable!(),
        Cmd::React {
            target,
            endpoint,
            model,
            api_key,
            fallback_endpoint,
            fallback_model,
            fallback_api_key,
            duration,
            send_width,
            max_fps,
            change_wait_ms,
            aim_ms,
            no_chat_template_kwargs,
        } => {
            let width = send_width.unwrap_or(desktop.width.min(1280)).min(desktop.width);
            let height = (desktop.height as u64 * width as u64 / desktop.width as u64) as u32;
            let frames = FrameSource::start(&desktop, width, height, max_fps)?;
            let api_key = api_key.or_else(|| std::env::var("OPENSKYDIVE_API_KEY").ok());
            let grounder = Model::connect(ModelConfig {
                base_url: endpoint,
                name: model,
                api_key: api_key.clone(),
                tool_choice: "auto".into(),
                max_tokens: Some(32),
                send_chat_template_kwargs: !no_chat_template_kwargs,
            })?;
            let fallback = match fallback_endpoint {
                Some(ep) => {
                    let key = fallback_api_key
                        .or_else(|| std::env::var("OPENSKYDIVE_FALLBACK_API_KEY").ok())
                        .or(api_key);
                    Some(Model::connect(ModelConfig {
                        base_url: ep,
                        name: fallback_model,
                        api_key: key,
                        tool_choice: "auto".into(),
                        max_tokens: Some(32),
                        send_chat_template_kwargs: !no_chat_template_kwargs,
                    })?)
                }
                None => None,
            };
            eprintln!(
                "desktop {}x{} ({}), frames {width}x{height} @ {max_fps} fps, grounder {}{}",
                desktop.width,
                desktop.height,
                if cli.live { "live" } else { "test" },
                grounder.name(),
                fallback
                    .as_ref()
                    .map_or(String::new(), |f| format!(", fallback {}", f.name())),
            );
            let overlay = desktop.begin_overlay(&target);
            let opts = react::ReactOptions {
                duration: Duration::from_secs_f64(duration.max(0.1)),
                change_wait: Duration::from_millis(change_wait_ms),
                aim_pause: Duration::from_millis(aim_ms),
            };
            let res = react::run(&target, &desktop, &frames, &grounder, fallback.as_ref(), &overlay, &opts);
            match res {
                Ok((clicks, elapsed)) => {
                    let msg = format!("{clicks} clicks in {:.2} s", elapsed.as_secs_f64());
                    overlay.end(true, &msg);
                    println!("{msg}");
                }
                Err(e) => {
                    overlay.end(false, &format!("{e:#}"));
                    return Err(e);
                }
            }
        }
        Cmd::Shot { file, width } => {
            let width = width.unwrap_or(desktop.width).clamp(1, desktop.width);
            let height = (desktop.height as u64 * width as u64 / desktop.width as u64) as u32;
            let frames = FrameSource::start(&desktop, width, height, 15)?;
            let frame = frames.settled(Duration::from_millis(200), Duration::from_secs(5))?;
            fs::write(&file, frame.to_png()?)?;
            println!("{} ({}x{})", file.display(), frame.width, frame.height);
        }
        #[cfg(target_os = "linux")]
        Cmd::Watch { sink } => {
            use anyhow::Context;
            let pipeline = format!("pipewiresrc path={} ! videoconvert ! {sink} sync=false", desktop.node_id);
            eprintln!("showing the desktop; close the window or press Ctrl+C to end");
            // The viewer ends with an error status when its window is closed; that is the normal way out.
            std::process::Command::new("gst-launch-1.0")
                .arg("-q")
                .args(pipeline.split_whitespace())
                .status()
                .context("cannot start gst-launch-1.0; install GStreamer and its PipeWire plugin")?;
        }
        #[cfg(not(target_os = "linux"))]
        Cmd::Watch { .. } => bail!("watch is for the hidden test desktop, which only GNOME has"),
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
        Cmd::Daemon { cfg, socket } => {
            let width = cfg.send_width.unwrap_or(desktop.width.min(1280)).min(desktop.width);
            let height = (desktop.height as u64 * width as u64 / desktop.width as u64) as u32;
            let frames = FrameSource::start(&desktop, width, height, 15)?;
            let conn = connect_models(&cfg)?;
            let sock = match socket {
                Some(p) => p,
                None => daemon::default_socket_path(cli.live)?,
            };
            eprintln!(
                "desktop {}x{} ({}), frames {width}x{height}, model {}{}{}",
                desktop.width,
                desktop.height,
                if cli.live { "live" } else { "test" },
                conn.model.name(),
                conn.grounder
                    .as_ref()
                    .map_or(String::new(), |g| format!(", grounder {}", g.name())),
                conn.planner
                    .as_ref()
                    .map_or(String::new(), |p| format!(", planner {}", p.name())),
            );
            // On macOS the layer has its own task palette (ctrl+option+space); it hands
            // what you type to this daemon like `openskydive send` would.
            #[cfg(target_os = "macos")]
            {
                let palette_sock = sock.clone();
                overlay::set_task_starter(move |task: String| {
                    let sock = palette_sock.clone();
                    std::thread::spawn(move || {
                        if let Err(e) = daemon::send(&sock, &task, None, None, true) {
                            eprintln!("{e:#}");
                        }
                    });
                });
            }
            let dcfg = daemon::DaemonConfig {
                max_steps: cfg.max_steps,
                keep_images: cfg.keep_images,
                max_images: cfg.max_images.max(cfg.keep_images),
                think: conn.think_mode,
                compact_tools: cfg.compact_tools,
                aim_pause: conn.aim_pause,
                allow_shell: cfg.allow_shell,
                reflect_every: cfg.reflect_every,
                confirm: cfg.confirm || (cli.live && !cfg.yes),
                wait_after_confirm: Duration::from_secs(if cli.live { 3 } else { 0 }),
            };
            daemon::serve(
                &sock,
                &desktop,
                &frames,
                &conn.model,
                conn.grounder.as_ref(),
                conn.planner.as_ref(),
                &dcfg,
            )?;
        }
        Cmd::Run { task, cfg, trace } => {
            // Scale the frames down for the model if asked; clicks still land in monitor pixels.
            let width = cfg.send_width.unwrap_or(desktop.width.min(1280)).min(desktop.width);
            let height = (desktop.height as u64 * width as u64 / desktop.width as u64) as u32;
            let frames = FrameSource::start(&desktop, width, height, 15)?;
            let conn = connect_models(&cfg)?;
            eprintln!(
                "desktop {}x{} ({}), frames {width}x{height}, model {}{}{}",
                desktop.width,
                desktop.height,
                if cli.live { "live" } else { "test" },
                conn.model.name(),
                conn.grounder
                    .as_ref()
                    .map_or(String::new(), |g| format!(", grounder {}", g.name())),
                conn.planner
                    .as_ref()
                    .map_or(String::new(), |p| format!(", planner {}", p.name())),
            );
            let confirm = cfg.confirm || (cli.live && !cfg.yes);
            let wait_after_confirm = Duration::from_secs(if cli.live { 3 } else { 0 });
            // The on-screen layer, if the GNOME Shell extension is installed on this desktop.
            let overlay = desktop.begin_overlay(&task);
            if overlay.is_present() {
                eprintln!("on-screen layer: connected");
            }
            // On GNOME the layer's own task box starts the run, with the right window in front.
            // From a terminal, and always on macOS, the terminal is in front.
            if cli.live && (!overlay.is_present() || cfg!(target_os = "macos")) {
                // Typed keys go to whichever window has the focus, and right now that is this terminal.
                eprintln!("Click the window it should work in: starting in 5 seconds (Ctrl+C cancels)");
                std::thread::sleep(Duration::from_secs(5));
            }
            let outcome = match &conn.grounder {
                Some(g) => {
                    let fallback = if g.base_url() == conn.model.base_url() && g.name() == conn.model.name() {
                        None
                    } else {
                        Some(&conn.model)
                    };
                    let options = plan_loop::PlanLoopOptions {
                        max_steps: cfg.max_steps,
                        keep_images: cfg.keep_images,
                        max_images: cfg.max_images.max(cfg.keep_images),
                        think: conn.think_mode,
                        aim_pause: conn.aim_pause,
                        allow_shell: cfg.allow_shell,
                        reflect_every: cfg.reflect_every,
                        shell_timeout: Duration::from_secs(20),
                        confirm,
                        wait_after_confirm,
                        trace,
                    };
                    plan_loop::run(
                        &task,
                        &desktop,
                        &frames,
                        &conn.model,
                        g,
                        fallback,
                        conn.planner.as_ref(),
                        &overlay,
                        &options,
                        None,
                    )
                }
                None => {
                    let options = agent::Options {
                        max_steps: cfg.max_steps,
                        keep_images: cfg.keep_images,
                        max_images: cfg.max_images.max(cfg.keep_images),
                        think: conn.think_mode,
                        compact_tools: cfg.compact_tools,
                        confirm,
                        wait_after_confirm,
                        trace,
                    };
                    agent::run(&task, &desktop, &frames, &conn.model, conn.planner.as_ref(), &overlay, &options, None)
                }
            };
            match outcome {
                Ok(agent::Outcome::Answered(text)) => {
                    overlay.end(true, &text);
                    println!("{text}");
                }
                Ok(agent::Outcome::StepLimit) => {
                    let text = format!("stopped after {} steps without an answer", cfg.max_steps);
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
