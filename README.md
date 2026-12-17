# OpenSkydive

An open-source take on OpenAI's Skydive: you talk, and a model that watches your
screen clicks and types for you, fast enough to feel live. It runs on your own
machine with open-weight models.

This is an early project. What exists: a harness that lets a model see and control
a desktop, an on-screen layer for it, voice input, and a speed test for picking the
model. It runs on GNOME, where all of it has been tested on a hidden desktop. A
[macOS port](#macos) is written and type-checked but has never been run. Read
[PLAN.md](PLAN.md) for the design, the phases and the current results.

## Harness

The harness captures the screen, asks the model what to do, and carries out its
clicks and keystrokes. On Linux it needs GNOME on Wayland, GStreamer with the PipeWire
plugin (`gst-launch-1.0`), and Rust to build. For a Mac, see [macOS](#macos).

```bash
cd harness && cargo build --release && cd ..
```

It works on a **hidden test desktop** unless told otherwise: a second, headless
GNOME session with a throwaway home directory, so the model cannot touch your
real desktop while you try things.

```bash
harness/test-desktop.sh start                    # start the hidden desktop (1280x720)
harness/test-desktop.sh run gnome-text-editor    # open an app on it
harness/target/release/openskydive shot now.png  # look at it once
harness/target/release/openskydive watch         # or watch it live in a window

harness/target/release/openskydive run "Type hello world into the editor" \
    --endpoint http://127.0.0.1:8022/v1 --trace run1/

harness/test-desktop.sh stop                     # stop it and delete its home
```

`--endpoint` is any OpenAI-compatible server (HTTP or HTTPS, with `--api-key` or `OPENSKYDIVE_API_KEY`): the vLLM server or `llama-server` from the speed test below, hosted APIs, or the CPU server if no GPU is free. By default the harness sends frames up to `1280` px wide (`--send-width`), runs with `--think auto` (fast without reasoning on routine steps, turning reasoning on when retrying or stalled; override with `--think on` or `--no-think`), keeps prefix caches warm via batched screenshot eviction (`--max-images 5 --keep-images 2`), and optionally escalates stuck steps to `--planner-endpoint`.

For lowest click latency (~200–275 ms/action), pair a planner with a dedicated visual grounder (`--grounder-endpoint`), batch consecutive steps in a single `execute_plan` call, paste long or non-ASCII text via Mutter's native RemoteDesktop clipboard, and keep the PipeWire + RemoteDesktop session warm across tasks with `daemon` / `send`:

```bash
bench/serve_pair.sh start
bench/serve_stt.sh start
harness/target/release/openskydive daemon \
  --endpoint http://127.0.0.1:8021/v1 \
  --grounder-endpoint http://127.0.0.1:8023/v1 \
  --tool-choice auto
harness/target/release/openskydive send "Click the Save button."
harness/target/release/openskydive steer "Actually click Cancel instead."
harness/target/release/openskydive voice --vad --send --early-start --steer-if-busy
harness/target/release/openskydive --live monitors
harness/target/release/openskydive --live --monitor DP-3 shot monitor.png
```

`--trace` saves every screenshot the model saw and a log of what it did. For long-horizon workflows, add `--allow-shell` (enables isolated `run_shell` execution alongside GUI actions), `--reflect-every N` (default `5`), and optionally `--planner-endpoint` for stuck escalation. See `bench/osworld_agent.py` for the OSWorld-V2 adapter and `bench/long_horizon.py` for the hybrid memory/eviction check. Run `openskydive run --help` for all flags, and `openskydive act --help` to click or type by hand.

`--live` works on the desktop you are sitting at instead of the test desktop. It
asks on the terminal before every action unless you add `--yes`. It has not been
tried on a real desktop yet, so start with harmless tasks.

**To stop a run**, press Ctrl+C in the terminal. With `--live` you can also click
GNOME's orange screen-sharing indicator in the top bar: it is there for as long as
the harness is connected, and one click ends the session, after which the harness
can do nothing more and exits.

`harness/selftest.py` checks capture and input without a model: it drives a small
test app with clicks, typing, shortcuts and scrolling and checks what arrived.

## On-screen layer

`extension/` is a GNOME Shell extension that puts the harness on your screen:

- **Ctrl+Alt+Space** opens a palette to type a task. Enter starts it, Esc or a click
  beside it closes it, and Up and Down bring back the tasks you typed earlier (kept
  in memory until you log out, never written anywhere).
- **Ctrl+Alt+V** starts voice input (local CPU Parakeet TDT via `bench/serve_stt.sh`, 0 MiB VRAM), with a meter that shows the microphone hears you. With `early-start` enabled (default), the extension starts acting as soon as your first clause pauses and steers mid-flight with the rest of your sentence; press again (or pause speaking with VAD) to finish.
- While a task runs, a pill in the top panel says what the harness is doing in plain
  words ("Clicking Save button"). It floats top right instead when an app is fullscreen
  or the task is on another monitor (`--monitor`). Click it, or press
  **Ctrl+Alt+Space**, to stop.
- A landing target appears where the next click will land, just before it happens,
  with what the click is for beside it. `"show me where"` requests draw a ring and a
  callout (overlay `annotate`) and click nothing.
- **Touch the mouse or keyboard and the run pauses.** A bar offers Resume and Stop.
  After Resume the model looks at the screen again before it does anything.

A run started from a terminal with `--live` gets the same layer.

The model sees this layer too, because GNOME records the monitor with the shell's
own widgets on it, and every repaint is a frame the harness has to wait out. So
nothing moves while a task runs, the target is gone before the harness looks again,
and the status stays in the top strip of the screen, which the harness ignores.

To look at every state of the layer without a model, after changing
`extension.js` or `stylesheet.css`:

```bash
extension/preview.sh shots/             # one PNG per state, on a hidden desktop of its own
extension/preview.sh shots/ --windowed  # with the top panel, to see the pill in it
```

```bash
(cd harness && cargo build --release)
extension/install.sh
# log out and back in: Wayland cannot load a new extension into a running shell
gnome-extensions enable openskydive@ceyhun.dev
```

The install script (`extension/install.sh --grounder-endpoint=... --monitor=...`) configures `harness-path`, `endpoint`, optional `grounder-endpoint`, `use-daemon`, `stt-endpoint`, `early-start`, `monitor`, and hotkeys (`toggle`, `voice-toggle`). Tasks started from the box run on your real desktop without asking
before each action; the pause and the stop are the safety net. This has only been
tested on the hidden test desktop, where "you" were a second injected input, so
try harmless tasks first.

To see it without logging out, load it into the test desktop and watch:

```bash
harness/test-desktop.sh start --extension --endpoint=http://127.0.0.1:8021/v1 --grounder-endpoint=http://127.0.0.1:8023/v1
harness/test-desktop.sh run gnome-text-editor
harness/target/release/openskydive watch &
harness/target/release/openskydive act key ctrl+alt+space      # the shortcut
harness/target/release/openskydive act type "Type hello into the editor"
harness/target/release/openskydive act key Enter
```

Limits: input during one of the harness's own actions, which last a second or two
at most, is only noticed right after it. There is no "Esc twice": GNOME does not
let an extension see Esc without taking it away from every app, the harness's own
key presses included.

## macOS

**Written and type-checked, never run.** The port was developed on Linux: it compiles
for `aarch64-apple-darwin` as far as `cargo check` goes, and nobody has built or started
it on a Mac. Expect the first run to turn up bugs.

What is there:

- **Looking** (`harness/src/capture/macos.rs`): a ScreenCaptureKit stream of one monitor.
- **Acting** (`harness/src/desktop/macos.rs`): Quartz mouse and key events. Text is typed
  as Unicode, so any character works and your clipboard is left alone.
- **The on-screen layer** (`harness/src/overlay/macos.rs`): drawn by the harness itself
  with AppKit, in the same design as on GNOME. The capture leaves the harness's own
  windows out, so here the model does not see the layer. That allows two things GNOME
  cannot have: a frame around the screen while a task runs, and a target that stays a
  moment after the click.
- **Touch the mouse or keyboard and the run pauses**, as on GNOME. The harness tags its
  own events, so it can tell them from yours.
- **ctrl+option+space** stops a run. With `openskydive daemon` running it also opens the
  task palette.

Build and run on the Mac (Rust and the Xcode command line tools; ScreenCaptureKit needs macOS 12.3 or newer):

```bash
cd harness && cargo build --release && cd ..
harness/target/release/openskydive --live monitors
harness/target/release/openskydive --live shot now.png
harness/target/release/openskydive --live daemon --endpoint http://HOST:8021/v1 --yes
# then ctrl+option+space, type a task, Return. Or from a second terminal:
harness/target/release/openskydive --live send "Click the Save button."
```

macOS will ask for two permissions, for the terminal (or app) that runs the harness,
under System Settings > Privacy & Security: **Screen & System Audio Recording** to look,
and **Accessibility** to act, to notice your input, and for the shortcut. Grant them and
run the command again.

Not there on macOS: the hidden test desktop (every command needs `--live`), `watch`,
the voice shortcut (the `voice` command records through `ffmpeg` or `sox` if one is installed),
and a way to start at login. The model servers still need a GPU machine; point
`--endpoint` at it. Shortcuts in tasks are Mac shortcuts (`cmd+s`), and the model is
told so.

## Training

[TRAINING.md](TRAINING.md) is the recipe for making the small models accurate on a Mac:
record real screens that macOS labels itself, build a checked training set, fine-tune on
one 24 GB GPU and measure before and after. The tools are in `train/`.

```bash
openskydive prompts --platform macos     # the prompts training data is built from
openskydive shot shot.png --width 1280   # a screenshot scaled as the model sees it
```

The tools were run end to end on drawn scenes. The Mac recorder has not been run on a Mac
yet, so no model has been trained on real screens.

## Speed test

The test measures how long a model takes from getting a screenshot to deciding
where to click, and whether the click lands. It talks to any OpenAI-compatible
server.

Start a server for one model. For vLLM (0.28 or newer for Holo4, Linux with systemd, NVIDIA GPU):

```bash
bench/serve.sh Hcompany/Holo-3.1-4B                       # BF16 on port 8021
QUANT=fp8 KV_DTYPE=fp8 bench/serve.sh Hcompany/Holo-3.1-9B  # quantized FP8 weights + KV cache
bench/serve_pair.sh start                                 # co-host 4B planner (8021) + 0.8B grounder (8023)
```

For quantized GGUF models such as `Holo4-35B-A3B` via `llama-server` (`llama.cpp`):

```bash
bench/serve_gguf.sh Hcompany/Holo4-35B-A3B-GGUF:Q4_K_M    # 4-bit GGUF + mmproj on port 8021
```

Then, in another terminal, with [uv](https://docs.astral.sh/uv/) installed:

```bash
uv run bench/latency.py --mode ground --send 1280x720     # one "where is it" call, reasoning off
uv run bench/latency.py --mode step                       # one agent step, reasoning off
uv run bench/latency.py --mode step --think               # one agent step, reasoning on
uv run bench/latency.py --mode loop --send 1280x720       # multi-turn loop with prefix cache eviction
```

Each run prints a summary (including decode `tok/s` and cached prefix tokens) and saves every request to `bench/results/`. Use `--send` to try smaller frames, `--compact-tools` to omit element descriptions, and `--help` for the other options.

### Without a GPU

`bench/serve_cpu.py` serves a Holo model on the CPU. It is slow: the smallest model
needs about 10 seconds per click on a desktop CPU. Use it to check that everything
works, not to measure speed.

```bash
uv run bench/serve_cpu.py                     # Holo3.1 0.8B on port 8022
uv run bench/latency.py --base-url http://127.0.0.1:8022/v1 --mode ground --send 1280x720 --n 5 --warmup 0
```
