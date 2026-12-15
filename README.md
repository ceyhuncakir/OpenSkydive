# OpenSkydive

An open-source take on OpenAI's Skydive: you talk, and a model that watches your
screen clicks and types for you, fast enough to feel live. It runs on your own
machine with open-weight models.

This is an early project. What exists: a harness that lets a model see and control
a GNOME desktop, an on-screen layer for it (a GNOME Shell extension), and a speed
test for picking the model. There is no voice input yet. Read [PLAN.md](PLAN.md) for the design, the phases and the
current results.

## Harness

The harness captures the screen, asks the model what to do, and carries out its
clicks and keystrokes. It needs GNOME on Wayland, GStreamer with the PipeWire
plugin (`gst-launch-1.0`), and Rust to build.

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

`--endpoint` is any OpenAI-compatible server that serves a Holo model: the vLLM
server from the speed test below, or the CPU server if no GPU is free. `--trace`
saves every screenshot the model saw and a log of what it did. Run
`openskydive run --help` for the rest, and `openskydive act --help` to click or
type by hand.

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

- **Ctrl+Alt+Space** opens a box to type a task. Enter starts it.
- While a task runs, the top panel shows what the harness is doing. Click that
  status, or press the shortcut again, to stop.
- A ring appears where the next click will land, just before it happens.
- **Touch the mouse or keyboard and the run pauses.** A bar offers Resume and Stop.
  After Resume the model looks at the screen again before it does anything.

A run started from a terminal with `--live` gets the same layer.

```bash
(cd harness && cargo build --release)
extension/install.sh
# log out and back in: Wayland cannot load a new extension into a running shell
gnome-extensions enable openskydive@ceyhun.dev
```

The install script prints the model server the extension will use and how to
change it. Tasks started from the box run on your real desktop without asking
before each action; the pause and the stop are the safety net. This has only been
tested on the hidden test desktop, where "you" were a second injected input, so
try harmless tasks first.

To see it without logging out, load it into the test desktop and watch:

```bash
harness/test-desktop.sh start --extension --endpoint=http://127.0.0.1:8022/v1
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

## Speed test

The test measures how long a model takes from getting a screenshot to deciding
where to click, and whether the click lands. It talks to any OpenAI-compatible
server.

Start a server for one model. This needs [vLLM](https://docs.vllm.ai) 0.28 or
newer, a Linux machine with systemd, and an NVIDIA GPU:

```bash
bench/serve.sh Hcompany/Holo-3.1-4B          # port 8021, 90% of the GPU, 16 GB RAM cap
```

Then, in another terminal, with [uv](https://docs.astral.sh/uv/) installed:

```bash
uv run bench/latency.py --mode ground --send 1280x720     # one "where is it" call, reasoning off
uv run bench/latency.py --mode step                       # one agent step, reasoning off
uv run bench/latency.py --mode step --think               # one agent step, reasoning on
```

Each run prints a summary and saves every request to `bench/results/`. Use
`--send` to try smaller frames and `--help` for the other options.

### Without a GPU

`bench/serve_cpu.py` serves a Holo model on the CPU. It is slow: the smallest model
needs about 10 seconds per click on a desktop CPU. Use it to check that everything
works, not to measure speed.

```bash
uv run bench/serve_cpu.py                     # Holo3.1 0.8B on port 8022
uv run bench/latency.py --base-url http://127.0.0.1:8022/v1 --mode ground --send 1280x720 --n 5 --warmup 0
```
