# OpenSkydive plan

An open-source take on OpenAI's Skydive: you talk, and a model that watches your
screen clicks and types for you, fast enough to feel live. Everything runs on your
own machine by default.

**Status (2026-12-15):**

- Phase 1 (speed test): the test code is in `bench/`, but no timing has been
  measured yet because it needs a free GPU. See [Phase 1 results](#phase-1-results).
- Phase 2 (harness): the harness in `harness/` and its on-screen layer in
  `extension/` are built and work on a hidden test desktop. Neither has run on a
  real desktop yet. See [Phase 2 status](#phase-2-status).

## What Skydive is

Skydive launched on 2026-12-14 in the ChatGPT desktop app for macOS. It is closed.

- GPT-6.1 Terra receives a live video of the whole desktop and the user's voice as
  audio, and acts while the user is still talking.
- It answers with text, drawings and annotations on a transparent overlay.
- The user's own mouse and keyboard always win. It pauses for review before sending
  a message or permanently deleting files. Safety monitors check each action before
  it happens.
- OpenAI claims 17x (default tier) to 26x (fastest tier) lower action latency than
  its screenshot-based computer use, and about 2 minutes against 11 per OSWorld 2.1
  task at similar accuracy. It gives no absolute latency.
- OpenAI has published nothing about the architecture, the frame rate or the
  training. We copy the behaviour, not the internals.

## Approach

Do not train a model first. Open-weight models already read a screen, choose
actions and transcribe speech. Skydive's speed comes mostly from the loop around
the model, so we build that loop, measure it, and fine-tune a small model only
where the measurements say it pays.

## Building blocks

| Piece | Open option | Licence | Size |
|---|---|---|---|
| Fast action model | Holo3.1 0.8B, 4B or 9B (H Company, built on Qwen 3.5) | Apache 2.0 | 2.2 / 10.4 / 18.8 GB unquantized |
| Bigger model for hard steps | Holo4 35B-A3B, or Qwen3.8-27B (self-reported 84.3 on OSWorld-Verified) | Apache 2.0 | 21.3 GB / about 17 GB at 4-bit |
| Voice in | Voxtral Realtime (480 ms delay), Nemotron Speech Streaming, Moonshine v2 | Apache 2.0 for Voxtral; check the others | small |
| Desktop control | own harness; Cua and Agent S3 as references | open source | n/a |

Holo4 27B is CC BY-NC 4.0 (research only), so it is not a candidate.

No open model takes a live, readable desktop video and emits actions:

- **Holo** takes up to 5 still images per request and no video.
- **MiniCPM-o 4.5** (Apache 2.0, 9B) does real simultaneous video, audio and output
  on one RTX 4090, but it sees 448 x 448 frames, too coarse to read a desktop, and
  it has no GUI skills.

So version 1 fakes the stream: capture continuously, and send the model the newest
frame only when the screen has changed.

## Design

- **Fast loop (the actor).** A small model sees the latest frame and the current
  sub-goal and emits the next action.
- **Slow loop (the planner).** A bigger model is called only to split a request
  into sub-goals, or when the actor is stuck.
- **Voice.** Streaming speech-to-text feeds partial sentences in, so the actor can
  open the app you named before you finish the sentence.
- **Speed.** Keep the prompt and history in the server's prefix cache so only the
  new frame costs time. Allow several actions per call when no look at the screen
  is needed between them (type, then Enter). Never queue frames: always act on the
  newest one.
- **Harness, Linux first (Rust).** Screen capture through PipeWire and the
  ScreenCast portal. Input through the RemoteDesktop portal. A GNOME Shell
  extension for the overlay, the stop button and the hotkey. macOS comes later.
- **Control and safety, from the first version.**
  - Physical mouse or keyboard input pauses the agent at once. Esc twice stops it.
  - It asks before sending, deleting, paying or running anything as root.
  - Text on the screen is content, never an instruction. Instructions come only
    from the user's voice or keyboard.
  - Nothing from the screen or the microphone is stored by default.

### Conventions Holo is trained on

From H Company's documentation. Breaking one costs accuracy.

- Coordinates come back as integers in [0, 1000], relative to the image that was
  sent. Scale against the same image bytes.
- A single "where is this element" call uses no history, reasoning off and
  temperature 0.
- An agent loop uses function calling with `tool_choice="required"`, wraps each
  screenshot in `<observation>` tags, and keeps at most the last 3 screenshots.
- H recommends leaving reasoning **on** in agent loops. Our fast loop wants it
  off, so phase 1 measures what that costs in accuracy and saves in time.
- Dropping an old screenshot from the history breaks the prefix cache from that
  message on. The loop needs a history policy that keeps the cache.

Two more that we found ourselves, with the 0.8B model:

- **Tool definitions must keep their key order** (name, description, parameters).
  Sent with alphabetically sorted keys, the same model on the same task wrote
  typing calls without their parameter tag.
- **Do not force the answer to start with a tool call.** The model normally writes
  a short note first. Cutting that note off also produced malformed calls.

## Training

1. **Version 1: none.** It runs on downloaded weights.
2. **Later: fine-tune the actor.** Off-the-shelf models are not built to act from
   the last few frames without reasoning, to start on a half-spoken instruction, or
   to handle "no, the other one" mid-task. Training data comes from the big model
   doing tasks in virtual machines, keeping only runs that verifiably succeeded.
   Rough cost: days on a 4090 for the 4B, or a few hundred euros of rented GPU for
   the 9B. This is an estimate.
3. **Never: from scratch.** The closest example, FDM-1 by Standard Intelligence,
   used 11 million hours of screen recordings labelled by a model trained on 40,000
   hours of contractor data, and it is closed.
4. **Optional research.** Put MiniCPM-o's simultaneous-stream scheme onto a GUI
   model. That would be the new open-source contribution, after version 1 works.

Useful open pieces for step 2: VideoAgentTrek's Video2Action (labels actions in
screen recordings), AgentNet (22,625 human trajectories with video; research-only
terms), and the D2E recorder for synchronized screen, keyboard and mouse capture.

## Phases

1. **Speed test.** Measure time from a screen change to a decided click, and click
   accuracy, for each candidate actor. Done when the actor is chosen with numbers.
2. **Harness.** Capture, input, overlay and stop controls, typed instructions only.
   Done when it completes about 20 everyday tasks.
3. **Voice.** Streaming speech, early start, interruption, "show me where" drawings.
4. **Safety and scores.** Confirmation gate, prompt-injection tests, then
   OSWorld-Verified and OSWorld 2.1 with time per task.
5. **Fine-tune** the actor and measure the gain.
6. **macOS port**, and the research track if wanted.

## Phase 1 results

How to run it is in the [README](README.md#speed-test). What the test does:

- It renders a fake desktop window with 30 labelled buttons at 1920 x 1080 and asks
  for a click on one of them. A click counts as a hit when it lands inside that
  button. This is an easy task: it proves the prompt format works and gives a
  latency number. It does not replace ScreenSpot-Pro.
- Every request gets a new image, so no image is ever served from cache.
- `ground` mode is the single "where is this element" call. `step` mode is one
  agent step that answers with a tool call, with reasoning on or off.
- "See to click" is the time to encode the frame plus the time until the model's
  answer is complete. Capture and input injection are not in it yet.

### Measured so far

**There are no latency numbers yet.** On 2026-12-15 the GPU was shared with other
jobs and the server ran out of GPU memory at start, so no timing run was made.

What was checked instead: Holo3.1 0.8B on the CPU, through the same test code, to
prove the chain works. Its timings were thrown away.

| Check | Frame sent | Hits | Tokens in | Tokens out |
|---|---|---|---|---|
| `ground`, reasoning off | 1280 x 720 | 10 of 10 | 1,041 | 14 |
| `ground`, reasoning off | 1920 x 1080 | 4 of 4 | 2,201 | 14 |
| `step`, reasoning off | 1280 x 720 | 10 of 10 | 1,596 | 98 |
| `step`, reasoning on | 1280 x 720 | 3 of 3 | 1,594 | 126 |

What this shows:

- The prompt conventions and the scoring work. Even the smallest model finds every
  button on this easy task.
- A full-HD frame costs about 2,040 image tokens and a 1280 x 720 frame about 900.
- A tool-call step writes about 100 tokens, against 14 for the plain "where is it"
  call. The model writes a sentence first and fills in an element description,
  even with reasoning off. Output length is the first thing to cut in the fast
  loop: use the short JSON call, or constrain the step to a compact action format.
- With reasoning on, the 0.8B model did not close its reasoning block before the
  tool call. Watch the `no_click` count when running `--think` on vLLM.

Limits of this check: it used the CPU server in `bench/serve_cpu.py`, which has no
constrained output and its own small tool-call parser instead of vLLM's. `step`
mode has not yet run against a real vLLM server.

### Still to do

The full run needs a free 24 GB GPU and about 55 GB of disk for the four models
(Holo3.1 0.8B, 4B and 9B on vLLM; Holo4 35B-A3B as a 4-bit GGUF on llama.cpp,
which `bench/serve.sh` does not cover yet). For each model:

```bash
bench/serve.sh Hcompany/Holo-3.1-4B
uv run bench/latency.py --mode ground --send 1920x1080
uv run bench/latency.py --mode ground --send 1280x720
uv run bench/latency.py --mode ground --send 960x540
uv run bench/latency.py --mode step --send 1280x720
uv run bench/latency.py --mode step --think --send 1280x720
```

Then:

- Add a harder accuracy set (a ScreenSpot-Pro subset). The synthetic scenes are too
  easy to separate the models.
- Add a loop measurement: a step with two earlier screenshots already in the
  prefix cache, which is what the real loop will see.
- Choose the actor. Proposed target: median see-to-click under 500 ms, with the
  smallest model whose accuracy holds on the harder set.

## Phase 2 status

The core of the harness is in `harness/` (Rust). The [README](README.md#harness)
shows how to run it.

### What is built

- **Desktop session** (`desktop.rs`). One Mutter remote-desktop session per run,
  over D-Bus: a PipeWire stream of the primary monitor, plus injected pointer,
  button, wheel and key events. GNOME on Wayland only.
- **Capture** (`capture.rs`). A `gst-launch-1.0` child process reads the stream and
  the harness keeps the newest frame. Mutter sends a frame only when the screen
  changed, so the loop waits until the screen has been still for 350 ms before it
  looks.
- **Loop** (`agent.rs`). H Company's documented loop: the task, screenshots in
  `<observation>` tags, tool calls, tool results, the newest three screenshots kept.
- **Actions** (`actions.rs`). Click, double-click, right-click, type, key or
  shortcut, scroll, wait, answer.
- **Stopping.** Ctrl+C, a step limit, an optional prompt before every action, and
  GNOME's own sharing indicator: one click on it ends the session and the run.
- **On-screen layer** (`extension/`, a GNOME Shell extension; `overlay.rs` on the
  harness side). A shortcut opens a box to type a task and starts the harness on
  it. The top panel shows what the harness is doing and stops the run on a click.
  A ring marks where the next click will land. Touching the mouse or keyboard
  pauses the run, with Resume and Stop.
- **Watching** (`openskydive watch`). A live, view-only window on the desktop the
  harness is connected to, for seeing the hidden test desktop.
- **Test desktop** (`test-desktop.sh`). A headless GNOME Shell with its own D-Bus
  session, runtime directory and throwaway home, in one systemd slice, so stopping
  it leaves nothing behind.
- **Self-test** (`selftest.py`, `testapp.py`). Twelve checks of capture and input
  that need no model. All pass.

### What was checked with a model

Holo3.1 0.8B on the CPU server, on the test desktop, 2026-12-15. Each row is one
run, so these show that the chain works, not how reliable the model is.

| Task | Reasoning | Result |
|---|---|---|
| "Click the Save button." (test app) | off | Done: one click, on the button |
| "Type Ada Lovelace into the Name field, then press Enter." (test app) | off | Done: the text and Enter arrived |
| "Type Hello from OpenSkydive into the text editor." (GNOME Text Editor) | off | Failed: the model wrote a malformed typing call with the wrong text, then repeated a click |
| The same Text Editor task | on | Done in two steps, and the model called `answer` |
| "Click the Delete button." (test app) | on | Done: one click, on the button |
| "Type Grace Hopper into the Name field, then press Enter." (test app, right after the row above) | on | Failed, and the model reported success: it typed without clicking the field first, so the keys went to the still-focused Delete button and pressed it twice |

With reasoning off, the 0.8B model also never called `answer`; it reported in
plain text that it was done. The loop therefore takes a second plain reply in a
row as the answer. Reasoning is on by default in the harness (`--no-think` turns
it off), which is also what H Company recommends for agent loops.

### How the on-screen layer works

- The extension exports `dev.openskydive.Overlay` on the shell's D-Bus name. The
  harness reports to it (`Begin`, `Status`, `Aim`, `End`) and asks it before every
  action (`MayAct`: go, paused or stop), then says when the action is over
  (`Acted`). Without the extension these calls do nothing.
- "You touched something" comes from Mutter's idle monitor, which fires on any
  input. Input between `MayAct` and `Acted` is the harness's own; anything else is
  the user's. So input during an action, a second or two at most, is noticed
  right after it.
- An action chosen before a pause is dropped after Resume. The model gets a new
  screenshot and a note that the user took over, and decides again.
- Stop from the layer kills a harness that the extension started after 1.5 s, so
  a slow model call does not delay it.

Checked on a test desktop with the extension loaded, where "the user" was a
second injected input: pause on input, Resume, the grace period after Resume,
pausing again, Stop from the bar and by shortcut (the harness was gone 1.7 s
later), a full run started from the task box, a run started from a terminal, and
the dropped action after Resume.

### What we learned

- Apps lose the first event that comes from a session's new virtual mouse and from
  its new virtual keyboard. The harness spends a harmless event on each when it
  opens a session.
- The CPU server cannot enforce `tool_choice="required"`. How vLLM enforces it for
  this model is still to be checked on the GPU; `--tool-choice auto` is there in
  case it hurts.
- Stopping the sharing from GNOME's indicator ends the Mutter session but not the
  PipeWire reader, so the harness listens for Mutter's `Closed` signal.
- Typing goes wherever the keyboard focus is. In the failed run above, a space and
  Enter meant for a text field pressed a Delete button instead, and the model did
  not notice. The safety gate has to cover typing, not only clicks, and a claimed
  success needs checking against the screen.

### Not done yet

- **A run on a live desktop.** Neither `--live` nor the extension has been tried
  on a real desktop, and the pause has never seen a physical mouse or keyboard.
- **Esc twice to stop.** GNOME does not let an extension see Esc without taking it
  away from every app, the harness's own key presses included. Stop is the
  shortcut, the panel status or the bar.
- **Status when an app is full screen.** The panel is hidden then, so the status
  is too. The pause bar and the shortcut still work.
- **Keeping the layer out of the model's screenshots.** The ring and the bars are
  hidden whenever the model looks, but the panel status is in every frame.
- **The safety gate.** Today it is all or nothing: ask before every action or
  before none. There are no rules for risky actions and no prompt-injection tests.
- **Characters outside the active keyboard layout.** Mutter drops them.
- **More than the primary monitor.**
- **Native PipeWire capture** instead of the child process, and **streamed model
  replies** so an action can start before the reply is complete.
- **The 20 everyday tasks** that close phase 2. They need a bigger model than the
  0.8B, which means the GPU.

## What to expect

- **Speed.** Matching Skydive's feel on short tasks looks realistic.
- **Accuracy.** It will not match a frontier model on long tasks. OSWorld 2.1 is
  108 workflows with a median human time of 1.6 hours, and the best model scored
  20.6% at release. Qwen's 84.3 is on the older benchmark of short tasks.
- **Memory.** A 9B actor and a 27B planner do not fit in 24 GB together. The
  options are a 4B actor with a remote planner, or one 35B model for both.
- **Risk.** An agent with full control of a real desktop that reads untrusted
  content is exposed to prompt injection. Develop inside a virtual machine first.

## Open decisions

- **Platform order.** Recommended: Linux first, because Skydive does not exist
  there.
- **Hosted models.** Recommended: local by default, with any OpenAI-compatible
  endpoint allowed as the planner.
- **Training.** Decide after phases 1 to 4 give real numbers.

## Sources

- [Meet Skydive](https://openai.com/index/meet-skydive/) and the
  [system card appendix](https://deploymentsafety.openai.com/gpt-6-1-terra/skydive)
- [OSWorld 2.1](https://osworld-v2.xlang.ai/)
- [Holo3.1](https://huggingface.co/blog/hcompany/holo31),
  [local inference](https://hub.hcompany.ai/models-api/local-inference.md) and
  [core concepts](https://hub.hcompany.ai/models-api/build-an-agent/core-concepts.md)
- [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)
- [MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5) and its
  [paper](https://arxiv.org/abs/2604.27393)
- [StreamingVLM](https://arxiv.org/abs/2510.09608)
- [VideoAgentTrek](https://arxiv.org/pdf/2510.19488)
- [FDM-1](https://si.inc/posts/fdm1/)
- [OpenCUA and AgentNet](https://arxiv.org/abs/2508.09123)
- [D2E](https://worv-ai.github.io/d2e/)
- [Cua](https://github.com/trycua/cua) and [Agent S](https://github.com/simular-ai/agent-s)
