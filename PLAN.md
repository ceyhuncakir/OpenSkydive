# OpenSkydive plan

An open-source take on OpenAI's Skydive: you talk, and a model that watches your
screen clicks and types for you, fast enough to feel live. Everything runs on your
own machine by default.

**Status (2026-12-15):**

- Phase 1 (speed test): measured on an RTX 4090 for Holo3.1 0.8B and 4B (BF16,
  FP8 weights+KV, paired planner+grounder, and 16×16 reaction grid). The 9B and
  35B still need disk space. See [Phase 1 results](#phase-1-results).
- Phase 2 (harness): the harness in `harness/` and its GNOME Shell layer in
  `extension/` run with warm `daemon`/`send`, `execute_plan` multi-step batching,
  and Mutter native clipboard paste; **11/11** tasks in `bench/tasks.py` pass on
  the hidden test desktop. Neither has run on a real desktop yet. See
  [Phase 2 status](#phase-2-status).
- On-screen layer (2026-12-17): redesigned around one mark, a landing target, in
  navy and amber; the harness now reports each step in plain words ("Clicking Save
  button"). Checked state by state on the hidden desktop with `extension/preview.sh`,
  and end to end with a scripted stand-in for the model. Not yet run with a real one.
- Phase 6 (macOS, 2026-12-17): the harness is split into shared code and a backend
  per system, and a macOS backend is written (ScreenCaptureKit, Quartz events, an
  AppKit layer). It passes `cargo check --target aarch64-apple-darwin` and has
  **never been built or run on a Mac**. See the [README](README.md#macos).
- Phase 5 (fine-tuning, 2026-12-17): a recipe and tools for the first part, the
  grounder, are in [TRAINING.md](TRAINING.md) and `train/`. The tools were run end to
  end on drawn scenes with both models on the RTX 4090 (0.8B at 960 x 540: 6 of 300
  before, 299 of 300 after). The Mac screen recorder has **never been run on a Mac**,
  so no model has been trained on real screens.
- Phase 3 (voice, steering & annotations): local CPU Parakeet TDT 0.6B INT8 STT
  (`bench/serve_stt.sh`, 0 MiB VRAM), `openskydive voice` / `Ctrl+Alt+V`, mid-task
  `openskydive steer`, and overlay `annotate` callouts are built and verified in
  `bench/tasks.py`. Selective safety gating (Phase 4) remains next.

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

Step 2 has a recipe now, [TRAINING.md](TRAINING.md), and tools for its first part: the
grounder, trained on Mac screens that macOS labels itself. The tools were run end to end on
drawn scenes; nothing has been recorded or trained on a real Mac yet.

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
5. **Fine-tune** the actor and measure the gain. Started: see [TRAINING.md](TRAINING.md).
6. **macOS port**, and the research track if wanted. The port is written; it is done
   when the tasks in `bench/tasks.py` pass on a Mac.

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

### Measured on the GPU

RTX 4090 with nothing else on it, vLLM 0.35, unquantized weights, 40 requests per
row after 3 warm-up requests, 2026-12-15. Times are the median from sending the
request to the complete answer. Encoding the frame adds 5 to 14 ms.

One "where is it" call (`ground`, reasoning off):

| Frame sent | 0.8B | 4B |
|---|---|---|
| 1920 x 1080 | 116 ms, 40 of 40 hits | 370 ms, 40 of 40 |
| 1280 x 720 | 74 ms, 40 of 40 | 240 ms, 40 of 40 |
| 960 x 540 | 70 ms, **1 of 40** | 201 ms, 40 of 40 |

One agent step that answers with a tool call (`step`, 1280 x 720 frame):

| Setting | 0.8B | 4B |
|---|---|---|
| reasoning off, `tool_choice="required"` | 175 ms, 40 of 40 | 599 ms, **35 of 40** |
| reasoning off, `tool_choice="auto"` | 254 ms, 40 of 40 | 1,284 ms, 39 of 40 |
| reasoning on, `tool_choice="required"` | 292 ms, **28 of 40** | 1,570 ms, 40 of 40 |

What this shows:

- A click decision takes 0.07 to 0.4 seconds. An agent step with reasoning on the
  4B takes about 1.6 seconds, most of it writing about 150 output tokens at
  roughly 120 tokens per second.
- Shrinking the frame buys little time and can cost everything: at 960 x 540 the
  0.8B can no longer read the labels.
- The fast settings are the fragile ones. With reasoning off and a forced tool
  call, the 4B wrote lists where a coordinate belongs in 5 of 40 steps. With
  reasoning on, the 0.8B missed 12 of 40, ten of them with no call at all. The 4B
  with reasoning on made no mistake, which is the setting H Company documents.
- The synthetic scenes are easy, so "40 of 40" says the setup works, not that the
  model is reliable on real screens.

The result files are in `bench/results/`. The 0.8B agent-step rows were measured
before a file-naming bug was fixed and their files were not kept.

Real tasks through the harness on a test desktop, 4B on the GPU, default settings:

| Task | Result | Time |
|---|---|---|
| Type a sentence into GNOME Text Editor | Done | 4 s, 2 steps |
| Click the Delete button (test app) | Done | 3 s, 2 steps |
| Type a name into a field and press Enter, with the focus elsewhere | Done, after the typing action was changed to click the field first | 6 s, 3 steps |
| "Open YouTube, find a video about John Hammond and open one." in Firefox | The video opened, through two cookie walls, but the run hit its 20-step limit before the model could say so | 50 s, 20 steps |

One run each. A step costs about 2.5 seconds: 1.1 to 1.9 for the model, the rest
waiting for the screen to settle.

#### Paired FP8 + `execute_plan` + Reaction Grid (`1280×720`, 2026-12-15)

Co-hosting FP8 `Holo-3.1-4B` (`PLANNER_GPU=0.50`, `KV_DTYPE=fp8`, port `8021`) +
`Holo-3.1-0.8B` (`GROUNDER_GPU=0.88` ceiling, port `8023`) via `bench/serve_pair.sh`:

- **16×16 blue-square reaction benchmark** (`bench/reaction_grid.py`, 15 s, `openskydive react`):
  - `0.8B + 4B FP8` fallback: **304.0 clicks/min**, **199.0 ms avg** (`136.8 ms` p50), **82.6% accuracy (`76/92`)**.
  - `4B FP8`: **224.0 clicks/min**, **272.7 ms avg** (`265.0 ms` p50), **96.6% accuracy (`56/58`)**.
- **Warm daemon + `execute_plan` + local CPU STT (`bench/tasks.py`, 11/11 pass, 0 shell journal errors):**
  - Single click (`Click Delete.`): **1.15 s** (0 thinking retries).
  - Two-step batch (`Click Save, then click Cancel.`): **1.56 s** (0 thinking retries).
  - Five-event form batch (`Save`, `Cancel`, `Grace Hopper` + `Enter`, `Delete`): **3.13 s** (0 thinking retries; down from 9.19 s before `execute_plan`).
  - Real apps & Phase 3 checks: GNOME Text Editor file save (**2.73 s**), GNOME Calculator `7*8=56` (**5.99 s**), Nautilus file listing (**0.52 s**), overlay `annotate` without clicking (**1.41 s**), synthesized WAV -> Parakeet CPU STT -> daemon click (**3.09 s**), and mid-task `steer` interrupting `Wait 6s` -> Save instead of Delete (**4.06 s**).
- **Long-horizon hybrid checks (`bench/long_horizon.py`, `--allow-shell --max-images 2 --keep-images 1 --reflect-every 3`):**
  - Hybrid `run_shell` (`sales.csv` -> `total.txt = 42` isolated inside test desktop `$HOME`) + Contact form input + Save: **6.15 s**.
  - Working memory retention (`secret_code.txt = SKY-7492`) across clicks, scroll, and aggressive screenshot eviction (`max-images=2`): **6.13 s**.

### Checked earlier on the CPU

Before the GPU was free, Holo3.1 0.8B ran on the CPU through the same test code
to prove the chain works; those timings were thrown away. It also showed that a
tool-call step writes about 100 tokens against 14 for the plain "where is it"
call, and that a full-HD frame is about 2,040 image tokens and a 1280 x 720 frame
about 900.

### Still to do

- **Holo3.1 9B and Holo4 35B-A3B.** They need about 19 GB and 21 GB of disk. `bench/serve.sh` now supports `QUANT=fp8` and `KV_DTYPE=fp8` for vLLM, and `bench/serve_gguf.sh` covers 4-bit GGUFs on `llama-server`.
- **A harder accuracy set** (a ScreenSpot-Pro subset). The synthetic scenes are too
  easy to separate the models.
- **A loop measurement:** `bench/latency.py --mode loop` now simulates multi-turn runs with batched image eviction and logs `cached_tokens_mean` and `decode_tok_s_p50` — still to be measured on the GPU.
- **A compact action format,** `--compact-tools` is ready in both `bench/latency.py` and the harness for A/B testing, alongside `press_enter` on `type_text` and multi-tool batches.
- **Choose the actor.** The harness now defaults to `--think auto` (fast without reasoning on routine steps, enabling thinking on retries or stalls), `--send-width` capped at 1280, batched screenshot eviction (`--max-images 5 --keep-images 2`) to preserve prefix caching, pixel-diff settle detection, streaming SSE with mid-stream cancel, TLS + API key auth, an optional `--planner-endpoint`, a fast plan-and-ground loop (`--grounder-endpoint`, co-hosted via `bench/serve_pair.sh`), and a warm `daemon` / `send` mode.

To run the matrix for one model:

```bash
bench/serve.sh Hcompany/Holo-3.1-4B
uv run bench/latency.py --mode ground --send 1920x1080
uv run bench/latency.py --mode ground --send 1280x720
uv run bench/latency.py --mode ground --send 960x540
uv run bench/latency.py --mode step --send 1280x720
uv run bench/latency.py --mode step --send 1280x720 --tool-choice auto
uv run bench/latency.py --mode step --send 1280x720 --think
```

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

- The harness drives the layer through one interface (`harness/src/overlay/`): on
  GNOME it calls the Shell extension over D-Bus, on macOS it draws the layer itself.
- GNOME records the monitor with the shell's widgets on it, so the model sees the
  layer and every repaint is a frame to wait out. The layer therefore does not move
  while a task runs, and the running status stays in the top strip that the settle
  check ignores. On macOS the capture leaves the harness's windows out.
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
- vLLM needs `VLLM_USE_FLASHINFER_SAMPLER=0` on a machine whose gcc is newer than
  its CUDA toolkit supports, or it dies at start. `bench/serve.sh` sets it.
- Typing goes wherever the keyboard focus is. In the failed run above, a space and
  Enter meant for a text field pressed a Delete button instead, and the model did
  not notice. The 4B made the same mistake, so the typing action now takes the
  field's position and clicks it first. A claimed success still needs checking
  against the screen.

### Not done yet

- **A run on a Mac.** The macOS backend has only been type-checked on Linux.
- **Training on real screens.** `train/collect_mac.py` has to be run on a Mac first; then
  the first real set, a held-out score, and the later stages listed in
  [TRAINING.md](TRAINING.md#later-stages-not-built).
- **The redesigned layer with a real model.** It was checked with a scripted
  stand-in; `bench/tasks.py` has not been run since (it needs the GPU servers up).
- **A run on a live desktop.** The extension is installed, monitors and default mic are verified, and neither `--live` action injection nor physical mouse/keyboard pause has been exercised yet.
- **Esc twice to stop.** GNOME does not let an extension see Esc without taking it
  away from every app, the harness's own key presses included. Stop is the
  shortcut, the panel status, the fullscreen floating pill, or the bar.
- **Keeping the layer out of the model's screenshots.** The ring and the bars are
  hidden whenever the model looks, while the panel status / fullscreen pill stays inside the top panel strip ignored by pixel-diff settle checks.
- **The safety gate.** Today it is all or nothing: ask before every action or
  before none. There are no rules for risky actions and no prompt-injection tests.
- **Native PipeWire capture** instead of the child process. (Multi-monitor selection `--monitor`/`openskydive monitors`, fullscreen floating pill, early-start streaming voice, streamed model replies with mid-stream cancel, pixel-diff frame settling, batched prefix-cache eviction, adaptive thinking, planner escalation, Mutter native RemoteDesktop clipboard paste, warm `daemon`/`send`/`steer`, `execute_plan` batching, overlay `annotate`, and local Parakeet CPU STT are now in the harness.)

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
