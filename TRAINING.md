# Training recipe

How to make the small Holo models accurate on a Mac with data we generate ourselves, and
train on it with one 24 GB GPU. The target is everyday use on macOS, not a benchmark.

The recipe fine-tunes the models the harness already runs (Holo 3.1 0.8B and 4B). Nothing is
trained from scratch.

## Where it stands

| Stage | What it gives | State |
|---|---|---|
| 0. Fix the wording | Training rows that carry the harness's own prompts | Works, tested |
| 1. Test set first | A number that says whether training helped | Rule and tooling in place; no Mac data yet |
| 2. Record screens | Pictures of real Mac apps with every element labelled by macOS | Written, logic tested with a made-up element tree. **Never run on a Mac** |
| 3. Build the set | Checked, balanced training rows for "where is this element" | Works, tested |
| 4. Train and measure | Add-on weights, and a score before and after | Works, run on the RTX 4090 with both models |
| 5. Find the misses | More data where the model is weak | By hand, from the files stage 4 writes |
| 6 to 9. Acting, not only pointing | Next-step, recovery, stop and steering data | **Not built.** Described under [Later stages](#later-stages-not-built) |

So today the recipe covers the grounder: the model that is told "Save button" and answers
with a point. That is the first thing to train because the labels are exact and the gain is
easy to measure. Choosing actions comes after.

## Five rules

They are what keeps generated data from quietly making the model worse.

1. **The label comes from the system, never from a model.** macOS says where the Save button
   is. A model's opinion about where it is would train its own mistakes in.
2. **Train on what the model will be sent.** Same prompt text, same picture size, same answer
   format. The builder reads the prompts from the harness and the trainer uses the model's
   own chat template, so nothing is retyped.
3. **Every label is checked before it is used.** macOS is asked what is at the centre of each
   element. If the answer is something else, the element is covered or scrolled away and is
   dropped.
4. **The test set is made of apps the model never trained on.** A model scores well on an app
   it has seen for the wrong reason.
5. **Real apps, not drawn ones.** A model trained on drawn screens learns drawn screens. The
   drawn scenes in this repo are for checking that the tools work, and for nothing else.

## Short version

On the Mac (it needs Accessibility and Screen Recording permission for the terminal):

```bash
uv run train/collect_mac.py menus --out data/raw/mac    # with each app in front, once
uv run train/collect_mac.py watch --out data/raw/mac    # while you use the Mac
```

Copy `data/raw/mac` to the machine with the GPU, then:

```bash
uv run train/build.py data/raw/mac --platform macos --out data/sets/mac-v0 \
    --holdout-apps com.apple.Notes,com.apple.iCal,com.apple.Maps
uv run train/build.py --check data/sets/mac-v0

uv run train/finetune.py --data data/sets/mac-v0 --out data/runs/mac-v0-0.8b --merge
uv run train/finetune.py --data data/sets/mac-v0 --out data/runs/mac-v0-test \
    --adapter data/runs/mac-v0-0.8b/adapter --steps 0 --eval-split test
```

`data/` is not tracked by git.

## The stages

### 0. Fix the wording

`openskydive prompts --platform macos` prints every prompt and tool list the harness sends,
as JSON. `train/prompts.macos.json` and `train/prompts.linux.json` are that output, and
`train/build.py` writes each training request from them.

A harness test (`exported_files_match_the_harness`) fails when someone edits a prompt without
refreshing the files, and names the two commands to run. After that, rebuild the set:
`build.py --check` reports every row whose request no longer matches.

One finding worth keeping: Holo 3.1 answers a grounding request as `{"x":133,"y":737}`, with
no spaces. The training answers are written the same way.

### 1. Test set first

Before recording for training, pick three to five apps that are used often and keep them out
of training for good. Pass them as `--holdout-apps` every time a set is built. Their screens
become `test.jsonl`. `val.jsonl` is for watching a run; `test.jsonl` is looked at once, at
the end.

If no apps are named, the builder holds out about 10% of the apps by itself once five or more
were recorded. With fewer it falls back to holding out screens, and says in its output that
this no longer shows how the model does on an unseen app.

Two outside test sets exist and are not wired in yet: the Mac part of ScreenSpot-Pro, and
macOSWorld.

### 2. Record screens

`train/collect_mac.py` takes a picture of the screen and reads every element of the front app
through the accessibility interface, the one VoiceOver uses. Three modes:

- `menus` opens each menu in the menu bar, records it, and closes it. It chooses nothing. Run
  it once per app. Menus are the cheapest source of exact labels: every command an app has is
  in them, by name.
- `watch` records whenever the screen has changed, while the Mac is used normally.
- `once` records the screen as it is.

What makes the set generalise is variety, and for now that is produced by hand. While
recording, change these between sessions:

- light and dark appearance, and the accent colour
- display scaling (Larger Text to More Space)
- window size and position; full screen and split view
- sidebars and toolbars shown or hidden
- the Dock at the bottom and at the side
- real content: different folders, notes, pages
- every pane of System Settings, every tab of each app's settings window, the open and save
  dialogs, the share sheet, context menus

Web pages are as varied on a Mac as anywhere. Record Safari and Chrome on many different
sites, not on one.

What is never recorded: password managers, any screen with a password field on it, and the
text typed into text fields (left out of the JSON; it is still visible in the picture).
`--only` limits recording to named apps. The pictures show the real screen and stay in the
output directory. Look through them before sharing that directory.

Known gaps, to check on the first run on a Mac:

- Pictures are taken with `screencapture` and scaled down by the builder. The harness scales
  with ScreenCaptureKit. `--harness path/to/openskydive` takes them with the harness instead,
  which is the exact frame the model sees, once the macOS port runs.
- Only the main display is recorded.
- Electron apps expose their elements only when accessibility is switched on for them, and
  custom-drawn apps and games expose nothing.

### 3. Build the set

`train/build.py` turns recorded screens into rows. An element is used only if it passes
every one of these, and the report counts what each check removed:

| Check | Removes |
|---|---|
| kind | Groups, windows and other things nobody asks to click |
| name | Elements without a usable name, or with one over 60 characters |
| on screen | Elements less than 90% on the display |
| hit test | Elements covered by another window or cut off by their list |
| size | Elements under 8 pixels at the size sent, or over 40% of the screen |
| drawn | Boxes with nothing drawn inside them |
| enabled | Greyed-out elements (`--keep-disabled` keeps them) |
| one thing | A row, its cell and its text share a name: they become one target |
| unambiguous | Elements that no phrase can tell apart from a twin |

Each element is then asked for the way the planner or a person would say it. Which ways
apply depends on the element:

| Style | Example |
|---|---|
| name and kind | `Save button` |
| with "the" | `the Save button` |
| name only, when no other element has that name | `Save` |
| in its container | `Delete button in the Export dialog` |
| by what it does, from the tooltip | `show or hide the sidebar` |
| by position, for twins that line up | `the second Edit button from the top` |

The answer is the centre of the element, in the model's [0, 1000] coordinates.

Balance, so that no element or app drowns the rest: at most 12 elements per screen, and one
name in one app at most 20 times (`--per-screen`, `--per-name`). The second cap matters:
without it the Apple menu and the window's close button would be the most common rows in
the set.

Screens that show the same window always land in the same split.

Read `report.json` after every build. If one app or one kind of element dominates
`rows_by_app` or `rows_by_kind`, record more of the rest before training.

### 4. Train and measure

`train/finetune.py` trains LoRA add-on weights, on the language part and the part that looks
at the picture, and leaves the model's own weights alone. The loss is taken on the answer
only. It measures the share of answers that land inside the element's box, before and after,
and writes the scores, a training log and the weights to `--out`.

```bash
uv run train/finetune.py --data data/sets/mac-v0 --out data/runs/mac-v0-0.8b            # 0.8B
uv run train/finetune.py --data data/sets/mac-v0 --out data/runs/mac-v0-4b \
    --model Hcompany/Holo-3.1-4B                                                        # 4B
```

`--steps` is the number of updates, each from 8 rows by default. Add `--eval-every 100` to
see where the score stops rising and stop there. `--merge` also writes the whole model with
the add-on folded in, which `bench/serve.sh <that directory>` should be able to serve (the
merged model was loaded and measured with transformers here, not yet served with vLLM).

Memory for one training step, measured on the RTX 4090, 1280 x 800 pictures (about 1,150
tokens per row):

| Model | Rows at once | With checkpointing (default) | Without |
|---|---|---|---|
| 0.8B | 2 | 8.4 GB | 22.0 GB |
| 0.8B | 4 | 15.2 GB | out of memory |
| 4B | 1 | 12.3 GB | out of memory |
| 4B | 2 | 15.9 GB | out of memory |
| 4B | 4 | out of memory | out of memory |

The default (2 rows at once, 4 batches per step) fits both models. Speed at that setting was
about 3 rows a second for the 0.8B and about 1 row a second for the 4B, from single steps,
so going once through 100,000 rows would take roughly 9 hours and 25 hours. Those two totals
are estimates.

transformers says two optional packages (`flash-linear-attention`, `causal_conv1d`) make
this model family faster. They were not tried.

### 5. Find the misses

`eval_after.json` holds the score by phrasing style and sample answers. Split the misses by
app and by kind of element, record more screens of what is weak, rebuild, train again. Add
data only when the held-out score goes up. This loop, more than any single run, is what
makes the model accurate.

## File formats

A recorded screen is `<id>.png` plus `<id>.json`:

```json
{
  "id": "mac-20261217T141501-00007",
  "source": "macos-ax",
  "image": "mac-20261217T141501-00007.png",
  "app": "com.apple.finder",
  "group": "com.apple.finder|Documents",
  "elements": [
    {"role": "AXButton", "subrole": "", "title": "Save", "description": "", "help": "",
     "enabled": true, "box": [0.412, 0.630, 0.468, 0.660], "hit": true,
     "container": {"name": "Export", "role": "AXSheet"}, "parent": 14}
  ]
}
```

`box` is left, top, right, bottom as shares of the display, so it does not depend on the
picture's size. `hit` is the result of the hit test: true, false, or absent when it was not
tested. `group` keeps screens of one window in one split. Any tool that writes this format
can feed the builder; the drawn scenes do.

A training row:

```json
{
  "id": "mac-20261217T141501-00007#31#0",
  "task": "ground",
  "image": "images/mac-20261217T141501-00007.png",
  "target": "Save button",
  "box": [412, 630, 468, 660],
  "point": [440, 645],
  "messages": [
    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "<the harness's grounding request>"}]},
    {"role": "assistant", "content": "{\"x\":440,\"y\":645}"}
  ],
  "meta": {"app": "com.apple.finder", "kind": "button", "style": "name and kind"}
}
```

## What was checked, and what was not

Checked on this machine (Fedora, RTX 4090), 2026-12-17:

- 36 Python tests for the builder and the recorder's logic, 49 harness tests, and the macOS
  type check pass.
- **The whole chain works end to end**, on drawn scenes at 960 x 540, the size at which the
  untrained 0.8B fails (see [PLAN.md](PLAN.md#measured-on-the-gpu)). `train/drawn.py` wrote
  700 scenes, the builder made 13,920 training rows, and the 0.8B was trained for 60 steps
  (480 rows, under 3 minutes, 5.7 GB):

  | Measured on scenes it never trained on | Before | After |
  |---|---|---|
  | Validation scenes, 960 x 540 | 7 of 300 | 298 of 300 |
  | Test scenes, 960 x 540 | 6 of 300 | 299 of 300 |
  | Scenes at 1280 x 720, a size it was not trained on | 197 of 200 | 200 of 200 |
  | Test scenes with every picture swapped for another | 0 of 200 | 7 of 200 |

  The last row shows the model answers from the picture and not from the question. The
  merged model scores the same 299 of 300.
- 20 rows alone already took the 0.8B from 3 to 191 of 200. With the picture part frozen
  (`--language-only`), 120 rows reached 30 of 100, against 294 of 300 with it trained. So the
  fault at that size was mostly in how the model reads the picture, and it was a shallow one.
- The 4B trains too: 83 to 97 of 100 on the same scenes after 8 steps, 13.2 GB.

Not checked:

- **Anything on a Mac.** The recorder has never run. No real app has been recorded and no
  model has been trained on real screens.
- **Whether the gain carries over to real apps.** The drawn result proves the tools work. It
  was an easy case: one layout, 60 button names, a fault that 20 examples fixed. Real screens
  will not improve this fast.
- Serving a tuned model with vLLM, and running the harness against it.

## Later stages (not built)

In the order they would be built.

6. **Explore apps unattended, in a virtual machine.** A walker that presses controls and
   records what appears, with a snapshot to return to. This is where volume comes from: a
   person clicking through apps does not scale. It must not run on a real desktop, which is
   why it is not part of the recorder. Apple's virtualisation runs at most two macOS guests
   per Mac, so throughput is tied to the number of Macs.
7. **Descriptions written by a larger model.** "The button that shares this page" for an icon
   with no tooltip. Each one is kept only if the larger model, shown the screen and the
   description, points back inside the same box. Use open-weights teachers; hosted providers
   generally forbid training on their output.
8. **Tasks with checkers, for choosing actions.** A task is a setup script, an instruction and
   a program that says whether it worked (a file exists, a setting changed, AppleScript
   reports a new note). Right answers come from two places: a script that knows the path
   through the accessibility tree and replays it as clicks, which is exact, and runs of a
   larger model that the checker passed. The harness first has to save the exact request and
   reply of every model call; `--trace` saves only screenshots and tool names today.
   `train/finetune.py` already lays out rows with several pictures and tool calls through the
   chat template, but that path has not been tested.
9. **Recovery, stopping and steering.** Run the small model, and wherever it goes wrong, label
   the state it reached with the correct next action. Add finished screens that should be
   answered with "done", impossible requests, mid-task corrections and half-spoken
   instructions. Recovery data is what moves a model from 95% a step to 99%, and 99% a step
   is what a 20-step task needs to succeed four times in five.

One more gap: a grounding request has no way to answer "that is not on the screen". The
harness would have to accept such an answer before the model can be trained to give it.

## Files

| File | What it does |
|---|---|
| `train/collect_mac.py` | Records labelled screens on a Mac |
| `train/build.py` | Checks, phrases, balances and splits them into training rows |
| `train/finetune.py` | Trains LoRA weights and measures before and after |
| `train/drawn.py` | Writes drawn scenes in the recorder's format, to test the tools |
| `train/prompts.*.json` | The harness's prompts, written by `openskydive prompts` |
| `train/test_*.py` | `uv run --with pillow python -m unittest discover -s train -p 'test_*.py'` |
