#!/usr/bin/env bash
# Show every state of the on-screen layer without a model, and save a screenshot of each.
#
# Starts a hidden test desktop of its own (it does not touch one you have running),
# loads the extension from this directory into it, walks the layer through its states
# over D-Bus the way the harness would, and stops the desktop again.
#
# Usage: extension/preview.sh [OUT_DIR] [--windowed]
#   OUT_DIR      where the PNGs go (default: a new directory under /tmp)
#   --windowed   use a normal window instead of the fullscreen test app, so the top
#                panel is there and the status pill sits in it
#
# Run it after changing extension.js or stylesheet.css. Needs the harness built:
#   (cd harness && cargo build --release)
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$HERE")
BIN="$ROOT/harness/target/release/openskydive"
TD="$ROOT/harness/test-desktop.sh"

OUT=
APP=testapp
for arg in "$@"; do
  case "$arg" in
    --windowed) APP=editor ;;
    -*) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
    *) OUT=$arg ;;
  esac
done
[ -x "$BIN" ] || { echo "build the harness first: (cd harness && cargo build --release)" >&2; exit 1; }
[ -n "$OUT" ] || OUT=$(mktemp -d /tmp/openskydive-preview-XXXXXX)
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)

export OPENSKYDIVE_TEST_NAME=openskydive-preview
RT="$XDG_RUNTIME_DIR/$OPENSKYDIVE_TEST_NAME"
SCHEMA=org.gnome.shell.extensions.openskydive
SCHEMAS="$RT/home/.local/share/gnome-shell/extensions/openskydive@ceyhun.dev/schemas"
trap '"$TD" stop >/dev/null 2>&1 || true' EXIT

layer() {  # layer <Method> [args...]: call the layer as the harness does
  "$TD" env gdbus call --session --dest org.gnome.Shell --object-path /dev/openskydive/Overlay \
    --method "dev.openskydive.Overlay.$1" "${@:2}" >/dev/null
}
shot() { "$BIN" shot "$OUT/$1.png" >/dev/null && echo "  $OUT/$1.png"; }

"$TD" stop >/dev/null 2>&1 || true
"$TD" start --extension | tail -1
if [ "$APP" = editor ]; then
  "$TD" run gnome-text-editor --new-window >/dev/null
else
  "$TD" run python3 "$ROOT/harness/testapp.py" "$RT/events.jsonl" >/dev/null
fi
sleep 3

"$BIN" act key ctrl+alt+space; sleep 0.7
shot 1-palette
"$BIN" act type "Rename the three newest screenshots by date"; sleep 0.4
shot 2-palette-typed
"$BIN" act key Escape; sleep 0.4

layer Begin "Click the Save button"
layer Status "Clicking Save button"
# The target leaves by itself after 1.5 s; keep it up while the screenshot is taken.
( for _ in 1 2 3 4 5 6 7 8 9 10; do layer Aim 0.058 0.276; sleep 0.35; done ) &
shot 3-running
wait

layer Annotate 0.199 0.276 "Delete is here" 20000
layer Status "Pointing at Delete button"; sleep 0.3
shot 4-look-here

"$BIN" act click 900 500; sleep 0.6   # "you" touch the mouse
shot 5-paused

layer End true "Clicked the Save button and the form closed."; sleep 0.5
shot 6-finished
layer Begin "x"
layer End false "The model server at http://127.0.0.1:8021/v1 did not answer."; sleep 0.5
shot 7-failed

# Voice, with a stand-in that only prints levels: the real `openskydive voice` would open the microphone.
cat > "$RT/fake-voice.sh" <<'EOF'
#!/usr/bin/env bash
[ "${1:-}" = voice ] || exit 0
for level in 0.02 0.09 0.16 0.05 0.12 0.19 0.07 0.03 0.11 0.15 0.06 0.13; do
  printf 'LEVEL\t%s\n' "$level"; sleep 0.08
done
sleep 20
EOF
chmod +x "$RT/fake-voice.sh"
"$TD" env gsettings --schemadir "$SCHEMAS" set "$SCHEMA" harness-path "$RT/fake-voice.sh"
sleep 3.2   # let the last message leave
"$BIN" act key ctrl+alt+v; sleep 1.2
shot 8-listening

errors=$(journalctl --user -u "$OPENSKYDIVE_TEST_NAME-shell" --since "-2min" --no-pager 2>/dev/null \
  | grep -E "JS ERROR|SyntaxError" || true)
if [ -n "$errors" ]; then
  echo "the shell logged errors:" >&2
  echo "$errors" >&2
  exit 1
fi
echo "no errors from the shell; screenshots are in $OUT"
