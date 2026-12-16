#!/usr/bin/env bash
# Install the OpenSkydive GNOME Shell extension for the current user and point
# it at the harness built in this repository.
#
# Usage: extension/install.sh [--endpoint=URL] [--grounder-endpoint=URL] [--monitor=CONNECTOR]
#
# After the first install, log out and back in (Wayland cannot load a new
# extension into a running shell), then: gnome-extensions enable openskydive@ceyhun.dev
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
UUID=openskydive@ceyhun.dev
SCHEMA=org.gnome.shell.extensions.openskydive
DEST="$HOME/.local/share/gnome-shell/extensions/$UUID"
HARNESS="$HERE/../harness/target/release/openskydive"

ENDPOINT=
GROUNDER_ENDPOINT=
MONITOR=
for arg in "$@"; do
  case "$arg" in
    --endpoint=*) ENDPOINT=${arg#--endpoint=} ;;
    --grounder-endpoint=*) GROUNDER_ENDPOINT=${arg#--grounder-endpoint=} ;;
    --monitor=*) MONITOR=${arg#--monitor=} ;;
    *) echo "usage: $0 [--endpoint=URL] [--grounder-endpoint=URL] [--monitor=CONNECTOR]" >&2; exit 1 ;;
  esac
done

[ -x "$HARNESS" ] || { echo "build the harness first: (cd harness && cargo build --release)" >&2; exit 1; }

mkdir -p "$DEST/schemas"
cp "$HERE/metadata.json" "$HERE/extension.js" "$HERE/stylesheet.css" "$DEST/"
cp "$HERE/schemas/$SCHEMA.gschema.xml" "$DEST/schemas/"
glib-compile-schemas "$DEST/schemas"

gsettings --schemadir "$DEST/schemas" set "$SCHEMA" harness-path "$(realpath "$HARNESS")"
[ -n "$ENDPOINT" ] && gsettings --schemadir "$DEST/schemas" set "$SCHEMA" endpoint "$ENDPOINT"
[ -n "$GROUNDER_ENDPOINT" ] && gsettings --schemadir "$DEST/schemas" set "$SCHEMA" grounder-endpoint "$GROUNDER_ENDPOINT"
[ -n "$MONITOR" ] && gsettings --schemadir "$DEST/schemas" set "$SCHEMA" monitor "$MONITOR"

echo "installed to $DEST"
echo "harness:     $(realpath "$HARNESS")"
echo "endpoint:    $(gsettings --schemadir "$DEST/schemas" get "$SCHEMA" endpoint)"
echo "grounder:    $(gsettings --schemadir "$DEST/schemas" get "$SCHEMA" grounder-endpoint)"
echo "daemon:      $(gsettings --schemadir "$DEST/schemas" get "$SCHEMA" use-daemon)"
echo "stt:         $(gsettings --schemadir "$DEST/schemas" get "$SCHEMA" stt-endpoint)"
echo "early-start: $(gsettings --schemadir "$DEST/schemas" get "$SCHEMA" early-start)"
echo "monitor:     $(gsettings --schemadir "$DEST/schemas" get "$SCHEMA" monitor)"
echo "shortcut:    $(gsettings --schemadir "$DEST/schemas" get "$SCHEMA" toggle)"
echo "voice:       $(gsettings --schemadir "$DEST/schemas" get "$SCHEMA" voice-toggle)"
echo
echo "To configure servers or pick a monitor (run 'openskydive --live monitors' to list):"
echo "  gsettings --schemadir $DEST/schemas set $SCHEMA endpoint http://127.0.0.1:8021/v1"
echo "  gsettings --schemadir $DEST/schemas set $SCHEMA grounder-endpoint http://127.0.0.1:8023/v1"
echo "  gsettings --schemadir $DEST/schemas set $SCHEMA monitor DP-3"
