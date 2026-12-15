#!/usr/bin/env bash
# Install the OpenSkydive GNOME Shell extension for the current user and point
# it at the harness built in this repository.
#
# Usage: extension/install.sh
#
# After the first install, log out and back in (Wayland cannot load a new
# extension into a running shell), then: gnome-extensions enable openskydive@ceyhun.dev
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
UUID=openskydive@ceyhun.dev
SCHEMA=org.gnome.shell.extensions.openskydive
DEST="$HOME/.local/share/gnome-shell/extensions/$UUID"
HARNESS="$HERE/../harness/target/release/openskydive"

[ -x "$HARNESS" ] || { echo "build the harness first: (cd harness && cargo build --release)" >&2; exit 1; }

mkdir -p "$DEST/schemas"
cp "$HERE/metadata.json" "$HERE/extension.js" "$HERE/stylesheet.css" "$DEST/"
cp "$HERE/schemas/$SCHEMA.gschema.xml" "$DEST/schemas/"
glib-compile-schemas "$DEST/schemas"

gsettings --schemadir "$DEST/schemas" set "$SCHEMA" harness-path "$(realpath "$HARNESS")"

echo "installed to $DEST"
echo "harness:  $(realpath "$HARNESS")"
echo "endpoint: $(gsettings --schemadir "$DEST/schemas" get "$SCHEMA" endpoint)"
echo "shortcut: $(gsettings --schemadir "$DEST/schemas" get "$SCHEMA" toggle)"
echo
echo "To change the model server:"
echo "  gsettings --schemadir $DEST/schemas set $SCHEMA endpoint http://127.0.0.1:8022/v1"
