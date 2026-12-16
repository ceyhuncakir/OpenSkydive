#!/usr/bin/env bash
# A hidden second GNOME desktop for developing and testing the harness.
#
# It runs headless (no window, no monitor) with its own D-Bus session, its own
# runtime directory and a throwaway home directory, so an agent working on it
# does not see your real desktop, your settings or your files in ~.
# It is the same user account, though: it shares the PipeWire daemon (which
# carries the screen capture), the system services and the rest of the disk.
#
# Usage:
#   harness/test-desktop.sh start [WIDTHxHEIGHT] [--extension] [--endpoint=URL] [--grounder-endpoint=URL] [--no-daemon]
#                                                  start it (default 1280x720); --extension
#                                                  also loads the OpenSkydive shell extension,
#                                                  --endpoint/--grounder-endpoint set the model servers
#   harness/test-desktop.sh run <command...>       start an app on it
#   harness/test-desktop.sh env <command...>       run a command in its environment and wait
#                                                  (gsettings, gdbus, ...)
#   harness/test-desktop.sh status                 is it running?
#   harness/test-desktop.sh stop                   stop everything on it and delete its home
#
# Everything on it runs in the systemd user slice openskydive-test.slice.
# Logs: journalctl --user -u openskydive-test-shell
#
# Set OPENSKYDIVE_TEST_NAME to run a second, separate test desktop next to the
# default one; the harness reads the same variable.
set -euo pipefail

NAME="${OPENSKYDIVE_TEST_NAME:-openskydive-test}"
RT="$XDG_RUNTIME_DIR/$NAME"   # private runtime directory
BUS="unix:path=$RT/bus"
SLICE=$NAME.slice
SHELL_UNIT=$NAME-shell

desktop_env() {
  # The environment every process on the test desktop runs with.
  env -u DISPLAY -u WAYLAND_DISPLAY -u XAUTHORITY -u DESKTOP_STARTUP_ID -u XDG_ACTIVATION_TOKEN \
    XDG_RUNTIME_DIR="$RT" \
    DBUS_SESSION_BUS_ADDRESS="$BUS" \
    HOME="$RT/home" \
    XDG_SESSION_TYPE=wayland \
    GDK_BACKEND=wayland \
    "$@"
}

unit() {
  # unit <name> <command...>: run a command on the test desktop as a transient systemd unit.
  local name=$1
  shift
  systemd-run --user --quiet --collect --slice "$SLICE" --unit "$name" \
    "$(command -v env)" -u DISPLAY -u WAYLAND_DISPLAY -u XAUTHORITY -u DESKTOP_STARTUP_ID -u XDG_ACTIVATION_TOKEN \
    XDG_RUNTIME_DIR="$RT" DBUS_SESSION_BUS_ADDRESS="$BUS" HOME="$RT/home" \
    XDG_SESSION_TYPE=wayland GDK_BACKEND=wayland "$@"
}

running() { systemctl --user is-active --quiet "$SHELL_UNIT"; }

stop_all() {
  systemctl --user stop "$SLICE" 2>/dev/null || true
  # File-system helpers mount inside the runtime directory; unmount what they left.
  if [ -d "$RT" ]; then
    { grep " $RT/" /proc/mounts || true; } | cut -d' ' -f2 | while read -r mount; do
      fusermount3 -uz "$mount" 2>/dev/null || true
    done
    rm -rf "$RT"
  fi
}

case "${1:-}" in
  start)
    if running; then echo "already running"; exit 0; fi
    SIZE=1280x720
    EXTENSION=no
    ENDPOINT=
    GROUNDER_ENDPOINT=
    USE_DAEMON=yes
    for arg in "${@:2}"; do
      case "$arg" in
        --extension) EXTENSION=yes ;;
        --endpoint=*) ENDPOINT=${arg#--endpoint=} ;;
        --grounder-endpoint=*) GROUNDER_ENDPOINT=${arg#--grounder-endpoint=} ;;
        --no-daemon) USE_DAEMON=no ;;
        *x*) SIZE=$arg ;;
        *) echo "unknown option: $arg" >&2; exit 1 ;;
      esac
    done
    stop_all
    mkdir -p -m 700 "$RT" "$RT/home"
    # Share only the PipeWire daemon with the real session.
    ln -s "$XDG_RUNTIME_DIR/pipewire-0" "$RT/pipewire-0"
    ln -s "$XDG_RUNTIME_DIR/pipewire-0.lock" "$RT/pipewire-0.lock"

    unit "$NAME-bus" dbus-daemon --session --address="$BUS" --nofork --nopidfile
    for _ in $(seq 50); do [ -S "$RT/bus" ] && break; sleep 0.1; done

    # Settings for a quiet, predictable desktop, written before the shell reads them.
    set_key() { desktop_env gsettings set "$@" 2>/dev/null || echo "note: could not set $1 $2" >&2; }
    set_key org.gnome.shell welcome-dialog-last-shown-version 999    # no first-run dialog
    set_key org.gnome.desktop.interface enable-animations false      # screens settle at once
    set_key org.gnome.desktop.session idle-delay 0                   # never blank
    set_key org.gnome.desktop.screensaver lock-enabled false         # never lock
    set_key org.gnome.desktop.search-providers disable-external true # do not start other apps' search helpers
    set_key org.gnome.software download-updates false                # no background system updates
    set_key org.gnome.software allow-updates false

    if [ "$EXTENSION" = yes ]; then
      # Same install script as for the real desktop, pointed at the throwaway home.
      desktop_env "$(dirname "$0")/../extension/install.sh" >/dev/null
      EXT_SCHEMAS="$RT/home/.local/share/gnome-shell/extensions/openskydive@ceyhun.dev/schemas"
      if [ -n "$ENDPOINT" ]; then
        desktop_env gsettings --schemadir "$EXT_SCHEMAS" \
          set org.gnome.shell.extensions.openskydive endpoint "$ENDPOINT"
      fi
      if [ -n "$GROUNDER_ENDPOINT" ]; then
        desktop_env gsettings --schemadir "$EXT_SCHEMAS" \
          set org.gnome.shell.extensions.openskydive grounder-endpoint "$GROUNDER_ENDPOINT"
      fi
      if [ "$USE_DAEMON" = no ]; then
        desktop_env gsettings --schemadir "$EXT_SCHEMAS" \
          set org.gnome.shell.extensions.openskydive use-daemon false
      fi
      set_key org.gnome.shell disable-user-extensions false
      set_key org.gnome.shell enabled-extensions "['openskydive@ceyhun.dev']"
    fi

    unit "$SHELL_UNIT" gnome-shell --headless --no-x11 --virtual-monitor "$SIZE" --wayland-display wayland-0
    for _ in $(seq 100); do [ -S "$RT/wayland-0" ] && break; sleep 0.1; done
    # Ready means the shell also answers on D-Bus, which is how the harness reaches it.
    desktop_env gdbus wait --session --timeout 20 org.gnome.Mutter.RemoteDesktop 2>/dev/null || true
    if ! running || [ ! -S "$RT/wayland-0" ]; then
      echo "the test desktop did not start; see: journalctl --user -u $SHELL_UNIT" >&2
      stop_all
      exit 1
    fi
    # A fresh GNOME session opens the overview a moment after it starts. Close it
    # until it stays closed, so apps start on the plain desktop.
    shell_overview() {
      desktop_env gdbus call --session --dest org.gnome.Shell --object-path /org/gnome/Shell \
        --method "org.freedesktop.DBus.Properties.$1" org.gnome.Shell OverviewActive "${@:2}" 2>/dev/null || true
    }
    closed=0
    for _ in $(seq 20); do
      sleep 0.3
      if [[ "$(shell_overview Get)" == *true* ]]; then
        shell_overview Set "<false>" >/dev/null
        closed=0
      else
        closed=$((closed + 1))
        [ "$closed" -ge 4 ] && break
      fi
    done
    echo "test desktop running at $SIZE$([ "$EXTENSION" = yes ] && echo ", with the OpenSkydive extension")"
    ;;
  run)
    shift
    running || { echo "not running; start it first" >&2; exit 1; }
    name="$NAME-app-$(date +%s%N)"
    unit "$name" "$(command -v env)" WAYLAND_DISPLAY=wayland-0 "$@"
    echo "started: $* (unit $name)"
    ;;
  env)
    shift
    running || { echo "not running; start it first" >&2; exit 1; }
    # Replace this script by the command, so nothing of it is left waiting.
    exec env -u DISPLAY -u XAUTHORITY -u DESKTOP_STARTUP_ID -u XDG_ACTIVATION_TOKEN \
      XDG_RUNTIME_DIR="$RT" DBUS_SESSION_BUS_ADDRESS="$BUS" HOME="$RT/home" \
      XDG_SESSION_TYPE=wayland GDK_BACKEND=wayland WAYLAND_DISPLAY=wayland-0 "$@"
    ;;
  status)
    if running; then echo "running"; else echo "not running"; exit 1; fi
    ;;
  stop)
    stop_all
    echo "stopped"
    ;;
  *)
    sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
