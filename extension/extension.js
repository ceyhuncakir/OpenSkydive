// OpenSkydive: the on-screen layer for the harness.
//
// What it adds to the desktop:
//   - a shortcut that opens a box to type a task, and starts the harness on it;
//   - a status in the top panel while a task runs (click it to stop);
//   - a ring where the next click will land;
//   - a pause the moment you touch the mouse or keyboard, with Resume and Stop.
//
// The harness talks to it over D-Bus (interface dev.openskydive.Overlay on
// org.gnome.Shell), so a run started from a terminal gets the same layer.
//
// How "you touched something" is detected: Mutter's idle monitor fires on any
// input. The harness tells us when its own input starts (MayAct) and ends
// (Acted); input outside those brackets is yours. Input during an action,
// which lasts a second or two at most, is noticed right after it.

import Clutter from 'gi://Clutter';
import Gio from 'gi://Gio';
import GLib from 'gi://GLib';
import Meta from 'gi://Meta';
import Shell from 'gi://Shell';
import St from 'gi://St';

import * as Main from 'resource:///org/gnome/shell/ui/main.js';
import * as PanelMenu from 'resource:///org/gnome/shell/ui/panelMenu.js';
import {Extension} from 'resource:///org/gnome/shell/extensions/extension.js';

const OBJECT_PATH = '/dev/openskydive/Overlay';
const IFACE = `
<node>
  <interface name="dev.openskydive.Overlay">
    <method name="Begin"><arg type="s" direction="in" name="task"/></method>
    <method name="Status"><arg type="s" direction="in" name="text"/></method>
    <method name="Aim">
      <arg type="d" direction="in" name="x"/>
      <arg type="d" direction="in" name="y"/>
    </method>
    <method name="MayAct"><arg type="s" direction="out" name="answer"/></method>
    <method name="Acted"/>
    <method name="End">
      <arg type="b" direction="in" name="ok"/>
      <arg type="s" direction="in" name="text"/>
    </method>
  </interface>
</node>`;

// A task is running unless the state is IDLE or PROMPT.
const State = {
    IDLE: 'idle',
    PROMPT: 'prompt',     // the task box is open
    RUNNING: 'running',
    PAUSED: 'paused',     // you touched the mouse or keyboard
    STOPPING: 'stopping', // stop was pressed; waiting for the harness to go
};

// How long after the harness's own input, or after Resume, input counts as yours again.
const GRACE_AFTER_ACTION_MS = 250;
const GRACE_AFTER_RESUME_MS = 1500;
const RING_SIZE = 50;  // 44 px plus a 3 px border on each side, as in the stylesheet

export default class OpenSkydiveExtension extends Extension {
    enable() {
        this._settings = this.getSettings();
        this._state = State.IDLE;
        this._acting = false;
        this._proc = null;
        this._grab = null;
        this._watchId = 0;
        this._timers = new Set();
        this._idleMonitor = global.backend.get_core_idle_monitor();

        this._bar = new St.BoxLayout({style_class: 'openskydive-bar', reactive: true, visible: false});
        Main.layoutManager.addTopChrome(this._bar, {affectsInputRegion: true});
        this._bar.connect('notify::width', () => this._placeBar());

        this._ring = new St.Widget({style_class: 'openskydive-ring', reactive: false, visible: false});
        Main.layoutManager.addTopChrome(this._ring, {affectsInputRegion: false});

        this._indicator = new PanelMenu.Button(0.5, 'OpenSkydive', true);
        this._indicatorLabel = new St.Label({
            style_class: 'openskydive-indicator',
            y_align: Clutter.ActorAlign.CENTER,
        });
        this._indicator.add_child(this._indicatorLabel);
        this._indicator.connect('button-press-event', () => {
            this._stop();
            return Clutter.EVENT_STOP;
        });
        Main.panel.addToStatusArea(this.uuid, this._indicator, 0, 'right');
        this._indicator.hide();

        const action = Main.wm.addKeybinding(
            'toggle',
            this._settings,
            Meta.KeyBindingFlags.IGNORE_AUTOREPEAT,
            Shell.ActionMode.NORMAL | Shell.ActionMode.OVERVIEW,
            () => this._onShortcut());
        if (action === Meta.KeyBindingAction.NONE)
            console.error('openskydive: could not register the shortcut; something else may own it');

        // Last, so the harness only finds the layer once it is ready.
        this._dbus = Gio.DBusExportedObject.wrapJSObject(IFACE, this);
        this._dbus.export(Gio.DBus.session, OBJECT_PATH);
    }

    disable() {
        // Also runs when the screen locks. A task must not go on unseen, so it ends here.
        this._proc?.force_exit();
        this._proc = null;

        this._dbus?.unexport();
        this._dbus = null;
        Main.wm.removeKeybinding('toggle');

        this._disarm();
        for (const id of this._timers)
            GLib.source_remove(id);
        this._timers.clear();
        this._closePrompt();

        Main.layoutManager.removeChrome(this._bar);
        this._bar.destroy();
        this._bar = null;
        Main.layoutManager.removeChrome(this._ring);
        this._ring.destroy();
        this._ring = null;
        this._indicator.destroy();
        this._indicator = null;
        this._indicatorLabel = null;

        this._idleMonitor = null;
        this._settings = null;
        this._state = State.IDLE;
    }

    // ---- D-Bus methods, called by the harness -----------------------------

    /** A run starts. */
    Begin(task) {
        this._closePrompt();
        this._hideBar();
        this._state = State.RUNNING;
        this._acting = false;
        this._setIndicator(`starting: ${task}`);
        this._armSoon(GRACE_AFTER_ACTION_MS);
    }

    /** One line about what the harness is doing. */
    Status(text) {
        if (this._state === State.RUNNING)
            this._setIndicator(text);
    }

    /** Show where the next click will land. x and y are fractions of the primary monitor. */
    Aim(x, y) {
        if (this._state !== State.RUNNING)
            return;
        const monitor = Main.layoutManager.primaryMonitor;
        this._ring.set_position(
            Math.round(monitor.x + x * monitor.width - RING_SIZE / 2),
            Math.round(monitor.y + y * monitor.height - RING_SIZE / 2));
        this._ring.show();
        // If no action follows, do not leave it on the screen.
        this._later(1500, () => this._ring?.hide());
    }

    /** The harness asks before every action: "go", "paused" or "stop". */
    MayAct() {
        if (this._state === State.STOPPING)
            return 'stop';
        if (this._state === State.PAUSED)
            return 'paused';
        // From here until Acted(), input on the desktop is the harness's own.
        this._acting = true;
        this._disarm();
        this._ring.hide();
        return 'go';
    }

    /** The harness finished its action (or dropped it after a pause). */
    Acted() {
        this._acting = false;
        if (this._state === State.RUNNING)
            this._armSoon(GRACE_AFTER_ACTION_MS);
    }

    /** The run is over. */
    End(ok, text) {
        this._finish(ok, text);
    }

    // ---- the shortcut and the task box --------------------------------------

    _onShortcut() {
        if (this._state === State.IDLE)
            this._openPrompt();
        else if (this._state === State.PROMPT)
            this._closePrompt();
        else
            this._stop();
    }

    _openPrompt() {
        this._state = State.PROMPT;
        this._bar.destroy_all_children();
        const entry = new St.Entry({
            style_class: 'openskydive-entry',
            hint_text: 'What should I do?  (Enter to start, Esc to close)',
            can_focus: true,
        });
        entry.clutter_text.connect('activate', () => {
            const task = entry.get_text().trim();
            this._closePrompt();
            if (task)
                this._startHarness(task);
        });
        entry.clutter_text.connect('key-press-event', (_actor, event) => {
            if (event.get_key_symbol() !== Clutter.KEY_Escape)
                return Clutter.EVENT_PROPAGATE;
            this._closePrompt();
            return Clutter.EVENT_STOP;
        });
        this._bar.add_child(entry);
        this._bar.show();
        // Modal, so the typing goes to the box and not to the app below.
        this._grab = Main.pushModal(this._bar);
        entry.grab_key_focus();
    }

    _closePrompt() {
        if (this._grab) {
            Main.popModal(this._grab);
            this._grab = null;
        }
        if (this._state === State.PROMPT) {
            this._state = State.IDLE;
            this._hideBar();
        }
    }

    _startHarness(task) {
        const path = this._settings.get_string('harness-path');
        if (!path) {
            this._showMessage('✗ The harness path is not set. Run extension/install.sh again.', 8000);
            return;
        }
        // --live is "the desktop this shell runs", --yes because this layer is the safety net.
        const argv = [path, '--live', 'run', task, '--endpoint', this._settings.get_string('endpoint'), '--yes'];
        let proc;
        try {
            proc = Gio.Subprocess.new(argv, Gio.SubprocessFlags.STDOUT_SILENCE | Gio.SubprocessFlags.STDERR_PIPE);
        } catch (e) {
            this._showMessage(`✗ Could not start the harness: ${e.message}`, 8000);
            return;
        }
        this._proc = proc;
        // Show something at once; the harness calls Begin when it is connected.
        this._state = State.RUNNING;
        this._acting = false;
        this._setIndicator(`starting: ${task}`);

        proc.communicate_utf8_async(null, null, (p, result) => {
            let stderr = '';
            try {
                [, , stderr] = p.communicate_utf8_finish(result);
            } catch (e) {
                stderr = e.message;
            }
            if (this._proc !== proc)
                return;
            this._proc = null;
            // Normally End() came first. If the harness went without it, say why.
            if (this._state !== State.IDLE && this._state !== State.PROMPT) {
                const lines = (stderr ?? '').trim().split('\n');
                const reason = lines.findLast(l => l.startsWith('Error:')) ?? lines.at(-1);
                this._finish(false, reason || 'the harness stopped unexpectedly');
            }
        });
    }

    // ---- pause, resume, stop ----------------------------------------------------

    _onUserInput() {
        if (this._state !== State.RUNNING || this._acting)
            return;
        this._state = State.PAUSED;
        this._ring.hide();
        this._setIndicator('paused');

        this._bar.destroy_all_children();
        this._bar.add_child(new St.Label({
            style_class: 'openskydive-label',
            text: 'Paused: you took over.',
            y_align: Clutter.ActorAlign.CENTER,
        }));
        this._bar.add_child(this._button('Resume', 'openskydive-button', () => this._resume()));
        this._bar.add_child(this._button('Stop', 'openskydive-button openskydive-stop', () => this._stop()));
        this._bar.show();
    }

    _resume() {
        if (this._state !== State.PAUSED)
            return;
        this._state = State.RUNNING;
        this._hideBar();
        this._setIndicator('resuming');
        // Your hand is still on the mouse; give it time to leave.
        this._armSoon(GRACE_AFTER_RESUME_MS);
    }

    _stop() {
        if (this._state !== State.RUNNING && this._state !== State.PAUSED)
            return;
        this._state = State.STOPPING;
        this._disarm();
        this._ring.hide();
        this._hideBar();
        this._setIndicator('stopping');
        // The harness sees "stop" at its next MayAct. If it is waiting for the
        // model instead, do not wait with it.
        const proc = this._proc;
        this._later(1500, () => {
            if (proc && this._proc === proc)
                proc.force_exit();
            else if (!proc && this._state === State.STOPPING)
                this._finish(false, 'stopped');  // a run started elsewhere that never came back
        });
    }

    _finish(ok, text) {
        const stopped = this._state === State.STOPPING;
        this._state = State.IDLE;
        this._acting = false;
        this._disarm();
        this._ring.hide();
        this._indicator.hide();
        // "Finished" and not a tick: the text is the model's own report, which nobody has checked.
        if (stopped)
            this._showMessage('■ Stopped.', 3000);
        else if (ok)
            this._showMessage(`Finished: ${text}`, 10000);
        else
            this._showMessage(`✗ ${text}`, 12000);
    }

    // ---- small helpers -------------------------------------------------------------

    _armSoon(delayMs) {
        this._disarm();
        this._later(delayMs, () => {
            if (this._state !== State.RUNNING || this._acting || this._watchId)
                return;
            this._watchId = this._idleMonitor.add_user_active_watch(() => {
                this._watchId = 0;  // the watch fires once
                this._onUserInput();
            });
        });
    }

    _disarm() {
        if (this._watchId) {
            this._idleMonitor.remove_watch(this._watchId);
            this._watchId = 0;
        }
    }

    _later(ms, callback) {
        const id = GLib.timeout_add(GLib.PRIORITY_DEFAULT, ms, () => {
            this._timers.delete(id);
            callback();
            return GLib.SOURCE_REMOVE;
        });
        this._timers.add(id);
    }

    _setIndicator(text) {
        const short = text.length > 60 ? `${text.slice(0, 59)}…` : text;
        this._indicatorLabel.set_text(`OpenSkydive · ${short} · click to stop`);
        this._indicator.show();
    }

    _showMessage(text, ms) {
        this._bar.destroy_all_children();
        // One line: models write long reports, and the first sentence says enough.
        const short = text.length > 110 ? `${text.slice(0, 109)}…` : text;
        const label = new St.Label({style_class: 'openskydive-label', text: short, y_align: Clutter.ActorAlign.CENTER});
        this._bar.add_child(label);
        this._bar.show();
        const shown = label;
        this._later(ms, () => {
            // Only if nothing else has taken the bar over since.
            if (this._bar && this._bar.get_first_child() === shown && this._state === State.IDLE)
                this._hideBar();
        });
    }

    _hideBar() {
        this._bar.hide();
        this._bar.destroy_all_children();
    }

    _placeBar() {
        const monitor = Main.layoutManager.primaryMonitor;
        if (!monitor)
            return;
        this._bar.set_position(
            Math.round(monitor.x + (monitor.width - this._bar.width) / 2),
            monitor.y + Main.panel.height + 14);
    }

    _button(label, styleClass, onClick) {
        const button = new St.Button({style_class: styleClass, label, can_focus: true});
        button.connect('clicked', onClick);
        return button;
    }
}
