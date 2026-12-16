// OpenSkydive: the on-screen layer for the harness.
//
// What it adds to the desktop:
//   - a shortcut that opens a palette to type a task, and starts the harness on it;
//   - a status pill in the top panel while a task runs (click it to stop);
//   - a landing target where the next click will land, with what the click is for;
//   - a pause the moment you touch the mouse or keyboard, with Resume and Stop.
//
// The harness talks to it over D-Bus (interface dev.openskydive.Overlay on
// org.gnome.Shell), so a run started from a terminal gets the same layer.
//
// How "you touched something" is detected: Mutter's idle monitor fires on any
// input. The harness tells us when its own input starts (MayAct) and ends
// (Acted); input outside those brackets is yours. Input during an action,
// which lasts a second or two at most, is noticed right after it.
//
// The model sees this layer too: GNOME records the monitor with the shell's
// own widgets on it, and every repaint is a new frame the harness has to wait
// out. So nothing here moves while a task runs, the target and its label are
// gone before the harness looks again, and the running status stays in the
// top strip of the screen, which the harness ignores.

import Clutter from 'gi://Clutter';
import Gio from 'gi://Gio';
import GLib from 'gi://GLib';
import Meta from 'gi://Meta';
import Pango from 'gi://Pango';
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
    <method name="Annotate">
      <arg type="d" direction="in" name="x"/>
      <arg type="d" direction="in" name="y"/>
      <arg type="s" direction="in" name="label"/>
      <arg type="u" direction="in" name="duration_ms"/>
    </method>
    <method name="ClearAnnotations"/>
    <signal name="StopRequested"/>
  </interface>
</node>`;

// A task is running unless the state is IDLE or PROMPT.
const State = {
    IDLE: 'idle',
    PROMPT: 'prompt',     // the task palette is open
    RUNNING: 'running',
    PAUSED: 'paused',     // you touched the mouse or keyboard
    STOPPING: 'stopping', // stop was pressed; waiting for the harness to go
};

// How long after the harness's own input, or after Resume, input counts as yours again.
const GRACE_AFTER_ACTION_MS = 250;
const GRACE_AFTER_RESUME_MS = 1500;

// The colours of the drawn marks. The stylesheet uses the same ones for everything else.
const CANOPY = [1.0, 0.698, 0.141];    // #ffb224: the agent is doing this
const CONTRAIL = [0.498, 0.831, 1.0];  // #7fd4ff: waiting for you
const FLARE = [1.0, 0.365, 0.302];     // #ff5d4d: stopping, or it failed
const INK = [0.071, 0.145, 0.290];     // #12254a: the surface, and the outline under bright strokes

const Tone = {RUN: 'run', WAIT: 'wait', STOP: 'stop'};
const TONE_RGB = {run: CANOPY, wait: CONTRAIL, stop: FLARE};

// The bar is either the task palette, lower on the screen, or a one-line strip under the panel.
const BarMode = {PALETTE: 'palette', STRIP: 'strip'};

function ring(cr, cx, cy, r, width, rgb, alpha = 1) {
    cr.setSourceRGBA(rgb[0], rgb[1], rgb[2], alpha);
    cr.setLineWidth(width);
    cr.arc(cx, cy, r, 0, 2 * Math.PI);
    cr.stroke();
}

function disc(cr, cx, cy, r, rgb, alpha = 1) {
    cr.setSourceRGBA(rgb[0], rgb[1], rgb[2], alpha);
    cr.arc(cx, cy, r, 0, 2 * Math.PI);
    cr.fill();
}

function ticks(cr, cx, cy, from, to, width, rgb, alpha = 1) {
    cr.setSourceRGBA(rgb[0], rgb[1], rgb[2], alpha);
    cr.setLineWidth(width);
    for (const [dx, dy] of [[1, 0], [0, 1], [-1, 0], [0, -1]]) {
        cr.moveTo(cx + dx * from, cy + dy * from);
        cr.lineTo(cx + dx * to, cy + dy * to);
        cr.stroke();
    }
}

/** The landing target: where the next click lands. Drawn on a 56-unit grid. */
function drawTarget(area, rgb) {
    const cr = area.get_context();
    const [w, h] = area.get_surface_size();
    const u = Math.min(w, h) / 56;
    const cx = w / 2;
    const cy = h / 2;
    disc(cr, cx, cy, 27 * u, rgb, 0.14);
    // A dark stroke under the bright one, so the mark reads on light and on dark windows.
    ring(cr, cx, cy, 18 * u, 5.5 * u, INK, 0.55);
    ticks(cr, cx, cy, 18 * u, 26.5 * u, 5.5 * u, INK, 0.55);
    ring(cr, cx, cy, 18 * u, 2.5 * u, rgb);
    ticks(cr, cx, cy, 18 * u, 26 * u, 2.5 * u, rgb);
    disc(cr, cx, cy, 4.8 * u, INK, 0.9);
    disc(cr, cx, cy, 2.8 * u, rgb);
    cr.$dispose();
}

/** The same target, small, as the mark of the palette and of the status pill. 16-unit grid. */
function drawGlyph(area, rgb) {
    const cr = area.get_context();
    const [w, h] = area.get_surface_size();
    const u = Math.min(w, h) / 16;
    ring(cr, w / 2, h / 2, 5.8 * u, 1.7 * u, rgb);
    disc(cr, w / 2, h / 2, 2.2 * u, rgb);
    cr.$dispose();
}

/** "Look here": a ring with an open centre, so it does not cover what it points at. 64-unit grid. */
function drawPin(area, rgb) {
    const cr = area.get_context();
    const [w, h] = area.get_surface_size();
    const u = Math.min(w, h) / 64;
    disc(cr, w / 2, h / 2, 31 * u, rgb, 0.10);
    ring(cr, w / 2, h / 2, 24 * u, 6.5 * u, INK, 0.5);
    ring(cr, w / 2, h / 2, 24 * u, 3 * u, rgb);
    cr.$dispose();
}

/** The microphone level, newest on the right. */
function drawMeter(area, levels, rgb) {
    const cr = area.get_context();
    const [w, h] = area.get_surface_size();
    const slot = w / levels.length;
    const bar = slot * 0.5;
    cr.setSourceRGBA(rgb[0], rgb[1], rgb[2], 1);
    levels.forEach((level, i) => {
        const barH = Math.max(3, level * h);
        cr.rectangle(i * slot + (slot - bar) / 2, (h - barH) / 2, bar, barH);
        cr.fill();
    });
    cr.$dispose();
}

/** '<Control><Alt>space' as 'Ctrl Alt Space'. */
function prettyAccel(accel) {
    const names = {control: 'Ctrl', primary: 'Ctrl', alt: 'Alt', shift: 'Shift', super: 'Super', meta: 'Meta'};
    const mods = [...accel.matchAll(/<([^>]+)>/g)].map(m => names[m[1].toLowerCase()] ?? m[1]);
    const key = accel.replace(/<[^>]+>/g, '');
    return [...mods, key.length === 1 ? key.toUpperCase() : key.charAt(0).toUpperCase() + key.slice(1)].join(' ');
}

export default class OpenSkydiveExtension extends Extension {
    enable() {
        this._settings = this.getSettings();
        this._state = State.IDLE;
        this._acting = false;
        this._proc = null;
        this._daemon = null;
        this._daemonKey = null;
        this._startSeq = 0;
        this._voiceProc = null;
        this._voiceStdin = null;
        this._voiceLabel = null;
        this._voiceMeter = null;
        this._levels = [0, 0, 0, 0, 0, 0];
        this._annotations = [];
        this._statusText = '';
        this._lastStatus = '';
        this._tone = Tone.RUN;
        this._history = [];  // tasks typed since the shell started; never written anywhere
        this._barMode = BarMode.STRIP;
        this._aimTimer = 0;
        this._fsSignalId = 0;
        this._grab = null;
        this._watchId = 0;
        this._timers = new Set();
        this._idleMonitor = global.backend.get_core_idle_monitor();

        this._scrim = new St.Widget({style_class: 'openskydive-scrim', reactive: false, visible: false});
        Main.layoutManager.addTopChrome(this._scrim, {affectsInputRegion: false});

        this._bar = new St.BoxLayout({style_class: 'openskydive-card', reactive: true, visible: false});
        this._bar.layout_manager.orientation = Clutter.Orientation.VERTICAL;
        Main.layoutManager.addTopChrome(this._bar, {affectsInputRegion: true});
        this._bar.connect('notify::width', () => this._placeBar());
        this._bar.connect('button-press-event', (_actor, event) => this._onBarPress(event));

        this._marker = new St.DrawingArea({style_class: 'openskydive-marker', reactive: false, visible: false});
        this._marker.connect('repaint', area => drawTarget(area, CANOPY));
        Main.layoutManager.addTopChrome(this._marker, {affectsInputRegion: false});
        this._chip = new St.Label({style_class: 'openskydive-chip', reactive: false, visible: false});
        Main.layoutManager.addTopChrome(this._chip, {affectsInputRegion: false});

        // The status pill exists twice: in the top panel, and floating for when the panel is
        // hidden (a fullscreen app) or belongs to another monitor.
        this._floatPill = this._makePill();
        this._float = new St.Button({
            style_class: 'openskydive-float',
            child: this._floatPill.box,
            reactive: true,
            visible: false,
        });
        this._float.connect('clicked', () => this._stop());
        this._float.connect('notify::width', () => this._placeFloat());
        Main.layoutManager.addTopChrome(this._float, {affectsInputRegion: true});
        this._fsSignalId = global.display.connect('in-fullscreen-changed', () => this._syncStatusVisibility());

        this._indicator = new PanelMenu.Button(0.5, 'OpenSkydive', true);
        this._panelPill = this._makePill();
        this._indicator.add_child(this._panelPill.box);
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

        const voiceAction = Main.wm.addKeybinding(
            'voice-toggle',
            this._settings,
            Meta.KeyBindingFlags.IGNORE_AUTOREPEAT,
            Shell.ActionMode.NORMAL | Shell.ActionMode.OVERVIEW,
            () => this._onVoiceShortcut());
        if (voiceAction === Meta.KeyBindingAction.NONE)
            console.error('openskydive: could not register the voice shortcut; something else may own it');

        // Last, so the harness only finds the layer once it is ready.
        this._dbus = Gio.DBusExportedObject.wrapJSObject(IFACE, this);
        this._dbus.export(Gio.DBus.session, OBJECT_PATH);
    }

    disable() {
        // Also runs when the screen locks. A task must not go on unseen, so it ends here.
        this._startSeq++;
        this._cancelVoice();
        this.ClearAnnotations();
        this._dbus?.emit_signal('StopRequested', null);
        this._proc?.force_exit();
        this._proc = null;
        this._daemon?.force_exit();
        this._daemon = null;
        this._daemonKey = null;

        this._dbus?.unexport();
        this._dbus = null;
        Main.wm.removeKeybinding('toggle');
        Main.wm.removeKeybinding('voice-toggle');

        this._disarm();
        for (const id of this._timers)
            GLib.source_remove(id);
        this._timers.clear();
        this._aimTimer = 0;
        this._closePrompt();

        if (this._fsSignalId) {
            global.display.disconnect(this._fsSignalId);
            this._fsSignalId = 0;
        }
        for (const name of ['_float', '_bar', '_scrim', '_marker', '_chip']) {
            Main.layoutManager.removeChrome(this[name]);
            this[name].destroy();
            this[name] = null;
        }
        this._floatPill = null;
        this._indicator.destroy();
        this._indicator = null;
        this._panelPill = null;

        this._voiceMeter = null;
        this._idleMonitor = null;
        this._settings = null;
        this._history = [];
        this._statusText = '';
        this._lastStatus = '';
        this._state = State.IDLE;
    }

    // ---- D-Bus methods, called by the harness -----------------------------

    /** A run starts. */
    Begin(task) {
        this._closePrompt();
        if (!this._voiceProc)
            this._hideBar();
        this.ClearAnnotations();
        this._hideMarker();
        this._state = State.RUNNING;
        this._acting = false;
        this._lastStatus = '';
        this._setStatus(task, Tone.RUN);
        if (!this._voiceProc)
            this._armSoon(GRACE_AFTER_ACTION_MS);
    }

    /** One line about what the harness is doing, in the user's words. */
    Status(text) {
        if (this._state !== State.RUNNING)
            return;
        this._lastStatus = text;
        this._setStatus(text, Tone.RUN);
    }

    /** Show where the next click will land. x and y are fractions of the target monitor. */
    Aim(x, y) {
        if (this._state !== State.RUNNING)
            return;
        const monitor = this._targetMonitor();
        if (!monitor)
            return;
        const px = monitor.x + x * monitor.width;
        const py = monitor.y + y * monitor.height;
        const size = this._marker.width || 56;
        this._marker.set_position(Math.round(px - size / 2), Math.round(py - size / 2));
        this._marker.show();

        // Next to it, what the click is for: the status the harness sent just before.
        if (this._lastStatus) {
            this._chip.set_text(this._lastStatus);
            const [, cw] = this._chip.get_preferred_width(-1);
            const [, ch] = this._chip.get_preferred_height(-1);
            // Above and to the right, where it hides least of the row being clicked; mirrored at the edges.
            const right = px + size / 4;
            const cx = right + cw <= monitor.x + monitor.width - 8 ? right : px - size / 4 - cw;
            const above = py - size / 2 - ch + 2;
            const cy = above >= monitor.y + 4 ? above : py + size / 2 - 2;
            this._chip.set_position(Math.round(cx), Math.round(cy));
            this._chip.show();
        } else {
            this._chip.hide();
        }

        // If no action follows, do not leave it on the screen.
        this._cancelTimer(this._aimTimer);
        this._aimTimer = this._later(1500, () => {
            this._aimTimer = 0;
            this._hideMarker();
        });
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
        this._hideMarker();
        return 'go';
    }

    /** The harness finished its action (or dropped it after a pause). */
    Acted() {
        this._acting = false;
        if (this._state === State.RUNNING && !this._voiceProc)
            this._armSoon(GRACE_AFTER_ACTION_MS);
    }

    /** The run is over. */
    End(ok, text) {
        this._finish(ok, text);
    }

    /** "Look here": a ring and a callout at (x, y), fractions of the target monitor. Nothing is clicked. */
    Annotate(x, y, label, durationMs) {
        const monitor = this._targetMonitor();
        if (!monitor)
            return;
        const cx = Math.round(monitor.x + x * monitor.width);
        const cy = Math.round(monitor.y + y * monitor.height);
        const pin = new St.DrawingArea({style_class: 'openskydive-pin', reactive: false});
        pin.connect('repaint', area => drawPin(area, CANOPY));
        Main.layoutManager.addTopChrome(pin, {affectsInputRegion: false});
        const size = pin.width || 64;
        pin.set_position(Math.round(cx - size / 2), Math.round(cy - size / 2));

        const items = [pin];
        const text = (label ?? '').trim();
        if (text) {
            const callout = new St.Label({style_class: 'openskydive-callout', text, reactive: false});
            Main.layoutManager.addTopChrome(callout, {affectsInputRegion: false});
            const [, cw] = callout.get_preferred_width(-1);
            const [, ch] = callout.get_preferred_height(-1);
            const labelX = Math.max(
                monitor.x + 8,
                Math.min(monitor.x + monitor.width - cw - 8, Math.round(cx - cw / 2)));
            const topInset = monitor === Main.layoutManager.primaryMonitor && !monitor.inFullscreen
                ? Main.panel.height
                : 0;
            const aboveY = cy - size / 2 - ch - 6;
            const labelY = aboveY >= monitor.y + topInset + 4 ? aboveY : cy + size / 2 + 6;
            callout.set_position(labelX, Math.round(labelY));
            items.push(callout);
        }

        const entry = {items, removed: false};
        this._annotations.push(entry);
        const ms = Math.max(1000, Math.min(30000, durationMs || 6000));
        this._later(ms, () => this._removeAnnotation(entry));
    }

    ClearAnnotations() {
        while (this._annotations?.length)
            this._removeAnnotation(this._annotations[0]);
    }

    _removeAnnotation(entry) {
        if (entry.removed)
            return;
        entry.removed = true;
        const idx = this._annotations?.indexOf(entry) ?? -1;
        if (idx >= 0)
            this._annotations.splice(idx, 1);
        for (const w of entry.items) {
            Main.layoutManager.removeChrome(w);
            w.destroy();
        }
        entry.items = [];
    }

    // ---- the shortcuts, the task palette and voice ---------------------------

    _onShortcut() {
        if (this._state === State.IDLE)
            this._openPrompt();
        else if (this._state === State.PROMPT)
            this._closePrompt();
        else
            this._stop();
    }

    _onVoiceShortcut() {
        if (this._voiceProc) {
            if (this._voiceStdin)
                this._finishVoice();
            else
                this._cancelVoice();
            return;
        }
        if (this._state === State.PROMPT)
            this._closePrompt();
        this._startVoice();
    }

    _startVoice() {
        const path = this._settings.get_string('harness-path').trim();
        if (!path) {
            this._showMessage(Tone.STOP, 'The harness path is not set. Run extension/install.sh again.', 8000);
            return;
        }
        const sttEndpoint = this._settings.get_string('stt-endpoint').trim() || 'http://127.0.0.1:8024/v1';
        const earlyStart = this._settings.get_boolean('early-start');
        if (this._state === State.RUNNING)
            this._disarm();

        const argv = [path, 'voice', '--stt-endpoint', sttEndpoint, '--vad', '--stream-events'];
        if (earlyStart)
            argv.push('--early-start');

        let proc;
        try {
            proc = Gio.Subprocess.new(
                argv,
                Gio.SubprocessFlags.STDIN_PIPE | Gio.SubprocessFlags.STDOUT_PIPE | Gio.SubprocessFlags.STDERR_PIPE);
        } catch (e) {
            this._showMessage(Tone.STOP, `Could not start voice input: ${e.message}`, 8000);
            if (this._state === State.RUNNING)
                this._armSoon(GRACE_AFTER_ACTION_MS);
            return;
        }
        this._voiceProc = proc;
        this._voiceStdin = proc.get_stdin_pipe();

        this._setBar(BarMode.STRIP);
        const row = new St.BoxLayout({style_class: 'openskydive-strip-row'});
        this._levels.fill(0);
        this._voiceMeter = new St.DrawingArea({
            style_class: 'openskydive-meter',
            y_align: Clutter.ActorAlign.CENTER,
        });
        this._voiceMeter.connect('repaint', area => drawMeter(area, this._levels, CANOPY));
        this._voiceLabel = new St.Label({
            style_class: 'openskydive-text',
            text: 'Listening. Stop talking to send.',
            y_align: Clutter.ActorAlign.CENTER,
        });
        row.add_child(this._voiceMeter);
        row.add_child(this._voiceLabel);
        row.add_child(this._button('Send', 'openskydive-button openskydive-primary', () => this._finishVoice()));
        row.add_child(this._button('Cancel', 'openskydive-button', () => this._cancelVoice()));
        this._bar.add_child(row);
        this._bar.show();

        const stdoutStream = new Gio.DataInputStream({base_stream: proc.get_stdout_pipe()});
        const stderrStream = new Gio.DataInputStream({base_stream: proc.get_stderr_pipe()});
        const errLines = [];
        let earlyStarted = false;
        let partialText = '';
        let finalText = '';

        const readNextErr = () => {
            stderrStream.read_line_async(GLib.PRIORITY_DEFAULT, null, (s, res) => {
                try {
                    const [line] = s.read_line_finish_utf8(res);
                    if (line !== null) {
                        errLines.push(line);
                        readNextErr();
                    }
                } catch (_e) {
                }
            });
        };
        readNextErr();

        const finishVoiceProc = () => {
            proc.wait_async(null, p => {
                let ok = false;
                try {
                    ok = p.wait_finish(null) && p.get_successful();
                } catch (_e) {
                }
                if (this._voiceProc !== proc)
                    return;
                this._voiceProc = null;
                this._voiceStdin = null;
                this._voiceLabel = null;
                this._voiceMeter = null;

                if (finalText) {
                    if (earlyStarted) {
                        this._hideBar();
                        if (finalText !== partialText)
                            this._steerHarness(finalText);
                        if (this._state === State.RUNNING)
                            this._armSoon(GRACE_AFTER_ACTION_MS);
                    } else if (this._state === State.IDLE) {
                        this._startHarness(finalText);
                    } else if (this._state === State.RUNNING) {
                        this._hideBar();
                        this._steerHarness(finalText);
                        this._armSoon(GRACE_AFTER_ACTION_MS);
                    } else if (this._state === State.PAUSED) {
                        this._steerHarness(finalText);
                        this._resume();
                    }
                    return;
                }
                if (earlyStarted)
                    this._hideBar();
                if (this._state === State.RUNNING) {
                    this._hideBar();
                    this._armSoon(GRACE_AFTER_ACTION_MS);
                } else if (this._state === State.IDLE) {
                    if (!ok && errLines.length)
                        this._showMessage(Tone.STOP, errLines.at(-1).replace(/^Error:\s*/, ''), 6000);
                    else
                        this._hideBar();
                }
            });
        };

        const readNextOut = () => {
            stdoutStream.read_line_async(GLib.PRIORITY_DEFAULT, null, (s, res) => {
                let line = null;
                try {
                    [line] = s.read_line_finish_utf8(res);
                } catch (_e) {
                    line = null;
                }
                if (line === null) {
                    finishVoiceProc();
                    return;
                }
                if (this._voiceProc === proc) {
                    if (line.startsWith('LEVEL\t')) {
                        this._onVoiceLevel(Number.parseFloat(line.slice(6)));
                    } else if (line.startsWith('PARTIAL\t')) {
                        const text = line.slice(8).trim();
                        if (text) {
                            partialText = text;
                            this._voiceLabel?.set_text(text);
                            if (!earlyStarted) {
                                earlyStarted = true;
                                if (this._state === State.IDLE)
                                    this._startHarness(text);
                                else if (this._state === State.RUNNING)
                                    this._steerHarness(text);
                                else if (this._state === State.PAUSED) {
                                    this._steerHarness(text);
                                    this._resume();
                                }
                            } else if (this._state === State.RUNNING || this._state === State.IDLE) {
                                this._steerHarness(text);
                            }
                        }
                    } else if (line.startsWith('FINAL\t')) {
                        finalText = line.slice(6).trim();
                    } else if (line.trim()) {
                        finalText = line.trim();
                    }
                }
                readNextOut();
            });
        };
        readNextOut();
    }

    /** A new microphone level from the harness, 0 to 1. */
    _onVoiceLevel(rms) {
        // While a task runs the meter stays still: a moving bar is a new frame for the harness.
        if (!this._voiceMeter || this._state !== State.IDLE || !Number.isFinite(rms))
            return;
        // Speech sits around 0.03 to 0.2; stretch that over the meter's height.
        const level = Math.min(1, Math.max(0, (rms - 0.006) / 0.14) ** 0.6);
        this._levels.shift();
        this._levels.push(level);
        this._voiceMeter.queue_repaint();
    }

    _finishVoice() {
        try {
            this._voiceStdin?.close(null);
        } catch (_e) {
        }
        this._voiceStdin = null;
        this._voiceLabel?.set_text('Writing it down…');
    }

    _cancelVoice() {
        const proc = this._voiceProc;
        this._voiceProc = null;
        this._voiceLabel = null;
        this._voiceMeter = null;
        try {
            this._voiceStdin?.close(null);
        } catch (_e) {
        }
        this._voiceStdin = null;
        proc?.force_exit();
        if (this._state === State.IDLE)
            this._hideBar();
        else if (this._state === State.RUNNING) {
            this._hideBar();
            this._armSoon(GRACE_AFTER_ACTION_MS);
        }
    }

    _steerHarness(text) {
        const path = this._settings.get_string('harness-path').trim();
        if (!path)
            return;
        this._setStatus(`Changing course: ${text}`, Tone.RUN);
        try {
            const p = Gio.Subprocess.new(
                [path, '--live', 'steer', '--start-if-idle', text],
                Gio.SubprocessFlags.STDOUT_SILENCE | Gio.SubprocessFlags.STDERR_PIPE);
            p.communicate_utf8_async(null, null, () => {});
        } catch (e) {
            console.error(`openskydive steer failed: ${e.message}`);
        }
    }

    _openPrompt() {
        this._state = State.PROMPT;
        this._setBar(BarMode.PALETTE);

        const row = new St.BoxLayout({style_class: 'openskydive-palette-row'});
        const glyph = new St.DrawingArea({
            style_class: 'openskydive-palette-glyph',
            y_align: Clutter.ActorAlign.CENTER,
        });
        glyph.connect('repaint', area => drawGlyph(area, CANOPY));
        const entry = new St.Entry({
            style_class: 'openskydive-entry',
            hint_text: 'What should I do?',
            can_focus: true,
            x_expand: true,
        });
        row.add_child(glyph);
        row.add_child(entry);

        const hints = new St.BoxLayout({style_class: 'openskydive-hints'});
        this._hint(hints, 'Enter', 'start');
        this._hint(hints, 'Esc', 'close');
        const voiceKey = this._settings.get_strv('voice-toggle')[0];
        if (voiceKey)
            this._hint(hints, prettyAccel(voiceKey), 'talk instead');
        if (this._history.length)
            this._hint(hints, '↑', 'earlier tasks');

        // Up and Down walk through the tasks typed before; one step past the newest is the draft.
        let cursor = this._history.length;
        let draft = '';
        entry.clutter_text.connect('activate', () => {
            const task = entry.get_text().trim();
            this._closePrompt();
            if (!task)
                return;
            if (this._history.at(-1) !== task)
                this._history.push(task);
            if (this._history.length > 20)
                this._history.shift();
            this._startHarness(task);
        });
        entry.clutter_text.connect('key-press-event', (_actor, event) => {
            const sym = event.get_key_symbol();
            if (sym === Clutter.KEY_Escape) {
                this._closePrompt();
                return Clutter.EVENT_STOP;
            }
            if (sym !== Clutter.KEY_Up && sym !== Clutter.KEY_Down)
                return Clutter.EVENT_PROPAGATE;
            const next = cursor + (sym === Clutter.KEY_Up ? -1 : 1);
            if (next >= 0 && next <= this._history.length) {
                if (cursor === this._history.length)
                    draft = entry.get_text();
                cursor = next;
                entry.set_text(cursor === this._history.length ? draft : this._history[cursor]);
            }
            return Clutter.EVENT_STOP;
        });

        this._bar.add_child(row);
        this._bar.add_child(hints);

        const monitor = this._targetMonitor();
        if (monitor) {
            this._scrim.set_position(monitor.x, monitor.y);
            this._scrim.set_size(monitor.width, monitor.height);
            this._scrim.show();
        }
        this._bar.show();
        this._fadeIn(this._bar);
        // Modal, so the typing goes to the palette and not to the app below.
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

    /** While the palette is open it has every click on the screen. One beside it closes it. */
    _onBarPress(event) {
        if (this._state !== State.PROMPT)
            return Clutter.EVENT_PROPAGATE;
        const [x, y] = event.get_coords();
        const [bx, by] = this._bar.get_transformed_position();
        const [bw, bh] = this._bar.get_transformed_size();
        if (x >= bx && x <= bx + bw && y >= by && y <= by + bh)
            return Clutter.EVENT_PROPAGATE;
        this._closePrompt();
        return Clutter.EVENT_STOP;
    }

    _buildCommonArgs(endpoint, grounder, monitor) {
        const args = ['--endpoint', endpoint];
        if (grounder)
            args.push('--grounder-endpoint', grounder);
        if (monitor)
            args.push('--monitor', monitor);
        args.push('--yes');
        return args;
    }

    _daemonSocketPath() {
        return GLib.build_filenamev([GLib.get_user_runtime_dir(), 'openskydive-live.sock']);
    }

    _isDaemonListening(sockPath) {
        if (!GLib.file_test(sockPath, GLib.FileTest.EXISTS))
            return false;
        let sock = null;
        try {
            sock = Gio.Socket.new(Gio.SocketFamily.UNIX, Gio.SocketType.STREAM, Gio.SocketProtocol.DEFAULT);
            sock.set_timeout(1);
            sock.connect(Gio.UnixSocketAddress.new(sockPath), null);
            return true;
        } catch (_e) {
            return false;
        } finally {
            try {
                sock?.close();
            } catch (_e) {
            }
        }
    }

    _spawnProc(argv) {
        let proc;
        try {
            proc = Gio.Subprocess.new(argv, Gio.SubprocessFlags.STDOUT_SILENCE | Gio.SubprocessFlags.STDERR_PIPE);
        } catch (e) {
            this._finish(false, `Could not start the harness: ${e.message}`);
            return;
        }
        this._proc = proc;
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
                this._finish(false, reason?.replace(/^Error:\s*/, '') || 'The harness stopped unexpectedly.');
            }
        });
    }

    _waitForDaemonAndSend(daemon, sockPath, path, task, commonArgs, seq, deadlineUs) {
        if (seq !== this._startSeq || this._state !== State.RUNNING)
            return;
        if (this._isDaemonListening(sockPath)) {
            this._spawnProc([path, '--live', 'send', task]);
            return;
        }
        if (this._daemon !== daemon || GLib.get_monotonic_time() >= deadlineUs) {
            this._spawnProc([path, '--live', 'run', task, ...commonArgs]);
            return;
        }
        this._later(50, () => {
            this._waitForDaemonAndSend(daemon, sockPath, path, task, commonArgs, seq, deadlineUs);
        });
    }

    _startHarness(task) {
        const path = this._settings.get_string('harness-path').trim();
        if (!path) {
            this._showMessage(Tone.STOP, 'The harness path is not set. Run extension/install.sh again.', 8000);
            return;
        }
        const endpoint = this._settings.get_string('endpoint').trim();
        const grounder = this._settings.get_string('grounder-endpoint').trim();
        const monitor = this._settings.get_string('monitor').trim();
        const useDaemon = this._settings.get_boolean('use-daemon');
        const commonArgs = this._buildCommonArgs(endpoint, grounder, monitor);

        // Show something at once; the harness calls Begin when it is connected.
        this._state = State.RUNNING;
        this._acting = false;
        this._setStatus(task, Tone.RUN);

        if (!useDaemon) {
            this._spawnProc([path, '--live', 'run', task, ...commonArgs]);
            return;
        }

        const key = `${path}\0${endpoint}\0${grounder}\0${monitor}`;
        if (this._daemon && this._daemonKey !== key) {
            this._daemon.force_exit();
            this._daemon = null;
            this._daemonKey = null;
        }

        const sockPath = this._daemonSocketPath();
        if (this._isDaemonListening(sockPath)) {
            this._spawnProc([path, '--live', 'send', task]);
            return;
        }

        let daemon;
        try {
            daemon = Gio.Subprocess.new(
                [path, '--live', 'daemon', ...commonArgs],
                Gio.SubprocessFlags.STDOUT_SILENCE);
        } catch (e) {
            this._finish(false, `Could not start the daemon: ${e.message}`);
            return;
        }
        this._daemon = daemon;
        this._daemonKey = key;
        daemon.wait_async(null, p => {
            try {
                p.wait_finish(null);
            } catch (_e) {
            }
            if (this._daemon === daemon) {
                this._daemon = null;
                this._daemonKey = null;
            }
        });

        const seq = ++this._startSeq;
        const deadlineUs = GLib.get_monotonic_time() + 6_000_000;
        this._later(50, () => {
            this._waitForDaemonAndSend(daemon, sockPath, path, task, commonArgs, seq, deadlineUs);
        });
    }

    // ---- pause, resume, stop ----------------------------------------------------

    _onUserInput() {
        if (this._state !== State.RUNNING || this._acting)
            return;
        this._state = State.PAUSED;
        this._hideMarker();
        this._setStatus('Paused', Tone.WAIT);

        const row = this._strip(Tone.WAIT);
        row.add_child(new St.Label({
            style_class: 'openskydive-text',
            text: 'Paused. You have the mouse and keyboard.',
            y_align: Clutter.ActorAlign.CENTER,
        }));
        row.add_child(this._button('Resume', 'openskydive-button openskydive-primary', () => this._resume()));
        row.add_child(this._button('Stop', 'openskydive-button openskydive-stop', () => this._stop()));
        this._bar.show();
    }

    _resume() {
        if (this._state !== State.PAUSED)
            return;
        this._state = State.RUNNING;
        this._hideBar();
        this._setStatus('Resuming', Tone.RUN);
        // Your hand is still on the mouse; give it time to leave.
        this._armSoon(GRACE_AFTER_RESUME_MS);
    }

    _stop() {
        this._cancelVoice();
        if (this._state !== State.RUNNING && this._state !== State.PAUSED)
            return;
        this._startSeq++;
        this._state = State.STOPPING;
        this._dbus?.emit_signal('StopRequested', null);
        this._disarm();
        this._hideMarker();
        this._hideBar();
        this._setStatus('Stopping', Tone.STOP);
        // The harness sees "stop" at its next MayAct (or StopRequested mid-stream). If it is still
        // stuck waiting for the model, terminate the foreground command after a short grace period.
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
        this._statusText = '';
        this._lastStatus = '';
        this._disarm();
        this._hideMarker();
        this._indicator.hide();
        this._float?.hide();
        // "Finished" and not a tick: the text is the model's own report, which nobody has checked.
        if (stopped)
            this._showMessage(Tone.WAIT, 'Stopped.', 3000);
        else if (ok)
            this._showMessage(Tone.RUN, text, 10000, 'Finished');
        else
            this._showMessage(Tone.STOP, text, 12000);
    }

    // ---- small helpers -------------------------------------------------------------

    _targetMonitor() {
        const conn = this._settings?.get_string('monitor').trim() ?? '';
        if (conn) {
            const idx = global.backend.get_monitor_manager().get_monitor_for_connector(conn);
            if (idx >= 0 && idx < Main.layoutManager.monitors.length)
                return Main.layoutManager.monitors[idx];
        }
        return Main.layoutManager.primaryMonitor;
    }

    /** A target mark, one line of status, and what a click on it does. */
    _makePill() {
        const box = new St.BoxLayout({style_class: 'openskydive-pill', y_align: Clutter.ActorAlign.CENTER});
        const glyph = new St.DrawingArea({style_class: 'openskydive-glyph', y_align: Clutter.ActorAlign.CENTER});
        glyph.connect('repaint', area => drawGlyph(area, TONE_RGB[this._tone]));
        const label = new St.Label({style_class: 'openskydive-pill-text', y_align: Clutter.ActorAlign.CENTER});
        label.clutter_text.ellipsize = Pango.EllipsizeMode.END;
        const stop = new St.Label({
            style_class: 'openskydive-pill-stop',
            text: 'Stop',
            y_align: Clutter.ActorAlign.CENTER,
        });
        box.add_child(glyph);
        box.add_child(label);
        box.add_child(stop);
        return {box, glyph, label};
    }

    _placeFloat() {
        const monitor = this._targetMonitor();
        if (!monitor || !this._float)
            return;
        this._float.set_position(
            Math.round(monitor.x + monitor.width - this._float.width - 12),
            monitor.y + 4);
    }

    _syncStatusVisibility() {
        if (this._state === State.IDLE || this._state === State.PROMPT || !this._statusText) {
            this._indicator?.hide();
            this._float?.hide();
            return;
        }
        const monitor = this._targetMonitor();
        const useFloating = Boolean(
            monitor && (monitor.inFullscreen || monitor !== Main.layoutManager.primaryMonitor));
        if (useFloating) {
            this._indicator?.hide();
            this._float?.show();
            this._placeFloat();
        } else {
            this._float?.hide();
            this._indicator?.show();
        }
    }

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
        return id;
    }

    _cancelTimer(id) {
        if (id && this._timers.delete(id))
            GLib.source_remove(id);
    }

    _hideMarker() {
        this._cancelTimer(this._aimTimer);
        this._aimTimer = 0;
        this._marker?.hide();
        this._chip?.hide();
    }

    /** The status pill: what is happening, and in which colour. */
    _setStatus(text, tone) {
        this._tone = tone;
        this._statusText = text.replace(/\s+/g, ' ').trim() || 'Working';
        for (const pill of [this._panelPill, this._floatPill]) {
            pill.label.set_text(this._statusText);
            pill.glyph.queue_repaint();
        }
        this._syncStatusVisibility();
    }

    /** Empty the bar and make it the palette or a strip. */
    _setBar(mode) {
        this._bar.remove_all_transitions();
        this._bar.opacity = 255;
        this._bar.destroy_all_children();
        this._barMode = mode;
        this._bar.style_class = `openskydive-card openskydive-${mode}`;
        this._placeBar();
    }

    /** A one-line strip under the panel that opens with a dot in the colour of what it says. */
    _strip(tone) {
        this._setBar(BarMode.STRIP);
        const row = new St.BoxLayout({style_class: 'openskydive-strip-row'});
        row.add_child(new St.Widget({
            style_class: `openskydive-dot openskydive-dot-${tone}`,
            y_align: Clutter.ActorAlign.CENTER,
        }));
        this._bar.add_child(row);
        return row;
    }

    /** One line for a few seconds: how a run ended, or why something could not start. */
    _showMessage(tone, text, ms, lead = '') {
        const row = this._strip(tone);
        if (lead) {
            row.add_child(new St.Label({
                style_class: 'openskydive-quiet',
                text: lead,
                y_align: Clutter.ActorAlign.CENTER,
            }));
        }
        const label = new St.Label({
            style_class: 'openskydive-text openskydive-message',
            text: text.replace(/\s+/g, ' ').trim(),
            y_align: Clutter.ActorAlign.CENTER,
        });
        // One line: models write long reports, and the first sentence says enough.
        label.clutter_text.ellipsize = Pango.EllipsizeMode.END;
        row.add_child(label);
        this._bar.show();
        this._fadeIn(this._bar);
        this._later(ms, () => {
            // Only if nothing else has taken the bar over since.
            if (this._bar && this._bar.get_first_child() === row && this._state === State.IDLE)
                this._hideBar();
        });
    }

    /** Things appear softly, and only when no task is running. They always go at once. */
    _fadeIn(actor) {
        actor.opacity = 0;
        actor.ease({opacity: 255, duration: 140, mode: Clutter.AnimationMode.EASE_OUT_QUAD});
    }

    _hideBar() {
        this._scrim?.hide();
        this._bar.remove_all_transitions();
        this._bar.hide();
        this._bar.destroy_all_children();
    }

    _placeBar() {
        const monitor = this._targetMonitor();
        if (!monitor || !this._bar)
            return;
        const topInset = monitor === Main.layoutManager.primaryMonitor && !monitor.inFullscreen
            ? Main.panel.height
            : 0;
        const y = this._barMode === BarMode.PALETTE
            ? monitor.y + Math.round(monitor.height * 0.22)
            : monitor.y + topInset + 12;
        this._bar.set_position(Math.round(monitor.x + (monitor.width - this._bar.width) / 2), y);
    }

    _hint(box, key, what) {
        box.add_child(new St.Label({style_class: 'openskydive-key', text: key, y_align: Clutter.ActorAlign.CENTER}));
        box.add_child(new St.Label({style_class: 'openskydive-hint', text: what, y_align: Clutter.ActorAlign.CENTER}));
    }

    _button(label, styleClass, onClick) {
        const button = new St.Button({style_class: styleClass, label, can_focus: true});
        button.connect('clicked', onClick);
        return button;
    }
}
