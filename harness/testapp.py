#!/usr/bin/env python3
"""A small full-screen GTK app that writes down everything done to it.

The harness tests use it as a target: it logs each click, key press and scroll
as one JSON line, and it logs where its widgets are on the screen, so a test
can aim at them and then check what arrived. Needs PyGObject and GTK 4.

Usage: testapp.py <events-file>
"""

import json
import sys

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import GLib, Gtk  # noqa: E402

EVENTS = sys.argv[1]


def log(event, **data):
    with open(EVENTS, "a") as f:
        f.write(json.dumps({"event": event, **data}) + "\n")


class TestApp(Gtk.Application):
    def __init__(self):
        super().__init__(application_id="dev.openskydive.TestApp")
        self.widgets = {}

    def do_activate(self):
        win = Gtk.ApplicationWindow(application=self, title="Contact form")
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=18)
        for side in ("top", "bottom", "start", "end"):
            getattr(box, f"set_margin_{side}")(40)
        win.set_child(box)

        title = Gtk.Label(label="Contact form", xalign=0)
        title.add_css_class("title-1")
        box.append(title)

        # A text field: logs every change and Enter.
        box.append(Gtk.Label(label="Name", xalign=0))
        entry = Gtk.Entry(placeholder_text="Type a name")
        entry.connect("changed", lambda e: log("text", text=e.get_text()))
        entry.connect("activate", lambda e: log("enter", text=e.get_text()))
        box.append(entry)
        self.widgets["name_field"] = entry

        # Buttons: log their label.
        row = Gtk.Box(spacing=12)
        for label in ("Save", "Cancel", "Delete"):
            button = Gtk.Button(label=label)
            button.connect("clicked", lambda _b, name=label: log("button", label=name))
            row.append(button)
            self.widgets[f"button_{label.lower()}"] = button
        box.append(row)

        # A plain area: logs which mouse button and how many presses.
        pad = Gtk.Label(label="Click pad")
        pad.set_size_request(-1, 90)
        pad.add_css_class("card")
        clicks = Gtk.GestureClick(button=0)
        clicks.connect("pressed", lambda g, n, _x, _y: log("pad", button=g.get_current_button(), presses=n))
        pad.add_controller(clicks)
        box.append(pad)
        self.widgets["click_pad"] = pad

        # A long list: logs how far it has been scrolled.
        rows = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        for i in range(1, 61):
            rows.append(Gtk.Label(label=f"Row {i}", xalign=0))
        scroller = Gtk.ScrolledWindow(vexpand=True, child=rows)
        scroller.get_vadjustment().connect("value-changed", lambda a: log("scroll", offset=round(a.get_value())))
        box.append(scroller)
        self.widgets["list"] = scroller

        # Ctrl+S anywhere in the window.
        shortcuts = Gtk.ShortcutController(scope=Gtk.ShortcutScope.GLOBAL)
        shortcuts.add_shortcut(
            Gtk.Shortcut(
                trigger=Gtk.ShortcutTrigger.parse_string("<Control>s"),
                action=Gtk.CallbackAction.new(lambda *_: log("shortcut", name="ctrl+s") or True),
            )
        )
        win.add_controller(shortcuts)

        win.fullscreen()
        win.present()
        # Full screen puts the window at the screen's origin, so positions
        # inside the window are positions on the screen. Report them once drawn.
        GLib.timeout_add(700, self.report_layout, win)

    def report_layout(self, win):
        layout = {}
        for name, widget in self.widgets.items():
            ok, rect = widget.compute_bounds(win)
            if ok:
                layout[name] = [
                    round(rect.get_x()),
                    round(rect.get_y()),
                    round(rect.get_width()),
                    round(rect.get_height()),
                ]
        log("layout", window=[win.get_width(), win.get_height()], widgets=layout)
        return False


TestApp().run(None)
