#!/usr/bin/env python3
"""16x16 Blue-Square Reaction Benchmark (GTK4), styled after OpenAI's Skydive demo.

Starts its countdown on the first hit inside the bright blue square, moves the
square immediately on every hit, tracks reaction times and misses, and writes a
JSON summary when the timer finishes.

Usage:
  bench/reaction_grid.py --title "OpenSkydive (Holo-3.1-0.8B)" --duration 15 --out result.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import GLib, Gtk  # noqa: E402


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, round(q / 100 * (len(ordered) - 1)))], 1)


class ReactionGridApp(Gtk.Application):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(application_id=f"dev.openskydive.ReactionGrid_{int(time.time() * 1000) % 100000}")
        self.args = args
        self.rng = random.Random(args.seed)
        self.grid = args.grid
        self.target = (self.rng.randrange(self.grid), self.rng.randrange(self.grid))
        self.hits = 0
        self.misses = 0
        self.reactions_ms: list[float] = []
        self.app_started = time.monotonic()
        self.start_time: float | None = None
        self.spawn_time: float | None = None
        self.finished = False
        self.area: Gtk.DrawingArea | None = None

    def grid_rect(self, width: int, height: int) -> tuple[float, float, float, float]:
        cell = max(8, min(int((height * 0.70) // self.grid), int((width * 0.70) // self.grid)))
        size = float(cell * self.grid)
        gx = (width - size) / 2.0
        gy = (height - size) / 2.0 - 10.0
        return gx, gy, size, float(cell)

    def do_activate(self) -> None:
        win = Gtk.ApplicationWindow(application=self, title=self.args.title)
        area = Gtk.DrawingArea(hexpand=True, vexpand=True)
        area.set_draw_func(self.on_draw)

        clicks = Gtk.GestureClick(button=1)
        clicks.connect("pressed", self.on_press)
        area.add_controller(clicks)

        win.set_child(area)
        win.fullscreen()
        win.present()
        self.area = area
        GLib.timeout_add(33, self.on_tick)

    def on_press(self, _gesture: Gtk.GestureClick, _n_press: int, x: float, y: float) -> None:
        if self.finished or self.area is None:
            return
        now = time.monotonic()
        if self.start_time is not None and now - self.start_time >= self.args.duration:
            self.finish()
            return

        gx, gy, size, cell = self.grid_rect(self.area.get_width(), self.area.get_height())
        tc, tr = self.target
        tx0 = gx + tc * cell
        ty0 = gy + tr * cell

        if tx0 <= x <= tx0 + cell and ty0 <= y <= ty0 + cell:
            if self.start_time is None:
                self.start_time = now
            elif self.spawn_time is not None:
                self.reactions_ms.append((now - self.spawn_time) * 1000.0)
            self.hits += 1
            candidates = [
                (c, r)
                for c in range(self.grid)
                for r in range(self.grid)
                if abs(c - tc) + abs(r - tr) >= 2
            ]
            self.target = self.rng.choice(candidates)
            self.spawn_time = now
        else:
            self.misses += 1
        self.area.queue_draw()

    def on_tick(self) -> bool:
        if self.finished:
            return False
        now = time.monotonic()
        if self.start_time is None:
            if now - self.app_started >= self.args.max_idle:
                self.finish()
                return False
            return True
        if now - self.start_time >= self.args.duration:
            self.finish()
            return False
        if self.area is not None:
            self.area.queue_draw()
        return True

    def finish(self) -> None:
        if self.finished:
            return
        self.finished = True
        elapsed = self.args.duration if self.start_time is not None else 0.0
        total_clicks = self.hits + self.misses
        summary = {
            "title": self.args.title,
            "duration_s": round(elapsed, 2),
            "grid": self.grid,
            "hits": self.hits,
            "misses": self.misses,
            "accuracy": round(self.hits / total_clicks, 3) if total_clicks else None,
            "clicks_per_min": round(self.hits / elapsed * 60.0, 1) if elapsed > 0 else 0.0,
            "avg_reaction_ms": round(statistics.mean(self.reactions_ms), 1) if self.reactions_ms else None,
            "p50_reaction_ms": pct(self.reactions_ms, 50),
            "p90_reaction_ms": pct(self.reactions_ms, 90),
            "reactions_ms": [round(r, 1) for r in self.reactions_ms],
        }
        if self.args.out:
            out_path = Path(self.args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary), flush=True)
        if self.area is not None:
            self.area.queue_draw()
        GLib.timeout_add(max(100, int(self.args.hold * 1000)), self._quit)

    def _quit(self) -> bool:
        self.quit()
        return False

    def on_draw(self, _area: Gtk.DrawingArea, cr, width: int, height: int) -> None:
        # Pure black backdrop matching the Skydive demo.
        cr.set_source_rgb(0.0, 0.0, 0.0)
        cr.paint()

        gx, gy, size, cell = self.grid_rect(width, height)

        # Title above grid.
        cr.set_source_rgb(0.95, 0.96, 0.98)
        cr.select_font_face("Sans", 0, 1)  # bold
        cr.set_font_size(24.0)
        ext = cr.text_extents(self.args.title)
        cr.move_to((width - ext.width) / 2.0, gy - 22.0)
        cr.show_text(self.args.title)

        # Grid background.
        cr.set_source_rgb(0.067, 0.094, 0.153)  # #111827
        cr.rectangle(gx, gy, size, size)
        cr.fill()

        # Grid lines.
        cr.set_source_rgb(0.20, 0.255, 0.333)  # #334155
        cr.set_line_width(1.0)
        for i in range(self.grid + 1):
            px = gx + i * cell + 0.5
            py = gy + i * cell + 0.5
            cr.move_to(px, gy)
            cr.line_to(px, gy + size)
            cr.move_to(gx, py)
            cr.line_to(gx + size, py)
        cr.stroke()

        # Target bright blue square.
        tc, tr = self.target
        cr.set_source_rgb(0.231, 0.510, 0.965)  # #3b82f6
        cr.rectangle(gx + tc * cell + 1.0, gy + tr * cell + 1.0, cell - 2.0, cell - 2.0)
        cr.fill()

        # Bottom HUD: countdown ring + Clicks/min + Avg. reaction + Accuracy.
        hud_y = gy + size + 46.0
        now = time.monotonic()
        if self.start_time is None:
            rem = self.args.duration
            elapsed = 0.0
        elif self.finished:
            rem = 0.0
            elapsed = self.args.duration
        else:
            elapsed = min(self.args.duration, now - self.start_time)
            rem = max(0.0, self.args.duration - elapsed)
        frac = rem / self.args.duration if self.args.duration > 0 else 0.0

        ring_cx = width / 2.0 - 165.0
        ring_r = 22.0
        cr.set_source_rgb(0.18, 0.22, 0.28)
        cr.set_line_width(4.0)
        cr.arc(ring_cx, hud_y - 4.0, ring_r, 0, 2 * math.pi)
        cr.stroke()
        if frac > 0:
            cr.set_source_rgb(0.95, 0.96, 0.98)
            cr.arc(ring_cx, hud_y - 4.0, ring_r, -math.pi / 2, -math.pi / 2 + 2 * math.pi * frac)
            cr.stroke()

        cr.set_source_rgb(0.95, 0.96, 0.98)
        cr.set_font_size(14.0)
        sec_txt = f"{math.ceil(rem)}s"
        se = cr.text_extents(sec_txt)
        cr.move_to(ring_cx - se.width / 2.0, hud_y + 1.0)
        cr.show_text(sec_txt)

        cpm = (self.hits / elapsed * 60.0) if elapsed > 0.2 else 0.0
        avg_r = f"{round(statistics.mean(self.reactions_ms))} ms" if self.reactions_ms else "--"
        total = self.hits + self.misses
        acc = f"{round(self.hits / total * 100)}%" if total else "--"

        cols = [
            ("Clicks / min", f"{cpm:.1f}" if cpm < 20 else f"{round(cpm)}", width / 2.0 - 65.0),
            ("Avg. reaction", avg_r, width / 2.0 + 55.0),
            ("Accuracy", f"{self.hits}/{total} ({acc})" if total else "--", width / 2.0 + 185.0),
        ]
        for label, val, cx in cols:
            cr.set_source_rgb(0.62, 0.66, 0.73)
            cr.select_font_face("Sans", 0, 0)
            cr.set_font_size(11.0)
            le = cr.text_extents(label)
            cr.move_to(cx - le.width / 2.0, hud_y - 16.0)
            cr.show_text(label)

            cr.set_source_rgb(0.95, 0.96, 0.98)
            cr.select_font_face("Sans", 0, 1)
            cr.set_font_size(20.0)
            ve = cr.text_extents(val)
            cr.move_to(cx - ve.width / 2.0, hud_y + 10.0)
            cr.show_text(val)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--title", default="OpenSkydive")
    ap.add_argument("--duration", type=float, default=15.0)
    ap.add_argument("--grid", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", help="Write JSON summary here")
    ap.add_argument("--hold", type=float, default=1.5, help="Seconds to show final screen after finishing")
    ap.add_argument("--max-idle", type=float, default=25.0, help="Abort if no hit arrives within N seconds")
    args = ap.parse_args()
    ReactionGridApp(args).run(None)


if __name__ == "__main__":
    main()
