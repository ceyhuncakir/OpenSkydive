# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pillow>=10.1",
#   "pyobjc-framework-ApplicationServices>=10; sys_platform == 'darwin'",
#   "pyobjc-framework-Quartz>=10; sys_platform == 'darwin'",
#   "pyobjc-framework-Cocoa>=10; sys_platform == 'darwin'",
# ]
# ///
"""Record labelled screens on a Mac: a picture of the screen plus every element on it.

The labels come from macOS itself. Its accessibility interface, the one VoiceOver reads the
screen with, reports what each element is, what it is called and where it is. Nothing is
guessed by a model. Each recorded screen is one PNG and one JSON file, in the format that
`train/build.py` reads (described in TRAINING.md).

    uv run train/collect_mac.py watch --out data/raw/mac      # record while the Mac is being used
    uv run train/collect_mac.py menus --out data/raw/mac      # open each menu of the front app and record it
    uv run train/collect_mac.py once  --out data/raw/mac      # record what is on screen now

The terminal this runs in needs two permissions, both under System Settings > Privacy &
Security: Accessibility (to read the elements) and Screen Recording (to take the picture).

The pictures show your real screen. They stay in the output directory and go nowhere else,
but look through them before you share that directory. Password managers are never recorded,
a screen with a password field on it is never recorded, and what is typed into text fields is
left out of the JSON. `--only` limits recording to the apps you name.

STATUS: written against the documented macOS and PyObjC interfaces and tested with a made-up
element tree on Linux. It has not been run on a Mac yet.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageChops, ImageStat

# Apps that are never recorded, by bundle id.
NEVER = {
    "com.apple.keychainaccess",
    "com.apple.Passwords",
    "com.1password.1password",
    "com.agilebits.onepassword7",
    "com.bitwarden.desktop",
    "com.lastpass.LastPass",
    "org.keepassxc.keepassxc",
}

# Lists report every row they hold, also the ones scrolled out of view. Ask for the visible ones.
LISTS = {"AXTable", "AXOutline", "AXList", "AXBrowser"}
# What is drawn outside these is cut off, so an element outside them is not on screen.
CLIPPERS = {"AXWindow", "AXSheet", "AXScrollArea", "AXMenu", "AXPopover", "AXDrawer"}
# An element inside one of these, if it has a name, can be asked for as "X in the <name> ...".
CONTAINERS = {"AXWindow", "AXSheet", "AXToolbar", "AXPopover", "AXTabGroup", "AXGroup", "AXOutline", "AXTable"}
# What a text field holds is what the user typed. It is not needed and not stored.
TYPED_INTO = {"AXTextField", "AXTextArea", "AXComboBox"}
# Kinds whose name often sits in a separate label next to them.
LABELLED_BY_NEIGHBOUR = {"AXCheckBox", "AXTextField", "AXPopUpButton", "AXSlider", "AXRadioButton", "AXComboBox", "AXTextArea"}

MAX_ELEMENTS = 4000
MAX_DEPTH = 60
MAX_HIT_TESTS = 600


class MacAX:
    """The calls into macOS. Everything else in this file is plain Python and is tested without a Mac."""

    def __init__(self) -> None:
        import ApplicationServices as AS
        import Quartz
        from AppKit import NSScreen, NSWorkspace
        from CoreFoundation import CFEqual

        self.AS, self.Quartz, self.NSScreen, self.NSWorkspace, self.CFEqual = AS, Quartz, NSScreen, NSWorkspace, CFEqual
        self.POINT = getattr(AS, "kAXValueTypeCGPoint", 1)
        self.SIZE = getattr(AS, "kAXValueTypeCGSize", 2)
        self.system = AS.AXUIElementCreateSystemWide()
        AS.AXUIElementSetMessagingTimeout(self.system, 0.5)

    def may_read_elements(self) -> bool:
        return bool(self.AS.AXIsProcessTrustedWithOptions({self.AS.kAXTrustedCheckOptionPrompt: True}))

    def may_take_pictures(self) -> bool:
        return bool(self.Quartz.CGPreflightScreenCaptureAccess()) or bool(self.Quartz.CGRequestScreenCaptureAccess())

    def front_app(self) -> dict:
        app = self.NSWorkspace.sharedWorkspace().frontmostApplication()
        return {"pid": int(app.processIdentifier()), "bundle": str(app.bundleIdentifier() or ""), "name": str(app.localizedName() or "")}

    def app_element(self, pid: int):
        element = self.AS.AXUIElementCreateApplication(pid)
        self.AS.AXUIElementSetMessagingTimeout(element, 0.5)
        return element

    def display(self) -> dict:
        """The main display in points, the unit element positions are reported in."""
        bounds = self.Quartz.CGDisplayBounds(self.Quartz.CGMainDisplayID())
        return {
            "x": float(bounds.origin.x),
            "y": float(bounds.origin.y),
            "w": float(bounds.size.width),
            "h": float(bounds.size.height),
            "scale": float(self.NSScreen.mainScreen().backingScaleFactor()),
        }

    def attr(self, element, name: str):
        error, value = self.AS.AXUIElementCopyAttributeValue(element, name, None)
        return value if error == 0 else None

    def frame(self, element) -> tuple[float, float, float, float] | None:
        position, size = self.attr(element, "AXPosition"), self.attr(element, "AXSize")
        if position is None or size is None:
            return None
        ok_p, p = self.AS.AXValueGetValue(position, self.POINT, None)
        ok_s, s = self.AS.AXValueGetValue(size, self.SIZE, None)
        if not (ok_p and ok_s):
            return None
        return float(p.x), float(p.y), float(s.width), float(s.height)

    def children(self, element, role: str) -> list:
        names = ("AXVisibleRows", "AXVisibleChildren", "AXChildren") if role in LISTS else ("AXChildren",)
        for name in names:
            value = self.attr(element, name)
            if value:
                return list(value)
        return []

    def element_at(self, x: float, y: float):
        error, element = self.AS.AXUIElementCopyElementAtPosition(self.system, float(x), float(y), None)
        return element if error == 0 else None

    def same(self, a, b) -> bool:
        return a is not None and b is not None and bool(self.CFEqual(a, b))

    def perform(self, element, action: str) -> bool:
        return self.AS.AXUIElementPerformAction(element, action) == 0


def text_of(value) -> str:
    return str(value).strip() if isinstance(value, str) else ""


def describe(ax, element, role: str) -> dict:
    """One element's own facts, as plain Python values."""
    info = {
        "role": role,
        "subrole": text_of(ax.attr(element, "AXSubrole")),
        "title": text_of(ax.attr(element, "AXTitle")),
        "description": text_of(ax.attr(element, "AXDescription")),
        "help": text_of(ax.attr(element, "AXHelp")),
        "identifier": text_of(ax.attr(element, "AXIdentifier")),
    }
    enabled = ax.attr(element, "AXEnabled")
    info["enabled"] = True if enabled is None else bool(enabled)
    if role in TYPED_INTO:
        info["placeholder"] = text_of(ax.attr(element, "AXPlaceholderValue"))
    else:
        value = ax.attr(element, "AXValue")
        if isinstance(value, str):
            info["value"] = text_of(value)[:200]
        elif isinstance(value, (bool, int, float)):
            info["value"] = value
    if role in LABELLED_BY_NEIGHBOUR and not info["title"] and not info["description"]:
        label = ax.attr(element, "AXTitleUIElement")
        if label is not None:
            info["label"] = text_of(ax.attr(label, "AXValue")) or text_of(ax.attr(label, "AXTitle"))
    return info


def intersect(a, b):
    """The overlap of two (x0, y0, x1, y1) rectangles; an empty rectangle when there is none."""
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else (0.0, 0.0, 0.0, 0.0)


def walk(ax, root, display: dict) -> tuple[list[dict], list]:
    """Every element under root that is on the display.

    Returns the element records and, in the same order, the live elements (for the hit test).
    Positions become boxes in [0, 1] of the display, so they do not depend on the picture's size.
    """
    screen = (display["x"], display["y"], display["x"] + display["w"], display["y"] + display["h"])
    records: list[dict] = []
    live: list = []
    # (element, index of its parent, depth, area it is clipped to, named container, name handed down by a menu title)
    stack = [(root, -1, 0, screen, None, "")]
    while stack and len(records) < MAX_ELEMENTS:
        element, parent, depth, clip_to, container, menu_name = stack.pop()
        role = text_of(ax.attr(element, "AXRole"))
        frame = ax.frame(element)
        rect = (frame[0], frame[1], frame[0] + frame[2], frame[1] + frame[3]) if frame and frame[2] > 0 and frame[3] > 0 else None
        if rect is not None and intersect(rect, clip_to)[2] == 0.0:
            continue  # nothing of it is on screen, and so nothing inside it is either
        info = describe(ax, element, role)
        if rect is not None:
            cx, cy = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
            # A page taller than its scroll area is partly on screen but its middle is not: it gets
            # no box and is never a target, but what is inside it is still looked at.
            if clip_to[0] <= cx <= clip_to[2] and clip_to[1] <= cy <= clip_to[3]:
                info["box"] = [
                    round((rect[0] - display["x"]) / display["w"], 5),
                    round((rect[1] - display["y"]) / display["h"], 5),
                    round((rect[2] - display["x"]) / display["w"], 5),
                    round((rect[3] - display["y"]) / display["h"], 5),
                ]
                info["points"] = [round(cx, 1), round(cy, 1)]
        info["parent"] = parent
        if container:
            info["container"] = container
        index = len(records)
        records.append(info)
        live.append(element)

        if depth >= MAX_DEPTH:
            continue
        inner_clip = intersect(clip_to, rect) if role in CLIPPERS and rect else clip_to
        inner_container = container
        if role == "AXMenu" and menu_name:
            inner_container = {"name": menu_name, "role": "AXMenu"}
        elif role in CONTAINERS and (info["title"] or info["description"]):
            inner_container = {"name": info["title"] or info["description"], "role": role}
        hand_down = info["title"] if role in ("AXMenuBarItem", "AXMenuItem") else ""
        # Reversed, so that elements come off the stack in the order they appear on screen.
        for child in reversed(ax.children(element, role)):
            stack.append((child, index, depth + 1, inner_clip, inner_container, hand_down))

    name_rows_by_their_text(records)
    return records, live


def name_rows_by_their_text(records: list[dict]) -> None:
    """A table row has no name of its own: give it the first text found inside it."""
    for record in records:
        if record["role"] != "AXStaticText" or not isinstance(record.get("value"), str) or not record["value"]:
            continue
        parent, climbed = record["parent"], 0
        while parent >= 0 and climbed < 4:
            holder = records[parent]
            if holder["role"] in ("AXRow", "AXCell"):
                holder.setdefault("text", record["value"][:80])
            parent, climbed = holder["parent"], climbed + 1


def confirm_hits(ax, records: list[dict], live: list) -> int:
    """Ask macOS what is at the centre of each named element, and note whether it is that element.

    This is the check that makes a box trustworthy: a button behind another window, or a row
    cut off by its list, reports a position but is not what a click there would reach.
    Returns how many elements were tested.
    """
    tested = 0
    for record, element in zip(records, live):
        if tested >= MAX_HIT_TESTS:
            break
        if "points" not in record or not any(record.get(k) for k in ("title", "description", "label", "text", "value")):
            continue
        tested += 1
        found = ax.element_at(*record["points"])
        if found is None:
            record["hit"] = False
            continue
        # The deepest element is reported: the text inside a button, not the button. Climb from it.
        hit, probe = False, found
        for _ in range(8):
            if ax.same(probe, element):
                hit = True
                break
            probe = ax.attr(probe, "AXParent")
            if probe is None:
                break
        # Or one step the other way: the hit test stops at a cell whose text we asked about.
        if not hit and ax.same(found, ax.attr(element, "AXParent")):
            hit = True
        record["hit"] = hit
    for record in records:
        record.pop("points", None)
    return tested


def looks_the_same(a: Path, b: Path) -> bool:
    """True when two pictures of the screen show the same thing, give or take a blinking cursor."""
    with Image.open(a) as ia, Image.open(b) as ib:
        if ia.size != ib.size:
            return False
        small = (160, max(1, round(160 * ia.height / ia.width)))
        diff = ImageChops.difference(ia.convert("L").resize(small), ib.convert("L").resize(small))
        return ImageStat.Stat(diff).mean[0] < 0.6


def take_picture(path: Path, harness: str | None, width: int) -> bool:
    if harness:
        # The harness scales the frame itself, exactly as it does for the model.
        command = [harness, "--live", "shot", str(path), "--width", str(width)]
    else:
        command = ["screencapture", "-x", "-m", "-t", "png", str(path)]
    done = subprocess.run(command, capture_output=True, text=True)
    return done.returncode == 0 and path.exists()


def is_dark() -> bool:
    done = subprocess.run(["defaults", "read", "-g", "AppleInterfaceStyle"], capture_output=True, text=True)
    return done.returncode == 0 and "dark" in done.stdout.lower()


class Recorder:
    def __init__(self, ax, out: Path, harness: str | None, width: int, only: set[str], skip: set[str]) -> None:
        self.ax, self.out, self.harness, self.width = ax, out, harness, width
        self.only, self.skip = only, skip | NEVER
        self.session = time.strftime("%Y%m%dT%H%M%S")
        self.count = 0
        self.skipped: dict[str, int] = {}
        out.mkdir(parents=True, exist_ok=True)

    def note(self, reason: str) -> None:
        self.skipped[reason] = self.skipped.get(reason, 0) + 1

    def record(self, group_suffix: str = "", first_picture: Path | None = None) -> Path | None:
        """Record what is on screen now. Returns the JSON file, or None when the screen was skipped."""
        app = self.ax.front_app()
        if app["bundle"] in self.skip or (self.only and app["bundle"] not in self.only):
            self.note("app not recorded")
            return None
        name = f"mac-{self.session}-{self.count:05d}"
        before, after = self.out / f".{name}.before.png", self.out / f"{name}.png"
        try:
            if first_picture is not None:
                first_picture.replace(before)
            elif not take_picture(before, self.harness, self.width):
                self.note("could not take a picture")
                return None
            display = self.ax.display()
            root = self.ax.app_element(app["pid"])
            records, live = walk(self.ax, root, display)
            if any(r["subrole"] == "AXSecureTextField" for r in records):
                self.note("password field on screen")
                return None
            tested = confirm_hits(self.ax, records, live)
            if not take_picture(after, self.harness, self.width):
                self.note("could not take a picture")
                return None
            if not looks_the_same(before, after):
                after.unlink(missing_ok=True)
                self.note("screen changed while it was being read")
                return None
            focused = self.ax.attr(root, "AXFocusedWindow")
            window = text_of(self.ax.attr(focused, "AXTitle")) if focused is not None else ""
            with Image.open(after) as picture:
                size = list(picture.size)
            document = {
                "id": name,
                "source": "macos-ax",
                "platform": "macos",
                "os_version": platform.mac_ver()[0],
                "image": after.name,
                "image_size": size,
                "app": app["bundle"] or app["name"],
                "app_name": app["name"],
                "window": window,
                "group": f"{app['bundle'] or app['name']}|{window}{group_suffix}",
                "look": {"dark": is_dark(), "scale": display["scale"], "screen": [display["w"], display["h"]]},
                "hit_tested": tested,
                "truncated": len(records) >= MAX_ELEMENTS,
                "elements": records,
            }
            path = self.out / f"{name}.json"
            path.write_text(json.dumps(document, ensure_ascii=False) + "\n")
            self.count += 1
            return path
        finally:
            before.unlink(missing_ok=True)

    def report(self) -> None:
        print(f"{self.count} screens recorded in {self.out}/")
        for reason, n in sorted(self.skipped.items()):
            print(f"  skipped, {reason}: {n}")


def watch(recorder: Recorder, every: float, limit: int) -> None:
    """Record whenever the screen has changed, until Ctrl+C."""
    last: Path | None = None
    probe = recorder.out / ".probe.png"
    print("recording while you use the Mac; press Ctrl+C to end")
    try:
        while recorder.count < limit:
            time.sleep(every)
            if not take_picture(probe, recorder.harness, recorder.width):
                recorder.note("could not take a picture")
                continue
            if last is not None and last.exists() and looks_the_same(probe, last):
                continue
            written = recorder.record(first_picture=probe)
            if written is not None:
                last = written.with_suffix(".png")
                print(f"  {written.name}")
    except KeyboardInterrupt:
        pass
    finally:
        probe.unlink(missing_ok=True)


def menus(recorder: Recorder) -> None:
    """Open every menu in the front app's menu bar, one at a time, and record each. Chooses nothing."""
    ax = recorder.ax
    root = ax.app_element(ax.front_app()["pid"])
    bar = ax.attr(root, "AXMenuBar")
    if bar is None:
        sys.exit("the front app has no menu bar to open")
    for item in ax.children(bar, "AXMenuBar"):
        title = text_of(ax.attr(item, "AXTitle"))
        if not ax.perform(item, "AXPress"):
            continue
        time.sleep(0.5)
        written = recorder.record(group_suffix="|menus")
        if written is not None:
            print(f"  {written.name}  ({title or 'menu'})")
        # Close it again without choosing anything.
        if not ax.perform(item, "AXCancel"):
            ax.perform(item, "AXPress")
        time.sleep(0.3)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["watch", "menus", "once"])
    ap.add_argument("--out", type=Path, required=True, help="directory for the recorded screens")
    ap.add_argument("--every", type=float, default=3.0, help="watch: seconds between looks at the screen (default: 3)")
    ap.add_argument("--limit", type=int, default=100_000, help="watch: stop after this many screens")
    ap.add_argument("--only", default="", help="comma-separated bundle ids: record these apps and no others")
    ap.add_argument("--skip", default="", help="comma-separated bundle ids that are not recorded")
    ap.add_argument("--harness", help="path to the openskydive binary: take pictures with it, scaled as the model sees them")
    ap.add_argument("--width", type=int, default=1280, help="with --harness: picture width (default: 1280)")
    args = ap.parse_args()

    if sys.platform != "darwin":
        sys.exit("this records a Mac's screen and only runs on macOS")
    ax = MacAX()
    if not ax.may_read_elements():
        sys.exit("allow this terminal under System Settings > Privacy & Security > Accessibility, then run this again")
    if not ax.may_take_pictures():
        sys.exit("allow this terminal under System Settings > Privacy & Security > Screen Recording, then run this again")

    split = lambda text: {part.strip() for part in text.split(",") if part.strip()}  # noqa: E731
    recorder = Recorder(ax, args.out, args.harness, args.width, split(args.only), split(args.skip))
    if args.mode == "watch":
        watch(recorder, args.every, args.limit)
    elif args.mode == "menus":
        menus(recorder)
    else:
        written = recorder.record()
        if written is not None:
            print(f"  {written.name}")
    recorder.report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
