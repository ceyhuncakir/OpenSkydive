"""Checks for train/collect_mac.py, run against a made-up element tree (no Mac needed).

They cover the logic: which elements are on screen, how they are named and boxed, the hit
test, what is never recorded, and that the files written are what train/build.py reads.
They cannot cover the calls into macOS themselves.

    uv run --with pillow python -m unittest discover -s train -p 'test_*.py'
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build  # noqa: E402
import collect_mac as cm  # noqa: E402

DISPLAY = {"x": 0.0, "y": 0.0, "w": 1000.0, "h": 600.0, "scale": 2.0}


def node(role, frame=None, children=(), **attrs):
    """A made-up element. frame is (x, y, width, height) in points."""
    n = {"AXRole": role, "frame": frame, "children": list(children), **{f"AX{k}": v for k, v in attrs.items()}}
    for child in n["children"]:
        child["AXParent"] = n
    return n


class FakeAX:
    """Stands in for macOS: the same questions, answered from nested dicts."""

    def __init__(self, app_root, in_front=(), bundle="com.example.notes"):
        self.root, self.in_front, self.bundle = app_root, list(in_front), bundle
        self.pressed: list[tuple[str, str]] = []

    def front_app(self):
        return {"pid": 1, "bundle": self.bundle, "name": "Notes"}

    def app_element(self, pid):
        return self.root

    def display(self):
        return dict(DISPLAY)

    def attr(self, element, name):
        return element.get(name)

    def frame(self, element):
        return element["frame"]

    def children(self, element, role):
        if role in cm.LISTS and "visible" in element:
            return element["visible"]
        return element["children"]

    def element_at(self, x, y):
        def deepest(n):
            # Children are asked first whatever the parent's frame: an open menu hangs below its bar.
            for child in reversed(n["children"]):
                found = deepest(child)
                if found is not None:
                    return found
            f = n["frame"]
            return n if f is not None and f[0] <= x <= f[0] + f[2] and f[1] <= y <= f[1] + f[3] else None

        for top in [*self.in_front, self.root]:
            found = deepest(top)
            if found is not None:
                return found
        return None

    def same(self, a, b):
        return a is not None and a is b

    def perform(self, element, action):
        self.pressed.append((element.get("AXTitle", ""), action))
        if action == "AXPress" and "menu" in element:
            element["children"] = [] if element["children"] else [element["menu"]]
        if action == "AXCancel":
            element["children"] = []
        return True


def notes_app():
    """A window with a toolbar, a form, a list with a scrolled-out row and a page taller than its view."""
    save = node("AXButton", (20, 50, 80, 30), Title="Save", Help="Save the note.")
    share = node("AXButton", (120, 50, 40, 30), Description="Share")
    toolbar = node("AXToolbar", (0, 40, 800, 50), [save, share], Description="Notes toolbar")
    label = node("AXStaticText", (20, 120, 100, 20), Value="Title")
    field = node("AXTextField", (130, 120, 200, 24), Value="my private text", PlaceholderValue="Untitled note", TitleUIElement=label)
    box = node("AXCheckBox", (20, 160, 20, 20), Value=1, TitleUIElement=node("AXStaticText", (50, 160, 120, 20), Value="Pin to top"))
    row1 = node("AXRow", (20, 220, 300, 30), [node("AXCell", (20, 220, 300, 30), [node("AXStaticText", (24, 224, 200, 20), Value="Groceries")])])
    row2 = node("AXRow", (20, 250, 300, 30), [node("AXStaticText", (24, 254, 200, 20), Value="Holiday plan")])
    row9 = node("AXRow", (20, 460, 300, 30), [node("AXStaticText", (24, 464, 200, 20), Value="Scrolled out")])
    table = node("AXTable", (20, 220, 300, 600), [row1, row2, row9])
    table["visible"] = [row1, row2]
    scroll = node("AXScrollArea", (20, 220, 300, 120), [table])
    link = node("AXLink", (420, 240, 120, 20), Title="Read more")
    far = node("AXLink", (420, 2400, 120, 20), Title="Footer link")
    page = node("AXGroup", (400, 220, 380, 3000), [link, far])  # its middle is far below the view
    web = node("AXScrollArea", (400, 220, 380, 300), [page])
    window = node("AXWindow", (0, 20, 800, 560), [toolbar, label, field, box, scroll, web], Title="All Notes")
    file_menu = node("AXMenuBarItem", (60, 0, 40, 20), Title="File")
    file_menu["menu"] = node("AXMenu", (60, 20, 200, 80), [
        node("AXMenuItem", (60, 20, 200, 20), Title="New Note"),
        node("AXMenuItem", (60, 40, 200, 20), Title="Close", Enabled=False),
    ])
    bar = node("AXMenuBar", (0, 0, 1000, 20), [file_menu])
    app = node("AXApplication", None, [window, bar], Title="Notes", MenuBar=bar, FocusedWindow=window)
    return app, {"save": save, "share": share, "field": field, "window": window, "file": file_menu}


def by(records, key, value):
    return next(r for r in records if r.get(key) == value)


class Walk(unittest.TestCase):
    def setUp(self):
        self.app, self.parts = notes_app()
        self.records, self.live = cm.walk(FakeAX(self.app), self.app, DISPLAY)

    def test_boxes_are_shares_of_the_display(self):
        self.assertEqual(by(self.records, "title", "Save")["box"], [0.02, 0.08333, 0.1, 0.13333])

    def test_elements_come_in_the_order_they_are_on_screen(self):
        titles = [r["title"] or r.get("description") for r in self.records if r["role"] == "AXButton"]
        self.assertEqual(titles, ["Save", "Share"])

    def test_what_is_scrolled_out_of_view_is_left_out(self):
        everything = json.dumps(self.records)
        self.assertNotIn("Scrolled out", everything)
        self.assertNotIn("Footer link", everything)

    def test_a_page_taller_than_its_view_has_no_box_but_its_visible_parts_do(self):
        page = next(r for r in self.records if r["role"] == "AXGroup")
        self.assertNotIn("box", page)
        self.assertIn("box", by(self.records, "title", "Read more"))

    def test_containers_are_handed_down(self):
        self.assertEqual(by(self.records, "title", "Save")["container"], {"name": "Notes toolbar", "role": "AXToolbar"})
        self.assertEqual(by(self.records, "title", "Read more")["container"], {"name": "All Notes", "role": "AXWindow"})

    def test_a_neighbouring_label_names_a_control(self):
        self.assertEqual(next(r for r in self.records if r["role"] == "AXCheckBox")["label"], "Pin to top")
        self.assertEqual(by(self.records, "role", "AXTextField")["label"], "Title")

    def test_what_was_typed_is_not_stored(self):
        field = by(self.records, "role", "AXTextField")
        self.assertNotIn("value", field)
        self.assertEqual(field["placeholder"], "Untitled note")
        self.assertNotIn("my private text", json.dumps(self.records))

    def test_rows_are_named_by_their_text(self):
        rows = [r["text"] for r in self.records if r["role"] == "AXRow"]
        self.assertEqual(rows, ["Groceries", "Holiday plan"])


class HitTest(unittest.TestCase):
    def test_visible_elements_pass_and_covered_ones_fail(self):
        app, parts = notes_app()
        # Another app's window lies over the Share button.
        cover = node("AXWindow", (110, 40, 100, 60), Title="Other app")
        ax = FakeAX(app, in_front=[cover])
        records, live = cm.walk(ax, app, DISPLAY)
        tested = cm.confirm_hits(ax, records, live)
        self.assertGreater(tested, 5)
        self.assertTrue(by(records, "title", "Save")["hit"])
        self.assertFalse(by(records, "description", "Share")["hit"])
        # The deepest element under a row is its text: the row still counts as hit.
        self.assertTrue(next(r for r in records if r.get("text") == "Groceries")["hit"])
        self.assertFalse(any("points" in r for r in records))


def drawing_camera(ax):
    """Stands in for the screen capture: draws a box where every boxed element is."""
    def take(path, harness, width):
        image = Image.new("RGB", (2000, 1200), "#909090")
        d = ImageDraw.Draw(image)
        records, _ = cm.walk(ax, ax.root, DISPLAY)
        for r in records:
            if "box" in r and r["role"] not in ("AXWindow", "AXScrollArea", "AXMenuBar", "AXToolbar", "AXTable"):
                x0, y0, x1, y1 = r["box"]
                d.rectangle((x0 * 2000, y0 * 1200, x1 * 2000 - 1, y1 * 1200 - 1), fill="#ffffff", outline="#000000")
        image.save(path)
        return True
    return take


class Recording(unittest.TestCase):
    def recorder(self, ax, tmp, **kw):
        return cm.Recorder(ax, Path(tmp) / "raw", None, 1280, kw.get("only", set()), kw.get("skip", set()))

    def test_a_recorded_screen_is_what_the_builder_reads(self):
        app, _ = notes_app()
        ax = FakeAX(app)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(cm, "take_picture", drawing_camera(ax)), mock.patch.object(cm, "is_dark", lambda: False):
            recorder = self.recorder(ax, tmp)
            written = recorder.record()
            self.assertIsNotNone(written)
            document = json.loads(written.read_text())
            self.assertEqual(document["app"], "com.example.notes")
            self.assertEqual(document["group"], "com.example.notes|All Notes")
            self.assertEqual(document["image_size"], [2000, 1200])
            self.assertEqual(list(Path(tmp, "raw").glob(".*")), [])  # no leftovers

            out = Path(tmp) / "set"
            args = argparse.Namespace(raw=[Path(tmp) / "raw"], out=out, platform="macos", send_width=1280, per_screen=50, per_name=20,
                                      phrasings=9, min_px=8, keep_disabled=False, holdout_apps="", test_share=0.0, val_share=0.0, seed=0)
            self.assertEqual(build.build(args), 0)
            self.assertEqual(build.check(out), 0)
            rows = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
            targets = {row["target"] for row in rows}
            for expected in ("Save button", "save the note", "Share button in the Notes toolbar", "Pin to top checkbox",
                             "Title text field", "Groceries", "Groceries row", "Read more", "File menu"):
                self.assertIn(expected, targets)
            self.assertNotIn("Scrolled out", targets)
            self.assertNotIn("Groceries cell", targets)  # row, cell and text are one thing
            # The answer aims at the row's label, and may land anywhere in the row.
            groceries = next(row for row in rows if row["target"] == "Groceries")
            self.assertEqual(groceries["point"], [124, 390])
            self.assertEqual(groceries["box"], [20, 366, 320, 417])
            with Image.open(out / rows[0]["image"]) as im:
                self.assertEqual(im.size, (1280, 768))

    def test_password_managers_and_password_fields_are_never_recorded(self):
        app, _ = notes_app()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(cm, "take_picture", drawing_camera(FakeAX(app))), mock.patch.object(cm, "is_dark", lambda: False):
            recorder = self.recorder(FakeAX(app, bundle="com.1password.1password"), tmp)
            self.assertIsNone(recorder.record())
            self.assertEqual(recorder.skipped, {"app not recorded": 1})

            secret, _ = notes_app()
            secret["children"][0]["children"].append(node("AXTextField", (500, 120, 200, 24), Subrole="AXSecureTextField"))
            ax = FakeAX(secret)
            recorder = self.recorder(ax, tmp)
            self.assertIsNone(recorder.record())
            self.assertEqual(recorder.skipped, {"password field on screen": 1})
            self.assertEqual(list(Path(tmp, "raw").iterdir()), [])  # not even the picture is kept

            recorder = self.recorder(FakeAX(app), tmp, only={"com.apple.finder"})
            self.assertIsNone(recorder.record())

    def test_a_screen_that_changes_while_it_is_read_is_thrown_away(self):
        app, _ = notes_app()
        shots = iter(["#909090", "#101010"])

        def changing(path, harness, width):
            Image.new("RGB", (400, 240), next(shots)).save(path)
            return True

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(cm, "take_picture", changing), mock.patch.object(cm, "is_dark", lambda: False):
            recorder = self.recorder(FakeAX(app), tmp)
            self.assertIsNone(recorder.record())
            self.assertEqual(recorder.skipped, {"screen changed while it was being read": 1})
            self.assertEqual(list(Path(tmp, "raw").iterdir()), [])

    def test_menus_are_opened_recorded_and_closed_again(self):
        app, parts = notes_app()
        ax = FakeAX(app)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(cm, "take_picture", drawing_camera(ax)), mock.patch.object(cm, "is_dark", lambda: False), mock.patch.object(cm.time, "sleep", lambda s: None):
            recorder = self.recorder(ax, tmp)
            cm.menus(recorder)
            self.assertEqual(recorder.count, 1)
            self.assertEqual(ax.pressed, [("File", "AXPress"), ("File", "AXCancel")])
            self.assertEqual(parts["file"]["children"], [])  # closed again
            document = json.loads(next(Path(tmp, "raw").glob("*.json")).read_text())
            item = by(document["elements"], "title", "New Note")
            self.assertEqual(item["container"], {"name": "File", "role": "AXMenu"})
            self.assertTrue(document["group"].endswith("|menus"))
            self.assertTrue(item["hit"])
            self.assertFalse(by(document["elements"], "title", "Close")["enabled"])

            # The open menu becomes training rows; the greyed-out item does not.
            image = Image.open(Path(tmp, "raw", document["image"]))
            drops = build.Counter()
            usable = build.survey(document, image, 8, False, drops)
            self.assertIn(("in its container", "New Note menu item in the File menu"), by(usable, "name", "New Note")["phrases"])
            self.assertNotIn("Close", [u["name"] for u in usable])
            self.assertEqual(drops["disabled"], 1)


class Pictures(unittest.TestCase):
    def test_same_and_different_pictures(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b, c = (Path(tmp) / f"{n}.png" for n in "abc")
            base = Image.new("RGB", (800, 500), "#808080")
            base.save(a)
            blink = base.copy()
            ImageDraw.Draw(blink).line((400, 200, 400, 216), fill="#000000")  # a text cursor
            blink.save(b)
            moved = base.copy()
            ImageDraw.Draw(moved).rectangle((100, 100, 500, 400), fill="#ffffff")  # a window opened
            moved.save(c)
            self.assertTrue(cm.looks_the_same(a, b))
            self.assertFalse(cm.looks_the_same(a, c))


if __name__ == "__main__":
    unittest.main()
