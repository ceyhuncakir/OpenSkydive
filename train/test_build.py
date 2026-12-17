"""Checks for train/build.py.

    uv run --with pillow python -m unittest discover -s train -p 'test_*.py'
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build  # noqa: E402


def picture(boxes: list[list[float]], size=(1000, 600)) -> Image.Image:
    """A grey screen with a white, outlined rectangle drawn in every box."""
    image = Image.new("RGB", size, "#808080")
    d = ImageDraw.Draw(image)
    for x0, y0, x1, y1 in boxes:
        d.rectangle((x0 * size[0], y0 * size[1], x1 * size[0] - 1, y1 * size[1] - 1), fill="#ffffff", outline="#000000")
    return image


def button(title: str, box: list[float], **extra) -> dict:
    return {"role": "AXButton", "title": title, "enabled": True, "hit": True, "box": box, **extra}


def survey(elements: list[dict], **kw) -> tuple[list[dict], Counter]:
    drops: Counter = Counter()
    image = picture([e["box"] for e in elements if e.get("draw", True)])
    usable = build.survey({"elements": elements}, image, kw.get("min_px", 8), kw.get("keep_disabled", False), drops)
    return usable, drops


class Names(unittest.TestCase):
    def test_a_name_comes_from_the_field_its_kind_uses(self):
        self.assertEqual(build.element_name({"role": "AXButton", "title": " Save\n  as  "}), "Save as")
        self.assertEqual(build.element_name({"role": "AXButton", "title": "", "description": "Share"}), "Share")
        # What was typed into a field is not the field's name.
        self.assertEqual(build.element_name({"role": "AXTextField", "value": "Ada", "placeholder": "Name"}), "Name")
        self.assertEqual(build.element_name({"role": "AXStaticText", "value": "Storage"}), "Storage")
        self.assertEqual(build.element_name({"role": "AXButton", "subrole": "AXCloseButton"}), "Close")

    def test_a_name_that_repeats_the_kind_is_no_name(self):
        self.assertEqual(build.element_name({"role": "AXButton", "description": "button"}, "button"), "")
        self.assertEqual(build.element_name({"role": "AXImage", "description": "image"}, "icon"), "")
        # A button really called "Group" keeps its name.
        self.assertEqual(build.element_name({"role": "AXButton", "title": "Group"}, "button"), "Group")

    def test_subroles_change_the_word(self):
        self.assertEqual(build.role_word({"role": "AXCheckBox", "subrole": "AXSwitch"})[0], "switch")
        self.assertEqual(build.role_word({"role": "AXTextField", "subrole": "AXSearchField"})[0], "search field")
        self.assertIsNone(build.role_word({"role": "AXGroup"}))


class Phrases(unittest.TestCase):
    def test_a_lone_control_can_be_asked_for_three_ways(self):
        usable, _ = survey([button("Save", [0.1, 0.1, 0.2, 0.2]), button("Cancel", [0.3, 0.1, 0.4, 0.2])])
        texts = {text for _, text in usable[0]["phrases"]}
        self.assertEqual(texts, {"Save button", "the Save button", "Save"})

    def test_the_kind_is_not_said_twice(self):
        usable, _ = survey([button("Close button", [0.1, 0.1, 0.2, 0.2])])
        self.assertIn(("name and kind", "Close button"), usable[0]["phrases"])

    def test_a_tooltip_gives_a_phrase_by_function(self):
        usable, _ = survey([button("Sidebar", [0.1, 0.1, 0.2, 0.2], help="Show or hide the sidebar.")])
        self.assertIn(("by what it does", "show or hide the sidebar"), usable[0]["phrases"])

    def test_twins_in_different_containers_are_told_apart_by_container(self):
        a = button("Delete", [0.1, 0.1, 0.2, 0.2], container={"name": "Photos", "role": "AXGroup"})
        b = button("Delete", [0.6, 0.5, 0.7, 0.6], container={"name": "Export", "role": "AXSheet"})
        usable, _ = survey([a, b])
        self.assertEqual(usable[0]["phrases"], [("in its container", "Delete button in the Photos section")])
        self.assertEqual(usable[1]["phrases"], [("in its container", "Delete button in the Export dialog")])

    def test_twins_in_a_column_are_counted_from_the_top(self):
        usable, _ = survey([button("Edit", [0.5, 0.1 + 0.2 * i, 0.6, 0.2 + 0.2 * i]) for i in (2, 0, 1)])
        self.assertEqual([u["phrases"][0][1] for u in usable], [
            "the third Edit button from the top",
            "the first Edit button from the top",
            "the second Edit button from the top",
        ])

    def test_twins_that_do_not_line_up_are_dropped(self):
        usable, drops = survey([button("Edit", [0.1, 0.1, 0.2, 0.2]), button("Edit", [0.5, 0.5, 0.6, 0.6])])
        self.assertEqual(usable, [])
        self.assertEqual(drops["ambiguous"], 2)

    def test_a_covered_twin_does_not_make_the_visible_one_ambiguous(self):
        usable, drops = survey([button("Edit", [0.1, 0.1, 0.2, 0.2]), button("Edit", [0.5, 0.5, 0.6, 0.6], hit=False)])
        self.assertEqual(len(usable), 1)
        self.assertEqual(drops["covered by something else"], 1)

    def test_a_button_and_the_text_inside_it_are_one_thing(self):
        inner = {"role": "AXStaticText", "value": "Save", "box": [0.12, 0.13, 0.16, 0.17]}
        usable, drops = survey([button("Save", [0.1, 0.1, 0.3, 0.2]), inner])
        self.assertEqual([u["word"] for u in usable], ["button"])
        self.assertEqual(drops["same thing as the element around it"], 1)
        self.assertIn(("name only", "Save"), usable[0]["phrases"])
        # Scored against the whole button, aimed at its label.
        self.assertEqual(usable[0]["box"], [0.1, 0.1, 0.3, 0.2])
        self.assertEqual(build.to_thousand(usable[0]["box"], usable[0]["aim"])[1], [140, 150])

    def test_a_row_stays_when_only_its_text_passed_the_hit_test(self):
        row = {"role": "AXRow", "text": "Notes", "box": [0.1, 0.1, 0.5, 0.2], "hit": None}
        text = {"role": "AXStaticText", "value": "Notes", "box": [0.12, 0.12, 0.2, 0.18], "hit": True}
        usable, _ = survey([row, text])
        self.assertEqual([(u["word"], u["hit"]) for u in usable], [("row", True)])

    def test_plain_text_is_only_asked_for_when_its_words_are_unique(self):
        text = {"role": "AXStaticText", "value": "Storage", "box": [0.1, 0.1, 0.3, 0.2]}
        usable, _ = survey([text])
        self.assertEqual(usable[0]["phrases"], [("name only", "Storage")])
        usable, drops = survey([text, button("Storage", [0.5, 0.5, 0.6, 0.6])])
        self.assertEqual([u["word"] for u in usable], ["button"])
        self.assertEqual(drops["ambiguous"], 1)


class Gates(unittest.TestCase):
    def test_each_bad_element_is_dropped_for_its_reason(self):
        elements = [
            button("Fine", [0.1, 0.1, 0.2, 0.2]),
            button("Off", [0.95, 0.1, 1.2, 0.2]),
            button("Tiny", [0.3, 0.3, 0.304, 0.304]),
            button("Huge", [0.0, 0.3, 1.0, 0.9], draw=False),
            button("Ghost", [0.5, 0.05, 0.6, 0.12], draw=False),
            button("Grey", [0.7, 0.1, 0.8, 0.2], enabled=False),
            button("", [0.3, 0.1, 0.4, 0.2]),
            {"role": "AXGroup", "title": "Box", "box": [0.1, 0.4, 0.2, 0.5]},
        ]
        usable, drops = survey(elements)
        self.assertEqual([u["name"] for u in usable], ["Fine"])
        self.assertEqual(dict(drops), {
            "off screen": 1, "too small": 1, "too big": 1, "nothing drawn there": 1,
            "disabled": 1, "no name": 1, "kind not trained on": 1,
        })

    def test_disabled_elements_can_be_kept(self):
        usable, _ = survey([button("Grey", [0.7, 0.1, 0.8, 0.2], enabled=False)], keep_disabled=True)
        self.assertEqual(len(usable), 1)


class Numbers(unittest.TestCase):
    def test_the_point_is_the_centre_and_lies_in_the_box(self):
        rng = random.Random(1)
        for _ in range(500):
            x0, y0 = rng.random() * 0.9, rng.random() * 0.9
            box = [x0, y0, x0 + 0.005 + rng.random() * 0.09, y0 + 0.005 + rng.random() * 0.09]
            ibox, (x, y) = build.to_thousand(box)
            self.assertTrue(ibox[0] <= x <= ibox[2] and ibox[1] <= y <= ibox[3])
            self.assertTrue(0 <= x <= 1000 and 0 <= y <= 1000)

    def test_the_answer_is_json_the_harness_can_read(self):
        self.assertEqual(build.answer_text([440, 645]), '{"x":440,"y":645}')

    def test_the_request_is_the_harness_request(self):
        prompts = build.load_prompts("macos")
        request = build.ground_request(prompts, "Save button")
        self.assertTrue(request.startswith("Localize an element on the GUI image"))
        self.assertTrue(request.endswith("Your target is:\nSave button"))
        self.assertNotIn("{target}", request)


class Splits(unittest.TestCase):
    def records(self, apps: int, per_app: int = 20) -> list[dict]:
        return [{"id": f"{a}-{i}", "app": f"app{a}", "group": f"app{a}|window{i % 4}"} for a in range(apps) for i in range(per_app)]

    def test_whole_apps_are_held_out_when_there_are_enough(self):
        records = self.records(10)
        split, how = build.choose_splits(records, set(), 0.1, 0.05)
        test_apps = {r["app"] for r in records if split[r["id"]] == "test"}
        train_apps = {r["app"] for r in records if split[r["id"]] != "test"}
        self.assertTrue(test_apps)
        self.assertFalse(test_apps & train_apps)
        self.assertIn("whole apps", how)

    def test_named_apps_are_held_out(self):
        records = self.records(3)
        split, _ = build.choose_splits(records, {"app1"}, 0.1, 0.05)
        self.assertEqual({r["app"] for r in records if split[r["id"]] == "test"}, {"app1"})

    def test_screens_of_one_window_stay_together_and_the_split_is_stable(self):
        records = self.records(2, per_app=200)
        split, how = build.choose_splits(records, set(), 0.2, 0.2)
        by_group: dict[str, set[str]] = {}
        for r in records:
            by_group.setdefault(r["group"], set()).add(split[r["id"]])
        self.assertTrue(all(len(s) == 1 for s in by_group.values()))
        self.assertIn("does not show", how)
        self.assertEqual(split, build.choose_splits(list(reversed(records)), set(), 0.2, 0.2)[0])


class EndToEnd(unittest.TestCase):
    def test_build_then_check_and_check_catches_damage(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, out = Path(tmp) / "raw", Path(tmp) / "set"
            raw.mkdir()
            names = ["Save", "Open", "Print", "Share", "Rename", "Delete"]
            for n in range(40):
                boxes = [[0.05 + 0.15 * i, 0.1 + 0.02 * (n % 7), 0.15 + 0.15 * i, 0.2 + 0.02 * (n % 7)] for i in range(len(names))]
                image = picture(boxes, size=(2000, 1200))
                ImageDraw.Draw(image).text((10, 10), f"screen {n}", fill="#000000")  # every picture differs
                image.save(raw / f"s{n}.png")
                record = {"id": f"s{n}", "source": "test", "image": f"s{n}.png", "app": "test.app", "elements": [button(t, b) for t, b in zip(names, boxes)]}
                (raw / f"s{n}.json").write_text(json.dumps(record))
            args = argparse.Namespace(raw=[raw], out=out, platform="macos", send_width=1280, per_screen=12, per_name=1000,
                                      phrasings=2, min_px=8, keep_disabled=False, holdout_apps="", test_share=0.2, val_share=0.2, seed=0)
            self.assertEqual(build.build(args), 0)
            report = json.loads((out / "report.json").read_text())
            self.assertEqual(report["screens_kept"], 40)
            self.assertTrue(all(report["rows"][s] > 0 for s in ("train", "val", "test")))
            with Image.open(out / "images" / "s0.png") as im:
                self.assertEqual(im.size, (1280, 768))  # scaled down to what the harness sends
            self.assertEqual(build.check(out), 0)

            rows = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
            rows[0]["messages"][0]["content"][1]["text"] = "Where is " + rows[0]["target"]
            rows[1]["point"] = [0, 0]
            (out / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertEqual(build.check(out), 1)


if __name__ == "__main__":
    unittest.main()
