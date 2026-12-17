"""Synthetic desktop screenshots with a known click target.

Each scene is a fake application window full of labelled buttons. One button is
the target and its box is known, so a predicted click can be scored without
human labels. Text is about 14 px tall on a 1080p scene, like a real desktop.

This is an easy grounding task. It checks that a model and its prompt format
work and gives a latency number; it does not replace ScreenSpot-Pro.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from PIL import Image, ImageDraw, ImageFont

BUTTON_LABELS = [
    "Save", "Export", "Print", "Share", "Rename", "Duplicate", "Archive", "Delete",
    "Undo", "Redo", "Copy", "Paste", "Find", "Replace", "Refresh", "Upload",
    "Download", "Preview", "Publish", "Schedule", "Approve", "Reject", "Assign",
    "Merge", "Split", "Filter", "Sort", "Group", "Pin", "Mute", "Follow", "Invite",
    "Import", "Compare", "Restore", "Encrypt", "Compress", "Extract", "Validate",
    "Convert", "Annotate", "Bookmark", "Subscribe", "Translate", "Summarize",
    "Record", "Pause", "Resume", "Cancel", "Apply", "Reset", "Connect",
    "Disconnect", "Sync", "Backup", "Install", "Update", "Configure", "Inspect",
    "Report",
]

SIDEBAR_ITEMS = [
    "Home", "Recent", "Starred", "Documents", "Downloads", "Pictures", "Music",
    "Videos", "Projects", "Trash",
]


@dataclass
class Scene:
    image: Image.Image
    label: str
    box: tuple[int, int, int, int]  # left, top, right, bottom, in image pixels
    # Every button in the scene as (label, box), the target included.
    buttons: list[tuple[str, tuple[int, int, int, int]]] = field(default_factory=list)


def make_scene(seed: int, width: int = 1920, height: int = 1080, n_buttons: int = 30) -> Scene:
    """Render one scene. The same seed always gives the same scene."""
    rng = random.Random(seed)
    s = height / 1080  # everything scales with the screen height
    font = ImageFont.load_default(size=round(14 * s))
    title_font = ImageFont.load_default(size=round(15 * s))

    img = Image.new("RGB", (width, height), "#3d3846")  # desktop background
    d = ImageDraw.Draw(img)

    # Top panel, like a desktop shell.
    d.rectangle((0, 0, width, round(32 * s)), fill="#1e1e1e")
    d.text((round(16 * s), round(8 * s)), "Activities", font=font, fill="#ffffff")

    # Application window.
    wx0, wy0 = round(60 * s), round(70 * s)
    wx1, wy1 = width - round(60 * s), height - round(50 * s)
    d.rounded_rectangle((wx0, wy0, wx1, wy1), radius=round(12 * s), fill="#f6f5f4")
    title_h = round(46 * s)
    d.rounded_rectangle((wx0, wy0, wx1, wy0 + title_h), radius=round(12 * s), fill="#deddda")
    d.text((wx0 + round(20 * s), wy0 + round(14 * s)), f"Workspace {seed}", font=title_font, fill="#2e3436")

    # Sidebar with plain text entries (distractors that are not buttons).
    side_w = round(220 * s)
    d.rectangle((wx0, wy0 + title_h, wx0 + side_w, wy1 - round(12 * s)), fill="#ebebeb")
    for i, item in enumerate(SIDEBAR_ITEMS):
        d.text((wx0 + round(24 * s), wy0 + title_h + round((20 + 38 * i) * s)), item, font=font, fill="#3d3846")

    # Buttons on a jittered grid inside the content area.
    cx0, cy0 = wx0 + side_w + round(24 * s), wy0 + title_h + round(24 * s)
    cx1, cy1 = wx1 - round(24 * s), wy1 - round(24 * s)
    cols, rows = 6, 7
    cell_w, cell_h = (cx1 - cx0) / cols, (cy1 - cy0) / rows
    cells = rng.sample([(c, r) for c in range(cols) for r in range(rows)], n_buttons)
    labels = rng.sample(BUTTON_LABELS, n_buttons)
    target = rng.randrange(n_buttons)

    btn_h = round(34 * s)
    target_box = (0, 0, 0, 0)
    buttons = []
    for i, ((c, r), label) in enumerate(zip(cells, labels)):
        text_w = round(d.textlength(label, font=font))
        btn_w = max(round(84 * s), text_w + round(32 * s))
        free_x = max(0, int(cell_w - btn_w - 8 * s))
        free_y = max(0, int(cell_h - btn_h - 8 * s))
        x0 = round(cx0 + c * cell_w + rng.randint(0, free_x))
        y0 = round(cy0 + r * cell_h + rng.randint(0, free_y))
        box = (x0, y0, x0 + btn_w, y0 + btn_h)
        accent = rng.random() < 0.15
        d.rounded_rectangle(
            box,
            radius=round(6 * s),
            fill="#3584e4" if accent else "#ffffff",
            outline="#1c71d8" if accent else "#c0bfbc",
        )
        d.text(
            (x0 + (btn_w - text_w) / 2, y0 + (btn_h - round(18 * s)) / 2),
            label,
            font=font,
            fill="#ffffff" if accent else "#2e3436",
        )
        buttons.append((label, box))
        if i == target:
            target_box = box

    return Scene(image=img, label=labels[target], box=target_box, buttons=buttons)


if __name__ == "__main__":
    # Write one example so the scene can be checked by eye.
    scene = make_scene(0)
    scene.image.save("scene_example.png")
    print(f"target: {scene.label!r} at {scene.box} -> scene_example.png")
