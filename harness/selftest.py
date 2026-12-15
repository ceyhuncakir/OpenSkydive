#!/usr/bin/env python3
"""Check the harness's hands and eyes without any model.

Starts the test app on the hidden test desktop, drives it with
`openskydive act` and `openskydive shot`, and checks that every click, key and
scroll arrived where it was aimed. Run it after changing capture or input code.

Before running:  cargo build  and  harness/test-desktop.sh start
Usage:           harness/selftest.py
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BIN = HERE / "target" / "debug" / "openskydive"
failures = 0


def act(*args):
    subprocess.run([BIN, "act", *map(str, args)], check=True)
    time.sleep(0.4)  # let the app handle the input and write its log


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail and not ok else ''}")


def main():
    if not BIN.exists():
        sys.exit("build the harness first: cargo build")
    if subprocess.run([HERE / "test-desktop.sh", "status"], capture_output=True).returncode != 0:
        sys.exit("start the test desktop first: harness/test-desktop.sh start")

    with tempfile.TemporaryDirectory(prefix="openskydive-selftest-") as tmp:
        events_file = Path(tmp) / "events.jsonl"
        events_file.touch()

        def events(kind=None):
            rows = [json.loads(line) for line in events_file.read_text().splitlines()]
            return [r for r in rows if kind is None or r["event"] == kind]

        subprocess.run([HERE / "test-desktop.sh", "run", "python3", HERE / "testapp.py", events_file], check=True)
        deadline = time.time() + 15
        while not events("layout") and time.time() < deadline:
            time.sleep(0.2)
        if not events("layout"):
            sys.exit("the test app did not come up on the test desktop")
        layout = events("layout")[0]
        widgets = layout["widgets"]

        def center(name):
            x, y, w, h = widgets[name]
            return x + w / 2, y + h / 2

        # Eyes: the screenshot must be the size of the screen the app reports.
        shot = Path(tmp) / "shot.png"
        out = subprocess.run([BIN, "shot", shot], capture_output=True, text=True, check=True).stdout
        size = "x".join(map(str, layout["window"]))
        check("screenshot matches the screen size", size in out and shot.stat().st_size > 1000, out.strip())

        # Hands: clicks land on the widget they are aimed at.
        for label in ("Save", "Cancel", "Delete"):
            act("click", *center(f"button_{label.lower()}"))
            got = [e["label"] for e in events("button")]
            check(f"click lands on the {label} button", got[-1:] == [label], f"buttons so far: {got}")

        act("click", *center("click_pad"), "--right")
        last = events("pad")[-1:] or [{}]
        check("right click arrives as the right button", last[0].get("button") == 3, str(last))
        act("click", *center("click_pad"), "--double")
        check("double click arrives as two presses", any(e.get("presses") == 2 for e in events("pad")), str(events("pad")))

        # Keyboard: text with capitals, punctuation and a space, then Enter.
        text = "Ada Lovelace, 1815!"
        act("click", *center("name_field"))
        act("type", text)
        typed = (events("text")[-1:] or [{}])[0].get("text")
        check("typed text arrives unchanged", typed == text, f"got {typed!r}")
        act("key", "Enter")
        check("Enter arrives", [e["text"] for e in events("enter")] == [text], str(events("enter")))
        act("key", "ctrl+s")
        check("ctrl+s arrives as a shortcut", len(events("shortcut")) == 1, str(events("shortcut")))
        act("key", "ctrl+a")
        act("key", "BackSpace")
        typed = (events("text")[-1:] or [{}])[0].get("text")
        check("ctrl+a then BackSpace clears the field", typed == "", f"got {typed!r}")

        # Wheel: down moves the list down, up brings it back.
        act("scroll", *center("list"), "down", "--steps", 5)
        down = (events("scroll")[-1:] or [{"offset": 0}])[0]["offset"]
        check("scrolling down moves the list", down > 0, f"offset {down}")
        act("scroll", *center("list"), "up", "--steps", 5)
        up = (events("scroll")[-1:] or [{"offset": down}])[0]["offset"]
        check("scrolling up moves it back", up < down, f"offset {up} after {down}")

    # Close the test app again, so the desktop is clean for the next user of it.
    name = os.environ.get("OPENSKYDIVE_TEST_NAME", "openskydive-test")
    subprocess.run(["systemctl", "--user", "stop", f"{name}-app-*"], capture_output=True)
    print(f"\n{'all checks passed' if not failures else f'{failures} check(s) failed'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
