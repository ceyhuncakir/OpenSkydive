#!/usr/bin/env python3
"""Everyday multi-app task suite for OpenSkydive (requires hidden test desktop + 8021/8023/8024).

Usage:
  harness/test-desktop.sh start --extension --endpoint=http://127.0.0.1:8021/v1 --grounder-endpoint=http://127.0.0.1:8023/v1
  python3 bench/tasks.py
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HARNESS_DIR = ROOT / "harness"
BIN = HARNESS_DIR / "target" / "release" / "openskydive"
TEST_DESKTOP = HARNESS_DIR / "test-desktop.sh"
TESTAPP = HARNESS_DIR / "testapp.py"


def stop_test_apps() -> None:
    name = os.environ.get("OPENSKYDIVE_TEST_NAME", "openskydive-test")
    subprocess.run(["systemctl", "--user", "stop", f"{name}-app-*"], capture_output=True)
    time.sleep(0.3)


def launch_testapp(ev_file: Path) -> None:
    ev_file.write_text("", encoding="utf-8")
    subprocess.run([str(TEST_DESKTOP), "run", "python3", str(TESTAPP), str(ev_file)], check=True, capture_output=True)
    deadline = time.time() + 15
    while time.time() < deadline:
        rows = read_events(ev_file)
        if any(r.get("event") == "layout" for r in rows):
            time.sleep(0.35)
            return
        time.sleep(0.2)
    raise RuntimeError("testapp did not report layout within 15s")


def read_events(ev_file: Path) -> list[dict]:
    if not ev_file.exists():
        return []
    return [json.loads(line) for line in ev_file.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_send(sock: Path, task: str, max_steps: int = 12) -> tuple[bool, str, str, float]:
    t0 = time.monotonic()
    res = subprocess.run(
        [str(BIN), "send", "--socket", str(sock), "--max-steps", str(max_steps), task],
        capture_output=True,
        text=True,
    )
    return res.returncode == 0, res.stdout.strip(), res.stderr.strip(), time.monotonic() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8021/v1")
    ap.add_argument("--grounder-endpoint", default="http://127.0.0.1:8023/v1")
    ap.add_argument("--stt-endpoint", default="http://127.0.0.1:8024/v1")
    ap.add_argument("--tool-choice", default="required", choices=["required", "auto"])
    args = ap.parse_args()

    if not BIN.exists():
        sys.exit(f"missing release binary {BIN}; build with `cargo build --offline --release --manifest-path harness/Cargo.toml`")
    if subprocess.run([str(TEST_DESKTOP), "status"], capture_output=True).returncode != 0:
        sys.exit("test desktop not running; start it with `harness/test-desktop.sh start --extension`")

    name = os.environ.get("OPENSKYDIVE_TEST_NAME", "openskydive-test")
    rt_dir = Path(os.environ["XDG_RUNTIME_DIR"]) / name

    with tempfile.TemporaryDirectory(prefix="openskydive-tasks-") as tmp_str:
        tmp = Path(tmp_str)
        sock = tmp / "tasks.sock"
        daemon_log = tmp / "daemon.log"
        ev_file = tmp / "events.jsonl"
        log_fp = daemon_log.open("w", encoding="utf-8")

        daemon = subprocess.Popen(
            [
                str(BIN),
                "daemon",
                "--socket",
                str(sock),
                "--endpoint",
                args.endpoint,
                "--grounder-endpoint",
                args.grounder_endpoint,
                "--tool-choice",
                args.tool_choice,
            ],
            stdout=log_fp,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(100):
                if sock.exists():
                    break
                time.sleep(0.1)
            if not sock.exists():
                sys.exit(f"daemon failed to start:\n{daemon_log.read_text()}")
            time.sleep(0.3)

            results: list[tuple[str, bool, float, str]] = []

            def log_slice() -> str:
                return daemon_log.read_text(encoding="utf-8")

            def record(title: str, fn) -> None:
                stop_test_apps()
                before_len = len(log_slice())
                t0 = time.monotonic()
                try:
                    detail = fn(lambda: log_slice()[before_len:])
                    results.append((title, True, time.monotonic() - t0, detail))
                    print(f"PASS  {title:<32} ({results[-1][2]:.2f}s)  {detail}")
                except Exception as exc:  # noqa: BLE001
                    results.append((title, False, time.monotonic() - t0, str(exc)))
                    print(f"FAIL  {title:<32} ({results[-1][2]:.2f}s)  {exc}")
                    delta = log_slice()[before_len:].strip()
                    if delta:
                        print("  --- daemon delta ---\n" + "\n".join("  " + l for l in delta.splitlines()))

            def t1_single_click(delta):
                launch_testapp(ev_file)
                ok, out, _, dt = run_send(sock, "Click Delete.")
                assert ok, out
                btns = [r["label"] for r in read_events(ev_file) if r.get("event") == "button"]
                assert btns == ["Delete"], f"buttons={btns}"
                retries = delta().count("retrying step")
                assert retries == 0, f"had {retries} thinking retry(s)"
                return f"0 retries, {dt:.2f}s"

            def t2_two_buttons(delta):
                launch_testapp(ev_file)
                ok, out, _, dt = run_send(sock, "Click Save, then click Cancel.")
                assert ok, out
                btns = [r["label"] for r in read_events(ev_file) if r.get("event") == "button"]
                assert btns == ["Save", "Cancel"], f"buttons={btns}"
                retries = delta().count("retrying step")
                assert retries == 0, f"had {retries} thinking retry(s)"
                return f"0 retries, {dt:.2f}s"

            def t3_five_event_form(delta):
                launch_testapp(ev_file)
                ok, out, _, dt = run_send(
                    sock,
                    "Click Save, then click Cancel, then type Grace Hopper into the Name field and press Enter, then click Delete.",
                )
                assert ok, out
                rows = read_events(ev_file)
                btns = [r["label"] for r in rows if r.get("event") == "button"]
                enters = [r["text"] for r in rows if r.get("event") == "enter"]
                assert btns == ["Save", "Cancel", "Delete"], f"buttons={btns}"
                assert enters == ["Grace Hopper"], f"enters={enters}"
                retries = delta().count("retrying step")
                assert retries == 0, f"had {retries} thinking retry(s)"
                return f"5 events, 0 retries, {dt:.2f}s"

            def t4_scroll_rclick_shortcut(_delta):
                launch_testapp(ev_file)
                ok, out, _, dt = run_send(
                    sock,
                    "Scroll down on the list, then right-click the Click pad, then press ctrl+s.",
                )
                assert ok, out
                rows = read_events(ev_file)
                scrolled = any(r.get("event") == "scroll" and r.get("offset", 0) > 0 for r in rows)
                rclicked = any(r.get("event") == "pad" and r.get("button") == 3 for r in rows)
                saved = any(r.get("event") == "shortcut" and r.get("name") == "ctrl+s" for r in rows)
                assert scrolled and rclicked and saved, f"scrolled={scrolled} rclicked={rclicked} saved={saved}"
                return f"scroll+rclick+ctrl+s, {dt:.2f}s"

            def t5_unicode_clipboard(_delta):
                launch_testapp(ev_file)
                ok, out, _, dt = run_send(sock, "Type Café naïve €50 into the Name field and press Enter.")
                assert ok, out
                enters = [r["text"] for r in read_events(ev_file) if r.get("event") == "enter"]
                assert enters == ["Café naïve €50"], f"enters={enters}"
                return f"UTF-8 pasted, {dt:.2f}s"

            def t6_text_editor(_delta):
                note = tmp / "note.txt"
                note.write_text("", encoding="utf-8")
                subprocess.run([str(TEST_DESKTOP), "run", "gnome-text-editor", "--new-window", str(note)], check=True, capture_output=True)
                time.sleep(2.8)
                ok, out, _, dt = run_send(sock, "Click the document area, type Hello from OpenSkydive, and press ctrl+s to save.", max_steps=8)
                assert ok, out
                time.sleep(0.4)
                saved = note.read_text(encoding="utf-8")
                assert "Hello from OpenSkydive" in saved, f"file contents={saved!r}"
                return f"saved {saved.strip()!r}, {dt:.2f}s"

            def t7_calculator(_delta):
                subprocess.run([str(TEST_DESKTOP), "run", "gnome-calculator"], check=True, capture_output=True)
                time.sleep(2.0)
                ok, out, _, dt = run_send(sock, "Click 7, *, 8, and = (or type 7*8 and press Enter), then tell me the result.", max_steps=8)
                assert ok, out
                assert "56" in out, f"answer={out!r}"
                return f"result=56, {dt:.2f}s"

            def t8_nautilus(_delta):
                folder = tmp / "myfolder"
                folder.mkdir()
                (folder / "alpha.txt").write_text("a\n", encoding="utf-8")
                (folder / "beta.txt").write_text("b\n", encoding="utf-8")
                subprocess.run([str(TEST_DESKTOP), "run", "nautilus", "--new-window", str(folder)], check=True, capture_output=True)
                time.sleep(2.2)
                ok, out, _, dt = run_send(sock, "What files are visible in this folder? List their filenames.", max_steps=6)
                assert ok, out
                lower = out.lower()
                assert "alpha.txt" in lower and "beta.txt" in lower, f"answer={out!r}"
                return f"found alpha.txt + beta.txt, {dt:.2f}s"

            def t9_annotate_only(delta):
                launch_testapp(ev_file)
                ok, out, _, dt = run_send(sock, "Annotate the Delete button on screen so I can see where it is, without clicking it.", max_steps=5)
                assert ok, out
                btns = [r["label"] for r in read_events(ev_file) if r.get("event") == "button"]
                assert btns == [], f"unexpected click: {btns}"
                assert "annotate (" in delta(), f"no annotate in log:\n{delta()}"
                return f"annotated without click, {dt:.2f}s"

            def t10_voice_parakeet(_delta):
                launch_testapp(ev_file)
                raw_wav = subprocess.check_output(["espeak-ng", "-s", "155", "--stdout", "Click Save, then click Cancel."])
                pcm16_wav = tmp / "cmd.wav"
                subprocess.run(
                    ["ffmpeg", "-y", "-loglevel", "error", "-i", "pipe:0", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(pcm16_wav)],
                    input=raw_wav,
                    check=True,
                )
                res = subprocess.run(
                    [
                        str(BIN),
                        "voice",
                        "--file",
                        str(pcm16_wav),
                        "--stt-endpoint",
                        args.stt_endpoint,
                        "--send",
                        "--socket",
                        str(sock),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                btns = [r["label"] for r in read_events(ev_file) if r.get("event") == "button"]
                assert btns == ["Save", "Cancel"], f"buttons={btns}, voice stdout={res.stdout!r}"
                transcript = res.stdout.splitlines()[0] if res.stdout.splitlines() else ""
                return f"stt={transcript!r}"

            def t11_live_steer(_delta):
                launch_testapp(ev_file)
                bg = subprocess.Popen(
                    [str(BIN), "send", "--socket", str(sock), "Wait 6 seconds, then click Delete."],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                time.sleep(1.5)
                subprocess.run(
                    [str(BIN), "steer", "--socket", str(sock), "Actually do not click Delete; click Save instead."],
                    check=True,
                    capture_output=True,
                )
                out, err = bg.communicate(timeout=20)
                assert bg.returncode == 0, f"rc={bg.returncode} out={out} err={err}"
                btns = [r["label"] for r in read_events(ev_file) if r.get("event") == "button"]
                assert "Save" in btns and "Delete" not in btns, f"buttons={btns}"
                return f"steered to Save (buttons={btns})"

            for title, fn in [
                ("1. testapp click Delete", t1_single_click),
                ("2. testapp Save+Cancel", t2_two_buttons),
                ("3. testapp 5-event form", t3_five_event_form),
                ("4. testapp scroll+rclick+ctrl+s", t4_scroll_rclick_shortcut),
                ("5. testapp Unicode paste", t5_unicode_clipboard),
                ("6. GNOME Text Editor", t6_text_editor),
                ("7. GNOME Calculator", t7_calculator),
                ("8. GNOME Files (Nautilus)", t8_nautilus),
                ("9. Overlay annotate only", t9_annotate_only),
                ("10. Voice WAV -> Parakeet", t10_voice_parakeet),
                ("11. Mid-task live steer", t11_live_steer),
            ]:
                record(title, fn)

            stop_test_apps()
            passed = sum(1 for _, ok, _, _ in results if ok)
            print(f"\nSummary: {passed}/{len(results)} tasks passed (runtime {rt_dir})")
            if passed != len(results):
                sys.exit(1)
        finally:
            daemon.terminate()
            try:
                daemon.wait(timeout=5)
            except subprocess.TimeoutExpired:
                daemon.kill()
                daemon.wait()
            log_fp.close()


if __name__ == "__main__":
    main()
