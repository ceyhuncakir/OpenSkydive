#!/usr/bin/env python3
"""Long-horizon integration checks on the hidden test desktop:
1) Hybrid `run_shell` + GUI workflow + test-home isolation
2) Working memory retention across aggressive screenshot eviction (`--max-images 2 --keep-images 1`)

Usage:
  harness/test-desktop.sh start --extension --endpoint=http://127.0.0.1:8021/v1 --grounder-endpoint=http://127.0.0.1:8023/v1
  python3 bench/long_horizon.py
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
BIN = ROOT / "harness" / "target" / "release" / "openskydive"
TEST_DESKTOP = ROOT / "harness" / "test-desktop.sh"
TESTAPP = ROOT / "harness" / "testapp.py"


def stop_test_apps() -> None:
    name = os.environ.get("OPENSKYDIVE_TEST_NAME", "openskydive-test")
    subprocess.run(["systemctl", "--user", "stop", f"{name}-app-*"], capture_output=True)
    time.sleep(0.3)


def read_events(ev_file: Path) -> list[dict]:
    if not ev_file.exists():
        return []
    return [json.loads(l) for l in ev_file.read_text(encoding="utf-8").splitlines() if l.strip()]


def launch_testapp(ev_file: Path) -> None:
    ev_file.write_text("", encoding="utf-8")
    subprocess.run([str(TEST_DESKTOP), "run", "python3", str(TESTAPP), str(ev_file)], check=True, capture_output=True)
    deadline = time.time() + 15
    while time.time() < deadline:
        if any(r.get("event") == "layout" for r in read_events(ev_file)):
            time.sleep(0.35)
            return
        time.sleep(0.2)
    raise RuntimeError("testapp did not report layout within 15s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8021/v1")
    ap.add_argument("--grounder-endpoint", default="http://127.0.0.1:8023/v1")
    args = ap.parse_args()

    if not BIN.exists():
        sys.exit("build release binary first")
    if subprocess.run([str(TEST_DESKTOP), "status"], capture_output=True).returncode != 0:
        sys.exit("start test desktop first")

    name = os.environ.get("OPENSKYDIVE_TEST_NAME", "openskydive-test")
    test_home = Path(os.environ["XDG_RUNTIME_DIR"]) / name / "home"
    real_total = Path.home() / "total.txt"
    if real_total.exists():
        sys.exit(f"refusing to run while {real_total} already exists")

    with tempfile.TemporaryDirectory(prefix="openskydive-long-") as tmp_str:
        tmp = Path(tmp_str)
        sock = tmp / "long.sock"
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
                "--allow-shell",
                "--max-images",
                "2",
                "--keep-images",
                "1",
                "--reflect-every",
                "3",
            ],
            stdout=log_fp,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(100):
                if sock.exists():
                    break
                time.sleep(0.1)
            assert sock.exists(), f"daemon failed to start:\n{daemon_log.read_text()}"
            time.sleep(0.3)

            # 1. Hybrid run_shell + GUI workflow + test-home isolation
            stop_test_apps()
            (test_home / "sales.csv").write_text("item,qty,price\napple,3,4\nbanana,5,2\ncherry,2,10\n", encoding="utf-8")
            total_file = test_home / "total.txt"
            if total_file.exists():
                total_file.unlink()
            launch_testapp(ev_file)

            t0 = time.monotonic()
            res1 = subprocess.run(
                [
                    str(BIN),
                    "send",
                    "--socket",
                    str(sock),
                    "--max-steps",
                    "10",
                    "Use run_shell to read ~/sales.csv, compute the total revenue (sum of qty * price), "
                    "write just that number to ~/total.txt, and then type that exact number into the Name "
                    "field on the Contact form, press Enter, and click Save.",
                ],
                capture_output=True,
                text=True,
            )
            dt1 = time.monotonic() - t0
            assert res1.returncode == 0, f"task 1 failed:\n{res1.stdout}\n{res1.stderr}\n{daemon_log.read_text()}"
            assert total_file.exists() and total_file.read_text(encoding="utf-8").strip() == "42", (
                f"test_home total.txt={total_file.read_text() if total_file.exists() else None!r}"
            )
            assert not real_total.exists(), "shell command leaked into real HOME!"
            rows1 = read_events(ev_file)
            enters1 = [r["text"] for r in rows1 if r.get("event") == "enter"]
            btns1 = [r["label"] for r in rows1 if r.get("event") == "button"]
            assert enters1 == ["42"] and "Save" in btns1, f"events1 enters={enters1} btns={btns1}"
            print(f"PASS  1. hybrid run_shell + GUI + test-home isolation ({dt1:.2f}s) -> total=42")

            # 2. Working memory retention across screenshot eviction (--max-images 2 --keep-images 1)
            stop_test_apps()
            (test_home / "secret_code.txt").write_text("SKY-7492\n", encoding="utf-8")
            launch_testapp(ev_file)
            log_offset = len(daemon_log.read_text(encoding="utf-8"))
            t0 = time.monotonic()
            res2 = subprocess.run(
                [
                    str(BIN),
                    "send",
                    "--socket",
                    str(sock),
                    "--max-steps",
                    "12",
                    "First use run_shell to read ~/secret_code.txt and save the code in memory. "
                    "Next, on the Contact form click Save, then click Cancel, then click Delete, "
                    "then scroll down on the list. Finally, type the remembered code from ~/secret_code.txt "
                    "into the Name field and press Enter.",
                ],
                capture_output=True,
                text=True,
            )
            dt2 = time.monotonic() - t0
            delta2 = daemon_log.read_text(encoding="utf-8")[log_offset:]
            assert res2.returncode == 0, f"task 2 failed:\n{res2.stdout}\n{res2.stderr}\n{delta2}"
            rows2 = read_events(ev_file)
            btns2 = [r["label"] for r in rows2 if r.get("event") == "button"]
            scrolled2 = any(r.get("event") == "scroll" and r.get("offset", 0) > 0 for r in rows2)
            enters2 = [r["text"] for r in rows2 if r.get("event") == "enter"]
            assert "Save" in btns2 and "Cancel" in btns2 and "Delete" in btns2, f"btns2={btns2}\n{delta2}"
            assert scrolled2, f"did not scroll\n{delta2}"
            assert enters2 == ["SKY-7492"], f"enters2={enters2}\n{delta2}"
            print(f"PASS  2. working memory across eviction ({dt2:.2f}s) -> btns={btns2} enter={enters2}")
        finally:
            stop_test_apps()
            daemon.terminate()
            try:
                daemon.wait(timeout=5)
            except subprocess.TimeoutExpired:
                daemon.kill()
                daemon.wait()
            log_fp.close()


if __name__ == "__main__":
    main()
