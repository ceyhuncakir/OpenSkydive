# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=10.1"]
# ///
"""Write drawn test scenes as recorded screens, to check the pipeline without a Mac.

Each scene is a fake window with 30 labelled buttons (`bench/scenes.py`). The output has the
same format as a real recording, so `train/build.py` and `train/finetune.py` can be run end
to end on this machine.

This is a check that the tools work. A model trained on these pictures learns these
pictures; it says nothing about real apps.

    uv run train/drawn.py --out data/raw/drawn --count 400 --size 960x540
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
from scenes import make_scene  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--count", type=int, default=400, help="how many scenes (default: 400)")
    ap.add_argument("--first-seed", type=int, default=100_000, help="seeds below 100000 are left to bench/latency.py")
    ap.add_argument("--size", default="960x540", help="scene size, WIDTHxHEIGHT (default: 960x540)")
    args = ap.parse_args()
    width, height = (int(v) for v in args.size.lower().split("x"))
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in range(args.first_seed, args.first_seed + args.count):
        scene = make_scene(seed, width, height)
        name = f"drawn-{width}x{height}-{seed}"
        scene.image.save(args.out / f"{name}.png")
        record = {
            "id": name,
            "source": "drawn",
            "platform": "linux",
            "image": f"{name}.png",
            "app": "drawn.scenes",
            "group": name,
            "elements": [
                {
                    "role": "AXButton",
                    "title": label,
                    "enabled": True,
                    "hit": True,
                    "box": [x0 / width, y0 / height, x1 / width, y1 / height],
                }
                for label, (x0, y0, x1, y1) in scene.buttons
            ],
        }
        (args.out / f"{name}.json").write_text(json.dumps(record) + "\n")
    print(f"{args.count} scenes at {width}x{height} written to {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
