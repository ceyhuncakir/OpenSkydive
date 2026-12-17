# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=10.1"]
# ///
"""Turn recorded screens into training rows for the grounder ("where is this element").

Input: directories of recorded screens. Each screen is one JSON file plus one PNG, written by
`train/collect_mac.py` (real Mac apps) or `train/drawn.py` (drawn scenes, for checking the
pipeline). The format is described in TRAINING.md.

Output: a dataset directory with `train.jsonl`, `val.jsonl`, `test.jsonl`, the pictures at the
size the harness sends them, and `report.json`, which says what was kept and what was thrown
away and why.

Every row carries the request exactly as the harness sends it. The wording is not copied into
this file: it is read from `train/prompts.<platform>.json`, which `openskydive prompts` writes.

    uv run train/build.py data/raw/mac --platform macos --out data/sets/mac-v0
    uv run train/build.py --check data/sets/mac-v0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageStat

HERE = Path(__file__).resolve().parent

# How a person would name each kind of element, and how much we want of it.
# kind "control" reads as "<name> <word>" ("Save button"), "item" as the bare name
# ("report.pdf"), "text" is plain text on the screen. Weight decides which elements are
# picked when a screen has more than we take from one screen.
ROLES: dict[str, tuple[str, str, int]] = {
    "AXButton": ("button", "control", 3),
    "AXCheckBox": ("checkbox", "control", 3),
    "AXRadioButton": ("radio button", "control", 3),
    "AXPopUpButton": ("dropdown", "control", 3),
    "AXMenuButton": ("menu button", "control", 3),
    "AXComboBox": ("combo box", "control", 3),
    "AXTextField": ("text field", "control", 3),
    "AXTextArea": ("text area", "control", 2),
    "AXSlider": ("slider", "control", 3),
    "AXIncrementor": ("stepper", "control", 2),
    "AXColorWell": ("color well", "control", 2),
    "AXDisclosureTriangle": ("disclosure triangle", "control", 2),
    "AXMenuBarItem": ("menu", "control", 2),
    "AXMenuItem": ("menu item", "item", 2),
    "AXLink": ("link", "item", 2),
    "AXDockItem": ("Dock icon", "control", 2),
    "AXRow": ("row", "item", 2),
    "AXCell": ("cell", "item", 2),
    "AXImage": ("icon", "item", 1),
    "AXStaticText": ("text", "text", 1),
}

# A subrole that changes what the element is called.
SUBROLES: dict[tuple[str, str], str] = {
    ("AXCheckBox", "AXSwitch"): "switch",
    ("AXCheckBox", "AXToggle"): "toggle",
    ("AXRadioButton", "AXTabButton"): "tab",
    ("AXTextField", "AXSearchField"): "search field",
    ("AXTextField", "AXSecureTextField"): "password field",
    ("AXButton", "AXSortButton"): "column header",
}

# Window buttons often have no name of their own.
SUBROLE_NAMES = {
    "AXCloseButton": "Close",
    "AXMinimizeButton": "Minimize",
    "AXZoomButton": "Zoom",
    "AXFullScreenButton": "Full screen",
}

CONTAINER_WORDS = {
    "AXWindow": "window",
    "AXSheet": "dialog",
    "AXDialog": "dialog",
    "AXToolbar": "toolbar",
    "AXMenu": "menu",
    "AXMenuBar": "menu bar",
    "AXTabGroup": "tab",
    "AXOutline": "list",
    "AXTable": "table",
    "AXPopover": "popover",
    "AXGroup": "section",
}

ORDINALS = ["first", "second", "third", "fourth", "fifth"]

MAX_NAME = 60


def clean(text) -> str:
    """One line of text with single spaces, or "" when there is nothing usable."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text).strip()


def role_word(el: dict) -> tuple[str, str, int] | None:
    """(word, kind, weight) for an element, or None when we do not train on its kind."""
    known = ROLES.get(el.get("role") or "")
    if known is None:
        return None
    word, kind, weight = known
    word = SUBROLES.get((el.get("role"), el.get("subrole") or ""), word)
    return word, kind, weight


def element_name(el: dict, word: str = "") -> str:
    """What the element is called on screen, taken from the fields its kind keeps a name in.

    A name that only repeats the kind ("button" on a button) says nothing and is skipped.
    """
    role = el.get("role")
    says_nothing = {word.casefold(), str(role or "").removeprefix("AX").casefold()}
    if role == "AXStaticText":
        fields = ("value", "title", "description")
    elif role in ("AXTextField", "AXTextArea", "AXComboBox"):
        # The value of a field is what was typed into it, not what the field is.
        fields = ("title", "label", "description", "placeholder")
    elif role in ("AXRow", "AXCell"):
        fields = ("title", "description", "text")
    else:
        fields = ("title", "label", "description", "text")
    for field in fields:
        name = clean(el.get(field))
        if name and name.casefold() not in says_nothing:
            return name
    return SUBROLE_NAMES.get(el.get("subrole") or "", "")


def unit(key: str) -> float:
    """A fixed number in [0, 1) for a key. The same key always lands in the same split."""
    return int(hashlib.sha1(key.encode()).hexdigest()[:12], 16) / 16**12


def visible_share(box: list[float]) -> float:
    """How much of a box lies on the screen, 0 to 1."""
    x0, y0, x1, y1 = box
    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if area <= 0:
        return 0.0
    inside = max(0.0, min(x1, 1.0) - max(x0, 0.0)) * max(0.0, min(y1, 1.0) - max(y0, 0.0))
    return inside / area


def clip(box: list[float]) -> list[float]:
    x0, y0, x1, y1 = box
    return [max(0.0, x0), max(0.0, y0), min(1.0, x1), min(1.0, y1)]


def to_thousand(box: list[float], aim: tuple[float, float] | None = None) -> tuple[list[int], list[int]]:
    """A box in [0, 1] as the integer box and the point to answer, in the model's [0, 1000].

    The point is the centre of the box unless `aim` names a better spot inside it.
    """
    x0, y0, x1, y1 = box
    ibox = [math.floor(x0 * 1000), math.floor(y0 * 1000), math.ceil(x1 * 1000), math.ceil(y1 * 1000)]
    cx, cy = aim if aim is not None else ((x0 + x1) / 2, (y0 + y1) / 2)
    point = [round(cx * 1000), round(cy * 1000)]
    return ibox, point


def is_flat(image: Image.Image, box: list[float]) -> bool:
    """True when nothing is drawn inside the box: the element is not really there."""
    w, h = image.size
    x0, y0, x1, y1 = box
    crop = image.crop((int(x0 * w), int(y0 * h), max(int(x0 * w) + 1, math.ceil(x1 * w)), max(int(y0 * h) + 1, math.ceil(y1 * h))))
    return ImageStat.Stat(crop.convert("L")).stddev[0] < 2.0


def survey(record: dict, image: Image.Image, min_px: int, keep_disabled: bool, drops: Counter) -> list[dict]:
    """The elements of one screen that can be trained on, each with its name and word.

    Every element that is dropped is counted in `drops` under the reason.
    """
    w, h = image.size
    seen = []  # named elements that are on screen and not covered: these decide what is ambiguous
    for index, el in enumerate(record.get("elements", [])):
        known = role_word(el)
        if known is None:
            drops["kind not trained on"] += 1
            continue
        word, kind, weight = known
        name = element_name(el, word)
        if not name:
            drops["no name"] += 1
            continue
        if len(name) > MAX_NAME:
            drops["name too long"] += 1
            continue
        box = el.get("box")
        if not (isinstance(box, list) and len(box) == 4) or visible_share(box) < 0.9:
            drops["off screen"] += 1
            continue
        box = clip(box)
        seen.append({"index": index, "el": el, "name": name, "word": word, "kind": kind, "weight": weight, "box": box, "hit": el.get("hit")})

    seen = merge_nested(seen, drops)
    for item in seen:
        if item["hit"] is False:
            drops["covered by something else"] += 1
    seen = [item for item in seen if item["hit"] is not False]
    by_name = Counter(item["name"].casefold() for item in seen)

    usable = []
    for item in seen:
        el, box = item["el"], item["box"]
        if el.get("enabled") is False and not keep_disabled:
            drops["disabled"] += 1
            continue
        bw, bh = (box[2] - box[0]) * w, (box[3] - box[1]) * h
        if bw < min_px or bh < min_px:
            drops["too small"] += 1
            continue
        if (box[2] - box[0]) * (box[3] - box[1]) > 0.4:
            drops["too big"] += 1
            continue
        if is_flat(image, box):
            drops["nothing drawn there"] += 1
            continue
        twins = [o for o in seen if (o["word"], o["name"].casefold()) == (item["word"], item["name"].casefold())]
        item["phrases"] = phrases(item, twins, name_is_unique=by_name[item["name"].casefold()] == 1)
        if not item["phrases"]:
            drops["ambiguous"] += 1
            continue
        usable.append(item)
    return usable


def merge_nested(seen: list[dict], drops: Counter) -> list[dict]:
    """Treat elements that sit inside each other and share a name as one thing.

    A table row, the cell in it and the text in the cell are three elements called
    "Groceries", and a button often holds a text with its own name. Asking for any of them
    means the same click. The outermost control or item stands for the group: its box is the
    area a click may land in, and the answer aims at the smallest one, where the label is.
    """
    def centre(box):
        return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2

    def holds(outer, inner):
        cx, cy = centre(inner)
        return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]

    def area(box):
        return (box[2] - box[0]) * (box[3] - box[1])

    group_of = list(range(len(seen)))

    def find(i):
        while group_of[i] != i:
            group_of[i] = group_of[group_of[i]]
            i = group_of[i]
        return i

    for i, a in enumerate(seen):
        for j in range(i + 1, len(seen)):
            b = seen[j]
            if a["name"].casefold() == b["name"].casefold() and (holds(a["box"], b["box"]) or holds(b["box"], a["box"])):
                group_of[find(j)] = find(i)

    groups: dict[int, list[dict]] = {}
    for i, item in enumerate(seen):
        groups.setdefault(find(i), []).append(item)
    order = {"control": 0, "item": 1, "text": 2}
    merged = []
    for members in groups.values():
        if len(members) == 1:
            merged.append(members[0])
            continue
        lead = min(members, key=lambda m: (order[m["kind"]], -area(m["box"])))
        smallest = min(members, key=lambda m: area(m["box"]))
        if holds(lead["box"], smallest["box"]):
            lead["aim"] = centre(smallest["box"])
        # The group is on screen if any part of it is: the row reports the hit, or its text does.
        hits = [m["el"].get("hit") for m in members]
        lead["hit"] = True if True in hits else (False if False in hits else None)
        drops["same thing as the element around it"] += len(members) - 1
        merged.append(lead)
    merged.sort(key=lambda m: m["index"])
    return merged


def phrases(item: dict, twins: list[dict], name_is_unique: bool) -> list[tuple[str, str]]:
    """Ways to ask for this element that point at it and nothing else. (style, text) pairs."""
    name, word, kind, el = item["name"], item["word"], item["kind"], item["el"]
    # "close button" already says what it is: do not make it "close button button".
    named = name if name.casefold().endswith(word.casefold()) else f"{name} {word}"

    if len(twins) > 1:
        return disambiguated(item, twins, named)

    out: list[tuple[str, str]] = []
    if kind == "control":
        out.append(("name and kind", named))
        out.append(("with the", f"the {named}"))
        if name_is_unique:
            out.append(("name only", name))
    elif kind == "item":
        if name_is_unique:
            out.append(("name only", name))
        out.append(("name and kind", named))
    elif name_is_unique:  # plain text is only asked for by its words
        out.append(("name only", name))

    if out and kind != "text":
        container = container_phrase(el)
        if container:
            out.append(("in its container", f"{named} in {container}"))
        hint = clean(el.get("help"))
        # A tooltip such as "Show the sidebar" asks for the element by what it does.
        if 2 <= len(hint.split()) <= 8 and hint.casefold() != name.casefold():
            out.append(("by what it does", hint[0].lower() + hint[1:].rstrip(".")))
    return out


def container_phrase(el: dict) -> str:
    container = el.get("container") or {}
    cname = clean(container.get("name"))
    if not cname or len(cname) > 40:
        return ""
    cword = CONTAINER_WORDS.get(container.get("role") or "", "")
    if cword and cname.casefold().endswith(cword):
        cword = ""
    return f"the {cname} {cword}".strip()


def disambiguated(item: dict, twins: list[dict], named: str) -> list[tuple[str, str]]:
    """Phrases for an element that shares its name and kind with others on the screen."""
    el = item["el"]
    container = container_phrase(el)
    if container:
        same = [t for t in twins if container_phrase(t["el"]).casefold() == container.casefold()]
        if len(same) == 1:
            return [("in its container", f"{named} in {container}")]

    if len(twins) > len(ORDINALS):
        return []
    centres = [((t["box"][0] + t["box"][2]) / 2, (t["box"][1] + t["box"][3]) / 2) for t in twins]
    spread_x = max(c[0] for c in centres) - min(c[0] for c in centres)
    spread_y = max(c[1] for c in centres) - min(c[1] for c in centres)
    # Only count along one direction when the twins clearly line up along it.
    if spread_y > 3 * spread_x:
        axis, side = 1, "top"
    elif spread_x > 3 * spread_y:
        axis, side = 0, "left"
    else:
        return []
    order = sorted(range(len(twins)), key=lambda i: centres[i][axis])
    gaps = [centres[order[i + 1]][axis] - centres[order[i]][axis] for i in range(len(order) - 1)]
    if min(gaps) < 0.01:  # closer than 1% of the screen: "first" and "second" would be a guess
        return []
    rank = order.index(next(i for i, t in enumerate(twins) if t["index"] == item["index"]))
    return [("by position", f"the {ORDINALS[rank]} {named} from the {side}")]


def weighted_pick(items: list[dict], k: int, rng: random.Random) -> list[dict]:
    """Up to k items, heavier ones more likely, without repeats."""
    if len(items) <= k:
        return list(items)
    keyed = sorted(items, key=lambda it: rng.random() ** (1.0 / it["weight"]), reverse=True)
    return keyed[:k]


def sent_image(path: Path, send_width: int) -> Image.Image:
    """The picture at the size the harness sends: never wider than send_width, never enlarged."""
    image = Image.open(path).convert("RGB")
    if image.width > send_width:
        height = round(image.height * send_width / image.width)
        image = image.resize((send_width, height), Image.LANCZOS)
    return image


def load_prompts(platform: str) -> dict:
    path = HERE / f"prompts.{platform}.json"
    if not path.exists():
        sys.exit(f"{path} is missing: run `openskydive prompts --platform {platform} > {path}`")
    return json.loads(path.read_text())


def ground_request(prompts: dict, target: str) -> str:
    ground = prompts["ground"]
    return ground["prompt"].replace(ground["placeholder"], target)


def answer_text(point: list[int]) -> str:
    """The answer in the form the model writes it: Holo 3.1 answers {"x":133,"y":737}, no spaces."""
    return json.dumps({"x": point[0], "y": point[1]}, separators=(",", ":"))


def read_records(dirs: list[Path]) -> list[tuple[Path, dict]]:
    found = []
    for d in dirs:
        for path in sorted(d.rglob("*.json")):
            try:
                record = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(record, dict) and "elements" in record and "image" in record:
                found.append((path, record))
    return found


def choose_splits(records: list[dict], holdout_apps: set[str], test_share: float, val_share: float) -> tuple[dict[str, str], str]:
    """Which split each screen goes to, by record id, and a sentence saying how it was decided.

    Whole apps are held out for the test set when there are enough apps, because a model that
    has seen an app in training will score well on it for the wrong reason. Screens that show
    the same window always stay together.
    """
    apps = sorted({r["app"] for r in records})
    if holdout_apps:
        test_apps = holdout_apps & set(apps)
        how = f"test set: the apps held out by name ({', '.join(sorted(test_apps)) or 'none of them were recorded'})"
    elif len(apps) >= 5:
        test_apps = {a for a in apps if unit("test:" + a) < test_share} or {min(apps, key=lambda a: unit("test:" + a))}
        how = f"test set: whole apps the model never trains on ({', '.join(sorted(test_apps))})"
    else:
        test_apps = set()
        how = f"test set: a share of the screens, because only {len(apps)} app(s) were recorded; this does not show how the model does on an app it has not seen"
    split = {}
    for r in records:
        group = "split:" + r["group"]
        if r["app"] in test_apps:
            split[r["id"]] = "test"
        elif test_apps:
            split[r["id"]] = "val" if unit(group) < val_share else "train"
        else:
            u = unit(group)
            split[r["id"]] = "test" if u < test_share else "val" if u < test_share + val_share else "train"
    return split, how


def build(args: argparse.Namespace) -> int:
    prompts = load_prompts(args.platform)
    prompts_digest = hashlib.sha1((HERE / f"prompts.{args.platform}.json").read_bytes()).hexdigest()
    out: Path = args.out
    (out / "images").mkdir(parents=True, exist_ok=True)

    raw = read_records(args.raw)
    if not raw:
        sys.exit(f"no recorded screens found under {', '.join(map(str, args.raw))}")

    rng = random.Random(args.seed)
    drops: Counter = Counter()
    screens_dropped: Counter = Counter()
    seen_pictures: set[str] = set()
    per_name: Counter = Counter()
    kept_records: list[dict] = []
    picked: dict[str, list[dict]] = {}

    order = list(range(len(raw)))
    rng.shuffle(order)  # so the per-name cap does not favour whichever app was recorded first
    for i in order:
        path, record = raw[i]
        image_path = path.parent / record["image"]
        if not image_path.exists():
            screens_dropped["picture missing"] += 1
            continue
        digest = hashlib.md5(image_path.read_bytes()).hexdigest()
        if digest in seen_pictures:
            screens_dropped["same picture as another screen"] += 1
            continue
        seen_pictures.add(digest)
        if record.get("private"):
            screens_dropped["marked private by the recorder"] += 1
            continue

        image = sent_image(image_path, args.send_width)
        record_id = str(record.get("id") or path.stem)
        app = str(record.get("app") or "unknown")
        usable = survey(record, image, args.min_px, args.keep_disabled, drops)
        chosen = []
        for item in weighted_pick(usable, args.per_screen, rng):
            key = (app, item["word"], item["name"].casefold())
            if per_name[key] >= args.per_name:
                drops["this name is already in the set often enough"] += 1
                continue
            per_name[key] += 1
            chosen.append(item)
        if not chosen:
            screens_dropped["no usable element"] += 1
            continue
        image.save(out / "images" / f"{record_id}.png")
        kept_records.append({"id": record_id, "app": app, "group": str(record.get("group") or record_id), "source": record.get("source", "")})
        picked[record_id] = chosen

    if not kept_records:
        sys.exit("every screen was dropped: " + ", ".join(f"{k} ({v})" for k, v in screens_dropped.items()))

    holdout = {a.strip() for a in args.holdout_apps.split(",") if a.strip()}
    split_of, how = choose_splits(kept_records, holdout, args.test_share, args.val_share)

    rows: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    styles: Counter = Counter()
    words: Counter = Counter()
    apps: Counter = Counter()
    unconfirmed = 0
    for record in sorted(kept_records, key=lambda r: r["id"]):
        split = split_of[record["id"]]
        for item in picked[record["id"]]:
            ibox, point = to_thousand(item["box"], item.get("aim"))
            options = list(item["phrases"])
            rng.shuffle(options)
            # The test set asks for each element once, so one element cannot count twice.
            take = 1 if split == "test" else args.phrasings
            if item["hit"] is None:
                unconfirmed += 1
            for n, (style, target) in enumerate(options[:take]):
                styles[style] += 1
                words[item["word"]] += 1
                apps[record["app"]] += 1
                rows[split].append({
                    "id": f"{record['id']}#{item['index']}#{n}",
                    "task": "ground",
                    "image": f"images/{record['id']}.png",
                    "target": target,
                    "box": ibox,
                    "point": point,
                    "messages": [
                        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ground_request(prompts, target)}]},
                        {"role": "assistant", "content": answer_text(point)},
                    ],
                    "meta": {"app": record["app"], "kind": item["word"], "style": style, "source": record["source"]},
                })

    for split, items in rows.items():
        with open(out / f"{split}.jsonl", "w") as f:
            for row in items:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "platform": args.platform,
        "prompts_sha1": prompts_digest,
        "send_width": args.send_width,
        "screens_read": len(raw),
        "screens_kept": len(kept_records),
        "screens_dropped": dict(screens_dropped),
        "elements_dropped": {k: v for k, v in drops.most_common() if v},
        "elements_kept_without_hit_test": unconfirmed,
        "rows": {k: len(v) for k, v in rows.items()},
        "how_split": how,
        "rows_by_app": dict(apps.most_common()),
        "rows_by_kind": dict(words.most_common()),
        "rows_by_style": dict(styles.most_common()),
        "settings": {"per_screen": args.per_screen, "per_name": args.per_name, "phrasings": args.phrasings, "min_px": args.min_px, "seed": args.seed},
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    print(f"{len(raw)} screens read, {len(kept_records)} kept")
    for reason, n in screens_dropped.most_common():
        print(f"  screens dropped, {reason}: {n}")
    for reason, n in drops.most_common():
        if n:
            print(f"  elements dropped, {reason}: {n}")
    if unconfirmed:
        print(f"  elements kept without a hit test: {unconfirmed}")
    print(f"rows: train {len(rows['train'])}, val {len(rows['val'])}, test {len(rows['test'])}")
    print(how)
    print(f"wrote {out}/ (details in report.json)")
    return 0


def check(dataset: Path) -> int:
    """Confirm a built set still matches the harness and is consistent with itself."""
    report = json.loads((dataset / "report.json").read_text())
    prompts = load_prompts(report["platform"])
    problems: Counter = Counter()
    total = 0
    sizes: dict[str, tuple[int, int]] = {}
    for split in ("train", "val", "test"):
        path = dataset / f"{split}.jsonl"
        if not path.exists():
            problems[f"{split}.jsonl is missing"] += 1
            continue
        for line in path.read_text().splitlines():
            row = json.loads(line)
            total += 1
            if row["messages"][0]["content"][1]["text"] != ground_request(prompts, row["target"]):
                problems["request differs from what the harness sends now"] += 1
            x, y = row["point"]
            x0, y0, x1, y1 = row["box"]
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                problems["answer lies outside its own box"] += 1
            if json.loads(row["messages"][1]["content"]) != {"x": x, "y": y}:
                problems["answer text differs from the stored point"] += 1
            image = dataset / row["image"]
            if row["image"] not in sizes:
                if not image.exists():
                    problems["picture missing"] += 1
                    continue
                with Image.open(image) as im:
                    sizes[row["image"]] = im.size
            if sizes[row["image"]][0] > report["send_width"]:
                problems["picture wider than the harness sends"] += 1
    print(f"{total} rows, {len(sizes)} pictures checked in {dataset}")
    bad = {k: v for k, v in problems.items() if v}
    for problem, n in bad.items():
        print(f"  PROBLEM: {problem}: {n} rows")
    if not bad:
        print("  in step with the harness, every answer inside its box")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", nargs="*", type=Path, help="directories of recorded screens")
    ap.add_argument("--out", type=Path, help="dataset directory to write")
    ap.add_argument("--check", type=Path, metavar="DATASET", help="check an existing dataset instead of building one")
    ap.add_argument("--platform", choices=["macos", "linux"], default="macos", help="whose wording to use (default: macos)")
    ap.add_argument("--send-width", type=int, default=1280, help="widest picture the harness sends (default: 1280)")
    ap.add_argument("--per-screen", type=int, default=12, help="most elements taken from one screen (default: 12)")
    ap.add_argument("--per-name", type=int, default=20, help="most times one name in one app may appear (default: 20)")
    ap.add_argument("--phrasings", type=int, default=2, help="ways of asking per element in train and val (default: 2)")
    ap.add_argument("--min-px", type=int, default=8, help="smallest side of an element, in sent pixels (default: 8)")
    ap.add_argument("--keep-disabled", action="store_true", help="also train on greyed-out elements")
    ap.add_argument("--holdout-apps", default="", help="comma-separated apps kept out of training, for the test set")
    ap.add_argument("--test-share", type=float, default=0.1)
    ap.add_argument("--val-share", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.check:
        return check(args.check)
    if not args.raw or not args.out:
        ap.error("give at least one directory of recorded screens and --out")
    return build(args)


if __name__ == "__main__":
    sys.exit(main())
