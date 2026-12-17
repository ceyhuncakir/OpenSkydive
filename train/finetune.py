# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "torch==2.14.0",
#   "torchvision==0.29.0",
#   "transformers==5.26.0",
#   "peft==0.22.0",
#   "accelerate==1.16.0",
#   "pillow>=10.1",
# ]
# ///
"""Fine-tune a Holo model on a dataset from train/build.py, and measure it before and after.

It trains small add-on weights (LoRA) and leaves the model's own weights untouched. The loss
is taken on the answer only, so the model is not trained to recite the request. Requests are
laid out by the model's own chat template, the same one the model server uses, so a training
example and a live request look identical to the model.

The measure is the share of answers that land inside the element's box, on screens the model
did not train on.

    uv run train/finetune.py --data data/sets/mac-v0 --out data/runs/mac-v0-0.8b
    uv run train/finetune.py --data data/sets/mac-v0 --out data/runs/base --steps 0      # only measure
    uv run train/finetune.py --data data/sets/mac-v0 --out data/runs/x --adapter data/runs/mac-v0-0.8b/adapter --steps 0

Needs an NVIDIA GPU. The versions above are the ones this was run with. The defaults fit a
24 GB card for the 0.8B and the 4B model with 1280 x 800 pictures (measured: 8.4 and 15.9 GB).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

# The layers that get add-on weights. Names are those of Qwen 3.5, which Holo 3.1 is built on.
LANGUAGE_LAYERS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)"
VISION_LAYERS = r".*visual\.(blocks\.\d+\.(attn\.qkv|attn\.proj|mlp\.linear_fc1|mlp\.linear_fc2)|merger\.linear_fc[12])"


def load_rows(dataset: Path, split: str, limit: int | None, seed: int) -> list[dict]:
    path = dataset / f"{split}.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in rows:
        row["_images"] = [str(dataset / p) for p in (row.get("images") or [row["image"]])]
    if limit is not None and len(rows) > limit:
        rows = random.Random(seed).sample(rows, limit)
    return rows


def open_images(row: dict) -> list[Image.Image]:
    return [Image.open(p).convert("RGB") for p in row["_images"]]


def request_text(processor, row: dict) -> str:
    """The request up to the point where the model starts to answer, reasoning off."""
    return processor.apply_chat_template(
        row["messages"][:-1], tools=row.get("tools"), tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def example_text(processor, row: dict) -> tuple[str, str]:
    """(request, answer) for one training row. The answer ends where the model should stop."""
    request = request_text(processor, row)
    whole = processor.apply_chat_template(row["messages"], tools=row.get("tools"), tokenize=False, add_generation_prompt=False)
    if not whole.startswith(request):
        raise ValueError("the chat template lays out a finished answer differently from a request; cannot tell where the answer starts")
    return request, whole[len(request):].rstrip("\n")


def training_batch(processor, rows: list[dict], device) -> dict:
    """Model inputs for a batch, with the loss switched off everywhere but the answers."""
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "right"
    pairs = [example_text(processor, row) for row in rows]
    batch = processor(text=[r + a for r, a in pairs], images=[open_images(row) for row in rows], padding=True, return_tensors="pt")
    labels = torch.full_like(batch["input_ids"], -100)
    for i, (request, answer) in enumerate(pairs):
        length = int(batch["attention_mask"][i].sum())
        answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
        start = length - len(answer_ids)
        if batch["input_ids"][i, start:length].tolist() != answer_ids:
            # The tokens did not split cleanly between request and answer: count the request instead.
            alone = processor(text=[request], images=[open_images(rows[i])], return_tensors="pt")
            start = alone["input_ids"].shape[1]
        labels[i, start:length] = batch["input_ids"][i, start:length]
    batch["labels"] = labels
    return {k: v.to(device) for k, v in batch.items()}


def read_point(text: str) -> tuple[float, float] | None:
    """Read an answer the way the harness does: the first {...} must hold x and y in [0, 1000]."""
    start = text.find("{")
    end = text.find("}", start)
    if start < 0 or end < 0:
        return None
    try:
        obj = json.loads(text[start : end + 1])
        x, y = float(obj["x"]), float(obj["y"])
    except (ValueError, KeyError, TypeError):
        return None
    if not (0 <= x <= 1000 and 0 <= y <= 1000):
        return None
    return x, y


@torch.no_grad()
def measure(model, processor, rows: list[dict], batch_size: int, device) -> dict:
    """Ask for every row's element and count the answers that land inside its box."""
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "left"
    model.eval()
    hits, unreadable, distances, samples, by_style = 0, 0, [], [], {}
    started = time.time()
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        inputs = processor(
            text=[request_text(processor, row) for row in chunk], images=[open_images(row) for row in chunk], padding=True, return_tensors="pt"
        ).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(**inputs, max_new_tokens=24, do_sample=False, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
        for row, ids in zip(chunk, out[:, inputs["input_ids"].shape[1] :]):
            text = tokenizer.decode(ids, skip_special_tokens=True).strip()
            point = read_point(text)
            x0, y0, x1, y1 = row["box"]
            hit = point is not None and x0 <= point[0] <= x1 and y0 <= point[1] <= y1
            hits += hit
            style = row.get("meta", {}).get("style", "")
            seen = by_style.setdefault(style, [0, 0])
            seen[0] += hit
            seen[1] += 1
            if point is None:
                unreadable += 1
            else:
                distances.append(math.dist(point, row["point"]))
            if len(samples) < 12:
                samples.append({"target": row["target"], "box": row["box"], "answer": text, "hit": bool(hit)})
    model.train()
    return {
        "rows": len(rows),
        "inside_box": hits,
        "inside_box_share": round(hits / len(rows), 4) if rows else None,
        "unreadable_answers": unreadable,
        "median_distance_from_centre": round(statistics.median(distances), 1) if distances else None,
        "by_style": {k: {"inside_box": v[0], "rows": v[1]} for k, v in sorted(by_style.items())},
        "seconds": round(time.time() - started, 1),
        "samples": samples,
    }


def show(label: str, result: dict) -> None:
    print(
        f"{label}: {result['inside_box']} of {result['rows']} inside the box ({100 * (result['inside_box_share'] or 0):.1f}%), "
        f"{result['unreadable_answers']} unreadable, median distance from the centre {result['median_distance_from_centre']}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="dataset directory from train/build.py")
    ap.add_argument("--out", type=Path, required=True, help="where the add-on weights, the log and the scores go")
    ap.add_argument("--model", default="Hcompany/Holo-3.1-0.8B")
    ap.add_argument("--adapter", type=Path, help="add-on weights to start from, or to measure with --steps 0")
    ap.add_argument("--steps", type=int, default=300, help="training steps; 0 only measures (default: 300)")
    ap.add_argument("--batch", type=int, default=2, help="rows held in memory at once (default: 2)")
    ap.add_argument("--accumulate", type=int, default=4, help="batches per step; a step learns from batch x accumulate rows (default: 4)")
    ap.add_argument("--no-checkpointing", action="store_true", help="faster, but needs about twice the memory")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--language-only", action="store_true", help="leave the part that looks at the picture untouched")
    ap.add_argument("--eval-split", default="val", choices=["val", "test"], help="what to measure on (default: val; keep test for the end)")
    ap.add_argument("--eval-rows", type=int, default=300, help="at most this many rows per measurement (default: 300)")
    ap.add_argument("--eval-every", type=int, default=0, help="also measure every N steps (default: only before and after)")
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--merge", action="store_true", help="also write the whole model with the add-on folded in, to serve it")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("no NVIDIA GPU found")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    train_rows = load_rows(args.data, "train", None, args.seed)
    eval_rows = load_rows(args.data, args.eval_split, args.eval_rows, args.seed)
    if not eval_rows:
        sys.exit(f"{args.data}/{args.eval_split}.jsonl is missing or empty")
    if args.steps and not train_rows:
        sys.exit(f"{args.data}/train.jsonl is missing or empty")

    processor = AutoProcessor.from_pretrained(args.model)
    # use_kernels=False: plain PyTorch layers. Otherwise transformers fetches compiled code from the Hub.
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
    model.requires_grad_(False)
    print(f"{args.model}: {sum(p.numel() for p in model.parameters()) / 1e6:.0f} M weights; {len(train_rows)} training rows, {len(eval_rows)} rows to measure on ({args.eval_split})")

    summary: dict = {"model": args.model, "data": str(args.data), "eval_split": args.eval_split, "settings": {k: str(v) for k, v in vars(args).items()}}

    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=bool(args.steps))
        print(f"started from the add-on weights in {args.adapter}")
    else:
        if args.steps:
            before = measure(model, processor, eval_rows, args.eval_batch, device)
            show("before training", before)
            summary["before"] = before
            (args.out / "eval_before.json").write_text(json.dumps(before, indent=2) + "\n")
        targets = LANGUAGE_LAYERS if args.language_only else f"({LANGUAGE_LAYERS}|{VISION_LAYERS})"
        if args.steps:
            model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, target_modules=targets, bias="none"))

    if not args.steps:
        result = measure(model, processor, eval_rows, args.eval_batch, device)
        show("measured", result)
        summary["measured"] = result
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return 0

    if not args.no_checkpointing:
        # Recompute activations on the way back instead of keeping them: about half the memory.
        enable = getattr(model, "activation_checkpointing_enable", None) or model.gradient_checkpointing_enable
        enable()
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"training {sum(p.numel() for p in trainable) / 1e6:.1f} M add-on weights for {args.steps} steps of {args.batch * args.accumulate} rows")
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    warmup = max(1, args.steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup)))
    )

    order: list[int] = []
    rng = random.Random(args.seed)

    def next_rows() -> list[dict]:
        nonlocal order
        if len(order) < args.batch:
            fresh = list(range(len(train_rows)))
            rng.shuffle(fresh)
            order += fresh
        take, order = order[: args.batch], order[args.batch :]
        return [train_rows[i] for i in take]

    model.train()
    torch.cuda.reset_peak_memory_stats()
    log = open(args.out / "log.jsonl", "w")
    started = time.time()
    recent: list[float] = []
    for step in range(1, args.steps + 1):
        total = 0.0
        for _ in range(args.accumulate):
            batch = training_batch(processor, next_rows(), device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss / args.accumulate
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        recent.append(total)
        entry = {"step": step, "loss": round(total, 4), "lr": schedule.get_last_lr()[0], "seconds": round(time.time() - started, 1)}
        if step % 25 == 0 or step == args.steps:
            print(f"step {step}/{args.steps}  loss {statistics.mean(recent):.3f}  {entry['seconds']:.0f} s")
            recent = []
        if args.eval_every and step % args.eval_every == 0 and step != args.steps:
            entry["eval"] = measure(model, processor, eval_rows, args.eval_batch, device)
            show(f"after {step} steps", entry["eval"])
            entry["eval"].pop("samples")
        log.write(json.dumps(entry) + "\n")
        log.flush()
    log.close()
    summary["training_seconds"] = round(time.time() - started, 1)
    summary["training_gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
    print(f"trained in {summary['training_seconds']:.0f} s, peak GPU memory {summary['training_gpu_peak_gb']} GB")

    after = measure(model, processor, eval_rows, args.eval_batch, device)
    show("after training", after)
    summary["after"] = after
    (args.out / "eval_after.json").write_text(json.dumps(after, indent=2) + "\n")
    model.save_pretrained(str(args.out / "adapter"))
    print(f"add-on weights saved to {args.out / 'adapter'}")
    if args.merge:
        merged = model.merge_and_unload()
        merged.save_pretrained(str(args.out / "merged"))
        processor.save_pretrained(str(args.out / "merged"))
        print(f"whole model saved to {args.out / 'merged'}: serve it with bench/serve.sh {args.out / 'merged'}")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
