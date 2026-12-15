# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=10.1"]
# ///
"""Phase 1 speed test: how long from "frame in hand" to "click decided", and does the click land?

Talks to any OpenAI-compatible server (vLLM, llama.cpp) that serves a Holo model.
Every request uses a new synthetic screenshot, so nothing about the image is cached.

Two modes, both following H Company's documented conventions for Holo:

  ground  one image + "locate this element", JSON {x, y} out, reasoning off.
          The fastest a click can be: this is the floor for action latency.
  step    one agent step: system prompt + task + screenshot, the answer is a
          tool call. Run it with and without --think to see what reasoning costs.

Example:
  uv run bench/latency.py --base-url http://127.0.0.1:8021/v1 --mode ground --send 1280x720
"""

from __future__ import annotations

import argparse
import base64
import http.client
import io
import json
import re
import statistics
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image

from scenes import make_scene

# Holo returns integer coordinates in [0, 1000], relative to the image it was sent.
XY_SCHEMA = {
    "type": "object",
    "properties": {
        "x": {"type": "integer", "minimum": 0, "maximum": 1000, "description": "X coordinate as integer in [0, 1000]"},
        "y": {"type": "integer", "minimum": 0, "maximum": 1000, "description": "Y coordinate as integer in [0, 1000]"},
    },
    "required": ["x", "y"],
}

SYSTEM_PROMPT = (
    "You control a desktop computer for the user. Look at the latest screenshot and "
    "call one tool to make progress on the task. Call answer when the task is done."
)


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


_X = {"type": "integer", "description": "X coordinate as integer in [0, 1000]"}
_Y = {"type": "integer", "description": "Y coordinate as integer in [0, 1000]"}

# A small but realistic toolbox, so the step prompt is as long as a real one.
TOOLS = [
    _tool(
        "click",
        "Click at (x, y) coordinates",
        {"element": {"type": "string", "description": "Detailed description of the target UI element"}, "x": _X, "y": _Y},
        ["element", "x", "y"],
    ),
    _tool("type_text", "Type text at the keyboard focus", {"text": {"type": "string"}}, ["text"]),
    _tool("press_key", "Press a key or shortcut, such as Enter or ctrl+s", {"key": {"type": "string"}}, ["key"]),
    _tool(
        "scroll",
        "Scroll at (x, y)",
        {"x": _X, "y": _Y, "direction": {"type": "string", "enum": ["up", "down", "left", "right"]}},
        ["x", "y", "direction"],
    ),
    _tool("answer", "Provide a final answer", {"content": {"type": "string", "description": "The answer content"}}, ["content"]),
]


def encode_frame(image: Image.Image, fmt: str) -> tuple[str, float]:
    """Return a data URI for the frame and the milliseconds it took to build."""
    t0 = time.perf_counter()
    buf = io.BytesIO()
    if fmt == "jpeg":
        image.save(buf, format="JPEG", quality=90)
    else:
        image.save(buf, format="PNG", compress_level=1)  # fast, still lossless
    uri = f"data:image/{fmt};base64,{base64.b64encode(buf.getvalue()).decode()}"
    return uri, (time.perf_counter() - t0) * 1000


def build_payload(args: argparse.Namespace, model: str, uri: str, label: str) -> dict:
    image_part = {"type": "image_url", "image_url": {"url": uri}}
    payload: dict = {
        "model": model,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": args.max_tokens,
        "temperature": args.temperature if args.temperature is not None else (0.8 if args.think else 0.0),
        "chat_template_kwargs": {"enable_thinking": args.think},
    }
    if args.mode == "ground":
        prompt = (
            "Localize an element on the GUI image according to the provided target "
            "and output a click position.\n"
            f" * You must output a valid JSON following the format: {json.dumps(XY_SCHEMA)}\n"
            f" Your target is:\nthe '{label}' button"
        )
        payload["messages"] = [{"role": "user", "content": [image_part, {"type": "text", "text": prompt}]}]
        payload["structured_outputs"] = {"json": XY_SCHEMA}
    else:
        payload["messages"] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Click the '{label}' button."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "<observation>\n"},
                    image_part,
                    {"type": "text", "text": "\n</observation>"},
                ],
            },
        ]
        payload["tools"] = TOOLS
        payload["tool_choice"] = args.tool_choice
    return payload


def stream_chat(conn: http.client.HTTPConnection, path: str, payload: dict) -> dict:
    """Send one streaming chat request and time it.

    ttft_ms is the time to the first streamed piece of output of any kind
    (reasoning, text or tool call); total_ms is the time until the stream ends.
    """
    body = json.dumps(payload).encode()
    t0 = time.perf_counter()
    conn.request("POST", path, body, {"Content-Type": "application/json", "Authorization": "Bearer local"})
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {resp.read()[:600].decode(errors='replace')}")

    ttft = None
    content, reasoning = "", ""
    tool_calls: dict[int, dict] = {}
    usage: dict = {}
    for raw in resp:
        line = raw.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        chunk = json.loads(data)
        if chunk.get("usage"):
            usage = chunk["usage"]
        for choice in chunk.get("choices", []):
            delta = choice.get("delta") or {}
            piece_reasoning = delta.get("reasoning") or delta.get("reasoning_content") or ""
            piece_content = delta.get("content") or ""
            piece_tools = delta.get("tool_calls") or []
            if ttft is None and (piece_reasoning or piece_content or piece_tools):
                ttft = (time.perf_counter() - t0) * 1000
            reasoning += piece_reasoning
            content += piece_content
            for tc in piece_tools:
                slot = tool_calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                fn = tc.get("function") or {}
                slot["name"] += fn.get("name") or ""
                slot["arguments"] += fn.get("arguments") or ""
    total = (time.perf_counter() - t0) * 1000
    resp.read()  # drain, so the connection can be reused
    return {
        "ttft_ms": ttft,
        "total_ms": total,
        "content": content,
        "reasoning_chars": len(reasoning),
        "tool_calls": [tool_calls[i] for i in sorted(tool_calls)],
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
    }


def extract_click(mode: str, result: dict) -> tuple[int, int] | None:
    """Pull the (x, y) in [0, 1000] out of the model's answer, or None if there is no click."""
    try:
        if mode == "ground":
            # First JSON object in the text: servers without constrained output may add text around it.
            point = json.loads(re.search(r"\{.*?\}", result["content"], re.S).group(0))
        else:
            call = next(c for c in result["tool_calls"] if c["name"] == "click")
            point = json.loads(call["arguments"])
        return int(point["x"]), int(point["y"])
    except (StopIteration, AttributeError, ValueError, KeyError, TypeError):
        return None


def pct(values: list[float], q: float) -> float | None:
    """q-th percentile (0-100), nearest rank. None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q / 100 * (len(ordered) - 1)))]


def gpu_state() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def parse_size(text: str) -> tuple[int, int]:
    w, h = text.lower().split("x")
    return int(w), int(h)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8021/v1")
    ap.add_argument("--model", help="served model name; default: the first one the server lists")
    ap.add_argument("--mode", choices=["ground", "step"], default="ground")
    ap.add_argument("--think", action="store_true", help="leave the model's reasoning on")
    ap.add_argument("--tool-choice", default="required", choices=["required", "auto"], help="step mode only")
    ap.add_argument("--screen", default="1920x1080", help="size of the simulated desktop")
    ap.add_argument("--send", help="size sent to the model (the screen is downscaled); default: same as --screen")
    ap.add_argument("--format", default="png", choices=["png", "jpeg"])
    ap.add_argument("--n", type=int, default=40, help="measured requests")
    ap.add_argument("--warmup", type=int, default=3, help="requests thrown away first")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, help="default: 0.0 without --think, 0.8 with it")
    ap.add_argument("--tag", default="", help="free text stored with the result, such as 'shared GPU'")
    ap.add_argument("--out", default=str(Path(__file__).parent / "results"))
    args = ap.parse_args()

    screen = parse_size(args.screen)
    send = parse_size(args.send) if args.send else screen
    url = urlparse(args.base_url)
    conn = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=300)

    model = args.model
    if not model:
        conn.request("GET", url.path.rstrip("/") + "/models")
        model = json.loads(conn.getresponse().read())["data"][0]["id"]
    chat_path = url.path.rstrip("/") + "/chat/completions"

    gpu_before = gpu_state()
    rows = []
    for i in range(-args.warmup, args.n):
        scene = make_scene(seed=10_000 + i, width=screen[0], height=screen[1])
        frame = scene.image if send == screen else scene.image.resize(send, Image.LANCZOS)
        uri, encode_ms = encode_frame(frame, args.format)
        result = stream_chat(conn, chat_path, build_payload(args, model, uri, scene.label))
        if i < 0:
            continue  # warm-up
        click = extract_click(args.mode, result)
        hit = False
        if click:
            px, py = click[0] / 1000 * screen[0], click[1] / 1000 * screen[1]
            x0, y0, x1, y1 = scene.box
            hit = x0 <= px <= x1 and y0 <= py <= y1
        row = {
            "seed": 10_000 + i,
            "label": scene.label,
            "encode_ms": round(encode_ms, 1),
            "ttft_ms": round(result["ttft_ms"], 1) if result["ttft_ms"] is not None else None,
            "total_ms": round(result["total_ms"], 1),
            "prompt_tokens": result["prompt_tokens"],
            "completion_tokens": result["completion_tokens"],
            "cached_tokens": result["cached_tokens"],
            "reasoning_chars": result["reasoning_chars"],
            "click": click,
            "hit": hit,
        }
        if not click:  # keep what the model said, to see why there was no click
            row["raw"] = {"content": result["content"][:300], "tool_calls": result["tool_calls"]}
        rows.append(row)

    totals = [r["total_ms"] for r in rows]
    ttfts = [r["ttft_ms"] for r in rows if r["ttft_ms"] is not None]
    encodes = [r["encode_ms"] for r in rows]
    out_tokens = [r["completion_tokens"] for r in rows if r["completion_tokens"] is not None]
    in_tokens = [r["prompt_tokens"] for r in rows if r["prompt_tokens"] is not None]
    summary = {
        "n": len(rows),
        "hit_rate": round(sum(r["hit"] for r in rows) / len(rows), 3) if rows else None,
        "no_click": sum(1 for r in rows if not r["click"]),
        "total_ms_p50": pct(totals, 50),
        "total_ms_p90": pct(totals, 90),
        "ttft_ms_p50": pct(ttfts, 50),
        "encode_ms_p50": pct(encodes, 50),
        "see_to_click_ms_p50": round(pct(totals, 50) + pct(encodes, 50), 1) if rows else None,
        "prompt_tokens_mean": round(statistics.mean(in_tokens)) if in_tokens else None,
        "completion_tokens_mean": round(statistics.mean(out_tokens), 1) if out_tokens else None,
    }
    config = {
        "model": model,
        "mode": args.mode,
        "think": args.think,
        "tool_choice": args.tool_choice if args.mode == "step" else None,
        "screen": args.screen,
        "send": f"{send[0]}x{send[1]}",
        "format": args.format,
        "tag": args.tag,
        "gpu_before": gpu_before,
        "date": time.strftime("%Y-%m-%d %H:%M"),
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    think = "think" if args.think else "nothink"
    name = f"{model.replace('/', '_')}_{args.mode}_{think}_{send[0]}x{send[1]}_{args.format}.json"
    (out_dir / name).write_text(json.dumps({"config": config, "summary": summary, "rows": rows}, indent=1))

    print(json.dumps({"config": config, "summary": summary}, indent=1))
    print(f"saved {out_dir / name}")


if __name__ == "__main__":
    main()
