# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=10.1"]
# ///
"""Phase 1 speed test: how long from "frame in hand" to "click decided", and does the click land?

Talks to any OpenAI-compatible server (vLLM, llama.cpp, hosted APIs) that serves a VLM.
Every request uses a new synthetic screenshot, so nothing about the image is cached.

Three modes:

  ground  one image + "locate this element", JSON {x, y} out, reasoning off.
          The fastest a click can be: this is the floor for action latency.
  step    one agent step: system prompt + task + screenshot, the answer is a
          tool call. Run it with and without --think to see what reasoning costs.
  loop    multi-turn episode with accumulated screenshots, tool history, and
          batch image eviction matching the Rust harness (measures prefix cache hits).

Example:
  uv run bench/latency.py --base-url http://127.0.0.1:8021/v1 --mode loop --send 1280x720
"""

from __future__ import annotations

import argparse
import base64
import http.client
import io
import json
import os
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
_ELEMENT = {"type": "string", "description": "Short label of the target UI element"}


def make_tools(compact: bool) -> list[dict]:
    """Build the toolbox sent to the model; compact=True omits element descriptions."""
    click_props = {"x": _X, "y": _Y} if compact else {"element": _ELEMENT, "x": _X, "y": _Y}
    click_req = ["x", "y"] if compact else ["element", "x", "y"]
    return [
        _tool("click", "Click at (x, y) coordinates", click_props, click_req),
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


def evict_images_batched(messages: list[dict], max_images: int, keep_images: int) -> int:
    """Evict oldest screenshots only when more than max_images accumulate, keeping keep_images.

    Matches harness/src/agent.rs so prefix cache hits behave identically.
    Returns the number of image_url parts remaining in messages.
    """
    max_images = max(max_images, keep_images)
    total = sum(
        1
        for m in messages
        if isinstance(m.get("content"), list)
        for part in m["content"]
        if part.get("type") == "image_url"
    )
    if total <= max_images:
        return total
    to_evict = total - keep_images
    for m in messages:
        parts = m.get("content")
        if not isinstance(parts, list):
            continue
        for idx, part in enumerate(parts):
            if part.get("type") == "image_url" and to_evict > 0:
                parts[idx] = {"type": "text", "text": "[screenshot evicted]"}
                to_evict -= 1
    return keep_images


def build_base_payload(args: argparse.Namespace, model: str, messages: list[dict]) -> dict:
    return {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": args.max_tokens,
        "temperature": args.temperature if args.temperature is not None else (0.8 if args.think else 0.0),
        "chat_template_kwargs": {"enable_thinking": args.think},
    }


def build_payload(args: argparse.Namespace, model: str, uri: str, label: str, tools: list[dict]) -> dict:
    image_part = {"type": "image_url", "image_url": {"url": uri}}
    if args.mode == "ground":
        prompt = (
            "Localize an element on the GUI image according to the provided target "
            "and output a click position.\n"
            f" * You must output a valid JSON following the format: {json.dumps(XY_SCHEMA)}\n"
            f" Your target is:\nthe '{label}' button"
        )
        messages = [{"role": "user", "content": [image_part, {"type": "text", "text": prompt}]}]
        payload = build_base_payload(args, model, messages)
        payload["structured_outputs"] = {"json": XY_SCHEMA}
        return payload

    messages = [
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
    payload = build_base_payload(args, model, messages)
    payload["tools"] = tools
    payload["tool_choice"] = args.tool_choice
    return payload


def stream_chat(conn: http.client.HTTPConnection, path: str, api_key: str, payload: dict) -> dict:
    """Send one streaming chat request and time it.

    ttft_ms is the time to the first streamed piece of output of any kind
    (reasoning, text or tool call); total_ms is the time until the stream ends.
    """
    body = json.dumps(payload).encode()
    t0 = time.perf_counter()
    conn.request("POST", path, body, {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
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
                slot = tool_calls.setdefault(
                    tc.get("index", 0),
                    {"id": tc.get("id") or f"call_{tc.get('index', 0)}", "name": "", "arguments": ""},
                )
                fn = tc.get("function") or {}
                slot["name"] += fn.get("name") or ""
                arg = fn.get("arguments")
                if isinstance(arg, str):
                    slot["arguments"] += arg
                elif arg is not None:
                    slot["arguments"] = json.dumps(arg)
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


def make_row(
    seed: int,
    label: str,
    encode_ms: float,
    result: dict,
    hit: bool,
    click: tuple[int, int] | None,
    extra: dict | None = None,
) -> dict:
    ttft_ms = result["ttft_ms"]
    total_ms = result["total_ms"]
    out_tok = result["completion_tokens"]
    decode_tok_s = None
    if out_tok and ttft_ms is not None and total_ms > ttft_ms:
        decode_tok_s = round(out_tok / ((total_ms - ttft_ms) / 1000), 1)
    row = {
        "seed": seed,
        "label": label,
        "encode_ms": round(encode_ms, 1),
        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
        "total_ms": round(total_ms, 1),
        "decode_tok_s": decode_tok_s,
        "prompt_tokens": result["prompt_tokens"],
        "completion_tokens": out_tok,
        "cached_tokens": result["cached_tokens"],
        "reasoning_chars": result["reasoning_chars"],
        "click": click,
        "hit": hit,
    }
    if extra:
        row.update(extra)
    if not click:  # keep what the model said, to see why there was no click
        row["raw"] = {"content": result["content"][:300], "tool_calls": result["tool_calls"]}
    return row


def open_connection(base_url: str) -> tuple[http.client.HTTPConnection, str]:
    url = urlparse(base_url)
    if url.scheme == "https":
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(url.hostname, url.port or 443, timeout=300)
    else:
        conn = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=300)
    return conn, url.path.rstrip("/")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8021/v1")
    ap.add_argument("--api-key", default=os.environ.get("OPENSKYDIVE_API_KEY", "local"))
    ap.add_argument("--model", help="served model name; default: the first one the server lists")
    ap.add_argument("--mode", choices=["ground", "step", "loop"], default="ground")
    ap.add_argument("--think", action="store_true", help="leave the model's reasoning on")
    ap.add_argument("--tool-choice", default="required", choices=["required", "auto"], help="step/loop modes")
    ap.add_argument("--compact-tools", action="store_true", help="omit element description from pointer tools")
    ap.add_argument("--turns", type=int, default=6, help="turns per episode in loop mode")
    ap.add_argument("--keep-images", type=int, default=2, help="images kept after eviction in loop mode")
    ap.add_argument("--max-images", type=int, default=5, help="eviction watermark in loop mode")
    ap.add_argument("--screen", default="1920x1080", help="size of the simulated desktop")
    ap.add_argument("--send", help="size sent to the model (the screen is downscaled); default: same as --screen")
    ap.add_argument("--format", default="png", choices=["png", "jpeg"])
    ap.add_argument("--n", type=int, default=40, help="measured requests (or episodes in loop mode)")
    ap.add_argument("--warmup", type=int, default=3, help="requests (or episodes) thrown away first")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, help="default: 0.0 without --think, 0.8 with it")
    ap.add_argument("--tag", default="", help="free text stored with the result, such as 'shared GPU'")
    ap.add_argument("--out", default=str(Path(__file__).parent / "results"))
    args = ap.parse_args()

    screen = parse_size(args.screen)
    send = parse_size(args.send) if args.send else screen
    conn, base_path = open_connection(args.base_url)

    model = args.model
    if not model:
        conn.request("GET", base_path + "/models", headers={"Authorization": f"Bearer {args.api_key}"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} on /models: {resp.read()[:400].decode(errors='replace')}")
        model = json.loads(resp.read())["data"][0]["id"]
    chat_path = base_path + "/chat/completions"
    tools = make_tools(args.compact_tools)

    gpu_before = gpu_state()
    rows = []
    for i in range(-args.warmup, args.n):
        if args.mode == "loop":
            messages: list[dict] = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Click each target button shown in the latest observation."},
            ]
            for turn in range(args.turns):
                seed = 10_000 + i * 100 + turn
                scene = make_scene(seed=seed, width=screen[0], height=screen[1])
                frame = scene.image if send == screen else scene.image.resize(send, Image.LANCZOS)
                uri, encode_ms = encode_frame(frame, args.format)
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"<observation>\nNext target: click '{scene.label}'.\n"},
                            {"type": "image_url", "image_url": {"url": uri}},
                            {"type": "text", "text": "\n</observation>"},
                        ],
                    }
                )
                images_in_prompt = evict_images_batched(messages, args.max_images, args.keep_images)
                payload = build_base_payload(args, model, messages)
                payload["tools"] = tools
                payload["tool_choice"] = args.tool_choice
                result = stream_chat(conn, chat_path, args.api_key, payload)

                if result["tool_calls"]:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": result["content"],
                            "tool_calls": [
                                {
                                    "id": tc["id"],
                                    "type": "function",
                                    "function": {"name": tc["name"], "arguments": tc["arguments"]},
                                }
                                for tc in result["tool_calls"]
                            ],
                        }
                    )
                    for tc in result["tool_calls"]:
                        messages.append({"role": "tool", "tool_call_id": tc["id"], "content": "done"})
                else:
                    messages.append({"role": "assistant", "content": result["content"]})

                if i < 0:
                    continue
                click = extract_click("step", result)
                hit = False
                if click:
                    px, py = click[0] / 1000 * screen[0], click[1] / 1000 * screen[1]
                    x0, y0, x1, y1 = scene.box
                    hit = x0 <= px <= x1 and y0 <= py <= y1
                rows.append(
                    make_row(
                        seed,
                        scene.label,
                        encode_ms,
                        result,
                        hit,
                        click,
                        extra={"episode": i, "turn": turn + 1, "images_in_prompt": images_in_prompt},
                    )
                )
        else:
            seed = 10_000 + i
            scene = make_scene(seed=seed, width=screen[0], height=screen[1])
            frame = scene.image if send == screen else scene.image.resize(send, Image.LANCZOS)
            uri, encode_ms = encode_frame(frame, args.format)
            result = stream_chat(conn, chat_path, args.api_key, build_payload(args, model, uri, scene.label, tools))
            if i < 0:
                continue  # warm-up
            click = extract_click(args.mode, result)
            hit = False
            if click:
                px, py = click[0] / 1000 * screen[0], click[1] / 1000 * screen[1]
                x0, y0, x1, y1 = scene.box
                hit = x0 <= px <= x1 and y0 <= py <= y1
            rows.append(make_row(seed, scene.label, encode_ms, result, hit, click))

    totals = [r["total_ms"] for r in rows]
    ttfts = [r["ttft_ms"] for r in rows if r["ttft_ms"] is not None]
    encodes = [r["encode_ms"] for r in rows]
    decode_rates = [r["decode_tok_s"] for r in rows if r["decode_tok_s"] is not None]
    out_tokens = [r["completion_tokens"] for r in rows if r["completion_tokens"] is not None]
    in_tokens = [r["prompt_tokens"] for r in rows if r["prompt_tokens"] is not None]
    cached_tokens = [r["cached_tokens"] for r in rows if r["cached_tokens"] is not None]
    summary = {
        "n": len(rows),
        "hit_rate": round(sum(r["hit"] for r in rows) / len(rows), 3) if rows else None,
        "no_click": sum(1 for r in rows if not r["click"]),
        "total_ms_p50": pct(totals, 50),
        "total_ms_p90": pct(totals, 90),
        "ttft_ms_p50": pct(ttfts, 50),
        "encode_ms_p50": pct(encodes, 50),
        "see_to_click_ms_p50": round(pct(totals, 50) + pct(encodes, 50), 1) if rows else None,
        "decode_tok_s_p50": pct(decode_rates, 50),
        "prompt_tokens_mean": round(statistics.mean(in_tokens)) if in_tokens else None,
        "cached_tokens_mean": round(statistics.mean(cached_tokens)) if cached_tokens else None,
        "completion_tokens_mean": round(statistics.mean(out_tokens), 1) if out_tokens else None,
    }
    config = {
        "model": model,
        "mode": args.mode,
        "think": args.think,
        "tool_choice": args.tool_choice if args.mode != "ground" else None,
        "compact_tools": args.compact_tools if args.mode != "ground" else None,
        "turns": args.turns if args.mode == "loop" else None,
        "keep_images": args.keep_images if args.mode == "loop" else None,
        "max_images": args.max_images if args.mode == "loop" else None,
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
    if args.mode == "ground":
        mode = "ground"
    else:
        mode = f"{args.mode}-{args.tool_choice}"
    name = f"{model.replace('/', '_')}_{mode}_{think}_{send[0]}x{send[1]}_{args.format}.json"
    (out_dir / name).write_text(json.dumps({"config": config, "summary": summary, "rows": rows}, indent=1))

    print(json.dumps({"config": config, "summary": summary}, indent=1))
    print(f"saved {out_dir / name}")


if __name__ == "__main__":
    main()
