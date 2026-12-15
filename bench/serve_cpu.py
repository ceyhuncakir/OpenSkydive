# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "torchvision", "transformers>=5", "pillow>=10.1"]
# ///
"""Serve a Holo model on the CPU, for bench/latency.py when no GPU is free.

This is for checking that the model, the prompts and the scoring work. It is slow
(the 0.8B model needs 10 to 20 seconds per request on a desktop CPU), so its
timings say nothing about the speed of a real setup.

It speaks just enough of the OpenAI chat API for the speed test and the harness:
one request at a time, images as data URIs, tools with history, streaming or not,
and the reasoning switch. Decoding is greedy,
so the temperature is ignored, and the output is not constrained to a schema.

Usage:
  uv run bench/serve_cpu.py                                   # Holo3.1 0.8B on port 8022
  uv run bench/serve_cpu.py --model Hcompany/Holo-3.1-4B --port 8022 --threads 12

Then:
  uv run bench/latency.py --base-url http://127.0.0.1:8022/v1 --mode ground --send 1280x720 --n 5 --warmup 0
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # never touch the GPU; must be set before torch loads

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402


def to_hf_messages(messages: list[dict]) -> list[dict]:
    """Turn OpenAI-style messages into the form the processor's chat template takes."""
    out = []
    for m in messages:
        content = m.get("content")
        if not content:
            parts = []
        elif isinstance(content, str):
            parts = [{"type": "text", "text": content}]
        else:
            parts = []
            for p in content:
                if p["type"] == "image_url":
                    b64 = p["image_url"]["url"].split(",", 1)[1]
                    parts.append({"type": "image", "image": Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")})
                else:
                    parts.append({"type": "text", "text": p["text"]})
        message = {"role": m["role"], "content": parts}
        if m.get("tool_calls"):
            # Earlier tool calls of the assistant; the template wants their arguments as a mapping.
            message["tool_calls"] = []
            for call in m["tool_calls"]:
                arguments = call["function"]["arguments"]
                if isinstance(arguments, str):
                    arguments = json.loads(arguments or "{}")
                message["tool_calls"].append(
                    {"type": "function", "function": {"name": call["function"]["name"], "arguments": arguments}}
                )
        out.append(message)
    return out


def parse_tool_calls(text: str, tools: list[dict] | None) -> list[dict]:
    """Read the model's native <tool_call><function=...><parameter=...> blocks."""
    types = {
        t["function"]["name"]: {k: v.get("type") for k, v in t["function"]["parameters"]["properties"].items()}
        for t in tools or []
    }
    calls = []
    for name, body in re.findall(r"<tool_call>\s*<function=([\w-]+)>(.*?)</function>\s*</tool_call>", text, re.S):
        args: dict = {}
        for key, value in re.findall(r"<parameter=([\w-]+)>\n?(.*?)\n?</parameter>", body, re.S):
            value = value.strip()
            if types.get(name, {}).get(key) == "integer":
                try:
                    value = int(float(value))
                except ValueError:
                    pass
            args[key] = value
        calls.append({"name": name, "arguments": json.dumps(args)})
    return calls


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Hcompany/Holo-3.1-0.8B")
    ap.add_argument("--port", type=int, default=8022)
    ap.add_argument("--threads", type=int, help="CPU threads; default: PyTorch's choice")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    processor = AutoProcessor.from_pretrained(args.model)
    # float32: checkpoints are stored in 16-bit floats, which are slow on a CPU.
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.float32).eval()
    tokenizer = processor.tokenizer
    stop_ids = [tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id]
    name = args.model.split("/")[-1].lower() + "-cpu"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):  # /v1/models and health checks
            body = json.dumps({"data": [{"id": name}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):  # /v1/chat/completions
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            think = (req.get("chat_template_kwargs") or {}).get("enable_thinking", True)
            inputs = processor.apply_chat_template(
                to_hf_messages(req["messages"]),
                tools=req.get("tools"),
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=think,
            )
            n_in = inputs["input_ids"].shape[1]
            t0 = time.time()
            with torch.inference_mode():
                out = model.generate(
                    **inputs, max_new_tokens=req.get("max_tokens", 256), do_sample=False, eos_token_id=stop_ids
                )
            new = out[0][n_in:]
            text = processor.decode(new, skip_special_tokens=False)
            text = text.split("<|im_end|>")[0].replace("<|endoftext|>", "")
            print(f"in={n_in} out={len(new)} {time.time() - t0:.1f}s  {text[:120]!r}", flush=True)

            reasoning = ""
            if "</think>" in text:
                reasoning, text = text.split("</think>", 1)
                reasoning = reasoning.replace("<think>", "").strip()
            calls = parse_tool_calls(text, req.get("tools"))
            message: dict = {"role": "assistant"}
            if reasoning:
                message["reasoning"] = reasoning
            if calls:
                # What the model wrote before its tool call is its note for the next step.
                message["content"] = text.split("<tool_call>", 1)[0].strip()
                message["tool_calls"] = [
                    {"index": i, "id": f"call_{i}", "type": "function", "function": c} for i, c in enumerate(calls)
                ]
            else:
                message["content"] = text.strip()
            usage = {"prompt_tokens": n_in, "completion_tokens": len(new)}

            if not req.get("stream"):
                body = json.dumps({"choices": [{"index": 0, "message": message}], "usage": usage}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            for chunk in ({"choices": [{"index": 0, "delta": message}]}, {"choices": [], "usage": usage}):
                self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    print(f"serving {name} on http://127.0.0.1:{args.port}/v1", flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
