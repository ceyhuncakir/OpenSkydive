#!/usr/bin/env python3
"""OpenSkydive long-horizon adapter compatible with xlang-ai/OSWorld-V2 (`predict(instruction, obs)`).

Combines:
- Semantic `execute_plan` batching + optional `run_shell` execution
- Fast single-shot visual grounder (XY_SCHEMA) with planner fallback
- Bounded working memory + action ledger injected in the newest `<observation>`
- Batched screenshot eviction (`max_images`, `keep_images`) preserving KV prefix caches

Self-test:
  python3 bench/osworld_agent.py --self-test
  python3 bench/osworld_agent.py --self-test --probe-live
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import struct
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Callable

try:
    from PIL import Image  # type: ignore
except Exception:  # noqa: BLE001
    Image = None  # type: ignore

MODIFIER_MAP = {
    "ctrl": "ctrl",
    "control": "ctrl",
    "shift": "shift",
    "alt": "alt",
    "option": "alt",
    "super": "win",
    "meta": "win",
    "win": "win",
    "windows": "win",
    "cmd": "win",
    "command": "win",
}

XY_SCHEMA = {"type": "object", "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}}, "required": ["x", "y"]}

SYSTEM_PROMPT_GUI = (
    "You control a desktop computer for the user. Look at the latest screenshot and call execute_plan "
    "with a JSON array of consecutive steps to run on the current screen. Describe each target by visible "
    "label or role — do not guess pixel coordinates. Step forms:\n"
    '- {"action":"click","target":"Save button"}\n'
    '- {"action":"double_click","target":"report.pdf"}\n'
    '- {"action":"right_click","target":"Click pad"}\n'
    '- {"action":"type_text","target":"Name text field","text":"Ada","press_enter":true}\n'
    '- {"action":"press_key","key":"ctrl+s"}\n'
    '- {"action":"scroll","target":"item list","direction":"down"}\n'
    '- {"action":"wait","seconds":1}\n'
    "Optionally pass `memory` with done steps, key extracted facts, and remaining sub-goals. "
    "Before calling answer, verify that every requirement of the user's task is actually saved and satisfied "
    "on disk or on screen. Call answer as soon as the task is done or cannot be done."
)

SYSTEM_PROMPT_HYBRID = (
    "You control a Linux desktop for the user. You have two action tools:\n"
    "1) run_shell: prefer this for file/folder work, reading/editing text/CSV/JSON, running Python, "
    "or checking system state.\n"
    "2) execute_plan: use this for GUI interactions with a JSON array of consecutive steps:\n"
    '- {"action":"click","target":"Save button"}\n'
    '- {"action":"double_click","target":"report.pdf"}\n'
    '- {"action":"right_click","target":"Click pad"}\n'
    '- {"action":"type_text","target":"Name text field","text":"Ada","press_enter":true}\n'
    '- {"action":"press_key","key":"ctrl+s"}\n'
    '- {"action":"scroll","target":"item list","direction":"down"}\n'
    '- {"action":"wait","seconds":1}\n'
    "On multi-step tasks, pass a concise `memory` summary of done steps, key extracted facts, and "
    "remaining sub-goals so nothing is forgotten when old screenshots are evicted. "
    "Before calling answer, verify that every requirement of the user's task is actually saved and satisfied "
    "on disk or on screen. Call answer when done."
)


def png_dimensions(png_bytes: bytes) -> tuple[int, int]:
    if len(png_bytes) >= 24 and png_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", png_bytes[16:24])
    return (1920, 1080)


def encode_observation_uri(png_bytes: bytes, send_width: int = 1280) -> tuple[str, tuple[int, int]]:
    orig_size = png_dimensions(png_bytes)
    raw = png_bytes
    if Image is not None and send_width > 0:
        img = Image.open(io.BytesIO(png_bytes))
        orig_size = img.size
        if img.width > send_width:
            new_h = max(1, round(img.height * send_width / img.width))
            img = img.resize((send_width, new_h), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            img.save(buf, format="PNG", compress_level=1)
            raw = buf.getvalue()
    uri = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
    return uri, orig_size


def semantic_tools(allow_shell: bool = True) -> list[dict[str, Any]]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "execute_plan",
                "description": "Execute a sequence of GUI desktop actions in order",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "steps": {
                            "type": "array",
                            "description": "Ordered JSON array of action objects to execute before the next screenshot",
                            "items": {"type": "object"},
                        },
                        "memory": {
                            "type": "string",
                            "description": "Optional compact working memory: done items, key facts, remaining sub-goals",
                        },
                    },
                    "required": ["steps"],
                },
            },
        }
    ]
    if allow_shell:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "run_shell",
                    "description": "Run a bash command on the desktop for file/data work or state checks",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string", "description": "Bash command to execute"},
                            "memory": {
                                "type": "string",
                                "description": "Optional compact working memory: done items, key facts, remaining sub-goals",
                            },
                        },
                        "required": ["command"],
                    },
                },
            }
        )
    tools.append(
        {
            "type": "function",
            "function": {
                "name": "answer",
                "description": "Provide a final answer when the task is done or cannot be done",
                "parameters": {
                    "type": "object",
                    "properties": {"content": {"type": "string", "description": "The answer content"}},
                    "required": ["content"],
                },
            },
        }
    )
    return tools


def extract_steps_array(val: Any) -> list[dict[str, Any]]:
    if isinstance(val, list):
        return val
    if isinstance(val, dict):
        if "steps" in val:
            return extract_steps_array(val["steps"])
        if any(k in val for k in ("action", "op", "tool", "type")):
            return [val]
        raise ValueError("execute_plan: object missing 'steps' or 'action'")
    if isinstance(val, str):
        trimmed = val.strip()
        if trimmed.startswith("```"):
            trimmed = trimmed.split("\n", 1)[1] if "\n" in trimmed else trimmed[3:]
            if trimmed.endswith("```"):
                trimmed = trimmed[:-3]
            trimmed = trimmed.strip()
        try:
            return extract_steps_array(json.loads(trimmed))
        except Exception:  # noqa: BLE001
            pass
        try:
            arr = json.loads(f"[{trimmed}]")
            if isinstance(arr, list):
                return arr
        except Exception:  # noqa: BLE001
            pass
        s_idx, e_idx = trimmed.find("["), trimmed.rfind("]")
        if 0 <= s_idx < e_idx:
            return extract_steps_array(json.loads(trimmed[s_idx : e_idx + 1]))
        raise ValueError("execute_plan: invalid JSON string in 'steps'")
    raise ValueError("execute_plan: 'steps' must be an array")


def normalize_press_key(step: dict[str, Any]) -> str:
    raw = str(step.get("key") or "").strip()
    if not raw and isinstance(step.get("keys"), list):
        raw = "+".join(str(x).strip() for x in step["keys"] if str(x).strip())
    if not raw:
        raise ValueError("press_key: missing key")
    mods: list[str] = []
    if isinstance(step.get("states"), dict):
        for k, v in step["states"].items():
            if v is True or str(v).strip().lower() == "true":
                mods.append(str(k).strip())
    if isinstance(step.get("modifiers"), list):
        mods.extend(str(m).strip() for m in step["modifiers"] if str(m).strip())
    parts = [p.strip() for p in raw.split("+") if p.strip()]
    merged = [m for m in mods if m.lower() not in {p.lower() for p in parts}] + parts
    return "+".join(merged)


def parse_call(name: str, args: dict[str, Any], allow_shell: bool) -> tuple[list[dict[str, Any]], str | None]:
    mem = str(args["memory"]).strip() if isinstance(args.get("memory"), str) and args["memory"].strip() else None
    if name == "answer":
        content = str(args.get("content") or args.get("text") or "").strip()
        return [{"action": "answer", "content": content}], mem
    if name == "run_shell":
        if not allow_shell:
            raise ValueError("run_shell is disabled")
        cmd = str(args.get("command") or args.get("cmd") or "").strip()
        if not cmd:
            raise ValueError("run_shell: command cannot be empty")
        return [{"action": "run_shell", "command": cmd}], mem
    if name != "execute_plan":
        step = dict(args)
        step["action"] = name
        return [step], mem

    steps = extract_steps_array(args.get("steps"))
    if not steps:
        raise ValueError("execute_plan: steps cannot be empty")
    parsed: list[dict[str, Any]] = []
    for raw_step in steps:
        if not isinstance(raw_step, dict):
            raise ValueError("step must be a JSON object")
        act = next((str(raw_step[k]).strip() for k in ("action", "op", "tool", "type") if raw_step.get(k)), "")
        if not act:
            raise ValueError("step missing 'action'")
        if act == "run_shell" and not allow_shell:
            raise ValueError("run_shell is disabled")
        if act == "press_key":
            key = normalize_press_key(raw_step)
            if parsed and parsed[-1]["action"] == "press_key":
                prev_parts = [p.strip().lower() for p in parsed[-1]["key"].split("+") if p.strip()]
                if prev_parts and all(p in MODIFIER_MAP for p in prev_parts):
                    parsed[-1]["key"] = f"{parsed[-1]['key']}+{key}"
                    continue
            parsed.append({"action": "press_key", "key": key})
            continue
        item = dict(raw_step)
        item["action"] = act
        if act == "type_text" and not item.get("target"):
            if not (parsed and parsed[-1]["action"] in ("click", "double_click", "right_click")):
                raise ValueError("type_text: missing 'target'")
        elif act in ("click", "double_click", "right_click", "scroll") and not str(item.get("target") or "").strip():
            raise ValueError(f"{act}: missing 'target'")
        parsed.append(item)
    return parsed, mem


class WorkingMemory:
    def __init__(self, reflect_every: int = 5) -> None:
        self.note: str = ""
        self.facts: deque[str] = deque(maxlen=6)
        self.ledger: deque[str] = deque(maxlen=16)
        self.reflect_every = reflect_every
        self.last_reflection_step = 1

    def update_note(self, text: str | None) -> None:
        if text and text.strip():
            self.note = " ".join(text.split())[:1200]

    def record_step(self, step: int, summary: str) -> None:
        self.ledger.append(f"step {step}: {' '.join(summary.split())}"[:180])

    def record_fact(self, fact: str) -> None:
        line = " ".join(fact.split())[:180]
        if line and (not self.facts or self.facts[-1] != line):
            self.facts.append(line)

    def should_reflect(self, step: int, stuck: bool) -> bool:
        return step > 1 and (
            stuck or (self.reflect_every > 0 and (step - self.last_reflection_step) >= self.reflect_every)
        )

    def mark_reflected(self, step: int) -> None:
        self.last_reflection_step = step

    def render_prefix(self, step: int, reflect_due: bool) -> str:
        if not self.note and not self.facts and not self.ledger and not reflect_due:
            return ""
        parts = ["<working_memory>"]
        if self.note:
            parts.append(f"notes: {self.note}")
        if self.facts:
            parts.append("facts:\n" + "\n".join(f"- {f}" for f in self.facts))
        if self.ledger:
            parts.append("recent_steps:\n" + "\n".join(f"- {l}" for l in self.ledger))
        if reflect_due:
            parts.append(
                f"[Checkpoint — step {step}]: Verify actual state against the goal, update `memory`, "
                "and switch strategy if repeating."
            )
        parts.append("</working_memory>\n")
        return "\n".join(parts)


def evict_images_batched(messages: list[dict[str, Any]], max_images: int, keep_images: int) -> None:
    max_images = max(max_images, keep_images)
    total = sum(
        1
        for m in messages
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if p.get("type") == "image_url"
    )
    if total <= max_images:
        return
    to_evict = total - keep_images
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for idx, p in enumerate(content):
            if p.get("type") == "image_url" and to_evict > 0:
                content[idx] = {"type": "text", "text": "[screenshot evicted]"}
                to_evict -= 1


def compact_old_tool_outputs(messages: list[dict[str, Any]], keep_recent: int = 4, max_chars: int = 2500) -> None:
    tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    cutoff = max(0, len(tool_indices) - keep_recent)
    for pos, idx in enumerate(tool_indices):
        content = str(messages[idx].get("content") or "")
        if pos < cutoff and len(content) > 240:
            messages[idx]["content"] = content[:200] + "\n...[compacted]"
        elif len(content) > max_chars:
            messages[idx]["content"] = content[:max_chars] + "\n...[truncated]"


def trim_history_exchanges(messages: list[dict[str, Any]], keep_exchanges: int = 6) -> None:
    """Keep initial instruction (index 0) and at most `keep_exchanges` newest user-rooted turns."""
    while True:
        user_starts = [i for i in range(1, len(messages)) if messages[i].get("role") == "user"]
        if len(user_starts) <= keep_exchanges:
            break
        del messages[user_starts[0] : user_starts[1]]


def emergency_compact_messages(messages: list[dict[str, Any]]) -> None:
    evict_images_batched(messages, 1, 1)
    compact_old_tool_outputs(messages, keep_recent=2, max_chars=1200)
    # Drop oldest complete user-rooted exchanges after index 0, keeping at least the newest 6 messages intact.
    while len(messages) > 8:
        user_starts = [i for i in range(1, len(messages)) if messages[i].get("role") == "user"]
        if len(user_starts) <= 2:
            break
        first, nxt = user_starts[0], user_starts[1]
        if len(messages) - (nxt - first) < 7:
            break
        del messages[first:nxt]


def _http_post_json(url: str, body: dict[str, Any], api_key: str | None = None, timeout: float = 120.0) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", "replace")[:400]
        raise RuntimeError(f"HTTP {exc.code}: {err_body}") from exc


def _first_model_name(base_url: str, api_key: str | None) -> str:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    req = urllib.request.Request(f"{base_url.rstrip('/')}/models", headers=headers)
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["data"][0]["id"]


def _parse_xy(content: str) -> tuple[float, float]:
    match = re.search(r"\{[^{}]*\}", content)
    if not match:
        raise ValueError(f"grounder did not return JSON: {content!r}")
    obj = json.loads(match.group(0))
    return float(obj["x"]), float(obj["y"])


class OpenSkydiveOSWorldAgent:
    """Drop-in OSWorld-V2 agent wrapping OpenSkydive's planner + grounder + memory + shell recipe."""

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:8021/v1",
        grounder_endpoint: str | None = "http://127.0.0.1:8023/v1",
        planner_model: str | None = None,
        grounder_model: str | None = None,
        api_key: str | None = None,
        grounder_api_key: str | None = None,
        allow_shell: bool = True,
        reflect_every: int = 5,
        max_images: int = 2,
        keep_images: int = 1,
        send_width: int = 1280,
        tool_choice: str = "required",
        shell_executor: Callable[[str], str] | None = None,
        obs_refresher: Callable[[], dict[str, Any]] | None = None,
        on_shell_step: Callable[[str, str], None] | None = None,
        shell_as_step: bool = False,
        max_inline_shells: int = 3,
        client_password: str | None = None,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.grounder_endpoint = grounder_endpoint.rstrip("/") if grounder_endpoint else None
        self.api_key = api_key or os.environ.get("OPENSKYDIVE_API_KEY")
        self.grounder_api_key = grounder_api_key or os.environ.get("OPENSKYDIVE_GROUNDER_API_KEY") or self.api_key
        self._planner_model = planner_model
        self._grounder_model = grounder_model
        self.allow_shell = allow_shell
        self.reflect_every = reflect_every
        self.max_images = max_images
        self.keep_images = keep_images
        self.send_width = send_width
        self.tool_choice = tool_choice
        self.shell_executor = shell_executor
        self.obs_refresher = obs_refresher
        self.on_shell_step = on_shell_step
        self.shell_as_step = shell_as_step
        self.max_inline_shells = max_inline_shells
        self.client_password = client_password
        self.reset()

    def reset(self, _logger: Any = None) -> None:
        self.messages: list[dict[str, Any]] = []
        self.memory = WorkingMemory(self.reflect_every)
        self.step_num = 0
        self.last_instruction: str | None = None
        self.pending_steps: deque[dict[str, Any]] = deque()
        self.active_tool_call_id: str | None = None
        self.active_call_results: list[str] = []
        self.consecutive_errors = 0
        self._inline_shell_count = 0

    def _planner_name(self) -> str:
        if not self._planner_model:
            self._planner_model = _first_model_name(self.endpoint, self.api_key)
        return self._planner_model

    def _grounder_name(self) -> str:
        assert self.grounder_endpoint
        if not self._grounder_model:
            self._grounder_model = _first_model_name(self.grounder_endpoint, self.grounder_api_key)
        return self._grounder_model

    def _ground(self, frame_uri: str, target: str) -> tuple[float, float]:
        ep = self.grounder_endpoint or self.endpoint
        model = self._grounder_name() if self.grounder_endpoint else self._planner_name()
        key = self.grounder_api_key if self.grounder_endpoint else self.api_key
        prompt = (
            "Localize an element on the GUI image according to the provided target "
            f"and output a click position.\n * You must output a valid JSON following the format: {json.dumps(XY_SCHEMA)}\n"
            f" Your target is:\n{target}"
        )
        body = {
            "model": model,
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": frame_uri}}, {"type": "text", "text": prompt}]}],
            "max_tokens": 32,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
            "structured_outputs": {"json": XY_SCHEMA},
        }
        try:
            resp = _http_post_json(f"{ep}/chat/completions", body, key)
        except Exception as exc:  # noqa: BLE001
            if "HTTP 500" in str(exc):
                time.sleep(0.2)
            else:
                body.pop("structured_outputs", None)
            resp = _http_post_json(f"{ep}/chat/completions", body, key)
        content = resp["choices"][0]["message"].get("content") or ""
        return _parse_xy(content)

    def _call_planner(self, think: bool) -> dict[str, Any]:
        sys_prompt = SYSTEM_PROMPT_HYBRID if self.allow_shell else SYSTEM_PROMPT_GUI
        if self.allow_shell and self.client_password:
            sys_prompt += f"\nGuest user is `user` (sudo password: `{self.client_password}`)."
        if not self.messages:
            raise RuntimeError("messages empty")
        tools = semantic_tools(self.allow_shell)
        for retry in range(3):
            body = {
                "model": self._planner_name(),
                "messages": [{"role": "system", "content": sys_prompt}, *self.messages],
                "tools": tools,
                "tool_choice": self.tool_choice,
                "max_tokens": 1024 if think else 512,
                "temperature": 0.8 if think else 0.0,
                "chat_template_kwargs": {"enable_thinking": think},
            }
            try:
                resp = _http_post_json(f"{self.endpoint}/chat/completions", body, self.api_key)
                return resp["choices"][0]["message"]
            except RuntimeError as exc:
                err_s = str(exc)
                if retry < 2 and "HTTP 400" in err_s:
                    emergency_compact_messages(self.messages)
                    continue
                if retry < 2 and "HTTP 500" in err_s:
                    time.sleep(0.3)
                    evict_images_batched(self.messages, 1, 1)
                    continue
                raise
        raise RuntimeError("planner retry exhausted")

    def _flush_active_tool_result(self) -> None:
        if self.active_tool_call_id is not None:
            content = "\n".join(self.active_call_results) or "done"
            self.messages.append({"role": "tool", "tool_call_id": self.active_tool_call_id, "content": content})
            self.active_tool_call_id = None
            self.active_call_results = []

    def _to_pyautogui(self, step: dict[str, Any], frame_uri: str, screen_w: int, screen_h: int) -> tuple[str, str]:
        act = step["action"]
        if act in ("click", "double_click", "right_click"):
            gx, gy = self._ground(frame_uri, step["target"])
            px, py = round(gx / 1000.0 * screen_w), round(gy / 1000.0 * screen_h)
            if act == "double_click":
                return f"pyautogui.doubleClick({px}, {py})", f"doubleClick ({px}, {py}) [{step['target']}]"
            if act == "right_click":
                return f"pyautogui.rightClick({px}, {py})", f"rightClick ({px}, {py}) [{step['target']}]"
            return f"pyautogui.click({px}, {py})", f"click ({px}, {py}) [{step['target']}]"
        if act == "type_text":
            text = str(step.get("text") or "")
            press_enter = str(step.get("press_enter")).lower() == "true" or step.get("press_enter") is True
            cmds = []
            if step.get("target"):
                gx, gy = self._ground(frame_uri, step["target"])
                px, py = round(gx / 1000.0 * screen_w), round(gy / 1000.0 * screen_h)
                cmds.append(f"pyautogui.click({px}, {py})")
            needs_paste = (not text.isascii()) or ("\n" in text) or ("\r" in text) or len(text) >= 24
            if needs_paste and text:
                cmds.append(f"import pyperclip; pyperclip.copy({text!r}); pyautogui.hotkey('ctrl', 'v')")
            else:
                cmds.append(f"pyautogui.write({text!r}, interval=0.01)")
            if press_enter:
                cmds.append("pyautogui.press('enter')")
            return "; ".join(cmds), f"type {text!r}"
        if act == "press_key":
            parts = [MODIFIER_MAP.get(p.strip().lower(), p.strip().lower()) for p in step["key"].split("+") if p.strip()]
            if len(parts) == 1:
                return f"pyautogui.press({parts[0]!r})", f"press {parts[0]}"
            args_str = ", ".join(repr(p) for p in parts)
            return f"pyautogui.hotkey({args_str})", f"hotkey {step['key']}"
        if act == "scroll":
            gx, gy = self._ground(frame_uri, step["target"])
            px, py = round(gx / 1000.0 * screen_w), round(gy / 1000.0 * screen_h)
            amount = 3 if step.get("direction") == "up" else -3
            return f"pyautogui.scroll({amount}, x={px}, y={py})", f"scroll {step.get('direction')} ({px}, {py})"
        if act == "wait":
            secs = min(10.0, max(0.0, float(step.get("seconds", 1.0))))
            return f"import time; time.sleep({secs:.2f})", f"wait {secs:.1f}s"
        if act == "run_shell":
            cmd = step["command"]
            return f"import subprocess; subprocess.run(['bash', '-lc', {cmd!r}], check=False)", f"run_shell({cmd[:40]})"
        raise ValueError(f"unsupported step action {act!r}")

    def _record_tool_error(self, call_id: str, calls: list[dict[str, Any]], exc: Exception) -> None:
        self.consecutive_errors += 1
        self.pending_steps.clear()
        self.active_tool_call_id = None
        self.active_call_results = []
        msg = f"error: {exc}"
        self.memory.record_step(self.step_num, msg)
        self.messages.append({"role": "tool", "tool_call_id": call_id, "content": msg})
        for rem in calls[1:]:
            self.messages.append({"role": "tool", "tool_call_id": rem["id"], "content": "skipped"})

    def predict(self, instruction: str, obs: dict[str, Any]) -> tuple[str, list[str]]:
        screenshot: bytes = obs["screenshot"]
        frame_uri, (screen_w, screen_h) = encode_observation_uri(screenshot, self.send_width)

        # If a queued execute_plan batch still has steps remaining, execute the next step on the fresh screenshot.
        if self.pending_steps:
            nxt = self.pending_steps.popleft()
            if nxt["action"] == "answer":
                self._flush_active_tool_result()
                return nxt.get("content", "DONE"), ["DONE"]
            try:
                py_cmd, desc = self._to_pyautogui(nxt, frame_uri, screen_w, screen_h)
                self.consecutive_errors = 0
                self.memory.record_step(self.step_num, desc)
                self.active_call_results.append(f"done: {desc}")
                if not self.pending_steps:
                    self._flush_active_tool_result()
                return desc, [py_cmd]
            except Exception as exc:  # noqa: BLE001
                self.consecutive_errors += 1
                self.pending_steps.clear()
                self.active_call_results.append(f"failed: {exc}")
                self._flush_active_tool_result()
                # Fall through to re-plan immediately on the same observation.

        self._flush_active_tool_result()
        self.step_num += 1
        if instruction != self.last_instruction:
            self.messages.append({"role": "user", "content": instruction})
            self.last_instruction = instruction

        stuck = self.consecutive_errors >= 2
        reflect_due = self.memory.should_reflect(self.step_num, stuck)
        prefix = self.memory.render_prefix(self.step_num, reflect_due)
        user_resp = str(obs.get("user_response") or "").strip()
        user_resp_block = f"User reply: {user_resp}\n" if user_resp else ""
        self.messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"{user_resp_block}{prefix}<observation>\n"},
                    {"type": "image_url", "image_url": {"url": frame_uri}},
                    {"type": "text", "text": "\n</observation>"},
                ],
            }
        )
        evict_images_batched(self.messages, self.max_images, self.keep_images)
        compact_old_tool_outputs(self.messages)
        trim_history_exchanges(self.messages, keep_exchanges=6)
        if reflect_due:
            self.memory.mark_reflected(self.step_num)

        think = stuck or reflect_due
        for attempt in range(2):
            msg = self._call_planner(think or attempt > 0)
            calls = msg.get("tool_calls") or []
            if not calls and not think and attempt == 0:
                continue

            self.messages.append(
                {
                    "role": "assistant",
                    "content": msg.get("content") or "",
                    **({"tool_calls": calls} if calls else {}),
                }
            )
            if not calls:
                self._inline_shell_count = 0
                return msg.get("content") or "DONE", ["DONE"]

            call = calls[0]
            call_id = call["id"]
            fn_name = call["function"]["name"]
            raw_args = call["function"]["arguments"]
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                if not isinstance(args, dict):
                    raise ValueError("tool arguments must be a JSON object")
                steps, mem = parse_call(fn_name, args, self.allow_shell)
            except Exception as exc:  # noqa: BLE001
                self._record_tool_error(call_id, calls, exc)
                if attempt == 0:
                    continue
                self._inline_shell_count = 0
                return f"error recovery: {exc}", ["import time; time.sleep(0.50)"]

            self.memory.update_note(mem)

            if steps[0]["action"] == "run_shell" and self.shell_executor is not None:
                cmd = steps[0]["command"]
                out = self.shell_executor(cmd)
                if self.on_shell_step is not None:
                    self.on_shell_step(cmd, out)
                clipped = out[:3000] + ("\n...[truncated]" if len(out) > 3000 else "")
                self.consecutive_errors = 0
                self.memory.record_step(self.step_num, f"run_shell -> {clipped[:40]}")
                self.memory.record_fact(clipped)
                self.messages.append({"role": "tool", "tool_call_id": call_id, "content": clipped})
                for rem in calls[1:]:
                    self.messages.append({"role": "tool", "tool_call_id": rem["id"], "content": "skipped"})
                self._inline_shell_count += 1
                if self.shell_as_step or self._inline_shell_count >= self.max_inline_shells:
                    self._inline_shell_count = 0
                    return f"run_shell: {cmd}", ["import time; time.sleep(0.10)"]
                next_obs = self.obs_refresher() if self.obs_refresher is not None else obs
                return self.predict(instruction, next_obs)

            self._inline_shell_count = 0
            if steps[0]["action"] == "answer":
                return steps[0].get("content", "DONE"), ["DONE"]

            try:
                py_cmd, desc = self._to_pyautogui(steps[0], frame_uri, screen_w, screen_h)
            except Exception as exc:  # noqa: BLE001
                self._record_tool_error(call_id, calls, exc)
                if attempt == 0:
                    continue
                return f"error recovery: {exc}", ["import time; time.sleep(0.50)"]

            self.active_tool_call_id = call_id
            self.active_call_results = []
            self.pending_steps.extend(steps[1:])
            for rem in calls[1:]:
                self.messages.append({"role": "tool", "tool_call_id": rem["id"], "content": "skipped: batch executed first call"})

            self.consecutive_errors = 0
            self.memory.record_step(self.step_num, desc)
            self.active_call_results.append(f"done: {desc}")
            if not self.pending_steps:
                self._flush_active_tool_result()
            return desc, [py_cmd]

        return "error recovery", ["import time; time.sleep(0.50)"]


def _run_self_test(probe_live: bool) -> None:
    png_1x1 = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4//8/AAX+Av4N70a4AAAAAElFTkSuQmCC")
    turn_log: list[dict[str, Any]] = []

    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            body = json.dumps({"data": [{"id": "mock-model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            last_text = str(req["messages"][-1])
            if "Localize an element on the GUI image" in last_text:
                reply = {"choices": [{"message": {"content": '{"x": 500, "y": 250}'}}]}
            else:
                turn = len(turn_log)
                turn_log.append(req)
                if turn == 0:
                    reply = {
                        "choices": [
                            {
                                "message": {
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_0",
                                            "type": "function",
                                            "function": {
                                                "name": "run_shell",
                                                "arguments": json.dumps({"command": "echo 42", "memory": "read 42"}),
                                            },
                                        }
                                    ],
                                }
                            }
                        ]
                    }
                elif turn == 1:
                    reply = {
                        "choices": [
                            {
                                "message": {
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": "execute_plan",
                                                "arguments": json.dumps(
                                                    {
                                                        "memory": "entering 42 then clicking Save",
                                                        "steps": [
                                                            {"action": "click", "target": "Save"},
                                                            {"action": "press_key", "key": "Enter"},
                                                        ],
                                                    }
                                                ),
                                            },
                                        }
                                    ],
                                }
                            }
                        ]
                    }
                else:
                    reply = {
                        "choices": [
                            {
                                "message": {
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_2",
                                            "type": "function",
                                            "function": {"name": "answer", "arguments": json.dumps({"content": "All done"})},
                                        }
                                    ],
                                }
                            }
                        ]
                    }
            raw = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = HTTPServer(("127.0.0.1", 0), MockHandler)
    port = srv.server_port
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        shell_calls: list[str] = []
        agent = OpenSkydiveOSWorldAgent(
            endpoint=f"http://127.0.0.1:{port}/v1",
            grounder_endpoint=f"http://127.0.0.1:{port}/v1",
            reflect_every=2,
            max_images=2,
            keep_images=1,
            shell_executor=lambda c: (shell_calls.append(c), "shell (exit 0)\nstdout:\n42")[1],
        )
        obs = {"screenshot": png_1x1}
        _, a1 = agent.predict("Compute and click Save", obs)
        assert shell_calls == ["echo 42"], shell_calls
        assert a1 == ["pyautogui.click(0, 0)"] or "pyautogui.click(" in a1[0], a1
        _, a2 = agent.predict("Compute and click Save", obs)
        assert a2 == ["pyautogui.press('enter')"], a2
        resp, a3 = agent.predict("Compute and click Save", obs)
        assert a3 == ["DONE"] and resp == "All done", (resp, a3)
        # Verify working memory and reflection checkpoint reached the planner by step 3.
        turn2_str = json.dumps(turn_log[2]["messages"], ensure_ascii=False)
        assert "<working_memory>" in turn2_str and "[Checkpoint — step 3]" in turn2_str, turn2_str

        # Verify tool output compaction and emergency compaction preserve instruction & tool pairing.
        hist: list[dict[str, Any]] = [{"role": "user", "content": "goal"}]
        for idx in range(6):
            hist.append({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]})
            hist.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{idx}"}]})
            hist.append({"role": "tool", "tool_call_id": f"c{idx}", "content": "z" * 400})
        compact_old_tool_outputs(hist, keep_recent=2, max_chars=300)
        assert hist[3]["content"].endswith("...[compacted]")
        assert hist[-1]["content"].endswith("...[truncated]")
        emergency_compact_messages(hist)
        assert hist[0]["content"] == "goal" and len(hist) <= 8
        assert sum(1 for m in hist for p in (m.get("content") if isinstance(m.get("content"), list) else []) if p.get("type") == "image_url") == 1
        for i, m in enumerate(hist):
            if m.get("role") == "assistant" and m.get("tool_calls"):
                assert i + 1 < len(hist) and hist[i + 1].get("role") == "tool"
        hist2 = [{"role": "user", "content": "goal"}]
        for idx in range(8):
            hist2.extend([{"role": "user", "content": f"u{idx}"}, {"role": "assistant", "content": f"a{idx}"}])
        trim_history_exchanges(hist2, keep_exchanges=4)
        assert hist2[0]["content"] == "goal" and len(hist2) == 1 + 4 * 2
        print("PASS  mock OpenSkydiveOSWorldAgent (run_shell + queue + memory + reflection + compact + DONE)")
    finally:
        srv.shutdown()

    if probe_live:
        t0 = time.monotonic()
        live = OpenSkydiveOSWorldAgent(endpoint="http://127.0.0.1:8021/v1", grounder_endpoint="http://127.0.0.1:8023/v1")
        desc, acts = live.predict("Count lines in /etc/hosts with run_shell", {"screenshot": png_1x1})
        gx, gy = live._ground("data:image/png;base64," + base64.b64encode(png_1x1).decode(), "center")
        print(f"PASS  live 8021/8023 probe ({(time.monotonic()-t0)*1000:.0f} ms): {desc!r} -> {acts}, ground=({gx:.0f},{gy:.0f})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--probe-live", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        _run_self_test(args.probe_live)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
