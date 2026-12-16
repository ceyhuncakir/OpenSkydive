#!/usr/bin/env python3
"""Serve NeMo Parakeet TDT 0.6B v3 (INT8 ONNX) on CPU as an OpenAI-compatible
/v1/audio/transcriptions HTTP server (0 MiB VRAM).

Usage:
  python3 bench/serve_stt.py --port 8024
"""

from __future__ import annotations

import argparse
import email.parser
import email.policy
import io
import json
import os
import subprocess
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

DEFAULT_MODEL_DIR = Path.home() / ".local" / "share" / "rustle" / "models" / "nemo-parakeet-tdt-0.6b-v3"


class ParakeetTDT:
    def __init__(self, model_dir: Path, threads: int = 8) -> None:
        if not (model_dir / "encoder-model.int8.onnx").exists():
            raise FileNotFoundError(f"Parakeet INT8 ONNX files not found in {model_dir}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.pre = ort.InferenceSession(str(model_dir / "nemo128.onnx"), opts, providers=["CPUExecutionProvider"])
        self.enc = ort.InferenceSession(
            str(model_dir / "encoder-model.int8.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.dec = ort.InferenceSession(
            str(model_dir / "decoder_joint-model.int8.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.tokens: dict[int, str] = {}
        for line in (model_dir / "vocab.txt").read_text(encoding="utf-8").splitlines():
            tok, idx = line.rsplit(" ", 1)
            self.tokens[int(idx)] = tok
        self.blank_id = len(self.tokens) - 1
        self._lock = threading.Lock()

    def transcribe(self, samples: np.ndarray) -> tuple[str, float]:
        t0 = time.monotonic()
        if samples.size < 400:
            return "", 0.0
        audio = np.ascontiguousarray(samples, dtype=np.float32)[None, :]
        audio_len = np.array([audio.shape[1]], dtype=np.int64)
        with self._lock:
            feats, feats_len = self.pre.run(None, {"waveforms": audio, "waveforms_lens": audio_len})
            enc_out, enc_len = self.enc.run(None, {"audio_signal": feats, "length": feats_len})
            t_max = int(enc_len[0])
            s1 = np.zeros((2, 1, 640), dtype=np.float32)
            s2 = np.zeros((2, 1, 640), dtype=np.float32)
            target = np.array([[self.blank_id]], dtype=np.int32)
            tlen = np.array([1], dtype=np.int32)
            out_ids: list[int] = []
            t = 0
            syms_at_t = 0
            while t < t_max:
                frame = enc_out[:, :, t : t + 1]
                logits, _, ns1, ns2 = self.dec.run(
                    None,
                    {
                        "encoder_outputs": frame,
                        "targets": target,
                        "target_length": tlen,
                        "input_states_1": s1,
                        "input_states_2": s2,
                    },
                )
                vec = logits[0, 0, 0]
                tok_id = int(np.argmax(vec[: self.blank_id + 1]))
                dur = int(np.argmax(vec[self.blank_id + 1 :]))
                if tok_id != self.blank_id:
                    out_ids.append(tok_id)
                    s1, s2 = ns1, ns2
                    target[0, 0] = tok_id
                    syms_at_t += 1
                if dur > 0:
                    t += dur
                    syms_at_t = 0
                elif tok_id == self.blank_id or syms_at_t >= 10:
                    t += 1
                    syms_at_t = 0
        text = "".join(self.tokens[i] for i in out_ids).replace("\u2581", " ").strip()
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        return text, elapsed_ms


def decode_audio_to_f32(raw: bytes) -> np.ndarray:
    try:
        with wave.open(io.BytesIO(raw), "rb") as w:
            if w.getnchannels() == 1 and w.getsampwidth() == 2 and w.getframerate() == 16000:
                frames = w.readframes(w.getnframes())
                return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    except wave.Error:
        pass
    pcm = subprocess.check_output(
        ["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-ar", "16000", "-ac", "1", "-f", "s16le", "pipe:1"],
        input=raw,
    )
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def extract_audio_bytes(content_type: str, body: bytes) -> bytes:
    if content_type.lower().startswith("multipart/form-data"):
        header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
        msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(header + body)
        for part in msg.iter_parts():
            if part.get_param("name", header="content-disposition") == "file":
                payload = part.get_payload(decode=True)
                if payload is not None:
                    return payload
        raise ValueError("multipart request missing 'file' field")
    return body


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8024)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--model-dir", type=Path, default=Path(os.environ.get("OPENSKYDIVE_STT_MODEL_DIR", DEFAULT_MODEL_DIR)))
    args = ap.parse_args()

    t0 = time.monotonic()
    engine = ParakeetTDT(args.model_dir, threads=args.threads)
    print(f"loaded Parakeet TDT INT8 in {(time.monotonic() - t0) * 1000:.0f} ms from {args.model_dir}", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_json(200, {"status": "ok"})
                return
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [{"id": "parakeet-tdt-0.6b-v3", "object": "model"}],
                },
            )

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/audio/transcriptions":
                self._send_json(404, {"error": f"unknown path {self.path}"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                ctype = self.headers.get("Content-Type", "audio/wav")
                audio_bytes = extract_audio_bytes(ctype, body)
                samples = decode_audio_to_f32(audio_bytes)
                text, elapsed_ms = engine.transcribe(samples)
                print(
                    f"stt {samples.size / 16000:.2f}s audio -> {elapsed_ms:.0f} ms: {text!r}",
                    flush=True,
                )
                self._send_json(200, {"text": text, "elapsed_ms": round(elapsed_ms, 1)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(400, {"error": str(exc)})

    print(f"serving parakeet-tdt-0.6b-v3 on http://{args.host}:{args.port}/v1", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
