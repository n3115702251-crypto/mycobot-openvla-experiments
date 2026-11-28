"""Loopback-only policy inference with the calibration bound to its checkpoint."""
from __future__ import annotations

import argparse
import io
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from peft import PeftModel

from mycobot_dataset import ACTION_CONVENTION
from mycobot_history import SUPPORTED_VERSIONS
from mycobot_train import load_base, load_processor, prefix_ids


def serve(checkpoint: Path, port: int):
    saved = json.loads((checkpoint / "mycobot-policy.json").read_text())
    if saved["action_convention"] != ACTION_CONVENTION:
        raise ValueError("Checkpoint uses a different action convention")
    stats = saved["action_statistics"]
    key = saved["dataset_id"]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for OpenVLA inference")
    device = torch.device("cuda", 0)
    processor = load_processor()
    base = load_base(device)
    base.norm_stats[key] = {"action": {k: stats[k] for k in ("q01", "q99", "mask")}}
    model = PeftModel.from_pretrained(base, str(checkpoint)).eval()
    camera = saved["camera"]
    history_version = saved.get("history_version")
    if history_version is not None and history_version not in SUPPORTED_VERSIONS:
        raise ValueError(f"Unknown robot history version: {history_version}")

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, data):
            body = json.dumps(data, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, {"ready": True, "camera": camera, "action_convention": ACTION_CONVENTION,
                                 "history_version": history_version})
            else:
                self.reply(404, {"error": "route not found"})

        def do_POST(self):
            if self.path != "/action":
                self.reply(404, {"error": "route not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length < 4 * 1024 * 1024:
                    raise ValueError("Invalid image body length")
                with Image.open(io.BytesIO(self.rfile.read(length))) as image:
                    if image.size != tuple(camera["resolution_wh"]):
                        raise ValueError("Image dimensions differ from the trained camera")
                    pixels = processor.image_processor.apply_transform(image.convert("RGB"))
                state = self.headers.get("X-Robot-History") if history_version is not None else None
                if history_version is not None and not (state and len(state) <= 160 and state.isascii()):
                    raise ValueError("Missing or invalid robot history")
                input_ids = torch.tensor([prefix_ids(processor, self.headers["X-Instruction"], state)], device=device)
                with torch.inference_mode():
                    action = np.asarray(model.predict_action(
                        input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                        pixel_values=pixels.unsqueeze(0).to(device=device, dtype=torch.bfloat16),
                        unnorm_key=key, do_sample=False,
                    ), dtype=float)
                if action.shape != (7,) or not np.isfinite(action).all():
                    raise ValueError("Invalid action output")
                fixed = np.asarray(stats["constant_mask"], dtype=bool)
                action[fixed] = np.asarray(stats["constant_values"])[fixed]
                action[6] = float(action[6] >= 0.5)
                self.reply(200, {"action": action.tolist()})
            except Exception as exc:
                self.reply(400, {"error": str(exc)})

    print("POLICY_READY", port, checkpoint, flush=True)
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    cli = argparse.ArgumentParser()
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--port", type=int, default=8766)
    args = cli.parse_args()
    serve(args.checkpoint, args.port)
