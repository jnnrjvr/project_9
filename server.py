import base64
import io
import json
import logging
import os
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from PIL import Image, ImageOps

PORT = 8000
HERE = Path(__file__).resolve().parent

# app.py uses relative paths ("artifacts/", "dataset/"), so run from this folder
os.chdir(HERE)
# app.py imports Streamlit; hide its "no Streamlit runtime" warnings when used as a library
logging.getLogger("streamlit").setLevel(logging.ERROR)

# Single source of truth: model loading, preprocessing, notes and the
# out-of-scope check all come from app.py
from app import (
    LAB_USE_NOTES,
    OUT_OF_SCOPE_MESSAGE,
    is_supported_tool,
    load_references,
    load_trained_model,
    prepare_model_input,
)

model, config = load_trained_model()
load_references(model, config)  # build the out-of-scope reference set once at start-up


def data_url(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def open_image(raw):
    Image.open(io.BytesIO(raw)).verify()
    return ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")


class Handler(BaseHTTPRequestHandler):
    def send(self, status, body, ctype="application/json"):
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        # "null" is the origin of an HTML file opened by double-clicking it
        self.send_header("Access-Control-Allow-Origin", "null")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send(204, b"")

    def do_GET(self):
        if self.path in ("/", "/CAT6.html"):
            self.send(200, (HERE / "CAT6.html").read_bytes(), "text/html; charset=utf-8")
        else:
            self.send(404, {"error": "Not found"})

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            img = open_image(raw)
        except Exception:
            self.send(400, {"error": "Invalid or unreadable image"})
            return
        try:
            self.handle_image(img)
        except Exception as exc:  # never crash the server on one bad request
            print("Request failed:", exc, flush=True)
            self.send(500, {"error": "The model could not process this image"})

    def handle_image(self, img):

        if self.path == "/validate":
            preview = img.copy()
            preview.thumbnail((800, 800))
            self.send(200, {"width": img.width, "height": img.height, "preview": data_url(preview)})
        elif self.path == "/predict":
            tensor, cropped = prepare_model_input(img, config)
            with torch.no_grad():
                probs = torch.softmax(model(tensor), dim=1)[0].tolist()
            best = probs.index(max(probs))
            label = config["classes"][best]
            if not is_supported_tool(model, config, tensor, probs[best]):
                # F5: do not force one of the four labels onto an out-of-scope scene
                self.send(200, {"supported": False, "message": OUT_OF_SCOPE_MESSAGE})
                return
            self.send(200, {
                "supported": True,
                "label": label,
                "confidence": probs[best],
                "classes": config["classes"],
                "probs": probs,
                "note": LAB_USE_NOTES.get(label, "Standard laboratory hand tool."),
                "model_input": data_url(cropped.resize((config["image_size"],) * 2)),
            })
        else:
            self.send(404, {"error": "Not found"})


if __name__ == "__main__":
    url = f"http://127.0.0.1:{PORT}"
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Open {url}  (Ctrl+C to stop)")
    webbrowser.open(url)
    server.serve_forever()