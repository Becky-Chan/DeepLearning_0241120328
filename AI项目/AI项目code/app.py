"""Local web service for drone spectrogram recognition (standard library only)."""

import html as html_module
import io
import json
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import torch
from PIL import Image

from config import DEMO_DIR, DEMO_NPY_DIR, PROJECT_ROOT, load_labels
from model import load_best_model
from preprocess import array_to_pil, crop_white_border, pil_to_tensor

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL = load_best_model(DEVICE)
LABELS = load_labels()
IMAGE_FILES = sorted(p.name for p in DEMO_DIR.glob("*.png"))
NPY_FILES = sorted(p.name for p in DEMO_NPY_DIR.glob("*.npy"))
DEMO_JSON = json.dumps({"images": IMAGE_FILES, "npy": NPY_FILES}, ensure_ascii=False)


def infer_image(image: Image.Image, filename: str, mode: str) -> dict:
    tensor = pil_to_tensor(image).to(DEVICE)
    with torch.no_grad():
        logits = MODEL(tensor)
        probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
    ranked = np.argsort(probabilities)[-5:][::-1]
    return {
        "mode": mode,
        "filename": filename,
        "image_size": list(image.size),
        "top1": {
            "label": LABELS[int(ranked[0])],
            "confidence": float(probabilities[ranked[0]]),
        },
        "top5": [
            {"label": LABELS[int(i)], "confidence": float(probabilities[i])}
            for i in ranked
        ],
    }


def result_page(result: dict) -> str:
    top = result["top1"]
    rows = "".join(
        "<div class='row'><div class='line'><span>{rank}. {label}</span><span>{pct}%</span></div>"
        "<div class='track'><div class='fill' style='width:{pct}%'></div></div></div>".format(
            rank=i + 1,
            label=html_module.escape(item["label"]),
            pct=f"{item['confidence'] * 100:.2f}",
        )
        for i, item in enumerate(result["top5"])
    )
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>识别结果 - {html_module.escape(result['filename'])}</title>
<style>
:root{{--bg:#050b14;--line:#1e4a6b;--cyan:#4de3ff;--text:#d8f4ff;--muted:#6f96ad;}}
body{{margin:0;font-family:"Segoe UI","Microsoft YaHei",sans-serif;color:var(--text);background:var(--bg);min-height:100vh}}
body::before{{content:"";position:fixed;inset:0;z-index:-1;background:
 radial-gradient(circle at 20% 10%,rgba(24,116,165,.28),transparent 40%),
 linear-gradient(rgba(77,227,255,.045) 1px,transparent 1px),
 linear-gradient(90deg,rgba(77,227,255,.045) 1px,transparent 1px);background-size:auto,42px 42px,42px 42px}}
.scan{{position:fixed;left:0;right:0;height:2px;background:var(--cyan);opacity:.35;box-shadow:0 0 18px var(--cyan);animation:scan 7s linear infinite;z-index:9}}
@keyframes scan{{0%{{transform:translateY(-10px)}}100%{{transform:translateY(100vh)}}}}
.wrap{{max-width:760px;margin:40px auto;padding:24px}}
.card{{position:relative;background:rgba(8,22,38,.85);border:1px solid var(--line);border-radius:4px;padding:26px;box-shadow:inset 0 0 30px rgba(12,64,96,.25)}}
.card::before,.card::after{{content:"";position:absolute;width:14px;height:14px;border-color:var(--cyan)}}
.card::before{{top:-1px;left:-1px;border-top:2px solid;border-left:2px solid}}
.card::after{{bottom:-1px;right:-1px;border-bottom:2px solid;border-right:2px solid}}
.eyebrow{{font:11px Consolas,monospace;letter-spacing:3px;color:var(--cyan);opacity:.8}}
h1{{font-size:18px;font-weight:500;letter-spacing:1px;color:var(--cyan);margin:8px 0 22px}}
.winner{{border:1px solid var(--cyan);border-radius:4px;padding:20px;text-align:center;background:linear-gradient(180deg,rgba(16,74,102,.55),rgba(5,22,38,.4));box-shadow:0 0 24px rgba(77,227,255,.14)}}
.label{{font-size:26px;font-weight:600;letter-spacing:1px;color:#eaffff;text-shadow:0 0 16px rgba(77,227,255,.7)}}
.conf{{margin-top:8px;font:12px Consolas,monospace;letter-spacing:1px;color:var(--cyan)}}
.rows{{margin-top:24px}}
.row{{margin-bottom:14px}}
.line{{display:flex;justify-content:space-between;font-size:13px;margin-bottom:6px;color:var(--text)}}
.line span:last-child{{font-family:Consolas,monospace;color:var(--cyan)}}
.track{{height:8px;background:rgba(77,227,255,.09);border:1px solid var(--line);border-radius:2px;overflow:hidden}}
.fill{{height:100%;background:linear-gradient(90deg,#0d6e91,#4de3ff);box-shadow:0 0 10px rgba(77,227,255,.6)}}
.row:first-child .fill{{background:linear-gradient(90deg,#0a94b8,#8af0ff)}}
.back{{display:inline-block;margin-top:24px;color:var(--cyan);font:12px Consolas,monospace;text-decoration:none;letter-spacing:1px}}
.back:hover{{text-shadow:0 0 10px var(--cyan)}}
.note{{color:var(--muted);font:11px Consolas,monospace;margin-top:12px;letter-spacing:1px}}
</style></head><body><div class="scan"></div><div class="wrap"><div class="card">
<div class="eyebrow">CLASSIFICATION RESULT / SYSTEM 01</div>
<h1>样本 · {html_module.escape(result['filename'])}</h1>
<div class="winner"><div class="label">{html_module.escape(top['label'])}</div>
<div class="conf">CONFIDENCE {top['confidence'] * 100:.2f}% · {'RAW DATA MODE' if result['mode'] == 'npy' else 'IMAGE MODE'}</div></div>
<div class="rows">{rows}</div>
<a class="back" href="/">← RETURN TO CONSOLE</a>
<div class="note">RESULT GENERATED FROM DEMO ARCHIVE</div>
</div></div></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print("http " + fmt % args, flush=True)

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _send_file(self, path: Path, content_type: str) -> None:
        self._send(200, path.read_bytes(), content_type)

    def do_OPTIONS(self) -> None:
        self._send(200, b"", "text/plain; charset=utf-8")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            page = (PROJECT_ROOT / "index.html").read_text(encoding="utf-8")
            page = page.replace("/*DEMO_JSON*/[]", DEMO_JSON)
            self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/health":
            self._send_json({"status": "ok", "device": str(DEVICE)})
        elif path == "/predict_demo":
            name = unquote(parse_qs(parsed.query).get("file", [""])[0])
            try:
                if name in IMAGE_FILES:
                    image = Image.open(DEMO_DIR / name).convert("RGB")
                    mode = "image"
                elif name in NPY_FILES:
                    image = array_to_pil(np.load(DEMO_NPY_DIR / name))
                    mode = "npy"
                else:
                    self._send_json({"error": "demo file not found"}, 404)
                    return
                result = infer_image(image, name, mode)
                self._send(200, result_page(result).encode("utf-8"), "text/html; charset=utf-8")
            except Exception as exc:
                self._send_json({"error": f"prediction failed: {exc}"}, 500)
        elif path.startswith("/demo/"):
            name = unquote(path[len("/demo/") :])
            if name in IMAGE_FILES:
                self._send_file(DEMO_DIR / name, "image/png")
            elif name in NPY_FILES:
                self._send_file(DEMO_NPY_DIR / name, "application/octet-stream")
            else:
                self._send_json({"error": "file not found"}, 404)
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/predict":
            self._send_json({"error": "not found"}, 404)
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type:
            self._send_json({"error": "multipart/form-data required"}, 400)
            return

        message = BytesParser(policy=email_policy).parsebytes(
            b"Content-Type: " + content_type.encode("utf-8")
            + b"\r\nMIME-Version: 1.0\r\n\r\n"
            + body
        )
        file_bytes, filename = None, None
        for part in message.iter_parts():
            if part.get_filename():
                filename = part.get_filename()
                file_bytes = part.get_payload(decode=True)
                break
        if not file_bytes or not filename:
            self._send_json({"error": "no uploaded file"}, 400)
            return

        suffix = Path(filename).suffix.lower()
        try:
            if suffix == ".npy":
                image = array_to_pil(np.load(io.BytesIO(file_bytes), allow_pickle=False))
                mode = "npy"
            elif suffix in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                image = crop_white_border(Image.open(io.BytesIO(file_bytes)).convert("RGB"))
                mode = "image"
            else:
                self._send_json({"error": "unsupported file type"}, 400)
                return
            self._send_json(infer_image(image, filename, mode))
        except Exception as exc:
            self._send_json({"error": f"prediction failed: {exc}"}, 500)


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    print(f"server ready at http://127.0.0.1:8000 ({DEVICE})", flush=True)
    server.serve_forever()
