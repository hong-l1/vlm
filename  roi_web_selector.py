from __future__ import annotations

import argparse
import base64
import json
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import cv2


DEFAULT_VIDEO = "/workspace/vlm/test2.mp4"
DEFAULT_OUTPUT = "/workspace/vlm/roi.json"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ROI Selector</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f3f5f8;
      --card: #ffffff;
      --text: #152033;
      --muted: #54637a;
      --accent: #1264ff;
      --accent-2: #0b4fd1;
      --border: #d7dfeb;
      --danger: #c03b3b;
      --success: #16794d;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      font-family: "Segoe UI", "PingFang SC", sans-serif;
      background:
        radial-gradient(circle at top right, rgba(18, 100, 255, 0.08), transparent 28%),
        linear-gradient(180deg, #f8fbff 0%, var(--bg) 100%);
      color: var(--text);
    }

    .wrap {
      width: min(1400px, calc(100vw - 32px));
      margin: 24px auto 40px;
    }

    .hero {
      margin-bottom: 16px;
    }

    h1 {
      margin: 0 0 8px;
      font-size: 32px;
      line-height: 1.1;
    }

    .sub {
      margin: 0;
      color: var(--muted);
      font-size: 15px;
    }

    .grid {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 320px;
      gap: 16px;
      align-items: start;
    }

    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 18px;
      box-shadow: 0 12px 32px rgba(21, 32, 51, 0.08);
      overflow: hidden;
    }

    .viewer {
      padding: 16px;
    }

    canvas {
      display: block;
      width: 100%;
      height: auto;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: #0f1726;
      cursor: crosshair;
      touch-action: none;
      user-select: none;
    }

    .panel {
      padding: 18px;
    }

    .panel h2 {
      margin: 0 0 14px;
      font-size: 18px;
    }

    .muted {
      color: var(--muted);
      font-size: 14px;
      line-height: 1.5;
    }

    .info-list {
      margin: 12px 0 16px;
      padding-left: 18px;
      color: var(--muted);
      font-size: 14px;
      line-height: 1.5;
    }

    .field {
      margin-bottom: 12px;
    }

    .field label {
      display: block;
      margin-bottom: 6px;
      font-size: 13px;
      color: var(--muted);
    }

    .field input {
      width: 100%;
      padding: 10px 12px;
      border-radius: 10px;
      border: 1px solid var(--border);
      font-size: 14px;
      color: var(--text);
      background: #fdfefe;
    }

    .row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }

    .actions {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      margin-top: 14px;
    }

    button {
      appearance: none;
      border: 0;
      border-radius: 999px;
      padding: 11px 16px;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
    }

    .primary {
      background: var(--accent);
      color: #fff;
    }

    .primary:hover { background: var(--accent-2); }

    .secondary {
      background: #eef3fb;
      color: var(--text);
    }

    .secondary:hover { background: #e4ecf8; }

    .status {
      margin-top: 14px;
      padding: 12px 14px;
      border-radius: 12px;
      background: #f6f9fd;
      border: 1px solid var(--border);
      font-size: 14px;
      white-space: pre-wrap;
      word-break: break-word;
    }

    .status.error {
      color: var(--danger);
      border-color: rgba(192, 59, 59, 0.35);
      background: rgba(192, 59, 59, 0.08);
    }

    .status.success {
      color: var(--success);
      border-color: rgba(22, 121, 77, 0.35);
      background: rgba(22, 121, 77, 0.08);
    }

    code {
      display: block;
      margin-top: 10px;
      padding: 10px 12px;
      border-radius: 10px;
      background: #0f1726;
      color: #e8eef9;
      font-family: Consolas, monospace;
      font-size: 12px;
      line-height: 1.5;
      overflow-x: auto;
    }

    @media (max-width: 980px) {
      .grid {
        grid-template-columns: 1fr;
      }
    }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <h1>ROI Selector</h1>
      <p class="sub">Draw a rectangle on the first frame, then save a <code>roi.json</code> file that works with the current VLM flow.</p>
    </div>

    <div class="grid">
      <div class="card viewer">
        <canvas id="canvas"></canvas>
      </div>

      <div class="card panel">
        <h2>Instructions</h2>
        <p class="muted">Press and drag on the image to draw a rectangle. You can also edit the coordinates manually before saving.</p>
        <ul class="info-list">
          <li>Video: {{VIDEO_PATH}}</li>
          <li>Frame size: {{FRAME_WIDTH}} x {{FRAME_HEIGHT}}</li>
          <li>Output file: {{OUTPUT_PATH}}</li>
        </ul>

        <div class="row">
          <div class="field">
            <label for="x">X</label>
            <input id="x" type="number" min="0" step="1" value="0">
          </div>
          <div class="field">
            <label for="y">Y</label>
            <input id="y" type="number" min="0" step="1" value="0">
          </div>
        </div>

        <div class="row">
          <div class="field">
            <label for="w">Width</label>
            <input id="w" type="number" min="1" step="1" value="0">
          </div>
          <div class="field">
            <label for="h">Height</label>
            <input id="h" type="number" min="1" step="1" value="0">
          </div>
        </div>

        <div class="actions">
          <button class="primary" id="saveBtn" type="button">Save ROI</button>
          <button class="secondary" id="resetBtn" type="button">Reset</button>
          <button class="secondary" id="fullBtn" type="button">Use Full Frame</button>
        </div>

        <div id="status" class="status">Waiting for ROI selection.</div>
      </div>
    </div>
  </div>

  <script>
    const frameWidth = {{FRAME_WIDTH}};
    const frameHeight = {{FRAME_HEIGHT}};
    const imageSrc = "data:image/jpeg;base64,{{FRAME_BASE64}}";
    const canvas = document.getElementById("canvas");
    const ctx = canvas.getContext("2d");
    const statusEl = document.getElementById("status");
    const fields = {
      x: document.getElementById("x"),
      y: document.getElementById("y"),
      w: document.getElementById("w"),
      h: document.getElementById("h"),
    };

    const image = new Image();
    let scale = 1;
    let rect = null;
    let dragStart = null;
    let dragging = false;

    function clamp(value, low, high) {
      return Math.min(Math.max(value, low), high);
    }

    function setStatus(message, kind) {
      statusEl.textContent = message;
      statusEl.className = "status" + (kind ? " " + kind : "");
    }

    function roundRect(raw) {
      if (!raw) return null;
      const x1 = clamp(Math.round(raw.x), 0, frameWidth - 1);
      const y1 = clamp(Math.round(raw.y), 0, frameHeight - 1);
      const x2 = clamp(Math.round(raw.x + raw.w), x1 + 1, frameWidth);
      const y2 = clamp(Math.round(raw.y + raw.h), y1 + 1, frameHeight);
      return { x: x1, y: y1, w: x2 - x1, h: y2 - y1 };
    }

    function updateFields() {
      if (!rect) return;
      fields.x.value = rect.x;
      fields.y.value = rect.y;
      fields.w.value = rect.w;
      fields.h.value = rect.h;
    }

    function readFields() {
      const parsed = {
        x: Number(fields.x.value || 0),
        y: Number(fields.y.value || 0),
        w: Number(fields.w.value || 0),
        h: Number(fields.h.value || 0),
      };
      if (!Number.isFinite(parsed.x) || !Number.isFinite(parsed.y) || !Number.isFinite(parsed.w) || !Number.isFinite(parsed.h)) {
        return null;
      }
      if (parsed.w <= 0 || parsed.h <= 0) {
        return null;
      }
      return roundRect(parsed);
    }

    function canvasPoint(event) {
      const bounds = canvas.getBoundingClientRect();
      const scaleX = frameWidth / bounds.width;
      const scaleY = frameHeight / bounds.height;
      const x = clamp((event.clientX - bounds.left) * scaleX, 0, frameWidth);
      const y = clamp((event.clientY - bounds.top) * scaleY, 0, frameHeight);
      return { x, y };
    }

    function draw() {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
      if (!rect) return;

      const sx = rect.x * scale;
      const sy = rect.y * scale;
      const sw = rect.w * scale;
      const sh = rect.h * scale;

      ctx.fillStyle = "rgba(18, 100, 255, 0.14)";
      ctx.fillRect(sx, sy, sw, sh);
      ctx.lineWidth = 3;
      ctx.strokeStyle = "#1264ff";
      ctx.strokeRect(sx, sy, sw, sh);

      ctx.fillStyle = "#1264ff";
      ctx.font = "600 16px Segoe UI";
      ctx.fillText(`ROI: ${rect.x}, ${rect.y}, ${rect.w}, ${rect.h}`, sx + 10, Math.max(22, sy + 24));
    }

    function setRect(nextRect, message) {
      rect = roundRect(nextRect);
      updateFields();
      draw();
      if (rect) {
        setStatus(message || `Selected ROI: x=${rect.x}, y=${rect.y}, w=${rect.w}, h=${rect.h}`, "");
      } else {
        setStatus("Waiting for ROI selection.", "");
      }
    }

    function syncFromFields() {
      const next = readFields();
      if (!next) {
        setStatus("Width and height must be positive integers.", "error");
        return;
      }
      setRect(next, `Selected ROI: x=${next.x}, y=${next.y}, w=${next.w}, h=${next.h}`);
    }

    image.onload = () => {
      const maxWidth = Math.min(window.innerWidth - 80, 1040, image.naturalWidth);
      scale = maxWidth / image.naturalWidth;
      canvas.width = Math.round(image.naturalWidth * scale);
      canvas.height = Math.round(image.naturalHeight * scale);
      draw();
    };
    image.src = imageSrc;

    canvas.addEventListener("pointerdown", (event) => {
      event.preventDefault();
      dragging = true;
      dragStart = canvasPoint(event);
      canvas.setPointerCapture(event.pointerId);
      setRect({ x: dragStart.x, y: dragStart.y, w: 1, h: 1 }, "Drawing ROI...");
    });

    canvas.addEventListener("pointermove", (event) => {
      event.preventDefault();
      if (!dragging || !dragStart) return;
      const point = canvasPoint(event);
      const x = Math.min(dragStart.x, point.x);
      const y = Math.min(dragStart.y, point.y);
      const w = Math.abs(point.x - dragStart.x);
      const h = Math.abs(point.y - dragStart.y);
      setRect({ x, y, w: Math.max(1, w), h: Math.max(1, h) }, "Drawing ROI...");
    });

    function finishDrag(event) {
      if (event) {
        event.preventDefault();
      }
      if (!dragging) return;
      dragging = false;
      dragStart = null;
      if (rect) {
        setStatus(`Selected ROI: x=${rect.x}, y=${rect.y}, w=${rect.w}, h=${rect.h}`, "");
      }
    }

    canvas.addEventListener("pointerup", finishDrag);
    canvas.addEventListener("pointercancel", finishDrag);
    canvas.addEventListener("lostpointercapture", finishDrag);

    Object.values(fields).forEach((field) => {
      field.addEventListener("change", syncFromFields);
    });

    document.getElementById("resetBtn").addEventListener("click", () => {
      rect = null;
      Object.values(fields).forEach((field) => { field.value = "0"; });
      draw();
      setStatus("Selection cleared.", "");
    });

    document.getElementById("fullBtn").addEventListener("click", () => {
      setRect({ x: 0, y: 0, w: frameWidth, h: frameHeight }, "Using full frame as ROI.");
    });

    document.getElementById("saveBtn").addEventListener("click", async () => {
      const payload = readFields();
      if (!payload) {
        setStatus("Please select a valid ROI before saving.", "error");
        return;
      }

      try {
        const response = await fetch("/save", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const body = await response.json();
        if (!response.ok) {
          throw new Error(body.error || "Failed to save ROI.");
        }

        const lines = [
          `Saved: ${body.output_path}`,
          `Preview: ${body.preview_path}`,
          `ROI: ${JSON.stringify(body.roi)}`,
          `ROI_POINTS: ${JSON.stringify(body.roi_points)}`,
        ];
        setStatus(lines.join("\\n"), "success");

        const code = document.createElement("code");
        code.textContent = `export ROI_POINTS='${JSON.stringify(body.roi_points)}'`;
        statusEl.innerHTML = "";
        statusEl.append(document.createTextNode(lines.join("\\n")));
        statusEl.append(code);
        statusEl.className = "status success";
      } catch (error) {
        setStatus(error.message || String(error), "error");
      }
    });
  </script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select a rectangle ROI from the first frame of a video using a browser UI."
    )
    parser.add_argument("--video", default=DEFAULT_VIDEO, help="Path to the input video.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Path to the output roi.json file.")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Host to bind the web server to.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port to bind the web server to.")
    parser.add_argument(
        "--preview",
        default="",
        help="Optional path for the preview image. Defaults to '<output stem>_preview.jpg'.",
    )
    return parser.parse_args()


def read_first_frame(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Failed to read the first frame from video: {video_path}")
    return frame


def encode_frame(frame) -> str:
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError("Failed to encode first frame as JPEG.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def rect_to_points(x: int, y: int, w: int, h: int) -> list[list[int]]:
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def draw_preview(frame, roi: list[int]):
    x, y, w, h = roi
    preview = frame.copy()
    cv2.rectangle(preview, (x, y), (x + w, y + h), (0, 255, 255), 3)
    label = f"ROI ({x}, {y}, {w}, {h})"
    label_y = y - 12 if y > 30 else y + 28
    cv2.putText(preview, label, (x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return preview


class ROISelectorServer(ThreadingHTTPServer):
    def __init__(
        self,
        server_address,
        handler_class,
        *,
        video_path: Path,
        output_path: Path,
        preview_path: Path,
        frame,
        frame_base64: str,
    ) -> None:
        super().__init__(server_address, handler_class)
        self.video_path = video_path
        self.output_path = output_path
        self.preview_path = preview_path
        self.frame = frame
        self.frame_base64 = frame_base64
        self.frame_height, self.frame_width = frame.shape[:2]


class ROIRequestHandler(BaseHTTPRequestHandler):
    server: ROISelectorServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/":
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return

        page = (
            HTML_PAGE.replace("{{VIDEO_PATH}}", str(self.server.video_path))
            .replace("{{FRAME_WIDTH}}", str(self.server.frame_width))
            .replace("{{FRAME_HEIGHT}}", str(self.server.frame_height))
            .replace("{{OUTPUT_PATH}}", str(self.server.output_path))
            .replace("{{FRAME_BASE64}}", self.server.frame_base64)
        )
        body = page.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/save":
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            roi = self._validate_roi(payload)
            points = rect_to_points(*roi)

            data = {
                "video_path": str(self.server.video_path),
                "frame_size": [self.server.frame_width, self.server.frame_height],
                "roi": roi,
                "roi_points": points,
                "saved_at": datetime.now().isoformat(timespec="seconds"),
            }

            self.server.output_path.parent.mkdir(parents=True, exist_ok=True)
            with self.server.output_path.open("w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

            preview = draw_preview(self.server.frame, roi)
            self.server.preview_path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(self.server.preview_path), preview):
                raise RuntimeError(f"Failed to write preview image to {self.server.preview_path}")

            self._send_json(
                {
                    "message": "ROI saved.",
                    "output_path": str(self.server.output_path.resolve()),
                    "preview_path": str(self.server.preview_path.resolve()),
                    "roi": roi,
                    "roi_points": points,
                }
            )
        except Exception as exc:  # noqa: BLE001
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    def _validate_roi(self, payload: dict[str, Any]) -> list[int]:
        if not isinstance(payload, dict):
            raise ValueError("ROI payload must be a JSON object.")

        frame_w = self.server.frame_width
        frame_h = self.server.frame_height

        x = int(payload.get("x", 0))
        y = int(payload.get("y", 0))
        w = int(payload.get("w", 0))
        h = int(payload.get("h", 0))

        if w <= 0 or h <= 0:
            raise ValueError("Width and height must be positive.")
        if x < 0 or y < 0:
            raise ValueError("X and Y must be non-negative.")
        if x >= frame_w or y >= frame_h:
            raise ValueError("ROI start point lies outside the frame.")

        w = min(w, frame_w - x)
        h = min(h, frame_h - y)
        if w <= 0 or h <= 0:
            raise ValueError("ROI does not intersect the frame.")
        return [x, y, w, h]

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    args = parse_args()
    video_path = Path(args.video).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    preview_path = Path(args.preview).expanduser().resolve() if args.preview else output_path.with_name(
        f"{output_path.stem}_preview.jpg"
    )

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    frame = read_first_frame(video_path)
    frame_base64 = encode_frame(frame)

    server = ROISelectorServer(
        (args.host, args.port),
        ROIRequestHandler,
        video_path=video_path,
        output_path=output_path,
        preview_path=preview_path,
        frame=frame,
        frame_base64=frame_base64,
    )

    print(f"ROI selector is running at http://{args.host}:{args.port}", flush=True)
    print(f"Video: {video_path}", flush=True)
    print(f"Output ROI JSON: {output_path}", flush=True)
    print(f"Preview image: {preview_path}", flush=True)
    print("Use SSH port forwarding if the server is remote:", flush=True)
    print(f"ssh -L {args.port}:127.0.0.1:{args.port} <user>@<server>", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
