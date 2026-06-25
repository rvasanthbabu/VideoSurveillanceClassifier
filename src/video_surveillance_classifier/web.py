from __future__ import annotations

import argparse
import html
import json
import os
import re
import tempfile
import uuid
from dataclasses import dataclass
from email.parser import BytesParser
from email.policy import default
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import unquote, urlparse

from .openai_agent import ALLOWED_IMAGE_DETAILS, DEFAULT_IMAGE_DETAIL, DEFAULT_MODEL, VideoSafetyAgent
from .video import sample_video_frames


MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "500")) * 1024 * 1024
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
REPORTS: dict[str, dict[str, Any]] = {}


@dataclass(frozen=True)
class Upload:
    filename: str
    content: bytes


def main(argv: Sequence[str] | None = None) -> int:
    _load_dotenv()
    parser = argparse.ArgumentParser(
        prog="video-safety-web",
        description="Run the browser upload interface for the video safety agent.",
    )
    parser.add_argument("--host", default=os.getenv("WEB_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("WEB_PORT", "8000")))
    parser.add_argument(
        "--upload-dir",
        type=Path,
        default=Path(os.getenv("UPLOAD_DIR", "uploads")),
        help="Directory for uploaded videos.",
    )
    args = parser.parse_args(argv)

    server = build_server(args.host, args.port, args.upload_dir)
    print(f"Video safety web app running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        server.server_close()
    return 0


def build_server(host: str, port: int, upload_dir: Path) -> ThreadingHTTPServer:
    upload_dir = upload_dir.expanduser().resolve()
    upload_dir.mkdir(parents=True, exist_ok=True)

    class VideoSafetyHandler(_VideoSafetyHandler):
        uploads_dir = upload_dir

    return ThreadingHTTPServer((host, port), VideoSafetyHandler)


class _VideoSafetyHandler(BaseHTTPRequestHandler):
    uploads_dir: Path
    server_version = "VideoSafetyWeb/0.1"

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            self._send_html(render_index())
            return
        if path == "/healthz":
            self._send_json({"ok": True})
            return
        if path.startswith("/reports/") and path.endswith(".json"):
            report_id = unquote(path.removeprefix("/reports/").removesuffix(".json"))
            report = REPORTS.get(report_id)
            if report is None:
                self._send_error(HTTPStatus.NOT_FOUND, "Report not found")
                return
            self._send_json(report, filename=f"{report_id}.json")
            return
        self._send_error(HTTPStatus.NOT_FOUND, "Page not found")

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path != "/analyze":
            self._send_error(HTTPStatus.NOT_FOUND, "Page not found")
            return

        try:
            fields, upload = self._read_multipart_form()
            report = self._analyze_upload(fields, upload)
        except Exception as exc:
            self._send_html(render_index(error=str(exc)), status=HTTPStatus.BAD_REQUEST)
            return

        report_id = uuid.uuid4().hex
        REPORTS[report_id] = report
        self._send_html(render_index(report=report, report_id=report_id))

    def _read_multipart_form(self) -> tuple[dict[str, str], Upload]:
        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type:
            raise ValueError("Submit the form as multipart/form-data.")

        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0:
            raise ValueError("Upload is empty.")
        if content_length > MAX_UPLOAD_BYTES:
            limit_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
            raise ValueError(f"Upload exceeds the {limit_mb} MB limit.")

        body = self.rfile.read(content_length)
        message = BytesParser(policy=default).parsebytes(
            f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
        )

        fields: dict[str, str] = {}
        upload: Upload | None = None
        for part in message.iter_parts():
            disposition = part.get("Content-Disposition", "")
            if "form-data" not in disposition:
                continue
            name = part.get_param("name", header="content-disposition")
            filename = part.get_param("filename", header="content-disposition")
            payload = part.get_payload(decode=True) or b""
            if filename:
                upload = Upload(filename=sanitize_filename(filename), content=payload)
            elif name:
                fields[str(name)] = payload.decode(part.get_content_charset() or "utf-8", errors="replace")

        if upload is None or not upload.content:
            raise ValueError("Choose a non-empty video file.")
        return fields, upload

    def _analyze_upload(self, fields: dict[str, str], upload: Upload) -> dict[str, Any]:
        extension = Path(upload.filename).suffix.lower()
        if extension not in ALLOWED_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
            raise ValueError(f"Unsupported video type. Use one of: {allowed}.")

        upload_id = uuid.uuid4().hex
        video_path = self.uploads_dir / f"{upload_id}_{upload.filename}"
        video_path.write_bytes(upload.content)

        seconds_per_frame = parse_float(fields.get("seconds_per_frame"), default=2.0, minimum=0.1)
        max_frames = parse_int(fields.get("max_frames"), default=24, minimum=1, maximum=1500)
        jpeg_quality = parse_int(fields.get("jpeg_quality"), default=80, minimum=1, maximum=100)
        max_width = parse_int(fields.get("max_width"), default=960, minimum=128, maximum=6000)
        model = (fields.get("model") or DEFAULT_MODEL).strip()
        image_detail = (fields.get("image_detail") or DEFAULT_IMAGE_DETAIL).strip()
        context = (fields.get("context") or "").strip()
        dry_run = fields.get("dry_run") == "on"

        if image_detail not in ALLOWED_IMAGE_DETAILS:
            raise ValueError("Invalid image detail level.")

        sample = sample_video_frames(
            video_path,
            seconds_per_frame=seconds_per_frame,
            max_frames=max_frames,
            jpeg_quality=jpeg_quality,
            max_width=max_width,
        )

        if dry_run:
            analysis: dict[str, Any] = {
                "dry_run": True,
                "message": "Video was uploaded and sampled successfully. No OpenAI request was made.",
            }
            report_model: str | None = None
        else:
            agent = VideoSafetyAgent(model=model, image_detail=image_detail)
            analysis = agent.analyze(sample, context=context)
            report_model = model

        return {
            "source_video": str(video_path),
            "original_filename": upload.filename,
            "model": report_model,
            "settings": {
                "seconds_per_frame": seconds_per_frame,
                "max_frames": max_frames,
                "image_detail": image_detail,
                "jpeg_quality": jpeg_quality,
                "max_width": max_width,
                "context": context,
            },
            "sample": sample.metadata(),
            "analysis": analysis,
        }

    def _send_html(self, html_text: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        payload = html_text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, data: dict[str, Any], filename: str | None = None) -> None:
        payload = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(payload)

    def _send_error(self, status: HTTPStatus, message: str) -> None:
        self._send_html(render_index(error=message), status=status)

    def log_message(self, format: str, *args: object) -> None:
        print(f"{self.address_string()} - {format % args}")


def render_index(
    *,
    report: dict[str, Any] | None = None,
    report_id: str | None = None,
    error: str | None = None,
) -> str:
    report_json = json.dumps(report, indent=2) if report else ""
    analysis = report.get("analysis", {}) if report else {}
    overall_risk = analysis.get("overall_risk", "pending") if isinstance(analysis, dict) else "pending"
    summary = analysis.get("summary", "") if isinstance(analysis, dict) else ""
    offensive_count = len(analysis.get("offensive_content", [])) if isinstance(analysis, dict) else 0
    suspicious_count = len(analysis.get("suspicious_activities", [])) if isinstance(analysis, dict) else 0
    download_link = f'<a class="button secondary" href="/reports/{report_id}.json">Download JSON</a>' if report_id else ""

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Video Safety Agent</title>
  <style>
    :root {{
      --bg: #f6f7f9;
      --panel: #ffffff;
      --ink: #18202a;
      --muted: #697586;
      --line: #d8dee7;
      --accent: #176b87;
      --accent-dark: #0f4e63;
      --alert: #a73535;
      --ok: #287455;
      --warn: #99670f;
      --code: #101820;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: Arial, Helvetica, sans-serif;
      line-height: 1.45;
    }}
    header {{
      border-bottom: 1px solid var(--line);
      background: #ffffff;
      padding: 18px 24px;
    }}
    h1 {{
      font-size: 24px;
      margin: 0;
      letter-spacing: 0;
    }}
    main {{
      display: grid;
      grid-template-columns: minmax(320px, 420px) minmax(0, 1fr);
      gap: 18px;
      padding: 18px;
      max-width: 1400px;
      margin: 0 auto;
    }}
    section {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 18px;
      min-width: 0;
    }}
    h2 {{
      font-size: 18px;
      margin: 0 0 14px;
      letter-spacing: 0;
    }}
    label {{
      display: block;
      color: var(--muted);
      font-size: 13px;
      font-weight: 700;
      margin: 14px 0 6px;
    }}
    input, select, textarea {{
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 6px;
      color: var(--ink);
      font: inherit;
      padding: 10px;
      background: #ffffff;
    }}
    textarea {{ min-height: 82px; resize: vertical; }}
    input[type="checkbox"] {{ width: auto; margin-right: 8px; }}
    .grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
    }}
    .check-row {{
      display: flex;
      align-items: center;
      color: var(--ink);
      margin: 14px 0;
      font-size: 14px;
    }}
    .button {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-height: 42px;
      border-radius: 6px;
      border: 1px solid var(--accent);
      padding: 0 16px;
      color: #ffffff;
      background: var(--accent);
      font-weight: 700;
      text-decoration: none;
      cursor: pointer;
    }}
    .button:hover {{ background: var(--accent-dark); }}
    .button.secondary {{
      color: var(--accent);
      background: #ffffff;
      margin-left: 8px;
    }}
    .button.secondary:hover {{ background: #edf6f8; }}
    .error {{
      border-left: 4px solid var(--alert);
      color: var(--alert);
      background: #fff4f4;
      padding: 10px 12px;
      margin-bottom: 14px;
    }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(3, minmax(120px, 1fr));
      gap: 10px;
      margin-bottom: 14px;
    }}
    .metric {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      background: #fbfcfd;
    }}
    .metric span {{
      display: block;
      color: var(--muted);
      font-size: 12px;
      font-weight: 700;
      margin-bottom: 4px;
    }}
    .metric strong {{
      font-size: 22px;
      letter-spacing: 0;
    }}
    .risk-none, .risk-low {{ color: var(--ok); }}
    .risk-medium {{ color: var(--warn); }}
    .risk-high, .risk-critical {{ color: var(--alert); }}
    pre {{
      overflow: auto;
      min-height: 360px;
      max-height: 680px;
      margin: 14px 0 0;
      padding: 14px;
      color: #edf3f8;
      background: var(--code);
      border-radius: 8px;
      white-space: pre-wrap;
      word-break: break-word;
    }}
    .empty {{
      color: var(--muted);
      border: 1px dashed var(--line);
      border-radius: 8px;
      padding: 18px;
      background: #fbfcfd;
    }}
    @media (max-width: 900px) {{
      main {{ grid-template-columns: 1fr; padding: 12px; }}
      .grid, .metrics {{ grid-template-columns: 1fr; }}
      header {{ padding: 16px; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>Video Safety Agent</h1>
  </header>
  <main>
    <section>
      <h2>Upload</h2>
      {f'<div class="error">{html.escape(error)}</div>' if error else ''}
      <form action="/analyze" method="post" enctype="multipart/form-data">
        <label for="video">Video file</label>
        <input id="video" name="video" type="file" accept="video/*" required>

        <label for="context">Camera context</label>
        <textarea id="context" name="context" placeholder="Lobby entrance after business hours"></textarea>

        <label for="model">Model</label>
        <input id="model" name="model" value="{html.escape(os.getenv("OPENAI_MODEL", DEFAULT_MODEL))}">

        <div class="grid">
          <div>
            <label for="seconds_per_frame">Seconds per frame</label>
            <input id="seconds_per_frame" name="seconds_per_frame" type="number" value="2.0" min="0.1" step="0.1">
          </div>
          <div>
            <label for="max_frames">Max frames</label>
            <input id="max_frames" name="max_frames" type="number" value="24" min="1" max="1500" step="1">
          </div>
          <div>
            <label for="image_detail">Image detail</label>
            <select id="image_detail" name="image_detail">
              {render_detail_options(os.getenv("IMAGE_DETAIL", DEFAULT_IMAGE_DETAIL))}
            </select>
          </div>
          <div>
            <label for="jpeg_quality">JPEG quality</label>
            <input id="jpeg_quality" name="jpeg_quality" type="number" value="80" min="1" max="100" step="1">
          </div>
          <div>
            <label for="max_width">Max width</label>
            <input id="max_width" name="max_width" type="number" value="960" min="128" max="6000" step="1">
          </div>
        </div>

        <label class="check-row">
          <input name="dry_run" type="checkbox"> Dry run
        </label>
        <button class="button" type="submit">Analyze video</button>
      </form>
    </section>

    <section>
      <h2>Report</h2>
      {render_report_summary(overall_risk, summary, offensive_count, suspicious_count, download_link) if report else '<div class="empty">No report yet.</div>'}
      {f'<pre>{html.escape(report_json)}</pre>' if report else ''}
    </section>
  </main>
</body>
</html>"""


def render_detail_options(selected: str) -> str:
    options = []
    for detail in ALLOWED_IMAGE_DETAILS:
        selected_attr = " selected" if detail == selected else ""
        options.append(f'<option value="{detail}"{selected_attr}>{detail}</option>')
    return "\n".join(options)


def render_report_summary(
    overall_risk: Any,
    summary: Any,
    offensive_count: int,
    suspicious_count: int,
    download_link: str,
) -> str:
    risk = str(overall_risk)
    risk_class = f"risk-{re.sub(r'[^a-z0-9_-]', '', risk.lower())}"
    return f"""
      <div class="metrics">
        <div class="metric"><span>Risk</span><strong class="{risk_class}">{html.escape(risk)}</strong></div>
        <div class="metric"><span>Offensive</span><strong>{offensive_count}</strong></div>
        <div class="metric"><span>Suspicious</span><strong>{suspicious_count}</strong></div>
      </div>
      <p>{html.escape(str(summary))}</p>
      <div>{download_link}</div>
    """


def parse_float(value: str | None, *, default: float, minimum: float) -> float:
    if value is None or value.strip() == "":
        return default
    parsed = float(value)
    if parsed < minimum:
        raise ValueError(f"Value must be at least {minimum}.")
    return parsed


def parse_int(value: str | None, *, default: int, minimum: int, maximum: int) -> int:
    if value is None or value.strip() == "":
        return default
    parsed = int(value)
    if parsed < minimum or parsed > maximum:
        raise ValueError(f"Value must be between {minimum} and {maximum}.")
    return parsed


def sanitize_filename(filename: str) -> str:
    cleaned = Path(filename).name.strip()
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned)
    cleaned = re.sub(r"_+(\.)", r"\1", cleaned)
    cleaned = cleaned.strip("._")
    return cleaned or f"upload_{uuid.uuid4().hex}.mp4"


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


if __name__ == "__main__":
    raise SystemExit(main())
