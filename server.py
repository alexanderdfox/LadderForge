"""Local web server for LadderForge 3D — bridges the interactive web UI with Blender."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

APP_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(APP_DIR, "web")
LADDER_SCRIPT = os.path.join(APP_DIR, "ladder_generator.py")
SAMPLE_SVG_PATH = os.path.join(APP_DIR, "sample_shapes.svg")

EXPORT_ROOT = os.path.join(tempfile.gettempdir(), "ladderforge_exports")
MAX_BODY_BYTES = 10 * 1024 * 1024  # 10 MB
TOKEN_FILE_RE = re.compile(r"^[a-f0-9]{12,32}\.(?:stl|blend|zip)$")

_DOWNLOAD_LOCK = threading.Lock()
_DOWNLOADS: dict[str, tuple[str, str, float]] = {}  # token_filename -> (disk_path, download_name, created_ts)


def find_blender_binary() -> str | None:
    """Locate Blender executable on PATH or standard macOS/Linux locations."""
    candidates = [
        shutil.which("blender"),
        "/opt/homebrew/bin/blender",
        "/usr/local/bin/blender",
        "/Applications/Blender.app/Contents/MacOS/Blender",
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def get_blender_version(blender_bin: str | None) -> str | None:
    if not blender_bin:
        return None
    try:
        proc = subprocess.run(
            [blender_bin, "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        first_line = (proc.stdout or "").splitlines()[0].strip() if proc.stdout else ""
        return first_line or None
    except Exception:
        return None


def _cleanup_old_exports(max_age_sec: float = 3600.0) -> None:
    now = time.time()
    stale: list[str] = []
    with _DOWNLOAD_LOCK:
        for key, (_, _, ts) in _DOWNLOADS.items():
            if now - ts > max_age_sec:
                stale.append(key)
        for key in stale:
            disk_path, _, _ = _DOWNLOADS.pop(key)
            parent = os.path.dirname(disk_path)
            if parent.startswith(EXPORT_ROOT) and os.path.isdir(parent):
                shutil.rmtree(parent, ignore_errors=True)


def run_blender_export(
    svg_text: str,
    config: dict[str, Any],
    export_format: str = "stl",
    filename_stem: str = "ladders",
) -> dict[str, Any]:
    """Run ladder_generator.py inside Blender headless and register downloadable STL / .blend."""
    blender_bin = find_blender_binary()
    if not blender_bin:
        raise RuntimeError("Blender executable not found on this machine.")

    _cleanup_old_exports()
    os.makedirs(EXPORT_ROOT, exist_ok=True)
    job_id = uuid.uuid4().hex[:16]
    job_dir = os.path.join(EXPORT_ROOT, job_id)
    os.makedirs(job_dir, exist_ok=True)

    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", filename_stem).strip("._") or "ladders"
    svg_path = os.path.join(job_dir, f"{safe_stem}.svg")
    cfg_path = os.path.join(job_dir, "config.json")
    stats_path = os.path.join(job_dir, "stats.json")
    stl_dir = os.path.join(job_dir, "stl_out")
    os.makedirs(stl_dir, exist_ok=True)

    want_stl = export_format in ("stl", "both")
    want_blend = export_format in ("blend", "both")
    stl_target = os.path.join(stl_dir, f"{safe_stem}.stl") if config.get("stl_export_mode", "COMBINED") == "COMBINED" else stl_dir
    blend_target = os.path.join(job_dir, f"{safe_stem}.blend")

    blender_cfg = dict(config)
    blender_cfg["auto_export_stl"] = want_stl
    if want_stl:
        blender_cfg["stl_output_path"] = stl_target

    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(svg_text)
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(blender_cfg, f)

    cmd = [
        blender_bin,
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        LADDER_SCRIPT,
        "--",
        "--svg",
        svg_path,
        "--config-json",
        cfg_path,
        "--stats-json",
        stats_path,
    ]
    if not want_stl:
        cmd.append("--no-stl")
    if want_blend:
        cmd.extend(["--output", blend_target])

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or "Blender exited with an error.").strip()
        raise RuntimeError(err_msg[-1200:])

    stats: dict[str, Any] = {}
    if os.path.isfile(stats_path):
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)
    stats["duration_ms"] = elapsed_ms

    downloads: dict[str, dict[str, Any]] = {}
    now = time.time()

    if want_stl:
        stl_files = sorted(
            os.path.join(stl_dir, name)
            for name in os.listdir(stl_dir)
            if name.lower().endswith(".stl")
        )
        if not stl_files:
            raise RuntimeError("No 3D ladder geometry was generated from the provided SVG.")

        if len(stl_files) == 1:
            stl_disk = stl_files[0]
            token = f"{job_id}.stl"
            dl_name = f"{safe_stem}.stl"
        else:
            zip_disk = os.path.join(job_dir, f"{safe_stem}_stls.zip")
            with zipfile.ZipFile(zip_disk, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for p in stl_files:
                    zf.write(p, arcname=os.path.basename(p))
            stl_disk = zip_disk
            token = f"{job_id}.zip"
            dl_name = f"{safe_stem}_stls.zip"

        with _DOWNLOAD_LOCK:
            _DOWNLOADS[token] = (stl_disk, dl_name, now)
        downloads["stl"] = {
            "url": f"/api/download/{token}",
            "filename": dl_name,
            "bytes": os.path.getsize(stl_disk),
            "file_count": len(stl_files),
        }

    if want_blend and os.path.isfile(blend_target):
        token = f"{job_id}.blend"
        dl_name = f"{safe_stem}.blend"
        with _DOWNLOAD_LOCK:
            _DOWNLOADS[token] = (blend_target, dl_name, now)
        downloads["blend"] = {
            "url": f"/api/download/{token}",
            "filename": dl_name,
            "bytes": os.path.getsize(blend_target),
        }

    return {"ok": True, "stats": stats, "downloads": downloads}


class LadderStudioHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving static UI assets and Blender export APIs."""

    server_version = "LadderForge/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        # Keep console logs concise
        pass

    def _send_json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, disk_path: str, content_type: str, download_name: str | None = None) -> None:
        if not os.path.isfile(disk_path):
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        size = os.path.getsize(disk_path)
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(size))
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
            self.send_header("Cache-Control", "no-store")
        else:
            self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        with open(disk_path, "rb") as f:
            shutil.copyfileobj(f, self.wfile)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/health":
            blender_bin = find_blender_binary()
            version = get_blender_version(blender_bin)
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "blender_available": bool(blender_bin),
                    "blender_version": version,
                },
            )
            return

        if path == "/api/sample-svg":
            if os.path.isfile(SAMPLE_SVG_PATH):
                with open(SAMPLE_SVG_PATH, "r", encoding="utf-8") as f:
                    self._send_json(HTTPStatus.OK, {"ok": True, "svg": f.read(), "name": "sample_shapes.svg"})
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "sample_shapes.svg not found"})
            return

        if path.startswith("/api/download/"):
            token = path[len("/api/download/") :]
            if not TOKEN_FILE_RE.match(token):
                self.send_error(HTTPStatus.BAD_REQUEST, "Invalid download token")
                return
            with _DOWNLOAD_LOCK:
                entry = _DOWNLOADS.get(token)
            if not entry:
                self.send_error(HTTPStatus.NOT_FOUND, "Download expired or not found")
                return
            disk_path, dl_name, _ = entry
            if token.endswith(".stl"):
                ctype = "model/stl"
            elif token.endswith(".zip"):
                ctype = "application/zip"
            else:
                ctype = "application/octet-stream"
            self._send_file(disk_path, ctype, download_name=dl_name)
            return

        # Static web assets
        rel_path = "index.html" if path == "/" else path.lstrip("/")
        safe_path = os.path.normpath(os.path.join(WEB_DIR, rel_path))
        if not safe_path.startswith(os.path.abspath(WEB_DIR)):
            self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
            return
        if not os.path.isfile(safe_path):
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return

        ctype, _ = mimetypes.guess_type(safe_path)
        self._send_file(safe_path, ctype or "application/octet-stream")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/export":
            self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid Content-Length"})
            return
        if length <= 0 or length > MAX_BODY_BYTES:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Request body empty or too large"})
            return

        try:
            body = self.rfile.read(length)
            payload = json.loads(body.decode("utf-8"))
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid JSON: {exc}"})
            return

        svg_text = str(payload.get("svg", "")).strip()
        if not svg_text:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "SVG content is empty."})
            return

        config = payload.get("config") or {}
        if not isinstance(config, dict):
            config = {}
        export_format = str(payload.get("format", "stl")).lower()
        if export_format not in ("stl", "blend", "both"):
            export_format = "stl"
        filename_stem = str(payload.get("name", "ladders"))

        try:
            result = run_blender_export(svg_text, config, export_format=export_format, filename_stem=filename_stem)
            self._send_json(HTTPStatus.OK, result)
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the LadderForge 3D web application server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port to listen on (default: 8765)")
    args = parser.parse_args()

    blender_bin = find_blender_binary()
    version = get_blender_version(blender_bin)
    print(f"[LadderForge] Serving web UI at http://{args.host}:{args.port}")
    print(f"[LadderForge] Blender backend: {version or 'NOT FOUND (client-side STL fallback active)'}")

    server = ThreadingHTTPServer((args.host, args.port), LadderStudioHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[LadderForge] Shutting down.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
