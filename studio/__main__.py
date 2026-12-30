"""Serve only the built review UI, branding and generated sample on IPv4 loopback."""

import argparse
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
HOST = "127.0.0.1"
TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css",
    ".js": "text/javascript",
    ".svg": "image/svg+xml",
    ".jpg": "image/jpeg",
    ".mp4": "video/mp4",
    ".json": "application/json",
}
CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; "
    "form-action 'none'; base-uri 'none'; frame-ancestors 'none'"
)


def byte_range(request: str | None, size: int) -> tuple[int, int]:
    """One RFC 9110 byte range, returned as a half-open interval."""
    if request is None:
        return 0, size
    match = re.fullmatch(r"bytes=(\d{0,18})-(\d{0,18})", request)
    if not match or not any(match.groups()):
        raise ValueError("Single range required")
    first, last = match.groups()
    if not first:
        start, end = max(0, size - int(last)), size
    else:
        start, end = int(first), min(size, int(last) + 1) if last else size
    if start >= end:
        raise ValueError("Range outside file")
    return start, end


def files(sample: Path | None) -> dict[str, Path]:
    web = ROOT / "web"
    result = {
        "/": web / "index.html",
        "/style.css": web / "style.css",
        "/mark.svg": ROOT.parent / "assets" / "brand" / "mark-light.svg",
    }
    for source in web.glob("*.ts"):
        path = ROOT / "dist" / source.with_suffix(".js").name
        if (
            not path.is_file()
            or path.is_symlink()
            or path.stat().st_mtime_ns < source.stat().st_mtime_ns
        ):
            raise FileNotFoundError(
                f"Missing or stale {path.name}. Rebuild with npm --prefix studio run build"
            )
        result[f"/{path.name}"] = path
    if sample:
        from .demo import WINDOWS

        for name in (
            "archive.json",
            "search.json",
            "queries.json",
            "measurements.json",
            *(f"scene-{camera}.jpg" for camera in range(1, 5)),
            *(str(w.segment()["path"]) for w in WINDOWS),
        ):
            path = sample / name
            if (
                not path.resolve().is_relative_to(sample.resolve())
                or not path.is_file()
                or path.is_symlink()
            ):
                raise ValueError("Incomplete sample cache. Move it aside and restart.")
            result["/demo/" + name] = path
    return result


class LocalServer(ThreadingHTTPServer):
    # Browsers fetch modules and independent video ranges concurrently.
    request_queue_size = 64


def handler(routes: dict[str, Path]) -> type[BaseHTTPRequestHandler]:
    class Review(BaseHTTPRequestHandler):
        server: ThreadingHTTPServer
        protocol_version = "HTTP/1.1"
        timeout = 15

        def handle(self) -> None:
            try:
                super().handle()
            except (ConnectionResetError, BrokenPipeError):
                # Safari and Chromium can close an idle persistent socket on tab disposal.
                pass

        def log_message(self, format, *args):
            pass

        def end_headers(self):
            self.send_header("Content-Security-Policy", CSP)
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
            super().end_headers()

        def do_GET(self):
            expected = f"{HOST}:{self.server.server_port}"
            if self.headers.get_all("Host") != [expected] or self.headers.get("Sec-Fetch-Site") in (
                "cross-site",
                "same-site",
            ):
                return self.send_error(403)
            url = urlsplit(self.path)
            if url.scheme or url.netloc:
                return self.send_error(400)
            if url.path == "/demo/archive.json" and url.path not in routes:
                self.send_response(204)
                self.end_headers()
                return
            path = routes.get(url.path)
            if not path:
                return self.send_error(404)
            try:
                with path.open("rb") as stream:
                    size = os.fstat(stream.fileno()).st_size
                    req = self.headers.get("Range") if self.command == "GET" else None
                    try:
                        start, end = byte_range(req, size)
                    except ValueError:
                        self.send_response(416)
                        self.send_header("Content-Length", "0")
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.end_headers()
                        return
                    self.send_response(206 if req else 200)
                    self.send_header("Content-Type", TYPES[path.suffix])
                    self.send_header("Accept-Ranges", "bytes")
                    if req:
                        self.send_header("Content-Range", f"bytes {start}-{end - 1}/{size}")
                    self.send_header("Content-Length", str(end - start))
                    self.end_headers()
                    if self.command == "HEAD":
                        return
                    stream.seek(start)
                    while stream.tell() < end:
                        block = stream.read(min(end - stream.tell(), 131072))
                        if not block:
                            break
                        self.wfile.write(block)
            except FileNotFoundError:
                self.send_error(404)
            except (BrokenPipeError, ConnectionResetError):
                pass  # A browser seek can cancel a range in flight.

        do_HEAD = do_GET

    return Review


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--empty", action="store_true", help="Omit the synthetic depot")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        routes = files(None)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    if not args.empty:
        from .demo import sample

        routes = files(sample(ROOT.parent / ".local" / "studio"))
    if not 0 <= args.port <= 65535:
        parser.error("Use a port from 0 through 65535")
    try:
        listener = LocalServer((HOST, args.port), handler(routes))
    except OSError as exc:
        parser.error(
            f"Cannot start Studio on {HOST}:{args.port} ({exc}). Try --port 0 for a free port."
        )
    with listener as server:
        print(
            f"ViewBraid is ready at http://{HOST}:{server.server_port}/   •   Ctrl+C to stop",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
