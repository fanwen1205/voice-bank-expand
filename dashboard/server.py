"""Serve only the batch overview and its assets. No filesystem browser or audio routes."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Lock
import time
from urllib.parse import urlsplit

from dashboard.snapshot import WEB, snapshot

CACHE = {}
LOCK = Lock()
ASSETS = {
    "/": ("portable.html", "text/html"),
    "/index.html": ("portable.html", "text/html"),
    "/portable.js": ("portable.js", "text/javascript"),
    "/portable.css": ("portable.css", "text/css"),
}


def get_snapshot():
    with LOCK:
        if time.monotonic() >= CACHE.get("until", 0):
            CACHE.update(data=snapshot(), until=time.monotonic() + 5)
        return CACHE["data"]


class Handler(BaseHTTPRequestHandler):
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/snapshot":
            body = json.dumps(get_snapshot(), ensure_ascii=False, allow_nan=False).encode("utf-8")
            mime = "application/json"
        elif path in ASSETS:
            name, mime = ASSETS[path]
            body = (WEB / name).read_bytes()
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "private, no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8890)
    args = parser.parse_args()
    with ThreadingHTTPServer((args.host, args.port), Handler) as http:
        print(f"音色筛选看板 http://{args.host}:{http.server_port}", flush=True)
        http.serve_forever()


if __name__ == "__main__":
    main()
