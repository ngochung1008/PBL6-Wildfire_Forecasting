"""Serve the local atlas while denying credential and dependency files."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent


class AtlasHandler(SimpleHTTPRequestHandler):
    def permitted(self):
        parts = Path(unquote(urlsplit(self.path).path)).parts
        if any(part.startswith(".") and part not in ("/", "\\") for part in parts):
            self.send_error(404)
            return False
        return True

    def do_GET(self):
        if self.permitted():
            super().do_GET()

    def do_HEAD(self):
        if self.permitted():
            super().do_HEAD()

    def list_directory(self, path):
        self.send_error(404)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(AtlasHandler, directory=str(ROOT)))
    print(f"Atlas: http://127.0.0.1:{args.port}/index.html", flush=True)
    server.serve_forever()
