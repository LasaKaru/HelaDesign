"""Speaks the worker's HTTP protocol with plain Python, so the .NET tests need neither packages nor models."""

import base64
import email
import email.policy
import io
import json
import os
import struct
import sys
import threading
import zipfile
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def png(w, h, pixel, channels=1):
    """pixel(x, y) gives a tuple; 1 channel = grey, 4 = RGBA."""
    raw = b"".join(b"\0" + b"".join(bytes(pixel(x, y)) for x in range(w)) for y in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    head = struct.pack(">IIBBBBB", w, h, 8, {1: 0, 4: 6}[channels], 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, kind="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def check(self):
        if self.headers.get("X-Token") == os.environ["LAYERFORGE_TOKEN"]:
            return True
        self.reply(401, b'{"detail": "bad token"}')
        return False

    def do_GET(self):
        if self.check():
            self.reply(200, json.dumps({"features": ["segment_text", "segment_click", "inpaint", "decompose"], "device": "cpu"}).encode())

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if not self.check():
            return
        head = f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode()
        parts = {p.get_param("name", header="content-disposition"): p.get_payload(decode=True)
                 for p in email.message_from_bytes(head + body, policy=email.policy.HTTP).iter_parts()}
        w, h = struct.unpack(">II", parts["image"][16:24])
        if self.path == "/segment/text":
            words = json.loads(parts["words"])
            mask = base64.b64encode(png(w, h, lambda x, y: (255 if x < 10 else 0,))).decode()
            self.reply(200, json.dumps({"objects": [{"word": k, "score": 0.9, "box": [0, 0, 10, h], "mask": mask} for k in words]}).encode())
        elif self.path == "/segment/all":
            assert struct.unpack(">II", parts["skip"][16:24]) == (w, h)
            mask = base64.b64encode(png(w, h, lambda x, y: (255 if y < 10 else 0,))).decode()
            self.reply(200, json.dumps({"objects": [{"word": "", "score": 0.8, "box": [0, 0, w, 10], "mask": mask}]}).encode())
        elif self.path == "/segment/click":
            s = json.loads(parts["selection"])
            x0, y0 = s["include"][0]
            self.reply(200, png(w, h, lambda x, y: (255 if abs(x - x0) < 5 and abs(y - y0) < 5 else 0,)), "image/png")
        elif self.path == "/inpaint":
            if w == 64:  # lets a test see what happens when the repair fails
                self.reply(507, json.dumps({"detail": "The graphics card ran out of memory."}).encode())
                return
            self.reply(200, png(w, h, lambda x, y: (199, 2, 3, 255), 4), "image/png")
        elif self.path == "/decompose":
            if parts["layers"] == b"9":
                self.reply(507, json.dumps({"detail": "The graphics card ran out of memory."}).encode())
                return
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr("01.png", png(w, h, lambda x, y: (0, 0, 255, 255 if x < 10 else 0), 4))
                z.writestr("00.png", png(w, h, lambda x, y: (250, 0, 0, 255), 4))
            self.reply(200, buf.getvalue(), "application/zip")
        elif self.path == "/refine":
            print("RuntimeError: simulated crash", file=sys.stderr, flush=True)
            os._exit(3)

    def log_message(self, *_):
        pass


def stop_with_parent():
    while sys.stdin.buffer.read(4096):
        pass
    os._exit(0)


threading.Thread(target=stop_with_parent, daemon=True).start()
server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
print(f"PORT {server.server_port}", flush=True)
server.serve_forever()
