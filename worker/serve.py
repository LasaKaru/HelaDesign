"""
Starts the worker for the desktop app: picks a free port, prints it, and stops when the app closes or crashes.
For development, "uvicorn worker:app --port 8765" works too.
"""

import os
import socket
import sys
import threading

import uvicorn


def stop_with_parent() -> None:
    # The app holds the other end of this pipe. It closes when the app ends, even after a crash.
    while sys.stdin.buffer.read(4096):
        pass
    os._exit(0)


class Server(uvicorn.Server):
    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets)
        # Only now does the port answer. The app sends its first request as soon as it reads this line.
        if self.started:
            print(f"PORT {sockets[0].getsockname()[1]}", flush=True)


if __name__ == "__main__":
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    threading.Thread(target=stop_with_parent, daemon=True).start()
    Server(uvicorn.Config("worker:app", log_level="warning")).run(sockets=[sock])
