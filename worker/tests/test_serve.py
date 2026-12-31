"""Starts the worker the way the app does."""

import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

SERVE = Path(__file__).parent.parent / "serve.py"


def test_answers_as_soon_as_it_names_its_port_and_stops_with_the_app():
    env = os.environ | {"LAYERFORGE_TOKEN": "secret"}
    p = subprocess.Popen([sys.executable, str(SERVE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, text=True)
    try:
        port = int(p.stdout.readline().removeprefix("PORT "))
        request = urllib.request.Request(f"http://127.0.0.1:{port}/features", headers={"X-Token": "secret"})
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=30) as answer:
            assert "features" in json.load(answer)
        p.stdin.close()
        assert p.wait(timeout=20) == 0
    finally:
        p.kill()
