"""
LayerForge AI worker.

run: uvicorn worker:app --host 127.0.0.1 --port 8765

The WPF app starts this program, listens only on this PC and sends a random token with every call.
"""

from __future__ import annotations

import base64
import io
import json
import os
import secrets
import zipfile
from collections.abc import Callable
from typing import Annotated, TypeVar

import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Response, UploadFile
from PIL import Image, UnidentifiedImageError

import models

TOKEN = os.environ["LAYERFORGE_TOKEN"]  # random value the app creates at start-up
MAX_PIXELS = 50_000_000
T = TypeVar("T")

app = FastAPI(title="LayerForge AI worker")


def check(x_token: Annotated[str | None, Header()] = None) -> None:
    if x_token is None or not secrets.compare_digest(x_token.encode(), TOKEN.encode()):
        raise HTTPException(401, "bad token")


Checked = [Depends(check)]


def read_image(upload: UploadFile, mode: str) -> Image.Image:
    try:
        img = Image.open(upload.file)
        if img.width * img.height > MAX_PIXELS:
            raise HTTPException(413, "the picture is too large")
        return img.convert(mode)
    except (UnidentifiedImageError, OSError) as e:
        raise HTTPException(422, "not a readable picture") from e


def same_size(image: Image.Image, mask: Image.Image) -> None:
    if image.size != mask.size:
        raise HTTPException(422, f"picture {image.size} and mask {mask.size} have different sizes")


def run(job: Callable[[], T]) -> T:
    """One job at a time, with messages a user can act on."""
    with models.LOCK:
        try:
            return job()
        except models.ModelMissing as e:
            raise HTTPException(503, str(e)) from e
        except Exception as e:
            # torch.cuda.OutOfMemoryError, without importing torch just to name it
            if type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower():
                models.STORE.clear()
                raise HTTPException(507, "The graphics card ran out of memory. Use a smaller resolution or fewer layers, "
                                         "or close other programs that use the graphics card.") from e
            raise HTTPException(500, f"{type(e).__name__}: {e}") from e


def png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG", compress_level=1)
    return buf.getvalue()


def mask_png(mask: np.ndarray) -> bytes:
    return png(Image.fromarray(mask.astype(np.uint8) * 255))


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/features", dependencies=Checked)
def features() -> dict:
    return {"features": models.features(), "device": models.device()}


@app.post("/segment/text", dependencies=Checked)
def segment_text(image: Annotated[UploadFile, File()], words: Annotated[str, Form()], threshold: Annotated[float, Form()] = 0.25) -> dict:
    """words is a JSON list, for example ["gift box", "red bauble"]."""
    try:
        wanted = [str(w).strip() for w in json.loads(words) if str(w).strip()]
    except (ValueError, TypeError) as e:
        raise HTTPException(422, "words must be a JSON list") from e
    if not 1 <= len(wanted) <= 40:
        raise HTTPException(422, "give 1 to 40 words")
    src = read_image(image, "RGB")
    found = run(lambda: models.segment_words(src, wanted, threshold))
    return {"objects": objects(found)}


@app.post("/segment/all", dependencies=Checked)
def segment_all(image: Annotated[UploadFile, File()], skip: Annotated[UploadFile | None, File()] = None) -> dict:
    """Everything that stands on its own, without names. White parts of skip need no answer."""
    src = read_image(image, "RGB")
    done = None
    if skip is not None:
        m = read_image(skip, "L")
        same_size(src, m)
        done = np.asarray(m) > 127
    return {"objects": objects([("", score, mask) for score, mask in run(lambda: models.segment_all(src, done))])}


def objects(found: list) -> list[dict]:
    result = []
    for word, score, mask in found:
        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            continue
        result.append({
            "word": word, "score": score, "mask": base64.b64encode(mask_png(mask)).decode(),
            "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
        })
    return result


@app.post("/segment/click", dependencies=Checked)
def segment_click(image: Annotated[UploadFile, File()], selection: Annotated[str, Form()]) -> Response:
    """selection is JSON: {"include": [[x, y]], "exclude": [[x, y]], "box": [left, top, right, bottom] or null}."""
    try:
        s = json.loads(selection)
        include, exclude = ([[float(x), float(y)] for x, y in s.get(k) or []] for k in ("include", "exclude"))
        box = [float(v) for v in s["box"]] if s.get("box") else None
        if box is not None and len(box) != 4:
            raise ValueError
    except (ValueError, TypeError, KeyError, AttributeError) as e:
        raise HTTPException(422, "selection is not valid") from e
    if not include and box is None:
        raise HTTPException(422, "click on the object or draw a box around it")
    src = read_image(image, "RGB")
    mask = run(lambda: models.segment_click(src, include, exclude, box))
    return Response(mask_png(mask), media_type="image/png")


@app.post("/refine", dependencies=Checked)
def refine(image: Annotated[UploadFile, File()], mask: Annotated[UploadFile, File()]) -> Response:
    src, m = read_image(image, "RGB"), read_image(mask, "L")
    same_size(src, m)
    return Response(png(run(lambda: models.refine(src, m))), media_type="image/png")


@app.post("/inpaint", dependencies=Checked)
def inpaint(image: Annotated[UploadFile, File()], mask: Annotated[UploadFile, File()]) -> Response:
    src, m = read_image(image, "RGB"), read_image(mask, "L")
    same_size(src, m)
    return Response(png(run(lambda: models.inpaint(src, m))), media_type="image/png")


@app.post("/decompose", dependencies=Checked)
def decompose(image: Annotated[UploadFile, File()], layers: Annotated[int, Form()] = 6,
              resolution: Annotated[int, Form()] = 640) -> Response:
    if resolution not in (640, 1024) or not 2 <= layers <= 12:
        raise HTTPException(422, "resolution must be 640 or 1024, layers 2-12")
    src = read_image(image, "RGBA")
    out = run(lambda: models.decompose(src, layers, resolution))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for i, layer in enumerate(out):
            z.writestr(f"{i:02d}.png", png(layer))
    return Response(buf.getvalue(), media_type="application/zip")
