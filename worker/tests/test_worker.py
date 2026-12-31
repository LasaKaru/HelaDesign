"""The HTTP side, with stand-ins for the models."""

import base64
import io
import json
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import models
import worker

HEAD = {"X-Token": "test-token"}
client = TestClient(worker.app)


def png(size=(60, 40), color=(200, 30, 30), mode="RGB"):
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, "PNG")
    return buf.getvalue()


def opened(response):
    assert response.status_code == 200, response.text
    return Image.open(io.BytesIO(response.content))


def test_health_needs_no_token_but_everything_else_does():
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/features").status_code == 401
    for path in ("/segment/text", "/segment/click", "/refine", "/inpaint", "/decompose"):
        assert client.post(path, headers={"X-Token": "wrong"}).status_code == 401, path


def test_features_lists_nothing_without_downloaded_models(monkeypatch):
    monkeypatch.setattr(models, "local_path", lambda name: None)
    assert client.get("/features", headers=HEAD).json()["features"] == []


def test_segment_text(monkeypatch):
    mask = np.zeros((40, 60), bool)
    mask[10:20, 5:30] = True
    seen = {}

    def fake(image, words, threshold):
        seen.update(size=image.size, words=words, threshold=threshold)
        return [("gift", 0.9, mask), ("nothing", 0.5, np.zeros((40, 60), bool))]

    monkeypatch.setattr(models, "segment_words", fake)
    r = client.post("/segment/text", headers=HEAD, files={"image": png()}, data={"words": json.dumps(["gift", " "])})
    objects = r.json()["objects"]
    assert seen == {"size": (60, 40), "words": ["gift"], "threshold": 0.25}
    assert [(o["word"], o["box"]) for o in objects] == [("gift", [5, 10, 30, 20])]
    assert (np.asarray(Image.open(io.BytesIO(base64.b64decode(objects[0]["mask"])))) > 0).sum() == 250


@pytest.mark.parametrize("words", ["gift", "[]", '[" "]', json.dumps(["x"] * 41)])
def test_segment_text_refuses_bad_words(words):
    assert client.post("/segment/text", headers=HEAD, files={"image": png()}, data={"words": words}).status_code == 422


def test_segment_click(monkeypatch):
    seen = []
    monkeypatch.setattr(models, "segment_click", lambda *a: seen.append(a[1:]) or np.ones((40, 60), bool))
    r = client.post("/segment/click", headers=HEAD, files={"image": png()},
                    data={"selection": json.dumps({"include": [[3, 4]], "exclude": [], "box": [1, 2, 30, 20]})})
    assert opened(r).size == (60, 40)
    assert seen == [([[3.0, 4.0]], [], [1.0, 2.0, 30.0, 20.0])]
    for bad in ("{}", "x", '{"include": [[1]]}', '{"box": [1, 2]}', "[]"):
        assert client.post("/segment/click", headers=HEAD, files={"image": png()}, data={"selection": bad}).status_code == 422, bad


def test_inpaint_and_refine_check_the_input(monkeypatch):
    monkeypatch.setattr(models, "inpaint", lambda i, m: i)
    monkeypatch.setattr(models, "refine", lambda i, m: m)
    for path in ("/inpaint", "/refine"):
        good = {"image": png(), "mask": png(mode="L", color=255)}
        assert opened(client.post(path, headers=HEAD, files=good)).size == (60, 40)
        assert client.post(path, headers=HEAD, files={**good, "mask": png((9, 9), 255, "L")}).status_code == 422
        assert client.post(path, headers=HEAD, files={**good, "image": b"not a picture"}).status_code == 422


def test_decompose_returns_a_zip(monkeypatch):
    monkeypatch.setattr(models, "decompose", lambda i, n, r: [Image.new("RGBA", (r, r)) for _ in range(n)])
    r = client.post("/decompose", headers=HEAD, files={"image": png()}, data={"layers": 3})
    assert zipfile.ZipFile(io.BytesIO(r.content)).namelist() == ["00.png", "01.png", "02.png"]
    assert client.post("/decompose", headers=HEAD, files={"image": png()}, data={"layers": 99}).status_code == 422


@pytest.mark.parametrize(("error", "status", "text"), [
    (RuntimeError("CUDA out of memory. Tried to allocate"), 507, "graphics card"),
    (models.ModelMissing("lama"), 503, "download_models.py"),
    (ValueError("odd"), 500, "odd"),
])
def test_failures_are_explained_and_the_worker_keeps_running(monkeypatch, error, status, text):
    def fail(*_):
        raise error

    monkeypatch.setattr(models, "inpaint", fail)
    files = {"image": png(), "mask": png(mode="L", color=255)}
    r = client.post("/inpaint", headers=HEAD, files=files)
    assert r.status_code == status
    assert text in r.json()["detail"]
    monkeypatch.setattr(models, "inpaint", lambda i, m: i)
    assert client.post("/inpaint", headers=HEAD, files=files).status_code == 200


@pytest.mark.parametrize("size", [(300, 200), (513, 512), (1500, 700), (20, 900)])
def test_inpaint_tiles_change_only_the_hole(size):
    rng = np.random.default_rng(1)
    src = Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8))
    hole = np.zeros((size[1], size[0]), np.uint8)
    hole[5:30, 2:18] = 255
    hole[-20:, -9:] = 255
    calls = []

    def fake(rgb, mask):
        assert rgb.shape == (512, 512, 3)
        assert mask.shape == (512, 512)
        assert mask.any()
        calls.append(1)
        return np.full((512, 512, 3), 77.0)

    out = np.asarray(models.inpaint_tiles(src, Image.fromarray(hole), fake))
    assert (out[hole > 0] == 77).all()
    assert (out[hole == 0] == np.asarray(src)[hole == 0]).all()
    assert 1 <= len(calls) <= 2


def test_a_pile_of_objects_is_not_one_object():
    pile = [0, 0, 100, 100]
    boxes = [("star", 0.3, pile), ("ball", 0.35, pile), ("star", 0.4, [10, 10, 30, 30]), ("woman", 0.8, [200, 0, 300, 100]), ("flower", 0.5, [210, 10, 230, 30])]
    assert [b[1] for b in models._drop_groups(boxes)] == [0.4, 0.8, 0.5]  # the flower is part of the woman, not a second woman


@pytest.mark.parametrize("length", [10, 1024, 1025, 3000])
def test_tiles_cover_everything(length):
    starts = models._starts(length, 1024, 64)
    seen = np.zeros(length, bool)
    for s in starts:
        assert s >= 0
        seen[s:s + 1024] = True
    assert seen.all()
    assert max(starts) + 1024 <= max(length, 1024)


def test_repeated_boxes_are_dropped():
    boxes = [("star", 0.5, [0, 0, 10, 10]), ("ornament", 0.9, [0, 0, 10, 11]), ("gift", 0.4, [50, 50, 60, 60])]
    assert [b[0] for b in models._drop_repeats(boxes)] == ["ornament", "gift"]


def test_dots_of_an_undecided_model_are_removed():
    torch = pytest.importorskip("torch")
    logits = torch.full((1, 1, 64, 64), -4.0)
    logits[0, 0, 10:40, 10:30] = 5  # the object
    logits[0, 0, 20, 30:36] = 3  # a tip of one pixel
    logits[0, 0, 24::6, 14:28:6] = 0.2
    logits[0, 0, 4::4, 44::4] = 0.2  # loose dots
    logits[0, 0, 20:30:3, 18:26:3] = -0.2  # dotted holes
    out = models._calm(logits)[0, 0] > 0
    assert out[10:40, 10:30].all()
    assert out[20, 30:32].all()
    assert not out[:, 40:].any()
