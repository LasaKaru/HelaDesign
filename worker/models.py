"""The AI models. Each one is loaded on first use and only if its files are already on this PC."""

from __future__ import annotations

import gc
import importlib.util
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

# One model runs at a time. Two at once would only compete for the same GPU memory.
LOCK = threading.Lock()


@dataclass(frozen=True)
class Model:
    """A model repository and what LayerForge needs from it."""

    repo: str
    licence: str
    size_gb: float
    packages: tuple[str, ...]
    files: tuple[str, ...] = ()  # empty = the whole repository
    gated: bool = False  # needs a Hugging Face account that has accepted the terms


MODELS = {
    "lama": Model("Carve/LaMa-ONNX", "Apache 2.0", 0.2, ("onnxruntime",), ("lama_fp32.onnx",)),
    "sam2": Model("facebook/sam2.1-hiera-small", "Apache 2.0", 0.2, ("torch", "transformers"),
                  ("config.json", "model.safetensors", "*processor_config.json")),
    "dino": Model("IDEA-Research/grounding-dino-base", "Apache 2.0", 0.9, ("torch", "transformers"),
                  ("*.json", "model.safetensors", "vocab.txt")),
    "birefnet": Model("ZhengPeng7/BiRefNet", "MIT", 0.9, ("torch", "transformers", "timm", "kornia", "einops")),
    "sam3": Model("facebook/sam3", "SAM License (custom, read before selling)", 3.5, ("torch", "transformers"),
                  ("*.json", "model.safetensors", "*.txt"), gated=True),
    "qwen": Model("Qwen/Qwen-Image-Layered", "Apache 2.0", 58, ("torch", "transformers", "diffusers", "accelerate")),
}


def local_path(name: str) -> str | None:
    """Folder of a downloaded model, or None. Never starts a download."""
    m = MODELS[name]
    if any(importlib.util.find_spec(p) is None for p in m.packages) or importlib.util.find_spec("huggingface_hub") is None:
        return None
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(m.repo, allow_patterns=list(m.files) or None, local_files_only=True)
    except Exception:  # noqa: BLE001 - "not downloaded" has several exception types across versions
        return None


def is_ready(name: str) -> bool:
    path = local_path(name)
    if path is None:
        return False
    wanted = [f for f in MODELS[name].files if "*" not in f] or ["model_index.json" if name == "qwen" else "config.json"]
    return all(os.path.exists(os.path.join(path, f)) for f in wanted)


def features() -> list[str]:
    """What this PC can do right now."""
    ready = {n: is_ready(n) for n in MODELS}
    found = []
    if ready["sam3"] or (ready["dino"] and ready["sam2"]):
        found.append("segment_text")
    if ready["sam2"]:
        found.append("segment_click")
    if ready["birefnet"]:
        found.append("refine")
    if ready["lama"]:
        found.append("inpaint")
    if ready["qwen"] and device() == "cuda":
        found.append("decompose")
    return found


def device() -> str:
    if importlib.util.find_spec("torch") is None:
        return "cpu"
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class Store:
    """Loaded models. The big one never shares the GPU with the others."""

    loaded: dict[str, object] = field(default_factory=dict)

    def get(self, name: str, load: Callable[[str], object]) -> object:
        if name not in self.loaded:
            if name == "qwen" or "qwen" in self.loaded:
                self.clear()
            path = local_path(name)
            if path is None:
                raise ModelMissing(name)
            self.loaded[name] = load(path)
        return self.loaded[name]

    def clear(self) -> None:
        self.loaded.clear()
        gc.collect()
        if device() == "cuda":
            import torch

            torch.cuda.empty_cache()


class ModelMissing(Exception):
    def __init__(self, name: str) -> None:
        super().__init__(f"The model {MODELS[name].repo} is not on this PC yet. Run download_models.py.")


STORE = Store()


# ---- Finding objects by words ----


def segment_words(image: Image.Image, words: list[str], threshold: float = 0.4) -> list[tuple[str, float, np.ndarray]]:
    """(word, score, mask) for everything that matches one of the words."""
    return _sam3_words(image, words, threshold) if is_ready("sam3") else _dino_words(image, words, threshold)


def _sam3_words(image: Image.Image, words: list[str], threshold: float) -> list[tuple[str, float, np.ndarray]]:
    import torch

    def load(path: str) -> object:
        from transformers import Sam3Model, Sam3Processor

        return Sam3Processor.from_pretrained(path), Sam3Model.from_pretrained(path).to(device()).eval()

    processor, model = STORE.get("sam3", load)
    found = []
    for word in words:
        inputs = processor(images=image, text=word, return_tensors="pt").to(device())
        with torch.inference_mode():
            out = model(**inputs)
        r = processor.post_process_instance_segmentation(
            out, threshold=threshold, mask_threshold=0.5, target_sizes=[(image.height, image.width)])[0]
        for score, mask in zip(r["scores"], r["masks"], strict=True):
            found.append((word, float(score), mask.cpu().numpy() > 0))
    return found


def _dino_words(image: Image.Image, words: list[str], threshold: float) -> list[tuple[str, float, np.ndarray]]:
    """Grounding DINO finds boxes for the words, SAM 2.1 turns every box into a mask. No account needed."""
    import torch

    def load(path: str) -> object:
        from transformers import AutoProcessor, GroundingDinoForObjectDetection

        return AutoProcessor.from_pretrained(path), GroundingDinoForObjectDetection.from_pretrained(path).to(device()).eval()

    processor, model = STORE.get("dino", load)
    boxes = []
    for word in words:  # one word at a time, so a box never gets a mixture of two labels
        inputs = processor(images=image, text=word.lower().strip(" .") + ".", return_tensors="pt").to(device())
        with torch.inference_mode():
            out = model(**inputs)
        r = processor.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=threshold, text_threshold=0.25, target_sizes=[(image.height, image.width)])[0]
        for score, box in zip(r["scores"], r["boxes"], strict=True):
            x0, y0, x1, y1 = (float(v) for v in box)
            # A box around the whole picture is the background, not an object.
            if (x1 - x0) * (y1 - y0) < 0.92 * image.width * image.height:
                boxes.append((word, float(score), [x0, y0, x1, y1]))
    boxes = _drop_repeats(boxes)
    if not boxes:
        return []
    masks, _ = _sam2(image, boxes=[b for _, _, b in boxes])
    return [(w, s, m) for (w, s, _), m in zip(boxes, masks, strict=True) if m.any()]


def _drop_repeats(boxes: list[tuple[str, float, list[float]]], limit: float = 0.7) -> list[tuple[str, float, list[float]]]:
    def iou(a: list[float], b: list[float]) -> float:
        w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
        if w <= 0 or h <= 0:
            return 0
        both = w * h
        return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)

    kept: list[tuple[str, float, list[float]]] = []
    for item in sorted(boxes, key=lambda b: -b[1]):
        if all(iou(item[2], k[2]) < limit for k in kept):
            kept.append(item)
    return kept


# ---- Finding one object by clicks or a box ----


def segment_click(image: Image.Image, include: list[list[float]], exclude: list[list[float]], box: list[float] | None) -> np.ndarray:
    points = include + exclude
    labels = [1] * len(include) + [0] * len(exclude)
    if box or len(points) > 1:
        return _sam2(image, points=points, labels=labels, boxes=[box] if box else None)[0][0]

    # One click can mean a part or the whole, so SAM gives three answers, from small to large. It is often surest about
    # the part: one petal of a flower. A layer should hold the whole object, so the largest answer is looked at again,
    # now with a box around it, which gives a clean outline.
    answers, scores = _sam2(image, points=points, labels=labels)
    whole = _extent(answers[2])
    if whole:
        found, sure = _sam2(image, points=points, labels=labels, boxes=[whole])
        x, y = (min(max(int(v), 0), n - 1) for v, n in zip(points[0], image.size))
        if found[0][y, x] and sure[0] > 0.7:
            return found[0]
    return answers[int(scores.argmax())]


def _extent(mask: np.ndarray) -> list[float] | None:
    """A box around nearly all of a mask. Stray specks far away do not count."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    x0, x1 = np.percentile(xs, (0.5, 99.5))
    y0, y1 = np.percentile(ys, (0.5, 99.5))
    dx, dy = (x1 - x0) * 0.03 + 1, (y1 - y0) * 0.03 + 1
    h, w = mask.shape
    return [float(max(0, x0 - dx)), float(max(0, y0 - dy)), float(min(w - 1, x1 + dx)), float(min(h - 1, y1 + dy))]


def _sam2(image: Image.Image, points: list[list[float]] | None = None, labels: list[int] | None = None,
          boxes: list[list[float]] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Masks and how sure SAM is of each: one per box, or three (part, group, whole) for a single point alone."""
    import torch

    def load(path: str) -> object:
        from transformers import Sam2Model, Sam2Processor

        return Sam2Processor.from_pretrained(path), Sam2Model.from_pretrained(path).to(device()).eval()

    processor, model = STORE.get("sam2", load)
    several = not boxes and points is not None and len(points) == 1
    # Nesting: picture, object, then points.
    inputs = processor(images=image, return_tensors="pt",
                       input_points=[[points]] if points else None,
                       input_labels=[[labels]] if points else None,
                       input_boxes=[boxes] if boxes else None).to(device())
    with torch.inference_mode():
        out = model(**inputs, multimask_output=several)
    masks = processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"].cpu())[0]  # object, answer, h, w
    return masks.flatten(0, 1).numpy() > 0, out.iou_scores.cpu()[0].flatten().numpy()


# ---- Soft edges ----


def refine(image: Image.Image, mask: Image.Image) -> Image.Image:
    """Soft transparency for fur, needles and hair, limited to the neighbourhood of the given mask."""
    import torch
    from torchvision.transforms.functional import normalize, to_tensor

    def load(path: str) -> object:
        from transformers import AutoModelForImageSegmentation

        # BiRefNet ships its own model code. The code comes from the same downloaded folder as the weights.
        return AutoModelForImageSegmentation.from_pretrained(path, trust_remote_code=True).to(device()).eval().float()

    bounds = mask.point(lambda v: 255 if v > 127 else 0).getbbox()
    if bounds is None:
        return mask
    pad = max(12, max(bounds[2] - bounds[0], bounds[3] - bounds[1]) // 8)
    crop = (max(0, bounds[0] - pad), max(0, bounds[1] - pad), min(image.width, bounds[2] + pad), min(image.height, bounds[3] + pad))
    model = STORE.get("birefnet", load)
    x = to_tensor(image.crop(crop).resize((1024, 1024), Image.Resampling.BILINEAR))
    x = normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]).unsqueeze(0).to(device())
    with torch.inference_mode():
        alpha = model(x)[-1].sigmoid().cpu()[0, 0].numpy()
    soft = Image.fromarray((alpha * 255).astype(np.uint8)).resize((crop[2] - crop[0], crop[3] - crop[1]), Image.Resampling.BILINEAR)
    return limit_to_mask(np.asarray(soft), mask, crop)


def limit_to_mask(soft: np.ndarray, mask: Image.Image, crop: tuple[int, int, int, int]) -> Image.Image:
    """
    BiRefNet looks for the main subject on its own, which may include a neighbour or miss a part. Its answer is
    therefore only used in a band along the edge of the mask; deep inside and far outside, the mask decides.
    """
    from PIL import ImageFilter

    band = max(2, min(12, (crop[2] - crop[0]) // 40))
    hard = mask.crop(crop).point(lambda v: 255 if v > 127 else 0)
    inside = np.asarray(hard.filter(ImageFilter.MinFilter(band * 2 + 1)))
    near = np.asarray(hard.filter(ImageFilter.MaxFilter(band * 2 + 1)))
    out = np.where(inside > 0, 255, np.where(near > 0, soft, 0)).astype(np.uint8)
    # If the model saw a different subject altogether, the mask itself is the better answer.
    inner = np.asarray(hard) > 0
    if inner.any() and soft[inner].mean() < 128:
        out = np.asarray(hard)
    result = Image.new("L", mask.size, 0)
    result.paste(Image.fromarray(out), crop[:2])
    return result


# ---- Repairing ----

TILE = 512


def inpaint(image: Image.Image, hole: Image.Image) -> Image.Image:
    """Fills the hole with LaMa. Every pixel outside the hole is returned unchanged."""

    def load(path: str) -> object:
        import onnxruntime as ort

        wanted = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
        usable = [p for p in wanted if p in ort.get_available_providers()]
        return ort.InferenceSession(os.path.join(path, "lama_fp32.onnx"), providers=usable)

    session = STORE.get("lama", load)

    def run(rgb: np.ndarray, m: np.ndarray) -> np.ndarray:
        names = [i.name for i in session.get_inputs()]
        x = rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255
        out = session.run(None, {names[0]: x, names[1]: m.astype(np.float32)[None, None]})[0][0]
        out = out.transpose(1, 2, 0)
        return np.clip(out if out.max() > 2 else out * 255, 0, 255)  # exports differ: 0-1 or 0-255

    return inpaint_tiles(image, hole, run)


def inpaint_tiles(image: Image.Image, hole: Image.Image, run: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> Image.Image:
    """Repairs each hole in a square cut-out with enough surroundings, at full size if it fits into one tile."""
    result = np.asarray(image.convert("RGB")).copy()
    todo = np.asarray(hole.convert("L")) > 0
    h, w = todo.shape
    for x0, y0, x1, y1 in _regions(todo):
        if not todo[y0:y1, x0:x1].any():
            continue  # was already inside an earlier tile
        side = max(x1 - x0, y1 - y0)
        size = min(max(TILE, int(side * 1.6)), max(w, h))
        left = max(0, min((x0 + x1 - size) // 2, w - size))
        top = max(0, min((y0 + y1 - size) // 2, h - size))
        right, bottom = min(w, left + size), min(h, top + size)
        part, mask = result[top:bottom, left:right], todo[top:bottom, left:right]
        # Mirror small pictures up to a full square, which the model needs.
        pad = ((0, size - part.shape[0]), (0, size - part.shape[1]))
        square = np.pad(part, (*pad, (0, 0)), mode="symmetric")
        square_mask = np.pad(mask, pad, mode="symmetric")
        rgb = np.asarray(Image.fromarray(square).resize((TILE, TILE), Image.Resampling.LANCZOS))
        small = np.asarray(Image.fromarray(square_mask.astype(np.uint8) * 255).resize((TILE, TILE), Image.Resampling.BILINEAR)) > 0
        out = Image.fromarray(run(rgb, small).astype(np.uint8)).resize((size, size), Image.Resampling.LANCZOS)
        fixed = np.asarray(out)[: part.shape[0], : part.shape[1]]
        part[mask] = fixed[mask]
        todo[top:bottom, left:right] = False
    return Image.fromarray(result)


def _regions(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Boxes around the separate holes; boxes that would share a tile are joined."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return []
    cell = 32
    boxes: dict[tuple[int, int], list[int]] = {}
    for cy, cx in {(int(a), int(b)) for a, b in zip(ys // cell, xs // cell, strict=True)}:
        part = mask[cy * cell:(cy + 1) * cell, cx * cell:(cx + 1) * cell]
        py, px = np.nonzero(part)
        boxes[(cy, cx)] = [cx * cell + int(px.min()), cy * cell + int(py.min()), cx * cell + int(px.max()) + 1, cy * cell + int(py.max()) + 1]
    groups = list(boxes.values())
    merged = True
    while merged:
        merged = False
        for i in range(len(groups)):
            for k in range(len(groups) - 1, i, -1):
                a, b = groups[i], groups[k]
                if a[0] - cell <= b[2] and b[0] - cell <= a[2] and a[1] - cell <= b[3] and b[1] - cell <= a[3]:
                    groups[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del groups[k]
                    merged = True
    return [tuple(g) for g in groups]


# ---- Pro mode ----


def decompose(image: Image.Image, layers: int, resolution: int) -> list[Image.Image]:
    """Transparent layers, back to front."""

    def load(path: str) -> object:
        import torch
        from diffusers import QwenImageLayeredPipeline

        pipe = QwenImageLayeredPipeline.from_pretrained(path, torch_dtype=torch.bfloat16)
        pipe.enable_model_cpu_offload()  # slower, but needs less GPU memory
        return pipe

    pipe = STORE.get("qwen", load)
    out = pipe(image=image.convert("RGBA"), layers=layers, resolution=resolution, num_inference_steps=50,
               true_cfg_scale=4.0, negative_prompt=" ", cfg_normalize=True, use_en_prompt=True).images[0]
    return [i.convert("RGBA") for i in out]
