"""
Runs the real model code from transformers with tiny, untrained models. The answers are meaningless, but wrong
argument names, shapes or output fields would fail here. Nothing is downloaded.
"""

import json

import numpy as np
import pytest
from PIL import Image

import models

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

IMAGE = Image.fromarray(np.random.default_rng(0).integers(0, 256, (90, 140, 3), dtype=np.uint8))


@pytest.fixture(autouse=True)
def folders(tmp_path, monkeypatch):
    models.STORE.loaded.clear()
    monkeypatch.setattr(models, "local_path", lambda name: str(tmp_path / name) if (tmp_path / name).exists() else None)
    yield tmp_path
    models.STORE.loaded.clear()


def tiny_sam2(path):
    from transformers import Sam2Config, Sam2ImageProcessor, Sam2Model, Sam2Processor

    config = Sam2Config(
        vision_config={
            "backbone_config": {"model_type": "sam2_hiera_det_model", "hidden_size": 8, "num_attention_heads": 1, "image_size": [64, 64],
                                "blocks_per_stage": [1, 1, 2, 1], "embed_dim_per_stage": [8, 16, 32, 64], "num_attention_heads_per_stage": [1, 1, 1, 1],
                                "window_size_per_stage": [4, 4, 4, 4], "global_attention_blocks": [3],
                                "window_positional_embedding_background_size": [4, 4]},
            "backbone_channel_list": [64, 32, 16, 8], "backbone_feature_sizes": [[16, 16], [8, 8], [4, 4]], "fpn_hidden_size": 32,
        },
        prompt_encoder_config={"hidden_size": 32, "image_size": 64, "patch_size": 16, "mask_input_channels": 8},
        mask_decoder_config={"hidden_size": 32, "num_attention_heads": 2, "mlp_dim": 32, "iou_head_hidden_dim": 32},
    )
    Sam2Model(config).save_pretrained(path)
    Sam2Processor(Sam2ImageProcessor(size={"height": 64, "width": 64}), target_size=64).save_pretrained(path)


@pytest.mark.parametrize(("include", "exclude", "box"), [
    ([[20, 30]], [], None),
    ([[20, 30], [50, 40]], [[100, 80]], None),
    ([], [], [10, 10, 80, 70]),
    ([[20, 30]], [], [10, 10, 80, 70]),
])
def test_sam2_click(folders, include, exclude, box):
    tiny_sam2(folders / "sam2")
    mask = models.segment_click(IMAGE, include, exclude, box)
    assert mask.shape == (90, 140)
    assert mask.dtype == bool


def test_sam2_gives_one_mask_per_box(folders):
    tiny_sam2(folders / "sam2")
    masks, scores = models._sam2(IMAGE, boxes=[[0, 0, 20, 20], [10, 10, 60, 60], [5, 5, 90, 80]])
    assert [m.shape for m in masks] == [(90, 140)] * 3
    assert len(scores) == 3


def bert_tokenizer(path):
    from transformers import BertTokenizerFast

    path.mkdir(parents=True, exist_ok=True)
    (path / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", "?", "gift", "box", "star"]))
    return BertTokenizerFast(vocab=str(path / "vocab.txt")) if transformers.__version__ >= "5" else BertTokenizerFast(str(path / "vocab.txt"))


def test_a_click_takes_the_whole_object_not_the_part_sam_is_surest_about(monkeypatch):
    part, whole = np.zeros((90, 100), bool), np.zeros((90, 100), bool)
    part[40:50, 40:50] = True
    whole[20:70, 20:80] = True
    whole[88, 99] = True  # a stray speck must not stretch the box
    calls = []

    def sam(image, points=None, labels=None, boxes=None):
        calls.append(boxes)
        return (np.stack([whole]), np.array([0.95])) if boxes else (np.stack([part, part, whole]), np.array([0.9, 0.5, 0.05]))

    monkeypatch.setattr(models, "_sam2", sam)
    assert models.segment_click(IMAGE.resize((100, 90)), [[45, 45]], [], None).sum() == whole.sum()
    assert calls[1][0][2] < 85 and calls[1][0][3] < 75
    monkeypatch.setattr(models, "_sam2", lambda *a, boxes=None, **k: (np.stack([whole]), np.array([0.3])) if boxes else sam(None))
    assert models.segment_click(IMAGE.resize((100, 90)), [[45, 45]], [], None).sum() == part.sum()  # unsure, so the sure part


def test_grounding_dino_then_sam2(folders, monkeypatch):
    from transformers import GroundingDinoConfig, GroundingDinoForObjectDetection, GroundingDinoImageProcessor, GroundingDinoProcessor

    config = GroundingDinoConfig(
        backbone_config={"model_type": "swin", "embed_dim": 8, "depths": [1, 1, 1, 1], "num_heads": [1, 1, 1, 1], "window_size": 2,
                         "image_size": 64, "out_features": ["stage2", "stage3", "stage4"]},
        text_config={"model_type": "bert", "vocab_size": 10, "hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 16},
        d_model=32, encoder_layers=1, decoder_layers=2, encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32,
        decoder_ffn_dim=32, num_queries=12, num_feature_levels=4,
    )
    path = folders / "dino"
    GroundingDinoProcessor(GroundingDinoImageProcessor(size={"shortest_edge": 64, "longest_edge": 100}), bert_tokenizer(path)).save_pretrained(path)
    GroundingDinoForObjectDetection(config).save_pretrained(path)
    tiny_sam2(folders / "sam2")
    monkeypatch.setattr(models, "is_ready", lambda name: name in ("sam2", "dino"))

    found = models.segment_words(IMAGE, ["gift box", "star"], threshold=0.0)
    assert all(w in ("gift box", "star") and 0 <= s <= 1 and m.shape == (90, 140) for w, s, m in found)


def test_lama_onnx(folders):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper

    # Same interface as the real file: picture and mask in, picture out. This one paints the hole mid grey.
    graph = helper.make_graph(
        [helper.make_node("Constant", [], ["one"], value=helper.make_tensor("v1", TensorProto.FLOAT, [], [1.0])),
         helper.make_node("Constant", [], ["grey"], value=helper.make_tensor("v2", TensorProto.FLOAT, [], [127.5])),
         helper.make_node("Constant", [], ["full"], value=helper.make_tensor("v3", TensorProto.FLOAT, [], [255.0])),
         helper.make_node("Sub", ["one", "mask"], ["keep"]), helper.make_node("Mul", ["image", "keep"], ["a"]),
         helper.make_node("Mul", ["a", "full"], ["b"]), helper.make_node("Mul", ["mask", "grey"], ["c"]), helper.make_node("Add", ["b", "c"], ["output"])],
        "fake_lama",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 512, 512]), helper.make_tensor_value_info("mask", TensorProto.FLOAT, [1, 1, 512, 512])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 512, 512])])
    (folders / "lama").mkdir()
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9), folders / "lama" / "lama_fp32.onnx")

    hole = Image.new("L", IMAGE.size, 0)
    hole.paste(255, (40, 30, 80, 60))
    out = np.asarray(models.inpaint(IMAGE, hole))
    assert abs(int(out[45, 60, 0]) - 127) <= 1
    outside = np.asarray(hole) == 0
    assert (out[outside] == np.asarray(IMAGE)[outside]).all()


def tiny_vitmatte(path):
    from transformers import VitDetConfig, VitMatteConfig, VitMatteForImageMatting, VitMatteImageProcessor

    backbone = VitDetConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=2, image_size=64, patch_size=16, num_channels=4,
                            out_features=["stage1"], residual_block_indices=[], window_block_indices=[])
    VitMatteForImageMatting(VitMatteConfig(backbone_config=backbone, hidden_size=16, fusion_hidden_sizes=[16, 16, 8, 8])).save_pretrained(path)
    VitMatteImageProcessor().save_pretrained(path)


@pytest.mark.parametrize("size", [(140, 90), (1300, 700)])
def test_cut_line_only_changes_near_the_outline(folders, size):
    tiny_sam2(folders / "sam2")
    tiny_vitmatte(folders / "vitmatte")
    w, h = size
    mask = Image.new("L", size, 0)
    mask.paste(255, (w // 4, h // 4, w * 3 // 4, h * 3 // 4))
    out = np.asarray(models.refine(IMAGE.resize(size), mask))
    assert out.shape == (h, w)
    assert out[h // 2, w // 2] == 255
    assert out[2, 2] == 0
    empty = Image.new("L", size, 0)
    assert np.asarray(models.refine(IMAGE.resize(size), empty)).max() == 0


def test_every_object_has_the_size_of_the_picture(folders):
    tiny_sam2(folders / "sam2")
    for score, mask in models.segment_all(IMAGE):
        assert mask.shape == (90, 140) and mask.any() and score > 0
    assert models.segment_all(IMAGE, skip=np.ones((90, 140), bool)) == []



def test_sam3_calling_convention():
    """SAM 3 is too large to build in miniature, so only the names used by the worker are checked."""
    import inspect

    from transformers import Sam3Model, Sam3Processor

    assert {"images", "text", "return_tensors"} <= set(inspect.signature(Sam3Processor.__call__).parameters)
    assert {"threshold", "mask_threshold", "target_sizes"} <= set(inspect.signature(Sam3Processor.post_process_instance_segmentation).parameters)
    assert hasattr(Sam3Model, "from_pretrained")


def test_qwen_calling_convention():
    import inspect

    diffusers = pytest.importorskip("diffusers")
    names = set(inspect.signature(diffusers.QwenImageLayeredPipeline.__call__).parameters)
    assert {"image", "layers", "resolution", "num_inference_steps", "true_cfg_scale", "negative_prompt", "cfg_normalize", "use_en_prompt"} <= names
