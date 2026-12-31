# AI models

LayerForge works without these models. They help with photos and busy backgrounds, where the built-in methods reach their limits.

| Model | What it adds | Size | Licence |
|---|---|---|---|
| SAM 2.1 [large](https://huggingface.co/facebook/sam2.1-hiera-large) and [small](https://huggingface.co/facebook/sam2.1-hiera-small) | Cuts out what you click, and finds separate objects by itself | 1.1 GB | Apache 2.0 |
| [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-base) | Finds objects by words, together with SAM 2.1 | 0.9 GB | Apache 2.0 |
| [ViTMatte](https://huggingface.co/hustvl/vitmatte-small-composition-1k) | Exact cut lines: soft edges, fur, needles, hair | 0.1 GB | Apache 2.0 |
| [LaMa](https://huggingface.co/Carve/LaMa-ONNX) | Natural background repair | 0.2 GB | Apache 2.0 |
| [SAM 3](https://huggingface.co/facebook/sam3) (optional) | Finds objects by words more reliably | 3.5 GB | SAM License. It has its own terms, so read them before you sell anything made with it. |
| [Qwen-Image-Layered](https://huggingface.co/Qwen/Qwen-Image-Layered) (optional) | Pro mode: completes hidden parts | 58 GB | Apache 2.0 |

They work without a graphics card, but slowly: pictures of about 600 x 500 with 10 to 35 objects took two to seven minutes on four processor cores, two pictures at a time. Qwen-Image-Layered needs a large graphics card.

The large SAM 2.1 draws cleaner outlines and is preferred when both are there. The small one redraws each outline on an enlarged cut-out, where the large one would take too long without a graphics card.

The sizes are approximate. Check each licence on the model's page before a commercial release; terms can change.

## Installing

1. Install [Python 3.12](https://www.python.org/downloads/).
2. Run `setup-ai.ps1` from the LayerForge folder. For an NVIDIA graphics card, add the CUDA version that [pytorch.org](https://pytorch.org/get-started/locally/) names, for example:

   ```powershell
   powershell -ExecutionPolicy Bypass -File setup-ai.ps1 -Cuda cu128
   ```

   In a source checkout, use `scripts/setup.ps1 -Ai -Cuda cu128` instead.
3. Start LayerForge, click the AI text at the bottom right, then **Download**.

### SAM 3

SAM 3 needs a Hugging Face account that has accepted Meta's terms on the model page. In the `worker` folder:

```powershell
.venv\Scripts\hf auth login
```

```powershell
.venv\Scripts\python download_models.py sam3
```

LayerForge prefers SAM 3 over Grounding DINO when both are there.

## Privacy

The models run in a separate program on your PC. It accepts connections from this PC only and needs a password that changes every time. Your pictures are not sent anywhere. The internet is used only to download models.
