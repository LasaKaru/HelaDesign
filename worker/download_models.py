"""
Downloads the AI models once. After that the worker runs offline.

python download_models.py              Standard mode (about 2.3 GB, no account needed)
python download_models.py sam3         SAM 3, finds objects by words more reliably (needs a Hugging Face account)
python download_models.py qwen         Pro mode (about 58 GB, for graphics cards with 24 GB or more)
"""

import argparse
import sys

from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError

from models import MODELS

STANDARD = ["lama", "sam2", "sam2_large", "dino", "vitmatte"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="*", default=STANDARD, help=f"any of: {', '.join(MODELS)} (default: {' '.join(STANDARD)})")
    names = p.parse_args().models
    if unknown := [n for n in names if n not in MODELS]:
        p.error(f"unknown model: {', '.join(unknown)}")
    for n in names:
        m = MODELS[n]
        print(f"\n{m.repo}  (about {m.size_gb} GB, licence: {m.licence})", flush=True)
        try:
            # huggingface_hub shows progress, continues broken downloads and verifies the files.
            snapshot_download(m.repo, allow_patterns=list(m.files) or None)
        except GatedRepoError:
            print(f"Open https://huggingface.co/{m.repo}, accept the terms, run 'hf auth login', then try again.", file=sys.stderr)
            return 1
    print("\nDone. The models are ready to use.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
