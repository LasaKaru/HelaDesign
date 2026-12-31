import os
import sys
from pathlib import Path

os.environ.setdefault("LAYERFORGE_TOKEN", "test-token")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).parent.parent))
