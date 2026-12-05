"""Repository and retained local retrieval model defaults; no loading or downloads."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BGE_MODEL_DIR = ROOT / ".cache" / "models" / "bge-small-zh-v1.5"
