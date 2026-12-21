"""SDXL tiled refinement is available when both optional node packs are installed."""
from pathlib import Path


packages = Path(__file__).resolve().parents[1]
if all((packages / name / "__init__.py").is_file() for name in ("ultimate_sd_upscale", "sdxl")):
    from .process import NODE
else:
    NODE = None
