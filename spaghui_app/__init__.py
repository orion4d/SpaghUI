"""SpaghUI application package."""

import sys
from pathlib import Path


# Installed nodes can still import the shared modules by their original names.
_app_dir = str(Path(__file__).resolve().parent)
if _app_dir not in sys.path:
    sys.path.insert(1, _app_dir)
