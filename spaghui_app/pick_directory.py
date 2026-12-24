"""Open a native file or folder picker on the computer hosting SpaghUI."""
import json
import sys
from pathlib import Path
from tkinter import Tk, filedialog


if __name__ == "__main__":
    start = Path(sys.argv[1])
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        options = {
            "parent": root, "title": sys.argv[2] if len(sys.argv) > 2 else "Choose Directory",
            "initialdir": str(start if start.is_dir() else Path.home()),
        }
        mode = sys.argv[3] if len(sys.argv) > 3 else "directory"
        if mode == "image":
            path = filedialog.askopenfilename(
                **options, filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.tif *.tiff *.bmp *.gif *.avif"),
                                      ("All files", "*.*")])
        elif mode in ("audio", "video", "depth"):
            patterns = sys.argv[4]
            if sys.platform != "win32":
                patterns += " " + patterns.upper()
            filters = [(mode.title() + " files", patterns)]
            if mode == "audio":
                filters.append(("All files", "*.*"))
            path = filedialog.askopenfilename(**options, filetypes=filters)
        elif mode == "release":
            path = filedialog.askopenfilename(**options, filetypes=[("SpaghUI release ZIP", "*.zip")])
        elif mode == "checkpoint":
            path = filedialog.askopenfilename(**options, filetypes=[("Safetensors checkpoints", "*.safetensors")])
        else:
            path = filedialog.askdirectory(**options, mustexist=True)
        print(json.dumps(path or None))
    finally:
        root.destroy()
