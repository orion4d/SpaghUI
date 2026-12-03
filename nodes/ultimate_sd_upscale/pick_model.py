"""Native picker owned by the node pack."""
import json
import sys
from pathlib import Path
from tkinter import Tk, filedialog

if __name__ == "__main__":
    directory = Path(sys.argv[1])
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        chosen = filedialog.askopenfilename(parent=root, title="Choose an upscale model",
            initialdir=str(directory if directory.is_dir() else Path.home()),
            filetypes=[("Upscale weights", "*.pth *.pt *.safetensors"), ("All files", "*.*")])
        print(json.dumps(chosen or None))
    finally:
        root.destroy()
