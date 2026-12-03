import base64
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

import imaging
from utility_fields import number_text, slot, utility


WINDOWS = """
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$inputText = [Console]::In.ReadToEnd()
$kind, $payload = $inputText -split '\n', 2
$bytes = [Convert]::FromBase64String($payload)
$data = [System.Windows.Forms.DataObject]::new()
if ($kind -eq 'image') {
    $bitmapStream = [System.IO.MemoryStream]::new($bytes)
    $bitmap = [System.Drawing.Bitmap]::new($bitmapStream)
    $data.SetImage($bitmap)
    $data.SetData('PNG', [System.IO.MemoryStream]::new($bytes))
} else {
    $data.SetData([System.Windows.Forms.DataFormats]::UnicodeText, [Text.Encoding]::UTF8.GetString($bytes))
}
[System.Windows.Forms.Clipboard]::SetDataObject($data, $true, 6, 100)
"""


def process(value):
    return number_text(value) if type(value) in (int, float) else value


def command(args, payload=None):
    try:
        subprocess.run(args, input=payload, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       check=True, timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("The system clipboard is unavailable.") from exc


def copy(value):
    image = isinstance(value, Image.Image)
    payload = imaging.png(value) if image else value.encode("utf-8")
    if sys.platform == "win32":
        kind = b"image" if image else b"text"
        command(["powershell.exe", "-NoProfile", "-NonInteractive", "-STA", "-Command", WINDOWS],
                kind + b"\n" + base64.b64encode(payload))
        return
    if sys.platform == "darwin":
        if not image:
            command(["pbcopy"], payload)
            return
        with NamedTemporaryFile(suffix=".png", delete=False) as temporary:
            path = Path(temporary.name)
            temporary.write(payload)
        try:
            command(["osascript", "-e", "on run argv", "-e",
                     "set the clipboard to (read POSIX file (item 1 of argv) as «class PNGf»)",
                     "-e", "end run", str(path)])
        finally:
            path.unlink(missing_ok=True)
        return
    mime = "image/png" if image else "text/plain;charset=utf-8"
    if shutil.which("wl-copy"):
        command(["wl-copy", "--type", mime], payload)
    elif shutil.which("xclip"):
        command(["xclip", "-selection", "clipboard", "-t", mime], payload)
    else:
        raise ValueError("Install wl-copy or xclip to use the clipboard.")


NODE = utility("Copier dans le presse-papiers", "Presse-papiers", process,
               (slot("value", "Image, texte ou nombre", accepts=("image", "text", "number")),),
               (("out", "Valeur", "any"),), terminal=True, editor="clipboard", icon="▣")
