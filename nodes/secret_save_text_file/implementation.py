# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from media_files import component, named_export


class SaveTextFile:
    """Stage a UTF-8 text export for SpaghUI to publish after execution."""

    def save_text(self, text, filename, sub_folder, extension, write_mode):
        extension = component(extension.strip().lstrip(".") or "txt")
        if write_mode not in {"Increment (Auto)", "Overwrite (Replace)"}:
            raise ValueError("Invalid text file write mode.")

        # Use the app's export context so numbering sees existing output files
        # and explicit replacements are honored when staged files are published.
        path, _ = named_export(
            sub_folder, filename, "." + extension, 4,
            overwrite=write_mode == "Overwrite (Replace)",
        )
        path.write_text(text, encoding="utf-8", newline="")

        # The server reports the final published path. Console encoding must
        # never determine whether a successfully written file is accepted.
        return {}
