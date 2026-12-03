import re
from string import Formatter

from utility_fields import slot, text, utility
from utility_text import MAX_TEXT, limited


FORMATTER = Formatter()
INDEXES = {str(i): i for i in range(5)}


def format_text(template, *values):
    def parts():
        automatic = 0
        numbering = None
        for literal, field, specification, conversion in FORMATTER.parse(template):
            yield literal
            if field is None:
                continue
            mode = "explicit" if field else "automatic"
            if numbering and mode != numbering:
                raise ValueError("Use either numbered placeholders or automatic placeholders throughout the template.")
            numbering = mode
            index = INDEXES.get(field) if field else automatic
            if index is None or index >= len(values):
                raise ValueError("Use positional placeholders from {0} to {4}.")
            if not field:
                automatic += 1
            if ("{" in specification or "}" in specification or len(specification) > 48 or
                    any(int(digits) > MAX_TEXT for digits in re.findall(r"[0-9]+", specification))):
                raise ValueError("Use a single format specifier with a bounded width or precision.")
            value = values[index] if values[index] is not None else ""
            yield format(FORMATTER.convert_field(value, conversion), specification)

    return limited(parts())


NODE = utility("Format Text (f-string style)", "Text", format_text, (
    text("format_string", "Template", "{0} {1}", multiline=True, accepts_number=False),
    *(slot(f"input_{i}", f"Value {i}", "text", optional=True, accepts=("text", "number", "boolean")) for i in range(5)),
), (("out", "Text", "text"),), editor="text", icon="T",
    description="Formats five optional inputs using {0} to {4}. Use {{ and }} for literal braces.")
