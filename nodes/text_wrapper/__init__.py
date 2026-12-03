from utility_fields import choice, text, utility
from utility_text import limited


WRAPPERS = {
    "parentheses": ("(", ")"), "brackets": ("[", "]"), "braces": ("{", "}"),
    "backslashes": ("\\", "\\"), "slashes": ("//", "//"),
}


def wrap(value, style, prefix, suffix):
    if not value.strip():
        return ""
    before, after = WRAPPERS.get(style, (prefix, suffix))
    return limited((before, value, after))


NODE = utility("Text Wrapper", "Text", wrap, (
    text("text", "Text", multiline=True),
    choice("style", "Style", "parentheses", (("parentheses", "Parentheses ()"), ("brackets", "Brackets []"),
           ("braces", "Braces {}"), ("backslashes", "Backslashes"), ("slashes", "Double slashes"),
           ("manual", "Manual"))),
    text("manual_prefix", "Prefix"), text("manual_suffix", "Suffix"),
), (("out", "Text", "text"),), editor="text", icon="T",
    description="Wraps text in matching delimiters or a custom prefix and suffix.")
