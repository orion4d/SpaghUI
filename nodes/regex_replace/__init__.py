from utility_fields import choice, text, utility
from utility_text import REGEX_TIMEOUT, expression, groups, limited, substitute


def process(value, pattern, replacement, mode):
    compiled = expression(pattern)

    def parts():
        position = 0
        for match in compiled.finditer(value, timeout=REGEX_TIMEOUT):
            yield value[position:match.start()]
            yield substitute(replacement, groups(match))
            position = match.end()
            if mode == "first":
                break
        yield value[position:]

    try:
        return limited(parts())
    except TimeoutError as exc:
        raise ValueError("The regular expression timed out.") from exc


NODE = utility("Remplacement regex", "Texte", process,
               (text("text", "Texte"), text("pattern", "Motif", r"\w+", maximum=4096), text("replacement", "Remplacement", "{0}"),
                choice("mode", "Occurrences", "all", [("all", "Toutes"), ("first", "Première")])),
               (("out", "Texte", "text"),), icon="⌕")
