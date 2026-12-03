from utility_fields import choice, text, utility
from utility_text import REGEX_TIMEOUT, expression, groups, substitute


def process(value, pattern, output, template):
    compiled = expression(pattern)
    try:
        match = compiled.search(value, timeout=REGEX_TIMEOUT)
    except TimeoutError as exc:
        raise ValueError("The regular expression timed out.") from exc
    if match is None:
        return "", False
    return (match[0] if output == "match" else substitute(template, groups(match))), True


NODE = utility("Recherche regex", "Texte", process,
               (text("text", "Texte"), text("pattern", "Motif", r"\w+", maximum=4096),
                choice("output", "Sortie", "match", [("match", "Correspondance"), ("pattern", "Modèle")]),
                text("template", "Modèle", "{0}")),
               (("out_text", "Texte", "text"), ("out_found", "Trouvé", "boolean")), icon="⌕")
