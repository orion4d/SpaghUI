from utility_fields import choice, number, text, utility


def process(value, mode, start, length, maximum, alignment):
    if mode == "start":
        return value[start:]
    if mode == "length":
        offset = max(0, len(value) + start) if start < 0 else start
        return value[offset:offset + length]
    if maximum == 0:
        return ""
    return value[:maximum] if alignment == "start" else value[-maximum:]


NODE = utility("Découper du texte", "Texte", process,
               (text("text", "Texte"), choice("mode", "Mode", "start", [
                   ("start", "À partir de"), ("length", "Début et longueur"), ("maximum", "Longueur maximale")
               ]), number("start", "Début", step=1), number("length", "Longueur", minimum=0, step=1),
                number("maximum", "Longueur maximale", minimum=0, step=1),
                choice("alignment", "Conserver", "start", [("start", "Début"), ("end", "Fin")])),
               (("out", "Texte", "text"),), icon="T")
