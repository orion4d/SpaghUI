from utility_fields import flag, text, utility


def process(hex_list, prefix, suffix, space):
    separator = " " if space else ""
    return "\n".join(f"{prefix}{index}{suffix}{separator}{line.strip()}"
                     for index, line in enumerate(hex_list.strip().splitlines(), 1))


NODE = utility("Numéroter les lignes hexa", "Couleurs", process,
               (text("hex_list", "Liste hexa", multiline=True), text("prefix", "Préfixe", "("),
                text("suffix", "Suffixe", ")"), flag("space", "Insérer une espace", True)),
               (("out", "Liste numérotée", "text"),), icon="T")
