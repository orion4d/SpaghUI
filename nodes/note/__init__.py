from utility_fields import flag, text, utility


def process(_, markdown):
    return None


NODE = utility("Note", "Text", process, (text("note", "Note", multiline=True, socket=False),
               flag("markdown", "Markdown preview", socket=False)),
               outputs=(), editor="note", icon="▤")
