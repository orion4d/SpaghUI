from utility_fields import text, utility


def process(value):
    return value


NODE = utility("Text", "Values", process, (text("value", "Text", multiline=True),),
               (("out", "Text", "text"),), icon="T", editor="text")
