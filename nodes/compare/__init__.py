import operator

from utility_fields import choice, number, utility


OPERATIONS = {
    "eq": ("Égal à", operator.eq), "ne": ("Différent de", operator.ne),
    "lt": ("Inférieur à", operator.lt), "le": ("Inférieur ou égal", operator.le),
    "gt": ("Supérieur à", operator.gt), "ge": ("Supérieur ou égal", operator.ge),
}


def process(mode, left, right):
    return OPERATIONS[mode][1](left, right)


NODE = utility("Comparer", "Mathématiques", process,
               (choice("operation", "Comparaison", "eq", ((key, item[0]) for key, item in OPERATIONS.items())),
                number("a", "A"), number("b", "B")), (("out", "Résultat", "boolean"),), icon="=")
