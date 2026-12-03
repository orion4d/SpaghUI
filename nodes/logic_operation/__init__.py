from utility_fields import choice, flag, utility


def process(operation, left, right):
    if operation == "not":
        return not left
    if operation == "and":
        return left and right()
    if operation == "or":
        return left or right()
    return left != right()


NODE = utility("Opération logique", "Mathématiques", process,
               (choice("operation", "Opération", "and", [("and", "ET"), ("or", "OU"), ("xor", "OU exclusif"), ("not", "NON")]),
                flag("a", "A", True), flag("b", "B", True, lazy=True)), (("out", "Résultat", "boolean"),), icon="⊕")
