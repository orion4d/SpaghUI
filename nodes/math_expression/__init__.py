import ast
import math
import operator
import random
import re
from string import ascii_lowercase

from PIL import Image

from local_nodes import _argument
from nodes import Node
from utility_fields import number, text


BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
          ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: math.pow}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg, ast.Not: operator.not_}
COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
           ast.Gt: operator.gt, ast.GtE: operator.ge}
BITWISE = {ast.BitAnd: operator.and_, ast.BitOr: operator.or_, ast.LShift: operator.lshift,
           ast.RShift: operator.rshift}
FUNCTIONS = {name: getattr(math, name) for name in ("sin", "cos", "tan", "asin", "acos", "atan", "atan2",
             "sqrt", "exp", "log", "log2", "log10", "floor", "ceil", "trunc", "hypot", "degrees", "radians")}
CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}
RANDOM_CALL = re.compile(r"\b(?:randomint|randomchoice)\s*\(")
FIELDS = {
    item.key: item.field
    for item in (text("expression", "Expression", "0", socket=False, maximum=512),
                 *(number(letter, letter, None) for letter in ascii_lowercase))
}


def integer(value):
    if int(value) != value:
        raise ValueError("This operation requires an integer.")
    return int(value)


FUNCTIONS.update({
    "abs": abs, "min": min, "max": max, "int": int,
    "round": lambda value, digits=0: round(value, integer(digits)),
    "randomint": lambda low, high: random.randint(integer(low), integer(high)),
    "randomchoice": lambda first, *values: random.choice((first, *values)),
    "xor": lambda left, right: operator.xor(integer(left), integer(right)),
})


def process(expression, *arguments, read_parameter=None):
    try:
        tree = ast.parse(expression.strip().replace("^", "**"), mode="eval")
    except SyntaxError as exc:
        raise ValueError("Invalid math expression.") from exc
    if sum(1 for _ in ast.walk(tree)) > 128:
        raise ValueError("L’expression est trop complexe.")
    variables = {key: value for key, value in zip(ascii_lowercase, arguments) if value is not None}

    def evaluate(node):
        value = evaluate_expression(node)
        if type(value) not in (int, float, bool) or not math.isfinite(value):
            raise ValueError("L’expression attend un nombre fini.")
        return value

    def evaluate_expression(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float, bool):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in variables:
                return variables[node.id]
            if node.id in CONSTANTS:
                return CONSTANTS[node.id]
            raise ValueError(f"Missing variable · {node.id}")
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            alias, field = node.value.id, node.attr
            if alias in variables:
                image = variables[alias]
                if isinstance(image, Image.Image) and field in ("width", "height"):
                    return getattr(image, field)
                raise ValueError(f"{alias}.{field} requires an image and the width or height attribute.")
            if read_parameter is not None:
                return read_parameter(alias, field)
        if isinstance(node, ast.BinOp):
            operation = type(node.op)
            if operation in BINARY:
                return BINARY[operation](evaluate(node.left), evaluate(node.right))
            if operation in BITWISE:
                left, right = integer(evaluate(node.left)), integer(evaluate(node.right))
                if operation in (ast.LShift, ast.RShift) and not 0 <= right <= 63:
                    raise ValueError("The shift must be between 0 and 63 bits.")
                return BITWISE[operation](left, right)
        if isinstance(node, ast.UnaryOp):
            operation = type(node.op)
            if operation in UNARY:
                return UNARY[operation](evaluate(node.operand))
            if operation is ast.Invert:
                return ~integer(evaluate(node.operand))
        if isinstance(node, ast.BoolOp):
            values = (evaluate(value) for value in node.values)
            return all(values) if isinstance(node.op, ast.And) else any(values)
        if isinstance(node, ast.Compare) and all(type(op) in COMPARE for op in node.ops):
            left = evaluate(node.left)
            for op, right in zip(node.ops, node.comparators, strict=True):
                value = evaluate(right)
                if not COMPARE[type(op)](left, value):
                    return False
                left = value
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            if node.func.id == "iif" and len(node.args) == 3:
                condition, yes, no = node.args
                return evaluate(yes if evaluate(condition) else no)
            if node.func.id in FUNCTIONS:
                return FUNCTIONS[node.func.id](*(evaluate(arg) for arg in node.args))
        raise ValueError("The expression contains an unsupported element.")

    try:
        return evaluate(tree.body)
    except (ArithmeticError, TypeError) as exc:
        raise ValueError(f"Calculation failed. {exc}") from exc


def calculate(params, *linked, read_parameter):
    expression = _argument(FIELDS["expression"], params.get("expression", "0"))
    arguments = (
        _argument(FIELDS[letter], params.get(letter)) if value is None else value
        for letter, value in zip(ascii_lowercase, linked, strict=True)
    )
    value = process(expression, *arguments, read_parameter=read_parameter)
    return {"out": float(value), "out_int": int(value)}


NODE = Node(
    "Expression mathématique", "ƒ", "Utilitaires", calculate,
    ports=tuple((letter, letter) for letter in ascii_lowercase), fields=FIELDS,
    outputs=(("out", "Décimal"), ("out_int", "Entier")),
    port_types=dict.fromkeys(ascii_lowercase, "number"),
    output_types={"out": "number", "out_int": "number"},
    accepted_port_types=dict.fromkeys(ascii_lowercase, ("number", "boolean", "image")),
    optional_ports=frozenset(ascii_lowercase), preserve_mode=True, group="Mathématiques",
    editor="math-expression", reads_parameters=True,
    volatile=lambda params: bool(RANDOM_CALL.search(str(params.get("expression", "")))),
    description=("Utilise a à z, a.width et a.height pour une image reliée, ou type_du_nœud.paramètre "
                 "pour un réglage non relié (ex. number.value). Prend en charge sqrt, round, iif et randomint."),
)
