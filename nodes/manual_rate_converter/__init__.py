from unit_conversion import RESULT, finite_result
from utility_fields import choice, number, number_text, utility


def process(amount, rate, operation):
    if operation == "divide" and rate == 0:
        raise ValueError("Enter a nonzero rate for division.")
    result = finite_result(amount * rate if operation == "multiply" else amount / rate)
    symbol = "×" if operation == "multiply" else "÷"
    return result, f"{number_text(amount)} {symbol} {number_text(rate)} = {number_text(result)}"


NODE = utility(
    "Convertir avec un taux manuel", "Conversions", process,
    (number("amount", "Montant", 100), number("rate", "Taux", 1.07, step=.0001),
     choice("operation", "Opération", "multiply", [("multiply", "Multiplier"), ("divide", "Diviser")])),
    RESULT, icon="⇄",
)
