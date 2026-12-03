from random import Random
from secrets import randbelow

from utility_fields import choice, number, utility


MAX_SEED = 1_000_000
SEED_RANGE = MAX_SEED + 1


def next_seed(seed, mode):
    if mode == "random":
        return (seed + 1 + randbelow(MAX_SEED)) % SEED_RANGE
    if mode == "increment":
        return (seed + 1) % SEED_RANGE
    if mode == "decrement":
        return (seed - 1) % SEED_RANGE
    return seed


def process(minimum, maximum, seed, _mode="fixed"):
    if maximum < minimum:
        raise ValueError("Maximum must be greater than or equal to minimum.")
    return Random(seed).randint(minimum, maximum), seed


NODE = utility("Random Number", "Random", process,
               (number("minimum", "Minimum", step=1), number("maximum", "Maximum", 100, step=1),
                number("seed", "Seed", minimum=0, maximum=MAX_SEED, step=1),
                choice("seed_mode", "Seed mode", "fixed",
                       (("fixed", "Fixed"), ("random", "Random"), ("increment", "Increment"),
                        ("decrement", "Decrement")))),
               (("out", "Value", "number"), ("out_seed", "Seed", "number")), icon="#",
               description="Automatic modes change an unconnected seed on Run. The Seed output shows the value used.")
