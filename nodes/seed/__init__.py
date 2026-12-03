from secrets import randbits

from local_nodes import _argument
from utility_fields import choice, number, utility


SEED = number("seed", "Seed", 0, minimum=0, maximum=2 ** 53 - 1, step=1)
MODE = choice("seed_mode", "Mode", "random", (("random", "Randomize each time"), ("fixed", "Fixed")))


def queued_seed(params):
    mode = _argument(MODE.field, params.get("seed_mode", "random"))
    return randbits(53) if mode == "random" else _argument(SEED.field, params.get("seed", 0))


NODE = utility("Seed", "Sampling", lambda seed, _mode: seed, (SEED, MODE), (("out", "Seed", "number"),),
               category="Diffusion", editor="seed", icon="#",
               description="Choose a fixed seed or get a new one each time you queue a job.")
