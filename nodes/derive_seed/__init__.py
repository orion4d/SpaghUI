import hashlib
import json

from utility_fields import number, slot, utility


def process(seed, *sources):
    values = [seed, *(source for source in sources if source is not None)]
    payload = json.dumps(values, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big") % 2**53


NODE = utility("Dériver une graine", "Aléatoire", process,
               (number("seed", "Graine", step=1),
                *(slot(f"source_{index}", f"Source {index}", optional=True, accepts=("number", "text", "boolean"))
                  for index in range(1, 11))), (("out", "Graine", "number"),), icon="#")
