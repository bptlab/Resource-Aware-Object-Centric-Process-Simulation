import hashlib
import random

import numpy as np


def seed_all(seed: str) -> None:
    random.seed(seed)
    hash_value = int.from_bytes(
        hashlib.sha256(seed.encode()).digest()[:4], "big"
    )
    np.random.seed(hash_value)
