"""Exact enumeration of the allowed action vectors (at most D jumps in T days).

Action 0 means no shock, actions 1..n_jumps index the jump sizes in J.
The number of paths is sum_{k=0}^{D} C(T, k) * n_jumps^k.
"""

from itertools import combinations, product

import numpy as np


def enumerate_paths(T, D, n_jumps):
    """Return an int array (n_paths, T) of every action vector with at most D jumps."""
    paths = []
    for k in range(D + 1):
        for days in combinations(range(T), k):
            for sizes in product(range(1, n_jumps + 1), repeat=k):
                a = np.zeros(T, dtype=int)
                a[list(days)] = sizes
                paths.append(a)
    return np.array(paths)
