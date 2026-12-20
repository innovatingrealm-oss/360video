# SPDX-License-Identifier: Apache-2.0
"""Choose one longitude offset for every frame, including the wrap join."""
from math import isfinite


def choose_offset(risk, count, radius):
    """Minimize worst join risk, then total risk. No change to tile count."""
    width = len(risk)
    if count < 2 or width % count or not 0 < radius < width // count:
        raise ValueError("Need equal strips and a positive sub-strip radius")
    if any(not isfinite(x) or x < 0 for x in risk):
        raise ValueError("Expected finite nonnegative signal differences")
    step = width // count

    def cost(offset):
        scores = [sum(risk[(x + d) % width] * (radius + 1 - abs(d))
                      for d in range(-radius, radius + 1))
                  for x in range(offset, width, step)]
        return max(scores), sum(scores)

    return min(range(step), key=cost)


def strips(width, count, offset, halo):
    """Input and destination column indices. Crop halo columns after filtering."""
    if count < 1 or width % count or halo < 0 or not 0 <= offset < width // count:
        raise ValueError("Invalid strip geometry")
    step = width // count
    for start in range(offset, width, step):
        yield ([(start + i) % width for i in range(-halo, step + halo)],
               [(start + i) % width for i in range(step)])
