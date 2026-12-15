# AI-assisted: written with Claude (Anthropic); reviewed, run, and validated by a human.

import numpy as np

def truncate(x, w, b):            # keep top b bits of a w-bit value
    return x >> (w - b)

def clip_scale(x, lo, hi, b):
    x = np.clip(np.asarray(x, dtype=np.int64), lo, hi)
    return ((x - lo) * ((1 << b) - 1)) // (hi - lo)