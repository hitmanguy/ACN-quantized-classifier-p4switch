import random

from tcam_compiler.src.toy import sweep_bits
from tcam_compiler.src.tree_parse import FEATURE_ORDER


def random_tree(rng, bits, depth, feats, p_leaf=0.15, classes=("benign", "dos", "portscan", "bruteforce")):
    if depth == 0 or rng.random() < p_leaf:
        return {"class": rng.choice(classes)}
    f = rng.choice(feats)
    # include out-of-range thresholds sometimes to exercise pruning
    t = rng.randint(-1, (1 << bits[f]) + 1)
    return {"feature": f, "threshold": t,
            "left": random_tree(rng, bits, depth - 1, feats, p_leaf, classes),
            "right": random_tree(rng, bits, depth - 1, feats, p_leaf, classes)}


def random_model(seed, b, depth, n_feats=None):
    rng = random.Random(seed)
    bits = sweep_bits(b)
    feats = rng.sample(FEATURE_ORDER, n_feats or rng.randint(1, 7))
    return {"version": 1, "dataset": f"random-{seed}", "depth": depth,
            "bit_config": {f: bits[f] for f in feats},
            "tree": random_tree(rng, bits, depth, feats)}
