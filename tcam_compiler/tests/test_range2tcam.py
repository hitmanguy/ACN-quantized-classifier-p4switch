"""Range-to-ternary conversion: correctness, the 2w-2 bound, and optimality."""
import bisect
import itertools
import random

import pytest

from tcam_compiler.src.range2tcam import (naive_partition, optimal_partition, prefix_mask,
                                  range_to_prefixes, rules_lookup)


def covered(prefixes, w):
    s = set()
    for v, m in prefixes:
        s |= {x for x in range(1 << w) if x & m == v}
    return s


@pytest.mark.parametrize("w", [1, 2, 3, 4, 5, 6])
def test_prefix_cover_exact_all_ranges(w):
    for lo in range(1 << w):
        for hi in range(lo, 1 << w):
            p = range_to_prefixes(lo, hi, w)
            assert covered(p, w) == set(range(lo, hi + 1))
            assert sum(1 << (w - bin(m).count("1")) for _, m in p) == hi - lo + 1  # disjoint
            assert len(p) <= max(1, 2 * w - 2)


@pytest.mark.parametrize("w", [2, 4, 8, 16])
def test_worst_case_is_2w_minus_2(w):
    assert len(range_to_prefixes(1, (1 << w) - 2, w)) == 2 * w - 2


def random_partitions(w, n, rng):
    for _ in range(n):
        k = rng.randint(0, min(10, (1 << w) - 1))
        yield sorted(rng.sample(range(1, 1 << w), k))


@pytest.mark.parametrize("w", [1, 3, 4, 6, 8, 12, 16])
def test_partitions_exact_on_every_value(w):
    rng = random.Random(w)
    for ts in random_partitions(w, 40 if w <= 12 else 8, rng):
        o, n = optimal_partition(ts, w), naive_partition(ts, w)
        for v in range(1 << w):
            want = bisect.bisect_right(ts, v)
            assert rules_lookup(o, v, w) == want
            assert rules_lookup(n, v, w) == want
        assert len(o) <= len(n)


def brute_force_min(ts, w, limit=5):
    """Smallest prefix-rule set (LPM semantics) reproducing the partition."""
    K = len(ts) + 1
    want = [bisect.bisect_right(ts, v) for v in range(1 << w)]
    cands = [(b, prefix_mask(w, p), p, c) for p in range(w + 1)
             for b in range(0, 1 << w, 1 << (w - p)) for c in range(K)]
    for size in range(1, limit + 1):
        for rs in itertools.combinations(cands, size):
            if all(rules_lookup(rs, v, w) == want[v] for v in range(1 << w)):
                return size
    return None


@pytest.mark.parametrize("w", [2, 3])
def test_dp_is_optimal_vs_brute_force(w):
    for k in range(0, min(3, (1 << w) - 1) + 1):
        for ts in itertools.combinations(range(1, 1 << w), k):
            best = brute_force_min(list(ts), w)
            assert best is not None
            assert len(optimal_partition(list(ts), w)) == best, ts


def test_single_threshold_costs_at_most_w_entries():
    for w in (4, 8, 16):
        for t in range(1, 1 << w, max(1, (1 << w) // 97)):
            assert len(optimal_partition([t], w)) <= w
