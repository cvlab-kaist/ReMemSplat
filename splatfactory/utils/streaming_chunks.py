"""Shared chunk partitioning for causal depth estimation and streaming models."""
import random


def chunk_ranges(n, chunk_size, size_range=None, multiple=2, rng=None):
    if n < 1 or chunk_size < 1:
        raise ValueError("Positive view count and chunk size required")
    if size_range is None:
        return [(s, min(s + chunk_size, n)) for s in range(0, n, chunk_size)]
    rng = rng or random
    lo, hi = map(int, size_range)
    if multiple < 1 or lo < 1 or hi < lo or n % multiple:
        raise ValueError("Invalid random chunk range or non-divisible total view count")
    lo, hi = (lo + multiple - 1) // multiple, hi // multiple
    total = n // multiple
    if hi < lo:
        raise ValueError("No allowed chunk size")
    count_lo, count_hi = (total + hi - 1) // hi, total // lo
    if count_lo > count_hi:
        raise ValueError("Cannot partition views within the requested chunk range")
    # Train recurrence whenever at least two chunks are feasible.
    count = rng.randint(max(count_lo, min(2, count_hi)), count_hi)
    ranges, start = [], 0
    for remaining in range(count - 1, -1, -1):
        size = rng.randint(max(lo, total - remaining * hi),
                           min(hi, total - remaining * lo))
        end = start + size * multiple
        ranges.append((start, end))
        start, total = end, total - size
    return ranges
