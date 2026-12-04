"""Patches of cells: the ones that hold a seed, found a row's runs of cells at a time."""
import numpy as np
from numba import njit, prange

from curve2flood._memory import sparse_zeros


@njit(cache=True, parallel=True)
def patches_holding(cells: np.ndarray, seeds: np.ndarray, eight: bool) -> np.ndarray:
    """Where ``cells`` is not 0, in the patches that hold a cell where ``seeds`` is above 0: as
    ``scipy.ndimage.label`` would find the patches, connected through 4 sides, or 8 neighbours with ``eight``.

    Each row's runs of cells are joined (union-find) to the runs of the next
    row that share a side with them, or a corner too, rather than every cell
    labelled: a raster of labels takes four bytes a cell.
    """
    nrows, ncols = cells.shape
    gap = 1 if eight else 0
    # Each row's runs: run k covers columns first[k] to last[k] of its row
    counts = np.zeros(nrows + 1, dtype=np.int64)
    for r in prange(nrows):
        n = 0
        inside = False
        for c in range(ncols):
            wet = cells[r, c] != 0
            if wet and not inside:
                n += 1
            inside = wet
        counts[r + 1] = n

    starts = np.cumsum(counts)
    first = np.empty(starts[-1], dtype=np.int32)
    last = np.empty(starts[-1], dtype=np.int32)
    seeded = np.zeros(starts[-1], dtype=np.bool_)
    for r in prange(nrows):
        k = starts[r]
        inside = False
        for c in range(ncols):
            wet = cells[r, c] != 0
            if wet and not inside:
                first[k] = c
            if wet and seeds[r, c] > 0:
                seeded[k] = True
            if inside and not wet:
                last[k] = c - 1
                k += 1
            inside = wet
        if inside:
            last[k] = ncols - 1

    # Runs of neighbouring rows that touch are one patch
    parent = np.arange(starts[-1]).astype(np.int32)
    for r in range(nrows - 1):
        i, i_end = starts[r], starts[r + 1]
        j, j_end = starts[r + 1], starts[r + 2]
        while i < i_end and j < j_end:
            if last[i] + gap < first[j]:
                i += 1
            elif last[j] + gap < first[i]:
                j += 1
            else:
                a, b = _root(parent, i), _root(parent, j)
                if a != b:
                    parent[max(a, b)] = min(a, b)
                if last[i] < last[j]:
                    i += 1
                else:
                    j += 1

    kept = np.zeros(starts[-1], dtype=np.bool_)
    for k in range(starts[-1]):
        if seeded[k]:
            kept[_root(parent, k)] = True

    for k in range(starts[-1]):
        kept[k] = kept[_root(parent, k)]

    out = np.zeros((nrows, ncols), dtype=np.bool_)
    for r in prange(nrows):
        for k in range(starts[r], starts[r + 1]):
            if kept[k]:
                out[r, first[k]:last[k] + 1] = True
                
    return out


@njit(cache=True, inline="always")
def _root(parent: np.ndarray, k: int) -> int:
    """The root of ``k``'s tree, halving the path to it on the way."""
    while parent[k] != k:
        parent[k] = parent[parent[k]]
        k = parent[k]
    return k


def counts_of_patches_holding(bits: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """How many of the simulations flooding a cell have it in a patch that holds a seed: ``patches_holding(flood,
    seeds, True)`` of each simulation's flood, counted, from all of them at once.

    ``bits`` holds the floods, a cell's simulations in ``words`` uint64s
    (``(nrows, ncols, words)``): bit ``s % 64`` of its word ``s // 64`` is
    set where simulation ``s`` floods.  Every simulation's patches are traced at
    once, from the seeds (see ``_count_reached``), touching only the cells
    reached; ``bits`` is worked in, each bit cleared as it is reached.
    Returns uint16 counts.
    """
    nrows, ncols, words = bits.shape
    counts = sparse_zeros((nrows, ncols), np.uint16)
    if words == 0:
        return counts
    
    cells = nrows * ncols
    # Zeros and room from numpy are the system's, set aside as they are first written: only the cells reached are,
    # and as much of the queue's ring as is used
    index = np.int32 if cells < 2**31 - 1 else np.int64
    _count_reached(bits.reshape(cells, words), nrows, ncols, np.flatnonzero(np.asarray(seeds).reshape(-1)),
                   counts.reshape(-1), sparse_zeros(cells, index), np.empty(cells, dtype=index),
                   np.empty((cells, words), dtype=np.uint64))
    return counts


@njit(cache=True)
def _count_reached(bits, nrows, ncols, seed_cells, counts, slots, ring_cells, ring_bits):
    """Count into ``counts`` each cell's simulations (``bits``, cells by words) that join it, through cells
    flooding in the same simulation and any of their 8 neighbours, to a seed cell (``seed_cells``, flat indices)
    flooding in it.

    A breadth-first search from the seeds, carrying every simulation's bit at
    once.  A cell's bit is counted and cleared from ``bits`` when it is
    reached, and waits in the queue until the cell passes it on to its
    neighbours: so each bit is passed on once.  A cell is in the queue once
    at most, with every bit it gained since it last passed them on: the
    queue is a ring, ``ring_cells`` and ``ring_bits`` (a cell's room, cells
    by words), and a queued cell's place there is ``slots[cell] - 1``
    (``slots`` is 0 for a cell not queued, and left so).  The ring is taken
    in turn from its start, so only as much of it is ever touched as cells
    were queued.  The seeds are the first cells taken, with every
    simulation.
    """
    words = bits.shape[1]
    capacity = ring_cells.size
    head = 0
    queued = 0
    carried = np.empty(words, dtype=np.uint64)
    k = 0
    while k < seed_cells.size or queued > 0:
        if k < seed_cells.size:
            p = seed_cells[k]
            k += 1
            first = r = p // ncols
            last = r + 1
            c = p - r * ncols
            left, right = c, c + 1
            for w in range(words):
                carried[w] = ~np.uint64(0)
        else:
            j = head
            head = head + 1 if head + 1 < capacity else 0
            queued -= 1
            p = ring_cells[j]
            slots[p] = 0
            for w in range(words):
                carried[w] = ring_bits[j, w]
            r = p // ncols
            c = p - r * ncols
            first, last = max(r - 1, 0), min(r + 2, nrows)
            left, right = max(c - 1, 0), min(c + 2, ncols)

        for a in range(first, last):
            for b in range(left, right):
                q = a * ncols + b
                gained = False
                for w in range(words):
                    if carried[w] & bits[q, w] != 0:
                        gained = True

                if not gained:
                    continue

                if slots[q] == 0:
                    j = head + queued if head + queued < capacity else head + queued - capacity
                    ring_cells[j] = q
                    for w in range(words):
                        ring_bits[j, w] = 0
                    slots[q] = j + 1
                    queued += 1

                j = slots[q] - 1
                for w in range(words):
                    new = carried[w] & bits[q, w]
                    if new != 0:
                        bits[q, w] ^= new
                        counts[q] += _bit_count(new)
                        ring_bits[j, w] |= new


@njit(cache=True, inline="always")
def _bit_count(x):
    """The bits set in a uint64 (SWAR)."""
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.uint16((x * np.uint64(0x0101010101010101)) >> np.uint64(56))
