"""Zeros for arrays written at a few of their cells: only the pages written are ever set aside."""
import mmap

import numpy as np

# Arrays smaller than a huge page are left to numpy
_HUGE_PAGE = 1 << 21


def sparse_zeros(shape, dtype) -> np.ndarray:
    """An array of zeros, ``np.zeros(shape, dtype)``, for writing at a few of its cells.

    Large zeros from the system are set aside a page at a time as they are
    first written, so an array written at a few cells takes little memory.
    But Linux, with transparent huge pages (the default on many systems),
    sets aside 2 MB around each cell written: so there the array's own
    anonymous mapping is asked for small pages (``MADV_NOHUGEPAGE``).
    """
    dtype = np.dtype(dtype)
    size = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    if size < _HUGE_PAGE or not hasattr(mmap, "MADV_NOHUGEPAGE"):
        return np.zeros(shape, dtype=dtype)
    pages = mmap.mmap(-1, size)
    pages.madvise(mmap.MADV_NOHUGEPAGE)
    return np.frombuffer(pages, dtype=dtype).reshape(shape)
