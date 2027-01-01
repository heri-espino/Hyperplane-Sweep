"""Runtime-only checkpoint mapping release shim for frozen experiment008.

This shim is intentionally separate from the pinned experiment008 source
commit. It changes no numerical operation: it returns exact copies of the
same checkpoint rows and closes the read-only Windows mapping immediately
after the final row is copied. Keep this file's SHA-256 in every recovery
artifact. New campaigns should use the reviewed source-level repair instead.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

import hyperplane_sweep.eva.solver as solver
from hyperplane_sweep.eva.checkpoint import load_checkpoint as _load_checkpoint


class _ClosingCheckpointFactor:
    """Array-like row reader that closes its backing memmap after the last row."""

    def __init__(self, mapped):
        self._mapped = mapped
        self.shape = mapped.shape
        self.dtype = mapped.dtype
        self._closed = False

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        if self._closed or self._mapped is None:
            raise RuntimeError("Checkpoint factor mapping is already closed")
        mapped = self._mapped
        block = np.array(mapped[key], copy=True)
        if isinstance(key, slice):
            _start, stop, step = key.indices(self.shape[0])
            if step > 0 and stop >= self.shape[0]:
                self.close()
        return block

    def close(self):
        if self._closed:
            return
        mapped = self._mapped
        self._mapped = None
        mapping = getattr(mapped, "_mmap", None)
        if mapping is not None and not mapping.closed:
            mapping.close()
        self._closed = True

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _load_checkpoint_with_closed_mapping(folder, identity):
    mapped, state = _load_checkpoint(folder, identity)
    return _ClosingCheckpointFactor(mapped), state


def _self_test():
    """Prove final-block reads return independent data and release the mapping."""
    with tempfile.TemporaryDirectory(prefix="experiment008-mmap-shim-") as directory:
        path = Path(directory) / "factor.npy"
        expected = np.arange(21, dtype=np.float32).reshape(7, 3)
        np.save(path, expected, allow_pickle=False)
        mapped = np.load(path, mmap_mode="r", allow_pickle=False)
        factor = _ClosingCheckpointFactor(mapped)
        restored = np.empty_like(expected)
        for start in range(0, len(expected), 2):
            restored[start:start + 2] = factor[start:start + 2]
        if not np.array_equal(restored, expected):
            raise AssertionError("Checkpoint mmap shim changed copied factor values")
        if not mapped._mmap.closed:
            raise AssertionError("Checkpoint mmap shim did not close the mapping")
    return True


_self_test()
solver.load_checkpoint = _load_checkpoint_with_closed_mapping
print("experiment008 checkpoint mmap-release shim: self-test passed", flush=True)
