"""Windows-compatible durable checkpoint regression."""
import os

import numpy as np

from hyperplane_sweep.eva.checkpoint import load_checkpoint, save_checkpoint


def test_checkpoint_sync_requires_writable_descriptor(tmp_path, monkeypatch):
    original_fsync = os.fsync
    synced = []

    def require_writable(fd):
        # POSIX permits fsync on read-only descriptors, Windows _commit does
        # not. A zero-byte write validates access mode without changing bytes.
        os.write(fd, b"")
        original_fsync(fd)
        synced.append(fd)

    monkeypatch.setattr(os, "fsync", require_writable)
    identity = {"test": "checkpoint"}
    y = np.arange(12, dtype=np.float32).reshape(4, 3)
    for sweep in (1, 2, 3):
        state = {"identity": identity, "sweep": sweep}
        save_checkpoint(tmp_path, y + sweep, state)
        loaded, receipt = load_checkpoint(tmp_path, identity)
        np.testing.assert_array_equal(loaded, y + sweep)
        assert receipt == state
        del loaded
    assert len(synced) == 6
