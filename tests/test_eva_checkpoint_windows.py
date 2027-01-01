"""Windows-compatible durable checkpoint regression."""
import os

import numpy as np

import hyperplane_sweep.eva.checkpoint as checkpoint
from hyperplane_sweep.eva.checkpoint import load_checkpoint, save_checkpoint, restore_checkpoint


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


def test_restore_checkpoint_closes_mapping_before_two_slot_rotation(tmp_path, monkeypatch):
    identity = {"test": "checkpoint-mmap-release"}
    first = np.arange(24, dtype=np.float32).reshape(8, 3)
    second = first + 100
    third = first + 200
    opened = []
    original_load = checkpoint.load_checkpoint

    def track_load(folder, identity):
        factor, state = original_load(folder, identity)
        opened.append(factor)
        return factor, state

    monkeypatch.setattr(checkpoint, "load_checkpoint", track_load)

    save_checkpoint(tmp_path, first, {"identity": identity, "sweep": 1})
    restored = np.empty_like(first)
    state = restore_checkpoint(tmp_path, identity, restored, chunk_rows=2)
    np.testing.assert_array_equal(restored, first)
    assert state == {"identity": identity, "sweep": 1}
    assert opened[-1]._mmap.closed

    # Rotate to slot 1, restore it, and then rotate back to slot 0. On
    # Windows the final replacement fails if the first read-only mapping
    # remains open after the restore copy.
    save_checkpoint(tmp_path, second, {"identity": identity, "sweep": 2})
    restored = np.empty_like(second)
    state = restore_checkpoint(tmp_path, identity, restored, chunk_rows=3)
    np.testing.assert_array_equal(restored, second)
    assert state == {"identity": identity, "sweep": 2}
    assert opened[-1]._mmap.closed

    save_checkpoint(tmp_path, third, {"identity": identity, "sweep": 3})
    restored = np.empty_like(third)
    state = restore_checkpoint(tmp_path, identity, restored, chunk_rows=4)
    np.testing.assert_array_equal(restored, third)
    assert state == {"identity": identity, "sweep": 3}
    assert opened[-1]._mmap.closed


def test_restore_checkpoint_closes_mapping_when_copy_fails(tmp_path, monkeypatch):
    identity = {"test": "checkpoint-mmap-release-error"}
    factor = np.arange(12, dtype=np.float32).reshape(4, 3)
    save_checkpoint(tmp_path, factor, {"identity": identity, "sweep": 1})
    opened = []
    original_load = checkpoint.load_checkpoint

    def track_load(folder, identity):
        mapped, state = original_load(folder, identity)
        opened.append(mapped)
        return mapped, state

    monkeypatch.setattr(checkpoint, "load_checkpoint", track_load)
    with np.testing.assert_raises(ValueError):
        restore_checkpoint(tmp_path, identity, np.empty((5, 3), dtype=np.float32))
    assert opened[-1]._mmap.closed
