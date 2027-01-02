"""Offline regression tests for the append-only recovery transport."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from append_rounding_results import AppendOnlyGit, PublicationConflict, batch_sizes

def git(cwd, *args):
    return subprocess.check_output(["git", *args], cwd=cwd, stderr=subprocess.STDOUT).decode().strip()

class AppendTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.remote = root / "remote.git"
        self.repo = root / "repo"
        git(root, "init", "--bare", str(self.remote))
        git(root, "clone", str(self.remote), str(self.repo))
        git(self.repo, "config", "user.name", "Test")
        git(self.repo, "config", "user.email", "test@example.invalid")
        git(self.repo, "checkout", "-b", "main")
        (self.repo / "README.md").write_text("original\n")
        git(self.repo, "add", "README.md")
        git(self.repo, "commit", "-m", "initial")
        git(self.repo, "push", "origin", "main")
        self.prefix = "results/snap_dimacs10/experiment008/partial/g001-adaptive"
        self.store = AppendOnlyGit(self.repo, self.prefix, allow_local=True)
        self.head = git(self.repo, "rev-parse", "HEAD")

    def test_append_preserves_previous_bytes_and_checkout(self):
        self.store.append({"seed-000/gw/receipt.json": b'{"x":1}\n'})
        self.store.append({"seed-000/hs/trajectory.npz": b"\x00\xff"})
        base, blobs = self.store.snapshot()
        self.assertEqual(set(blobs), {"seed-000/gw/receipt.json", "seed-000/hs/trajectory.npz"})
        self.assertEqual(self.store.read(blobs["seed-000/gw/receipt.json"]), b'{"x":1}\n')
        self.assertEqual(self.store.read(blobs["seed-000/hs/trajectory.npz"]), b"\x00\xff")
        self.assertEqual(git(self.repo, "rev-parse", "HEAD"), self.head)
        self.assertEqual(git(self.repo, "status", "--porcelain"), "")
        self.assertEqual(git(self.repo, "show", base + ":README.md"), "original")

    def test_idempotent_and_conflict(self):
        self.store.append({"x": b"one"})
        before, _ = self.store.snapshot()
        self.store.append({"x": b"one"})
        after, _ = self.store.snapshot()
        self.assertEqual(before, after)
        with self.assertRaises(PublicationConflict):
            self.store.append({"x": b"changed", "y": b"new"})
        self.assertEqual(self.store.snapshot()[0], after)
        self.assertNotIn("y", self.store.snapshot()[1])

    def test_reject_traversal(self):
        with self.assertRaises(ValueError):
            self.store.append({"../escape": b"no"})

    def test_preserve_concurrent_disjoint_publications(self):
        from concurrent.futures import ThreadPoolExecutor
        repo2 = self.repo.parent / "second"
        git(self.repo.parent, "clone", "-b", "main", str(self.remote), str(repo2))
        git(repo2, "config", "user.name", "Test")
        git(repo2, "config", "user.email", "test@example.invalid")
        second = AppendOnlyGit(repo2, self.prefix, allow_local=True)
        with ThreadPoolExecutor(max_workers=2) as executor:
            a = executor.submit(self.store.append, {"a": b"a"})
            b = executor.submit(second.append, {"b": b"b"})
            a.result()
            b.result()
        self.assertEqual(set(self.store.snapshot()[1]), {"a", "b"})

    def test_batches(self):
        self.assertEqual(batch_sizes(186), [10] * 18 + [6])
        self.assertEqual(batch_sizes(0), [])

if __name__ == "__main__":
    unittest.main()
