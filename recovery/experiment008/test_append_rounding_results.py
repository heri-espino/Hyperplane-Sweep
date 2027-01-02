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

    def test_preserve_ten_concurrent_disjoint_publications(self):
        from concurrent.futures import ThreadPoolExecutor
        stores = [self.store]
        expected = {"publisher-00.json"}
        for i in range(1, 10):
            repo_i = self.repo.parent / f"publisher-{i:02d}"
            git(self.repo.parent, "clone", "-b", "main", str(self.remote), str(repo_i))
            git(repo_i, "config", "user.name", "Test")
            git(repo_i, "config", "user.email", "test@example.invalid")
            stores.append(AppendOnlyGit(repo_i, self.prefix, allow_local=True))
            expected.add(f"publisher-{i:02d}.json")
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = [
                executor.submit(
                    store.append,
                    {f"publisher-{i:02d}.json": f"publisher-{i:02d}".encode()},
                )
                for i, store in enumerate(stores)
            ]
            for future in futures:
                future.result()
        self.assertEqual(set(self.store.snapshot()[1]), expected)

    def test_batches(self):
        self.assertEqual(batch_sizes(186), [10] * 18 + [6])
        self.assertEqual(batch_sizes(0), [])

    def test_restore_graph_after_local_disk_loss_and_reject_factor_mismatch(self):
        import io
        import numpy as np
        from unittest.mock import patch
        from hyperplane_sweep import Graph
        from hyperplane_sweep.random_streams import seed_entropy, PROPOSAL, FALLBACK
        from append_rounding_results import GraphBackup, SOURCE, CAMPAIGN, PREFIX, digest, json_bytes

        graph = Graph.from_edges(2, np.array([0]), np.array([1]), np.array([1.0]))
        identity = {
            "benchmark": "snap_dimacs10", "seed_ids": list(range(31)), "master_seed": 2026,
            "eva": {"rank": 100}, "rounding": {"max_rounds": 100, "iteration_patience": 100},
            "graph_sha256": graph.digest(), "dataset_id": 2, "graph_id": 1,
            "graph_name": "adaptive", "source_sha256": "source", "protocol_sha256": "protocol",
        }
        campaign_path = self.repo / PREFIX / "campaign.json"
        campaign_path.parent.mkdir(parents=True)
        campaign_path.write_bytes(json_bytes({
            "campaign_identity_sha256": CAMPAIGN, "source_commit_sha": SOURCE,
            "source_fingerprint_sha256": "source", "protocol_sha256": "protocol",
        }))
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-m", "campaign")
        git(self.repo, "push", "origin", "main")

        def initialize(root, factor=b"same factor bytes"):
            (root / "eva").mkdir(parents=True)
            (root / "identity.json").write_bytes(json_bytes(identity))
            (root / "eva/factor-0.npy").write_bytes(factor)
            (root / "eva/checkpoint.json").write_bytes(json_bytes({
                "slot": 0, "sha256": digest(factor), "state": {"stop_reason": "converged"},
            }))
            return digest(factor)

        root = self.repo.parent / "worker-original"
        factor_hash = initialize(root)
        labels = np.packbits(np.array([0, 1], dtype=np.uint8))
        normal = np.ones(100, dtype=np.float64) / 10
        b = io.BytesIO()
        np.save(b, normal, allow_pickle=False)
        normal_bytes = b.getvalue()
        expected = {}
        for seed in range(2):
            s = root / f"seed-{seed:03d}"
            s.mkdir()
            paired = {
                "seed_identity": {"seed_id": seed, "master_seed": 2026, "graph_id": 1, "dataset_id": 2},
                "initial_normal_sha256": digest(normal.astype("<f8").tobytes()),
                "initial_partition_sha256": digest(labels.tobytes()), "initial_cut": 1.0,
            }
            (s / "seed.json").write_bytes(json_bytes({"seed_id": seed, **paired}))
            (s / "initial_normal.npy").write_bytes(normal_bytes)
            (s / "initial_partition.bin").write_bytes(labels.tobytes())
            for method in ("gw", "kmeans_nm", "hs", "chs", "phs32", "phs96")[:6 if seed == 0 else 5]:
                d = s / method
                d.mkdir()
                b = io.BytesIO()
                np.savez_compressed(b, best_partition=labels, best=np.array([1.0]))
                trajectory = b.getvalue()
                receipt = json_bytes({
                    **paired, "seed_id": seed, "method": method, "graph_sha256": graph.digest(),
                    "factor_sha256": factor_hash, "source_sha256": "source", "protocol_sha256": "protocol",
                    "trajectory_sha256": digest(trajectory), "best_cut": 1.0,
                    "iterations": 100, "stop_reason": "iteration_limit",
                    "method_rng_identity": {
                        "method": method,
                        "proposal_entropy": seed_entropy(2026, 2, 1, 0, seed, PROPOSAL, method),
                        "fallback_entropy": seed_entropy(2026, 2, 1, 0, seed, FALLBACK, method),
                    },
                })
                (d / "trajectory.npz").write_bytes(trajectory)
                (d / "receipt.json").write_bytes(receipt)
                expected[d.relative_to(root).as_posix() + "/receipt.json"] = receipt
        events = []
        def emit(event, **payload):
            events.append(payload)
        def local_store(repo, prefix):
            return AppendOnlyGit(repo, prefix, allow_local=True)
        with patch("append_rounding_results.AppendOnlyGit", side_effect=local_store):
            initial = GraphBackup(graph, root, self.repo, 1, "adaptive", emit)
            initial.begin()
            self.assertEqual([e["trajectories"] for e in events], [10, 1])
            self.assertEqual(len(initial.seen), 11)
            before, tree = self.store.snapshot()
            self.assertEqual(sum(p.endswith("/backup.json") for p in tree), 11)
            fresh = self.repo.parent / "worker-after-reset"
            initialize(fresh)
            recovered = GraphBackup(graph, fresh, self.repo, 1, "adaptive", emit)
            recovered.begin()
            self.assertEqual(len(recovered.seen), 11)
            for path, data in expected.items():
                self.assertEqual((fresh / path).read_bytes(), data)
            self.assertEqual(self.store.snapshot()[0], before)
            wrong = self.repo.parent / "worker-wrong-factor"
            initialize(wrong, b"different factor")
            with self.assertRaises(PublicationConflict):
                GraphBackup(graph, wrong, self.repo, 1, "adaptive", emit).begin()
            self.assertFalse((wrong / "seed-000").exists())

if __name__ == "__main__":
    unittest.main()
