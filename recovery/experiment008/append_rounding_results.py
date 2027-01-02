"""Append-only raw trajectory transport for the frozen SNAP experiment008.

Operational adapter, deliberately outside the numerical source tree. The
owner-directed continuation publishes raw completed trajectories in immutable
batches of ten. It performs identity and byte-checksum checks only; it does not
re-solve EVA, replay methods, or run a second verification stage.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import random
import subprocess
import tempfile
import time
from pathlib import Path, PurePosixPath

SOURCE = "e360d8b20aaaec28c767d9013f22ac23660f0e26"
CAMPAIGN = "dcee542e438fa78cb801a3de12b180aacfa3c86132b43ddd2344d8152370773b"
PREFIX = "results/snap_dimacs10/experiment008"
METHODS = ("gw", "kmeans_nm", "hs", "chs", "phs32", "phs96")
BATCH = 10
MAX_BLOB = 90 * 1024 * 1024


class PublicationConflict(RuntimeError):
    pass


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def safe_path(path):
    p = PurePosixPath(path)
    if (p.is_absolute() or not p.parts or p.as_posix() != path
            or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", q)
                   or q.lower() in (".", "..", ".git") for q in p.parts)):
        raise ValueError("Unsafe publication path: " + path)
    return path


def batch_sizes(n):
    if n < 0:
        raise ValueError("Negative number of trajectories")
    return [BATCH] * (n // BATCH) + ([n % BATCH] if n % BATCH else [])


class AppendOnlyGit:
    """Use a temporary index; never change the source checkout or force-push."""

    def __init__(self, repo, prefix, *, allow_local=False):
        self.repo = Path(repo)
        self.prefix = safe_path(prefix)
        url = self.git("remote", "get-url", "origin").stdout.decode().strip()
        if not allow_local and not re.fullmatch(
                r"(?:https://github\.com/|git@github\.com:)heri-espino/Hyperplane-Sweep(?:\.git)?", url, re.I):
            raise PublicationConflict("Unexpected or credential-bearing publication remote")

    def git(self, *args, data=None, index=None, check=True):
        env = os.environ.copy()
        env.pop("GIT_INDEX_FILE", None)
        env["GIT_TERMINAL_PROMPT"] = "0"
        if index is not None:
            env["GIT_INDEX_FILE"] = str(index)
        p = subprocess.run(["git", *args], cwd=self.repo, env=env, input=data,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if check and p.returncode:
            # Never echo Git stderr, which may contain a credential-bearing URL.
            raise PublicationConflict(f"git {args[0]} failed (exit {p.returncode})")
        return p

    def snapshot(self):
        self.git("fetch", "--no-tags", "origin",
                 "+refs/heads/main:refs/remotes/origin/main")
        base = self.git("rev-parse", "refs/remotes/origin/main").stdout.decode().strip()
        tree = self.git("ls-tree", "-r", "-z", base, "--", self.prefix).stdout
        blobs = {}
        for entry in tree.split(b"\0"):
            if not entry:
                continue
            meta, path = entry.decode("utf-8").split("\t", 1)
            mode, kind, oid = meta.split()
            if mode != "100644" or kind != "blob" or not path.startswith(self.prefix + "/"):
                raise PublicationConflict("Unexpected object in partial result tree")
            rel = safe_path(path[len(self.prefix) + 1:])
            blobs[rel] = oid
        return base, blobs

    def read(self, oid):
        return self.git("cat-file", "blob", oid).stdout

    def append(self, files):
        objects = {}
        for path, data in files.items():
            safe_path(path)
            if not isinstance(data, bytes) or len(data) > MAX_BLOB:
                raise ValueError("Invalid or oversized recovery blob: " + path)
            objects[path] = self.git("hash-object", "-w", "--stdin", data=data).stdout.decode().strip()
        if not objects:
            return None
        for attempt in range(24):
            base, existing = self.snapshot()
            for path, oid in objects.items():
                if path in existing and existing[path] != oid:
                    raise PublicationConflict("Immutable recovery path conflict: " + path)
            missing = {p: oid for p, oid in objects.items() if p not in existing}
            if not missing:
                return base
            with tempfile.TemporaryDirectory(prefix="hs-append-index-") as tmp:
                index = Path(tmp) / "index"
                self.git("read-tree", base, index=index)
                changes = "".join(f"100644 {oid}\t{self.prefix}/{path}\0"
                                  for path, oid in sorted(missing.items())).encode()
                self.git("update-index", "-z", "--index-info", data=changes, index=index)
                tree = self.git("write-tree", index=index).stdout.decode().strip()
                commit = self.git("commit-tree", tree, "-p", base, "-m",
                                  f"experiment008: append partial results {self.prefix.rsplit('/', 1)[-1]}",
                                  index=index).stdout.decode().strip()
                result = self.git("push", "origin", f"{commit}:refs/heads/main", check=False)
            if result.returncode == 0:
                _, remote = self.snapshot()
                if not all(remote.get(path) == oid for path, oid in objects.items()):
                    raise PublicationConflict("Remote read-back does not match appended Git blobs")
                return commit
            # Concurrent VM publishers can race the same main ref. Full-jitter
            # exponential backoff breaks the synchronized retry pattern while
            # preserving append-only, fast-forward-only publication.
            cap = min(8.0, 0.25 * (2 ** min(attempt, 5)))
            time.sleep(random.uniform(0.05, cap))
        raise PublicationConflict(
            f"Append push retries exhausted after 24 attempts "
            f"(last git push exit={result.returncode}); local files remain intact"
        )


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise PublicationConflict("Conflicting local recovery file: " + path.name)
        return
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".recovery-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        # The campaign owns an exclusive worker/run lock. Do not replace an
        # existing result even if an unexpected external writer appears.
        if path.exists():
            if path.read_bytes() != data:
                raise PublicationConflict("Local recovery race: " + path.name)
        else:
            from hyperplane_sweep.benchmarks.persistence import atomic_replace
            atomic_replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


class GraphBackup:
    def __init__(self, graph, root, repo, graph_id, name, emit, graph_sha256=None):
        self.graph, self.root, self.emit = graph, Path(root), emit
        self.graph_sha256 = graph_sha256
        self.store = AppendOnlyGit(repo, f"{PREFIX}/partial/g{graph_id:03d}-{name}")
        self.binding = None
        self.seen = set()
        self.pending = []
        self.adapter_sha256 = digest(Path(__file__).read_bytes())
        self.adapter_commit = os.environ.get("GITHUB_SHA")

    def paths(self, seed, method):
        if seed not in range(31) or method not in METHODS:
            raise PublicationConflict("Unexpected seed or method")
        s = f"seed-{seed:03d}"
        m = f"{s}/{method}"
        return m, [f"{s}/seed.json", f"{s}/initial_normal.npy",
                   f"{s}/initial_partition.bin", f"{m}/trajectory.npz",
                   f"{m}/receipt.json"]

    def validate(self, seed, method, files):
        import numpy as np
        from hyperplane_sweep.random_streams import seed_entropy, PROPOSAL, FALLBACK
        m, names = self.paths(seed, method)
        if set(files) != set(names):
            raise PublicationConflict("Incomplete trajectory payload: " + m)
        sm, normal, partition, trace, receipt = [files[p] for p in names]
        sd, rd = json.loads(sm), json.loads(receipt)
        ident = self.binding["identity"]
        expected_rng = {
            "method": method,
            "proposal_entropy": seed_entropy(2026, ident["dataset_id"], ident["graph_id"], 0, seed, PROPOSAL, method),
            "fallback_entropy": seed_entropy(2026, ident["dataset_id"], ident["graph_id"], 0, seed, FALLBACK, method),
        }
        expected = {
            "seed_id": seed, "method": method, "graph_sha256": ident["graph_sha256"],
            "source_sha256": ident["source_sha256"], "protocol_sha256": ident["protocol_sha256"],
            "factor_sha256": self.binding["factor_sha256"], "trajectory_sha256": digest(trace),
            "method_rng_identity": expected_rng,
        }
        if any(rd.get(k) != v for k, v in expected.items()):
            raise PublicationConflict("Trajectory identity/checksum mismatch: " + m)
        if any(rd.get(k) != sd.get(k) for k in
               ("seed_identity", "initial_normal_sha256", "initial_partition_sha256", "initial_cut")):
            raise PublicationConflict("Paired seed metadata mismatch: " + m)
        si = sd["seed_identity"]
        if (sd.get("seed_id") != seed or si.get("seed_id") != seed
                or si.get("master_seed") != 2026 or si.get("graph_id") != ident["graph_id"]
                or si.get("dataset_id") != ident["dataset_id"]):
            raise PublicationConflict("Seed identity mismatch: " + m)
        n = np.load(io.BytesIO(normal), allow_pickle=False)
        if (n.shape != (100,) or digest(np.asarray(n, dtype="<f8").tobytes()) != sd["initial_normal_sha256"]
                or len(partition) != (self.graph.n + 7) // 8
                or digest(partition) != sd["initial_partition_sha256"]):
            raise PublicationConflict("Initial normal/partition checksum mismatch: " + m)
        # Structural/checksum validation only. Do not recompute objective cuts
        # during publication or restore; the numerical runner already records
        # the best cut and performs its in-algorithm terminal check.
        with np.load(io.BytesIO(trace), allow_pickle=False) as z:
            packed = z["best_partition"]
            if packed.dtype != np.uint8 or packed.size != (self.graph.n + 7) // 8:
                raise PublicationConflict("Invalid final partition: " + m)
        if not isinstance(rd.get("iterations"), int) or not 0 <= rd["iterations"] <= 100 or not rd.get("stop_reason"):
            raise PublicationConflict("Missing or invalid terminal receipt: " + m)

    def begin(self):
        from hyperplane_sweep.benchmarks.persistence import sha256
        ident = json.loads((self.root / "identity.json").read_text(encoding="utf-8"))
        checkpoint = json.loads((self.root / "eva/checkpoint.json").read_text(encoding="utf-8"))
        if (ident["benchmark"] != "snap_dimacs10" or ident["seed_ids"] != list(range(31))
                or ident["master_seed"] != 2026 or ident["eva"]["rank"] != 100
                or ident["rounding"]["max_rounds"] != 100 or ident["rounding"]["iteration_patience"] != 100
                or checkpoint["state"]["stop_reason"] != "converged"
                or ident["graph_sha256"] != (self.graph_sha256 or self.graph.digest())):
            raise PublicationConflict("Frozen graph/EVA identity mismatch")
        factor = self.root / "eva" / f"factor-{checkpoint['slot']}.npy"
        if sha256(factor) != checkpoint["sha256"]:
            raise PublicationConflict("EVA checkpoint checksum mismatch")
        base, blobs = self.store.snapshot()
        camp = json.loads(self.store.git("show", f"{base}:{PREFIX}/campaign.json").stdout)
        # Keep the graph's original source fingerprint in the immutable binding.
        # A previously converged EVA factor remains reusable when its own
        # checkpoint identity agrees with the graph identity, even if a VM's
        # broader package fingerprint differs from the campaign fingerprint.
        # The rounding implementation itself remains pinned to SOURCE.
        if (camp["campaign_identity_sha256"] != CAMPAIGN or camp["source_commit_sha"] != SOURCE
                or camp["protocol_sha256"] != ident["protocol_sha256"]):
            raise PublicationConflict("Remote campaign/protocol identity mismatch")
        self.binding = {
            "schema_version": 1, "status": "partial_recovery_not_final_verification",
            "campaign_identity_sha256": CAMPAIGN, "source_commit_sha": SOURCE,
            "factor_sha256": checkpoint["sha256"], "identity": ident,
        }
        if blobs:
            if "binding.json" not in blobs or json.loads(self.store.read(blobs["binding.json"])) != self.binding:
                raise PublicationConflict("Remote recovery binding differs; refusing cross-factor reuse")
            covered = {"binding.json"}
            for path in sorted(blobs):
                match = re.fullmatch(r"seed-(\d{3})/([a-z0-9_]+)/backup.json", path)
                if not match:
                    continue
                seed, method = int(match[1]), match[2]
                m, names = self.paths(seed, method)
                record = json.loads(self.store.read(blobs[path]))
                if (record.get("status") != "partial_recovery" or record.get("seed_id") != seed
                        or record.get("method") != method or record.get("binding_sha256") != digest(json_bytes(self.binding))
                        or not re.fullmatch(r"[0-9a-f]{64}", str(record.get("adapter_sha256", "")))
                        or set(record.get("files", {})) != set(names)):
                    raise PublicationConflict("Invalid backup manifest: " + path)
                if any(p not in blobs for p in names):
                    raise PublicationConflict("Missing committed recovery file: " + path)
                files = {p: self.store.read(blobs[p]) for p in names}
                if any(digest(data) != record["files"][p] for p, data in files.items()):
                    raise PublicationConflict("Remote SHA-256 mismatch: " + path)
                self.validate(seed, method, files)
                # The original method receipt must be restored last.
                for p in names:
                    atomic_bytes(self.root / p, files[p])
                self.seen.add((seed, method))
                covered.update(names)
                covered.add(path)
            if covered != set(blobs):
                raise PublicationConflict("Unexpected or unmanifested recovery files")
        # Immediately rescue prior completed local receipts, even if fewer than ten.
        for seed in range(31):
            for method in METHODS:
                m, _ = self.paths(seed, method)
                if (seed, method) not in self.seen and (self.root / m / "receipt.json").is_file():
                    self.pending.append((seed, method))
        self.flush(final=True)
        print(f"[partial recovery] {self.root.name}: {len(self.seen)} trajectories durable", flush=True)

    def add(self, seed, method):
        item = (seed, method)
        if item not in self.seen and item not in self.pending:
            self.pending.append(item)
        self.flush()

    def flush(self, final=False):
        if self.binding is None:
            return
        while len(self.pending) >= BATCH or (final and self.pending):
            started = time.perf_counter_ns()
            group = self.pending[:BATCH]
            files = {"binding.json": json_bytes(self.binding)}
            for seed, method in group:
                m, names = self.paths(seed, method)
                payload = {p: (self.root / p).read_bytes() for p in names}
                self.validate(seed, method, payload)
                for p, data in payload.items():
                    if p in files and files[p] != data:
                        raise PublicationConflict("Inconsistent shared seed file: " + p)
                    files[p] = data
                files[m + "/backup.json"] = json_bytes({
                    "status": "partial_recovery", "seed_id": seed, "method": method,
                    "binding_sha256": digest(json_bytes(self.binding)),
                    "adapter_sha256": self.adapter_sha256,
                    "adapter_commit": self.adapter_commit,
                    "files": {p: digest(data) for p, data in payload.items()},
                })
            commit = self.store.append(files)
            self.seen.update(group)
            del self.pending[:len(group)]
            self.emit("partial_publication_finished", graph=self.binding["identity"]["graph_name"],
                      commit=commit, trajectories=len(group), durable_total=len(self.seen),
                      publication_wall_ns=time.perf_counter_ns() - started)
            print(f"[partial recovery] {len(self.seen)}/186 durable, commit {commit}", flush=True)


def install():
    """Install only at the campaign boundary; numerical functions remain unchanged."""
    import hyperplane_sweep.execution.campaign as campaign
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=campaign.ROOT).decode().strip()
    if head != SOURCE or os.environ.get("HYPERPLANE_SWEEP_SOURCE_SHA") != SOURCE:
        raise PublicationConflict("Append adapter requires the exact frozen source")
    original = campaign.run_graph

    def run_graph(graph, root, dataset_id, graph_id, *args, **kwargs):
        if kwargs.get("benchmark") != "snap_dimacs10":
            return original(graph, root, dataset_id, graph_id, *args, **kwargs)
        emit = kwargs.get("event_callback") or (lambda *a, **k: None)
        backup = GraphBackup(graph, root, campaign.ROOT, graph_id, kwargs["graph_name"], emit)

        def callback(event, **payload):
            emit(event, **payload)
            if event == "eva_finished" and payload.get("stop_reason") == "converged":
                backup.begin()
            elif event == "method_finished":
                backup.add(int(payload["seed_id"]), payload["method"])
            elif event == "graph_finished":
                backup.flush(final=True)

        kwargs["event_callback"] = callback
        try:
            return original(graph, root, dataset_id, graph_id, *args, **kwargs)
        finally:
            # Best effort on orderly Python exceptions; an abrupt power loss
            # cannot run this handler. Never mark incomplete work as complete.
            backup.flush(final=True)

    campaign.run_graph = run_graph
    print("experiment008 append-only recovery installed", flush=True)
