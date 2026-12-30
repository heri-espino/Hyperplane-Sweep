"""Experiment007 manual VM02 recovery: detach checkpoint read mappings.

Keep the original checkout and campaign identity. This explicitly versioned
operational adapter changes only where the existing checkpoint loader maps
its validated input bytes. It records its own SHA-256 and checkpoint lineage
in the campaign event log and published verification document.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

PINNED = "76d1bc5cfe22516ae908bb05231e662597e486ab"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class DetachedLoader:
    """A byte-identical shadow copy prevents a mapping locking the live slot."""

    def __init__(self, original, scratch):
        self.original = original
        self.scratch = Path(scratch)
        self.records = []
        self.mappings = []

    def __call__(self, folder, identity):
        folder = Path(folder)
        receipt_bytes = (folder / "checkpoint.json").read_bytes()
        receipt = json.loads(receipt_bytes)
        slot = receipt["slot"]
        if slot not in (0, 1) or receipt["state"]["identity"] != identity:
            raise ValueError("Checkpoint identity or slot mismatch")
        src = folder / f"factor-{slot}.npy"
        if not src.is_file():
            raise FileNotFoundError(src)
        if shutil.disk_usage(self.scratch).free < src.stat().st_size + 1024**3:
            raise OSError("Insufficient free disk space for detached checkpoint")
        shadow = self.scratch / f"load-{len(self.records):03d}"
        shadow.mkdir()
        dst = shadow / src.name
        # Do not move, unlink, or memory-map the original committed slot.
        shutil.copyfile(src, dst)
        (shadow / "checkpoint.json").write_bytes(receipt_bytes)
        if (folder / "checkpoint.json").read_bytes() != receipt_bytes:
            raise RuntimeError("Checkpoint changed while making the shadow copy")
        mapped, state = self.original(shadow, identity)
        # The original loader has checked the exact SHA-256 and full identity.
        self.mappings.append(mapped)
        record = {"slot": slot, "sha256": receipt["sha256"],
                  "sweep": state.get("sweep"), "bytes": dst.stat().st_size,
                  "source": str(src), "shadow": str(dst)}
        self.records.append(record)
        print("DETACHED_CHECKPOINT " + json.dumps(record, sort_keys=True), flush=True)
        return mapped, state

    def close(self):
        # Only called after the worker has finished or unwound.
        for mapped in self.mappings:
            mmap = getattr(mapped, "_mmap", None)
            if mmap is not None and not mmap.closed:
                mmap.close()
        self.mappings.clear()


def self_test(original):
    """Use tiny disposable files; prove exact bytes and replace while mapped."""
    with tempfile.TemporaryDirectory(prefix="hs-detached-selftest-") as temp:
        root = Path(temp)
        folder = root / "live"
        folder.mkdir()
        scratch = root / "shadow"
        scratch.mkdir()
        a = np.arange(24, dtype=np.float32).reshape(6, 4)
        p = folder / "factor-0.npy"
        np.save(p, a)
        identity = {"test": "detached-load"}
        receipt = {"slot": 0, "sha256": digest(p),
                   "state": {"identity": identity, "sweep": 7}}
        (folder / "checkpoint.json").write_text(json.dumps(receipt), encoding="utf-8")
        loader = DetachedLoader(original, scratch)
        try:
            old, state = loader(folder, identity)
            assert state["sweep"] == 7
            assert np.array_equal(old, a)
            assert digest(p) == receipt["sha256"]
            replacement = folder / "factor-0.tmp.npy"
            np.save(replacement, a + 1)
            os.replace(replacement, p)
            # Old bytes remain readable from the shadow; live slot is writable.
            assert np.array_equal(old, a)
            assert np.array_equal(np.load(p, allow_pickle=False), a + 1)
            try:
                loader(folder, identity)
            except ValueError:
                pass
            else:
                raise AssertionError("Corrupt live factor was accepted")
        finally:
            loader.close()
    print("PASS: exact checkpoint bytes, live slot replacement, corrupt hash rejection",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    from hyperplane_sweep.eva import solver
    from hyperplane_sweep.eva.checkpoint import load_checkpoint
    from hyperplane_sweep.benchmarks.registry import ROOT
    from hyperplane_sweep.execution import campaign, worker
    from hyperplane_sweep.execution.full_campaign import worker_arguments

    self_test(load_checkpoint)
    if args.self_test:
        return 0

    if os.name != "nt" or os.environ.get("COMPUTERNAME", "").lower() != "pcag103a-02":
        raise RuntimeError("This recovery adapter is restricted to PCAG103A-02")
    if Path.cwd().resolve() != ROOT.resolve():
        raise RuntimeError("Run inside the original source checkout")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    if head != PINNED or dirty:
        raise RuntimeError("Expected clean original pinned numerical checkout")

    import psutil
    for process in psutil.process_iter(["name"]):
        if (process.info["name"] or "").lower() in ("runner.listener.exe", "runner.worker.exe"):
            raise RuntimeError("Stop the idle Actions runner before manual recovery")

    base = Path(os.environ["LOCALAPPDATA"]) / "Hyperplane-Sweep"
    prefix = base / "envs" / "hyperplane-sweep"
    import sys
    if Path(sys.prefix).resolve() != prefix.resolve():
        raise RuntimeError("Use the original provisioned Conda environment")
    local_root = base / "runs"
    run = local_root / "snap_dimacs10" / "experiment007" / "PCAG103A-02-liveJournal" / "graphs" / "g010-liveJournal"
    graph_root = run / "graphs" / "g010-liveJournal"
    checkpoint = graph_root / "eva" / "checkpoint.json"
    if not (run / "experiment_manifest.json").is_file() or not checkpoint.is_file():
        raise RuntimeError("Existing manifest and committed checkpoint required; no fresh solve")
    cp = json.loads(checkpoint.read_text(encoding="utf-8"))
    slot = cp["slot"]
    if slot not in (0, 1):
        raise RuntimeError("Invalid committed slot")
    factor = checkpoint.parent / f"factor-{slot}.npy"
    if not factor.is_file() or digest(factor) != cp["sha256"]:
        raise RuntimeError("Existing factor is missing or corrupt; no fresh solve")
    provenance = {
        "adapter": "detached-checkpoint-read-v1",
        "adapter_file_sha256": digest(Path(__file__)),
        "original_source_commit": PINNED,
        "graph": "liveJournal",
        "initial_checkpoint_sha256": cp["sha256"],
        "initial_checkpoint_sweep": cp["state"].get("sweep"),
        "initial_checkpoint_stop_reason": cp["state"].get("stop_reason"),
        "completed_rounding_receipts": len(list(graph_root.glob("seed-*/*/receipt.json"))),
        "rounding_resume_files": len(list(graph_root.glob("seed-*/*/resume.json"))),
        "note": "Runtime I/O adapter: exact-byte shadow read; original numerical solver and source identity retained.",
    }
    print("RECOVERY_PROVENANCE " + json.dumps(provenance, sort_keys=True), flush=True)
    scratch_base = base / "recovery-snapshots"
    scratch_base.mkdir(parents=True, exist_ok=True)
    # The numerical worker still enforces its normal source, hardware,
    # environment, RNG, manifest and single-writer lock checks.
    with tempfile.TemporaryDirectory(prefix="liveJournal-", dir=scratch_base) as scratch:
        loader = DetachedLoader(load_checkpoint, scratch)
        original_loader = solver.load_checkpoint
        original_event = campaign._append_event
        original_bundle = worker.build_graph_bundle

        def event_with_provenance(run_dir, event, **kwargs):
            if event == "campaign_attempt_started":
                kwargs["recovery_adapter"] = provenance
            return original_event(run_dir, event, **kwargs)

        def bundle_with_provenance(*positional, **kwargs):
            verification = dict(kwargs["verification"])
            verification["recovery_adapter"] = {**provenance, "detached_loads": loader.records}
            kwargs["verification"] = verification
            return original_bundle(*positional, **kwargs)

        try:
            solver.load_checkpoint = loader
            campaign._append_event = event_with_provenance
            worker.build_graph_bundle = bundle_with_provenance
            result = worker.run_worker(worker_arguments("snap_dimacs10", "liveJournal", "02", local_root))
            print(json.dumps(result, indent=2, default=str), flush=True)
            return 0 if result.get("status") == "complete" else 2
        finally:
            solver.load_checkpoint = original_loader
            campaign._append_event = original_event
            worker.build_graph_bundle = original_bundle
            loader.close()


if __name__ == "__main__":
    raise SystemExit(main())
