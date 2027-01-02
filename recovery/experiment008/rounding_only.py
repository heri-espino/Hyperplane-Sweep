"""Resume experiment008 rounding only from the existing converged EVA factors.

This adapter deliberately does not call solve_eva, run_campaign, run_worker,
verify_campaign, or verify_published_graph. It uses the frozen numerical source
and existing graph/seed identities, resumes native rounding checkpoints, and
publishes immutable trajectory batches of ten to main.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

import numpy as np
from numba import set_num_threads
from threadpoolctl import threadpool_limits

from hyperplane_sweep.benchmarks.identity import source_fingerprint
from hyperplane_sweep.benchmarks.persistence import (
    atomic_json,
    atomic_npy,
    atomic_npz,
    atomic_replace,
    load_rounding_checkpoint,
    save_rounding_checkpoint,
    sha256,
)
from hyperplane_sweep.benchmarks.registry import ROOT, load_graph, resolve_graphs
from hyperplane_sweep.objective import cut_weight
from hyperplane_sweep.random_streams import (
    rng,
    seed_entropy,
    INITIAL,
    PROPOSAL,
    FALLBACK,
    ORDER,
)
from hyperplane_sweep.rounding import METHODS, run_rounding
from hyperplane_sweep.rounding.geometry import unit, project
from hyperplane_sweep.rounding.stopping import RoundingConfig
from hyperplane_sweep.execution.publishing import assign_static_shard, graph_slug

from append_rounding_results import (
    CAMPAIGN,
    SOURCE,
    GraphBackup,
    PublicationConflict,
)

CAMPAIGN_ID = "experiment008"
PROTOCOL_ID = "hyperplane-sweep-protocol-v11"
EXPECTED_SEEDS = list(range(31))
EXPECTED_METHODS = list(METHODS)


def atomic_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise PublicationConflict("Refusing to overwrite different bytes: " + str(path))
        return
    import tempfile

    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            if path.read_bytes() != data:
                raise PublicationConflict("Concurrent local write conflict: " + str(path))
        else:
            atomic_replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def remote_completion(repo: Path, graph_id: int, graph_name: str) -> dict | None:
    relative = (
        f"results/snap_dimacs10/{CAMPAIGN_ID}/graphs/"
        f"g{graph_id:03d}-{graph_name}/COMPLETED.json"
    )
    result = subprocess.run(
        ["git", "show", f"refs/remotes/origin/main:{relative}"],
        cwd=repo,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode:
        return None
    marker = json.loads(result.stdout)
    if marker.get("status") != "complete":
        raise PublicationConflict("Remote graph marker is not complete: " + graph_name)
    return marker


def seed_identity(master: int, dataset_id: int, graph_id: int, seed_id: int) -> dict:
    return {
        "master_seed": int(master),
        "dataset_id": int(dataset_id),
        "graph_id": int(graph_id),
        "factor_start": 0,
        "seed_id": int(seed_id),
        "initial_stream": INITIAL,
        "proposal_stream": PROPOSAL,
        "fallback_stream": FALLBACK,
        "order_stream": ORDER,
        "algorithm": "PCG64",
        "initial_entropy": seed_entropy(
            master, dataset_id, graph_id, 0, seed_id, INITIAL
        ),
    }


def load_or_create_seed(graph, y, identity, seed_id: int, seed_folder: Path):
    """Reuse the exact stored paired start; create it only if wholly absent."""
    seed_path = seed_folder / "seed.json"
    normal_path = seed_folder / "initial_normal.npy"
    partition_path = seed_folder / "initial_partition.bin"
    existing = [p.exists() for p in (seed_path, normal_path, partition_path)]

    if any(existing) and not all(existing):
        raise PublicationConflict(
            f"Incomplete paired-start files for seed {seed_id}; preserving them for inspection."
        )

    if not any(existing):
        initial_rng = rng(
            identity["master_seed"], identity["dataset_id"], identity["graph_id"],
            seed_id=seed_id, stream=INITIAL,
        )
        normal = unit(initial_rng.standard_normal(y.shape[1]))
        labels = (project(y, normal) > 0).astype(np.uint8)
        partition = np.packbits(labels).tobytes()
        normal_hash = hashlib.sha256(
            np.asarray(normal, dtype="<f8").tobytes()
        ).hexdigest()
        partition_hash = hashlib.sha256(partition).hexdigest()
        order_rng = rng(
            identity["master_seed"], identity["dataset_id"], identity["graph_id"],
            seed_id=seed_id, stream=ORDER,
        )
        order = [str(value) for value in order_rng.permutation(METHODS)]
        start = {
            "seed_id": int(seed_id),
            "seed_identity": seed_identity(
                identity["master_seed"], identity["dataset_id"],
                identity["graph_id"], seed_id,
            ),
            "initial_normal_sha256": normal_hash,
            "initial_partition_sha256": partition_hash,
            "initial_cut": float(cut_weight(graph, labels)),
            "method_execution_order": order,
            "pairing_rule": "same initial normal and partition for all six methods",
            "method_rng_rule": "separate deterministic proposal/fallback streams keyed by method code",
        }
        seed_folder.mkdir(parents=True, exist_ok=True)
        atomic_npy(normal_path, normal)
        atomic_bytes(partition_path, partition)
        atomic_json(seed_path, start)
        return start, np.asarray(normal, dtype=np.float64)

    start = json.loads(seed_path.read_text(encoding="utf-8"))
    normal = np.load(normal_path, allow_pickle=False)
    partition = partition_path.read_bytes()
    expected_identity = seed_identity(
        identity["master_seed"], identity["dataset_id"],
        identity["graph_id"], seed_id,
    )
    normal_hash = hashlib.sha256(
        np.asarray(normal, dtype="<f8").tobytes()
    ).hexdigest()
    partition_hash = hashlib.sha256(partition).hexdigest()
    if (
        start.get("seed_id") != seed_id
        or start.get("seed_identity") != expected_identity
        or start.get("initial_normal_sha256") != normal_hash
        or start.get("initial_partition_sha256") != partition_hash
        or normal.shape != (int(identity["eva"]["rank"]),)
        or len(partition) != (graph.n + 7) // 8
    ):
        raise PublicationConflict(f"Stored paired-start identity/checksum mismatch: seed {seed_id}")
    order = start.get("method_execution_order")
    if not isinstance(order, list) or len(order) != len(METHODS) or set(order) != set(METHODS):
        raise PublicationConflict(f"Stored method order is invalid: seed {seed_id}")
    return start, np.asarray(normal, dtype=np.float64)


def validate_frozen_graph(graph, raw_sha: str, graph_root: Path, expected_machine: str):
    identity_path = graph_root / "identity.json"
    metadata_path = graph_root / "graph.json"
    checkpoint_path = graph_root / "eva" / "checkpoint.json"
    for path in (identity_path, metadata_path, checkpoint_path):
        if not path.is_file():
            raise FileNotFoundError(f"Existing experiment008 state is incomplete: {path}")

    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))

    if (
        identity.get("benchmark") != "snap_dimacs10"
        or identity.get("seed_ids") != EXPECTED_SEEDS
        or identity.get("master_seed") != 2026
        or identity.get("eva", {}).get("rank") != 100
        or identity.get("rounding", {}).get("max_rounds") != 100
        or identity.get("rounding", {}).get("iteration_patience") != 100
        or identity.get("rounding", {}).get("gw_patience_enabled") is not False
        or identity.get("rounding", {}).get("workers") != 32
    ):
        raise PublicationConflict("Frozen experiment008 numerical identity mismatch.")
    if str(identity.get("machine", "")).casefold() != expected_machine.casefold():
        raise PublicationConflict(
            "The local checkpoint belongs to a different VM; refusing cross-machine migration."
        )
    if identity.get("protocol_sha256") != sha256(ROOT / "configs/protocol.yaml"):
        raise PublicationConflict("Frozen protocol checksum mismatch.")
    canonical_sha = graph.digest()
    if canonical_sha != identity.get("graph_sha256"):
        raise PublicationConflict("Canonical graph checksum differs from the saved experiment.")
    if canonical_sha != metadata.get("canonical_graph_sha256"):
        raise PublicationConflict("Canonical graph checksum differs from graph metadata.")
    if (
        metadata.get("benchmark") != "snap_dimacs10"
        or metadata.get("graph_id") != identity.get("graph_id")
        or metadata.get("graph_name") != identity.get("graph_name")
        or identity.get("graph_name") is None
    ):
        raise PublicationConflict("Saved graph metadata does not match the graph identity.")
    if raw_sha != metadata.get("raw_graph_sha256"):
        raise PublicationConflict("Raw Matrix Market bytes differ from graph metadata.")
    if checkpoint.get("state", {}).get("stop_reason") != "converged":
        raise PublicationConflict("The saved EVA checkpoint is not terminal/converged.")

    # The checkpoint is the authoritative two-slot manifest. Some valid
    # experiment008 VM folders predate factor_reference.json, so do not require
    # that redundant sidecar: validate the active slot directly against the
    # checkpoint's SHA-256 and the loaded array shape.
    checkpoint_identity = checkpoint.get("state", {}).get("identity", {})
    if (
        checkpoint_identity.get("source_sha256") != identity.get("source_sha256")
        or checkpoint_identity.get("graph_sha256") != canonical_sha
        or checkpoint_identity.get("rank") != 100
        or str(checkpoint_identity.get("machine", "")).casefold() != expected_machine.casefold()
    ):
        raise PublicationConflict("Saved EVA checkpoint identity differs from its graph identity.")

    if identity.get("source_sha256") != source_fingerprint():
        print(
            "WARNING: saved graph source fingerprint differs from the frozen package; "
            "the original fingerprint is retained in the publication binding. "
            "The checkpoint/graph identity, protocol, rank and convergence must still match.",
            flush=True,
        )

    slot = int(checkpoint["slot"])
    if slot not in (0, 1):
        raise PublicationConflict("Invalid active EVA checkpoint slot.")
    factor_path = graph_root / "eva" / f"factor-{slot}.npy"
    factor_sha = checkpoint.get("sha256")
    if not factor_sha or sha256(factor_path) != factor_sha:
        raise PublicationConflict("Active EVA factor checksum differs from checkpoint.json.")
    factor = np.load(factor_path, mmap_mode="r", allow_pickle=False)
    if factor.shape != (graph.n, 100):
        raise PublicationConflict("Existing EVA factor file has the wrong shape.")
    if str(factor.dtype) != str(identity["eva"]["dtype"]):
        raise PublicationConflict("Existing EVA factor dtype differs from the saved identity.")
    return identity, metadata, factor, factor_sha, canonical_sha


def run_graph_rounding(
    graph, raw_sha: str, graph_root: Path, record, expected_machine: str, repo: Path
):
    identity, graph_meta, factor, factor_sha, canonical_sha = validate_frozen_graph(
        graph, raw_sha, graph_root, expected_machine
    )
    config = RoundingConfig(**identity["rounding"])
    backup = GraphBackup(
        graph, graph_root, repo, record.graph_id, record.name,
        lambda event, **payload: print(
            json.dumps({"event": event, **payload}, sort_keys=True), flush=True
        ),
        graph_sha256=canonical_sha,
    )
    # This restores any previously pushed trajectories and immediately rescues
    # completed local receipts in immutable batches of ten. It does not replay
    # the methods or re-solve EVA.
    backup.begin()

    expected = len(EXPECTED_SEEDS) * len(EXPECTED_METHODS)

    def write_coverage():
        items = []
        for sid in EXPECTED_SEEDS:
            for candidate in EXPECTED_METHODS:
                folder = graph_root / f"seed-{sid:03d}" / candidate
                if (folder / "receipt.json").is_file() and (folder / "trajectory.npz").is_file():
                    items.append(f"{sid}:{candidate}")
        atomic_json(graph_root / "coverage.json", {
            "status": "complete" if len(items) == expected else "partial",
            "completed": len(items),
            "expected": expected,
            "completed_items": items,
            "seed_count": len(EXPECTED_SEEDS),
            "seed_ids": EXPECTED_SEEDS,
            "methods": list(EXPECTED_METHODS),
            "eva_stop_reason": "converged_existing_factor_reused",
            "factor_sha256": factor_sha,
            "stage2_verification": "not_run_by_owner_instruction",
        })
        return items

    write_coverage()
    master = int(identity["master_seed"])
    dataset_id = int(identity["dataset_id"])
    graph_id = int(identity["graph_id"])
    reference_cut = graph_meta.get("reference_cut")
    reference_status = graph_meta.get("reference_status", "unverified")
    reference_tolerance = float(graph_meta.get("reference_tolerance", 1e-6))
    stop_on_reference = bool(graph_meta.get("stop_on_reference_optimum", False))
    certified_optimum = graph_meta.get("certified_optimum")
    certificate_sha = graph_meta.get("certificate_sha256")

    for seed_id in EXPECTED_SEEDS:
        seed_folder = graph_root / f"seed-{seed_id:03d}"
        seed_meta, normal = load_or_create_seed(
            graph, factor, identity, seed_id, seed_folder
        )
        paired = {
            "seed_identity": seed_meta["seed_identity"],
            "initial_normal_sha256": seed_meta["initial_normal_sha256"],
            "initial_partition_sha256": seed_meta["initial_partition_sha256"],
            "initial_cut": float(seed_meta["initial_cut"]),
        }

        for method in seed_meta["method_execution_order"]:
            method_folder = seed_folder / method
            trajectory_path = method_folder / "trajectory.npz"
            receipt_path = method_folder / "receipt.json"
            if receipt_path.exists() or trajectory_path.exists():
                if not receipt_path.is_file() or not trajectory_path.is_file():
                    raise PublicationConflict(
                        f"One of receipt/trajectory exists without the other: {method_folder}"
                    )
                if (seed_id, method) not in backup.seen:
                    backup.add(seed_id, method)
                continue

            method_folder.mkdir(parents=True, exist_ok=True)
            method_rng_identity = {
                "method": method,
                "proposal_entropy": seed_entropy(
                    master, dataset_id, graph_id, 0, seed_id, PROPOSAL, method
                ),
                "fallback_entropy": seed_entropy(
                    master, dataset_id, graph_id, 0, seed_id, FALLBACK, method
                ),
            }
            checkpoint_identity = {
                "graph_sha256": canonical_sha,
                "factor_sha256": factor_sha,
                "seed_id": seed_id,
                "method": method,
                "source_sha256": identity["source_sha256"],
                "protocol_sha256": identity["protocol_sha256"],
                "rounding_config": identity["rounding"],
                "paired": paired,
                "method_rng_identity": method_rng_identity,
            }

            resume_path = method_folder / "resume.json"
            orphan_slots = list(method_folder.glob("resume-*.npz"))
            if orphan_slots and not resume_path.is_file():
                raise PublicationConflict(
                    f"Orphan rounding checkpoint slot(s) without resume.json: {method_folder}"
                )
            resume_state = (
                load_rounding_checkpoint(method_folder, checkpoint_identity)
                if resume_path.is_file() else None
            )
            proposal_rng = rng(
                master, dataset_id, graph_id,
                seed_id=seed_id, stream=PROPOSAL, method=method,
            )
            fallback_rng = rng(
                master, dataset_id, graph_id,
                seed_id=seed_id, stream=FALLBACK, method=method,
            )
            callback = lambda snapshot, folder=method_folder, ident=checkpoint_identity: (
                save_rounding_checkpoint(folder, snapshot, ident)
            )

            print(
                f"START {record.name} seed={seed_id} method={method} "
                f"resume={resume_state is not None}",
                flush=True,
            )
            trace, labels, receipt = run_rounding(
                graph, factor, method, normal, proposal_rng, fallback_rng,
                config, checkpoint_callback=callback, resume_state=resume_state,
            )
            if abs(float(receipt["initial_cut"]) - float(paired["initial_cut"])) > 1e-8:
                raise ArithmeticError("Paired initial cut differs from the saved seed receipt.")

            atomic_npz(
                trajectory_path,
                **trace,
                best_partition=np.packbits(np.asarray(labels, dtype=np.uint8)),
            )
            final_receipt = {
                **receipt,
                **paired,
                "method_rng_identity": method_rng_identity,
                "factor_sha256": factor_sha,
                "trajectory_sha256": sha256(trajectory_path),
                "seed_id": int(seed_id),
                "graph_sha256": canonical_sha,
                "source_sha256": identity["source_sha256"],
                "protocol_sha256": identity["protocol_sha256"],
                "reference_cut": reference_cut,
                "reference_status": reference_status,
                "reference_basis": graph_meta.get("reference_basis"),
                "reference_source_url": graph_meta.get("reference_source_url"),
                "reference_table": graph_meta.get("reference_table"),
                "reference_registry_path": graph_meta.get("reference_registry_path"),
                "reference_registry_sha256": graph_meta.get("reference_registry_sha256"),
                "stop_on_reference_optimum": stop_on_reference,
                "reference_target": float(reference_cut) if stop_on_reference else None,
                "reference_target_tolerance": float(reference_tolerance) if stop_on_reference else None,
                "reference_target_reached": receipt.get("stop_reason") == "published_optimum_reached",
                "certified_optimum": certified_optimum,
                "certificate_sha256": certificate_sha,
                "reference_quality_percent": (
                    100.0 * float(receipt["best_cut"]) / float(reference_cut)
                    if reference_cut not in (None, 0) else None
                ),
            }
            atomic_json(receipt_path, final_receipt)

            # Keep terminal rounding checkpoints in the VM save directory.
            # The completed trajectory is also pushed to GitHub in a batch of 10.
            backup.add(seed_id, method)
            write_coverage()
            print(
                f"DONE {record.name} seed={seed_id} method={method} "
                f"cut={final_receipt['best_cut']} "
                f"iterations={final_receipt['iterations']}",
                flush=True,
            )

    backup.flush(final=True)
    write_coverage()
    final_count = len({
        (sid, method)
        for sid in EXPECTED_SEEDS
        for method in EXPECTED_METHODS
        if (graph_root / f"seed-{sid:03d}" / method / "receipt.json").is_file()
        and (graph_root / f"seed-{sid:03d}" / method / "trajectory.npz").is_file()
    })
    atomic_json(graph_root / "rounding_only_status.json", {
        "campaign_id": CAMPAIGN_ID,
        "protocol_id": PROTOCOL_ID,
        "source_commit_sha": SOURCE,
        "campaign_identity_sha256": CAMPAIGN,
        "graph": record.name,
        "factor_sha256": factor_sha,
        "completed_trajectories": final_count,
        "expected_trajectories": expected,
        "status": "complete" if final_count == expected else "partial",
        "stage2_verification": "not_run_by_owner_instruction",
        "vm_save_root": str(graph_root),
    })
    print(
        f"GRAPH {record.name}: {final_count}/{expected} trajectories durable; "
        f"factor {factor_sha}",
        flush=True,
    )
    return final_count


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--worker-index", type=int, required=True)
    parser.add_argument("--worker-count", type=int, default=10)
    parser.add_argument("--save-root", type=Path, required=True)
    args = parser.parse_args()

    if args.worker_count != 10 or not 0 <= args.worker_index < args.worker_count:
        raise ValueError("experiment008 requires its original ten-worker assignment.")
    if os.name != "nt":
        raise RuntimeError("The production continuation is restricted to the original Windows VMs.")
    computer_name = os.environ.get("COMPUTERNAME", platform.node())
    if computer_name.casefold() != f"pcag103a-{args.label}".casefold():
        raise RuntimeError("Unexpected physical VM.")
    machine = platform.node()
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip() != SOURCE:
        raise RuntimeError("The numerical checkout is not the frozen experiment008 source.")
    if os.environ.get("HYPERPLANE_SWEEP_SOURCE_SHA") != SOURCE:
        raise RuntimeError("The declared numerical source SHA differs from experiment008.")
    set_num_threads(32)
    save_root = args.save_root.resolve()
    if str(save_root).casefold().startswith(str(Path(os.environ["LOCALAPPDATA"]).resolve()).casefold()):
        raise RuntimeError("Experiment data may not be stored under LocalAppData.")
    if str(save_root).casefold().startswith(str(ROOT.resolve()).casefold()):
        raise RuntimeError("Experiment data may not be stored inside the repository checkout.")

    subprocess.run(
        ["git", "fetch", "--no-tags", "origin",
         "+refs/heads/main:refs/remotes/origin/main"],
        cwd=ROOT, check=True,
    )
    records = resolve_graphs("snap_dimacs10", "all")
    if len(records) != 15:
        raise ValueError(f"Expected 15 SNAP graphs, found {len(records)}.")
    assigned = assign_static_shard(records, args.worker_index, args.worker_count)
    if not assigned:
        raise ValueError("This VM has no assigned SNAP graphs.")

    results = []
    with threadpool_limits(limits=1):
        for record in assigned:
            marker = remote_completion(ROOT, record.graph_id, record.name)
            if marker is not None:
                print(f"SKIP {record.name}: already has a completed remote graph bundle.", flush=True)
                results.append({"graph": record.name, "status": "already_published"})
                continue

            worker_id = f"PCAG103A-{args.label}-{record.name}"
            worker_root = save_root / "snap_dimacs10" / CAMPAIGN_ID / worker_id
            local_run_dir = worker_root / "graphs" / graph_slug(record.graph_id, record.name)
            manifest_path = local_run_dir / "experiment_manifest.json"
            if not manifest_path.is_file():
                raise FileNotFoundError(
                    f"No recovered local experiment manifest for {record.name}: {manifest_path}. "
                    "Do not start EVA or initialize a new graph run."
                )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("protocol_sha256") != sha256(ROOT / "configs/protocol.yaml"):
                raise PublicationConflict("Local experiment manifest protocol checksum mismatch.")
            graph_items = manifest.get("graphs", [])
            if len(graph_items) != 1 or graph_items[0].get("name") != record.name:
                raise PublicationConflict("Local experiment manifest graph assignment mismatch.")
            graph_root = local_run_dir / graph_items[0]["directory"]
            graph, raw_sha = load_graph(record)
            result = run_graph_rounding(
                graph, raw_sha, graph_root, record, machine, ROOT
            )
            results.append({
                "graph": record.name,
                "status": "complete" if result == 186 else "partial",
                "completed_trajectories": result,
                "expected_trajectories": 186,
            })

    atomic_json(save_root / "snap_dimacs10" / CAMPAIGN_ID /
                f"rounding-only-worker-{args.label}.json", {
                    "campaign_id": CAMPAIGN_ID,
                    "source_commit_sha": SOURCE,
                    "worker_label": args.label,
                    "worker_index": args.worker_index,
                    "worker_count": args.worker_count,
                    "save_root": str(save_root),
                    "results": results,
                })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
