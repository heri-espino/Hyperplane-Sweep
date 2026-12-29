from __future__ import annotations

import pytest

from hyperplane_sweep.execution.preflight import (
    EXPECTED_METHODS,
    EXPECTED_SEED_IDS,
    WORKER_COUNT,
    validate_eight_vm_preflight,
)


GSET_NAMES = [f"G{i}" for i in range(1, 72)]
SNAP_NAMES = [f"snap-{i:02d}" for i in range(15)]
SOURCE_SHA = "a" * 40
CAMPAIGN_ID = "experiment002"
PUBLICATION_BRANCH = "main"


def _plan(benchmark, index, names):
    return {
        "status": "dry_run",
        "campaign_id": CAMPAIGN_ID,
        "source_commit_sha": SOURCE_SHA,
        "source_working_tree_clean": True,
        "worker_id": f"vm{index + 1:02d}",
        "worker_index": index,
        "worker_count": WORKER_COUNT,
        "assigned_graphs": names[index::WORKER_COUNT],
        "seed_ids": EXPECTED_SEED_IDS,
        "methods": EXPECTED_METHODS,
        "rounding_workers": 32,
        "required_eva_backend": "cuda",
        "cpu_fallback": False,
        "expected_trajectories_per_graph": 186,
        "publication_branch": PUBLICATION_BRANCH,
    }


def _fixtures():
    targets = []
    records = []
    for index in range(WORKER_COUNT):
        label = f"vm-runner-{index + 1:02d}"
        machine = f"PCAG103A-{index + 13:02d}"
        targets.append({
            "worker_index": index,
            "runner_label": label,
            "expected_machine_id": machine,
        })
        hardware = {
            "clock": {"ntp_sync_status": "synchronized", "ntp_source": "time.windows.com"},
            "gpu": {
                "nvidia_smi": ["NVIDIA RTX Ada, 24564, 576.52"],
                "cuda_runtime": {"available": True, "device_name": "NVIDIA RTX Ada"},
            },
        }
        environment = {"conda_explicit_lock_sha256": "conda-lock-sha256"}
        records.append({
            "schema_version": 1,
            "worker_index": index,
            "worker_count": WORKER_COUNT,
            "runner_label": label,
            "runner_name": f"actions-runner-{index + 1:02d}",
            "machine_id": machine,
            "source_commit_sha": SOURCE_SHA,
            "source_working_tree_clean": True,
            "conda_environment_name": "hyperplane-sweep",
            "cpu_affinity_count": 32,
            "numba_threads": 32,
            "numba_threads_max": 32,
            "cuda_preflight": {
                "cuda_available": True,
                "cuda_is_physical": True,
                "free_device_bytes": 12 * 1024**3,
                "total_device_bytes": 16 * 1024**3,
            },
            "hardware": hardware,
            "hardware_fingerprint_sha256": "hardware-fingerprint",
            "environment": environment,
            "environment_fingerprint_sha256": "environment-fingerprint",
            "plans": {
                "gset": _plan("gset", index, GSET_NAMES),
                "snap_dimacs10": _plan("snap_dimacs10", index, SNAP_NAMES),
            },
            "preflight_errors": [],
        })
    return targets, records


def _validate(targets, records):
    return validate_eight_vm_preflight(
        records,
        targets=targets,
        expected_source_sha=SOURCE_SHA,
        campaign_id=CAMPAIGN_ID,
        publication_branch=PUBLICATION_BRANCH,
        gset_names=GSET_NAMES,
        snap_names=SNAP_NAMES,
    )


def test_eight_vm_preflight_accepts_explicit_unique_mapping_and_exact_shards():
    targets, records = _fixtures()
    summary = _validate(targets, records)

    assert summary["status"] == "passed"
    assert summary["worker_count"] == 8
    assert summary["machine_worker_map"]["0"] == "PCAG103A-13"
    assert summary["runner_label_map"]["6"]["runner_label"] == "vm-runner-07"
    assert summary["graph_counts"] == {"gset": 71, "snap_dimacs10": 15}
    assert summary["shard_sizes"]["gset"] == [9, 9, 9, 9, 9, 9, 9, 8]
    assert summary["shard_sizes"]["snap_dimacs10"] == [2, 2, 2, 2, 2, 2, 2, 1]


def test_eight_vm_preflight_can_derive_targets_from_receipts():
    _, records = _fixtures()
    summary = validate_eight_vm_preflight(
        records,
        targets=None,
        expected_source_sha=SOURCE_SHA,
        campaign_id=CAMPAIGN_ID,
        publication_branch=PUBLICATION_BRANCH,
        gset_names=GSET_NAMES,
        snap_names=SNAP_NAMES,
    )
    assert summary["status"] == "passed"
    assert len(summary["runner_label_map"]) == 8


def test_eight_vm_preflight_rejects_duplicate_machine_or_runner():
    targets, records = _fixtures()
    records[7]["machine_id"] = records[0]["machine_id"]
    with pytest.raises(ValueError, match="eight distinct"):
        _validate(targets, records)

    targets, records = _fixtures()
    records[7]["runner_name"] = records[0]["runner_name"]
    with pytest.raises(ValueError, match="eight distinct"):
        _validate(targets, records)


def test_eight_vm_preflight_rejects_duplicate_custom_labels():
    targets, records = _fixtures()
    targets[7]["runner_label"] = targets[0]["runner_label"]
    with pytest.raises(ValueError, match="distinct custom runner labels"):
        _validate(targets, records)


def test_eight_vm_preflight_rejects_hardware_or_software_mismatch():
    targets, records = _fixtures()
    records[7]["hardware_fingerprint_sha256"] = "different-hardware"
    with pytest.raises(ValueError, match="identical stable hardware fingerprint"):
        _validate(targets, records)

    targets, records = _fixtures()
    records[7]["environment_fingerprint_sha256"] = "different-software"
    with pytest.raises(ValueError, match="identical Python/Conda/CUDA environment"):
        _validate(targets, records)


def test_eight_vm_preflight_rejects_wrong_label_or_expected_machine():
    targets, records = _fixtures()
    records[3]["runner_label"] = "wrong-label"
    with pytest.raises(ValueError, match="scheduled by label"):
        _validate(targets, records)

    targets, records = _fixtures()
    targets[3]["expected_machine_id"] = "OTHER-HOST"
    with pytest.raises(ValueError, match="expected 'OTHER-HOST'"):
        _validate(targets, records)


def test_eight_vm_preflight_rejects_incomplete_or_duplicate_worker_indices():
    targets, records = _fixtures()
    records[7]["worker_index"] = 6
    with pytest.raises(ValueError, match="more than one preflight receipt"):
        _validate(targets, records)

    targets, records = _fixtures()
    targets[7]["worker_index"] = 6
    with pytest.raises(ValueError, match="target map"):
        _validate(targets, records)


def test_eight_vm_preflight_rejects_cuda_cpu_ntp_and_lock_failures():
    targets, records = _fixtures()
    records[0]["cuda_preflight"]["cuda_is_physical"] = False
    with pytest.raises(ValueError, match="physical NVIDIA CUDA"):
        _validate(targets, records)

    targets, records = _fixtures()
    records[0]["cpu_affinity_count"] = 16
    with pytest.raises(ValueError, match="fewer than 32 available"):
        _validate(targets, records)

    targets, records = _fixtures()
    records[0]["hardware"]["clock"]["ntp_sync_status"] = "unsynchronized"
    with pytest.raises(ValueError, match="clock is not confirmed synchronized"):
        _validate(targets, records)

    targets, records = _fixtures()
    records[0]["environment"]["conda_explicit_lock_sha256"] = None
    with pytest.raises(ValueError, match="explicit Conda package-lock"):
        _validate(targets, records)


def test_eight_vm_preflight_rejects_noncanonical_graph_shard_or_protocol():
    targets, records = _fixtures()
    records[2]["plans"]["gset"]["assigned_graphs"] = ["G1"]
    with pytest.raises(ValueError, match="shard differs"):
        _validate(targets, records)

    targets, records = _fixtures()
    records[4]["plans"]["snap_dimacs10"]["seed_ids"] = [0]
    with pytest.raises(ValueError, match="31-seed/six-method"):
        _validate(targets, records)


def test_eight_vm_preflight_rejects_missing_receipts_and_wrong_source():
    targets, records = _fixtures()
    with pytest.raises(ValueError, match="Expected eight preflight receipts"):
        _validate(targets, records[:-1])

    targets, records = _fixtures()
    records[1]["source_commit_sha"] = "b" * 40
    with pytest.raises(ValueError, match="different source commit"):
        _validate(targets, records)
