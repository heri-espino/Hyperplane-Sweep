import pytest

from hyperplane_sweep.execution.preflight import validate_eight_vm_preflight


METHODS = ["gw", "kmeans_nm", "hs", "chs", "phs32", "phs96"]


def make_records():
    gset = [f"G{i}" for i in range(1, 72)]
    snap = [f"snap-{i:02d}" for i in range(1, 16)]
    records = []
    for index in range(8):
        plans = {}
        for benchmark, names in (("gset", gset), ("snap_dimacs10", snap)):
            plans[benchmark] = {
                "status": "dry_run",
                "campaign_id": "experiment001",
                "source_commit_sha": "a" * 40,
                "source_working_tree_clean": True,
                "worker_index": index,
                "worker_count": 8,
                "assigned_graphs": names[index::8],
                "seed_ids": list(range(31)),
                "methods": METHODS,
                "rounding_workers": 32,
                "required_eva_backend": "cuda",
                "cpu_fallback": False,
                "expected_trajectories_per_graph": 186,
                "publication_branch": "results/experiment001-gset-snap",
            }
        records.append({
            "worker_index": index,
            "worker_count": 8,
            "machine_id": f"vm-{index}",
            "runner_name": f"runner-{index}",
            "source_commit_sha": "a" * 40,
            "source_working_tree_clean": True,
            "cpu_affinity_count": 32,
            "numba_threads": 32,
            "cuda_preflight": {
                "cuda_available": True,
                "cuda_is_physical": True,
                "free_device_bytes": 8 * 1024**3,
                "total_device_bytes": 12 * 1024**3,
            },
            "hardware": {
                "clock": {"ntp_sync_status": "synchronized"},
                "gpu": {
                    "nvidia_smi": ["NVIDIA test GPU, 12288, 596.86"],
                    "cuda_runtime": {"available": True},
                },
            },
            "software_stack_sha256": "software-stack",
            "preflight_errors": [],
            "plans": plans,
        })
    return records, gset, snap


def validate(records, gset, snap):
    return validate_eight_vm_preflight(
        records,
        expected_source_sha="a" * 40,
        campaign_id="experiment001",
        publication_branch="results/experiment001-gset-snap",
        gset_names=gset,
        snap_names=snap,
        worker_count=8,
    )


def test_eight_vm_preflight_assigns_stable_host_indices_and_exact_graph_shards():
    records, gset, snap = make_records()
    summary = validate(records, gset, snap)
    assert summary["status"] == "passed"
    assert summary["worker_count"] == 8
    assert summary["graph_counts"] == {"gset": 71, "snap_dimacs10": 15}
    assert summary["shard_sizes"]["gset"] == [9, 9, 9, 9, 9, 9, 9, 8]
    assert summary["shard_sizes"]["snap_dimacs10"] == [2, 2, 2, 2, 2, 2, 2, 1]
    assert summary["machine_worker_map"] == {f"vm-{i}": i for i in range(8)}


def test_host_to_worker_mapping_is_independent_of_matrix_schedule_order():
    records, gset, snap = make_records()
    expected = validate(records, gset, snap)["machine_worker_map"]
    records.reverse()
    assert validate(records, gset, snap)["machine_worker_map"] == expected


def test_eight_vm_preflight_rejects_duplicate_physical_hosts():
    records, gset, snap = make_records()
    records[7]["machine_id"] = records[0]["machine_id"]
    with pytest.raises(ValueError, match="distinct"):
        validate(records, gset, snap)


def test_eight_vm_preflight_rejects_environment_mismatch():
    records, gset, snap = make_records()
    records[3]["software_stack_sha256"] = "different-stack"
    with pytest.raises(ValueError, match="software-stack"):
        validate(records, gset, snap)


def test_eight_vm_preflight_rejects_incomplete_or_overlapping_graph_shards():
    records, gset, snap = make_records()
    records[2]["plans"]["gset"]["assigned_graphs"] = records[1]["plans"]["gset"]["assigned_graphs"]
    with pytest.raises(ValueError, match="shard differs"):
        validate(records, gset, snap)


def test_eight_vm_preflight_rejects_unsynchronized_clock():
    records, gset, snap = make_records()
    records[4]["hardware"]["clock"]["ntp_sync_status"] = "unsynchronized"
    with pytest.raises(ValueError, match="clock"):
        validate(records, gset, snap)
