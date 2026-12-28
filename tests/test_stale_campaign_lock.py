import json
import platform
from pathlib import Path

from hyperplane_sweep.execution.campaign import CampaignLock


def test_stale_same_host_lock_is_recovered_after_process_is_gone(tmp_path):
    lock_path = tmp_path / ".campaign.lock"
    lock_path.write_text(json.dumps({
        "pid": 987654321, "machine": platform.node(),
        "process_create_time": 1.0, "token": "stale-token",
    }), encoding="utf-8")
    with CampaignLock(tmp_path):
        owner = json.loads(lock_path.read_text(encoding="utf-8"))
        assert owner["pid"] != 987654321
    assert not lock_path.exists()
