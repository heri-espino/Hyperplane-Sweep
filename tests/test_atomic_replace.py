from pathlib import Path
import pytest
from hyperplane_sweep.benchmarks.persistence import atomic_replace


@pytest.mark.parametrize("winerror", [5, 32])
def test_retry_only_known_windows_locks(tmp_path, winerror):
    source, target = tmp_path / "new.json", tmp_path / "old.json"
    source.write_text("new")
    target.write_text("old")
    calls, delays = [], []
    def replace(src, dst):
        calls.append((src, dst))
        if len(calls) <= 2:
            error = PermissionError("transient lock")
            error.winerror = winerror
            raise error
        Path(src).replace(dst)
    atomic_replace(source, target, replace_func=replace, sleep_func=delays.append)
    assert len(calls) == 3
    assert delays == [0.05, 0.1]
    assert target.read_text() == "new"


def test_non_windows_permission_error_is_not_retried():
    calls = []
    def fail(src, dst):
        calls.append(1)
        raise PermissionError("persistent error")
    with pytest.raises(PermissionError):
        atomic_replace("src", "dst", replace_func=fail, sleep_func=lambda _: pytest.fail("unexpected sleep"))
    assert len(calls) == 1
