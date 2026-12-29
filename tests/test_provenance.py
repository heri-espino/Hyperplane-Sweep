from hyperplane_sweep.provenance import capture


def test_clock_inventory_records_utc_timezone_and_ntp_status(monkeypatch):
    monkeypatch.setattr(capture.shutil, "which", lambda _: None)
    clock = capture._clock_metadata()
    assert clock["utc_now"].endswith("+00:00")
    assert clock["local_timezone"]
    assert clock["ntp_sync_status"] == "unknown"
    assert "utc_offset_seconds" in clock


def test_hardware_inventory_includes_clock_and_numba_threads():
    hardware = capture.collect_hardware()
    assert hardware["clock"]["ntp_sync_status"] in {"synchronized", "unsynchronized", "unknown"}
    assert "numba_threads_active" in hardware["cpu"]
    assert "numba_threads_max" in hardware["cpu"]



def test_resource_monitor_reports_gpu_utilization_fields():
    monitor = capture.ResourceMonitor(interval_seconds=0.01)
    result = monitor.stop()
    assert "peak_observed_gpu_utilization_percent" in result
    assert "mean_observed_gpu_utilization_percent" in result
    assert "gpu_utilization_samples" in result



def test_conda_explicit_lock_is_captured_from_existing_environment(monkeypatch):
    monkeypatch.setenv("CONDA_PREFIX", "C:/conda/envs/hyperplane-sweep")
    monkeypatch.setenv("HYPERPLANE_SWEEP_CONDA_BAT", "C:/conda/condabin/conda.bat")
    monkeypatch.delenv("CONDA_EXE", raising=False)

    calls = []
    def fake_check_output(command, **kwargs):
        calls.append(command)
        return "@EXPLICIT\nhttps://conda.example/package-1.0-0.conda\n"

    monkeypatch.setattr(capture.subprocess, "check_output", fake_check_output)
    lock, error = capture._collect_conda_explicit_lock()

    assert error is None
    assert lock.startswith("@EXPLICIT\n")
    assert "package-1.0-0.conda" in lock
    assert calls[0][0] == "cmd.exe"
    assert "--explicit" in calls[0][-1]
