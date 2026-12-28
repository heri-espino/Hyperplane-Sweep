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
