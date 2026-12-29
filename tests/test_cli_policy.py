import json
import pytest

from hyperplane_sweep.benchmarks.cli import main


def test_unknown_profile_command_is_rejected():
    with pytest.raises(SystemExit) as exc:
        main(["--profile", "smoke"])
    assert exc.value.code == 2


def test_production_cli_does_not_expose_backend_override():
    with pytest.raises(SystemExit) as exc:
        main(["run", "--benchmark", "gset", "--graphs", "G1", "--backend", "cpu"])
    assert exc.value.code == 2


def test_dry_run_reports_cuda_mandatory_without_starting_campaign(capsys):
    result = main(["run", "--benchmark", "gset", "--graphs", "G1", "--dry-run"] )
    payload = json.loads(capsys.readouterr().out)
    assert result == 0
    assert payload["required_eva_backend"] == "cuda"
    assert payload["cpu_fallback"] is False
    assert payload["rounding_workers"] == 32
    assert payload["stopping_policy"]["regime"] == "patience"
    assert payload["stopping_policy"]["iteration_patience"] == 100
    assert payload["stopping_policy"]["max_iterations"] == 1000
    assert payload["stopping_policy"]["patience_seconds"] is None
    assert payload["stopping_policy"]["maximum_seconds"] is None
    assert payload["execution_enabled_by_dry_run"] is False


def test_production_run_displays_cuda_error_and_aborts_before_output(tmp_path, monkeypatch, capsys):
    import hyperplane_sweep.eva.backend_selection as backend_selection
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(backend_selection, "require_physical_cuda", lambda: (_ for _ in ()).throw(
        RuntimeError("Production EVA requires a physical NVIDIA CUDA GPU. No experiment was started.")))
    with pytest.raises(SystemExit) as exc:
        main(["run", "--benchmark", "gset", "--graphs", "G1", "--threads", "2"])
    assert exc.value.code == 2
    assert "ERROR: Production EVA requires a physical NVIDIA CUDA GPU" in capsys.readouterr().err
    assert not (tmp_path / "results").exists()



def test_gset_stopping_overrides_are_rejected():
    with pytest.raises(ValueError, match="fixes iteration-only stopping"):
        main(["run", "--benchmark", "gset", "--graphs", "G1", "--dry-run", "--patience-iterations", "5"])
